//! Qwen4-35B-A3B MoE block: 256 routed experts (top-8 softmax + renorm) +
//! 1 sigmoid-gated shared expert.
//!
//! Reuses Cascadia's battle-tested `MmapExpert` (`int4_bin` group-32 fused
//! AVX2/AVX-512 GEMV) and `glm::ffn::swiglu*` helpers so routed experts stay
//! memory-mapped on disk with ~4.5 bits/param (~9 GiB/stage on a 2-stage split).
//! Also supports batched prefill (`forward_batch`) that groups tokens by expert
//! id so overlapping experts are touched once per batch.

use crate::dsv4::expert_mmap::MmapExpert;
use crate::dsv4::math::{dot_bf16w, to_bf16};
use crate::glm::ffn::{swiglu, swiglu_f32w, swiglu_mmap};

use super::math::{linear_bf16_w_f32_out, sigmoid};

pub enum Qwen4Expert {
    Bf16 {
        wg: Vec<u16>, // [inter, hidden]
        wu: Vec<u16>, // [inter, hidden]
        wd: Vec<u16>, // [hidden, inter]
    },
    EagerF32 {
        wg: Vec<f32>,
        wu: Vec<f32>,
        wd: Vec<f32>,
    },
    Mmap(MmapExpert),
}

impl Qwen4Expert {
    pub fn forward(&self, x: &[f32], hidden: usize, inter: usize) -> Vec<f32> {
        match self {
            Self::Bf16 { wg, wu, wd } => swiglu(x, wg, wu, wd, hidden, inter),
            Self::EagerF32 { wg, wu, wd } => swiglu_f32w(x, wg, wu, wd, hidden, inter),
            Self::Mmap(m) => swiglu_mmap(m, x),
        }
    }

    pub fn prefetch(&self) {
        if let Self::Mmap(m) = self {
            m.prefetch();
        }
    }
}

pub struct Qwen4Moe {
    pub router: Vec<u16>,             // [num_experts, hidden] bf16
    pub shared_expert_gate: Vec<u16>, // [hidden] bf16 (1 x hidden)
    pub shared_wg: Vec<u16>,          // [shared_inter, hidden] bf16
    pub shared_wu: Vec<u16>,          // [shared_inter, hidden] bf16
    pub shared_wd: Vec<u16>,          // [hidden, shared_inter] bf16
    pub experts: Vec<Qwen4Expert>,    // [num_experts]
    pub hidden_size: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub top_k: usize,
}

impl Qwen4Moe {
    /// Softmax routing + top-k selection + renormalization (f32 softmax,
    /// stable tie-break by lower expert id, weights rounded to bf16).
    pub fn route(&self, x: &[f32]) -> Vec<(usize, f32)> {
        let n = self.experts.len();
        let mut logits = vec![0.0f32; n];
        linear_bf16_w_f32_out(x, &self.router, n, self.hidden_size, &mut logits);

        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0f32; n];
        let mut sum = 0.0f32;
        for i in 0..n {
            let e = (logits[i] - max_l).exp();
            probs[i] = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum;
        for p in probs.iter_mut() {
            *p *= inv_sum;
        }

        let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        indexed.truncate(self.top_k);

        let top_sum: f32 = indexed.iter().map(|&(_, w)| w).sum();
        let inv_top = if top_sum > 0.0 { 1.0 / top_sum } else { 0.0 };
        for (_, w) in indexed.iter_mut() {
            *w = to_bf16(*w * inv_top);
        }
        indexed
    }

    fn shared_forward(&self, x: &[f32]) -> Vec<f32> {
        let mut sh = swiglu(
            x,
            &self.shared_wg,
            &self.shared_wu,
            &self.shared_wd,
            self.hidden_size,
            self.shared_inter,
        );
        let g = sigmoid(to_bf16(dot_bf16w(&self.shared_expert_gate, x)));
        for v in sh.iter_mut() {
            *v = to_bf16(*v * g);
        }
        sh
    }

    pub fn forward_token(&self, x: &[f32]) -> Vec<f32> {
        let mut selected = self.route(x);
        // Sort by ascending expert id and accumulate in f32 so single-token
        // decode is bit-for-bit identical to `forward_batch`.
        selected.sort_unstable_by_key(|&(eid, _)| eid);
        for &(eid, _) in &selected {
            self.experts[eid].prefetch();
        }
        let mut out = vec![0.0f32; self.hidden_size];
        for &(eid, weight) in &selected {
            let y = self.experts[eid].forward(x, self.hidden_size, self.moe_inter);
            for d in 0..self.hidden_size {
                out[d] += y[d] * weight;
            }
        }
        let sh = self.shared_forward(x);
        for d in 0..self.hidden_size {
            out[d] = to_bf16(to_bf16(out[d]) + sh[d]);
        }
        out
    }

    /// Batched MoE forward for prefill: groups tokens by expert id so each
    /// active mmap expert is faulted / read once across the whole batch.
    pub fn forward_batch(&self, xs: &[f32], rows: usize) -> Vec<f32> {
        let h = self.hidden_size;
        assert_eq!(xs.len(), rows * h);
        if rows == 1 {
            return self.forward_token(xs);
        }

        let n_exp = self.experts.len();
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        for r in 0..rows {
            let xr = &xs[r * h..(r + 1) * h];
            for (eid, weight) in self.route(xr) {
                by_expert[eid].push((r, weight));
            }
        }

        let mut out = vec![0.0f32; rows * h];
        for (eid, hits) in by_expert.iter().enumerate() {
            if hits.is_empty() {
                continue;
            }
            self.experts[eid].prefetch();
            for &(r, weight) in hits {
                let xr = &xs[r * h..(r + 1) * h];
                let y = self.experts[eid].forward(xr, h, self.moe_inter);
                let dst = &mut out[r * h..(r + 1) * h];
                for d in 0..h {
                    dst[d] += y[d] * weight;
                }
            }
        }
        for r in 0..rows {
            let xr = &xs[r * h..(r + 1) * h];
            let sh = self.shared_forward(xr);
            let dst = &mut out[r * h..(r + 1) * h];
            for d in 0..h {
                dst[d] = to_bf16(to_bf16(dst[d]) + sh[d]);
            }
        }
        out
    }
}
