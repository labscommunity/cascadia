//! Qwen4-35B-A3B MoE block: 256 routed experts (top-8 softmax + renorm) +
//! 1 sigmoid-gated shared expert.
//!
//! Routed `MmapExpert` files stay memory-mapped on disk (~4.5 bits/param).
//! Both single-token decode and batched prefill run through `qlinear::int4_gemv_raw`
//! / `int4_gemm_raw` (AVX-512 / AVX2+FMA / scalar) so:
//! - Batched prefill groups tokens by expert id and runs tiled multi-token GEMM
//!   directly over each active expert's mmap bytes (reading each expert ONCE for
//!   the whole batch instead of once per token hit).
//! - Single-token decode and batched prefill are 100% **bit-exact**.
//! - Shared expert projections use `QLinear` (INT4 group-32 on real models,
//!   BF16 on tiny fixtures), while the tiny router and `shared_expert_gate`
//!   stay BF16 to preserve exact routing decisions.

use crate::dsv4::expert_mmap::MmapExpert;
use crate::dsv4::math::{dot_bf16w, to_bf16};
use crate::glm::ffn::{swiglu, swiglu_f32w};

use super::math::sigmoid;
use super::prof;
use super::qlinear::{int4_gemm_raw, QLinear, INT4_GROUP_SIZE};

#[inline]
fn ffn_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn int4_section_bytes(out_dim: usize, in_dim: usize) -> (usize, usize) {
    let packed = out_dim * in_dim / 2;
    let scales = out_dim * (in_dim / INT4_GROUP_SIZE) * 2;
    (packed, scales)
}

fn swiglu_mmap_batch(
    m: &MmapExpert,
    xs: &[f32],
    rows: usize,
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    assert_eq!(
        m.dim(),
        hidden,
        "swiglu_mmap_batch: MmapExpert dim mismatch"
    );
    assert_eq!(
        m.inter, inter,
        "swiglu_mmap_batch: MmapExpert inter mismatch"
    );
    assert!(
        hidden > 0 && hidden.is_multiple_of(INT4_GROUP_SIZE),
        "swiglu_mmap_batch: hidden={hidden} must be > 0 and multiple of {INT4_GROUP_SIZE}"
    );
    assert!(
        inter > 0 && inter.is_multiple_of(INT4_GROUP_SIZE),
        "swiglu_mmap_batch: inter={inter} must be > 0 and multiple of {INT4_GROUP_SIZE}"
    );
    let data = m.raw_bytes();
    let (w1_p_len, w1_s_len) = int4_section_bytes(inter, hidden);
    let sec13 = w1_p_len + w1_s_len;
    let w2_off = 2 * sec13;
    let (w2_p_len, w2_s_len) = int4_section_bytes(hidden, inter);
    assert!(
        data.len() >= w2_off + w2_p_len + w2_s_len,
        "swiglu_mmap_batch: expert bin too small ({} < {})",
        data.len(),
        w2_off + w2_p_len + w2_s_len
    );
    let w1_p = &data[0..w1_p_len];
    let w1_s = &data[w1_p_len..sec13];
    let w3_p = &data[sec13..sec13 + w1_p_len];
    let w3_s = &data[sec13 + w1_p_len..2 * sec13];
    let w2_p = &data[w2_off..w2_off + w2_p_len];
    let w2_s = &data[w2_off + w2_p_len..w2_off + w2_p_len + w2_s_len];

    let mut gate = vec![0.0f32; rows * inter];
    int4_gemm_raw(w1_p, w1_s, inter, hidden, xs, rows, &mut gate, true);
    let mut up = vec![0.0f32; rows * inter];
    int4_gemm_raw(w3_p, w3_s, inter, hidden, xs, rows, &mut up, true);
    for (g, &u) in gate.iter_mut().zip(&up) {
        *g = ffn_silu(*g) * u;
    }
    let mut out = vec![0.0f32; rows * hidden];
    int4_gemm_raw(w2_p, w2_s, hidden, inter, &gate, rows, &mut out, true);
    out
}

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
            Self::Mmap(m) => swiglu_mmap_batch(m, x, 1, hidden, inter),
        }
    }

    pub fn forward_batch(&self, xs: &[f32], rows: usize, hidden: usize, inter: usize) -> Vec<f32> {
        if rows == 1 {
            return self.forward(xs, hidden, inter);
        }
        match self {
            Self::Mmap(m) => swiglu_mmap_batch(m, xs, rows, hidden, inter),
            Self::Bf16 { .. } | Self::EagerF32 { .. } => {
                let mut out = vec![0.0f32; rows * hidden];
                for r in 0..rows {
                    let y = self.forward(&xs[r * hidden..(r + 1) * hidden], hidden, inter);
                    out[r * hidden..(r + 1) * hidden].copy_from_slice(&y);
                }
                out
            }
        }
    }

    pub fn prefetch(&self) {
        if let Self::Mmap(m) = self {
            m.prefetch();
        }
    }
}

pub struct Qwen4Moe {
    pub router: QLinear,              // [num_experts, hidden] (kept bf16)
    pub shared_expert_gate: Vec<u16>, // [hidden] bf16 (1 x hidden)
    pub shared_wg: QLinear,           // [shared_inter, hidden]
    pub shared_wu: QLinear,           // [shared_inter, hidden]
    pub shared_wd: QLinear,           // [hidden, shared_inter]
    pub experts: Vec<Qwen4Expert>,    // [num_experts]
    pub hidden_size: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub top_k: usize,
}

impl Qwen4Moe {
    fn route_from_logits(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        let n = logits.len();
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

    /// Softmax routing + top-k selection + renormalization (f32 softmax,
    /// stable tie-break by lower expert id, weights rounded to bf16).
    pub fn route(&self, x: &[f32]) -> Vec<(usize, f32)> {
        let n = self.experts.len();
        let mut logits = vec![0.0f32; n];
        self.router.forward_vec(x, &mut logits, false);
        self.route_from_logits(&logits)
    }

    fn shared_forward(&self, x: &[f32]) -> Vec<f32> {
        let mut g = vec![0.0f32; self.shared_inter];
        self.shared_wg.forward_vec(x, &mut g, true);
        let mut u = vec![0.0f32; self.shared_inter];
        self.shared_wu.forward_vec(x, &mut u, true);
        for (gi, &ui) in g.iter_mut().zip(&u) {
            *gi = ffn_silu(*gi) * ui;
        }
        let mut sh = vec![0.0f32; self.hidden_size];
        self.shared_wd.forward_vec(&g, &mut sh, true);
        let gate = sigmoid(to_bf16(dot_bf16w(&self.shared_expert_gate, x)));
        for v in sh.iter_mut() {
            *v = to_bf16(*v * gate);
        }
        sh
    }

    fn shared_forward_batch(&self, xs: &[f32], rows: usize) -> Vec<f32> {
        let h = self.hidden_size;
        let si = self.shared_inter;
        let mut g = vec![0.0f32; rows * si];
        self.shared_wg.forward_batch(xs, rows, &mut g, true);
        let mut u = vec![0.0f32; rows * si];
        self.shared_wu.forward_batch(xs, rows, &mut u, true);
        for (gi, &ui) in g.iter_mut().zip(&u) {
            *gi = ffn_silu(*gi) * ui;
        }
        let mut sh = vec![0.0f32; rows * h];
        self.shared_wd.forward_batch(&g, rows, &mut sh, true);
        for r in 0..rows {
            let xr = &xs[r * h..(r + 1) * h];
            let gate = sigmoid(to_bf16(dot_bf16w(&self.shared_expert_gate, xr)));
            for v in &mut sh[r * h..(r + 1) * h] {
                *v = to_bf16(*v * gate);
            }
        }
        sh
    }

    pub fn forward_token(&self, x: &[f32]) -> Vec<f32> {
        let mut t = prof::start();
        let mut selected = self.route(x);
        // Sort by ascending expert id and accumulate in f32 so single-token
        // decode is bit-for-bit identical to `forward_batch`.
        selected.sort_unstable_by_key(|&(eid, _)| eid);
        prof::lap(prof::ROUTER, &mut t);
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
        prof::lap(prof::EXPERTS, &mut t);
        let sh = self.shared_forward(x);
        prof::lap(prof::SHARED, &mut t);
        for d in 0..self.hidden_size {
            out[d] = to_bf16(to_bf16(out[d]) + sh[d]);
        }
        out
    }

    /// Batched MoE forward for prefill: groups tokens by expert id and runs
    /// tiled multi-token GEMM over each active expert + the shared expert so
    /// every weight matrix is read ONCE per token tile. Bit-exact with calling
    /// `forward_token` per row.
    pub fn forward_batch(&self, xs: &[f32], rows: usize) -> Vec<f32> {
        let h = self.hidden_size;
        assert_eq!(xs.len(), rows * h);
        if rows == 0 {
            return Vec::new();
        }
        if rows == 1 {
            return self.forward_token(xs);
        }

        let n_exp = self.experts.len();
        let mut all_logits = vec![0.0f32; rows * n_exp];
        self.router.forward_batch(xs, rows, &mut all_logits, false);

        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        for r in 0..rows {
            let logits = &all_logits[r * n_exp..(r + 1) * n_exp];
            for (eid, weight) in self.route_from_logits(logits) {
                by_expert[eid].push((r, weight));
            }
        }

        // Issue read-ahead hints for all active experts upfront before compute.
        for (eid, hits) in by_expert.iter().enumerate() {
            if !hits.is_empty() {
                self.experts[eid].prefetch();
            }
        }

        let mut out = vec![0.0f32; rows * h];
        for (eid, hits) in by_expert.iter().enumerate() {
            if hits.is_empty() {
                continue;
            }
            if hits.len() == 1 {
                let (r, weight) = hits[0];
                let y = self.experts[eid].forward(&xs[r * h..(r + 1) * h], h, self.moe_inter);
                let dst = &mut out[r * h..(r + 1) * h];
                for d in 0..h {
                    dst[d] += y[d] * weight;
                }
            } else {
                let mut sub_xs = vec![0.0f32; hits.len() * h];
                for (i, &(r, _)) in hits.iter().enumerate() {
                    sub_xs[i * h..(i + 1) * h].copy_from_slice(&xs[r * h..(r + 1) * h]);
                }
                let ys = self.experts[eid].forward_batch(&sub_xs, hits.len(), h, self.moe_inter);
                for (i, &(r, weight)) in hits.iter().enumerate() {
                    let y = &ys[i * h..(i + 1) * h];
                    let dst = &mut out[r * h..(r + 1) * h];
                    for d in 0..h {
                        dst[d] += y[d] * weight;
                    }
                }
            }
        }
        let sh_all = self.shared_forward_batch(xs, rows);
        for d in 0..rows * h {
            out[d] = to_bf16(to_bf16(out[d]) + sh_all[d]);
        }
        out
    }
}
