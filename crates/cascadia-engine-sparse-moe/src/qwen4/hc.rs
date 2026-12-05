//! Qwen4 4x Hyper-Connections (`attn_hyper_connection`, `mlp_hyper_connection`,
//! and final `hyper_connection_mixer`).
//!
//! Mirrors `run_hc_block` in the BF16 reference:
//!   hn    = gemma_rmsnorm(h, hc_norm, eps, group_size = hidden_size)
//!   mix   = silu(linear(hn, input_mix_weight_down) / hc_count)
//!   mix   = sigmoid(linear(mix, input_mix_weight_up))          // [hc_count, hidden_size]
//!   mixed = mean_{c=0..hc_count}(mix[c] * hn[c])               // [hidden_size]
//!   inj   = 2.0 * sigmoid(linear(hn, block_inject_weight) / hc_count)  // [hc_count]
//!   h[c] += out * inj[c]

use crate::dsv4::math::{linear_bf16_w, to_bf16};

use super::math::{gemma_rmsnorm, sigmoid, silu};

pub struct HcBlock {
    pub hc_norm: Vec<f32>,        // [hc_count * hidden_size]
    pub down: Vec<u16>,           // [lowrank, hc_count * hidden_size] bf16
    pub up: Vec<u16>,             // [hc_count * hidden_size, lowrank] bf16
    pub inject: Option<Vec<u16>>, // [hc_count, hc_count * hidden_size] bf16
    pub hc_count: usize,
    pub hidden_size: usize,
    pub lowrank: usize,
    pub eps: f32,
}

impl HcBlock {
    /// Mix the `hc_count * hidden_size` residual stream into a single
    /// `[hidden_size]` sublayer input, plus the `[hc_count]` injection weights
    /// when `inject` is present (all per-layer blocks; `None` for the final
    /// `hyper_connection_mixer`).
    pub fn mix(&self, h: &[f32]) -> (Vec<f32>, Option<Vec<f32>>) {
        let width = self.hc_count * self.hidden_size;
        assert_eq!(h.len(), width, "hc mix: bad stream width");
        let hn = gemma_rmsnorm(h, &self.hc_norm, self.eps, Some(self.hidden_size));

        let inv_hc = 1.0 / self.hc_count as f32;
        let mut mid = vec![0.0f32; self.lowrank];
        linear_bf16_w(&hn, &self.down, self.lowrank, width, &mut mid);
        for v in mid.iter_mut() {
            *v = to_bf16(silu(to_bf16(*v * inv_hc)));
        }

        let mut up = vec![0.0f32; width];
        linear_bf16_w(&mid, &self.up, width, self.lowrank, &mut up);

        let mut mixed = vec![0.0f32; self.hidden_size];
        for c in 0..self.hc_count {
            let base = c * self.hidden_size;
            for d in 0..self.hidden_size {
                let m = to_bf16(sigmoid(up[base + d]));
                mixed[d] += to_bf16(m * hn[base + d]);
            }
        }
        for v in mixed.iter_mut() {
            *v = to_bf16(*v * inv_hc);
        }

        let inj = self.inject.as_ref().map(|w_inj| {
            let mut raw = vec![0.0f32; self.hc_count];
            linear_bf16_w(&hn, w_inj, self.hc_count, width, &mut raw);
            for v in raw.iter_mut() {
                *v = to_bf16(2.0 * sigmoid(to_bf16(*v * inv_hc)));
            }
            raw
        });

        (mixed, inj)
    }

    /// Add `out * inj[c]` into each HC stream copy `c`.
    pub fn inject_residual(&self, h: &mut [f32], out: &[f32], inj: &[f32]) {
        assert_eq!(h.len(), self.hc_count * self.hidden_size);
        assert_eq!(out.len(), self.hidden_size);
        assert_eq!(inj.len(), self.hc_count);
        for (c, &scale) in inj.iter().enumerate() {
            let base = c * self.hidden_size;
            for d in 0..self.hidden_size {
                h[base + d] = to_bf16(h[base + d] + to_bf16(out[d] * scale));
            }
        }
    }
}
