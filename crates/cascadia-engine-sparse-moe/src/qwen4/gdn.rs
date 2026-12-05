//! Gated DeltaNet (GDN) linear attention layer for Qwen4-35B-A3B.
//!
//! 30 of Qwen4-35B-A3B's 40 layers (`li % 4 != 3`) are GDN layers with
//! constant-size recurrent state (~2.1 MiB per layer, independent of context
//! length):
//! - `conv_buf`: `[conv_k - 1, qkv_dim]` causal depthwise conv1d buffer
//! - `s_state`: `[Hv, Dk, Dv]` f32 recurrent state matrix (`32 x 128 x 128`)
//!
//! Single-step recurrence is algebraically identical to HF's
//! `torch_chunk_gated_delta_rule` (verified against Python reference in goldens).

use rayon::prelude::*;

use crate::dsv4::math::{linear_bf16_w, to_bf16};

use super::math::{rmsnorm_gated_sigmoid, sigmoid, silu, softplus};

pub struct GdnWeights {
    pub in_proj_qkv: Vec<u16>, // [qkv_dim, hidden] bf16
    pub in_proj_z: Vec<u16>,   // [v_dim, hidden] bf16
    pub in_proj_a: Vec<u16>,   // [hv, hidden] bf16
    pub in_proj_b: Vec<u16>,   // [hv, hidden] bf16
    pub conv1d_w: Vec<f32>,    // [qkv_dim, conv_k]
    pub a_log: Vec<f32>,       // [hv]
    pub dt_bias: Vec<f32>,     // [hv]
    pub norm: Vec<f32>,        // [dv]
    pub out_proj: Vec<u16>,    // [hidden, v_dim] bf16
    pub hidden_size: usize,
    pub hk: usize,
    pub dk: usize,
    pub hv: usize,
    pub dv: usize,
    pub conv_k: usize,
    pub eps: f32,
}

impl GdnWeights {
    #[inline]
    pub fn qkv_dim(&self) -> usize {
        self.hk * self.dk * 2 + self.hv * self.dv
    }

    #[inline]
    pub fn v_dim(&self) -> usize {
        self.hv * self.dv
    }
}

/// Constant-size GDN recurrent + depthwise-conv state for one layer.
#[derive(Clone, Debug)]
pub struct GdnState {
    /// Last `conv_k - 1` pre-conv `qkv` vectors (`[conv_k - 1][qkv_dim]`),
    /// stored chronologically: slot 0 is oldest (`t - (conv_k - 1)`), slot
    /// `conv_k - 2` is most recent (`t - 1`).
    pub conv_buf: Vec<f32>,
    /// Recurrent memory `[hv, dk, dv]` in f32 (row-major: `s[(hv * dk + k) * dv + v]`).
    pub s_state: Vec<f32>,
    pub conv_slots: usize,
    pub qkv_dim: usize,
    pub hv: usize,
    pub dk: usize,
    pub dv: usize,
}

impl GdnState {
    pub fn new(w: &GdnWeights) -> Self {
        let conv_slots = w.conv_k.saturating_sub(1);
        let qkv_dim = w.qkv_dim();
        Self {
            conv_buf: vec![0.0f32; conv_slots * qkv_dim],
            s_state: vec![0.0f32; w.hv * w.dk * w.dv],
            conv_slots,
            qkv_dim,
            hv: w.hv,
            dk: w.dk,
            dv: w.dv,
        }
    }

    pub fn reset(&mut self) {
        self.conv_buf.fill(0.0);
        self.s_state.fill(0.0);
    }

    pub fn bytes_used(&self) -> usize {
        (self.conv_buf.len() + self.s_state.len()) * std::mem::size_of::<f32>()
    }
}

pub struct GdnLayer {
    pub w: GdnWeights,
    pub state: GdnState,
}

impl GdnLayer {
    pub fn new(w: GdnWeights) -> Self {
        let state = GdnState::new(&w);
        Self { w, state }
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    pub fn forward_token(&mut self, x: &[f32]) -> Vec<f32> {
        let w = &self.w;
        let qkv_dim = w.qkv_dim();
        let v_dim = w.v_dim();
        let conv_k = w.conv_k;
        let conv_slots = conv_k.saturating_sub(1);

        let mut qkv_raw = vec![0.0f32; qkv_dim];
        linear_bf16_w(x, &w.in_proj_qkv, qkv_dim, w.hidden_size, &mut qkv_raw);

        // Causal depthwise conv1d + SiLU, then shift conv_buf.
        let mut qkv = vec![0.0f32; qkv_dim];
        for c in 0..qkv_dim {
            let w_base = c * conv_k;
            let mut acc = 0.0f32;
            for j in 0..conv_slots {
                acc += self.state.conv_buf[j * qkv_dim + c] * w.conv1d_w[w_base + j];
            }
            acc += qkv_raw[c] * w.conv1d_w[w_base + conv_slots];
            qkv[c] = to_bf16(silu(to_bf16(acc)));
        }
        if conv_slots > 0 {
            if conv_slots > 1 {
                self.state
                    .conv_buf
                    .copy_within(qkv_dim..conv_slots * qkv_dim, 0);
            }
            self.state.conv_buf[(conv_slots - 1) * qkv_dim..conv_slots * qkv_dim]
                .copy_from_slice(&qkv_raw);
        }

        let mut z = vec![0.0f32; v_dim];
        linear_bf16_w(x, &w.in_proj_z, v_dim, w.hidden_size, &mut z);

        let mut a = vec![0.0f32; w.hv];
        linear_bf16_w(x, &w.in_proj_a, w.hv, w.hidden_size, &mut a);

        let mut b = vec![0.0f32; w.hv];
        linear_bf16_w(x, &w.in_proj_b, w.hv, w.hidden_size, &mut b);

        let q_len = w.hk * w.dk;
        let q_slice = &qkv[0..q_len];
        let k_slice = &qkv[q_len..2 * q_len];
        let v_slice = &qkv[2 * q_len..2 * q_len + v_dim];

        let heads_per_k = w.hv / w.hk;
        let dk = w.dk;
        let dv = w.dv;
        let q_scale = (dk as f32).sqrt().recip();

        // Pre-normalize Q and K per key head (L2 norm with eps=1e-6, matching F.normalize).
        let mut q_norm = vec![0.0f32; q_len];
        let mut k_norm = vec![0.0f32; q_len];
        for hk in 0..w.hk {
            let base = hk * dk;
            let qn = q_slice[base..base + dk]
                .iter()
                .map(|&v| v * v)
                .sum::<f32>()
                .sqrt()
                .max(1e-6);
            let kn = k_slice[base..base + dk]
                .iter()
                .map(|&v| v * v)
                .sum::<f32>()
                .sqrt()
                .max(1e-6);
            let qs = q_scale / qn;
            let ks = 1.0 / kn;
            for d in 0..dk {
                q_norm[base + d] = q_slice[base + d] * qs;
                k_norm[base + d] = k_slice[base + d] * ks;
            }
        }

        // Parallel recurrent delta-rule update across value heads (32 independent heads).
        let mut y_gated = vec![0.0f32; v_dim];
        let state_stride = dk * dv;
        self.state
            .s_state
            .par_chunks_exact_mut(state_stride)
            .zip(y_gated.par_chunks_exact_mut(dv))
            .enumerate()
            .for_each(|(hv, (s_mat, y_out))| {
                let hk = hv / heads_per_k;
                let qh = &q_norm[hk * dk..(hk + 1) * dk];
                let kh = &k_norm[hk * dk..(hk + 1) * dk];
                let vh = &v_slice[hv * dv..(hv + 1) * dv];
                let zh = &z[hv * dv..(hv + 1) * dv];

                let beta = sigmoid(b[hv]);
                let g = -w.a_log[hv].exp() * softplus(a[hv] + w.dt_bias[hv]);
                let decay = g.exp();

                // S *= decay, and simultaneously compute kv_mem = S^T @ k_h
                let mut kv_mem = vec![0.0f32; dv];
                for ki in 0..dk {
                    let row = &mut s_mat[ki * dv..(ki + 1) * dv];
                    let kk = kh[ki];
                    for vi in 0..dv {
                        let decayed = row[vi] * decay;
                        row[vi] = decayed;
                        kv_mem[vi] += decayed * kk;
                    }
                }

                // delta = (v - kv_mem) * beta; S += outer(k_h, delta); o = S^T @ q_h
                let mut delta = vec![0.0f32; dv];
                for vi in 0..dv {
                    delta[vi] = (vh[vi] - kv_mem[vi]) * beta;
                }
                let mut o = vec![0.0f32; dv];
                for ki in 0..dk {
                    let row = &mut s_mat[ki * dv..(ki + 1) * dv];
                    let kk = kh[ki];
                    let qq = qh[ki];
                    for vi in 0..dv {
                        let updated = row[vi] + kk * delta[vi];
                        row[vi] = updated;
                        o[vi] += updated * qq;
                    }
                }
                for v in o.iter_mut() {
                    *v = to_bf16(*v);
                }

                let gated = rmsnorm_gated_sigmoid(&o, &w.norm, zh, w.eps);
                y_out.copy_from_slice(&gated);
            });

        let mut out = vec![0.0f32; w.hidden_size];
        linear_bf16_w(&y_gated, &w.out_proj, w.hidden_size, v_dim, &mut out);
        out
    }
}
