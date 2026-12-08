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
//! `forward_batch` runs tiled multi-token GEMM for all input/output projections
//! and updates each value head's `64 KiB` recurrent state across all batch
//! tokens in a single head-parallel pass (keeping `s_mat` L1/L2 resident with
//! 1 Rayon barrier per layer instead of `rows` barriers, bit-exact with
//! `forward_token`).

use rayon::prelude::*;

use crate::dsv4::math::to_bf16;

use super::math::{rmsnorm_gated_sigmoid_into, sigmoid, silu, softplus};
use super::prof;
use super::qlinear::QLinear;

pub struct GdnWeights {
    pub in_proj_qkv: QLinear, // [qkv_dim, hidden]
    pub in_proj_z: QLinear,   // [v_dim, hidden]
    pub in_proj_a: QLinear,   // [hv, hidden] (kept bf16 — tiny)
    pub in_proj_b: QLinear,   // [hv, hidden] (kept bf16 — tiny)
    pub conv1d_w: Vec<f32>,   // [qkv_dim, conv_k]
    pub a_log: Vec<f32>,      // [hv]
    pub dt_bias: Vec<f32>,    // [hv]
    pub norm: Vec<f32>,       // [dv]
    pub out_proj: QLinear,    // [hidden, v_dim]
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

/// Single-step delta-rule update for one value head `hv` using caller-supplied
/// scratch slices (`kv_mem`, `delta`, `o`, each of length `dv`) so the hot loop
/// performs zero heap allocations.
#[allow(clippy::too_many_arguments)]
#[inline]
fn gdn_head_step(
    s_mat: &mut [f32],
    qh: &[f32],
    kh: &[f32],
    vh: &[f32],
    zh: &[f32],
    a_val: f32,
    b_val: f32,
    a_log_hv: f32,
    dt_bias_hv: f32,
    norm_w: &[f32],
    eps: f32,
    dk: usize,
    dv: usize,
    kv_mem: &mut [f32],
    delta: &mut [f32],
    o: &mut [f32],
    y_out: &mut [f32],
) {
    let beta = sigmoid(b_val);
    let g = -a_log_hv.exp() * softplus(a_val + dt_bias_hv);
    let decay = g.exp();

    kv_mem.fill(0.0);
    for ki in 0..dk {
        let row = &mut s_mat[ki * dv..(ki + 1) * dv];
        let kk = kh[ki];
        for vi in 0..dv {
            let decayed = row[vi] * decay;
            row[vi] = decayed;
            kv_mem[vi] += decayed * kk;
        }
    }

    for vi in 0..dv {
        delta[vi] = (vh[vi] - kv_mem[vi]) * beta;
    }
    o.fill(0.0);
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

    rmsnorm_gated_sigmoid_into(o, norm_w, zh, eps, y_out);
}

impl GdnLayer {
    pub fn new(w: GdnWeights) -> Self {
        let state = GdnState::new(&w);
        Self { w, state }
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    fn conv_and_norm_step(
        &mut self,
        qkv_raw: &[f32],
        q_norm: &mut [f32],
        k_norm: &mut [f32],
        v_out: &mut [f32],
    ) {
        let w = &self.w;
        let qkv_dim = w.qkv_dim();
        let v_dim = w.v_dim();
        let conv_k = w.conv_k;
        let conv_slots = conv_k.saturating_sub(1);
        let q_len = w.hk * w.dk;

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
                .copy_from_slice(qkv_raw);
        }

        let q_slice = &qkv[0..q_len];
        let k_slice = &qkv[q_len..2 * q_len];
        v_out.copy_from_slice(&qkv[2 * q_len..2 * q_len + v_dim]);

        let dk = w.dk;
        let q_scale = (dk as f32).sqrt().recip();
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
    }

    pub fn forward_token(&mut self, x: &[f32]) -> Vec<f32> {
        let qkv_dim = self.w.qkv_dim();
        let v_dim = self.w.v_dim();
        let q_len = self.w.hk * self.w.dk;

        let mut t = prof::start();
        let mut qkv_raw = vec![0.0f32; qkv_dim];
        self.w.in_proj_qkv.forward_vec(x, &mut qkv_raw, true);
        prof::lap(prof::GDN_PROJ, &mut t);

        let mut q_norm = vec![0.0f32; q_len];
        let mut k_norm = vec![0.0f32; q_len];
        let mut v_slice = vec![0.0f32; v_dim];
        self.conv_and_norm_step(&qkv_raw, &mut q_norm, &mut k_norm, &mut v_slice);
        prof::lap(prof::GDN_CONV, &mut t);

        let mut z = vec![0.0f32; v_dim];
        self.w.in_proj_z.forward_vec(x, &mut z, true);

        let mut a = vec![0.0f32; self.w.hv];
        self.w.in_proj_a.forward_vec(x, &mut a, true);

        let mut b = vec![0.0f32; self.w.hv];
        self.w.in_proj_b.forward_vec(x, &mut b, true);
        prof::lap(prof::GDN_PROJ, &mut t);

        let w = &self.w;
        let heads_per_k = w.hv / w.hk;
        let dk = w.dk;
        let dv = w.dv;
        let state_stride = dk * dv;

        let mut y_gated = vec![0.0f32; v_dim];
        self.state
            .s_state
            .par_chunks_exact_mut(state_stride)
            .zip(y_gated.par_chunks_exact_mut(dv))
            .enumerate()
            .for_each(|(hv, (s_mat, y_out))| {
                let hk = hv / heads_per_k;
                let mut kv_buf = [0.0f32; 256];
                let mut d_buf = [0.0f32; 256];
                let mut o_buf = [0.0f32; 256];
                let mut kv_heap;
                let mut d_heap;
                let mut o_heap;
                let (kv_mem, delta, o) = if dv <= 256 {
                    (&mut kv_buf[..dv], &mut d_buf[..dv], &mut o_buf[..dv])
                } else {
                    kv_heap = vec![0.0f32; dv];
                    d_heap = vec![0.0f32; dv];
                    o_heap = vec![0.0f32; dv];
                    (
                        kv_heap.as_mut_slice(),
                        d_heap.as_mut_slice(),
                        o_heap.as_mut_slice(),
                    )
                };
                gdn_head_step(
                    s_mat,
                    &q_norm[hk * dk..(hk + 1) * dk],
                    &k_norm[hk * dk..(hk + 1) * dk],
                    &v_slice[hv * dv..(hv + 1) * dv],
                    &z[hv * dv..(hv + 1) * dv],
                    a[hv],
                    b[hv],
                    w.a_log[hv],
                    w.dt_bias[hv],
                    &w.norm,
                    w.eps,
                    dk,
                    dv,
                    kv_mem,
                    delta,
                    o,
                    y_out,
                );
            });

        prof::note_par(1);
        prof::lap(prof::GDN_REC, &mut t);

        let mut out = vec![0.0f32; w.hidden_size];
        w.out_proj.forward_vec(&y_gated, &mut out, true);
        prof::lap(prof::GDN_OUT, &mut t);
        out
    }

    /// Batched GDN prefill: tiled multi-token GEMM for projections + single
    /// head-parallel recurrent pass keeping each head's `s_mat` L1/L2 resident.
    /// Bit-exact with calling `forward_token` for each row sequentially.
    pub fn forward_batch(&mut self, xs: &[f32], rows: usize) -> Vec<f32> {
        if rows == 0 {
            return Vec::new();
        }
        if rows == 1 {
            return self.forward_token(xs);
        }
        let qkv_dim = self.w.qkv_dim();
        let v_dim = self.w.v_dim();
        let q_len = self.w.hk * self.w.dk;
        let hv_cnt = self.w.hv;

        let mut t = prof::start();
        // 1. Batched input projections (reads weights once per token tile!)
        let mut qkv_raw_all = vec![0.0f32; rows * qkv_dim];
        self.w
            .in_proj_qkv
            .forward_batch(xs, rows, &mut qkv_raw_all, true);

        let mut z_all = vec![0.0f32; rows * v_dim];
        self.w.in_proj_z.forward_batch(xs, rows, &mut z_all, true);

        let mut a_all = vec![0.0f32; rows * hv_cnt];
        self.w.in_proj_a.forward_batch(xs, rows, &mut a_all, true);

        let mut b_all = vec![0.0f32; rows * hv_cnt];
        self.w.in_proj_b.forward_batch(xs, rows, &mut b_all, true);
        prof::lap(prof::GDN_PROJ, &mut t);

        // 2. Sequential causal conv1d + L2-norm across rows (fast, small working set)
        let mut q_norm_all = vec![0.0f32; rows * q_len];
        let mut k_norm_all = vec![0.0f32; rows * q_len];
        let mut v_all = vec![0.0f32; rows * v_dim];
        for r in 0..rows {
            self.conv_and_norm_step(
                &qkv_raw_all[r * qkv_dim..(r + 1) * qkv_dim],
                &mut q_norm_all[r * q_len..(r + 1) * q_len],
                &mut k_norm_all[r * q_len..(r + 1) * q_len],
                &mut v_all[r * v_dim..(r + 1) * v_dim],
            );
        }
        prof::lap(prof::GDN_CONV, &mut t);

        // 3. Single head-parallel recurrent pass: each head updates its 64 KiB
        //    `s_mat` across all `rows` tokens without evicting it from L1/L2!
        let w = &self.w;
        let heads_per_k = w.hv / w.hk;
        let dk = w.dk;
        let dv = w.dv;
        let state_stride = dk * dv;

        // Per-head output `[hv, rows, dv]` written without false sharing, then
        // transposed into row-major `[rows, v_dim]` for batched `out_proj`.
        let mut y_by_head = vec![0.0f32; hv_cnt * rows * dv];
        self.state
            .s_state
            .par_chunks_exact_mut(state_stride)
            .zip(y_by_head.par_chunks_exact_mut(rows * dv))
            .enumerate()
            .for_each(|(hv, (s_mat, y_head))| {
                let hk = hv / heads_per_k;
                let a_log_hv = w.a_log[hv];
                let dt_bias_hv = w.dt_bias[hv];
                let mut kv_buf = [0.0f32; 256];
                let mut d_buf = [0.0f32; 256];
                let mut o_buf = [0.0f32; 256];
                let mut kv_heap;
                let mut d_heap;
                let mut o_heap;
                let (kv_mem, delta, o) = if dv <= 256 {
                    (&mut kv_buf[..dv], &mut d_buf[..dv], &mut o_buf[..dv])
                } else {
                    kv_heap = vec![0.0f32; dv];
                    d_heap = vec![0.0f32; dv];
                    o_heap = vec![0.0f32; dv];
                    (
                        kv_heap.as_mut_slice(),
                        d_heap.as_mut_slice(),
                        o_heap.as_mut_slice(),
                    )
                };
                for r in 0..rows {
                    let qh = &q_norm_all[r * q_len + hk * dk..r * q_len + (hk + 1) * dk];
                    let kh = &k_norm_all[r * q_len + hk * dk..r * q_len + (hk + 1) * dk];
                    let vh = &v_all[r * v_dim + hv * dv..r * v_dim + (hv + 1) * dv];
                    let zh = &z_all[r * v_dim + hv * dv..r * v_dim + (hv + 1) * dv];
                    gdn_head_step(
                        s_mat,
                        qh,
                        kh,
                        vh,
                        zh,
                        a_all[r * hv_cnt + hv],
                        b_all[r * hv_cnt + hv],
                        a_log_hv,
                        dt_bias_hv,
                        &w.norm,
                        w.eps,
                        dk,
                        dv,
                        kv_mem,
                        delta,
                        o,
                        &mut y_head[r * dv..(r + 1) * dv],
                    );
                }
            });
        prof::note_par(1);
        prof::lap(prof::GDN_REC, &mut t);

        let mut y_gated_all = vec![0.0f32; rows * v_dim];
        for r in 0..rows {
            let dst_r = &mut y_gated_all[r * v_dim..(r + 1) * v_dim];
            for hv in 0..hv_cnt {
                let src = &y_by_head[(hv * rows + r) * dv..(hv * rows + r + 1) * dv];
                dst_r[hv * dv..(hv + 1) * dv].copy_from_slice(src);
            }
        }

        // 4. Batched output projection
        let mut out_all = vec![0.0f32; rows * w.hidden_size];
        w.out_proj
            .forward_batch(&y_gated_all, rows, &mut out_all, true);
        // Includes the `[hv, rows, dv]` -> `[rows, v_dim]` transpose above.
        prof::lap(prof::GDN_OUT, &mut t);
        out_all
    }
}
