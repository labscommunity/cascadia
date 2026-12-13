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

#[cfg(target_arch = "x86_64")]
use super::math::avx2_fma;
use super::math::{rmsnorm_gated_sigmoid_into, sigmoid, silu_lut, softplus};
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
///
/// Runs the AVX2+FMA copy when the CPU has it (same source, same bits; see
/// `math::avx2_fma`); the check sits here, once per head step.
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
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA checked just above.
        return unsafe {
            gdn_head_step_avx2(
                s_mat, qh, kh, vh, zh, a_val, b_val, a_log_hv, dt_bias_hv, norm_w, eps, dk, dv,
                kv_mem, delta, o, y_out,
            )
        };
    }
    gdn_head_step_body(
        s_mat, qh, kh, vh, zh, a_val, b_val, a_log_hv, dt_bias_hv, norm_w, eps, dk, dv, kv_mem,
        delta, o, y_out,
    )
}

/// [`gdn_head_step_body`] compiled for AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdn_head_step_avx2(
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
    gdn_head_step_body(
        s_mat, qh, kh, vh, zh, a_val, b_val, a_log_hv, dt_bias_hv, norm_w, eps, dk, dv, kv_mem,
        delta, o, y_out,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn gdn_head_step_body(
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

/// Causal depthwise conv1d + SiLU for one token, then per-head L2 norm of q
/// and k (q also scaled by `1/sqrt(dk)`) and a copy of v.
///
/// `window[j]` (`j < conv_slots = conv_k - 1`) is the pre-conv qkv of token
/// `t - conv_slots + j`, oldest first. Shared by decode (`conv_and_norm_step`) and batched
/// prefill (`conv_and_norm_rows`) so the two stay bit-identical: the
/// accumulation order (window slots `0..conv_slots`, then the current token)
/// and the norm sums are fixed here.
fn conv_and_norm_row(
    w: &GdnWeights,
    window: &[&[f32]],
    qkv_raw: &[f32],
    q_norm: &mut [f32],
    k_norm: &mut [f32],
    v_out: &mut [f32],
) {
    let qkv_dim = w.qkv_dim();
    let v_dim = w.v_dim();
    let conv_k = w.conv_k;
    let conv_slots = conv_k.saturating_sub(1);
    let q_len = w.hk * w.dk;
    debug_assert_eq!(window.len(), conv_slots);

    let mut qkv = vec![0.0f32; qkv_dim];
    conv_silu(&w.conv1d_w, conv_k, window, qkv_raw, &mut qkv);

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

/// Depthwise causal conv over `window` then the current token, and SiLU, for
/// every channel of `qkv` (`conv_w` is `[qkv.len(), conv_k]`). Runs the
/// AVX2+FMA copy when the CPU has it (same source, same bits); the check sits
/// here, once per token row.
fn conv_silu(conv_w: &[f32], conv_k: usize, window: &[&[f32]], qkv_raw: &[f32], qkv: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA checked just above.
        return unsafe { conv_silu_avx2(conv_w, conv_k, window, qkv_raw, qkv) };
    }
    conv_silu_body(conv_w, conv_k, window, qkv_raw, qkv)
}

/// [`conv_silu_body`] compiled for AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn conv_silu_avx2(
    conv_w: &[f32],
    conv_k: usize,
    window: &[&[f32]],
    qkv_raw: &[f32],
    qkv: &mut [f32],
) {
    conv_silu_body(conv_w, conv_k, window, qkv_raw, qkv)
}

#[inline(always)]
fn conv_silu_body(
    conv_w: &[f32],
    conv_k: usize,
    window: &[&[f32]],
    qkv_raw: &[f32],
    qkv: &mut [f32],
) {
    let qkv_dim = qkv.len();
    let conv_slots = conv_k.saturating_sub(1);
    // SiLU of a bf16-rounded value: its exact bf16 table.
    let silu = silu_lut();
    for c in 0..qkv_dim {
        let w_base = c * conv_k;
        let mut acc = 0.0f32;
        for (j, slot) in window.iter().enumerate() {
            acc += slot[c] * conv_w[w_base + j];
        }
        acc += qkv_raw[c] * conv_w[w_base + conv_slots];
        qkv[c] = to_bf16(silu.get(to_bf16(acc)));
    }
}

impl GdnLayer {
    pub fn new(w: GdnWeights) -> Self {
        let state = GdnState::new(&w);
        Self { w, state }
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Decode-path conv + norm for one token: reads the window from
    /// `state.conv_buf`, then shifts the buffer left one slot and appends
    /// `qkv_raw`.
    fn conv_and_norm_step(
        &mut self,
        qkv_raw: &[f32],
        q_norm: &mut [f32],
        k_norm: &mut [f32],
        v_out: &mut [f32],
    ) {
        let qkv_dim = self.w.qkv_dim();
        let conv_slots = self.w.conv_k.saturating_sub(1);
        {
            let buf = &self.state.conv_buf;
            let window: Vec<&[f32]> = (0..conv_slots)
                .map(|j| &buf[j * qkv_dim..(j + 1) * qkv_dim])
                .collect();
            conv_and_norm_row(&self.w, &window, qkv_raw, q_norm, k_norm, v_out);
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
    }

    /// Prefill conv + norm for `rows` tokens at once, rows in parallel.
    ///
    /// Row `r`'s window slot `j` is the raw qkv of row `r + j - conv_slots`
    /// when that is `>= 0`, else the carried `conv_buf` slot `r + j`: exactly
    /// what the serial `conv_and_norm_step` loop would have in its buffer.
    /// `conv_buf` is left as that loop would leave it (the window of row
    /// `rows`). Bit-identical to calling `conv_and_norm_step` per row.
    fn conv_and_norm_rows(
        &mut self,
        qkv_raw_all: &[f32],
        rows: usize,
        q_norm_all: &mut [f32],
        k_norm_all: &mut [f32],
        v_all: &mut [f32],
    ) {
        let w = &self.w;
        let qkv_dim = w.qkv_dim();
        let v_dim = w.v_dim();
        let q_len = w.hk * w.dk;
        let conv_slots = w.conv_k.saturating_sub(1);
        debug_assert_eq!(qkv_raw_all.len(), rows * qkv_dim);
        debug_assert_eq!(q_norm_all.len(), rows * q_len);
        debug_assert_eq!(k_norm_all.len(), rows * q_len);
        debug_assert_eq!(v_all.len(), rows * v_dim);

        let buf = &self.state.conv_buf;
        // Window slot `j` of row `r` (`r` may be `rows`: the final buffer).
        let slot = |r: usize, j: usize| -> &[f32] {
            let t = r + j;
            if t >= conv_slots {
                let src = t - conv_slots;
                &qkv_raw_all[src * qkv_dim..(src + 1) * qkv_dim]
            } else {
                &buf[t * qkv_dim..(t + 1) * qkv_dim]
            }
        };

        q_norm_all
            .par_chunks_exact_mut(q_len)
            .zip(k_norm_all.par_chunks_exact_mut(q_len))
            .zip(v_all.par_chunks_exact_mut(v_dim))
            .enumerate()
            .for_each(|(r, ((q_norm, k_norm), v_out))| {
                let window: Vec<&[f32]> = (0..conv_slots).map(|j| slot(r, j)).collect();
                conv_and_norm_row(
                    w,
                    &window,
                    &qkv_raw_all[r * qkv_dim..(r + 1) * qkv_dim],
                    q_norm,
                    k_norm,
                    v_out,
                );
            });
        prof::note_par(1);

        if conv_slots > 0 {
            let mut next = vec![0.0f32; conv_slots * qkv_dim];
            for (j, dst) in next.chunks_exact_mut(qkv_dim).enumerate() {
                dst.copy_from_slice(slot(rows, j));
            }
            self.state.conv_buf = next;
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

        // 2. Causal conv1d + L2-norm for all rows in parallel (each row's
        //    window comes from earlier raw rows or the carried `conv_buf`).
        let mut q_norm_all = vec![0.0f32; rows * q_len];
        let mut k_norm_all = vec![0.0f32; rows * q_len];
        let mut v_all = vec![0.0f32; rows * v_dim];
        self.conv_and_norm_rows(
            &qkv_raw_all,
            rows,
            &mut q_norm_all,
            &mut k_norm_all,
            &mut v_all,
        );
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

#[cfg(test)]
mod tests {
    use super::super::qlinear::ShellQuant;
    use super::*;
    use crate::qwen4::math::silu;

    struct Lcg(u64);

    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 ^ (self.0 >> 29)
        }

        /// Uniform in `[-1, 1)`.
        fn unit(&mut self) -> f32 {
            ((self.next_u64() >> 40) as f32 / 16777216.0) * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.unit()).collect()
        }

        fn linear(&mut self, out_dim: usize, in_dim: usize) -> QLinear {
            let w = (0..out_dim * in_dim)
                .map(|_| (self.unit() * 0.5).to_bits().wrapping_shr(16) as u16)
                .collect();
            QLinear::from_bf16_vec(w, out_dim, in_dim, ShellQuant::Bf16)
        }
    }

    const HIDDEN: usize = 16;

    /// Small random GDN layer (`hk=2, dk=4, hv=4, dv=4`: `qkv_dim = 32`).
    fn tiny_layer(seed: u64, conv_k: usize) -> GdnLayer {
        layer_with(seed, conv_k, (2, 4, 4, 4))
    }

    /// Random GDN layer with heads `(hk, dk, hv, dv)` on a `HIDDEN`-wide input.
    fn layer_with(
        seed: u64,
        conv_k: usize,
        (hk, dk, hv, dv): (usize, usize, usize, usize),
    ) -> GdnLayer {
        let mut g = Lcg(seed);
        let qkv_dim = hk * dk * 2 + hv * dv;
        let v_dim = hv * dv;
        GdnLayer::new(GdnWeights {
            in_proj_qkv: g.linear(qkv_dim, HIDDEN),
            in_proj_z: g.linear(v_dim, HIDDEN),
            in_proj_a: g.linear(hv, HIDDEN),
            in_proj_b: g.linear(hv, HIDDEN),
            conv1d_w: g.vec(qkv_dim * conv_k),
            a_log: g.vec(hv),
            dt_bias: g.vec(hv),
            norm: g.vec(dv),
            out_proj: g.linear(HIDDEN, v_dim),
            hidden_size: HIDDEN,
            hk,
            dk,
            hv,
            dv,
            conv_k,
            eps: 1e-6,
        })
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The serial step-2 loop of `forward_batch` before rows ran in parallel,
    /// verbatim except for taking the layer's parts as arguments: the
    /// reference the parallel pass must match bit for bit.
    fn conv_and_norm_step_reference(
        w: &GdnWeights,
        state: &mut GdnState,
        qkv_raw: &[f32],
        q_norm: &mut [f32],
        k_norm: &mut [f32],
        v_out: &mut [f32],
    ) {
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
                acc += state.conv_buf[j * qkv_dim + c] * w.conv1d_w[w_base + j];
            }
            acc += qkv_raw[c] * w.conv1d_w[w_base + conv_slots];
            qkv[c] = to_bf16(silu(to_bf16(acc)));
        }
        if conv_slots > 0 {
            if conv_slots > 1 {
                state.conv_buf.copy_within(qkv_dim..conv_slots * qkv_dim, 0);
            }
            state.conv_buf[(conv_slots - 1) * qkv_dim..conv_slots * qkv_dim]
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

    const CONV_KS: [usize; 3] = [1, 2, 4];
    const ROWS: [usize; 5] = [1, 2, 3, 5, 17];

    #[test]
    fn parallel_conv_rows_match_frozen_serial_loop_bit_exact() {
        for conv_k in CONV_KS {
            for rows in ROWS {
                let mut layer = tiny_layer(0x5eed ^ conv_k as u64, conv_k);
                let mut g = Lcg(0xc0de + (conv_k * 100 + rows) as u64);
                // Non-zero carried conv state from "before this batch".
                let init = g.vec(layer.state.conv_buf.len());
                layer.state.conv_buf.copy_from_slice(&init);
                let qkv_dim = layer.w.qkv_dim();
                let q_len = layer.w.hk * layer.w.dk;
                let v_dim = layer.w.v_dim();
                let raw = g.vec(rows * qkv_dim);

                let mut ref_state = layer.state.clone();
                let mut ref_q = vec![0.0f32; rows * q_len];
                let mut ref_k = vec![0.0f32; rows * q_len];
                let mut ref_v = vec![0.0f32; rows * v_dim];
                for r in 0..rows {
                    conv_and_norm_step_reference(
                        &layer.w,
                        &mut ref_state,
                        &raw[r * qkv_dim..(r + 1) * qkv_dim],
                        &mut ref_q[r * q_len..(r + 1) * q_len],
                        &mut ref_k[r * q_len..(r + 1) * q_len],
                        &mut ref_v[r * v_dim..(r + 1) * v_dim],
                    );
                }

                let mut q = vec![0.0f32; rows * q_len];
                let mut k = vec![0.0f32; rows * q_len];
                let mut v = vec![0.0f32; rows * v_dim];
                layer.conv_and_norm_rows(&raw, rows, &mut q, &mut k, &mut v);

                let ctx = format!("conv_k={conv_k} rows={rows}");
                assert_eq!(bits(&q), bits(&ref_q), "q_norm {ctx}");
                assert_eq!(bits(&k), bits(&ref_k), "k_norm {ctx}");
                assert_eq!(bits(&v), bits(&ref_v), "v {ctx}");
                assert_eq!(
                    bits(&layer.state.conv_buf),
                    bits(&ref_state.conv_buf),
                    "conv_buf {ctx}"
                );

                // The decode path (shared helper + shift) matches too.
                let mut dec = tiny_layer(0x5eed ^ conv_k as u64, conv_k);
                dec.state.conv_buf.copy_from_slice(&init);
                let mut dq = vec![0.0f32; rows * q_len];
                let mut dk = vec![0.0f32; rows * q_len];
                let mut dv = vec![0.0f32; rows * v_dim];
                for r in 0..rows {
                    dec.conv_and_norm_step(
                        &raw[r * qkv_dim..(r + 1) * qkv_dim],
                        &mut dq[r * q_len..(r + 1) * q_len],
                        &mut dk[r * q_len..(r + 1) * q_len],
                        &mut dv[r * v_dim..(r + 1) * v_dim],
                    );
                }
                assert_eq!(bits(&dq), bits(&ref_q), "decode q_norm {ctx}");
                assert_eq!(bits(&dk), bits(&ref_k), "decode k_norm {ctx}");
                assert_eq!(bits(&dv), bits(&ref_v), "decode v {ctx}");
                assert_eq!(
                    bits(&dec.state.conv_buf),
                    bits(&ref_state.conv_buf),
                    "decode conv_buf {ctx}"
                );
            }
        }
    }

    #[test]
    fn forward_batch_matches_forward_token_rows_bit_exact() {
        for conv_k in CONV_KS {
            for rows in ROWS {
                let seed = 0xab ^ (conv_k as u64) << 8;
                let mut bat = tiny_layer(seed, conv_k);
                let mut tok = tiny_layer(seed, conv_k);
                let mut g = Lcg(0xfeed + (conv_k * 100 + rows) as u64);
                // A few decode tokens first so conv and recurrent state are non-zero.
                for _ in 0..3 {
                    let x = g.vec(HIDDEN);
                    assert_eq!(bits(&bat.forward_token(&x)), bits(&tok.forward_token(&x)));
                }
                assert!(conv_k == 1 || bat.state.conv_buf.iter().any(|&v| v != 0.0));

                let xs = g.vec(rows * HIDDEN);
                let out_bat = bat.forward_batch(&xs, rows);
                let mut out_tok = Vec::with_capacity(rows * HIDDEN);
                for r in 0..rows {
                    out_tok.extend(tok.forward_token(&xs[r * HIDDEN..(r + 1) * HIDDEN]));
                }

                let ctx = format!("conv_k={conv_k} rows={rows}");
                assert_eq!(bits(&out_bat), bits(&out_tok), "outputs {ctx}");
                assert_eq!(
                    bits(&bat.state.conv_buf),
                    bits(&tok.state.conv_buf),
                    "conv_buf {ctx}"
                );
                assert_eq!(
                    bits(&bat.state.s_state),
                    bits(&tok.state.s_state),
                    "s_state {ctx}"
                );
            }
        }
    }

    /// Decode-size cost of the GDN conv step (`conv_and_norm_step`, the
    /// profiler's `gdn_conv`) at Qwen4's shape (`hk=16, dk=128, hv=32,
    /// dv=128`: `qkv_dim = 8192`, `conv_k = 4`): the libm-SiLU reference vs
    /// the bf16 table, single thread. Median of 3 passes of 1,000 calls, after
    /// building the table. Run with
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib bench_gdn_conv_lut -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_gdn_conv_lut() {
        const CALLS: usize = 1_000;
        let mut layer = layer_with(0xbe_9d1, 4, (16, 128, 32, 128));
        let mut g = Lcg(0xbe_9d2);
        let init = g.vec(layer.state.conv_buf.len());
        layer.state.conv_buf.copy_from_slice(&init);
        let qkv_dim = layer.w.qkv_dim();
        let q_len = layer.w.hk * layer.w.dk;
        let v_dim = layer.w.v_dim();
        let raw: Vec<f32> = g.vec(qkv_dim).into_iter().map(to_bf16).collect();
        let (mut q, mut k, mut v) = (vec![0.0; q_len], vec![0.0; q_len], vec![0.0; v_dim]);
        let _ = silu_lut();
        let median = |f: &mut dyn FnMut()| {
            let mut t: Vec<f64> = (0..3)
                .map(|_| {
                    let s = std::time::Instant::now();
                    for _ in 0..CALLS {
                        f();
                    }
                    s.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            t.sort_by(f64::total_cmp);
            t[1]
        };
        let mut ref_state = layer.state.clone();
        let old = median(&mut || {
            conv_and_norm_step_reference(&layer.w, &mut ref_state, &raw, &mut q, &mut k, &mut v);
            std::hint::black_box((&q, &k, &v));
        });
        let new = median(&mut || {
            layer.conv_and_norm_step(&raw, &mut q, &mut k, &mut v);
            std::hint::black_box((&q, &k, &v));
        });
        for (name, ms) in [("conv_libm", old), ("conv_lut", new)] {
            println!(
                "LUT_BENCH gdn step={name} qkv_dim={qkv_dim} ms_per_{CALLS}={ms:.3} us_per_call={:.2}",
                ms * 1e3 / CALLS as f64
            );
        }
        println!("LUT_BENCH gdn speedup conv={:.2}", old / new);
    }

    /// One GDN head's inputs at `dk x dv`, with `k` L2-normalised and `z`
    /// bf16-rounded (as the layer feeds them).
    struct HeadInputs {
        s_mat: Vec<f32>,
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        z: Vec<f32>,
        norm: Vec<f32>,
    }

    fn head_inputs(seed: &mut u64, dk: usize, dv: usize) -> HeadInputs {
        use crate::qwen4::math::simd_test_vec;
        let mut k = simd_test_vec(seed, dk);
        let kn = k.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
        k.iter_mut().for_each(|v| *v /= kn);
        HeadInputs {
            s_mat: simd_test_vec(seed, dk * dv),
            q: simd_test_vec(seed, dk),
            k,
            v: simd_test_vec(seed, dv),
            z: simd_test_vec(seed, dv).into_iter().map(to_bf16).collect(),
            norm: simd_test_vec(seed, dv),
        }
    }

    /// The AVX2+FMA copy of the GDN head step (decay + `kv_mem`, delta,
    /// update + output, gated norm) gives the baseline's bits for the state
    /// and the output, over several chained steps: Qwen4's `128 x 128` head
    /// and odd sizes.
    #[test]
    fn gdn_head_step_avx2_copy_matches_base_bits() {
        if crate::qwen4::math::simd_test_gate("gdn_head_step") {
            #[cfg(target_arch = "x86_64")]
            {
                let mut seed = 0x9d_0001u64;
                for (dk, dv) in [(128usize, 128usize), (37, 45), (1, 3)] {
                    let h = head_inputs(&mut seed, dk, dv);
                    let (mut s_base, mut s_avx2) = (h.s_mat.clone(), h.s_mat.clone());
                    for step in 0..4 {
                        let (a, b) = (0.3 * step as f32 - 0.5, 0.7 - 0.4 * step as f32);
                        let run = |s: &mut [f32], avx2: bool| {
                            let (mut kv, mut dl, mut o, mut y) =
                                (vec![0.0; dv], vec![0.0; dv], vec![0.0; dv], vec![0.0; dv]);
                            let args = (&h.q[..], &h.k[..], &h.v[..], &h.z[..]);
                            if avx2 {
                                // SAFETY: AVX2 and FMA checked by the gate.
                                unsafe {
                                    gdn_head_step_avx2(
                                        s, args.0, args.1, args.2, args.3, a, b, 0.1, -0.2,
                                        &h.norm, 1e-6, dk, dv, &mut kv, &mut dl, &mut o, &mut y,
                                    )
                                }
                            } else {
                                gdn_head_step_body(
                                    s, args.0, args.1, args.2, args.3, a, b, 0.1, -0.2, &h.norm,
                                    1e-6, dk, dv, &mut kv, &mut dl, &mut o, &mut y,
                                )
                            }
                            (kv, dl, o, y)
                        };
                        let want = run(&mut s_base, false);
                        let got = run(&mut s_avx2, true);
                        let ctx = format!("dk={dk} dv={dv} step={step}");
                        assert_eq!(bits(&s_base), bits(&s_avx2), "state {ctx}");
                        assert_eq!(bits(&want.0), bits(&got.0), "kv_mem {ctx}");
                        assert_eq!(bits(&want.1), bits(&got.1), "delta {ctx}");
                        assert_eq!(bits(&want.2), bits(&got.2), "o {ctx}");
                        assert_eq!(bits(&want.3), bits(&got.3), "y {ctx}");
                    }
                }
            }
        }
    }

    /// The AVX2+FMA copy of the conv + SiLU loop gives the baseline's bits:
    /// Qwen4's `qkv_dim = 8192` at `conv_k = 4`, and odd widths and kernels
    /// (`conv_k = 1` has an empty window).
    #[test]
    fn conv_silu_avx2_copy_matches_base_bits() {
        if crate::qwen4::math::simd_test_gate("gdn_conv_silu") {
            #[cfg(target_arch = "x86_64")]
            {
                use crate::qwen4::math::simd_test_vec;
                let mut seed = 0x9d_0002u64;
                for (qkv_dim, conv_k) in [(8192usize, 4usize), (8191, 4), (37, 2), (37, 1)] {
                    let slots = conv_k - 1;
                    let conv_w = simd_test_vec(&mut seed, qkv_dim * conv_k);
                    let buf = simd_test_vec(&mut seed, slots * qkv_dim);
                    let window: Vec<&[f32]> =
                        buf.chunks_exact(qkv_dim.max(1)).take(slots).collect();
                    let raw = simd_test_vec(&mut seed, qkv_dim);
                    let (mut base, mut avx2) = (vec![0.0; qkv_dim], vec![f32::NAN; qkv_dim]);
                    conv_silu_body(&conv_w, conv_k, &window, &raw, &mut base);
                    // SAFETY: AVX2 and FMA checked by the gate.
                    unsafe { conv_silu_avx2(&conv_w, conv_k, &window, &raw, &mut avx2) };
                    assert_eq!(
                        bits(&base),
                        bits(&avx2),
                        "qkv_dim={qkv_dim} conv_k={conv_k}"
                    );
                }
            }
        }
    }

    /// Per-call cost of the GDN head step (`128 x 128`) and the conv + SiLU
    /// loop (`qkv_dim = 8192`, `conv_k = 4`), baseline vs AVX2 copy, single
    /// thread. Run with
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib bench_simd -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_simd_gdn() {
        use crate::qwen4::math::{simd_bench, simd_test_vec};
        let (dk, dv) = (128usize, 128usize);
        let mut seed = 0x9d_0003u64;
        let h = head_inputs(&mut seed, dk, dv);
        let mut s = h.s_mat.clone();
        let (mut kv, mut dl, mut o, mut y) =
            (vec![0.0; dv], vec![0.0; dv], vec![0.0; dv], vec![0.0; dv]);
        let mut base = || {
            gdn_head_step_body(
                &mut s, &h.q, &h.k, &h.v, &h.z, 0.2, 0.1, 0.1, -0.2, &h.norm, 1e-6, dk, dv,
                &mut kv, &mut dl, &mut o, &mut y,
            );
            std::hint::black_box(&y);
        };
        #[cfg(target_arch = "x86_64")]
        let on = crate::qwen4::math::avx2_fma();
        #[cfg(target_arch = "x86_64")]
        let mut s2 = h.s_mat.clone();
        #[cfg(target_arch = "x86_64")]
        let (mut kv2, mut dl2, mut o2, mut y2) =
            (vec![0.0; dv], vec![0.0; dv], vec![0.0; dv], vec![0.0; dv]);
        #[cfg(target_arch = "x86_64")]
        let mut avx2 = || {
            // SAFETY: only passed to the bench when AVX2 and FMA are present.
            unsafe {
                gdn_head_step_avx2(
                    &mut s2, &h.q, &h.k, &h.v, &h.z, 0.2, 0.1, 0.1, -0.2, &h.norm, 1e-6, dk, dv,
                    &mut kv2, &mut dl2, &mut o2, &mut y2,
                )
            };
            std::hint::black_box(&y2);
        };
        #[cfg(target_arch = "x86_64")]
        let avx2: Option<&mut dyn FnMut()> = if on { Some(&mut avx2) } else { None };
        #[cfg(not(target_arch = "x86_64"))]
        let avx2: Option<&mut dyn FnMut()> = None;
        simd_bench("gdn_head_step_128x128", 20_000, &mut base, avx2);

        let (qkv_dim, conv_k) = (8192usize, 4usize);
        let conv_w = simd_test_vec(&mut seed, qkv_dim * conv_k);
        let buf = simd_test_vec(&mut seed, (conv_k - 1) * qkv_dim);
        let window: Vec<&[f32]> = buf.chunks_exact(qkv_dim).collect();
        let raw = simd_test_vec(&mut seed, qkv_dim);
        let mut out = vec![0.0f32; qkv_dim];
        let _ = silu_lut();
        let mut base = || {
            conv_silu_body(
                &conv_w,
                conv_k,
                &window,
                std::hint::black_box(&raw),
                &mut out,
            );
            std::hint::black_box(&out);
        };
        #[cfg(target_arch = "x86_64")]
        let mut out2 = vec![0.0f32; qkv_dim];
        #[cfg(target_arch = "x86_64")]
        let mut avx2 = || {
            // SAFETY: only passed to the bench when AVX2 and FMA are present.
            unsafe {
                conv_silu_avx2(
                    &conv_w,
                    conv_k,
                    &window,
                    std::hint::black_box(&raw),
                    &mut out2,
                )
            };
            std::hint::black_box(&out2);
        };
        #[cfg(target_arch = "x86_64")]
        let avx2: Option<&mut dyn FnMut()> = if on { Some(&mut avx2) } else { None };
        #[cfg(not(target_arch = "x86_64"))]
        let avx2: Option<&mut dyn FnMut()> = None;
        simd_bench("gdn_conv_silu_8192", 2_000, &mut base, avx2);
    }
}
