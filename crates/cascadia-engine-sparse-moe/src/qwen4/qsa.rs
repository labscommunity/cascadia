//! Qwen Sparse Attention (QSA) + MQA Indexer for Qwen4-35B-A3B.
//!
//! 10 of Qwen4-35B-A3B's 40 layers (`li % 4 == 3`) are QSA layers:
//! - GQA: `Hq = 16`, `Hkv = 2`, `head_dim = 256`, partial RoPE `rot_dim = 64`
//! - Output sigmoid gate from fused `q_proj` (`[Hq * 2 * D, H]`)
//! - Indexer: `4` query heads x `128`, `1` shared key head x `128`, compressed
//!   in complete groups of `4` tokens (`idx_k_pool`), top `budget / 4 = 512`
//!   groups selected beyond `pos >= 2051` + all current incomplete tail tokens.
//! - Lazy-growing BF16 KV cache (`1024 B/tok` K + `1024 B/tok` V + `64 B/tok`
//!   indexer K pool = `2,112 B/tok` = `2.0625 KiB/tok` per QSA layer,
//!   `21,120 B/tok` = `20.625 KiB/tok` total across all 10 QSA layers, **zero
//!   bytes allocated upfront** so a 1M-token context cap costs 0 RAM until
//!   actually used).

use half::bf16;
use rayon::prelude::*;

use crate::dsv4::math::{dot_bf16w, to_bf16};

#[cfg(target_arch = "x86_64")]
use super::math::avx2_fma;
use super::math::{gemma_rmsnorm, sigmoid_lut, RopeCache};
use super::prof;
use super::qlinear::QLinear;

pub struct QsaWeights {
    pub q_proj: QLinear,      // [hq * 2 * head_dim, hidden]
    pub k_proj: QLinear,      // [hkv * head_dim, hidden]
    pub v_proj: QLinear,      // [hkv * head_dim, hidden]
    pub o_proj: QLinear,      // [hidden, hq * head_dim]
    pub q_norm: Vec<f32>,     // [head_dim]
    pub k_norm: Vec<f32>,     // [head_dim]
    pub idx_qk_proj: QLinear, // [(idx_hq + 1) * idx_d, hidden]
    pub idx_q_norm: Vec<f32>, // [idx_d]
    pub idx_k_norm: Vec<f32>, // [idx_d]
    pub hidden_size: usize,
    pub hq: usize,
    pub hkv: usize,
    pub head_dim: usize,
    pub idx_hq: usize,
    pub idx_d: usize,
    pub idx_budget: usize,
    pub idx_compress: usize,
    pub eps: f32,
}

/// Lazy-growing BF16 KV cache + Indexer K group pool for one QSA layer.
#[derive(Clone, Debug)]
pub struct QsaState {
    pub len: usize,
    pub hkv: usize,
    pub head_dim: usize,
    pub idx_d: usize,
    pub idx_compress: usize,
    /// BF16 bits, layout `[pos, kv_head, head_dim]`.
    pub k_cache: Vec<u16>,
    /// BF16 bits, layout `[pos, kv_head, head_dim]`.
    pub v_cache: Vec<u16>,
    /// BF16 bits for completed 4-token groups, layout `[group_idx, idx_d]`.
    pub idx_k_pool: Vec<u16>,
    /// Incomplete group raw `ik` accumulator, layout `[idx_compress, idx_d]`.
    pub idx_group_buf: Vec<f32>,
    pub idx_group_fill: usize,
}

impl QsaState {
    pub fn new(w: &QsaWeights) -> Self {
        Self {
            len: 0,
            hkv: w.hkv,
            head_dim: w.head_dim,
            idx_d: w.idx_d,
            idx_compress: w.idx_compress,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            idx_k_pool: Vec::new(),
            idx_group_buf: vec![0.0f32; w.idx_compress * w.idx_d],
            idx_group_fill: 0,
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.k_cache.clear();
        self.v_cache.clear();
        self.idx_k_pool.clear();
        // Release peak heap memory after very long prompts (e.g. 512K-1M) while
        // keeping a modest warm buffer for normal requests (up to 16K tokens).
        const RETAIN_TOKENS: usize = 16_384;
        let max_kv_cap = RETAIN_TOKENS.saturating_mul(self.hkv * self.head_dim);
        if self.k_cache.capacity() > max_kv_cap {
            self.k_cache.shrink_to(max_kv_cap);
        }
        if self.v_cache.capacity() > max_kv_cap {
            self.v_cache.shrink_to(max_kv_cap);
        }
        let max_pool_cap = (RETAIN_TOKENS / self.idx_compress.max(1)).saturating_mul(self.idx_d);
        if self.idx_k_pool.capacity() > max_pool_cap {
            self.idx_k_pool.shrink_to(max_pool_cap);
        }
        self.idx_group_buf.fill(0.0);
        self.idx_group_fill = 0;
    }

    /// Bytes currently held by this layer's KV cache and indexer pool.
    pub fn bytes_used(&self) -> usize {
        (self.k_cache.len() + self.v_cache.len() + self.idx_k_pool.len()) * 2
            + self.idx_group_buf.len() * 4
    }

    /// Exact steady-state BF16 bytes per token for one QSA layer.
    pub fn bytes_per_token(
        hkv: usize,
        head_dim: usize,
        idx_d: usize,
        idx_compress: usize,
    ) -> usize {
        let kv_bytes = 2 * hkv * head_dim * 2;
        let idx_bytes = (idx_d * 2).div_ceil(idx_compress.max(1));
        kv_bytes + idx_bytes
    }

    fn append_kv(&mut self, k: &[f32], v: &[f32]) {
        let stride = self.hkv * self.head_dim;
        debug_assert_eq!(k.len(), stride);
        debug_assert_eq!(v.len(), stride);
        // Grow in amortized chunks (minimum 256 tokens) to avoid tiny reallocs.
        if self.k_cache.capacity() - self.k_cache.len() < stride {
            let grow = self.len.max(256) * stride;
            self.k_cache.reserve(grow);
            self.v_cache.reserve(grow);
        }
        for &val in k {
            self.k_cache.push(bf16::from_f32(val).to_bits());
        }
        for &val in v {
            self.v_cache.push(bf16::from_f32(val).to_bits());
        }
        self.len += 1;
    }

    fn push_idx_k(
        &mut self,
        ik: &[f32],
        pos: usize,
        idx_k_norm: &[f32],
        eps: f32,
        rope: &RopeCache,
    ) {
        let d = self.idx_d;
        let off = self.idx_group_fill * d;
        self.idx_group_buf[off..off + d].copy_from_slice(ik);
        self.idx_group_fill += 1;
        if self.idx_group_fill == self.idx_compress {
            let inv_c = 1.0 / self.idx_compress as f32;
            let mut mean = vec![0.0f32; d];
            for s in 0..self.idx_compress {
                let row = &self.idx_group_buf[s * d..(s + 1) * d];
                for i in 0..d {
                    mean[i] += row[i];
                }
            }
            for v in mean.iter_mut() {
                *v = to_bf16(*v * inv_c);
            }
            let mut kg = gemma_rmsnorm(&mean, idx_k_norm, eps, None);
            let group_start_pos = pos + 1 - self.idx_compress;
            rope.apply_inplace(&mut kg, group_start_pos);
            for &v in &kg {
                self.idx_k_pool.push(bf16::from_f32(v).to_bits());
            }
            self.idx_group_fill = 0;
        }
    }
}

pub struct QsaLayer {
    pub w: QsaWeights,
    pub state: QsaState,
}

/// Keep the `max_groups` best indexer groups and return them in ascending
/// group order (cache-friendly KV scans). "Best" is descending score with ties
/// broken by the lower group index (matches torch.sort stable=True). Group
/// indices are distinct, so the comparator is a strict total order and a
/// partial selection picks exactly the set a full stable sort would, without
/// sorting every group.
fn top_groups(mut scored: Vec<(usize, f32)>, max_groups: usize) -> Vec<(usize, f32)> {
    if scored.len() > max_groups {
        if max_groups == 0 {
            scored.clear();
        } else {
            scored.select_nth_unstable_by(max_groups - 1, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            scored.truncate(max_groups);
        }
    }
    scored.sort_unstable_by_key(|&(g, _)| g);
    scored
}

/// Query heads per attention task: the divisor `k` of the query heads sharing
/// one KV head (`hq / hkv`) that minimises the busiest thread's work,
/// `k * ceil((hq / k) / threads)` heads, taking the larger `k` on a tie since
/// grouping lets a task load each K/V row once for all its heads. Shapes that
/// are not evenly grouped keep one head per task.
fn heads_per_task(hq: usize, hkv: usize, threads: usize) -> usize {
    if hkv == 0 || hq == 0 || !hq.is_multiple_of(hkv) {
        return 1;
    }
    let groups_per_kv = hq / hkv;
    let threads = threads.max(1);
    (1..=groups_per_kv)
        .filter(|&k| groups_per_kv.is_multiple_of(k))
        .min_by_key(|&k| (k * (hq / k).div_ceil(threads), std::cmp::Reverse(k)))
        .unwrap_or(1)
}

/// Causal attention of `hq` query heads over the bf16 K/V cache rows at
/// `positions` (all of `0..q_count` when `None`), with the output sigmoid gate,
/// on the current rayon pool. Heads that share a KV head are grouped per task
/// by [`heads_per_task`]; see [`attend_head_groups`].
/// `out` is `[hq * d]`; cache rows are laid out `[pos, kv_head, d]`.
#[allow(clippy::too_many_arguments)]
fn attend_heads(
    q: &[f32],
    gate: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    positions: Option<&[usize]>,
    q_count: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    out: &mut [f32],
) {
    let n = heads_per_task(hq, hkv, rayon::current_num_threads());
    attend_head_groups(
        q, gate, k_cache, v_cache, positions, q_count, hq, hkv, d, n, out,
    );
}

/// Most heads per task, and the largest head dim, kept in stack storage.
const STACK_HEADS: usize = 8;
const STACK_HEAD_DIM: usize = 256;

/// Widens bf16 bits to f32 by the exact `<<16` expansion.
#[inline]
fn widen_bf16(src: &[u16], dst: &mut [f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = f32::from_bits((s as u32) << 16);
    }
}

/// [`dot_bf16w`] for a key row already widened by [`widen_bf16`]: the same
/// runtime dispatch, lanes, accumulators, FMAs and reduction tree on each ISA,
/// so the same bits; it only skips widening the row again for every head.
#[inline]
fn dot_widened(k: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature-gated at runtime; both reads are bounded by `n`.
            return unsafe { dot_widened_avx2(k, x) };
        }
    }
    dot_widened_scalar(k, x)
}

/// `dot_bf16w`'s scalar fallback: one left-to-right sum, mul then add.
#[inline]
fn dot_widened_scalar(k: &[f32], x: &[f32]) -> f32 {
    let n = k.len().min(x.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += k[i] * x[i];
    }
    acc
}

/// `dot_bf16w`'s AVX2 kernel with the widen replaced by a plain load: two
/// 8-lane FMA accumulators over 16-wide steps, one more 8-wide step into the
/// first, the same horizontal reduction, then a mul-then-add scalar tail.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_widened_avx2(k: &[f32], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = k.len().min(x.len());
    let (pk, px) = (k.as_ptr(), x.as_ptr());
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pk.add(i)), _mm256_loadu_ps(px.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pk.add(i + 8)),
            _mm256_loadu_ps(px.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pk.add(i)), _mm256_loadu_ps(px.add(i)), acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        total += *pk.add(i) * *px.add(i);
        i += 1;
    }
    total
}

/// [`attend_heads`] with `heads_per_task` consecutive query heads (all on one
/// KV head) per parallel task: the task walks the positions once in order,
/// loads each K/V row once and updates each of its heads in turn with the
/// online softmax, so every head sees the same arithmetic in the same order
/// whatever `heads_per_task` is. `heads_per_task` must divide `hq / hkv`.
#[allow(clippy::too_many_arguments)]
fn attend_head_groups(
    q: &[f32],
    gate: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    positions: Option<&[usize]>,
    q_count: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    heads_per_task: usize,
    out: &mut [f32],
) {
    let scale = (d as f32).sqrt().recip();
    let groups_per_kv = hq / hkv;
    let n = heads_per_task;
    assert_eq!(
        groups_per_kv % n,
        0,
        "heads_per_task {n} must divide {groups_per_kv} query heads per KV head"
    );
    let kv_stride = hkv * d;

    out.par_chunks_exact_mut(n * d)
        .enumerate()
        .for_each(|(task, out_t)| {
            let h0 = task * n;
            let kvh = h0 / groups_per_kv;
            attend_task(
                q, gate, k_cache, v_cache, positions, q_count, d, n, h0, kvh, kv_stride, scale,
                out_t,
            );
        });
}

/// One task of [`attend_head_groups`]: query heads `h0..h0 + n` on KV head
/// `kvh`, written to `out_t` (`[n * d]`). Runs the AVX2+FMA copy when the CPU
/// has it (same source, same bits; see `math::avx2_fma`), which widens the
/// per-element value updates (`acc * corr + v`, `acc += p * v`), the bf16
/// widening and the output gate; the check sits here, once per task.
#[allow(clippy::too_many_arguments)]
fn attend_task(
    q: &[f32],
    gate: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    positions: Option<&[usize]>,
    q_count: usize,
    d: usize,
    n: usize,
    h0: usize,
    kvh: usize,
    kv_stride: usize,
    scale: f32,
    out_t: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA checked just above.
        return unsafe {
            attend_task_avx2(
                q, gate, k_cache, v_cache, positions, q_count, d, n, h0, kvh, kv_stride, scale,
                out_t,
            )
        };
    }
    attend_task_body(
        q, gate, k_cache, v_cache, positions, q_count, d, n, h0, kvh, kv_stride, scale, out_t,
    )
}

/// [`attend_task_body`] compiled for AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_task_avx2(
    q: &[f32],
    gate: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    positions: Option<&[usize]>,
    q_count: usize,
    d: usize,
    n: usize,
    h0: usize,
    kvh: usize,
    kv_stride: usize,
    scale: f32,
    out_t: &mut [f32],
) {
    attend_task_body(
        q, gate, k_cache, v_cache, positions, q_count, d, n, h0, kvh, kv_stride, scale, out_t,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn attend_task_body(
    q: &[f32],
    gate: &[f32],
    k_cache: &[u16],
    v_cache: &[u16],
    positions: Option<&[usize]>,
    q_count: usize,
    d: usize,
    n: usize,
    h0: usize,
    kvh: usize,
    kv_stride: usize,
    scale: f32,
    out_t: &mut [f32],
) {
    let mut m_stack = [f32::NEG_INFINITY; STACK_HEADS];
    let mut l_stack = [0.0f32; STACK_HEADS];
    let mut acc_stack = [0.0f32; STACK_HEADS * STACK_HEAD_DIM];
    let mut kf_stack = [0.0f32; STACK_HEAD_DIM];
    let mut vf_stack = [0.0f32; STACK_HEAD_DIM];
    let (mut m_heap, mut l_heap, mut acc_heap, mut kf_heap, mut vf_heap);
    let (m, l, acc) = if n <= STACK_HEADS && d <= STACK_HEAD_DIM {
        (
            &mut m_stack[..n],
            &mut l_stack[..n],
            &mut acc_stack[..n * d],
        )
    } else {
        m_heap = vec![f32::NEG_INFINITY; n];
        l_heap = vec![0.0f32; n];
        acc_heap = vec![0.0f32; n * d];
        (
            m_heap.as_mut_slice(),
            l_heap.as_mut_slice(),
            acc_heap.as_mut_slice(),
        )
    };
    let (kf, vf) = if d <= STACK_HEAD_DIM {
        (&mut kf_stack[..d], &mut vf_stack[..d])
    } else {
        kf_heap = vec![0.0f32; d];
        vf_heap = vec![0.0f32; d];
        (kf_heap.as_mut_slice(), vf_heap.as_mut_slice())
    };

    // Each K and V row widens to f32 once for all `n` heads; the
    // widening is exact, so every head sees the same values as
    // widening per head did.
    let mut step_token = |t: usize| {
        let kv_base = t * kv_stride + kvh * d;
        widen_bf16(&k_cache[kv_base..kv_base + d], kf);
        widen_bf16(&v_cache[kv_base..kv_base + d], vf);
        for j in 0..n {
            let h = h0 + j;
            let qh = &q[h * d..(h + 1) * d];
            let acc = &mut acc[j * d..(j + 1) * d];
            let score = dot_widened(kf, qh) * scale;
            if score > m[j] {
                let corr = (m[j] - score).exp();
                l[j] = l[j] * corr + 1.0;
                for i in 0..d {
                    acc[i] = acc[i] * corr + vf[i];
                }
                m[j] = score;
            } else {
                let p = (score - m[j]).exp();
                l[j] += p;
                for i in 0..d {
                    acc[i] += p * vf[i];
                }
            }
        }
    };

    if let Some(positions) = positions {
        for &t in positions {
            step_token(t);
        }
    } else {
        for t in 0..q_count {
            step_token(t);
        }
    }

    // `gate` is `q_proj`'s bf16-rounded output: sigmoid from its
    // exact bf16 table.
    let sigmoid = sigmoid_lut();
    for j in 0..n {
        let h = h0 + j;
        let gh = &gate[h * d..(h + 1) * d];
        let acc = &acc[j * d..(j + 1) * d];
        let out_h = &mut out_t[j * d..(j + 1) * d];
        let inv_l = if l[j] > 0.0 { 1.0 / l[j] } else { 0.0 };
        for i in 0..d {
            let a = to_bf16(acc[i] * inv_l);
            out_h[i] = to_bf16(a * sigmoid.get(gh[i]));
        }
    }
}

impl QsaLayer {
    pub fn new(w: QsaWeights) -> Self {
        let state = QsaState::new(&w);
        Self { w, state }
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    /// Run Q/K norms + RoPE + KV append + indexer update + SDPA + sigmoid gate
    /// for one token using pre-projected `qg`, `k_raw`, `v`, and `ik`/`iq_raw`,
    /// writing the gated attention output `[hq * head_dim]` into `attn_gated`.
    #[allow(clippy::too_many_arguments)]
    fn sdpa_step(
        &mut self,
        qg: &[f32],
        k_raw: &[f32],
        v: &[f32],
        iq_raw: Option<&[f32]>,
        ik: &[f32],
        pos: usize,
        rope: &RopeCache,
        attn_gated: &mut [f32],
    ) {
        let w = &self.w;
        assert_eq!(
            self.state.len, pos,
            "qsa position desync: cache has {}, got pos {pos}",
            self.state.len
        );
        // Laps its own timer so decode and batched prefill split the step the
        // same way; callers do not lap QSA_SDPA around it.
        let mut timer = prof::start();

        let hq = w.hq;
        let hkv = w.hkv;
        let d = w.head_dim;
        let q_stride = hq * d;
        let kv_stride = hkv * d;

        let mut q = vec![0.0f32; q_stride];
        let mut gate = vec![0.0f32; q_stride];
        for h in 0..hq {
            let src = &qg[h * 2 * d..(h + 1) * 2 * d];
            let mut qh = gemma_rmsnorm(&src[..d], &w.q_norm, w.eps, None);
            rope.apply_inplace(&mut qh, pos);
            q[h * d..(h + 1) * d].copy_from_slice(&qh);
            gate[h * d..(h + 1) * d].copy_from_slice(&src[d..2 * d]);
        }

        let mut k = vec![0.0f32; kv_stride];
        for h in 0..hkv {
            let mut kh = gemma_rmsnorm(&k_raw[h * d..(h + 1) * d], &w.k_norm, w.eps, None);
            rope.apply_inplace(&mut kh, pos);
            k[h * d..(h + 1) * d].copy_from_slice(&kh);
        }

        self.state.append_kv(&k, v);
        self.state.push_idx_k(ik, pos, &w.idx_k_norm, w.eps, rope);
        prof::lap(prof::QSA_SDPA, &mut timer);

        let q_count = pos + 1;
        let comp_g = q_count / w.idx_compress;
        let max_groups = w.idx_budget / w.idx_compress;

        let selected_positions: Option<Vec<usize>> = if comp_g > max_groups {
            let iq_src = iq_raw.expect("sparse QSA step requires iq_raw");
            let idx_d = w.idx_d;
            let idx_q_rows = w.idx_hq * idx_d;
            let mut iq = vec![0.0f32; idx_q_rows];
            for h in 0..w.idx_hq {
                let mut iqh = gemma_rmsnorm(
                    &iq_src[h * idx_d..(h + 1) * idx_d],
                    &w.idx_q_norm,
                    w.eps,
                    None,
                );
                rope.apply_inplace(&mut iqh, pos);
                iq[h * idx_d..(h + 1) * idx_d].copy_from_slice(&iqh);
            }

            let inv_sqrt_id = (idx_d as f32).sqrt().recip();
            let scored: Vec<(usize, f32)> = (0..comp_g)
                .into_par_iter()
                .map(|g| {
                    let kg = &self.state.idx_k_pool[g * idx_d..(g + 1) * idx_d];
                    let mut s = 0.0f32;
                    for h in 0..w.idx_hq {
                        let iqh = &iq[h * idx_d..(h + 1) * idx_d];
                        let dval = dot_bf16w(kg, iqh);
                        if dval > 0.0 {
                            s += dval;
                        }
                    }
                    (g, s * inv_sqrt_id)
                })
                .collect();
            prof::lap(prof::QSA_SCORE, &mut timer);
            let scored = top_groups(scored, max_groups);

            let tail_start = comp_g * w.idx_compress;
            let mut pos_list =
                Vec::with_capacity(scored.len() * w.idx_compress + (q_count - tail_start));
            for (g, _) in scored {
                let base = g * w.idx_compress;
                for off in 0..w.idx_compress {
                    pos_list.push(base + off);
                }
            }
            for t in tail_start..q_count {
                pos_list.push(t);
            }
            prof::lap(prof::QSA_SELECT, &mut timer);
            Some(pos_list)
        } else {
            None
        };

        attend_heads(
            &q,
            &gate,
            &self.state.k_cache,
            &self.state.v_cache,
            selected_positions.as_deref(),
            q_count,
            hq,
            hkv,
            d,
            attn_gated,
        );
        prof::lap(prof::QSA_SDPA, &mut timer);
    }

    pub fn forward_token(&mut self, x: &[f32], pos: usize, rope: &RopeCache) -> Vec<f32> {
        let hq = self.w.hq;
        let hkv = self.w.hkv;
        let d = self.w.head_dim;
        let q_stride = hq * d;
        let kv_stride = hkv * d;
        let mut t = prof::start();

        let mut qg = vec![0.0f32; hq * 2 * d];
        self.w.q_proj.forward_vec(x, &mut qg, true);

        let mut k_raw = vec![0.0f32; kv_stride];
        self.w.k_proj.forward_vec(x, &mut k_raw, true);

        let mut v = vec![0.0f32; kv_stride];
        self.w.v_proj.forward_vec(x, &mut v, true);

        let q_count = pos + 1;
        let comp_g = q_count / self.w.idx_compress;
        let max_groups = self.w.idx_budget / self.w.idx_compress;
        let idx_q_rows = self.w.idx_hq * self.w.idx_d;

        let mut attn_gated = vec![0.0f32; q_stride];
        if comp_g > max_groups {
            let mut iqk = vec![0.0f32; (self.w.idx_hq + 1) * self.w.idx_d];
            self.w.idx_qk_proj.forward_vec(x, &mut iqk, true);
            prof::lap(prof::QSA_PROJ, &mut t);
            self.sdpa_step(
                &qg,
                &k_raw,
                &v,
                Some(&iqk[..idx_q_rows]),
                &iqk[idx_q_rows..],
                pos,
                rope,
                &mut attn_gated,
            );
        } else {
            let mut ik = vec![0.0f32; self.w.idx_d];
            self.w
                .idx_qk_proj
                .forward_row_slice_vec(idx_q_rows, self.w.idx_d, x, &mut ik, true);
            prof::lap(prof::QSA_PROJ, &mut t);
            self.sdpa_step(&qg, &k_raw, &v, None, &ik, pos, rope, &mut attn_gated);
        }
        // `sdpa_step` timed itself; restart so QSA_OUT is only o_proj.
        t = prof::start();

        let mut out = vec![0.0f32; self.w.hidden_size];
        self.w.o_proj.forward_vec(&attn_gated, &mut out, true);
        prof::lap(prof::QSA_OUT, &mut t);
        out
    }

    /// Batched QSA prefill: tiled multi-token GEMM for Q/K/V/indexer/O
    /// projections, exact sequential KV append + SDPA per token. Bit-exact
    /// with calling `forward_token` for each row sequentially.
    pub fn forward_batch(
        &mut self,
        xs: &[f32],
        base_pos: usize,
        rows: usize,
        rope: &RopeCache,
    ) -> Vec<f32> {
        if rows == 0 {
            return Vec::new();
        }
        if rows == 1 {
            return self.forward_token(xs, base_pos, rope);
        }
        let h_dim = self.w.hidden_size;
        let hq = self.w.hq;
        let hkv = self.w.hkv;
        let d = self.w.head_dim;
        let qg_dim = hq * 2 * d;
        let q_stride = hq * d;
        let kv_stride = hkv * d;
        let mut t = prof::start();

        let mut qg_all = vec![0.0f32; rows * qg_dim];
        self.w.q_proj.forward_batch(xs, rows, &mut qg_all, true);

        let mut k_raw_all = vec![0.0f32; rows * kv_stride];
        self.w.k_proj.forward_batch(xs, rows, &mut k_raw_all, true);

        let mut v_all = vec![0.0f32; rows * kv_stride];
        self.w.v_proj.forward_batch(xs, rows, &mut v_all, true);

        // Split batch at the exact dense -> sparse threshold so dense tokens
        // only compute the 128 `ik` rows (exact match to `forward_token`).
        let max_groups = self.w.idx_budget / self.w.idx_compress;
        let sparse_start_pos = max_groups
            .saturating_add(1)
            .saturating_mul(self.w.idx_compress)
            .saturating_sub(1);
        let split_r = sparse_start_pos.saturating_sub(base_pos).min(rows);
        let idx_q_rows = self.w.idx_hq * self.w.idx_d;
        let idx_d = self.w.idx_d;
        let iqk_dim = (self.w.idx_hq + 1) * idx_d;

        let mut dense_ik = vec![0.0f32; split_r * idx_d];
        if split_r > 0 {
            self.w.idx_qk_proj.forward_row_slice_batch(
                idx_q_rows,
                idx_d,
                &xs[..split_r * h_dim],
                split_r,
                &mut dense_ik,
                true,
            );
        }
        let sparse_rows = rows - split_r;
        let mut sparse_iqk = vec![0.0f32; sparse_rows * iqk_dim];
        if sparse_rows > 0 {
            self.w.idx_qk_proj.forward_batch(
                &xs[split_r * h_dim..],
                sparse_rows,
                &mut sparse_iqk,
                true,
            );
        }
        prof::lap(prof::QSA_PROJ, &mut t);

        let mut attn_gated_all = vec![0.0f32; rows * q_stride];
        for r in 0..rows {
            let pos = base_pos + r;
            let qg = &qg_all[r * qg_dim..(r + 1) * qg_dim];
            let k_raw = &k_raw_all[r * kv_stride..(r + 1) * kv_stride];
            let v = &v_all[r * kv_stride..(r + 1) * kv_stride];
            let out_r = &mut attn_gated_all[r * q_stride..(r + 1) * q_stride];
            if r < split_r {
                let ik = &dense_ik[r * idx_d..(r + 1) * idx_d];
                self.sdpa_step(qg, k_raw, v, None, ik, pos, rope, out_r);
            } else {
                let sr = r - split_r;
                let iqk = &sparse_iqk[sr * iqk_dim..(sr + 1) * iqk_dim];
                self.sdpa_step(
                    qg,
                    k_raw,
                    v,
                    Some(&iqk[..idx_q_rows]),
                    &iqk[idx_q_rows..],
                    pos,
                    rope,
                    out_r,
                );
            }
        }
        // `sdpa_step` timed each row itself; restart so QSA_OUT is only o_proj.
        t = prof::start();

        let mut out_all = vec![0.0f32; rows * h_dim];
        self.w
            .o_proj
            .forward_batch(&attn_gated_all, rows, &mut out_all, true);
        prof::lap(prof::QSA_OUT, &mut t);
        out_all
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::math::sigmoid;

    #[test]
    fn qsa_bytes_per_token_matches_spec() {
        // 10 QSA layers * (2 * 2 * 256 * 2 + 128 * 2 / 4) = 10 * 2,112 = 21,120 B (20.625 KiB)
        let per_layer = QsaState::bytes_per_token(2, 256, 128, 4);
        assert_eq!(per_layer, 2048 + 64);
        assert_eq!(per_layer * 10, 21_120);
    }

    /// The selection `top_groups` replaced: full stable sort, truncate, ascending sort.
    fn top_groups_full_sort(mut scored: Vec<(usize, f32)>, max_groups: usize) -> Vec<(usize, f32)> {
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(max_groups);
        scored.sort_unstable_by_key(|&(g, _)| g);
        scored
    }

    #[test]
    fn top_groups_picks_exactly_what_the_full_sort_picked() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) as u32
        };
        let special = [0.0f32, -0.0, f32::NAN, -f32::NAN, 1.0, -1.0, f32::INFINITY];
        // Score generators: random, heavy exact ties, signed zeros, NaN mixes.
        let mut cases: Vec<(&str, Vec<f32>)> = Vec::new();
        for n in [1usize, 7, 64, 65, 66, 200, 4096] {
            cases.push(("random", (0..n).map(|_| next() as f32 / 1e6).collect()));
            cases.push(("ties", (0..n).map(|_| (next() % 3) as f32).collect()));
            cases.push((
                "zeros",
                (0..n)
                    .map(|_| if next() % 2 == 0 { 0.0 } else { -0.0 })
                    .collect(),
            ));
            cases.push((
                "special",
                (0..n)
                    .map(|_| special[next() as usize % special.len()])
                    .collect(),
            ));
        }
        for (kind, scores) in &cases {
            let n = scores.len();
            let scored: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
            // Also feed the groups in a shuffled order.
            let mut shuffled = scored.clone();
            for i in (1..n).rev() {
                shuffled.swap(i, next() as usize % (i + 1));
            }
            let mut budgets = vec![0, 1, n.saturating_sub(1), n, n + 1, n / 2, 64];
            budgets.dedup();
            for max_groups in budgets {
                for input in [&scored, &shuffled] {
                    let bits = |v: Vec<(usize, f32)>| -> Vec<(usize, u32)> {
                        v.into_iter().map(|(g, s)| (g, s.to_bits())).collect()
                    };
                    let want = bits(top_groups_full_sort(input.clone(), max_groups));
                    let got = bits(top_groups(input.clone(), max_groups));
                    assert_eq!(got, want, "{kind}: n={n} max_groups={max_groups}");
                }
            }
        }
    }

    /// The per-head `attend_heads` as it was before heads were grouped per
    /// task (one task per query head), kept verbatim as the bitwise reference.
    /// Its libm `sigmoid` gate also pins the bf16 sigmoid table the grouped
    /// path uses.
    #[allow(clippy::too_many_arguments)]
    fn attend_heads_per_head_reference(
        q: &[f32],
        gate: &[f32],
        k_cache: &[u16],
        v_cache: &[u16],
        positions: Option<&[usize]>,
        q_count: usize,
        hq: usize,
        hkv: usize,
        d: usize,
        out: &mut [f32],
    ) {
        let scale = (d as f32).sqrt().recip();
        let groups_per_kv = hq / hkv;
        let kv_stride = hkv * d;
        let pos_ref = positions;

        // Parallel SDPA across the 16 query heads + output sigmoid gate.
        out.par_chunks_exact_mut(d)
            .enumerate()
            .for_each(|(h, out_h)| {
                let kvh = h / groups_per_kv;
                let qh = &q[h * d..(h + 1) * d];
                let gh = &gate[h * d..(h + 1) * d];

                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc_stack = [0.0f32; 256];
                let mut acc_heap;
                let acc = if d <= 256 {
                    &mut acc_stack[..d]
                } else {
                    acc_heap = vec![0.0f32; d];
                    acc_heap.as_mut_slice()
                };

                let mut step_token = |t: usize| {
                    let kv_base = t * kv_stride + kvh * d;
                    let kt = &k_cache[kv_base..kv_base + d];
                    let vt = &v_cache[kv_base..kv_base + d];
                    let score = dot_bf16w(kt, qh) * scale;
                    if score > m {
                        let corr = (m - score).exp();
                        l = l * corr + 1.0;
                        for i in 0..d {
                            let vf = f32::from_bits((vt[i] as u32) << 16);
                            acc[i] = acc[i] * corr + vf;
                        }
                        m = score;
                    } else {
                        let p = (score - m).exp();
                        l += p;
                        for i in 0..d {
                            let vf = f32::from_bits((vt[i] as u32) << 16);
                            acc[i] += p * vf;
                        }
                    }
                };

                if let Some(positions) = pos_ref {
                    for &t in positions {
                        step_token(t);
                    }
                } else {
                    for t in 0..q_count {
                        step_token(t);
                    }
                }

                let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                for i in 0..d {
                    let a = to_bf16(acc[i] * inv_l);
                    out_h[i] = to_bf16(a * sigmoid(gh[i]));
                }
            });
    }

    /// `attend_head_groups` as it was before each K/V row was widened once per
    /// group (every head widened both rows again), kept verbatim as the
    /// bench baseline.
    #[allow(clippy::too_many_arguments)]
    fn attend_head_groups_widening_per_head(
        q: &[f32],
        gate: &[f32],
        k_cache: &[u16],
        v_cache: &[u16],
        positions: Option<&[usize]>,
        q_count: usize,
        hq: usize,
        hkv: usize,
        d: usize,
        heads_per_task: usize,
        out: &mut [f32],
    ) {
        let scale = (d as f32).sqrt().recip();
        let groups_per_kv = hq / hkv;
        let n = heads_per_task;
        assert_eq!(
            groups_per_kv % n,
            0,
            "heads_per_task {n} must divide {groups_per_kv} query heads per KV head"
        );
        let kv_stride = hkv * d;

        out.par_chunks_exact_mut(n * d)
            .enumerate()
            .for_each(|(task, out_t)| {
                let h0 = task * n;
                let kvh = h0 / groups_per_kv;

                let mut m_stack = [f32::NEG_INFINITY; STACK_HEADS];
                let mut l_stack = [0.0f32; STACK_HEADS];
                let mut acc_stack = [0.0f32; STACK_HEADS * STACK_HEAD_DIM];
                let (mut m_heap, mut l_heap, mut acc_heap);
                let (m, l, acc) = if n <= STACK_HEADS && d <= STACK_HEAD_DIM {
                    (
                        &mut m_stack[..n],
                        &mut l_stack[..n],
                        &mut acc_stack[..n * d],
                    )
                } else {
                    m_heap = vec![f32::NEG_INFINITY; n];
                    l_heap = vec![0.0f32; n];
                    acc_heap = vec![0.0f32; n * d];
                    (
                        m_heap.as_mut_slice(),
                        l_heap.as_mut_slice(),
                        acc_heap.as_mut_slice(),
                    )
                };

                let mut step_token = |t: usize| {
                    let kv_base = t * kv_stride + kvh * d;
                    let kt = &k_cache[kv_base..kv_base + d];
                    let vt = &v_cache[kv_base..kv_base + d];
                    for j in 0..n {
                        let h = h0 + j;
                        let qh = &q[h * d..(h + 1) * d];
                        let acc = &mut acc[j * d..(j + 1) * d];
                        let score = dot_bf16w(kt, qh) * scale;
                        if score > m[j] {
                            let corr = (m[j] - score).exp();
                            l[j] = l[j] * corr + 1.0;
                            for i in 0..d {
                                let vf = f32::from_bits((vt[i] as u32) << 16);
                                acc[i] = acc[i] * corr + vf;
                            }
                            m[j] = score;
                        } else {
                            let p = (score - m[j]).exp();
                            l[j] += p;
                            for i in 0..d {
                                let vf = f32::from_bits((vt[i] as u32) << 16);
                                acc[i] += p * vf;
                            }
                        }
                    }
                };

                if let Some(positions) = positions {
                    for &t in positions {
                        step_token(t);
                    }
                } else {
                    for t in 0..q_count {
                        step_token(t);
                    }
                }

                // `gate` is `q_proj`'s bf16-rounded output: sigmoid from its
                // exact bf16 table.
                let sigmoid = sigmoid_lut();
                for j in 0..n {
                    let h = h0 + j;
                    let gh = &gate[h * d..(h + 1) * d];
                    let acc = &acc[j * d..(j + 1) * d];
                    let out_h = &mut out_t[j * d..(j + 1) * d];
                    let inv_l = if l[j] > 0.0 { 1.0 / l[j] } else { 0.0 };
                    for i in 0..d {
                        let a = to_bf16(acc[i] * inv_l);
                        out_h[i] = to_bf16(a * sigmoid.get(gh[i]));
                    }
                }
            });
    }

    /// Deterministic generator for the attention tests.
    struct AttnRng(u64);

    impl AttnRng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 32) as u32
        }

        /// Uniform in `[-1, 1)`.
        fn unit(&mut self) -> f32 {
            (self.next_u32() >> 8) as f32 / 8_388_608.0 - 1.0
        }

        fn f32s(&mut self, n: usize, mag: f32) -> Vec<f32> {
            (0..n).map(|_| self.unit() * mag).collect()
        }

        fn bf16s(&mut self, n: usize, mag: f32) -> Vec<u16> {
            (0..n)
                .map(|_| bf16::from_f32(self.unit() * mag).to_bits())
                .collect()
        }

        /// A production-shaped selection over `q_count` positions: `groups`
        /// distinct random groups of `compress`, ascending, then the tail.
        fn selection(&mut self, q_count: usize, groups: usize, compress: usize) -> Vec<usize> {
            let comp_g = q_count / compress;
            assert!(comp_g > groups);
            let mut picked = vec![false; comp_g];
            let mut left = groups;
            while left > 0 {
                let g = self.next_u32() as usize % comp_g;
                if !picked[g] {
                    picked[g] = true;
                    left -= 1;
                }
            }
            let mut pos = Vec::with_capacity(groups * compress + compress);
            for (g, _) in picked.iter().enumerate().filter(|(_, &p)| p) {
                pos.extend(g * compress..(g + 1) * compress);
            }
            pos.extend(comp_g * compress..q_count);
            pos
        }
    }

    fn f32_bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// `dot_bf16w`'s scalar fallback, copied so the scalar mirror is checked
    /// on hosts where `dot_bf16w` itself takes the AVX2 kernel.
    fn dot_bf16w_scalar_copy(w: &[u16], x: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for (&wk, &xk) in w.iter().zip(x) {
            acc += f32::from_bits((wk as u32) << 16) * xk;
        }
        acc
    }

    #[test]
    fn widened_dot_matches_dot_bf16w_bitwise_on_every_available_isa() {
        let mut rng = AttnRng(0xd07_b16f_0a11_15a5);
        // d=256, odd lengths around the 8- and 16-lane steps, and a long row.
        let lens = [
            256usize, 1, 3, 7, 9, 15, 17, 23, 31, 33, 127, 255, 257, 1_023,
        ];
        for &len in &lens {
            for rep in 0..64 {
                // Mixed magnitudes so the sums round differently per order.
                let mag = [1.0f32, 1e-3, 37.0, 1e4][rep % 4];
                let mut kw = rng.bf16s(len, mag);
                if rep % 8 == 7 {
                    // signed zero and a subnormal-range bf16
                    kw[0] = 0x8000;
                    kw[len - 1] = 0x0001;
                }
                let q = rng.f32s(len, 2.0);
                let mut kf = vec![f32::NAN; len];
                widen_bf16(&kw, &mut kf);
                let want = dot_bf16w(&kw, &q).to_bits();
                let ctx = format!("len={len} rep={rep}");
                assert_eq!(dot_widened(&kf, &q).to_bits(), want, "dispatched {ctx}");
                assert_eq!(
                    dot_widened_scalar(&kf, &q).to_bits(),
                    dot_bf16w_scalar_copy(&kw, &q).to_bits(),
                    "scalar {ctx}"
                );
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: feature-gated at runtime.
                    let got = unsafe { dot_widened_avx2(&kf, &q) };
                    assert_eq!(got.to_bits(), want, "avx2 {ctx}");
                } else {
                    assert_eq!(dot_widened_scalar(&kf, &q).to_bits(), want, "scalar {ctx}");
                }
                #[cfg(not(target_arch = "x86_64"))]
                assert_eq!(dot_widened_scalar(&kf, &q).to_bits(), want, "scalar {ctx}");
            }
        }
    }

    #[test]
    fn heads_per_task_balances_the_threads() {
        // Qwen4: 16 query heads on 2 KV heads, so k in {1, 2, 4, 8}; the
        // busiest thread does k * ceil((16 / k) / threads) heads.
        let want: [(usize, usize); 19] = [
            (0, 8), // as 1 thread: 16 heads whatever k, larger k wins
            (1, 8),
            (2, 8), // 8 = 8 = 8 = 8
            (3, 2), // k=1: 6, k=2: 6, k=4: 8, k=8: 8
            (4, 4), // 4, 4, 4, 8
            (5, 4), // 4, 4, 4, 8
            (6, 1), // 3, 4, 4, 8
            (7, 1), // 3, 4, 4, 8
            (8, 2), // 2, 2, 4, 8
            (9, 2), // 2, 2, 4, 8 (likewise up to 15)
            (10, 2),
            (11, 2),
            (12, 2),
            (13, 2),
            (14, 2),
            (15, 2),
            (16, 1), // 1, 2, 4, 8
            (17, 1),
            (32, 1),
        ];
        for (threads, k) in want {
            assert_eq!(heads_per_task(16, 2, threads), k, "threads={threads}");
        }
        // Brute force: the pick has the least busiest-thread work of every
        // divisor and is the largest divisor with that work.
        for (hq, hkv) in [(16usize, 2usize), (12, 1), (32, 2), (8, 8)] {
            let per_kv = hq / hkv;
            for threads in 0..=40usize {
                let t = threads.max(1);
                let cost = |k: usize| k * (hq / k).div_ceil(t);
                let got = heads_per_task(hq, hkv, threads);
                assert!(per_kv % got == 0, "hq={hq} hkv={hkv} threads={threads}");
                for k in (1..=per_kv).filter(|k| per_kv % k == 0) {
                    assert!(
                        cost(got) < cost(k) || (cost(got) == cost(k) && got >= k),
                        "hq={hq} hkv={hkv} threads={threads}: picked {got}, {k} is better"
                    );
                }
            }
        }
        // Uneven or degenerate shapes keep one head per task.
        assert_eq!(heads_per_task(15, 2, 4), 1);
        assert_eq!(heads_per_task(16, 0, 4), 1);
        assert_eq!(heads_per_task(0, 2, 4), 1);
    }

    #[test]
    fn grouped_attention_heads_match_original_per_head_attention_bitwise() {
        let mut rng = AttnRng(0x51a5_0bad_cafe_f00d);
        // (query heads, KV heads, head_dim, history, sparse): odd short dense
        // at both head dims, sparse past the 512-group budget with a 3-token
        // tail at both, then the heap fallback: head_dim 320 > 256, and 16
        // query heads per KV head so heads_per_task=16 > 8.
        for (hq, hkv, d, q_count, sparse) in [
            (16usize, 2usize, 64usize, 37usize, false),
            (16, 2, 256, 300, false),
            (16, 2, 64, 2_603, true),
            (16, 2, 256, 2_603, true),
            (16, 2, 320, 37, false),
            (16, 2, 320, 2_603, true),
            (32, 2, 64, 37, false),
            (32, 2, 64, 2_603, true),
        ] {
            let kv_len = q_count * hkv * d;
            let k = rng.bf16s(kv_len, 1.0);
            let v = rng.bf16s(kv_len, 1.0);
            let q = rng.f32s(hq * d, 2.0);
            // bf16 like `q_proj`'s rounded output, which the gate is.
            let gate: Vec<f32> = rng.f32s(hq * d, 4.0).into_iter().map(to_bf16).collect();
            let sel = sparse.then(|| rng.selection(q_count, 512, 4));
            let mut want = vec![0.0f32; hq * d];
            attend_heads_per_head_reference(
                &q,
                &gate,
                &k,
                &v,
                sel.as_deref(),
                q_count,
                hq,
                hkv,
                d,
                &mut want,
            );
            for n in [1usize, 2, 4, 8, 16]
                .into_iter()
                .filter(|n| (hq / hkv) % n == 0)
            {
                let mut got = vec![f32::NAN; hq * d];
                attend_head_groups(
                    &q,
                    &gate,
                    &k,
                    &v,
                    sel.as_deref(),
                    q_count,
                    hq,
                    hkv,
                    d,
                    n,
                    &mut got,
                );
                assert_eq!(
                    f32_bits(&got),
                    f32_bits(&want),
                    "hq={hq} d={d} q_count={q_count} sparse={sparse} heads_per_task={n}"
                );
            }
            let mut got = vec![f32::NAN; hq * d];
            attend_heads(
                &q,
                &gate,
                &k,
                &v,
                sel.as_deref(),
                q_count,
                hq,
                hkv,
                d,
                &mut got,
            );
            assert_eq!(
                f32_bits(&got),
                f32_bits(&want),
                "hq={hq} d={d} q_count={q_count} sparse={sparse} auto heads_per_task"
            );
        }
    }

    /// Per-row cost of QSA's attention step (`attend_heads`, the profiler's
    /// `qsa_sdpa`) at each heads-per-task grouping and the one `attend_heads`
    /// picks, against the original one-task-per-head loop, at Qwen4's shape on
    /// random bf16 K/V, on the production rayon pool. Each of 64 rows runs 10
    /// layers, each with its own fresh production-shaped selection (512 groups
    /// of 4 + tail); the time is the median of 3 timed passes after a warm-up
    /// pass:
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib qsa_attend_heads_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn qsa_attend_heads_bench() {
        use std::time::Instant;
        const ROWS: usize = 64;
        const LAYERS: usize = 10;
        let (hq, hkv, d) = (16usize, 2usize, 256usize);
        crate::init_thread_pool();
        let (mask, why) = crate::qwen4::moe::tests::bench_pin_mask();
        let threads = rayon::current_num_threads();
        let auto = heads_per_task(hq, hkv, threads);
        println!(
            "QSA_HEADS_BENCH threads={threads} auto_heads_per_task={auto} pin_mask={} reason={why} RAYON_NUM_THREADS={}",
            mask.map_or("none".to_string(), |m| format!("{m:#x}")),
            std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
        );
        let mut rng = AttnRng(0x0b5e_55ed_d00d_1234);
        for (hist, sparse) in [(2_048usize, false), (4_096, true), (30_000, true)] {
            let kv_len = hist * hkv * d;
            let k = rng.bf16s(kv_len, 1.0);
            let v = rng.bf16s(kv_len, 1.0);
            let calls = ROWS * LAYERS;
            let qs: Vec<Vec<f32>> = (0..calls).map(|_| rng.f32s(hq * d, 2.0)).collect();
            let gates: Vec<Vec<f32>> = (0..calls)
                .map(|_| rng.f32s(hq * d, 4.0).into_iter().map(to_bf16).collect())
                .collect();
            let sels: Vec<Option<Vec<usize>>> = (0..calls)
                .map(|_| sparse.then(|| rng.selection(hist, 512, 4)))
                .collect();
            let mut want = vec![f32::NAN; calls * hq * d];
            let mut got = vec![f32::NAN; calls * hq * d];
            // None: the original per-head reference; Some(0): `attend_heads`
            // (auto); Some(n): forced n heads per task; Some(usize::MAX): the
            // grouped path before row widening, at the auto group size.
            for variant in [
                None,
                Some(1usize),
                Some(2),
                Some(4),
                Some(8),
                Some(usize::MAX),
                Some(0),
            ] {
                let pass = |dst: &mut [f32]| -> f64 {
                    let t = Instant::now();
                    for (c, out) in dst.chunks_exact_mut(hq * d).enumerate() {
                        let sel = sels[c].as_deref();
                        let (q, g) = (&qs[c], &gates[c]);
                        match variant {
                            None => attend_heads_per_head_reference(
                                q, g, &k, &v, sel, hist, hq, hkv, d, out,
                            ),
                            Some(0) => attend_heads(q, g, &k, &v, sel, hist, hq, hkv, d, out),
                            Some(usize::MAX) => attend_head_groups_widening_per_head(
                                q, g, &k, &v, sel, hist, hq, hkv, d, auto, out,
                            ),
                            Some(n) => {
                                attend_head_groups(q, g, &k, &v, sel, hist, hq, hkv, d, n, out)
                            }
                        }
                    }
                    t.elapsed().as_secs_f64() * 1e3 / ROWS as f64
                };
                let dst = if variant.is_none() {
                    &mut want
                } else {
                    &mut got
                };
                dst.fill(f32::NAN);
                pass(dst);
                let mut ms: Vec<f64> = (0..3).map(|_| pass(dst)).collect();
                ms.sort_by(f64::total_cmp);
                let name = match variant {
                    None => "original_per_head".to_string(),
                    Some(0) => format!("auto({auto})"),
                    Some(usize::MAX) => format!("widening_per_head({auto})"),
                    Some(n) => n.to_string(),
                };
                let equal = variant.is_none() || f32_bits(&got) == f32_bits(&want);
                println!(
                    "QSA_HEADS_BENCH hist={hist} sparse={sparse} heads_per_task={name} ms_per_row={:.3} (10 layers; min {:.3} max {:.3}) bitwise_equal={equal}",
                    ms[1], ms[0], ms[2]
                );
            }
        }
        println!("QSA_HEADS_BENCH_DONE");
    }

    /// Inputs for one `attend_task`: `hq` query heads on `hkv` KV heads of
    /// width `d`, `tokens` cached K/V rows (bf16), bf16-rounded gate.
    struct TaskInputs {
        q: Vec<f32>,
        gate: Vec<f32>,
        k: Vec<u16>,
        v: Vec<u16>,
    }

    fn task_inputs(seed: &mut u64, hq: usize, hkv: usize, d: usize, tokens: usize) -> TaskInputs {
        use crate::qwen4::math::simd_test_vec;
        let bf = |v: Vec<f32>| -> Vec<u16> {
            v.into_iter()
                .map(|x| (to_bf16(x).to_bits() >> 16) as u16)
                .collect()
        };
        TaskInputs {
            q: simd_test_vec(seed, hq * d),
            gate: simd_test_vec(seed, hq * d)
                .into_iter()
                .map(to_bf16)
                .collect(),
            k: bf(simd_test_vec(seed, tokens * hkv * d)),
            v: bf(simd_test_vec(seed, tokens * hkv * d)),
        }
    }

    /// The AVX2+FMA copy of one attention task (K/V widening, online-softmax
    /// value updates, output gate) gives the baseline's bits: Qwen4's
    /// `d = 256` with 16 query heads on 2 KV heads at every heads-per-task,
    /// all positions and a sparse subset, and odd sizes.
    #[test]
    fn attend_task_avx2_copy_matches_base_bits() {
        if crate::qwen4::math::simd_test_gate("qsa_attend_task") {
            #[cfg(target_arch = "x86_64")]
            {
                let mut seed = 0x05a_0001u64;
                for (hq, hkv, d, tokens, n) in [
                    (16usize, 2usize, 256usize, 97usize, 1usize),
                    (16, 2, 256, 97, 4),
                    (16, 2, 256, 97, 8),
                    (3, 1, 37, 11, 3),
                    (2, 2, 5, 1, 1),
                ] {
                    let t = task_inputs(&mut seed, hq, hkv, d, tokens);
                    let picked: Vec<usize> = (0..tokens).filter(|i| i % 3 != 1).collect();
                    let scale = (d as f32).sqrt().recip();
                    let groups_per_kv = hq / hkv;
                    for positions in [None, Some(&picked[..])] {
                        for h0 in (0..hq).step_by(n) {
                            let kvh = h0 / groups_per_kv;
                            let (mut base, mut avx2) = (vec![0.0; n * d], vec![f32::NAN; n * d]);
                            attend_task_body(
                                &t.q,
                                &t.gate,
                                &t.k,
                                &t.v,
                                positions,
                                tokens,
                                d,
                                n,
                                h0,
                                kvh,
                                hkv * d,
                                scale,
                                &mut base,
                            );
                            // SAFETY: AVX2 and FMA checked by the gate.
                            unsafe {
                                attend_task_avx2(
                                    &t.q,
                                    &t.gate,
                                    &t.k,
                                    &t.v,
                                    positions,
                                    tokens,
                                    d,
                                    n,
                                    h0,
                                    kvh,
                                    hkv * d,
                                    scale,
                                    &mut avx2,
                                )
                            };
                            assert_eq!(
                                base.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                avx2.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                                "hq={hq} hkv={hkv} d={d} tokens={tokens} n={n} h0={h0} \
                             sparse={}",
                                positions.is_some()
                            );
                        }
                    }
                }
            }
        }
    }

    /// Per-call cost of one attention task at Qwen4's decode shape (`d = 256`,
    /// 4 heads on one KV head, 1,024 cached positions), baseline vs AVX2
    /// copy, single thread. Run with
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib bench_simd -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_simd_qsa() {
        use crate::qwen4::math::simd_bench;
        let (hq, hkv, d, tokens, n) = (16usize, 2usize, 256usize, 1024usize, 4usize);
        let mut seed = 0x05a_0002u64;
        let t = task_inputs(&mut seed, hq, hkv, d, tokens);
        let scale = (d as f32).sqrt().recip();
        let _ = sigmoid_lut();
        let mut out = vec![0.0f32; n * d];
        let mut base = || {
            attend_task_body(
                std::hint::black_box(&t.q),
                &t.gate,
                &t.k,
                &t.v,
                None,
                tokens,
                d,
                n,
                0,
                0,
                hkv * d,
                scale,
                &mut out,
            );
            std::hint::black_box(&out);
        };
        #[cfg(target_arch = "x86_64")]
        let mut out2 = vec![0.0f32; n * d];
        #[cfg(target_arch = "x86_64")]
        let mut avx2 = || {
            // SAFETY: only passed to the bench when AVX2 and FMA are present.
            unsafe {
                attend_task_avx2(
                    std::hint::black_box(&t.q),
                    &t.gate,
                    &t.k,
                    &t.v,
                    None,
                    tokens,
                    d,
                    n,
                    0,
                    0,
                    hkv * d,
                    scale,
                    &mut out2,
                )
            };
            std::hint::black_box(&out2);
        };
        #[cfg(target_arch = "x86_64")]
        let avx2: Option<&mut dyn FnMut()> = if crate::qwen4::math::avx2_fma() {
            Some(&mut avx2)
        } else {
            None
        };
        #[cfg(not(target_arch = "x86_64"))]
        let avx2: Option<&mut dyn FnMut()> = None;
        simd_bench("qsa_attend_task_d256_h4_t1024", 500, &mut base, avx2);
    }
}
