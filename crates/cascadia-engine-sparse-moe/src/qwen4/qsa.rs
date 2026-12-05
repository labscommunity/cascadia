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

use crate::dsv4::math::{dot_bf16w, linear_bf16_w, to_bf16};

use super::math::{gemma_rmsnorm, sigmoid, RopeCache};

pub struct QsaWeights {
    pub q_proj: Vec<u16>,      // [hq * 2 * head_dim, hidden] bf16
    pub k_proj: Vec<u16>,      // [hkv * head_dim, hidden] bf16
    pub v_proj: Vec<u16>,      // [hkv * head_dim, hidden] bf16
    pub o_proj: Vec<u16>,      // [hidden, hq * head_dim] bf16
    pub q_norm: Vec<f32>,      // [head_dim]
    pub k_norm: Vec<f32>,      // [head_dim]
    pub idx_qk_proj: Vec<u16>, // [(idx_hq + 1) * idx_d, hidden] bf16
    pub idx_q_norm: Vec<f32>,  // [idx_d]
    pub idx_k_norm: Vec<f32>,  // [idx_d]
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

impl QsaLayer {
    pub fn new(w: QsaWeights) -> Self {
        let state = QsaState::new(&w);
        Self { w, state }
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }

    pub fn forward_token(&mut self, x: &[f32], pos: usize, rope: &RopeCache) -> Vec<f32> {
        let w = &self.w;
        assert_eq!(
            self.state.len, pos,
            "qsa position desync: cache has {}, got pos {pos}",
            self.state.len
        );

        let hq = w.hq;
        let hkv = w.hkv;
        let d = w.head_dim;
        let q_stride = hq * d;
        let kv_stride = hkv * d;

        let mut qg = vec![0.0f32; hq * 2 * d];
        linear_bf16_w(x, &w.q_proj, hq * 2 * d, w.hidden_size, &mut qg);

        let mut q = vec![0.0f32; q_stride];
        let mut gate = vec![0.0f32; q_stride];
        for h in 0..hq {
            let src = &qg[h * 2 * d..(h + 1) * 2 * d];
            let mut qh = gemma_rmsnorm(&src[..d], &w.q_norm, w.eps, None);
            rope.apply_inplace(&mut qh, pos);
            q[h * d..(h + 1) * d].copy_from_slice(&qh);
            gate[h * d..(h + 1) * d].copy_from_slice(&src[d..2 * d]);
        }

        let mut k_raw = vec![0.0f32; kv_stride];
        linear_bf16_w(x, &w.k_proj, kv_stride, w.hidden_size, &mut k_raw);
        let mut k = vec![0.0f32; kv_stride];
        for h in 0..hkv {
            let mut kh = gemma_rmsnorm(&k_raw[h * d..(h + 1) * d], &w.k_norm, w.eps, None);
            rope.apply_inplace(&mut kh, pos);
            k[h * d..(h + 1) * d].copy_from_slice(&kh);
        }

        let mut v = vec![0.0f32; kv_stride];
        linear_bf16_w(x, &w.v_proj, kv_stride, w.hidden_size, &mut v);

        self.state.append_kv(&k, &v);

        // Maintain exact indexer K pool on EVERY token (only projects the 128
        // `ik` rows below the sparse threshold; projects full `iq + ik` once
        // `comp_g > max_groups`).
        let q_count = pos + 1;
        let comp_g = q_count / w.idx_compress;
        let max_groups = w.idx_budget / w.idx_compress;
        let idx_q_rows = w.idx_hq * w.idx_d;

        let iq_opt = if comp_g > max_groups {
            let mut iqk = vec![0.0f32; (w.idx_hq + 1) * w.idx_d];
            linear_bf16_w(
                x,
                &w.idx_qk_proj,
                (w.idx_hq + 1) * w.idx_d,
                w.hidden_size,
                &mut iqk,
            );
            let ik = &iqk[idx_q_rows..idx_q_rows + w.idx_d];
            self.state.push_idx_k(ik, pos, &w.idx_k_norm, w.eps, rope);

            let mut iq = vec![0.0f32; idx_q_rows];
            for h in 0..w.idx_hq {
                let mut iqh = gemma_rmsnorm(
                    &iqk[h * w.idx_d..(h + 1) * w.idx_d],
                    &w.idx_q_norm,
                    w.eps,
                    None,
                );
                rope.apply_inplace(&mut iqh, pos);
                iq[h * w.idx_d..(h + 1) * w.idx_d].copy_from_slice(&iqh);
            }
            Some(iq)
        } else {
            // Fast path below sparse threshold: only project the tail `ik` rows.
            let ik_w = &w.idx_qk_proj[idx_q_rows * w.hidden_size..];
            let mut ik = vec![0.0f32; w.idx_d];
            linear_bf16_w(x, ik_w, w.idx_d, w.hidden_size, &mut ik);
            self.state.push_idx_k(&ik, pos, &w.idx_k_norm, w.eps, rope);
            None
        };

        // Select attending positions: either dense `0..q_count` (exact shortcut
        // when `comp_g <= max_groups`) or top-`max_groups` complete groups +
        // incomplete tail `[comp_g * idx_compress .. q_count)`.
        let selected_positions: Option<Vec<usize>> = iq_opt.map(|iq| {
            let idx_d = w.idx_d;
            let inv_sqrt_id = (idx_d as f32).sqrt().recip();
            let mut scored: Vec<(usize, f32)> = (0..comp_g)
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
            // Descending score, stable tie-break by lower group index (matches torch.sort stable=True).
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scored.truncate(max_groups);
            // Sort chosen group indices ascending for cache-friendly KV scans.
            scored.sort_unstable_by_key(|&(g, _)| g);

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
            pos_list
        });

        let scale = (d as f32).sqrt().recip();
        let groups_per_kv = hq / hkv;
        let k_cache = &self.state.k_cache;
        let v_cache = &self.state.v_cache;
        let pos_ref = selected_positions.as_deref();

        // Parallel SDPA across the 16 query heads + output sigmoid gate.
        let mut attn_gated = vec![0.0f32; q_stride];
        attn_gated
            .par_chunks_exact_mut(d)
            .enumerate()
            .for_each(|(h, out_h)| {
                let kvh = h / groups_per_kv;
                let qh = &q[h * d..(h + 1) * d];
                let gh = &gate[h * d..(h + 1) * d];

                // Online softmax over either dense `0..q_count` or sparse `pos_ref`.
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; d];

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

        let mut out = vec![0.0f32; w.hidden_size];
        linear_bf16_w(&attn_gated, &w.o_proj, w.hidden_size, q_stride, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qsa_bytes_per_token_matches_spec() {
        // 10 QSA layers * (2 * 2 * 256 * 2 + 128 * 2 / 4) = 10 * 2,112 = 21,120 B (20.625 KiB)
        let per_layer = QsaState::bytes_per_token(2, 256, 128, 4);
        assert_eq!(per_layer, 2048 + 64);
        assert_eq!(per_layer * 10, 21_120);
    }
}
