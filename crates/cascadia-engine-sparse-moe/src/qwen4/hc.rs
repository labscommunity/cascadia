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

#[cfg(target_arch = "x86_64")]
use crate::dsv4::math::bf16_rows_avx2;
use crate::dsv4::math::{bf16_gemv_rows_default, dot_bf16w, linear_bf16_w, to_bf16};

#[cfg(target_arch = "x86_64")]
use super::math::avx2_fma;
use super::math::{gemma_rmsnorm, sigmoid_lut, silu_lut};
use super::qlinear::bf16_gemm_raw;

/// Serial [`linear_bf16_w`]: the same per-output expression as its default
/// (untiled) path, without the parallel region. Only valid while
/// [`bf16_gemv_rows_default`] is true.
fn linear_bf16_w_serial(x: &[f32], w: &[u16], out_dim: usize, in_dim: usize, y: &mut [f32]) {
    assert_eq!(x.len(), in_dim);
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(y.len(), out_dim);
    for (o, yy) in y.iter_mut().enumerate() {
        *yy = to_bf16(dot_bf16w(&w[o * in_dim..(o + 1) * in_dim], x));
    }
}

/// Rows per `bf16_rows_avx2` tile in [`HcBlock::mix`].
const MIX_ROWS: usize = 8;
/// Down-projection output rows per parallel task in [`HcBlock::mix`].
const MIX_DOWN_CHUNK: usize = 8;
/// Mix columns (each `hc_count` up-projection rows) per parallel task in
/// [`HcBlock::mix`].
const MIX_UP_CHUNK: usize = 32;

/// `y[r] = to_bf16(dot_bf16w(row r of w, x))` for each of `y.len()` rows
/// (`x.len()` long) of `w`, serially: [`linear_bf16_w`]'s default path per
/// output. With `simd` (AVX2+FMA present; the caller checks) and `R > 1`,
/// full tiles of `R` rows run `bf16_rows_avx2`, the same per-row arithmetic
/// as `dot_bf16w_avx2`, which `dot_bf16w` picks on such a CPU (it has no
/// AVX-512 variant; if one is added, this must not take the tile path there).
#[inline]
fn bf16_rows<const R: usize>(w: &[u16], x: &[f32], y: &mut [f32], simd: bool) {
    let n = x.len();
    assert_eq!(w.len(), y.len() * n);
    #[cfg(target_arch = "x86_64")]
    let done = if simd && R > 1 {
        let full = y.len() / R * R;
        for (t, yt) in y[..full].chunks_exact_mut(R).enumerate() {
            // SAFETY: the caller passes `simd` only with AVX2+FMA; the slice
            // is exactly `R` rows of `n`, and `yt` is `R` long.
            unsafe { bf16_rows_avx2::<R>(&w[t * R * n..(t + 1) * R * n], x, yt) };
        }
        full
    } else {
        0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = simd;
        0
    };
    for (r, yy) in y.iter_mut().enumerate().skip(done) {
        *yy = to_bf16(dot_bf16w(&w[r * n..(r + 1) * n], x));
    }
}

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
    ///
    /// Runs [`Self::mix_fused`] (two parallel regions; see there) on its
    /// default path. When `CASCADIA_BF16_GEMV_ROWS` selects a tiled GEMV it
    /// runs the step-by-step `mix_into` with [`linear_bf16_w`] instead (three
    /// parallel regions), so that setting keeps its behaviour.
    pub fn mix(&self, h: &[f32]) -> (Vec<f32>, Option<Vec<f32>>) {
        let mut mixed = vec![0.0f32; self.hidden_size];
        let mut inj = self.inject.as_ref().map(|_| vec![0.0f32; self.hc_count]);
        if bf16_gemv_rows_default() {
            #[cfg(target_arch = "x86_64")]
            let simd = avx2_fma();
            #[cfg(not(target_arch = "x86_64"))]
            let simd = false;
            self.mix_fused::<MIX_ROWS>(
                h,
                simd,
                MIX_DOWN_CHUNK,
                MIX_UP_CHUNK,
                &mut mixed,
                inj.as_deref_mut(),
            );
        } else {
            self.mix_into(h, linear_bf16_w, &mut mixed, inj.as_deref_mut());
        }
        (mixed, inj)
    }

    /// Parallel regions one [`Self::mix`] call runs: two on its default
    /// (fused) path, three (down, up, inject GEMVs) on the
    /// `CASCADIA_BF16_GEMV_ROWS` fallback, for a block with `inject` (both
    /// per-layer call sites). For the profiler's region count.
    pub(crate) fn mix_regions() -> u64 {
        if bf16_gemv_rows_default() {
            2
        } else {
            3
        }
    }

    /// The decode mix in two parallel regions, bit-identical to
    /// `mix_into(h, linear_bf16_w, ..)` (only valid while
    /// [`bf16_gemv_rows_default`] is true):
    ///
    /// 1. norm (serial), then one region: the down projection in fixed
    ///    chunks of `down_chunk` output rows, joined with the inject GEMV and
    ///    its activation (serial; only `hc_count` rows);
    /// 2. mid activation (serial, `lowrank` values);
    /// 3. one region over `hidden_size` in chunks of `up_chunk` columns: each
    ///    chunk computes the up projection's `hc_count * up_chunk` outputs it
    ///    needs, then mixes them. No full `up` vector, no barrier between up
    ///    and mix.
    ///
    /// Every output is still `to_bf16(dot)` with the dot computed as
    /// `dot_bf16w` does: with `simd` (AVX2+FMA, checked by the caller) `R`
    /// rows at a time by `bf16_rows_avx2`, which keeps each row's FMA chains,
    /// tails and horizontal sum, and the rest by `dot_bf16w` itself. The mix
    /// keeps `mix_streams_body`'s per-element operations; mix columns are
    /// independent, so chunking them changes no bits. `simd` also picks the
    /// AVX2 copy of the mix loop (same source, same bits).
    fn mix_fused<const R: usize>(
        &self,
        h: &[f32],
        simd: bool,
        down_chunk: usize,
        up_chunk: usize,
        mixed: &mut [f32],
        inj_out: Option<&mut [f32]>,
    ) {
        use rayon::prelude::*;
        let (hc, hd, lr) = (self.hc_count, self.hidden_size, self.lowrank);
        let width = hc * hd;
        assert_eq!(h.len(), width, "hc mix: bad stream width");
        assert_eq!(mixed.len(), hd);
        // Whole-matrix sizes, as `linear_bf16_w` checks them on the step
        // path: the tiles below slice only the rows they use.
        assert_eq!(self.down.len(), lr * width, "hc mix: bad down weight size");
        assert_eq!(self.up.len(), width * lr, "hc mix: bad up weight size");
        assert!(down_chunk > 0 && up_chunk > 0);
        let hn = self.step_norm(h);

        let mut mid = vec![0.0f32; lr];
        let down = |mid: &mut [f32]| {
            mid.par_chunks_mut(down_chunk)
                .enumerate()
                .for_each(|(i, y)| {
                    let r0 = i * down_chunk;
                    bf16_rows::<R>(&self.down[r0 * width..(r0 + y.len()) * width], &hn, y, simd);
                })
        };
        match inj_out {
            Some(raw) => {
                rayon::join(
                    || down(&mut mid),
                    || self.step_inject(&hn, linear_bf16_w_serial, raw),
                );
            }
            None => down(&mut mid),
        }
        self.step_mid_act(&mut mid);

        // Up outputs per chunk, laid out `[chunk][stream][column]`: chunk `i`
        // holds `hc * len` values, so its slice lines up with `mixed`'s.
        let mut up = vec![0.0f32; width];
        mixed
            .par_chunks_mut(up_chunk)
            .zip(up.par_chunks_mut(hc * up_chunk))
            .enumerate()
            .for_each(|(i, (m, u))| {
                let (d0, len) = (i * up_chunk, m.len());
                for c in 0..hc {
                    let r0 = c * hd + d0;
                    bf16_rows::<R>(
                        &self.up[r0 * lr..(r0 + len) * lr],
                        &mid,
                        &mut u[c * len..(c + 1) * len],
                        simd,
                    );
                }
                mix_streams_strided(simd, hc, u, len, &hn[d0..], hd, m);
            });
    }

    /// Parallel regions one [`Self::mix_batch`] call runs on its default
    /// path: norm (1), down GEMM (2), mid activation (1), up GEMM (2), mix +
    /// inject (1). Each `bf16_gemm_raw` is two regions (the weights-outer
    /// pass and the scratch-to-output copy).
    pub(crate) const MIX_BATCH_REGIONS: u64 = 7;

    /// [`Self::mix`] for `rows` stacked streams (`hs` is
    /// `rows * hc_count * hidden_size`). Returns the mixed rows
    /// (`rows * hidden_size`) and, with `inject`, the injection weights
    /// (`rows * hc_count`).
    ///
    /// Runs in phases over ALL rows so the two big bf16 projections stream
    /// their weights once per call instead of once per row: norm per row,
    /// then the down and up projections as batched GEMMs (`bf16_gemm_raw`,
    /// weights outer, 2-row x 3-token tiles) with the mid activation between them,
    /// then mix and inject per row. Inject stays a per-row serial GEMV: its
    /// weight is only `hc_count` rows (fits in L2), and as a GEMM its
    /// `hc_count` outputs would be a single 16-row chunk, i.e. one thread.
    ///
    /// Bit-identical to calling `mix` per row: `bf16_gemm_raw` stores
    /// `to_bf16(dot)` with each dot computed exactly as `dot_bf16w` does (the
    /// same AVX2 FMA chains, tails and horizontal sum, or `dot_bf16w` itself
    /// without AVX2), which is the per-output expression of
    /// `linear_bf16_w`'s default path; the other steps are the shared
    /// `step_*` functions. When `CASCADIA_BF16_GEMV_ROWS` selects a tiled
    /// GEMV instead, it falls back to `mix` per row.
    ///
    /// Scratch: `hn` and `up` are `rows * hc_count * hidden_size` f32 each
    /// (about 18 MB each for a 547-row prompt at width 8192), plus
    /// `bf16_gemm_raw`'s own scratch the size of its output; `mid` is
    /// `rows * lowrank`.
    pub fn mix_batch(&self, hs: &[f32], rows: usize) -> (Vec<f32>, Option<Vec<f32>>) {
        use rayon::prelude::*;
        let width = self.hc_count * self.hidden_size;
        assert_eq!(hs.len(), rows * width, "hc mix_batch: bad stream width");
        let (hd, hc, lr) = (self.hidden_size, self.hc_count, self.lowrank);
        let mut mixed = vec![0.0f32; rows * hd];
        let mut inj = self.inject.as_ref().map(|_| vec![0.0f32; rows * hc]);
        if rows == 0 {
            return (mixed, inj);
        }
        if !bf16_gemv_rows_default() {
            for r in 0..rows {
                let (m, i) = self.mix(&hs[r * width..(r + 1) * width]);
                mixed[r * hd..(r + 1) * hd].copy_from_slice(&m);
                if let (Some(dst), Some(src)) = (inj.as_mut(), i) {
                    dst[r * hc..(r + 1) * hc].copy_from_slice(&src);
                }
            }
            return (mixed, inj);
        }

        // 1. norm, per row.
        let mut hn_all = vec![0.0f32; rows * width];
        hn_all
            .par_chunks_mut(width)
            .zip(hs.par_chunks(width))
            .for_each(|(dst, h)| dst.copy_from_slice(&self.step_norm(h)));

        // 2. down: `mid = down · hn` for every row.
        let mut mid_all = vec![0.0f32; rows * lr];
        bf16_gemm_raw(&self.down, lr, width, &hn_all, rows, &mut mid_all, true);

        // 3. mid activation, per row.
        mid_all
            .par_chunks_mut(lr)
            .for_each(|m| self.step_mid_act(m));

        // 4. up: `up = up_w · mid` for every row.
        let mut up_all = vec![0.0f32; rows * width];
        bf16_gemm_raw(&self.up, width, lr, &mid_all, rows, &mut up_all, true);

        // 5. mix and inject, per row.
        match inj.as_mut() {
            Some(inj_all) => mixed
                .par_chunks_mut(hd)
                .zip(inj_all.par_chunks_mut(hc))
                .zip(up_all.par_chunks(width).zip(hn_all.par_chunks(width)))
                .for_each(|((m, raw), (up, hn))| {
                    self.step_mix(up, hn, m);
                    self.step_inject(hn, linear_bf16_w_serial, raw);
                }),
            None => mixed
                .par_chunks_mut(hd)
                .zip(up_all.par_chunks(width).zip(hn_all.par_chunks(width)))
                .for_each(|(m, (up, hn))| self.step_mix(up, hn, m)),
        }
        (mixed, inj)
    }

    /// The per-row math of [`Self::mix`] (and of `mix_batch`'s per-row
    /// test reference; `mix_batch` itself runs the same `step_*` functions
    /// in phases); `linear`
    /// is the bf16-weight GEMV `(x, w, out_dim, in_dim, y)`. Writes
    /// `mixed_out` (`[hidden_size]`) and, when `inject` is present,
    /// `inj_out` (`[hc_count]`). Runs the `step_*` functions below in order
    /// (split out so `bench_hc_mix_steps` can time exactly this code).
    fn mix_into(
        &self,
        h: &[f32],
        linear: impl Fn(&[f32], &[u16], usize, usize, &mut [f32]),
        mixed_out: &mut [f32],
        inj_out: Option<&mut [f32]>,
    ) {
        let width = self.hc_count * self.hidden_size;
        assert_eq!(h.len(), width, "hc mix: bad stream width");
        assert_eq!(mixed_out.len(), self.hidden_size);
        let hn = self.step_norm(h);

        let mut mid = vec![0.0f32; self.lowrank];
        self.step_down(&hn, &linear, &mut mid);
        self.step_mid_act(&mut mid);

        let mut up = vec![0.0f32; width];
        self.step_up(&mid, &linear, &mut up);
        self.step_mix(&up, &hn, mixed_out);

        if let Some(raw) = inj_out {
            self.step_inject(&hn, &linear, raw);
        }
    }

    /// Step 1: `gemma_rmsnorm` over the stream, grouped by `hidden_size`.
    fn step_norm(&self, h: &[f32]) -> Vec<f32> {
        gemma_rmsnorm(h, &self.hc_norm, self.eps, Some(self.hidden_size))
    }

    /// Step 2: `mid = down · hn` (`[lowrank]`).
    fn step_down(
        &self,
        hn: &[f32],
        linear: impl Fn(&[f32], &[u16], usize, usize, &mut [f32]),
        mid: &mut [f32],
    ) {
        let width = self.hc_count * self.hidden_size;
        linear(hn, &self.down, self.lowrank, width, mid);
    }

    /// Step 3: `mid = bf16(silu(bf16(mid / hc_count)))` (silu from its
    /// exact bf16 table: the input is rounded to bf16 first).
    fn step_mid_act(&self, mid: &mut [f32]) {
        let inv_hc = 1.0 / self.hc_count as f32;
        let silu = silu_lut();
        for v in mid.iter_mut() {
            *v = to_bf16(silu.get(to_bf16(*v * inv_hc)));
        }
    }

    /// Step 4: `up = up_w · mid` (`[hc_count * hidden_size]`).
    fn step_up(
        &self,
        mid: &[f32],
        linear: impl Fn(&[f32], &[u16], usize, usize, &mut [f32]),
        up: &mut [f32],
    ) {
        let width = self.hc_count * self.hidden_size;
        linear(mid, &self.up, width, self.lowrank, up);
    }

    /// Step 5: `mixed = mean_c(sigmoid(up[c]) * hn[c])`, rounded as the
    /// reference does. `up` is the up projection's bf16-rounded output
    /// (`linear_bf16_w`, `linear_bf16_w_serial` or `bf16_gemm_raw(.., true)`),
    /// so sigmoid comes from its exact bf16 table.
    fn step_mix(&self, up: &[f32], hn: &[f32], mixed: &mut [f32]) {
        mix_streams(self.hc_count, self.hidden_size, up, hn, mixed)
    }

    /// Step 6 (only with `inject`): `raw = 2 * sigmoid(inject · hn / hc_count)`.
    fn step_inject(
        &self,
        hn: &[f32],
        linear: impl Fn(&[f32], &[u16], usize, usize, &mut [f32]),
        raw: &mut [f32],
    ) {
        let Some(w_inj) = self.inject.as_ref() else {
            return;
        };
        let width = self.hc_count * self.hidden_size;
        let inv_hc = 1.0 / self.hc_count as f32;
        assert_eq!(raw.len(), self.hc_count);
        linear(hn, w_inj, self.hc_count, width, raw);
        let sigmoid = sigmoid_lut();
        for v in raw.iter_mut() {
            *v = to_bf16(2.0 * sigmoid.get(to_bf16(*v * inv_hc)));
        }
    }

    /// Add `out * inj[c]` into each HC stream copy `c`.
    pub fn inject_residual(&self, h: &mut [f32], out: &[f32], inj: &[f32]) {
        assert_eq!(h.len(), self.hc_count * self.hidden_size);
        assert_eq!(out.len(), self.hidden_size);
        assert_eq!(inj.len(), self.hc_count);
        inject_streams(self.hidden_size, h, out, inj)
    }
}

/// The loop of [`HcBlock::step_mix`]. Runs the AVX2+FMA copy when the CPU has
/// it (same source, same bits; see `math::avx2_fma`); the check sits here,
/// once per row.
fn mix_streams(hc_count: usize, hidden_size: usize, up: &[f32], hn: &[f32], mixed: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA checked just above.
        return unsafe { mix_streams_avx2(hc_count, hidden_size, up, hn, mixed) };
    }
    mix_streams_body(hc_count, hidden_size, up, hn, mixed)
}

/// [`mix_streams_body`] compiled for AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mix_streams_avx2(
    hc_count: usize,
    hidden_size: usize,
    up: &[f32],
    hn: &[f32],
    mixed: &mut [f32],
) {
    mix_streams_body(hc_count, hidden_size, up, hn, mixed)
}

#[inline(always)]
fn mix_streams_body(
    hc_count: usize,
    hidden_size: usize,
    up: &[f32],
    hn: &[f32],
    mixed: &mut [f32],
) {
    mix_strided_body(hc_count, up, hidden_size, hn, hidden_size, mixed)
}

/// [`mix_streams_body`] over `mixed.len()` columns, with stream `c` of `up`
/// at `c * up_stride` and of `hn` at `c * hn_stride` (a column chunk of the
/// mix). Every column gets the same operations in the same order.
#[inline(always)]
fn mix_strided_body(
    hc_count: usize,
    up: &[f32],
    up_stride: usize,
    hn: &[f32],
    hn_stride: usize,
    mixed: &mut [f32],
) {
    let inv_hc = 1.0 / hc_count as f32;
    let sigmoid = sigmoid_lut();
    let len = mixed.len();
    mixed.fill(0.0);
    for c in 0..hc_count {
        let (u, x) = (&up[c * up_stride..][..len], &hn[c * hn_stride..][..len]);
        for d in 0..len {
            let m = to_bf16(sigmoid.get(u[d]));
            mixed[d] += to_bf16(m * x[d]);
        }
    }
    for v in mixed.iter_mut() {
        *v = to_bf16(*v * inv_hc);
    }
}

/// [`mix_strided_body`], as its AVX2+FMA copy when `simd` (the caller has
/// checked the CPU) or as-is.
fn mix_streams_strided(
    simd: bool,
    hc_count: usize,
    up: &[f32],
    up_stride: usize,
    hn: &[f32],
    hn_stride: usize,
    mixed: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: `simd` is passed only with AVX2 and FMA present.
        return unsafe { mix_strided_avx2(hc_count, up, up_stride, hn, hn_stride, mixed) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = simd;
    mix_strided_body(hc_count, up, up_stride, hn, hn_stride, mixed)
}

/// [`mix_strided_body`] compiled for AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mix_strided_avx2(
    hc_count: usize,
    up: &[f32],
    up_stride: usize,
    hn: &[f32],
    hn_stride: usize,
    mixed: &mut [f32],
) {
    mix_strided_body(hc_count, up, up_stride, hn, hn_stride, mixed)
}

/// The loop of [`HcBlock::inject_residual`]. Runs the AVX2+FMA copy when the
/// CPU has it (same source, same bits); the check sits here, once per call.
fn inject_streams(hidden_size: usize, h: &mut [f32], out: &[f32], inj: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA checked just above.
        return unsafe { inject_streams_avx2(hidden_size, h, out, inj) };
    }
    inject_streams_body(hidden_size, h, out, inj)
}

/// [`inject_streams_body`] compiled for AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn inject_streams_avx2(hidden_size: usize, h: &mut [f32], out: &[f32], inj: &[f32]) {
    inject_streams_body(hidden_size, h, out, inj)
}

#[inline(always)]
fn inject_streams_body(hidden_size: usize, h: &mut [f32], out: &[f32], inj: &[f32]) {
    for (c, &scale) in inj.iter().enumerate() {
        let base = c * hidden_size;
        for d in 0..hidden_size {
            h[base + d] = to_bf16(h[base + d] + to_bf16(out[d] * scale));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::math::{sigmoid, silu};

    struct Lcg(u64);
    impl Lcg {
        fn f(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn bf16(&mut self, n: usize, scale: f32) -> Vec<u16> {
            (0..n)
                .map(|_| (to_bf16(self.f() * scale).to_bits() >> 16) as u16)
                .collect()
        }
    }

    /// `mix_batch`'s default path before the batched GEMMs, verbatim: one
    /// parallel region over rows, each row running `mix_into` with the serial
    /// GEMV (so each row streams every projection's weights). The bench
    /// baseline; only valid while `bf16_gemv_rows_default()` is true.
    fn mix_batch_per_row_reference(
        b: &HcBlock,
        hs: &[f32],
        rows: usize,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        use rayon::prelude::*;
        let width = b.hc_count * b.hidden_size;
        assert_eq!(hs.len(), rows * width);
        let (hd, hc) = (b.hidden_size, b.hc_count);
        let mut mixed = vec![0.0f32; rows * hd];
        let mut inj = b.inject.as_ref().map(|_| vec![0.0f32; rows * hc]);
        if rows == 0 {
            return (mixed, inj);
        }
        match inj.as_mut() {
            Some(inj_all) => mixed
                .par_chunks_mut(hd)
                .zip(inj_all.par_chunks_mut(hc))
                .zip(hs.par_chunks(width))
                .for_each(|((m, i), h)| b.mix_into(h, linear_bf16_w_serial, m, Some(i))),
            None => mixed
                .par_chunks_mut(hd)
                .zip(hs.par_chunks(width))
                .for_each(|(m, h)| b.mix_into(h, linear_bf16_w_serial, m, None)),
        }
        (mixed, inj)
    }

    /// Step 3 before the bf16 tables, verbatim (libm `silu`).
    fn step_mid_act_libm(b: &HcBlock, mid: &mut [f32]) {
        let inv_hc = 1.0 / b.hc_count as f32;
        for v in mid.iter_mut() {
            *v = to_bf16(silu(to_bf16(*v * inv_hc)));
        }
    }

    /// Step 5 before the bf16 tables, verbatim (libm `sigmoid`).
    fn step_mix_libm(b: &HcBlock, up: &[f32], hn: &[f32], mixed: &mut [f32]) {
        let inv_hc = 1.0 / b.hc_count as f32;
        mixed.fill(0.0);
        for c in 0..b.hc_count {
            let base = c * b.hidden_size;
            for d in 0..b.hidden_size {
                let m = to_bf16(sigmoid(up[base + d]));
                mixed[d] += to_bf16(m * hn[base + d]);
            }
        }
        for v in mixed.iter_mut() {
            *v = to_bf16(*v * inv_hc);
        }
    }

    /// `mix` before the bf16 tables: the same steps with libm `sigmoid` and
    /// `silu`. The bitwise reference and the bench baseline.
    fn mix_libm_reference(b: &HcBlock, h: &[f32]) -> (Vec<f32>, Option<Vec<f32>>) {
        let (hc, lr) = (b.hc_count, b.lowrank);
        let width = hc * b.hidden_size;
        let inv_hc = 1.0 / hc as f32;
        let hn = b.step_norm(h);
        let mut mid = vec![0.0f32; lr];
        linear_bf16_w(&hn, &b.down, lr, width, &mut mid);
        step_mid_act_libm(b, &mut mid);
        let mut up = vec![0.0f32; width];
        linear_bf16_w(&mid, &b.up, width, lr, &mut up);
        let mut mixed = vec![0.0f32; b.hidden_size];
        step_mix_libm(b, &up, &hn, &mut mixed);
        let inj = b.inject.as_ref().map(|w| {
            let mut raw = vec![0.0f32; hc];
            linear_bf16_w(&hn, w, hc, width, &mut raw);
            for v in raw.iter_mut() {
                *v = to_bf16(2.0 * sigmoid(to_bf16(*v * inv_hc)));
            }
            raw
        });
        (mixed, inj)
    }

    fn block(rng: &mut Lcg, hidden: usize, hc: usize, lowrank: usize, inject: bool) -> HcBlock {
        let width = hc * hidden;
        HcBlock {
            hc_norm: (0..width).map(|_| rng.f() * 0.5).collect(),
            down: rng.bf16(lowrank * width, 0.2),
            up: rng.bf16(width * lowrank, 0.5),
            inject: inject.then(|| rng.bf16(hc * width, 0.2)),
            hc_count: hc,
            hidden_size: hidden,
            lowrank,
            eps: 1e-6,
        }
    }

    #[test]
    fn mix_batch_matches_per_row_mix_bit_for_bit() {
        let mut rng = Lcg(0x5eed);
        let hc = 4;
        // (hidden, lowrank): the GEMM in_dims are width = 4 * hidden (down,
        // inject) and lowrank (up). (19, 13): width 76 = 64 + 8-wide tail +
        // 4 scalar, lowrank 13 = 8-wide tail + 5 scalar. (10, 24): width 40
        // and lowrank 24 hit the 8-wide tail. (512, 256): the model's
        // lowrank at width 2048, 16-wide steps only.
        for (hidden, lowrank) in [(64usize, 8usize), (64, 16), (19, 13), (10, 24), (512, 256)] {
            for inject in [false, true] {
                let b = block(&mut rng, hidden, hc, lowrank, inject);
                for rows in [1usize, 2, 3, 5, 17, 33] {
                    let width = hc * hidden;
                    let hs: Vec<f32> = (0..rows * width).map(|_| to_bf16(rng.f() * 3.0)).collect();
                    let (mixed, inj) = b.mix_batch(&hs, rows);
                    assert_eq!(mixed.len(), rows * hidden);
                    assert_eq!(inj.is_some(), inject);
                    for r in 0..rows {
                        let (m, i) = b.mix(&hs[r * width..(r + 1) * width]);
                        let got = &mixed[r * hidden..(r + 1) * hidden];
                        for (a, e) in got.iter().zip(&m) {
                            assert_eq!(
                                a.to_bits(),
                                e.to_bits(),
                                "mixed lr={lowrank} inj={inject} rows={rows} r={r}"
                            );
                        }
                        match (&inj, i) {
                            (Some(all), Some(e)) => {
                                for (a, e) in all[r * hc..(r + 1) * hc].iter().zip(&e) {
                                    assert_eq!(
                                        a.to_bits(),
                                        e.to_bits(),
                                        "inj lr={lowrank} rows={rows} r={r}"
                                    );
                                }
                            }
                            (None, None) => {}
                            _ => panic!("inject presence differs"),
                        }
                    }
                }
            }
        }
    }

    /// `mix` and `mix_batch` with the bf16 sigmoid/SiLU tables equal the
    /// libm path they replaced, bit for bit, including large pre-activations
    /// that saturate the sigmoid.
    #[test]
    fn mix_lut_matches_libm_mix_bitwise() {
        let mut rng = Lcg(0x1a7_5eed);
        let hc = 4;
        for (hidden, lowrank) in [(64usize, 16usize), (19, 13), (512, 32)] {
            for inject in [false, true] {
                for scale in [1.0f32, 40.0] {
                    let b = block(&mut rng, hidden, hc, lowrank, inject);
                    let width = hc * hidden;
                    let rows = 3;
                    let hs: Vec<f32> = (0..rows * width)
                        .map(|_| to_bf16(rng.f() * scale))
                        .collect();
                    let (bat_m, bat_i) = b.mix_batch(&hs, rows);
                    for r in 0..rows {
                        let h = &hs[r * width..(r + 1) * width];
                        let (want_m, want_i) = mix_libm_reference(&b, h);
                        let (got_m, got_i) = b.mix(h);
                        let ctx =
                            format!("hidden={hidden} lr={lowrank} inj={inject} x{scale} r={r}");
                        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&got_m), bits(&want_m), "mixed {ctx}");
                        assert_eq!(
                            bits(&bat_m[r * hidden..(r + 1) * hidden]),
                            bits(&want_m),
                            "batch mixed {ctx}"
                        );
                        assert_eq!(
                            got_i.as_deref().map(bits),
                            want_i.as_deref().map(bits),
                            "inj {ctx}"
                        );
                        assert_eq!(
                            bat_i.as_deref().map(|i| bits(&i[r * hc..(r + 1) * hc])),
                            want_i.as_deref().map(bits),
                            "batch inj {ctx}"
                        );
                    }
                }
            }
        }
    }

    /// Decode-size (one row) cost of the HC activations, libm vs the bf16
    /// tables: the mid SiLU and the 8192-wide mix sigmoid alone (single
    /// thread), then the whole `mix` on the global pool. Median of 3 passes
    /// of 1,000 calls each, after building both tables. Run with
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib bench_hc_mix_lut -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_hc_mix_lut() {
        const CALLS: usize = 1_000;
        let (hidden, hc, lowrank) = (2048usize, 4usize, 256usize);
        let width = hc * hidden;
        let mut rng = Lcg(0xbe_7c4_1a7);
        let b = block(&mut rng, hidden, hc, lowrank, true);
        let h: Vec<f32> = (0..width).map(|_| to_bf16(rng.f() * 3.0)).collect();
        let hn = b.step_norm(&h);
        let mut mid_raw = vec![0.0f32; lowrank];
        b.step_down(&hn, linear_bf16_w_serial, &mut mid_raw);
        let mut mid = mid_raw.clone();
        b.step_mid_act(&mut mid);
        let mut up = vec![0.0f32; width];
        b.step_up(&mid, linear_bf16_w_serial, &mut up);
        let (_, _) = (sigmoid_lut(), silu_lut());
        let mut mixed = vec![0.0f32; hidden];
        let mut act = vec![0.0f32; lowrank];
        let time = |name: &str, f: &mut dyn FnMut()| {
            let ms = median_ms(|| {
                time_ms(|| {
                    for _ in 0..CALLS {
                        f();
                    }
                })
            });
            println!(
                "LUT_BENCH hc step={name} ms_per_{CALLS}={ms:.3} us_per_call={:.2}",
                ms * 1e3 / CALLS as f64
            );
            ms
        };
        let a0 = time("mid_act_libm", &mut || {
            act.copy_from_slice(&mid_raw);
            step_mid_act_libm(&b, std::hint::black_box(&mut act));
        });
        let a1 = time("mid_act_lut", &mut || {
            act.copy_from_slice(&mid_raw);
            b.step_mid_act(std::hint::black_box(&mut act));
        });
        let m0 = time("mix_libm", &mut || {
            step_mix_libm(&b, std::hint::black_box(&up), &hn, &mut mixed)
        });
        let m1 = time("mix_lut", &mut || {
            b.step_mix(std::hint::black_box(&up), &hn, &mut mixed)
        });
        let w0 = time("whole_mix_libm", &mut || {
            std::hint::black_box(mix_libm_reference(&b, &h));
        });
        let w1 = time("whole_mix_lut", &mut || {
            std::hint::black_box(b.mix(&h));
        });
        println!(
            "LUT_BENCH hc speedup mid_act={:.2} mix={:.2} whole_mix={:.2} threads={}",
            a0 / a1,
            m0 / m1,
            w0 / w1,
            rayon::current_num_threads()
        );
    }

    /// The model's `hc_lowrank`, read from `$CASCADIA_QWEN4_EXPORT`: the
    /// loader's `manifest.json` first, then a `config.json` (top level or
    /// `text_config`).
    fn model_lowrank() -> Option<u64> {
        let dir = std::path::PathBuf::from(std::env::var_os("CASCADIA_QWEN4_EXPORT")?);
        ["manifest.json", "config.json"].iter().find_map(|name| {
            let raw = std::fs::read_to_string(dir.join(name)).ok()?;
            let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
            v.get("hc_lowrank")
                .or_else(|| v.get("text_config")?.get("hc_lowrank"))?
                .as_u64()
        })
    }

    /// Median of 3 runs of `run`, which returns its own timed ms (so it can
    /// prepare inputs untimed).
    fn median_ms(mut run: impl FnMut() -> f64) -> f64 {
        let mut t: Vec<f64> = (0..3).map(|_| run()).collect();
        t.sort_by(f64::total_cmp);
        t[1]
    }

    /// Wall time of `f` in ms.
    fn time_ms(f: impl FnOnce()) -> f64 {
        let s = std::time::Instant::now();
        f();
        s.elapsed().as_secs_f64() * 1e3
    }

    /// Times each step of `mix_into` (single thread, the serial GEMV of the
    /// per-row path) over a 547-row prompt at the model's shape, and the
    /// whole mix on the global pool: the old per-row path vs the batched
    /// `mix_batch`. Run with
    /// `cargo test --release --lib bench_hc_mix_steps -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_hc_mix_steps() {
        match model_lowrank() {
            Some(n) => println!("MIX_BENCH model_lowrank={n}"),
            None => println!("MIX_BENCH model_lowrank=unknown"),
        }
        let (hidden, hc, rows) = (2048usize, 4usize, 547usize);
        let width = hc * hidden;
        let lin = linear_bf16_w_serial;
        for lowrank in [16usize, 32, 64, 128, 256] {
            let mut rng = Lcg(0xbe_7c4 + lowrank as u64);
            let b = block(&mut rng, hidden, hc, lowrank, true);
            let hs: Vec<f32> = (0..rows * width).map(|_| to_bf16(rng.f() * 3.0)).collect();

            // Intermediates of every row, so each step is timed on its real
            // inputs.
            let mut hn = vec![0.0f32; rows * width];
            let mut mid_raw = vec![0.0f32; rows * lowrank];
            let mut mid = vec![0.0f32; rows * lowrank];
            let mut up = vec![0.0f32; rows * width];
            let mut mixed = vec![0.0f32; rows * hidden];
            let mut inj = vec![0.0f32; rows * hc];
            for r in 0..rows {
                let n = b.step_norm(&hs[r * width..(r + 1) * width]);
                hn[r * width..(r + 1) * width].copy_from_slice(&n);
                let m = &mut mid_raw[r * lowrank..(r + 1) * lowrank];
                b.step_down(&n, lin, m);
                let a = &mut mid[r * lowrank..(r + 1) * lowrank];
                a.copy_from_slice(m);
                b.step_mid_act(a);
                b.step_up(a, lin, &mut up[r * width..(r + 1) * width]);
            }

            let mut steps: Vec<(&str, f64)> = Vec::new();
            steps.push((
                "norm",
                median_ms(|| {
                    time_ms(|| {
                        for r in 0..rows {
                            std::hint::black_box(b.step_norm(&hs[r * width..(r + 1) * width]));
                        }
                    })
                }),
            ));
            let mut down_out = vec![0.0f32; rows * lowrank];
            steps.push((
                "down",
                median_ms(|| {
                    time_ms(|| {
                        for r in 0..rows {
                            b.step_down(
                                &hn[r * width..(r + 1) * width],
                                lin,
                                &mut down_out[r * lowrank..(r + 1) * lowrank],
                            );
                        }
                    })
                }),
            ));
            let mut act = vec![0.0f32; rows * lowrank];
            steps.push((
                "mid_act",
                median_ms(|| {
                    act.copy_from_slice(&mid_raw);
                    time_ms(|| {
                        for r in 0..rows {
                            b.step_mid_act(&mut act[r * lowrank..(r + 1) * lowrank]);
                        }
                    })
                }),
            ));
            let mut up_out = vec![0.0f32; rows * width];
            steps.push((
                "up",
                median_ms(|| {
                    time_ms(|| {
                        for r in 0..rows {
                            b.step_up(
                                &mid[r * lowrank..(r + 1) * lowrank],
                                lin,
                                &mut up_out[r * width..(r + 1) * width],
                            );
                        }
                    })
                }),
            ));
            steps.push((
                "mix",
                median_ms(|| {
                    time_ms(|| {
                        for r in 0..rows {
                            b.step_mix(
                                &up[r * width..(r + 1) * width],
                                &hn[r * width..(r + 1) * width],
                                &mut mixed[r * hidden..(r + 1) * hidden],
                            );
                        }
                    })
                }),
            ));
            steps.push((
                "inject",
                median_ms(|| {
                    time_ms(|| {
                        for r in 0..rows {
                            b.step_inject(
                                &hn[r * width..(r + 1) * width],
                                lin,
                                &mut inj[r * hc..(r + 1) * hc],
                            );
                        }
                    })
                }),
            ));
            std::hint::black_box((&down_out, &act, &up_out, &mixed, &inj));
            for (name, ms) in &steps {
                println!(
                    "MIX_BENCH lowrank={lowrank} step={name} ms={ms:.3} per_row_us={:.2}",
                    ms * 1e3 / rows as f64
                );
            }
            // The whole mix on the global rayon pool: the per-row path it
            // replaced vs the batched-GEMM `mix_batch`.
            let old = median_ms(|| {
                time_ms(|| {
                    std::hint::black_box(mix_batch_per_row_reference(&b, &hs, rows));
                })
            });
            let new = median_ms(|| {
                time_ms(|| {
                    std::hint::black_box(b.mix_batch(&hs, rows));
                })
            });
            let threads = rayon::current_num_threads();
            println!(
                "MIX_BENCH lowrank={lowrank} step=mix_batch_old ms={old:.3} threads={threads}"
            );
            println!(
                "MIX_BENCH lowrank={lowrank} step=mix_batch_new ms={new:.3} threads={threads}"
            );
            println!("MIX_BENCH lowrank={lowrank} speedup={:.2}", old / new);
        }
    }

    /// `HcBlock::mix_fused::<R>` into fresh outputs.
    fn run_fused<const R: usize>(
        b: &HcBlock,
        h: &[f32],
        simd: bool,
        down_chunk: usize,
        up_chunk: usize,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        let mut mixed = vec![f32::NAN; b.hidden_size];
        let mut inj = b.inject.as_ref().map(|_| vec![f32::NAN; b.hc_count]);
        b.mix_fused::<R>(
            h,
            simd,
            down_chunk,
            up_chunk,
            &mut mixed,
            inj.as_deref_mut(),
        );
        (mixed, inj)
    }

    /// The step-by-step mix `mix` ran before `mix_fused`: `mix_into` with
    /// the parallel [`linear_bf16_w`]. The bitwise reference and the bench
    /// baseline.
    fn mix_steps_reference(b: &HcBlock, h: &[f32]) -> (Vec<f32>, Option<Vec<f32>>) {
        let mut mixed = vec![f32::NAN; b.hidden_size];
        let mut inj = b.inject.as_ref().map(|_| vec![f32::NAN; b.hc_count]);
        b.mix_into(h, linear_bf16_w, &mut mixed, inj.as_deref_mut());
        (mixed, inj)
    }

    /// The SIMD settings `mix_fused` can run on this host: as-is, plus the
    /// AVX2 path when the CPU has AVX2+FMA.
    fn fused_simd_paths() -> Vec<bool> {
        #[cfg(target_arch = "x86_64")]
        if avx2_fma() {
            return vec![false, true];
        }
        vec![false]
    }

    fn bits_of(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// `mix_streams_body` as it was before the fused path: a frozen copy, so
    /// a change to the shared loop can't pass by changing both sides.
    fn mix_frozen_pre_fusion(
        hc_count: usize,
        hidden_size: usize,
        up: &[f32],
        hn: &[f32],
    ) -> Vec<f32> {
        let inv_hc = 1.0 / hc_count as f32;
        let sigmoid = sigmoid_lut();
        let mut mixed = vec![0.0f32; hidden_size];
        for c in 0..hc_count {
            let base = c * hidden_size;
            for d in 0..hidden_size {
                let m = to_bf16(sigmoid.get(up[base + d]));
                mixed[d] += to_bf16(m * hn[base + d]);
            }
        }
        for v in mixed.iter_mut() {
            *v = to_bf16(*v * inv_hc);
        }
        mixed
    }

    /// The fused path rejects a down or up weight with extra rows, as the
    /// step path's `linear_bf16_w` does, instead of reading only its tiles.
    #[test]
    fn mix_fused_rejects_oversized_weights() {
        for grow_up in [false, true] {
            let mut rng = Lcg(7);
            let mut b = block(&mut rng, 33, 4, 7, true);
            let width = 4 * 33;
            if grow_up {
                b.up.extend(std::iter::repeat_n(0u16, 7));
            } else {
                b.down.extend(std::iter::repeat_n(0u16, width));
            }
            let h: Vec<f32> = (0..width).map(|_| to_bf16(rng.f() * 3.0)).collect();
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_fused::<8>(&b, &h, false, 8, 32)
            }));
            let msg = r.expect_err("oversized weight accepted");
            let msg = msg
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| msg.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            let want = if grow_up {
                "bad up weight size"
            } else {
                "bad down weight size"
            };
            assert!(msg.contains(want), "grow_up={grow_up}: {msg}");
        }
    }

    /// The shared mix loop, whole and in column chunks, on every SIMD path
    /// this host has, gives the frozen pre-fusion loop's bits.
    #[test]
    fn mix_loop_matches_frozen_pre_fusion_copy() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            to_bf16(((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 16.0)
        };
        for (hc, hd) in [(4usize, 2048usize), (3, 37), (4, 33)] {
            let up: Vec<f32> = (0..hc * hd).map(|_| next()).collect();
            let hn: Vec<f32> = (0..hc * hd).map(|_| next()).collect();
            let want = bits_of(&mix_frozen_pre_fusion(hc, hd, &up, &hn));
            for &simd in &fused_simd_paths() {
                let mut got = vec![f32::NAN; hd];
                mix_streams_strided(simd, hc, &up, hd, &hn, hd, &mut got);
                assert_eq!(bits_of(&got), want, "whole hc={hc} hd={hd} simd={simd}");
                for chunk in [1usize, 5, 32] {
                    let mut got = vec![f32::NAN; hd];
                    for (i, m) in got.chunks_mut(chunk).enumerate() {
                        let (d0, len) = (i * chunk, m.len());
                        let u: Vec<f32> = (0..hc)
                            .flat_map(|c| up[c * hd + d0..c * hd + d0 + len].iter().copied())
                            .collect();
                        mix_streams_strided(simd, hc, &u, len, &hn[d0..], hd, m);
                    }
                    assert_eq!(
                        bits_of(&got),
                        want,
                        "chunk={chunk} hc={hc} hd={hd} simd={simd}"
                    );
                }
            }
        }
    }

    /// The fused decode `mix`, at every tile height, chunking and SIMD path
    /// this host has, gives the step-by-step `mix_into(.., linear_bf16_w,
    /// ..)` bits, with and without inject: the model's shape (`4 x 2048`,
    /// lowrank 256) and odd ones whose widths, lowranks, row counts and
    /// column chunks leave tails (not multiples of 4, 8 or 16; `hc_count` 3).
    /// `mix_batch` still equals `mix` per row.
    #[test]
    fn mix_fused_matches_step_mix_bit_for_bit() {
        if !bf16_gemv_rows_default() {
            println!("HCMIX_TEST skipped: CASCADIA_BF16_GEMV_ROWS selects the step path");
            return;
        }
        let simds = fused_simd_paths();
        println!("HCMIX_TEST simd paths={simds:?}");
        let mut rng = Lcg(0xf05e_d001);
        for (hc, hidden, lowrank) in [
            (4usize, 2048usize, 256usize),
            (4, 19, 13),
            (4, 10, 24),
            (4, 37, 7),
            (3, 37, 33),
            (4, 100, 40),
        ] {
            for inject in [false, true] {
                let b = block(&mut rng, hidden, hc, lowrank, inject);
                let width = hc * hidden;
                let h: Vec<f32> = (0..width).map(|_| to_bf16(rng.f() * 3.0)).collect();
                let (want_m, want_i) = mix_steps_reference(&b, &h);
                let want_i = want_i.as_deref().map(bits_of);
                let check = |(m, i): (Vec<f32>, Option<Vec<f32>>), what: &str| {
                    let ctx = format!("{what} hc={hc} hidden={hidden} lr={lowrank} inj={inject}");
                    assert_eq!(bits_of(&m), bits_of(&want_m), "mixed {ctx}");
                    assert_eq!(i.as_deref().map(bits_of), want_i, "inj {ctx}");
                };
                check(b.mix(&h), "mix");
                for &simd in &simds {
                    for (dc, uc) in [
                        (8usize, 32usize),
                        (4, 16),
                        (16, 64),
                        (1, 1),
                        (5, 3),
                        (64, 512),
                    ] {
                        let what = |r: usize| format!("R={r} simd={simd} chunks={dc}/{uc}");
                        check(run_fused::<1>(&b, &h, simd, dc, uc), &what(1));
                        check(run_fused::<4>(&b, &h, simd, dc, uc), &what(4));
                        check(run_fused::<8>(&b, &h, simd, dc, uc), &what(8));
                    }
                }
                let rows = 2;
                let hs: Vec<f32> = (0..rows * width).map(|_| to_bf16(rng.f() * 3.0)).collect();
                let (bm, bi) = b.mix_batch(&hs, rows);
                for r in 0..rows {
                    let (m, i) = b.mix(&hs[r * width..(r + 1) * width]);
                    let ctx =
                        format!("batch hc={hc} hidden={hidden} lr={lowrank} inj={inject} r={r}");
                    assert_eq!(
                        bits_of(&bm[r * hidden..(r + 1) * hidden]),
                        bits_of(&m),
                        "{ctx}"
                    );
                    assert_eq!(
                        bi.as_deref().map(|v| bits_of(&v[r * hc..(r + 1) * hc])),
                        i.as_deref().map(bits_of),
                        "{ctx}"
                    );
                }
            }
        }
    }

    /// Decode (one-token) HC mix at the model's shape (`4 x 2048`, lowrank
    /// 256, inject) over 40 distinct blocks, so each block's ~8 MiB of
    /// weights streams from memory as in the real per-layer walk. On the
    /// pinned bench pool at 1 and 4 threads: the step-by-step path's per-step
    /// time (norm, down, mid, up, mix, inject; `linear_bf16_w` GEMVs on the
    /// pool), then each `mix_fused` variant against it, bits checked first,
    /// in rotated order, medians of 15 rounds. Times are µs per mix call.
    ///
    /// `cargo test -p cascadia-engine-sparse-moe --release --lib
    /// bench_hc_mix_decode -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_hc_mix_decode() {
        use crate::qwen4::moe::tests::{bench_pin_mask, bench_pool};
        use std::hint::black_box;
        const BLOCKS: usize = 40;
        const ROUNDS: usize = 15;
        let (hidden, hc, lowrank) = (2048usize, 4usize, 256usize);
        let width = hc * hidden;
        let mut rng = Lcg(0xdec0_de40);
        let blocks: Vec<HcBlock> = (0..BLOCKS)
            .map(|_| block(&mut rng, hidden, hc, lowrank, true))
            .collect();
        let hs: Vec<Vec<f32>> = (0..BLOCKS)
            .map(|_| (0..width).map(|_| to_bf16(rng.f() * 3.0)).collect())
            .collect();
        let _ = (sigmoid_lut(), silu_lut());
        let (mask, why) = bench_pin_mask();
        let simd = *fused_simd_paths().last().unwrap();
        println!(
            "HCMIX_BENCH blocks={BLOCKS} hidden={hidden} hc={hc} lowrank={lowrank} avx2_fma={simd} \
             gemv_rows_default={} pin={} reason={why}",
            bf16_gemv_rows_default(),
            if mask.is_some() { "applied" } else { "none" },
        );
        assert!(bf16_gemv_rows_default(), "unset CASCADIA_BF16_GEMV_ROWS");

        type Mix = (Vec<f32>, Option<Vec<f32>>);
        type MixFn = Box<dyn Fn(&HcBlock, &[f32]) -> Mix + Sync>;
        let variants: Vec<(&str, MixFn)> = vec![
            ("steps_old", Box::new(mix_steps_reference)),
            (
                "fused_r1",
                Box::new(move |b, h| run_fused::<1>(b, h, simd, 16, 64)),
            ),
            (
                "fused_r4",
                Box::new(move |b, h| run_fused::<4>(b, h, simd, 16, 64)),
            ),
            (
                "fused_r8",
                Box::new(move |b, h| run_fused::<8>(b, h, simd, 16, 64)),
            ),
            (
                "fused_r4_coarse",
                Box::new(move |b, h| run_fused::<4>(b, h, simd, 64, 512)),
            ),
            (
                "fused_r4_fine",
                Box::new(move |b, h| run_fused::<4>(b, h, simd, 8, 32)),
            ),
            (
                "fused_r4_finer",
                Box::new(move |b, h| run_fused::<4>(b, h, simd, 4, 16)),
            ),
            (
                "fused_r8_fine",
                Box::new(move |b, h| run_fused::<8>(b, h, simd, 8, 32)),
            ),
        ];
        let median = |mut t: Vec<f64>| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        };
        // µs per block for one pass of `f` over all blocks.
        let pass = |f: &mut dyn FnMut(usize)| {
            let s = std::time::Instant::now();
            for i in 0..BLOCKS {
                f(i);
            }
            s.elapsed().as_secs_f64() * 1e6 / BLOCKS as f64
        };

        for threads in [1usize, 4] {
            let pinned = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let pool = bench_pool(threads, mask, &pinned);
            pool.install(|| {
                println!(
                    "HCMIX_BENCH threads={threads} pinned_workers={}/{threads}",
                    pinned.load(std::sync::atomic::Ordering::Relaxed)
                );
                // Bits first (also the warm-up).
                let want: Vec<Mix> = (0..BLOCKS)
                    .map(|i| mix_steps_reference(&blocks[i], &hs[i]))
                    .collect();
                for (name, f) in &variants {
                    for i in 0..BLOCKS {
                        let (m, inj) = f(&blocks[i], &hs[i]);
                        assert_eq!(bits_of(&m), bits_of(&want[i].0), "{name} block {i}");
                        assert_eq!(
                            inj.as_deref().map(bits_of),
                            want[i].1.as_deref().map(bits_of),
                            "{name} inj block {i}"
                        );
                    }
                }

                // Per-step time of the step path, on each step's real inputs.
                let hn: Vec<Vec<f32>> = (0..BLOCKS).map(|i| blocks[i].step_norm(&hs[i])).collect();
                let mid_raw: Vec<Vec<f32>> = (0..BLOCKS)
                    .map(|i| {
                        let mut m = vec![0.0f32; lowrank];
                        blocks[i].step_down(&hn[i], linear_bf16_w, &mut m);
                        m
                    })
                    .collect();
                let mid: Vec<Vec<f32>> = mid_raw
                    .iter()
                    .enumerate()
                    .map(|(i, m)| {
                        let mut m = m.clone();
                        blocks[i].step_mid_act(&mut m);
                        m
                    })
                    .collect();
                let up: Vec<Vec<f32>> = (0..BLOCKS)
                    .map(|i| {
                        let mut u = vec![0.0f32; width];
                        blocks[i].step_up(&mid[i], linear_bf16_w, &mut u);
                        u
                    })
                    .collect();
                let mut o_mid = vec![0.0f32; lowrank];
                let mut o_up = vec![0.0f32; width];
                let mut o_mixed = vec![0.0f32; hidden];
                let mut o_inj = vec![0.0f32; hc];
                let mut steps: Vec<(&str, Vec<f64>)> = ["norm", "down", "mid", "up", "mix", "inject"]
                    .iter()
                    .map(|n| (*n, Vec::new()))
                    .collect();
                for _ in 0..ROUNDS {
                    for (k, (_, t)) in steps.iter_mut().enumerate() {
                        t.push(match k {
                            0 => pass(&mut |i| {
                                black_box(blocks[i].step_norm(black_box(&hs[i])));
                            }),
                            1 => pass(&mut |i| {
                                blocks[i].step_down(black_box(&hn[i]), linear_bf16_w, &mut o_mid)
                            }),
                            2 => pass(&mut |i| {
                                o_mid.copy_from_slice(&mid_raw[i]);
                                blocks[i].step_mid_act(black_box(&mut o_mid));
                            }),
                            3 => pass(&mut |i| {
                                blocks[i].step_up(black_box(&mid[i]), linear_bf16_w, &mut o_up)
                            }),
                            4 => pass(&mut |i| {
                                blocks[i].step_mix(black_box(&up[i]), &hn[i], &mut o_mixed)
                            }),
                            _ => pass(&mut |i| {
                                blocks[i].step_inject(black_box(&hn[i]), linear_bf16_w, &mut o_inj)
                            }),
                        });
                    }
                }
                black_box((&o_mid, &o_up, &o_mixed, &o_inj));
                let mut sum = 0.0;
                for (name, t) in steps {
                    let us = median(t);
                    sum += us;
                    println!("HCMIX_BENCH threads={threads} step={name} us_per_mix={us:.1}");
                }
                println!("HCMIX_BENCH threads={threads} step=sum us_per_mix={sum:.1}");

                // Whole mix, each variant, rotated order.
                let nv = variants.len();
                let mut t: Vec<Vec<f64>> = vec![Vec::new(); nv];
                for round in 0..ROUNDS {
                    for k in 0..nv {
                        let v = (round + k) % nv;
                        let f = &variants[v].1;
                        t[v].push(pass(&mut |i| {
                            black_box(f(&blocks[i], black_box(&hs[i])));
                        }));
                    }
                }
                let meds: Vec<f64> = t.into_iter().map(median).collect();
                for (v, (name, _)) in variants.iter().enumerate() {
                    println!(
                        "HCMIX_BENCH threads={threads} variant={name} us_per_mix={:.1} speedup_vs_steps_old={:.2}",
                        meds[v],
                        meds[0] / meds[v]
                    );
                }
            });
        }
        println!(
            "HCMIX_BENCH production mix = fused_r{MIX_ROWS} chunks={MIX_DOWN_CHUNK}/{MIX_UP_CHUNK}"
        );
    }

    /// The AVX2+FMA copies of the HC mix and residual-inject loops give the
    /// baseline's bits: Qwen4's `4 x 2048` stream and odd sizes. `up` is
    /// bf16-rounded, as the up projection writes it.
    #[test]
    fn hc_mix_and_inject_avx2_copies_match_base_bits() {
        if crate::qwen4::math::simd_test_gate("hc_mix_streams+hc_inject_streams") {
            #[cfg(target_arch = "x86_64")]
            {
                use crate::qwen4::math::simd_test_vec;
                let mut seed = 0x4c_0001u64;
                for (hc, hd) in [(4usize, 2048usize), (4, 2047), (3, 37), (1, 5)] {
                    let up: Vec<f32> = simd_test_vec(&mut seed, hc * hd)
                        .into_iter()
                        .map(to_bf16)
                        .collect();
                    let hn = simd_test_vec(&mut seed, hc * hd);
                    let (mut base, mut avx2) = (vec![0.0; hd], vec![f32::NAN; hd]);
                    mix_streams_body(hc, hd, &up, &hn, &mut base);
                    // SAFETY: AVX2 and FMA checked by the gate.
                    unsafe { mix_streams_avx2(hc, hd, &up, &hn, &mut avx2) };
                    assert_eq!(bits_of(&base), bits_of(&avx2), "mix hc={hc} hidden={hd}");

                    let h = simd_test_vec(&mut seed, hc * hd);
                    let out = simd_test_vec(&mut seed, hd);
                    let inj = simd_test_vec(&mut seed, hc);
                    let (mut base, mut avx2) = (h.clone(), h);
                    inject_streams_body(hd, &mut base, &out, &inj);
                    // SAFETY: AVX2 and FMA checked by the gate.
                    unsafe { inject_streams_avx2(hd, &mut avx2, &out, &inj) };
                    assert_eq!(bits_of(&base), bits_of(&avx2), "inject hc={hc} hidden={hd}");
                }
            }
        }
    }

    /// Per-call cost of the HC mix and inject loops at Qwen4's `4 x 2048`
    /// stream, baseline vs AVX2 copy, single thread. Run with
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib bench_simd -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_simd_hc() {
        use crate::qwen4::math::{simd_bench, simd_test_vec};
        let (hc, hd) = (4usize, 2048usize);
        let mut seed = 0x4c_0002u64;
        let up: Vec<f32> = simd_test_vec(&mut seed, hc * hd)
            .into_iter()
            .map(to_bf16)
            .collect();
        let hn = simd_test_vec(&mut seed, hc * hd);
        let out = simd_test_vec(&mut seed, hd);
        let inj: Vec<f32> = simd_test_vec(&mut seed, hc)
            .iter()
            .map(|v| v * 1e-3)
            .collect();
        let _ = sigmoid_lut();
        #[cfg(target_arch = "x86_64")]
        let on = crate::qwen4::math::avx2_fma();

        let mut mixed = vec![0.0f32; hd];
        let mut base = || {
            mix_streams_body(hc, hd, std::hint::black_box(&up), &hn, &mut mixed);
            std::hint::black_box(&mixed);
        };
        #[cfg(target_arch = "x86_64")]
        let mut mixed2 = vec![0.0f32; hd];
        #[cfg(target_arch = "x86_64")]
        let mut avx2 = || {
            // SAFETY: only passed to the bench when AVX2 and FMA are present.
            unsafe { mix_streams_avx2(hc, hd, std::hint::black_box(&up), &hn, &mut mixed2) };
            std::hint::black_box(&mixed2);
        };
        #[cfg(target_arch = "x86_64")]
        let avx2: Option<&mut dyn FnMut()> = if on { Some(&mut avx2) } else { None };
        #[cfg(not(target_arch = "x86_64"))]
        let avx2: Option<&mut dyn FnMut()> = None;
        simd_bench("hc_mix_streams_4x2048", 5_000, &mut base, avx2);

        let mut h = simd_test_vec(&mut seed, hc * hd);
        let mut base = || {
            inject_streams_body(hd, &mut h, std::hint::black_box(&out), &inj);
            std::hint::black_box(&h);
        };
        #[cfg(target_arch = "x86_64")]
        let mut h2 = simd_test_vec(&mut seed, hc * hd);
        #[cfg(target_arch = "x86_64")]
        let mut avx2 = || {
            // SAFETY: only passed to the bench when AVX2 and FMA are present.
            unsafe { inject_streams_avx2(hd, &mut h2, std::hint::black_box(&out), &inj) };
            std::hint::black_box(&h2);
        };
        #[cfg(target_arch = "x86_64")]
        let avx2: Option<&mut dyn FnMut()> = if on { Some(&mut avx2) } else { None };
        #[cfg(not(target_arch = "x86_64"))]
        let avx2: Option<&mut dyn FnMut()> = None;
        simd_bench("hc_inject_streams_4x2048", 5_000, &mut base, avx2);
    }
}
