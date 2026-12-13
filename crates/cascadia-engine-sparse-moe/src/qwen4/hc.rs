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
        let mut mixed = vec![0.0f32; self.hidden_size];
        let mut inj = self.inject.as_ref().map(|_| vec![0.0f32; self.hc_count]);
        self.mix_into(h, linear_bf16_w, &mut mixed, inj.as_deref_mut());
        (mixed, inj)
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
    /// weights outer, 4-token tiles) with the mid activation between them,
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
    let inv_hc = 1.0 / hc_count as f32;
    let sigmoid = sigmoid_lut();
    mixed.fill(0.0);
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

    #[cfg(target_arch = "x86_64")]
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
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
                    assert_eq!(bits(&base), bits(&avx2), "mix hc={hc} hidden={hd}");

                    let h = simd_test_vec(&mut seed, hc * hd);
                    let out = simd_test_vec(&mut seed, hd);
                    let inj = simd_test_vec(&mut seed, hc);
                    let (mut base, mut avx2) = (h.clone(), h);
                    inject_streams_body(hd, &mut base, &out, &inj);
                    // SAFETY: AVX2 and FMA checked by the gate.
                    unsafe { inject_streams_avx2(hd, &mut avx2, &out, &inj) };
                    assert_eq!(bits(&base), bits(&avx2), "inject hc={hc} hidden={hd}");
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
