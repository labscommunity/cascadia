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

use super::math::{gemma_rmsnorm, sigmoid, silu};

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

    /// [`Self::mix`] for `rows` stacked streams (`hs` is
    /// `rows * hc_count * hidden_size`), in ONE parallel region over rows
    /// instead of three tiny GEMV regions per row. Returns the mixed rows
    /// (`rows * hidden_size`) and, with `inject`, the injection weights
    /// (`rows * hc_count`). Bit-identical to calling `mix` per row: each row
    /// runs the same math with each GEMV output computed serially as
    /// `to_bf16(dot_bf16w(row_o, x))`, the exact per-output expression of
    /// `linear_bf16_w`'s default path. When `CASCADIA_BF16_GEMV_ROWS` selects
    /// a tiled GEMV instead, it falls back to `mix` per row.
    pub fn mix_batch(&self, hs: &[f32], rows: usize) -> (Vec<f32>, Option<Vec<f32>>) {
        use rayon::prelude::*;
        let width = self.hc_count * self.hidden_size;
        assert_eq!(hs.len(), rows * width, "hc mix_batch: bad stream width");
        let (hd, hc) = (self.hidden_size, self.hc_count);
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
        match inj.as_mut() {
            Some(inj_all) => mixed
                .par_chunks_mut(hd)
                .zip(inj_all.par_chunks_mut(hc))
                .zip(hs.par_chunks(width))
                .for_each(|((m, i), h)| self.mix_into(h, linear_bf16_w_serial, m, Some(i))),
            None => mixed
                .par_chunks_mut(hd)
                .zip(hs.par_chunks(width))
                .for_each(|(m, h)| self.mix_into(h, linear_bf16_w_serial, m, None)),
        }
        (mixed, inj)
    }

    /// The shared math of [`Self::mix`] and [`Self::mix_batch`]; `linear`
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

    /// Step 3: `mid = bf16(silu(bf16(mid / hc_count)))`.
    fn step_mid_act(&self, mid: &mut [f32]) {
        let inv_hc = 1.0 / self.hc_count as f32;
        for v in mid.iter_mut() {
            *v = to_bf16(silu(to_bf16(*v * inv_hc)));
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
    /// reference does.
    fn step_mix(&self, up: &[f32], hn: &[f32], mixed: &mut [f32]) {
        let inv_hc = 1.0 / self.hc_count as f32;
        mixed.fill(0.0);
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
        for v in raw.iter_mut() {
            *v = to_bf16(2.0 * sigmoid(to_bf16(*v * inv_hc)));
        }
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

#[cfg(test)]
mod tests {
    use super::*;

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
        let (hidden, hc) = (64, 4);
        for lowrank in [8, 16] {
            for inject in [false, true] {
                let b = block(&mut rng, hidden, hc, lowrank, inject);
                for rows in [1usize, 2, 5, 17] {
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

    /// Times each step of `mix_into` (single thread, the serial GEMV that
    /// `mix_batch` uses) over a 547-row prompt at the model's shape, and the
    /// whole parallel `mix_batch`. Run with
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
        for lowrank in [16usize, 32, 64, 128] {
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
            let total = median_ms(|| {
                time_ms(|| {
                    std::hint::black_box(b.mix_batch(&hs, rows));
                })
            });
            println!(
                "MIX_BENCH lowrank={lowrank} step=mix_batch_total ms={total:.3} threads={}",
                rayon::current_num_threads()
            );
        }
    }
}
