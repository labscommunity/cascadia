//! Qwen4 numeric primitives: Gemma-style `(1 + w)` RMSNorm (flat or grouped),
//! sigmoid-gated RMSNorm, partial RoPE (`rotate_half`), orthonormal FWHT-128
//! for `int4_had128` N-gram table decoding, and BF16-weight GEMV with raw f32
//! output (for router and `lm_head` logits).

use crate::dsv4::math::{dot_bf16w, to_bf16};

/// True when this CPU has AVX2 and FMA (checked once, then cached).
///
/// The plain element-wise loops of the decode path (GDN recurrence and conv,
/// HC mix and inject, the attention value update, [`gemma_rmsnorm`]) are
/// compiled twice from one `#[inline(always)]` body: as-is (baseline x86-64)
/// and inside an `#[target_feature(enable = "avx2,fma")]` wrapper, picked at
/// runtime with this check. Rust never contracts `a * b + c` into an FMA
/// without `mul_add` and never reorders a float reduction, so the AVX2 copy
/// only widens loops whose elements are independent: every element keeps its
/// bits, and serial sums stay serial.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx2_fma() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

/// Test gate for the AVX2-copy bit-equality tests: prints which path runs
/// and returns whether the AVX2 copy can run on this machine.
#[cfg(test)]
pub(crate) fn simd_test_gate(name: &str) -> bool {
    #[cfg(target_arch = "x86_64")]
    let on = avx2_fma();
    #[cfg(not(target_arch = "x86_64"))]
    let on = false;
    if on {
        println!("SIMD_TEST loop={name} path=avx2 vs base");
    } else {
        println!("SIMD_TEST loop={name} skipped: no AVX2+FMA on this machine (base only)");
    }
    on
}

/// `n` pseudo-random values in `[-2, 2)` for the AVX2-copy tests and benches
/// (a 64-bit LCG; `seed` advances).
#[cfg(test)]
pub(crate) fn simd_test_vec(seed: &mut u64, n: usize) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0
        })
        .collect()
}

/// Times `base` (and `avx2`, when given) single-threaded: median of 5 passes
/// of `calls` calls each, printed as
/// `SIMD_BENCH loop=<name> path=<base|avx2> us_per_call=<x>`.
#[cfg(test)]
pub(crate) fn simd_bench(
    name: &str,
    calls: usize,
    base: &mut dyn FnMut(),
    avx2: Option<&mut dyn FnMut()>,
) {
    let time = |f: &mut dyn FnMut()| {
        for _ in 0..calls / 10 + 1 {
            f();
        }
        let mut t: Vec<f64> = (0..5)
            .map(|_| {
                let s = std::time::Instant::now();
                for _ in 0..calls {
                    f();
                }
                s.elapsed().as_secs_f64() * 1e6 / calls as f64
            })
            .collect();
        t.sort_by(f64::total_cmp);
        t[2]
    };
    let b = time(base);
    println!("SIMD_BENCH loop={name} path=base us_per_call={b:.3}");
    match avx2 {
        Some(f) => {
            let a = time(f);
            println!("SIMD_BENCH loop={name} path=avx2 us_per_call={a:.3}");
            println!("SIMD_BENCH loop={name} speedup={:.2}", b / a);
        }
        None => println!("SIMD_BENCH loop={name} path=avx2 skipped: no AVX2+FMA"),
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Exact f32 results of a scalar function for all 65,536 bf16 bit patterns,
/// indexed by the pattern (`x.to_bits() >> 16`).
///
/// Built once by calling the function itself on every pattern, so a lookup
/// returns the same bits as the call (NaN payloads included). Only valid for
/// inputs that are already bf16-representable (low 16 bits zero): every call
/// site passes a `to_bf16` result or a projection output rounded to bf16.
pub(crate) struct Bf16Lut(Box<[f32; 1 << 16]>);

impl Bf16Lut {
    pub(crate) fn build(f: fn(f32) -> f32) -> Self {
        let v: Vec<f32> = (0..1u32 << 16)
            .map(|p| f(f32::from_bits(p << 16)))
            .collect();
        Self(v.into_boxed_slice().try_into().expect("65,536 entries"))
    }

    /// `f(x)` for a bf16-representable `x`.
    #[inline(always)]
    pub(crate) fn get(&self, x: f32) -> f32 {
        debug_assert!(
            x.to_bits() & 0xFFFF == 0,
            "Bf16Lut: input {x} ({:#010x}) is not bf16-representable",
            x.to_bits()
        );
        self.0[(x.to_bits() >> 16) as usize]
    }
}

/// [`sigmoid`] as an exact table over bf16 inputs (built on first use).
pub(crate) fn sigmoid_lut() -> &'static Bf16Lut {
    static T: std::sync::OnceLock<Bf16Lut> = std::sync::OnceLock::new();
    T.get_or_init(|| Bf16Lut::build(sigmoid))
}

/// [`silu`] as an exact table over bf16 inputs (built on first use).
pub(crate) fn silu_lut() -> &'static Bf16Lut {
    static T: std::sync::OnceLock<Bf16Lut> = std::sync::OnceLock::new();
    T.get_or_init(|| Bf16Lut::build(silu))
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Gemma-style RMSNorm: `bf16((x / sqrt(mean(x^2) + eps)) * (1.0 + w))`.
/// When `group_size` is `Some(g)`, normalises each contiguous chunk of `g`
/// elements independently (e.g. `g = 2048` across the 4 HC copies of an
/// `8192`-wide stream) while applying `w` element-wise (either full-length
/// `w.len() == x.len()` or per-group `w.len() == g`).
pub fn gemma_rmsnorm(x: &[f32], w: &[f32], eps: f32, group_size: Option<usize>) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if avx2_fma() {
        // SAFETY: AVX2 and FMA checked just above.
        return unsafe { gemma_rmsnorm_avx2(x, w, eps, group_size) };
    }
    gemma_rmsnorm_body(x, w, eps, group_size)
}

/// [`gemma_rmsnorm`] compiled for AVX2+FMA: the same source, so the same bits
/// (see [`avx2_fma`]).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn gemma_rmsnorm_avx2(
    x: &[f32],
    w: &[f32],
    eps: f32,
    group_size: Option<usize>,
) -> Vec<f32> {
    gemma_rmsnorm_body(x, w, eps, group_size)
}

#[inline(always)]
pub(crate) fn gemma_rmsnorm_body(
    x: &[f32],
    w: &[f32],
    eps: f32,
    group_size: Option<usize>,
) -> Vec<f32> {
    let n = x.len();
    let g = group_size.unwrap_or(n);
    assert!(
        g > 0 && n.is_multiple_of(g),
        "gemma_rmsnorm: len {n} % group {g} != 0"
    );
    assert!(
        w.len() == n || w.len() == g,
        "gemma_rmsnorm: weight len {} must match x len {n} or group {g}",
        w.len()
    );
    let mut out = vec![0.0f32; n];
    let w_full = w.len() == n;
    for (gi, (xc, oc)) in x.chunks_exact(g).zip(out.chunks_exact_mut(g)).enumerate() {
        let ms: f32 = xc.iter().map(|&v| v * v).sum::<f32>() / g as f32;
        let r = 1.0 / (ms + eps).sqrt();
        let w_off = if w_full { gi * g } else { 0 };
        for i in 0..g {
            oc[i] = to_bf16(xc[i] * r * (1.0 + w[w_off + i]));
        }
    }
    out
}

/// Sigmoid-gated RMSNorm writing directly into `out` (zero heap allocation).
/// `gate` must be bf16-representable (GDN's `in_proj_z` output, rounded to
/// bf16): its sigmoid comes from [`sigmoid_lut`].
#[inline]
pub fn rmsnorm_gated_sigmoid_into(x: &[f32], w: &[f32], gate: &[f32], eps: f32, out: &mut [f32]) {
    let dim = w.len();
    debug_assert_eq!(x.len(), dim);
    debug_assert_eq!(gate.len(), dim);
    debug_assert_eq!(out.len(), dim);
    let ms: f32 = x.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
    let r = 1.0 / (ms + eps).sqrt();
    let sig = sigmoid_lut();
    for i in 0..dim {
        let xn = to_bf16(x[i] * r);
        let scaled = to_bf16(w[i] * xn);
        out[i] = to_bf16(scaled * sig.get(gate[i]));
    }
}

/// Sigmoid-gated RMSNorm used at the output of Gated DeltaNet (`linear_attn.norm`).
/// Matches HF `Qwen4MoeRMSNormGated`: uses `w` directly (NOT `1.0 + w`),
/// rounds the normalized value to bf16 before multiplying by `w`, then gates
/// by `sigmoid(gate)` and rounds to bf16. `gate` must be bf16-representable.
pub fn rmsnorm_gated_sigmoid(x: &[f32], w: &[f32], gate: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; w.len()];
    rmsnorm_gated_sigmoid_into(x, w, gate, eps, &mut out);
    out
}

/// Compute `cos` and `sin` vectors of length `rot_dim` for absolute position `pos`,
/// matching `build_rope_1d` (half-split `[freqs, freqs]`, bf16-rounded).
pub fn rope_cos_sin(pos: usize, rot_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = rot_dim / 2;
    let mut cos = vec![0.0f32; rot_dim];
    let mut sin = vec![0.0f32; rot_dim];
    let p = pos as f64;
    for i in 0..half {
        let inv_freq = 1.0 / theta.powf((2 * i) as f64 / rot_dim as f64);
        let angle = (p * inv_freq) as f32;
        let c = to_bf16(angle.cos());
        let s = to_bf16(angle.sin());
        cos[i] = c;
        cos[i + half] = c;
        sin[i] = s;
        sin[i + half] = s;
    }
    (cos, sin)
}

/// Bounded-memory RoPE table with on-the-fly fallback past `cached_limit`.
/// Keeps startup memory tiny even when `max_seq` is 1,048,576 (1M native).
pub struct RopeCache {
    rot_dim: usize,
    theta: f64,
    cached_limit: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// Precompute at most 65,536 positions (~32 MiB at rot_dim=64); positions beyond
/// that compute sin/cos directly in ~100 ns per token.
const ROPE_PRECOMPUTE_CAP: usize = 65_536;

impl RopeCache {
    pub fn new(max_seq: usize, rot_dim: usize, theta: f64) -> Self {
        let cached_limit = max_seq.min(ROPE_PRECOMPUTE_CAP);
        let mut cos = vec![0.0f32; cached_limit * rot_dim];
        let mut sin = vec![0.0f32; cached_limit * rot_dim];
        let half = rot_dim / 2;
        let inv_freqs: Vec<f64> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f64 / rot_dim as f64))
            .collect();
        for pos in 0..cached_limit {
            let p = pos as f64;
            let base = pos * rot_dim;
            for i in 0..half {
                let angle = (p * inv_freqs[i]) as f32;
                let c = to_bf16(angle.cos());
                let s = to_bf16(angle.sin());
                cos[base + i] = c;
                cos[base + half + i] = c;
                sin[base + i] = s;
                sin[base + half + i] = s;
            }
        }
        Self {
            rot_dim,
            theta,
            cached_limit,
            cos,
            sin,
        }
    }

    pub fn rot_dim(&self) -> usize {
        self.rot_dim
    }

    /// Apply partial `rotate_half` RoPE to the first `rot_dim` lanes of `v`.
    pub fn apply_inplace(&self, v: &mut [f32], pos: usize) {
        if pos < self.cached_limit {
            let base = pos * self.rot_dim;
            apply_partial_rope_inplace(
                v,
                &self.cos[base..base + self.rot_dim],
                &self.sin[base..base + self.rot_dim],
            );
        } else {
            let (c, s) = rope_cos_sin(pos, self.rot_dim, self.theta);
            apply_partial_rope_inplace(v, &c, &s);
        }
    }
}

/// Apply `rotate_half` RoPE to `v[..rot_dim]`, leaving `v[rot_dim..]` untouched.
#[inline]
pub fn apply_partial_rope_inplace(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let r = cos.len();
    let half = r / 2;
    debug_assert!(v.len() >= r);
    for i in 0..half {
        let x1 = v[i];
        let x2 = v[i + half];
        let y1 = to_bf16(to_bf16(x1 * cos[i]) + to_bf16(-x2 * sin[i]));
        let y2 = to_bf16(to_bf16(x2 * cos[i + half]) + to_bf16(x1 * sin[i + half]));
        v[i] = y1;
        v[i + half] = y2;
    }
}

/// Orthonormal Walsh-Hadamard transform of length `n` (power of 2, e.g. 128),
/// scaling by `1 / sqrt(n)`. Symmetric (`H^T = H`) and self-inverse (`H * H = I`).
pub fn fwht_orthonormal(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let mut base = 0usize;
        while base < n {
            for i in 0..h {
                let a = x[base + i];
                let b = x[base + h + i];
                x[base + i] = a + b;
                x[base + h + i] = a - b;
            }
            base += 2 * h;
        }
        h <<= 1;
    }
    let scale = (n as f32).sqrt().recip();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// Rayon-parallel BF16-weight GEMV with **unrounded f32 output** (exact for
/// `lm_head` logits and MoE router logits).
pub fn linear_bf16_w_f32_out(x: &[f32], w: &[u16], out_dim: usize, in_dim: usize, y: &mut [f32]) {
    use rayon::prelude::*;
    assert_eq!(x.len(), in_dim);
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(y.len(), out_dim);
    if out_dim >= 256 {
        y.par_iter_mut().enumerate().for_each(|(o, yy)| {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            *yy = dot_bf16w(row, x);
        });
    } else {
        for (o, yy) in y.iter_mut().enumerate() {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            *yy = dot_bf16w(row, x);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The AVX2+FMA copy of `gemma_rmsnorm` returns the baseline's bits: the
    /// HC stream shape (`4 x 2048`, per-group weight), a QSA head (`256`),
    /// and odd lengths.
    #[test]
    fn gemma_rmsnorm_avx2_copy_matches_base_bits() {
        if simd_test_gate("gemma_rmsnorm") {
            #[cfg(target_arch = "x86_64")]
            {
                let mut seed = 0x5eed_0001u64;
                for (n, g, w_len) in [
                    (8192usize, Some(2048usize), 2048usize),
                    (8192, Some(2048), 8192),
                    (256, None, 256),
                    (111, Some(37), 37),
                    (7, None, 7),
                ] {
                    let x = simd_test_vec(&mut seed, n);
                    let w = simd_test_vec(&mut seed, w_len);
                    let base = gemma_rmsnorm_body(&x, &w, 1e-6, g);
                    // SAFETY: AVX2 and FMA checked by the gate.
                    let avx2 = unsafe { gemma_rmsnorm_avx2(&x, &w, 1e-6, g) };
                    assert_eq!(bits(&base), bits(&avx2), "n={n} group={g:?} w={w_len}");
                }
            }
        }
    }

    /// Per-call cost of `gemma_rmsnorm` at the HC stream shape, baseline vs
    /// AVX2 copy. Run with
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib bench_simd -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_simd_gemma_rmsnorm() {
        let mut seed = 0x5eed_0002u64;
        let x = simd_test_vec(&mut seed, 8192);
        let w = simd_test_vec(&mut seed, 2048);
        let mut base = || {
            std::hint::black_box(gemma_rmsnorm_body(
                std::hint::black_box(&x),
                &w,
                1e-6,
                Some(2048),
            ));
        };
        #[cfg(target_arch = "x86_64")]
        let mut avx2 = || {
            // SAFETY: only passed to the bench when AVX2 and FMA are present.
            std::hint::black_box(unsafe {
                gemma_rmsnorm_avx2(std::hint::black_box(&x), &w, 1e-6, Some(2048))
            });
        };
        #[cfg(target_arch = "x86_64")]
        let avx2: Option<&mut dyn FnMut()> = if avx2_fma() { Some(&mut avx2) } else { None };
        #[cfg(not(target_arch = "x86_64"))]
        let avx2: Option<&mut dyn FnMut()> = None;
        simd_bench("gemma_rmsnorm_8192", 2_000, &mut base, avx2);
    }

    /// Every bf16 pattern (NaNs and infinities included) looks up the exact
    /// bits the function returns.
    #[test]
    fn bf16_luts_match_their_functions_on_every_pattern() {
        for (name, lut, f) in [
            ("sigmoid", sigmoid_lut(), sigmoid as fn(f32) -> f32),
            ("silu", silu_lut(), silu),
        ] {
            for p in 0..1u32 << 16 {
                let x = f32::from_bits(p << 16);
                assert_eq!(
                    lut.get(x).to_bits(),
                    f(x).to_bits(),
                    "{name}: pattern {p:#06x} (x={x})"
                );
            }
        }
    }

    /// `rmsnorm_gated_sigmoid_into` with the table equals the libm `sigmoid`
    /// expression it replaced, on random bf16 gates.
    #[test]
    fn gated_rmsnorm_lut_matches_libm_sigmoid_bitwise() {
        let mut s = 0x9a7e_d5ee_d000_0001u64;
        let mut f = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };
        for dim in [1usize, 7, 128] {
            for mag in [0.5f32, 8.0, 100.0] {
                let x: Vec<f32> = (0..dim).map(|_| to_bf16(f() * 3.0)).collect();
                let w: Vec<f32> = (0..dim).map(|_| to_bf16(f())).collect();
                let gate: Vec<f32> = (0..dim).map(|_| to_bf16(f() * mag)).collect();
                // The pre-table body, verbatim.
                let ms: f32 = x.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
                let r = 1.0 / (ms + 1e-6).sqrt();
                let want: Vec<u32> = (0..dim)
                    .map(|i| {
                        let xn = to_bf16(x[i] * r);
                        let scaled = to_bf16(w[i] * xn);
                        to_bf16(scaled * sigmoid(gate[i])).to_bits()
                    })
                    .collect();
                let got: Vec<u32> = rmsnorm_gated_sigmoid(&x, &w, &gate, 1e-6)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                assert_eq!(got, want, "dim={dim} mag={mag}");
            }
        }
    }

    #[test]
    fn fwht_128_is_self_inverse() {
        let orig: Vec<f32> = (0..128).map(|i| (i as f32 - 64.0) * 0.03125).collect();
        let mut x = orig.clone();
        fwht_orthonormal(&mut x);
        fwht_orthonormal(&mut x);
        for (a, b) in orig.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5, "orig={a} roundtrip={b}");
        }
    }

    #[test]
    fn gemma_rmsnorm_grouped_matches_per_chunk() {
        let x = vec![1.0, 2.0, 3.0, 4.0, -2.0, 0.5, 1.5, -1.0];
        let w = vec![0.1, -0.2, 0.3, 0.0, 0.5, -0.1, 0.2, 0.4];
        let full = gemma_rmsnorm(&x, &w, 1e-6, Some(4));
        let g0 = gemma_rmsnorm(&x[..4], &w[..4], 1e-6, None);
        let g1 = gemma_rmsnorm(&x[4..], &w[4..], 1e-6, None);
        assert_eq!(&full[..4], &g0[..]);
        assert_eq!(&full[4..], &g1[..]);
    }

    #[test]
    fn rope_cache_fallback_matches_direct() {
        let cache = RopeCache::new(16, 8, 10_000_000.0);
        let mut v_cached = vec![0.5, -0.25, 1.0, 0.75, -0.5, 0.125, 0.25, -1.0, 3.0, 4.0];
        let mut v_direct = v_cached.clone();
        cache.apply_inplace(&mut v_cached, 10);
        let (c, s) = rope_cos_sin(10, 8, 10_000_000.0);
        apply_partial_rope_inplace(&mut v_direct, &c, &s);
        assert_eq!(v_cached, v_direct);
        // Untouched tail dims:
        assert_eq!(&v_cached[8..], &[3.0, 4.0]);
        // Beyond cached_limit (70_000 > 65_536):
        let mut v_far = vec![0.5, -0.25, 1.0, 0.75, -0.5, 0.125, 0.25, -1.0];
        let mut v_far_ref = v_far.clone();
        cache.apply_inplace(&mut v_far, 70_000);
        let (cf, sf) = rope_cos_sin(70_000, 8, 10_000_000.0);
        apply_partial_rope_inplace(&mut v_far_ref, &cf, &sf);
        assert_eq!(v_far, v_far_ref);
    }
}
