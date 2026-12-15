//! dsv4 numeric primitives: bf16 rounding, RMSNorm, Walsh-Hadamard, and the
//! QAT quant-dequant simulations (block FP8 e4m3 / FP4 e2m1 with power-of-2
//! scales) that DeepSeek-V4 applies at inference time.
//!
//! Bit-exactness contract (vs `tools/deepseek_v4_ref/kernels_ref.py`):
//! - `pow2_round_up` ports upstream `fast_round_scale`'s IEEE-754 bit trick
//!   verbatim, so scales are exact.
//! - `round_e4m3` / `round_e2m1` land exactly on the FP8/FP4 grids (RNE,
//!   ties-to-even-mantissa), so the quant sims are bit-exact.
//! - everything accumulates in f32 and rounds to bf16 at the same points the
//!   bf16 reference does.

/// Per-section decode profiler, gated by the `DSV4_PROFILE` env var. When the
/// var is unset `add`/`dump` are no-ops (only a cheap cached-bool check and an
/// unused `Instant`), so it is safe to leave wired into the hot path in
/// release builds. Set `DSV4_PROFILE=1` to have each `forward_layers_decode`
/// print the per-layer wall time split across the major sections — how the
/// GPU-expert build's decode budget was diagnosed (experts vs proj vs the
/// Sinkhorn/DSA glue). Not part of any correctness path.
///
/// Usage: `DSV4_PROFILE=1 cascadia worker …` → `DSV4_PROF decode wall_ms=…`
/// lines on stderr, one dump per decoded token (cumulative).
pub mod prof {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    use std::time::Instant;

    pub const PROJ: usize = 0; // attention projection GEMVs (wq_a/wq_b/wkv/wo)
    pub const INDEXER: usize = 1; // DSA indexer top-k selection
    pub const COMPRESS: usize = 2; // learned KV compressor
    pub const SPARSE: usize = 3; // sparse-attention softmax
    pub const SINK: usize = 4; // Hyper-Connections Sinkhorn mixing
    pub const EXPERTS: usize = 5; // routed + shared expert FFNs
    pub const WALL: usize = 6; // whole per-layer decode (denominator)
    const N: usize = 7;
    const NAMES: [&str; N] = [
        "proj", "indexer", "compress", "sparse", "sinkhorn", "experts", "WALL",
    ];
    static NS: [AtomicU64; N] = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];

    /// Cached `DSV4_PROFILE` check (read once).
    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("DSV4_PROFILE").is_ok())
    }

    /// Accumulate `since.elapsed()` into `bucket` (no-op when disabled).
    #[inline]
    pub fn add(bucket: usize, since: Instant) {
        if enabled() {
            NS[bucket].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    /// Print the cumulative per-section split as a share of WALL (no-op when
    /// disabled). Called once per decoded token; the last line before teardown
    /// is the whole-generation total.
    pub fn dump(tag: &str) {
        if !enabled() {
            return;
        }
        let wall = NS[WALL].load(Ordering::Relaxed).max(1);
        let mut summed = 0u64;
        eprintln!("DSV4_PROF {tag} wall_ms={:.1}", wall as f64 / 1e6);
        for i in 0..WALL {
            let v = NS[i].load(Ordering::Relaxed);
            summed += v;
            eprintln!(
                "  {:9} {:9.1} ms  {:4.1}%",
                NAMES[i],
                v as f64 / 1e6,
                v as f64 / wall as f64 * 100.0
            );
        }
        let resid = wall.saturating_sub(summed);
        eprintln!(
            "  {:9} {:9.1} ms  {:4.1}%  (gate/norm/rope/misc)",
            "other",
            resid as f64 / 1e6,
            resid as f64 / wall as f64 * 100.0
        );
    }
}

/// Round an f32 to the nearest bf16 value, returned as f32 (RNE).
///
/// Bit-identical to `half::bf16::from_f32(v).to_f32()` for every f32 input,
/// NaN payloads included (a NaN keeps its top 16 bits and gets the quiet bit
/// 0x0040 set, as half does); `to_bf16_matches_half_for_every_f32` checks all
/// 2^32 bit patterns. half decides "round up?" with a data-dependent branch on
/// bit 15, which mispredicts about half the time on real activations; here
/// round-to-nearest-even is plain integer arithmetic (add 0x7FFF plus the
/// lowest kept bit, then truncate) and the NaN case is a select, so the
/// compiler emits no branch and the batched GEMM store loop stays cheap.
#[inline]
pub fn to_bf16(v: f32) -> f32 {
    let x = v.to_bits();
    let rounded = x.wrapping_add(0x7FFF + ((x >> 16) & 1)) & 0xFFFF_0000;
    let nan = ((x >> 16) | 0x40) << 16;
    f32::from_bits(if x & 0x7FFF_FFFF > 0x7F80_0000 {
        nan
    } else {
        rounded
    })
}

/// In-place bf16 rounding of a whole buffer.
pub fn round_bf16(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = to_bf16(*v);
    }
}

/// 2^ceil(log2(x)) for positive normal x — upstream `fast_round_scale` /
/// `fast_log2_ceil` bit tricks, ported exactly.
#[inline]
pub fn pow2_round_up(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;
    let e = exp - 127 + if man != 0 { 1 } else { 0 };
    f32::from_bits((((e + 127) as u32) & 0xff) << 23)
}

/// Round-to-nearest-even onto the FP8 e4m3fn grid. Caller pre-clamps to
/// [-448, 448] (the quant sims always do).
#[inline]
pub fn round_e4m3(v: f32) -> f32 {
    if v == 0.0 {
        return 0.0;
    }
    let a = v.abs();
    let sign = if v < 0.0 { -1.0 } else { 1.0 };
    const MIN_NORMAL: f32 = 0.015625; // 2^-6
    if a < MIN_NORMAL {
        // subnormal grid: multiples of 2^-9
        let q = (a * 512.0).round_ties_even();
        return sign * q * (1.0 / 512.0);
    }
    // normal: RNE of the f32 mantissa down to 3 bits
    let bits = a.to_bits();
    const SHIFT: u32 = 23 - 3;
    let lsb = (bits >> SHIFT) & 1;
    let rounded = bits + ((1u32 << (SHIFT - 1)) - 1) + lsb;
    sign * f32::from_bits(rounded & !((1u32 << SHIFT) - 1))
}

/// e2m1 magnitude grid and RNE with ties-to-even-mantissa (grid entries with
/// even mantissa: 0, 1, 2, 4 at indices 0, 2, 4, 6).
const E2M1_GRID: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const E2M1_MID: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
const E2M1_TIE_IDX: [usize; 7] = [0, 2, 2, 4, 4, 6, 6];

/// Round-to-nearest-even onto the FP4 e2m1 grid. Caller pre-clamps to ±6.
#[inline]
pub fn round_e2m1(v: f32) -> f32 {
    let a = v.abs();
    let sign = if v < 0.0 { -1.0 } else { 1.0 };
    let mut idx = E2M1_MID.len(); // a >= all midpoints -> top bucket
    for (k, &m) in E2M1_MID.iter().enumerate() {
        if a < m {
            idx = k;
            break;
        }
        if a == m {
            return sign * E2M1_GRID[E2M1_TIE_IDX[k]];
        }
    }
    sign * E2M1_GRID[idx]
}

/// Block-wise FP8 quant-dequant sim (upstream `act_quant(..., inplace=True)`
/// with power-of-2 scales): per `block`-sized group along the last dim,
/// s = 2^ceil(log2(max(amax, 1e-4) / 448)), x <- bf16(e4m3(clamp(x/s)) * s).
pub fn act_quant_sim(x: &mut [f32], block: usize) {
    assert_eq!(x.len() % block, 0, "act_quant_sim: len % block != 0");
    for grp in x.chunks_mut(block) {
        let amax = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-4);
        let s = pow2_round_up(amax * (1.0 / 448.0));
        for v in grp.iter_mut() {
            let q = round_e4m3((*v / s).clamp(-448.0, 448.0));
            *v = to_bf16(q * s);
        }
    }
}

/// Block-wise FP4 quant-dequant sim (upstream `fp4_act_quant(...,
/// inplace=True)`): s = 2^ceil(log2(max(amax, 6*2^-126) / 6)),
/// x <- bf16(e2m1(clamp(x/s, ±6)) * s).
pub fn fp4_act_quant_sim(x: &mut [f32], block: usize) {
    assert_eq!(x.len() % block, 0, "fp4_act_quant_sim: len % block != 0");
    const AMAX_FLOOR: f32 = 6.0 * f32::MIN_POSITIVE * 0.5; // 6 * 2^-126 (2^-126 = MIN_POSITIVE)
    for grp in x.chunks_mut(block) {
        let amax = grp
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()))
            .max(6.0 * 2.0f32.powi(-126))
            .max(AMAX_FLOOR);
        let s = pow2_round_up(amax * (1.0 / 6.0));
        for v in grp.iter_mut() {
            let q = round_e2m1((*v / s).clamp(-6.0, 6.0));
            *v = to_bf16(q * s);
        }
    }
}

/// RMSNorm matching the reference: y = bf16(w * (x / sqrt(mean(x^2) + eps))),
/// all internal math f32, one bf16 rounding at the end. `x` is [rows, dim].
pub fn rmsnorm(x: &mut [f32], w: &[f32], eps: f32) {
    let dim = w.len();
    assert_eq!(x.len() % dim, 0, "rmsnorm: len % dim != 0");
    for row in x.chunks_mut(dim) {
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let r = 1.0 / (ms + eps).sqrt();
        for (v, &wi) in row.iter_mut().zip(w) {
            *v = to_bf16(*v * r * wi);
        }
    }
}

/// Per-head "plain" RMS normalisation used on q (`q *= rsqrt(mean(q^2)+eps)`)
/// — no weight, output bf16-rounded. `x` is [rows, dim].
pub fn rms_normalize(x: &mut [f32], dim: usize, eps: f32) {
    assert_eq!(x.len() % dim, 0);
    for row in x.chunks_mut(dim) {
        let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let r = 1.0 / (ms + eps).sqrt();
        for v in row.iter_mut() {
            *v = to_bf16(*v * r);
        }
    }
}

/// Walsh-Hadamard transform along the last dim (power of 2), scaled by
/// `scale`, f32 butterflies, output bf16-rounded (reference dtype behaviour).
pub fn hadamard(x: &mut [f32], dim: usize, scale: f32) {
    assert!(dim.is_power_of_two(), "hadamard: dim not a power of 2");
    assert_eq!(x.len() % dim, 0);
    for row in x.chunks_mut(dim) {
        let mut h = 1;
        while h < dim {
            let mut base = 0;
            while base < dim {
                for i in 0..h {
                    let a = row[base + i];
                    let b = row[base + h + i];
                    row[base + i] = a + b;
                    row[base + h + i] = a - b;
                }
                base += 2 * h;
            }
            h *= 2;
        }
        for v in row.iter_mut() {
            *v = to_bf16(*v * scale);
        }
    }
}

/// f32 dot product, AVX2+FMA when the CPU has it (8 lanes) else scalar.
/// The vectorised reduction sums in a different order than the scalar
/// left-to-right loop, so results differ by ULPs — the model tolerates that
/// (the same arch already runs coherently under AVX-512 vs scalar). Hosts
/// without AVX2 (e.g. arm64 dev machines) take the scalar path, so the golden
/// tests stay bit-identical there.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature-gated at runtime; slices are the same length.
            return unsafe { dot_avx2(a, b) };
        }
    }
    dot_scalar(a, b)
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for k in 0..a.len() {
        acc += a[k] * b[k];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = a.len().min(b.len());
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    // 4 independent accumulators hide FMA latency; 32 elems/iter.
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            acc1,
        );
        acc2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 16)),
            _mm256_loadu_ps(pb.add(i + 16)),
            acc2,
        );
        acc3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 24)),
            _mm256_loadu_ps(pb.add(i + 24)),
            acc3,
        );
        i += 32;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
        i += 8;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    // horizontal sum of the 8 lanes
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        total += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    total
}

/// f32 GEMV: y[o] = sum_k w[o*k_dim + k] * x[k]; output bf16-rounded
/// (the reference's F.linear on bf16 rounds its output to bf16).
///
/// Output rows are independent, so we split them across cores with rayon.
/// The per-row accumulation order is unchanged, so the result is BIT-IDENTICAL
/// to the sequential version — this is pure throughput, no numerics change.
/// The MoE experts + every attention projection funnel through here, so this
/// is where the CPU time is; a single scalar thread was using 1/8 of the box.
pub fn linear_bf16(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize, y: &mut [f32]) {
    use rayon::prelude::*;
    assert_eq!(x.len(), in_dim);
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(y.len(), out_dim);
    y.par_iter_mut().enumerate().for_each(|(o, yy)| {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        *yy = to_bf16(dot(row, x));
    });
}

/// Dot of bf16-bit weights `w` with f32 activations `x`. The weights are read
/// as 2-byte bf16 — half the memory traffic of an f32 row, which is the whole
/// point on the batch-1 attention projections (bandwidth-bound). Each weight
/// widens to f32 by the exact `<<16` bit expansion (bf16 is the top 16 bits of
/// an f32), then multiplies in f32. AVX2 widens 8 lanes per instruction; the
/// scalar fallback (non-x86 dev hosts) sums left-to-right so it matches a
/// `to_bf16`-then-`dot_scalar` weight exactly — the tiny goldens stay stable.
pub fn dot_bf16w(w: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: feature-gated at runtime; both reads are bounded by `n`.
            return unsafe { dot_bf16w_avx2(w, x) };
        }
    }
    dot_bf16w_scalar(w, x)
}

#[inline]
fn dot_bf16w_scalar(w: &[u16], x: &[f32]) -> f32 {
    let n = w.len().min(x.len());
    let mut acc = 0.0f32;
    for k in 0..n {
        acc += f32::from_bits((w[k] as u32) << 16) * x[k];
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16w_avx2(w: &[u16], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = w.len().min(x.len());
    let (pw, px) = (w.as_ptr(), x.as_ptr());
    let widen = |p: *const u16| -> __m256 {
        // load 8 bf16 bits -> zero-extend to u32 -> <<16 -> reinterpret f32
        let bits = _mm_loadu_si128(p as *const __m128i);
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16))
    };
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(widen(pw.add(i)), _mm256_loadu_ps(px.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(widen(pw.add(i + 8)), _mm256_loadu_ps(px.add(i + 8)), acc1);
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(widen(pw.add(i)), _mm256_loadu_ps(px.add(i)), acc0);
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
        total += f32::from_bits((*pw.add(i) as u32) << 16) * *px.add(i);
        i += 1;
    }
    total
}

/// The `CASCADIA_BF16_GEMV_ROWS` tile height (1, 2 or 4; default 1), read once.
#[cfg(target_arch = "x86_64")]
fn bf16_gemv_rows() -> usize {
    use std::sync::OnceLock;
    static ROWS: OnceLock<usize> = OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("CASCADIA_BF16_GEMV_ROWS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|r| matches!(r, 1 | 2 | 4))
            .unwrap_or(1)
    })
}

/// True when [`linear_bf16_w`] takes its default untiled path: every output
/// is `to_bf16(dot_bf16w(row_o, x))`. Callers that run that expression
/// serially themselves (to batch many tiny GEMVs into one parallel region)
/// must check this and fall back to [`linear_bf16_w`] when it is false.
pub(crate) fn bf16_gemv_rows_default() -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return bf16_gemv_rows() == 1;
    }
    true
}

/// [`linear_bf16`] with bf16-bit-stored weights (half the weight bandwidth).
/// Used for the attention projections, whose f32 weights dominated decode.
pub fn linear_bf16_w(x: &[f32], w: &[u16], out_dim: usize, in_dim: usize, y: &mut [f32]) {
    use rayon::prelude::*;
    assert_eq!(x.len(), in_dim);
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(y.len(), out_dim);
    // The optional row tiling below runs `bf16_rows_avx2` on full tiles and
    // `dot_bf16w` on the remainder, so it stays bit-identical to the untiled
    // path only while `dot_bf16w` has no AVX-512 variant (it does not today —
    // only scalar and AVX2). The int4 tiled path excludes AVX-512 hosts for
    // exactly this reason (see `expert_mmap::gemv_on`); mirror that exclusion
    // here if a `dot_bf16w_avx512` is ever added.
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        match bf16_gemv_rows() {
            2 => {
                linear_bf16_w_tiled::<2>(x, w, in_dim, y);
                return;
            }
            4 => {
                linear_bf16_w_tiled::<4>(x, w, in_dim, y);
                return;
            }
            _ => {}
        }
    }
    y.par_iter_mut().enumerate().for_each(|(o, yy)| {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        *yy = to_bf16(dot_bf16w(row, x));
    });
}

/// Same as [`linear_bf16`] but keeps the output in f32 (for the fp32 paths:
/// gate scores, compressor wkv/wgate). Bit-identical rayon parallelisation.
pub fn linear_f32(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize, y: &mut [f32]) {
    use rayon::prelude::*;
    assert_eq!(x.len(), in_dim);
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(y.len(), out_dim);
    y.par_iter_mut().enumerate().for_each(|(o, yy)| {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        *yy = dot(row, x);
    });
}

/// Minimum output rows per Rayon task in the tiled AVX2 BF16 path. This only
/// controls subdivision; matrix tails and per-row arithmetic are unchanged.
/// One preserves the original scheduling, including on unsupported paths.
pub fn bf16_gemv_min_rows() -> usize {
    use std::sync::OnceLock;
    static MIN_ROWS: OnceLock<usize> = OnceLock::new();
    *MIN_ROWS.get_or_init(|| {
        std::env::var("CASCADIA_BF16_GEMV_MIN_ROWS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|r| matches!(r, 1 | 16 | 32 | 64))
            .unwrap_or(1)
    })
}

/// Share activation loads across independent output rows, retaining the exact
/// two accumulator chains and horizontal reduction of dot_bf16w_avx2.
#[cfg(target_arch = "x86_64")]
fn linear_bf16_w_tiled<const ROWS: usize>(x: &[f32], w: &[u16], in_dim: usize, y: &mut [f32]) {
    use rayon::prelude::*;
    y.par_chunks_mut(ROWS)
        .with_min_len(bf16_gemv_min_rows().div_ceil(ROWS))
        .enumerate()
        .for_each(|(tile, out)| {
            let start = tile * ROWS * in_dim;
            if out.len() == ROWS {
                // SAFETY: caller checks AVX2/FMA. The validated matrix and activation
                // dimensions cover all ROWS rows; the kernel bounds every vector load.
                unsafe { bf16_rows_avx2::<ROWS>(&w[start..start + ROWS * in_dim], x, out) };
            } else {
                for (r, value) in out.iter_mut().enumerate() {
                    *value = to_bf16(dot_bf16w(
                        &w[start + r * in_dim..start + (r + 1) * in_dim],
                        x,
                    ));
                }
            }
        });
}

/// `y[r] = to_bf16(dot_bf16w_avx2(row r of w, x))` for `ROWS` rows of `w`
/// (each `x.len()` long) at once, sharing each activation load across the
/// rows. Each row keeps `dot_bf16w_avx2`'s two FMA chains, 8-wide tail,
/// horizontal sum and scalar tail, so the bits are the same.
///
/// # Safety
/// AVX2 and FMA must be available; `w.len() >= ROWS * x.len()` and
/// `y.len() >= ROWS`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn bf16_rows_avx2<const ROWS: usize>(w: &[u16], x: &[f32], y: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = x.len();
    let widen = |p: *const u16| -> __m256 {
        _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast())),
            16,
        ))
    };
    let mut a = [_mm256_setzero_ps(); ROWS];
    let mut b = [_mm256_setzero_ps(); ROWS];
    let mut i = 0;
    while i + 16 <= n {
        let x0 = _mm256_loadu_ps(x.as_ptr().add(i));
        let x1 = _mm256_loadu_ps(x.as_ptr().add(i + 8));
        for r in 0..ROWS {
            let row = w.as_ptr().add(r * n + i);
            a[r] = _mm256_fmadd_ps(widen(row), x0, a[r]);
            b[r] = _mm256_fmadd_ps(widen(row.add(8)), x1, b[r]);
        }
        i += 16;
    }
    if i + 8 <= n {
        let xv = _mm256_loadu_ps(x.as_ptr().add(i));
        for (r, acc) in a.iter_mut().enumerate() {
            *acc = _mm256_fmadd_ps(widen(w.as_ptr().add(r * n + i)), xv, *acc);
        }
        i += 8;
    }
    for r in 0..ROWS {
        let acc = _mm256_add_ps(a[r], b[r]);
        let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        let shuf = _mm_movehdup_ps(s);
        let sums = _mm_add_ps(s, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        for k in i..n {
            total += f32::from_bits((w[r * n + k] as u32) << 16) * x[k];
        }
        y[r] = to_bf16(total);
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod bf16_tiled_tests {
    use super::*;
    use half::bf16;

    #[test]
    fn tiled_rows_preserve_production_dot_bits_including_tails() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let mut seed = 20260912u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 40) as f32 / 16777216.0 - 0.5) * 0.3
        };
        for n in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 127, 256, 3072, 6144] {
            for rows in [1, 2, 3, 4, 5, 17, 65, 129] {
                // Offset the slices to cover unaligned loads, including odd rows.
                let storage: Vec<u16> = (0..rows * n + 1)
                    .map(|_| bf16::from_f32(next()).to_bits())
                    .collect();
                let w = &storage[1..];
                let input: Vec<f32> = (0..n + 1).map(|_| next()).collect();
                let x = &input[1..];
                let want: Vec<f32> = (0..rows)
                    .map(|r| to_bf16(dot_bf16w(&w[r * n..(r + 1) * n], x)))
                    .collect();
                let mut got2 = vec![f32::NAN; rows];
                let mut got4 = vec![f32::NAN; rows];
                let mut got8 = vec![f32::NAN; rows];
                linear_bf16_w_tiled::<2>(x, w, n, &mut got2);
                linear_bf16_w_tiled::<4>(x, w, n, &mut got4);
                linear_bf16_w_tiled::<8>(x, w, n, &mut got8);
                for r in 0..rows {
                    assert_eq!(
                        got2[r].to_bits(),
                        want[r].to_bits(),
                        "2-row n={n} rows={rows} r={r}"
                    );
                    assert_eq!(
                        got4[r].to_bits(),
                        want[r].to_bits(),
                        "4-row n={n} rows={rows} r={r}"
                    );
                    assert_eq!(
                        got8[r].to_bits(),
                        want[r].to_bits(),
                        "8-row n={n} rows={rows} r={r}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "walks all 2^32 f32 bit patterns; run with --release"
    )]
    fn to_bf16_matches_half_for_every_f32() {
        use rayon::prelude::*;
        const CHUNK: u64 = 1 << 20;
        let first_mismatch = (0..(1u64 << 32) / CHUNK)
            .into_par_iter()
            .filter_map(|c| {
                (c * CHUNK..(c + 1) * CHUNK).map(|x| x as u32).find(|&x| {
                    let v = f32::from_bits(x);
                    to_bf16(v).to_bits() != half::bf16::from_f32(v).to_f32().to_bits()
                })
            })
            .min();
        if let Some(x) = first_mismatch {
            panic!("to_bf16 differs from half for f32 bits {x:#010x} (first mismatch)");
        }
    }

    /// Debug CI skips the exhaustive test above. This test runs in debug.
    /// It checks fixed edge cases and a strided sample of all 2^32 patterns.
    #[test]
    fn to_bf16_matches_half_on_edge_cases_and_sample() {
        let fixed: &[u32] = &[
            // Ties: kept bit 0 rounds down, kept bit 1 rounds up.
            0x3F80_8000,
            0x3F81_8000,
            0xBF80_8000,
            0xBF81_8000,
            // Just below and just above a tie.
            0x3F80_7FFF,
            0x3F80_8001,
            0x3F81_7FFF,
            0x3F81_8001,
            // Largest finite f32, and values that round up to inf.
            0x7F7F_7FFF,
            0x7F7F_8000,
            0x7F7F_FFFF,
            0xFF7F_FFFF,
            // Infinities and zeros.
            0x7F80_0000,
            0xFF80_0000,
            0x0000_0000,
            0x8000_0000,
            // Smallest and largest subnormals.
            0x0000_0001,
            0x8000_0001,
            0x007F_FFFF,
            0x807F_FFFF,
            0x0000_8000,
            0x0001_8000,
            // Quiet NaNs.
            0x7FC0_0000,
            0xFFC0_0000,
            0x7FC0_0001,
            0x7FFF_FFFF,
            0xFFFF_FFFF,
            0x7FD2_3456,
            // Signalling NaNs: payload in high bits, in low bits only.
            0x7F80_0001,
            0xFF80_0001,
            0x7F80_FFFF,
            0x7FA0_0000,
            0xFFBF_FFFF,
            0x7F81_0000,
        ];
        // An odd prime stride walks about 65,550 patterns.
        let sample = (0..1u64 << 32).step_by(65_521).map(|x| x as u32);
        for x in fixed.iter().copied().chain(sample) {
            let v = f32::from_bits(x);
            assert_eq!(
                to_bf16(v).to_bits(),
                half::bf16::from_f32(v).to_f32().to_bits(),
                "to_bf16 differs from half for f32 bits {x:#010x}"
            );
        }
    }
}
