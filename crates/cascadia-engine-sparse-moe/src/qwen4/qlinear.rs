//! Quantized (INT4 group-32) and BF16 linear projections with runtime-dispatched
//! AVX-512 / AVX-VNNI / AVX2+FMA / scalar GEMV and multi-token tiled GEMM.
//!
//! Why this exists for Qwen4-35B-A3B:
//! - In BF16, `lm_head` (`248,320 x 2048` = `1,017 MB`) and the 40 attention +
//!   shared-expert shells (`~3,053 MB`) dominate per-token DRAM reads (`~4.07 GB`
//!   vs `~560 MB` for the 8 active `int4_bin` routed experts).
//! - One-shot load-time INT4 group-32 quantization cuts `lm_head` + shell bytes
//!   by **3.55x** (`4.07 GB -> 1.15 GB`), dropping total per-token reads from
//!   `~4.63 GB` to `~1.71 GB` and saving `~2.86 GiB` of resident RAM.
//! - Multi-token tiled GEMM (`forward_batch`) unpacks each 8-row weight block
//!   once per call and runs it over 8-token tiles (`u4 x s8`, the default), or
//!   reuses each weight group across up to 8 tokens (AVX-512) or 4 tokens
//!   (AVX2) in SIMD registers (`u4 x f32`), cutting prefill weight traffic
//!   while staying **bit-exact** with `forward_vec`.
//! - On x86_64, stage load also builds a [`Prepacked`] copy of each shell INT4
//!   matrix for single-token decode (`CASCADIA_QWEN4_PREPACK`, default on),
//!   read with plain loads instead of a per-token transpose; same bits.

use half::bf16;
use rayon::prelude::*;

use crate::dsv4::math::{dot_bf16w, linear_bf16_w, to_bf16};
use crate::dsv4::st::MappedBf16;

use super::math::linear_bf16_w_f32_out;

pub const INT4_GROUP_SIZE: usize = 32;
const MAX_TILE_AVX512: usize = 8;
const MAX_TILE_AVX2: usize = 4;

/// Quantization mode for Qwen4 shell projections and `lm_head`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShellQuant {
    Bf16,
    Int4,
}

impl ShellQuant {
    /// Resolve from `CASCADIA_QWEN4_SHELL_QUANT` (`int4` | `bf16` | `auto`).
    /// `auto` uses `Int4` for real-sized models (`hidden_size >= 512` and
    /// multiple of 32) and `Bf16` for tiny synthetic test fixtures.
    pub fn resolve(hidden_size: usize) -> Self {
        let raw = std::env::var("CASCADIA_QWEN4_SHELL_QUANT")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        let auto = if hidden_size >= 512 && hidden_size.is_multiple_of(INT4_GROUP_SIZE) {
            Self::Int4
        } else {
            Self::Bf16
        };
        match raw.as_deref() {
            None | Some("") | Some("auto") => auto,
            Some("bf16") => Self::Bf16,
            Some("int4") if hidden_size > 0 && hidden_size.is_multiple_of(INT4_GROUP_SIZE) => {
                Self::Int4
            }
            Some("int4") => {
                tracing::warn!(
                    hidden_size,
                    group_size = INT4_GROUP_SIZE,
                    "CASCADIA_QWEN4_SHELL_QUANT=int4 requires hidden_size > 0 and multiple of {INT4_GROUP_SIZE}; falling back to bf16"
                );
                Self::Bf16
            }
            Some(other) => {
                tracing::warn!(
                    value = other,
                    "unrecognized CASCADIA_QWEN4_SHELL_QUANT value; expected int4|bf16|auto"
                );
                auto
            }
        }
    }
}

/// Validated linear projection (BF16 owned, BF16 mmap, or INT4 group-32).
/// Inner representation is private so `INT4` alignment and buffer-length
/// invariants are enforced by construction.
pub struct QLinear(QLinearInner);

enum QLinearInner {
    Bf16 {
        w: Vec<u16>,
        out_dim: usize,
        in_dim: usize,
    },
    MappedBf16 {
        w: MappedBf16,
        out_dim: usize,
        in_dim: usize,
    },
    Int4 {
        packed: Vec<u8>,
        scales: Vec<u8>,
        out_dim: usize,
        in_dim: usize,
        /// The decode GEMV's copy of `packed` / `scales`, built at load by
        /// [`DecodePrepack::apply`]; `None` runs decode on the row-major
        /// bytes (same bits).
        #[cfg(target_arch = "x86_64")]
        prepacked: Option<Prepacked>,
    },
}

impl QLinear {
    pub fn out_dim(&self) -> usize {
        match &self.0 {
            QLinearInner::Bf16 { out_dim, .. }
            | QLinearInner::MappedBf16 { out_dim, .. }
            | QLinearInner::Int4 { out_dim, .. } => *out_dim,
        }
    }

    pub fn in_dim(&self) -> usize {
        match &self.0 {
            QLinearInner::Bf16 { in_dim, .. }
            | QLinearInner::MappedBf16 { in_dim, .. }
            | QLinearInner::Int4 { in_dim, .. } => *in_dim,
        }
    }

    pub fn is_int4(&self) -> bool {
        matches!(self.0, QLinearInner::Int4 { .. })
    }

    /// The decode GEMV's prepacked copy, if built.
    #[cfg(target_arch = "x86_64")]
    fn prepacked(&self) -> Option<&Prepacked> {
        match &self.0 {
            QLinearInner::Int4 { prepacked, .. } => prepacked.as_ref(),
            _ => None,
        }
    }

    /// Builds the decode GEMV's [`Prepacked`] copy of an INT4 matrix (kept
    /// beside `packed` / `scales`, which prompt GEMM and row slices read).
    /// Returns the bytes added: 0 if not INT4 or already built. Needs AVX2.
    #[cfg(target_arch = "x86_64")]
    fn build_decode_prepack(&mut self) -> usize {
        match &mut self.0 {
            QLinearInner::Int4 {
                packed,
                scales,
                out_dim,
                in_dim,
                prepacked: prepacked @ None,
            } => {
                let pk = Prepacked::build(packed, scales, *out_dim, *in_dim);
                let bytes = pk.bytes();
                *prepacked = Some(pk);
                bytes
            }
            _ => 0,
        }
    }

    /// Build from an owned BF16 weight matrix, optionally quantizing to INT4
    /// group-32 in parallel and dropping the BF16 buffer.
    pub fn from_bf16_vec(w: Vec<u16>, out_dim: usize, in_dim: usize, quant: ShellQuant) -> Self {
        assert_eq!(w.len(), out_dim * in_dim);
        if quant == ShellQuant::Int4 && in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE) {
            let (packed, scales) = quantize_bf16_to_int4(&w, out_dim, in_dim);
            Self(QLinearInner::Int4 {
                packed,
                scales,
                out_dim,
                in_dim,
                #[cfg(target_arch = "x86_64")]
                prepacked: None,
            })
        } else {
            Self(QLinearInner::Bf16 { w, out_dim, in_dim })
        }
    }

    /// Build from an mmap'd BF16 tensor; if `quant == Int4`, streams quantization
    /// directly from the mapping and releases the mapping immediately.
    pub fn from_mapped_bf16(
        w: MappedBf16,
        out_dim: usize,
        in_dim: usize,
        quant: ShellQuant,
    ) -> Self {
        assert_eq!(w.as_slice().len(), out_dim * in_dim);
        if quant == ShellQuant::Int4 && in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE) {
            let (packed, scales) = quantize_bf16_to_int4(w.as_slice(), out_dim, in_dim);
            Self(QLinearInner::Int4 {
                packed,
                scales,
                out_dim,
                in_dim,
                #[cfg(target_arch = "x86_64")]
                prepacked: None,
            })
        } else {
            Self(QLinearInner::MappedBf16 { w, out_dim, in_dim })
        }
    }

    /// Single-token GEMV: `y[o] = dot(W[o], x)` (optionally BF16-rounded).
    pub fn forward_vec(&self, x: &[f32], y: &mut [f32], round_bf16: bool) {
        super::prof::note_gemv();
        match &self.0 {
            QLinearInner::Bf16 { w, out_dim, in_dim } => {
                if round_bf16 {
                    linear_bf16_w(x, w, *out_dim, *in_dim, y);
                } else {
                    linear_bf16_w_f32_out(x, w, *out_dim, *in_dim, y);
                }
            }
            QLinearInner::MappedBf16 { w, out_dim, in_dim } => {
                let s = w.as_slice();
                if round_bf16 {
                    linear_bf16_w(x, s, *out_dim, *in_dim, y);
                } else {
                    linear_bf16_w_f32_out(x, s, *out_dim, *in_dim, y);
                }
            }
            QLinearInner::Int4 {
                packed,
                scales,
                out_dim,
                in_dim,
                ..
            } => {
                #[cfg(target_arch = "x86_64")]
                if let Some(pk) = self.prepacked() {
                    int4_gemv_prepacked(pk, packed, scales, *out_dim, *in_dim, x, y, round_bf16);
                    return;
                }
                int4_gemv_raw(packed, scales, *out_dim, *in_dim, x, y, round_bf16);
            }
        }
    }

    /// Multi-token tiled GEMM: `ys[t * out_dim + o] = dot(W[o], xs[t * in_dim..])`.
    /// Bit-exact with calling `forward_vec` per token.
    pub fn forward_batch(&self, xs: &[f32], rows: usize, ys: &mut [f32], round_bf16: bool) {
        let out_dim = self.out_dim();
        let in_dim = self.in_dim();
        assert_eq!(xs.len(), rows * in_dim);
        assert_eq!(ys.len(), rows * out_dim);
        if rows == 0 {
            return;
        }
        if rows == 1 {
            self.forward_vec(xs, ys, round_bf16);
            return;
        }
        // Batched prefill only (decode never gets here with `rows > 1`).
        super::prof::note_gemv();
        match &self.0 {
            QLinearInner::Bf16 { w, .. } => {
                bf16_gemm_raw(w, out_dim, in_dim, xs, rows, ys, round_bf16);
            }
            QLinearInner::MappedBf16 { w, .. } => {
                bf16_gemm_raw(w.as_slice(), out_dim, in_dim, xs, rows, ys, round_bf16);
            }
            QLinearInner::Int4 { packed, scales, .. } => {
                int4_gemm_raw(packed, scales, out_dim, in_dim, xs, rows, ys, round_bf16);
            }
        }
    }

    /// Project a contiguous slice of output rows `[row_start .. row_start + row_count)`
    /// for a single vector (used by QSA's dense fast-path to compute only `ik`).
    pub fn forward_row_slice_vec(
        &self,
        row_start: usize,
        row_count: usize,
        x: &[f32],
        y: &mut [f32],
        round_bf16: bool,
    ) {
        let in_dim = self.in_dim();
        assert!(row_start + row_count <= self.out_dim());
        assert_eq!(x.len(), in_dim);
        assert_eq!(y.len(), row_count);
        match &self.0 {
            QLinearInner::Bf16 { w, .. } => {
                let sub = &w[row_start * in_dim..(row_start + row_count) * in_dim];
                if round_bf16 {
                    linear_bf16_w(x, sub, row_count, in_dim, y);
                } else {
                    linear_bf16_w_f32_out(x, sub, row_count, in_dim, y);
                }
            }
            QLinearInner::MappedBf16 { w, .. } => {
                let sub = &w.as_slice()[row_start * in_dim..(row_start + row_count) * in_dim];
                if round_bf16 {
                    linear_bf16_w(x, sub, row_count, in_dim, y);
                } else {
                    linear_bf16_w_f32_out(x, sub, row_count, in_dim, y);
                }
            }
            QLinearInner::Int4 { packed, scales, .. } => {
                let ps = in_dim / 2;
                let ss = (in_dim / INT4_GROUP_SIZE) * 2;
                let p_sub = &packed[row_start * ps..(row_start + row_count) * ps];
                let s_sub = &scales[row_start * ss..(row_start + row_count) * ss];
                int4_gemv_raw(p_sub, s_sub, row_count, in_dim, x, y, round_bf16);
            }
        }
    }

    /// Batched projection of a contiguous slice of output rows.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_row_slice_batch(
        &self,
        row_start: usize,
        row_count: usize,
        xs: &[f32],
        rows: usize,
        ys: &mut [f32],
        round_bf16: bool,
    ) {
        let in_dim = self.in_dim();
        assert!(row_start + row_count <= self.out_dim());
        assert_eq!(xs.len(), rows * in_dim);
        assert_eq!(ys.len(), rows * row_count);
        if rows == 0 {
            return;
        }
        if rows == 1 {
            self.forward_row_slice_vec(row_start, row_count, xs, ys, round_bf16);
            return;
        }
        match &self.0 {
            QLinearInner::Bf16 { w, .. } => {
                let sub = &w[row_start * in_dim..(row_start + row_count) * in_dim];
                bf16_gemm_raw(sub, row_count, in_dim, xs, rows, ys, round_bf16);
            }
            QLinearInner::MappedBf16 { w, .. } => {
                let sub = &w.as_slice()[row_start * in_dim..(row_start + row_count) * in_dim];
                bf16_gemm_raw(sub, row_count, in_dim, xs, rows, ys, round_bf16);
            }
            QLinearInner::Int4 { packed, scales, .. } => {
                let ps = in_dim / 2;
                let ss = (in_dim / INT4_GROUP_SIZE) * 2;
                let p_sub = &packed[row_start * ps..(row_start + row_count) * ps];
                let s_sub = &scales[row_start * ss..(row_start + row_count) * ss];
                int4_gemm_raw(p_sub, s_sub, row_count, in_dim, xs, rows, ys, round_bf16);
            }
        }
    }
}

/// Parallel one-shot symmetric INT4 group-32 quantization from BF16 bits.
pub fn quantize_bf16_to_int4(w: &[u16], out_dim: usize, in_dim: usize) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(w.len(), out_dim * in_dim);
    assert!(
        in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
        "quantize_bf16_to_int4: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
    );
    if out_dim == 0 {
        return (Vec::new(), Vec::new());
    }
    let ng = in_dim / INT4_GROUP_SIZE;
    let packed_row_bytes = in_dim / 2;
    let scale_row_bytes = ng * 2;
    let mut packed = vec![0u8; out_dim * packed_row_bytes];
    let mut scales = vec![0u8; out_dim * scale_row_bytes];

    packed
        .par_chunks_exact_mut(packed_row_bytes)
        .zip(scales.par_chunks_exact_mut(scale_row_bytes))
        .enumerate()
        .for_each(|(r, (p_row, s_row))| {
            let w_row = &w[r * in_dim..(r + 1) * in_dim];
            for g in 0..ng {
                let base = g * INT4_GROUP_SIZE;
                let mut amax = 0.0f32;
                let mut vals = [0.0f32; INT4_GROUP_SIZE];
                for i in 0..INT4_GROUP_SIZE {
                    let v = f32::from_bits((w_row[base + i] as u32) << 16);
                    vals[i] = v;
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let s_bf16 = bf16::from_f32((amax / 7.0).max(1e-12));
                let s_bytes = s_bf16.to_le_bytes();
                s_row[g * 2] = s_bytes[0];
                s_row[g * 2 + 1] = s_bytes[1];
                let inv_s = 1.0 / s_bf16.to_f32();
                let p_base = g * (INT4_GROUP_SIZE / 2);
                for i in 0..INT4_GROUP_SIZE / 2 {
                    let q0 = (vals[2 * i] * inv_s).round().clamp(-7.0, 7.0) as i32 + 8;
                    let q1 = (vals[2 * i + 1] * inv_s).round().clamp(-7.0, 7.0) as i32 + 8;
                    p_row[p_base + i] = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
                }
            }
        });
    (packed, scales)
}

/// The `u4 x f32` kernels (the `CASCADIA_QWEN4_Q8_ACT=0` path).
#[derive(Clone, Copy, Debug)]
enum Int4Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

#[inline]
fn detect_int4_isa() -> Int4Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
            {
                return Int4Isa::Avx512;
            }
            return Int4Isa::Avx2;
        }
    }
    Int4Isa::Scalar
}

/// The int4 kernels this host runs, for benchmark output: `q8:<Q8Isa>` on
/// the `u4 x s8` path, else `f32:<Int4Isa>`.
#[cfg(test)]
pub(crate) fn int4_isa_name() -> String {
    if use_q8_activations() {
        format!("q8:{:?}", detect_q8_isa())
    } else {
        format!("f32:{:?}", detect_int4_isa())
    }
}

/// Whether to use per-32-group dynamic INT8 activation quantization (the
/// `u4 x s8` arithmetic, see [`Q8Act`]) on this host. Every host has it:
/// AVX-VNNI or AVX2+FMA kernels on x86_64, portable scalar code elsewhere,
/// all giving the same bits. Default: enabled (`CASCADIA_QWEN4_Q8_ACT=0`
/// reverts to `u4 x f32`).
#[inline]
fn use_q8_activations() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("CASCADIA_QWEN4_Q8_ACT")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        match raw.as_deref() {
            None | Some("") | Some("1") | Some("true") | Some("on") | Some("yes") => true,
            Some("0") | Some("false") | Some("off") | Some("no") => false,
            Some(other) => {
                tracing::warn!(
                    value = other,
                    "unrecognized CASCADIA_QWEN4_Q8_ACT value; expected 1|0|true|false|on|off|yes|no (defaulting to enabled)"
                );
                true
            }
        }
    })
}

/// `CASCADIA_QWEN4_PREPACK`: whether stage load builds the decode GEMV's
/// [`Prepacked`] copy of each shell INT4 matrix (see [`DecodePrepack`]).
/// Default: enabled; `0|false|off|no` turns it off (saves the copy's RAM).
#[inline]
fn prepack_switch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("CASCADIA_QWEN4_PREPACK")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase());
        match raw.as_deref() {
            None | Some("") | Some("1") | Some("true") | Some("on") | Some("yes") => true,
            Some("0") | Some("false") | Some("off") | Some("no") => false,
            Some(other) => {
                tracing::warn!(
                    value = other,
                    "unrecognized CASCADIA_QWEN4_PREPACK value; expected 1|0|true|false|on|off|yes|no (defaulting to enabled)"
                );
                true
            }
        }
    })
}

/// Whether a stage load prepacks its shell INT4 matrices for decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrepackMode {
    /// Built; decode runs on this host's `u4 x s8` SIMD kernel set.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    On(Q8Isa),
    /// Not built, for this reason; decode reads the row-major bytes.
    Off(&'static str),
}

/// The load-time decode prepack of one stage's shell INT4 matrices: on when
/// `CASCADIA_QWEN4_PREPACK` and `CASCADIA_QWEN4_Q8_ACT` are on and the host
/// has a SIMD `u4 x s8` kernel set (AVX2, AVX-VNNI or AVX-512-VNNI; never
/// off x86_64). Every shell INT4 matrix is prepacked, whatever its shape.
/// Counts the matrices and bytes added, for [`DecodePrepack::log`].
pub(crate) struct DecodePrepack {
    mode: PrepackMode,
    matrices: usize,
    extra_bytes: usize,
}

impl DecodePrepack {
    pub(crate) fn resolve() -> Self {
        let mode = if !prepack_switch() {
            PrepackMode::Off("CASCADIA_QWEN4_PREPACK=off")
        } else if !use_q8_activations() {
            PrepackMode::Off("CASCADIA_QWEN4_Q8_ACT=off")
        } else {
            match detect_q8_isa() {
                Q8Isa::Scalar => PrepackMode::Off("no_simd_u4xs8_kernels"),
                #[cfg(target_arch = "x86_64")]
                isa => PrepackMode::On(isa),
            }
        };
        Self {
            mode,
            matrices: 0,
            extra_bytes: 0,
        }
    }

    /// `q` with its decode copy built when prepack is on and `q` is INT4.
    pub(crate) fn apply(&mut self, #[allow(unused_mut)] mut q: QLinear) -> QLinear {
        #[cfg(target_arch = "x86_64")]
        if let PrepackMode::On(_) = self.mode {
            let bytes = q.build_decode_prepack();
            if bytes > 0 {
                self.matrices += 1;
                self.extra_bytes += bytes;
            }
        }
        q
    }

    /// One INFO line for the stage `[lo, hi)`: on or off (and why), the
    /// kernel set, matrices prepacked and the bytes added.
    pub(crate) fn log(&self, lo: usize, hi: usize) {
        let (prepack, kernels, reason) = match self.mode {
            PrepackMode::On(isa) => ("on", format!("{isa:?}"), "none"),
            PrepackMode::Off(why) => ("off", "none".to_string(), why),
        };
        tracing::info!(
            lo,
            hi,
            prepack,
            kernels = %kernels,
            reason,
            matrices = self.matrices,
            extra_bytes = self.extra_bytes,
            extra_mib = format_args!("{:.1}", self.extra_bytes as f64 / (1 << 20) as f64),
            "qwen4 decode prepack of shell int4 matrices"
        );
    }
}

/// The kernels that run the `u4 x s8` arithmetic on this host. Every
/// variant gives the same bits for every (row, token): AVX-VNNI where the
/// CPU has it (AVX-512 hosts included), else 256-bit AVX-512-VNNI (e.g. AMD
/// Zen 4), else AVX2+FMA, else portable scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Q8Isa {
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

#[inline]
fn detect_q8_isa() -> Q8Isa {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        if is_x86_feature_detected!("avxvnni") {
            return Q8Isa::AvxVnni;
        }
        if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") {
            return Q8Isa::Avx512Vnni;
        }
        return Q8Isa::Avx2;
    }
    Q8Isa::Scalar
}

/// `v.round().clamp(-127.0, 127.0) as i8`, bit-identical for every f32
/// (NaN gives 0, as `NaN as i8` does), without the `.round()`: baseline
/// x86-64 (SSE2, no `roundss`) has no round instruction, so `.round()` is a
/// libm `roundf` call per value. Clamp first so `as i32` is exact, then
/// round half away from zero from the exact fractional part.
#[inline(always)]
fn q8_round(v: f32) -> i8 {
    let c = v.clamp(-127.0, 127.0);
    let t = c as i32;
    let f = c - t as f32;
    (t + (f >= 0.5) as i32 - (f <= -0.5) as i32) as i8
}

/// Per-32-group Q8 quantization of ONE token row `xk` (`in_dim` values) into
/// `qk` (`in_dim` int8, 16 even columns then 16 odd columns per group, so
/// the low / high nibbles of packed byte `i` pair with `qk[i]` / `qk[16 + i]`),
/// `sk` (`ng` scales) and `nk` (`ng` values of `8 * sum(qk_group)`). The
/// single definition [`Q8Act::quantize`] and [`Q8Rows::quantize`] use, so a
/// row's bytes and floats are the same whichever of them quantized it.
fn q8_quantize_row(xk: &[f32], qk: &mut [i8], sk: &mut [f32], nk: &mut [i32]) {
    let ng = sk.len();
    debug_assert_eq!(xk.len(), ng * INT4_GROUP_SIZE);
    debug_assert_eq!(qk.len(), ng * INT4_GROUP_SIZE);
    debug_assert_eq!(nk.len(), ng);
    for g in 0..ng {
        let base = g * INT4_GROUP_SIZE;
        let mut amax = 0.0f32;
        for i in 0..INT4_GROUP_SIZE {
            let a = xk[base + i].abs();
            if a > amax {
                amax = a;
            }
        }
        let s = (amax / 127.0).max(1e-12);
        let inv_s = 1.0 / s;
        let mut sum_q = 0i32;
        for i in 0..16 {
            let qe = q8_round(xk[base + 2 * i] * inv_s);
            let qo = q8_round(xk[base + 2 * i + 1] * inv_s);
            qk[base + i] = qe;
            qk[base + 16 + i] = qo;
            sum_q += (qe as i32) + (qo as i32);
        }
        sk[g] = s;
        nk[g] = 8 * sum_q;
    }
}

/// `u4 x s8` activations of `b` tokens, token-major: `qx` (`b * in_dim`,
/// [`q8_quantize_row`]'s bytes), `sx` and `nb8` (`b * ng` each: the group
/// scale and `8 * sum(q)`).
///
/// The arithmetic every `u4 x s8` path computes for weight row `W` (packed
/// nibbles `u` in 0..=15 for `u - 8`, bf16 group scales `sw`) and token `k`:
/// per group `g`, ascending, from `acc = 0`,
/// `d = sum(u * q) - nb8[k, g]` (exact in i32: it is `sum((u - 8) * q)`),
/// `acc = fma(d as f32, sw * sx[k, g], acc)`; the output is `acc`, bf16-rounded
/// with `to_bf16` when asked. It depends only on the row's bytes and the
/// token's quantized values, never on the batch, the tile, the row's
/// position in a block or the kernel, so a token decoded alone or in any
/// batch gets the same bits.
struct Q8Act {
    qx: Vec<i8>,
    sx: Vec<f32>,
    nb8: Vec<i32>,
    ng: usize,
}

impl Q8Act {
    fn quantize(xs: &[f32], in_dim: usize, b: usize) -> Self {
        let ng = in_dim / INT4_GROUP_SIZE;
        let mut qx = vec![0i8; b * in_dim];
        let mut sx = vec![0.0f32; b * ng];
        let mut nb8 = vec![0i32; b * ng];
        for k in 0..b {
            q8_quantize_row(
                &xs[k * in_dim..(k + 1) * in_dim],
                &mut qx[k * in_dim..(k + 1) * in_dim],
                &mut sx[k * ng..(k + 1) * ng],
                &mut nb8[k * ng..(k + 1) * ng],
            );
        }
        Self { qx, sx, nb8, ng }
    }
}

/// Per-token Q8 quantization of `rows` activation rows, each row exactly as
/// [`Q8Act::quantize`] quantizes it (same per-row function), so any tile of
/// rows gathered from here equals `Q8Act::quantize` of the gathered f32 rows
/// byte for byte. Lets a batched prefill quantize each token once per layer
/// instead of once per (expert, projection) it visits. Layout: row `t` owns
/// `qx[t * in_dim..]`, `sx[t * ng..]` and `nb8[t * ng..]`.
pub(crate) struct Q8Rows {
    qx: Vec<i8>,
    sx: Vec<f32>,
    nb8: Vec<i32>,
    in_dim: usize,
    ng: usize,
    rows: usize,
}

impl Q8Rows {
    /// Quantize `rows` rows of `xs` (`rows * in_dim`), rows in parallel.
    pub(crate) fn quantize(xs: &[f32], rows: usize, in_dim: usize) -> Self {
        assert!(
            in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
            "Q8Rows: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
        );
        assert_eq!(xs.len(), rows * in_dim, "Q8Rows: xs length");
        let ng = in_dim / INT4_GROUP_SIZE;
        let mut qx = vec![0i8; rows * in_dim];
        let mut sx = vec![0.0f32; rows * ng];
        let mut nb8 = vec![0i32; rows * ng];
        if rows > 0 {
            qx.par_chunks_mut(in_dim)
                .zip(sx.par_chunks_mut(ng))
                .zip(nb8.par_chunks_mut(ng))
                .zip(xs.par_chunks(in_dim))
                .for_each(|(((qk, sk), nk), xk)| q8_quantize_row(xk, qk, sk, nk));
        }
        Self {
            qx,
            sx,
            nb8,
            in_dim,
            ng,
            rows,
        }
    }

    /// The activations of rows `idx` (in that order), equal to
    /// `Q8Act::quantize` over those f32 rows copied into one contiguous tile.
    fn gather(&self, idx: &[usize]) -> Q8Act {
        let (in_dim, ng, b) = (self.in_dim, self.ng, idx.len());
        let mut qx = vec![0i8; b * in_dim];
        let mut sx = vec![0.0f32; b * ng];
        let mut nb8 = vec![0i32; b * ng];
        for (k, &t) in idx.iter().enumerate() {
            qx[k * in_dim..(k + 1) * in_dim]
                .copy_from_slice(&self.qx[t * in_dim..(t + 1) * in_dim]);
            sx[k * ng..(k + 1) * ng].copy_from_slice(&self.sx[t * ng..(t + 1) * ng]);
            nb8[k * ng..(k + 1) * ng].copy_from_slice(&self.nb8[t * ng..(t + 1) * ng]);
        }
        Q8Act { qx, sx, nb8, ng }
    }
}

/// Whether `int4_gemm_raw` takes the `u4 x s8` path on this host:
/// `CASCADIA_QWEN4_Q8_ACT` on (the default; every host has the kernels).
/// Only then may a caller use [`int4_gemm_raw_q8rows`] in its place.
pub(crate) fn q8_path_active() -> bool {
    use_q8_activations()
}

/// One single-token activation vector prepared for INT4 group-32 rows, exactly
/// as `int4_gemv_raw` prepares it: the runtime ISA, plus the per-32-group Q8
/// quantization of `x` when the `u4 x s8` path is active. Every row computed
/// through [`Int4Act::rows`] is bit-identical to the matching `int4_gemv_raw`
/// output row (which is computed through `rows`) and, on the `u4 x s8` path,
/// to that token's row of `int4_gemm_raw` in any batch (see [`Q8Act`]).
pub(crate) struct Int4Act<'a> {
    isa: Int4Isa,
    x: &'a [f32],
    in_dim: usize,
    q8: Option<(Q8Isa, Q8Act)>,
}

impl<'a> Int4Act<'a> {
    pub(crate) fn prepare(x: &'a [f32], in_dim: usize) -> Self {
        Self::with_isa(
            x,
            in_dim,
            detect_int4_isa(),
            use_q8_activations().then(detect_q8_isa),
        )
    }

    /// [`Int4Act::prepare`] with the `u4 x f32` ISA and the `u4 x s8` kernels
    /// (`None`: the `u4 x f32` path) given instead of detected (tests and
    /// benchmarks compare ISAs on one host). Both must be supported by the CPU.
    fn with_isa(x: &'a [f32], in_dim: usize, isa: Int4Isa, q8: Option<Q8Isa>) -> Self {
        assert!(
            in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
            "Int4Act: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
        );
        assert_eq!(x.len(), in_dim);
        Self {
            isa,
            x,
            in_dim,
            q8: q8.map(|qi| (qi, Q8Act::quantize(x, in_dim, 1))),
        }
    }

    /// Rows per rayon task `int4_gemv_raw` uses for this activation (32 on the
    /// `u4 x s8` path, 16 otherwise).
    fn gemv_chunk(&self) -> usize {
        if self.q8.is_some() {
            Q8_ROW_CHUNK
        } else {
            16
        }
    }

    /// [`Int4Act::prepare`] with the `u4 x s8` path forced on or off (tests
    /// outside this module; `CASCADIA_QWEN4_Q8_ACT` is read once per process).
    #[cfg(test)]
    pub(crate) fn prepare_q8(x: &'a [f32], in_dim: usize, q8_on: bool) -> Self {
        Self::with_isa(x, in_dim, detect_int4_isa(), q8_on.then(detect_q8_isa))
    }

    /// Every field, as comparable values (tests): the ISAs, `x`'s address and
    /// bits, `in_dim`, and the Q8 bytes, scale bits, `nb8` and group count.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn fields(
        &self,
    ) -> (
        String,
        (usize, Vec<u32>),
        usize,
        Option<(String, Vec<i8>, Vec<u32>, Vec<i32>, usize)>,
    ) {
        (
            format!("{:?}", self.isa),
            (
                self.x.as_ptr() as usize,
                self.x.iter().map(|v| v.to_bits()).collect(),
            ),
            self.in_dim,
            self.q8.as_ref().map(|(qi, a)| {
                (
                    format!("{qi:?}"),
                    a.qx.clone(),
                    a.sx.iter().map(|v| v.to_bits()).collect(),
                    a.nb8.clone(),
                    a.ng,
                )
            }),
        )
    }

    /// One output row through [`Int4Act::rows`] (tests).
    #[cfg(test)]
    pub(crate) fn row(&self, p_row: &[u8], s_row: &[u8], round_bf16: bool) -> f32 {
        let mut v = [0.0f32; 1];
        self.rows(p_row, s_row, round_bf16, &mut v);
        v[0]
    }

    /// `out.len()` consecutive output rows: `p_rows` / `s_rows` hold exactly
    /// that many packed / scale rows back to back, bf16-rounded if asked. On
    /// the `u4 x s8` path, 8 rows per kernel pass ([`q8_gemv_rows`]); on the
    /// `u4 x f32` path, one row at a time.
    #[inline]
    pub(crate) fn rows(&self, p_rows: &[u8], s_rows: &[u8], round_bf16: bool, out: &mut [f32]) {
        let n = out.len();
        let ps = self.in_dim / 2;
        let ss = (self.in_dim / INT4_GROUP_SIZE) * 2;
        assert_eq!(p_rows.len(), n * ps, "Int4Act::rows: packed length");
        assert_eq!(s_rows.len(), n * ss, "Int4Act::rows: scales length");
        if let Some((isa, q8)) = &self.q8 {
            q8_gemv_rows(*isa, p_rows, s_rows, q8, self.in_dim, round_bf16, out);
            return;
        }
        for (i, slot) in out.iter_mut().enumerate() {
            let mut v = [0.0f32; 1];
            int4_dot_tile_with_isa(
                self.isa,
                &p_rows[i * ps..(i + 1) * ps],
                &s_rows[i * ss..(i + 1) * ss],
                self.x,
                self.in_dim,
                1,
                &mut v,
            );
            *slot = if round_bf16 { to_bf16(v[0]) } else { v[0] };
        }
    }
}

/// Raw INT4 group-32 GEMV (`y[r] = dot(W[r], x)`): the `u4 x s8` arithmetic
/// (default, every host; see [`Q8Act`]) or AVX-512 / AVX2 / scalar `u4 x f32`.
pub fn int4_gemv_raw(
    packed: &[u8],
    scales: &[u8],
    out_dim: usize,
    in_dim: usize,
    x: &[f32],
    y: &mut [f32],
    round_bf16: bool,
) {
    assert!(
        in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
        "int4_gemv_raw: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
    );
    let ps = in_dim / 2;
    let ss = (in_dim / INT4_GROUP_SIZE) * 2;
    assert_eq!(packed.len(), out_dim * ps);
    assert_eq!(scales.len(), out_dim * ss);
    assert_eq!(x.len(), in_dim);
    assert_eq!(y.len(), out_dim);

    let act = Int4Act::prepare(x, in_dim);
    let chunk = act.gemv_chunk();
    y.par_chunks_mut(chunk).enumerate().for_each(|(ci, out)| {
        let r0 = ci * chunk;
        let r1 = r0 + out.len();
        act.rows(
            &packed[r0 * ps..r1 * ps],
            &scales[r0 * ss..r1 * ss],
            round_bf16,
            out,
        );
    });
}

/// [`int4_gemv_raw`] reading the [`Prepacked`] copy `pk` of `packed` /
/// `scales` (same bits): same checks, same activation preparation and
/// 32-row rayon tasks. Falls back to `int4_gemv_raw` when the activation
/// has no SIMD `u4 x s8` kernel set (not reached: [`DecodePrepack`] builds
/// `pk` only when it has).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn int4_gemv_prepacked(
    pk: &Prepacked,
    packed: &[u8],
    scales: &[u8],
    out_dim: usize,
    in_dim: usize,
    x: &[f32],
    y: &mut [f32],
    round_bf16: bool,
) {
    assert!(
        in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
        "int4_gemv_prepacked: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
    );
    assert_eq!(pk.out_dim, out_dim);
    assert_eq!(pk.ng * INT4_GROUP_SIZE, in_dim);
    assert_eq!(x.len(), in_dim);
    assert_eq!(y.len(), out_dim);
    let act = Int4Act::prepare(x, in_dim);
    match &act.q8 {
        Some((isa, q8)) if !matches!(isa, Q8Isa::Scalar) => {
            q8_gemv_prepacked(*isa, pk, q8, round_bf16, y)
        }
        _ => int4_gemv_raw(packed, scales, out_dim, in_dim, x, y, round_bf16),
    }
}

/// Token tiles `(t0, b)` of up to `max_tile` tokens each, from `t0 = 0`, with
/// one shorter last tile. Each output is computed on its own inside a tile, so
/// the tile size never changes an output's bits.
fn token_tiles(rows: usize, max_tile: usize) -> Vec<(usize, usize)> {
    let mut tiles = Vec::with_capacity(rows.div_ceil(max_tile));
    let mut t0 = 0;
    while t0 < rows {
        let b = (rows - t0).min(max_tile);
        tiles.push((t0, b));
        t0 += b;
    }
    tiles
}

/// Batched GEMM driver, weights outer and token tiles inner: one parallel
/// region over chunks of `row_chunk` output rows, and inside each chunk every
/// token tile in `tiles` runs over the chunk's rows, so each weight row is
/// streamed from memory once per call (the chunk stays in L1/L2 across tiles)
/// instead of once per tile.
///
/// `kernel(r, ti, acc)` must write `dot(W[r], token t0 + k)` into `acc[k]` for
/// every `k < b`, where `(t0, b) = tiles[ti]` and `acc.len() == b`. The value
/// is bf16-rounded if `round_bf16` and stored at `ys[(t0 + k) * out_dim + r]`.
///
/// Scratch and copy-out as [`gemm_row_chunks`].
fn gemm_weights_outer<K>(
    out_dim: usize,
    rows: usize,
    tiles: &[(usize, usize)],
    row_chunk: usize,
    ys: &mut [f32],
    round_bf16: bool,
    kernel: K,
) where
    K: Fn(usize, usize, &mut [f32]) + Sync,
{
    gemm_row_chunks(out_dim, rows, row_chunk, ys, |r0, n_here, dst| {
        let mut acc = [0.0f32; MAX_TILE_AVX512];
        for (ti, &(t0, b)) in tiles.iter().enumerate() {
            for off in 0..n_here {
                kernel(r0 + off, ti, &mut acc[..b]);
                for k in 0..b {
                    dst[(t0 + k) * n_here + off] =
                        if round_bf16 { to_bf16(acc[k]) } else { acc[k] };
                }
            }
        }
    });
}

/// The parallel skeleton of the batched GEMM drivers: one parallel region
/// over chunks of `row_chunk` output rows, where `chunk(r0, n_here, dst)`
/// must write the output of row `r0 + off` for token `t` into
/// `dst[t * n_here + off]` for every `t < rows` and `off < n_here`; then a
/// second region copies the outputs into `ys[t * out_dim + r]`.
///
/// Scratch: `out_dim * rows` f32 (the size of `ys`), laid out per row chunk as
/// `[token][row in chunk]`, then copied into `ys` with one contiguous copy per
/// (token, chunk).
fn gemm_row_chunks<C>(out_dim: usize, rows: usize, row_chunk: usize, ys: &mut [f32], chunk: C)
where
    C: Fn(usize, usize, &mut [f32]) + Sync,
{
    debug_assert_eq!(ys.len(), rows * out_dim);
    if out_dim == 0 || rows == 0 {
        return;
    }
    let mut scratch = vec![0.0f32; out_dim * rows];
    scratch
        .par_chunks_mut(row_chunk * rows)
        .enumerate()
        .for_each(|(ci, dst)| chunk(ci * row_chunk, dst.len() / rows, dst));
    let n_chunks = out_dim.div_ceil(row_chunk);
    ys.par_chunks_mut(out_dim)
        .enumerate()
        .for_each(|(t, y_row)| {
            for ci in 0..n_chunks {
                let r0 = ci * row_chunk;
                let n_here = row_chunk.min(out_dim - r0);
                let src = &scratch[r0 * rows + t * n_here..r0 * rows + (t + 1) * n_here];
                y_row[r0..r0 + n_here].copy_from_slice(src);
            }
        });
}

/// Raw INT4 group-32 multi-token tiled GEMM (`ys[t * out_dim + r] = dot(W[r], xs[t * in_dim..])`).
/// Bit-exact with `int4_gemv_raw` for every `(t, r)`.
#[allow(clippy::too_many_arguments)]
pub fn int4_gemm_raw(
    packed: &[u8],
    scales: &[u8],
    out_dim: usize,
    in_dim: usize,
    xs: &[f32],
    rows: usize,
    ys: &mut [f32],
    round_bf16: bool,
) {
    if rows == 0 {
        return;
    }
    if rows == 1 {
        int4_gemv_raw(packed, scales, out_dim, in_dim, xs, ys, round_bf16);
        return;
    }
    assert!(
        in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
        "int4_gemm_raw: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
    );
    let ps = in_dim / 2;
    let ss = (in_dim / INT4_GROUP_SIZE) * 2;
    assert_eq!(packed.len(), out_dim * ps);
    assert_eq!(scales.len(), out_dim * ss);
    assert_eq!(xs.len(), rows * in_dim);
    assert_eq!(ys.len(), rows * out_dim);

    if use_q8_activations() {
        // 8-token tiles, each quantized up front.
        let tiles = token_tiles(rows, Q8_TILE_TOKENS);
        let acts: Vec<Q8Act> = tiles
            .par_iter()
            .map(|&(t0, b)| Q8Act::quantize(&xs[t0 * in_dim..(t0 + b) * in_dim], in_dim, b))
            .collect();
        q8_gemm(
            detect_q8_isa(),
            packed,
            scales,
            out_dim,
            in_dim,
            rows,
            &tiles,
            &acts,
            ys,
            round_bf16,
        );
        return;
    }
    let isa = detect_int4_isa();

    let max_tile = match isa {
        #[cfg(target_arch = "x86_64")]
        Int4Isa::Avx512 => MAX_TILE_AVX512,
        _ => MAX_TILE_AVX2,
    };

    // Token tiles of up to `max_tile` rows (8 on AVX-512, 4 on AVX2/scalar)
    // so all SIMD accumulators stay in hardware registers with zero stack spills.
    let tiles = token_tiles(rows, max_tile);
    gemm_weights_outer(out_dim, rows, &tiles, 16, ys, round_bf16, |r, ti, acc| {
        let (t0, b) = tiles[ti];
        let x_tile = &xs[t0 * in_dim..(t0 + b) * in_dim];
        let p_row = &packed[r * ps..(r + 1) * ps];
        let s_row = &scales[r * ss..(r + 1) * ss];
        int4_dot_tile_with_isa(isa, p_row, s_row, x_tile, in_dim, b, acc);
    });
}

/// [`int4_gemm_raw`] on the rows `row_idx` of already-quantized activations:
/// `ys[i * out_dim + r] = dot(W[r], token row_idx[i])`. Bit-identical to
/// `int4_gemm_raw` on those f32 rows gathered into one contiguous `xs` (and
/// to `int4_gemv_raw` per row): the same per-row quantized bytes (see
/// [`Q8Rows`]) and the same `u4 x s8` arithmetic (see [`Q8Act`]).
///
/// Only for the `u4 x s8` path: panics unless [`q8_path_active`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn int4_gemm_raw_q8rows(
    packed: &[u8],
    scales: &[u8],
    out_dim: usize,
    in_dim: usize,
    q8: &Q8Rows,
    row_idx: &[usize],
    ys: &mut [f32],
    round_bf16: bool,
) {
    let rows = row_idx.len();
    if rows == 0 {
        return;
    }
    assert_eq!(q8.in_dim, in_dim, "int4_gemm_raw_q8rows: in_dim");
    assert!(
        row_idx.iter().all(|&t| t < q8.rows),
        "int4_gemm_raw_q8rows: row index out of range ({} rows)",
        q8.rows
    );
    let ps = in_dim / 2;
    let ss = (in_dim / INT4_GROUP_SIZE) * 2;
    assert_eq!(packed.len(), out_dim * ps);
    assert_eq!(scales.len(), out_dim * ss);
    assert_eq!(ys.len(), rows * out_dim);
    assert!(
        q8_path_active(),
        "int4_gemm_raw_q8rows: the u4 x s8 path is not active on this host"
    );
    let tiles = token_tiles(rows, Q8_TILE_TOKENS);
    let acts: Vec<Q8Act> = tiles
        .par_iter()
        .map(|&(t0, b)| q8.gather(&row_idx[t0..t0 + b]))
        .collect();
    q8_gemm(
        detect_q8_isa(),
        packed,
        scales,
        out_dim,
        in_dim,
        rows,
        &tiles,
        &acts,
        ys,
        round_bf16,
    );
}

/// Weight rows per [`bf16_dot_tile_2x3_avx2`] call.
#[cfg(target_arch = "x86_64")]
const BF16_TILE_ROWS: usize = 2;
/// Tokens per [`bf16_dot_tile_2x3_avx2`] call.
#[cfg(target_arch = "x86_64")]
const BF16_TILE_TOKENS: usize = 3;

/// Raw BF16 multi-token tiled GEMM, bit-exact with `dot_bf16w`.
///
/// Weights outer, as [`gemm_weights_outer`]: one parallel task per 16 output
/// rows, and inside it every token tile over the task's rows. With AVX2+FMA
/// the tiles are 2 weight rows x 3 tokens ([`bf16_dot_tile_2x3_avx2`]), so
/// each widened weight vector serves 3 tokens and each loaded activation
/// vector 2 rows; a task's odd last row and a short last token tile (1 or
/// 2 tokens) run [`bf16_dot_tile_avx2_k`]. Measured on an AVX2 laptop part
/// against the former 1 row x 4 tokens: 1.35-1.41x on the HC mix's down
/// GEMM (256 x 8192) and 1.14-1.24x on its up GEMM (8192 x 256); 2 x 2 and
/// 3 x 2 were slower than 2 x 3. Both kernels compute every output with the
/// same operations in the same order, so the bits do not depend on the tile.
pub(crate) fn bf16_gemm_raw(
    w: &[u16],
    out_dim: usize,
    in_dim: usize,
    xs: &[f32],
    rows: usize,
    ys: &mut [f32],
    round_bf16: bool,
) {
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(xs.len(), rows * in_dim);
    assert_eq!(ys.len(), rows * out_dim);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let tiles = token_tiles(rows, BF16_TILE_TOKENS);
        let round = |v: f32| if round_bf16 { to_bf16(v) } else { v };
        gemm_row_chunks(out_dim, rows, 16, ys, |r0, n_here, dst| {
            let pairs = n_here / BF16_TILE_ROWS * BF16_TILE_ROWS;
            let mut acc = [0.0f32; BF16_TILE_TOKENS];
            for &(t0, b) in &tiles {
                let x_tile = &xs[t0 * in_dim..(t0 + b) * in_dim];
                let tiled = if b == BF16_TILE_TOKENS { pairs } else { 0 };
                for off in (0..tiled).step_by(BF16_TILE_ROWS) {
                    let r = r0 + off;
                    let mut o = [[0.0f32; BF16_TILE_TOKENS]; BF16_TILE_ROWS];
                    // SAFETY: AVX2+FMA detected at runtime; the slices are
                    // exactly 2 weight rows and 3 tokens of `in_dim`.
                    unsafe {
                        bf16_dot_tile_2x3_avx2(
                            &w[r * in_dim..(r + BF16_TILE_ROWS) * in_dim],
                            x_tile,
                            in_dim,
                            &mut o,
                        )
                    };
                    for (j, oj) in o.iter().enumerate() {
                        for (k, &v) in oj.iter().enumerate() {
                            dst[(t0 + k) * n_here + off + j] = round(v);
                        }
                    }
                }
                for off in tiled..n_here {
                    let r = r0 + off;
                    let w_row = &w[r * in_dim..(r + 1) * in_dim];
                    // SAFETY: AVX2+FMA detected at runtime; `x_tile` is `b`
                    // tokens of `in_dim` and `acc[..b]` has `b` outputs.
                    unsafe {
                        match b {
                            1 => bf16_dot_tile_avx2_k::<1>(w_row, x_tile, in_dim, &mut acc[..1]),
                            2 => bf16_dot_tile_avx2_k::<2>(w_row, x_tile, in_dim, &mut acc[..2]),
                            3 => bf16_dot_tile_avx2_k::<3>(w_row, x_tile, in_dim, &mut acc[..3]),
                            _ => unreachable!(),
                        }
                    }
                    for k in 0..b {
                        dst[(t0 + k) * n_here + off] = round(acc[k]);
                    }
                }
            }
        });
        return;
    }
    let tiles = token_tiles(rows, MAX_TILE_AVX2);
    gemm_weights_outer(out_dim, rows, &tiles, 16, ys, round_bf16, |r, ti, acc| {
        let (t0, b) = tiles[ti];
        let x_tile = &xs[t0 * in_dim..(t0 + b) * in_dim];
        let w_row = &w[r * in_dim..(r + 1) * in_dim];
        for k in 0..b {
            acc[k] = dot_bf16w(w_row, &x_tile[k * in_dim..(k + 1) * in_dim]);
        }
    });
}

/// 8 bf16-LE scales at `p` (16 bytes) as f32, exactly as `half::bf16::to_f32`
/// converts each: `bits << 16`, with a NaN (`bits & 0x7FFF > 0x7F80`) also
/// getting its quiet bit (`| 0x0040`) first.
///
/// # Safety
/// AVX2 must be available and `p..p + 16` readable.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn bf16x8_to_f32_avx2(p: *const u8) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let w = _mm256_cvtepu16_epi32(_mm_loadu_si128(p as *const __m128i));
    let nan = _mm256_cmpgt_epi32(
        _mm256_and_si256(w, _mm256_set1_epi32(0x7FFF)),
        _mm256_set1_epi32(0x7F80),
    );
    let w = _mm256_or_si256(w, _mm256_and_si256(nan, _mm256_set1_epi32(0x0040)));
    _mm256_castsi256_ps(_mm256_slli_epi32::<16>(w))
}

/// Output rows of one `u4 x s8` kernel block: the 8 int32 lanes of one YMM.
#[cfg(target_arch = "x86_64")]
const Q8_BLOCK_ROWS: usize = 8;
/// Output rows per rayon task of every `u4 x s8` driver (4 blocks).
const Q8_ROW_CHUNK: usize = 32;
/// Tokens per `u4 x s8` GEMM tile.
const Q8_TILE_TOKENS: usize = 8;
/// Tokens per GEMM kernel pass: 4 int32 sums + 4 f32 accumulators + weight,
/// broadcast and scale vectors stay within AVX2's 16 YMM registers (8 tokens
/// would need ~19 and spill). An 8-token tile runs as two passes.
#[cfg(target_arch = "x86_64")]
const Q8_PASS_TOKENS: usize = 4;
/// Bytes of one (block, group) unpacked for the GEMM kernel: 8 vectors of 32.
#[cfg(target_arch = "x86_64")]
const Q8_UNPACKED_BG: usize = Q8_BLOCK_ROWS * INT4_GROUP_SIZE;

/// The `u4 x s8` arithmetic (see [`Q8Act`]) for one weight row and token `k`
/// of `q8`, in portable scalar code, read straight from the row-major packed
/// bytes. The reference every SIMD kernel matches bit for bit, and the
/// kernel on hosts without AVX2.
fn q8_dot_scalar(p_row: &[u8], s_row: &[u8], q8: &Q8Act, k: usize) -> f32 {
    let ng = q8.ng;
    let in_dim = ng * INT4_GROUP_SIZE;
    let qx = &q8.qx[k * in_dim..(k + 1) * in_dim];
    let mut acc = 0.0f32;
    for g in 0..ng {
        let pg = &p_row[g * 16..g * 16 + 16];
        let qg = &qx[g * INT4_GROUP_SIZE..(g + 1) * INT4_GROUP_SIZE];
        let mut d = 0i32;
        for i in 0..16 {
            d += (pg[i] & 0x0F) as i32 * qg[i] as i32 + (pg[i] >> 4) as i32 * qg[16 + i] as i32;
        }
        d -= q8.nb8[k * ng + g];
        let sw = bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
        acc = (d as f32).mul_add(sw * q8.sx[k * ng + g], acc);
    }
    acc
}

/// The `u4 x s8` single-token rows: `out[r] = dot(W[r], token 0 of q8)` for
/// the `out.len()` row-major rows in `p_rows` / `s_rows`, bf16-rounded if
/// asked. Full 8-row blocks run the SIMD GEMV kernel (when `isa` has one),
/// which reads the 8 rows in place, and a final partial block runs it on a
/// zero-padded copy (as [`q8_gemm`] pads it), so SIMD hosts never use scalar
/// FMA; hosts without SIMD kernels run [`q8_dot_scalar`] (same bits).
fn q8_gemv_rows(
    isa: Q8Isa,
    p_rows: &[u8],
    s_rows: &[u8],
    q8: &Q8Act,
    in_dim: usize,
    round_bf16: bool,
    out: &mut [f32],
) {
    let ps = in_dim / 2;
    let ss = (in_dim / INT4_GROUP_SIZE) * 2;
    assert!(q8.ng * INT4_GROUP_SIZE == in_dim && q8.sx.len() >= q8.ng);
    let round = |v: f32| if round_bf16 { to_bf16(v) } else { v };
    #[allow(unused_mut)] // only the x86_64 SIMD blocks advance it
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if !matches!(isa, Q8Isa::Scalar) {
        let mut o = [0.0f32; Q8_BLOCK_ROWS];
        while done + Q8_BLOCK_ROWS <= out.len() {
            let r = done;
            q8_gemv_block(
                isa,
                &p_rows[r * ps..(r + Q8_BLOCK_ROWS) * ps],
                &s_rows[r * ss..(r + Q8_BLOCK_ROWS) * ss],
                q8,
                &mut o,
            );
            for (slot, &v) in out[r..r + Q8_BLOCK_ROWS].iter_mut().zip(&o) {
                *slot = round(v);
            }
            done += Q8_BLOCK_ROWS;
        }
        let rest = out.len() - done;
        if rest > 0 {
            let mut p8 = vec![0u8; Q8_BLOCK_ROWS * ps];
            let mut s8 = vec![0u8; Q8_BLOCK_ROWS * ss];
            p8[..rest * ps].copy_from_slice(&p_rows[done * ps..]);
            s8[..rest * ss].copy_from_slice(&s_rows[done * ss..]);
            q8_gemv_block(isa, &p8, &s8, q8, &mut o);
            for (slot, &v) in out[done..].iter_mut().zip(&o) {
                *slot = round(v);
            }
            done = out.len();
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = isa;
    for (i, slot) in out.iter_mut().enumerate().skip(done) {
        *slot = round(q8_dot_scalar(
            &p_rows[i * ps..(i + 1) * ps],
            &s_rows[i * ss..(i + 1) * ss],
            q8,
            0,
        ));
    }
}

/// The `u4 x s8` batched GEMM driver (`ys[t * out_dim + r]`, tokens in the
/// tiles `tiles` with activations `acts`): rayon over `Q8_ROW_CHUNK`-row
/// chunks with scratch `[token][row in chunk]` and one contiguous copy-out
/// per (token, chunk), as [`gemm_weights_outer`]. With SIMD kernels, each
/// chunk's 8-row blocks are unpacked once per call into the kernel's
/// interleaved layout (`q8_unpack_block`), then every tile runs over
/// every block in passes of up to `Q8_PASS_TOKENS` tokens. Every output is
/// the [`Q8Act`] arithmetic, bf16-rounded with `to_bf16` when asked.
#[allow(clippy::too_many_arguments)]
fn q8_gemm(
    isa: Q8Isa,
    packed: &[u8],
    scales: &[u8],
    out_dim: usize,
    in_dim: usize,
    rows: usize,
    tiles: &[(usize, usize)],
    acts: &[Q8Act],
    ys: &mut [f32],
    round_bf16: bool,
) {
    debug_assert_eq!(ys.len(), rows * out_dim);
    if out_dim == 0 || rows == 0 {
        return;
    }
    let ng = in_dim / INT4_GROUP_SIZE;
    let ps = in_dim / 2;
    let ss = ng * 2;
    assert!(acts.len() == tiles.len() && acts.iter().all(|a| a.ng == ng));
    let round = |v: f32| if round_bf16 { to_bf16(v) } else { v };
    let mut scratch = vec![0.0f32; out_dim * rows];
    match isa {
        Q8Isa::Scalar => {
            scratch
                .par_chunks_mut(Q8_ROW_CHUNK * rows)
                .enumerate()
                .for_each(|(ci, dst)| {
                    let r0 = ci * Q8_ROW_CHUNK;
                    let n_here = dst.len() / rows;
                    for (ti, &(t0, b)) in tiles.iter().enumerate() {
                        for off in 0..n_here {
                            let r = r0 + off;
                            let (p_row, s_row) =
                                (&packed[r * ps..(r + 1) * ps], &scales[r * ss..(r + 1) * ss]);
                            for k in 0..b {
                                dst[(t0 + k) * n_here + off] =
                                    round(q8_dot_scalar(p_row, s_row, &acts[ti], k));
                            }
                        }
                    }
                });
        }
        #[cfg(target_arch = "x86_64")]
        simd => {
            let ub = ng * Q8_UNPACKED_BG;
            let sb = ng * Q8_BLOCK_ROWS;
            scratch
                .par_chunks_mut(Q8_ROW_CHUNK * rows)
                .enumerate()
                .for_each_init(
                    || (Vec::<u8>::new(), Vec::<f32>::new()),
                    |(u_buf, sw_buf), (ci, dst)| {
                        let r0 = ci * Q8_ROW_CHUNK;
                        let n_here = dst.len() / rows;
                        let nblk = n_here.div_ceil(Q8_BLOCK_ROWS);
                        u_buf.resize(nblk * ub, 0);
                        sw_buf.resize(nblk * sb, 0.0);
                        for bi in 0..nblk {
                            let r = r0 + bi * Q8_BLOCK_ROWS;
                            let nr = (n_here - bi * Q8_BLOCK_ROWS).min(Q8_BLOCK_ROWS);
                            q8_unpack_block(
                                simd,
                                &packed[r * ps..(r + nr) * ps],
                                &scales[r * ss..(r + nr) * ss],
                                nr,
                                ng,
                                &mut u_buf[bi * ub..(bi + 1) * ub],
                                &mut sw_buf[bi * sb..(bi + 1) * sb],
                            );
                        }
                        let mut out = [[0.0f32; Q8_BLOCK_ROWS]; Q8_PASS_TOKENS];
                        for (ti, &(t0, b)) in tiles.iter().enumerate() {
                            for bi in 0..nblk {
                                let rows_here = (n_here - bi * Q8_BLOCK_ROWS).min(Q8_BLOCK_ROWS);
                                let mut k0 = 0;
                                while k0 < b {
                                    let nb = (b - k0).min(Q8_PASS_TOKENS);
                                    q8_gemm_pass(
                                        simd,
                                        &u_buf[bi * ub..(bi + 1) * ub],
                                        &sw_buf[bi * sb..(bi + 1) * sb],
                                        &acts[ti],
                                        k0,
                                        &mut out[..nb],
                                    );
                                    for (k, o) in out[..nb].iter().enumerate() {
                                        let base = (t0 + k0 + k) * n_here + bi * Q8_BLOCK_ROWS;
                                        for (d, &v) in
                                            dst[base..base + rows_here].iter_mut().zip(o.iter())
                                        {
                                            *d = round(v);
                                        }
                                    }
                                    k0 += nb;
                                }
                            }
                        }
                    },
                );
        }
    }
    let n_chunks = out_dim.div_ceil(Q8_ROW_CHUNK);
    ys.par_chunks_mut(out_dim)
        .enumerate()
        .for_each(|(t, y_row)| {
            for ci in 0..n_chunks {
                let r0 = ci * Q8_ROW_CHUNK;
                let n_here = Q8_ROW_CHUNK.min(out_dim - r0);
                let src = &scratch[r0 * rows + t * n_here..r0 * rows + (t + 1) * n_here];
                y_row[r0..r0 + n_here].copy_from_slice(src);
            }
        });
}

/// AVX-VNNI step: 4 `u8 x i8` products per i32 lane added to `acc` (exact).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
unsafe fn q8_step_vnni(
    acc: core::arch::x86_64::__m256i,
    w: core::arch::x86_64::__m256i,
    q: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    core::arch::x86_64::_mm256_dpbusd_avx_epi32(acc, w, q)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q8_finish_vnni(acc: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
    acc
}

/// AVX-512-VNNI step (256-bit, EVEX `vpdpbusd`): the same exact sums as
/// [`q8_step_vnni`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avx512vnni,avx512vl")]
#[inline]
unsafe fn q8_step_vnni512(
    acc: core::arch::x86_64::__m256i,
    w: core::arch::x86_64::__m256i,
    q: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    core::arch::x86_64::_mm256_dpbusd_epi32(acc, w, q)
}

/// AVX2 step: `vpmaddubsw` pairs (`|u0 q0 + u1 q1| <= 2 * 15 * 127`) summed
/// in i16: the 8 steps of a group reach at most `8 * 3810 = 30480`, so
/// neither the saturating `vpmaddubsw` nor the wrapping `vpaddw` changes a
/// value and [`q8_finish_avx2`] gives the exact sums `q8_step_vnni` gives.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q8_step_avx2(
    acc: core::arch::x86_64::__m256i,
    w: core::arch::x86_64::__m256i,
    q: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    _mm256_add_epi16(acc, _mm256_maddubs_epi16(w, q))
}

/// AVX2 finish: each row's two i16 lanes summed into its i32 lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q8_finish_avx2(acc: core::arch::x86_64::__m256i) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    _mm256_madd_epi16(acc, _mm256_set1_epi16(1))
}

/// Group `g` of 8 row-major rows at `pp` (row stride `ps`) as 4 chunk
/// vectors: chunk `c`, i32 lane `j` = row `j`'s packed bytes `g * 16 + 4c..+4`
/// (a 4x4 i32 transpose per 128-bit half: rows 0..3 low, 4..7 high).
///
/// # Safety
/// AVX2; `pp + j * ps + g * 16 .. + 16` readable for `j < 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q8_block_chunks(pp: *const u8, ps: usize, g: usize) -> [core::arch::x86_64::__m256i; 4] {
    use core::arch::x86_64::*;
    let mut a = [_mm256_setzero_si256(); 4];
    for (j, aj) in a.iter_mut().enumerate() {
        let lo = _mm_loadu_si128(pp.add(j * ps + g * 16) as *const __m128i);
        let hi = _mm_loadu_si128(pp.add((j + 4) * ps + g * 16) as *const __m128i);
        *aj = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
    }
    let t0 = _mm256_unpacklo_epi32(a[0], a[1]);
    let t1 = _mm256_unpackhi_epi32(a[0], a[1]);
    let t2 = _mm256_unpacklo_epi32(a[2], a[3]);
    let t3 = _mm256_unpackhi_epi32(a[2], a[3]);
    [
        _mm256_unpacklo_epi64(t0, t2),
        _mm256_unpackhi_epi64(t0, t2),
        _mm256_unpacklo_epi64(t1, t3),
        _mm256_unpackhi_epi64(t1, t3),
    ]
}

/// Scales of groups `g..g + gb` (`gb <= 8`) of 8 row-major scale rows at
/// `sp` (row stride `ss`) to `out[i * 8 + j]` = row `j`, group `g + i`, as
/// f32 with `half`'s exact bf16 decode: 8 full groups through
/// [`bf16x8_to_f32_avx2`] and an 8x8 transpose, fewer one by one.
///
/// # Safety
/// AVX2; the 8 rows' scale bytes for those groups readable; `out` holds
/// `gb * 8` floats.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn q8_block_scales(sp: *const u8, ss: usize, g: usize, gb: usize, out: *mut f32) {
    use core::arch::x86_64::*;
    if gb < 8 {
        for i in 0..gb {
            for j in 0..Q8_BLOCK_ROWS {
                let so = j * ss + (g + i) * 2;
                *out.add(i * Q8_BLOCK_ROWS + j) =
                    half::bf16::from_le_bytes([*sp.add(so), *sp.add(so + 1)]).to_f32();
            }
        }
        return;
    }
    let mut r = [_mm256_setzero_ps(); 8];
    for (j, rj) in r.iter_mut().enumerate() {
        *rj = bf16x8_to_f32_avx2(sp.add(j * ss + g * 2));
    }
    let t0 = _mm256_unpacklo_ps(r[0], r[1]);
    let t1 = _mm256_unpackhi_ps(r[0], r[1]);
    let t2 = _mm256_unpacklo_ps(r[2], r[3]);
    let t3 = _mm256_unpackhi_ps(r[2], r[3]);
    let t4 = _mm256_unpacklo_ps(r[4], r[5]);
    let t5 = _mm256_unpackhi_ps(r[4], r[5]);
    let t6 = _mm256_unpacklo_ps(r[6], r[7]);
    let t7 = _mm256_unpackhi_ps(r[6], r[7]);
    let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
    let o = [
        _mm256_permute2f128_ps::<0x20>(u0, u4),
        _mm256_permute2f128_ps::<0x20>(u1, u5),
        _mm256_permute2f128_ps::<0x20>(u2, u6),
        _mm256_permute2f128_ps::<0x20>(u3, u7),
        _mm256_permute2f128_ps::<0x31>(u0, u4),
        _mm256_permute2f128_ps::<0x31>(u1, u5),
        _mm256_permute2f128_ps::<0x31>(u2, u6),
        _mm256_permute2f128_ps::<0x31>(u3, u7),
    ];
    for (i, v) in o.iter().enumerate() {
        _mm256_storeu_ps(out.add(i * Q8_BLOCK_ROWS), *v);
    }
}

/// One 8-row block of `nr` row-major rows (`p` / `s`; rows `nr..8` are
/// zero nibbles and zero scales, computed and dropped by the caller)
/// unpacked for the GEMM kernel: `u[g * 256 + v * 32 + 4j + i]` = row `j`'s
/// nibble for `qx[g * 32 + 4v + i]` (low nibbles of packed bytes `4v..` for
/// `v < 4`, high nibbles of bytes `4(v - 4)..` for `v >= 4`), and
/// `sw[g * 8 + j]` = row `j`'s scale for group `g`. Full blocks on a SIMD
/// `isa` take the AVX2 transpose, the rest portable code (same bytes).
#[cfg(target_arch = "x86_64")]
fn q8_unpack_block(
    isa: Q8Isa,
    p: &[u8],
    s: &[u8],
    nr: usize,
    ng: usize,
    u: &mut [u8],
    sw: &mut [f32],
) {
    let (ps, ss) = (ng * 16, ng * 2);
    assert!(
        (1..=Q8_BLOCK_ROWS).contains(&nr)
            && p.len() >= nr * ps
            && s.len() >= nr * ss
            && u.len() >= ng * Q8_UNPACKED_BG
            && sw.len() >= ng * Q8_BLOCK_ROWS,
        "q8_unpack_block: bad shapes (nr={nr}, ng={ng})"
    );
    if nr == Q8_BLOCK_ROWS && !matches!(isa, Q8Isa::Scalar) {
        // SAFETY: every SIMD `Q8Isa` has AVX2 (verified by
        // `detect_q8_isa`); bounds asserted above.
        unsafe { q8_unpack_block_avx2(p, s, ng, u, sw) };
        return;
    }
    for g in 0..ng {
        for j in 0..Q8_BLOCK_ROWS {
            sw[g * Q8_BLOCK_ROWS + j] = if j < nr {
                bf16::from_le_bytes([s[j * ss + g * 2], s[j * ss + g * 2 + 1]]).to_f32()
            } else {
                0.0
            };
            for c in 0..4 {
                for i in 0..4 {
                    let b = if j < nr {
                        p[j * ps + g * 16 + 4 * c + i]
                    } else {
                        0
                    };
                    u[g * Q8_UNPACKED_BG + c * 32 + 4 * j + i] = b & 0x0F;
                    u[g * Q8_UNPACKED_BG + (c + 4) * 32 + 4 * j + i] = b >> 4;
                }
            }
        }
    }
}

/// [`q8_unpack_block`] of a full 8-row block, AVX2.
///
/// # Safety
/// AVX2; shapes as `q8_unpack_block` asserts for `nr = 8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q8_unpack_block_avx2(p: &[u8], s: &[u8], ng: usize, u: &mut [u8], sw: &mut [f32]) {
    use core::arch::x86_64::*;
    let (ps, ss) = (ng * 16, ng * 2);
    let mask = _mm256_set1_epi8(0x0F);
    let up = u.as_mut_ptr();
    for g in 0..ng {
        let ch = q8_block_chunks(p.as_ptr(), ps, g);
        for (c, &v) in ch.iter().enumerate() {
            let lo = _mm256_and_si256(v, mask);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask);
            _mm256_storeu_si256(up.add(g * Q8_UNPACKED_BG + c * 32) as *mut __m256i, lo);
            _mm256_storeu_si256(
                up.add(g * Q8_UNPACKED_BG + (c + 4) * 32) as *mut __m256i,
                hi,
            );
        }
    }
    let mut g = 0;
    while g < ng {
        let gb = (ng - g).min(8);
        q8_block_scales(
            s.as_ptr(),
            ss,
            g,
            gb,
            sw.as_mut_ptr().add(g * Q8_BLOCK_ROWS),
        );
        g += gb;
    }
}

/// Generates the `u4 x s8` GEMM pass kernel (`$pass`: one unpacked 8-row
/// block x `B` tokens `k0..k0 + B` of a tile), the GEMV block kernel
/// (`$gemv`: 8 row-major rows x token 0, interleave built in registers) and
/// the prepacked GEMV block kernel (`$pp`: one [`Prepacked`] block x token
/// 0, read with plain loads) for one integer step (`$step` / `$finish`).
/// All three compute, per row lane `j` and group `g` ascending:
/// `d = finish(sum over 8 steps) - nb8` (exact), `sv = sw[j] * sx`,
/// `acc[j] = fma(cvt(d), sv, acc[j])`: the [`Q8Act`] arithmetic, so all
/// equal [`q8_dot_scalar`] bit for bit.
macro_rules! q8_kernels {
    ($pass:ident, $gemv:ident, $pp:ident, $feat:literal, $step:ident, $finish:ident) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        unsafe fn $pass<const B: usize>(
            u: &[u8],
            sw: &[f32],
            q8: &Q8Act,
            k0: usize,
            out: &mut [[f32; Q8_BLOCK_ROWS]],
        ) {
            use core::arch::x86_64::*;
            let ng = q8.ng;
            let in_dim = ng * INT4_GROUP_SIZE;
            let up = u.as_ptr();
            let swp = sw.as_ptr();
            let qxp = q8.qx.as_ptr().add(k0 * in_dim);
            let sxp = q8.sx.as_ptr().add(k0 * ng);
            let nbp = q8.nb8.as_ptr().add(k0 * ng);
            let mut acc = [_mm256_setzero_ps(); B];
            for g in 0..ng {
                let mut isum = [_mm256_setzero_si256(); B];
                let wg = up.add(g * Q8_UNPACKED_BG);
                let qg = qxp.add(g * INT4_GROUP_SIZE);
                for v in 0..8 {
                    let wv = _mm256_loadu_si256(wg.add(v * 32) as *const __m256i);
                    for k in 0..B {
                        let q4 = (qg.add(k * in_dim + 4 * v) as *const i32).read_unaligned();
                        isum[k] = $step(isum[k], wv, _mm256_set1_epi32(q4));
                    }
                }
                let sw8 = _mm256_loadu_ps(swp.add(g * Q8_BLOCK_ROWS));
                for k in 0..B {
                    let d =
                        _mm256_sub_epi32($finish(isum[k]), _mm256_set1_epi32(*nbp.add(k * ng + g)));
                    let sv = _mm256_mul_ps(sw8, _mm256_set1_ps(*sxp.add(k * ng + g)));
                    acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sv, acc[k]);
                }
            }
            for k in 0..B {
                _mm256_storeu_ps(out[k].as_mut_ptr(), acc[k]);
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        unsafe fn $gemv(p8: &[u8], s8: &[u8], q8: &Q8Act, out: &mut [f32; Q8_BLOCK_ROWS]) {
            use core::arch::x86_64::*;
            let ng = q8.ng;
            let (ps, ss) = (ng * 16, ng * 2);
            let pp = p8.as_ptr();
            let qxp = q8.qx.as_ptr();
            let mask = _mm256_set1_epi8(0x0F);
            let mut acc = _mm256_setzero_ps();
            let mut sw_t = [0.0f32; 8 * Q8_BLOCK_ROWS];
            let mut g = 0usize;
            while g < ng {
                let gb = (ng - g).min(8);
                q8_block_scales(s8.as_ptr(), ss, g, gb, sw_t.as_mut_ptr());
                for i in 0..gb {
                    let gg = g + i;
                    let ch = q8_block_chunks(pp, ps, gg);
                    let qg = qxp.add(gg * INT4_GROUP_SIZE);
                    let mut isum = _mm256_setzero_si256();
                    for (c, &v) in ch.iter().enumerate() {
                        let lo = _mm256_and_si256(v, mask);
                        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask);
                        let qlo = (qg.add(4 * c) as *const i32).read_unaligned();
                        let qhi = (qg.add(16 + 4 * c) as *const i32).read_unaligned();
                        isum = $step(isum, lo, _mm256_set1_epi32(qlo));
                        isum = $step(isum, hi, _mm256_set1_epi32(qhi));
                    }
                    let d = _mm256_sub_epi32($finish(isum), _mm256_set1_epi32(q8.nb8[gg]));
                    let sv = _mm256_mul_ps(
                        _mm256_loadu_ps(sw_t.as_ptr().add(i * Q8_BLOCK_ROWS)),
                        _mm256_set1_ps(q8.sx[gg]),
                    );
                    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sv, acc);
                }
                g += gb;
            }
            _mm256_storeu_ps(out.as_mut_ptr(), acc);
        }

        /// # Safety
        /// `$feat`; `ch` / `sc` hold `q8.ng` groups of one prepacked block
        /// (`PP_CHUNK_BG` / `PP_SCALE_BG` bytes each); `q8` token 0 complete.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        unsafe fn $pp(ch: *const u8, sc: *const u8, q8: &Q8Act, out: &mut [f32; Q8_BLOCK_ROWS]) {
            use core::arch::x86_64::*;
            let ng = q8.ng;
            let qxp = q8.qx.as_ptr();
            let mask = _mm256_set1_epi8(0x0F);
            let mut acc = _mm256_setzero_ps();
            for g in 0..ng {
                let cg = ch.add(g * PP_CHUNK_BG);
                let v = [
                    _mm256_loadu_si256(cg as *const __m256i),
                    _mm256_loadu_si256(cg.add(32) as *const __m256i),
                    _mm256_loadu_si256(cg.add(64) as *const __m256i),
                    _mm256_loadu_si256(cg.add(96) as *const __m256i),
                ];
                let qg = qxp.add(g * INT4_GROUP_SIZE);
                let mut isum = _mm256_setzero_si256();
                for (c, &vc) in v.iter().enumerate() {
                    let lo = _mm256_and_si256(vc, mask);
                    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(vc), mask);
                    let qlo = (qg.add(4 * c) as *const i32).read_unaligned();
                    let qhi = (qg.add(16 + 4 * c) as *const i32).read_unaligned();
                    isum = $step(isum, lo, _mm256_set1_epi32(qlo));
                    isum = $step(isum, hi, _mm256_set1_epi32(qhi));
                }
                let d = _mm256_sub_epi32($finish(isum), _mm256_set1_epi32(q8.nb8[g]));
                let sv = _mm256_mul_ps(
                    bf16x8_to_f32_avx2(sc.add(g * PP_SCALE_BG)),
                    _mm256_set1_ps(q8.sx[g]),
                );
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), sv, acc);
            }
            _mm256_storeu_ps(out.as_mut_ptr(), acc);
        }
    };
}

q8_kernels!(
    q8_gemm_pass_avxvnni_k,
    q8_gemv_block_avxvnni_k,
    q8_gemv_pp_avxvnni_k,
    "avx2,fma,avxvnni",
    q8_step_vnni,
    q8_finish_vnni
);
q8_kernels!(
    q8_gemm_pass_avx512vnni_k,
    q8_gemv_block_avx512vnni_k,
    q8_gemv_pp_avx512vnni_k,
    "avx2,fma,avx512vnni,avx512vl",
    q8_step_vnni512,
    q8_finish_vnni
);
q8_kernels!(
    q8_gemm_pass_avx2_k,
    q8_gemv_block_avx2_k,
    q8_gemv_pp_avx2_k,
    "avx2,fma",
    q8_step_avx2,
    q8_finish_avx2
);

/// One GEMM kernel pass (tokens `k0..k0 + out.len()` of `q8`, at most
/// `Q8_PASS_TOKENS`, over one block unpacked by [`q8_unpack_block`]) on a
/// SIMD `isa`, bounds checked.
#[cfg(target_arch = "x86_64")]
fn q8_gemm_pass(
    isa: Q8Isa,
    u: &[u8],
    sw: &[f32],
    q8: &Q8Act,
    k0: usize,
    out: &mut [[f32; Q8_BLOCK_ROWS]],
) {
    let nb = out.len();
    let ng = q8.ng;
    let in_dim = ng * INT4_GROUP_SIZE;
    assert!(
        (1..=Q8_PASS_TOKENS).contains(&nb)
            && u.len() >= ng * Q8_UNPACKED_BG
            && sw.len() >= ng * Q8_BLOCK_ROWS
            && q8.qx.len() >= (k0 + nb) * in_dim
            && q8.sx.len() >= (k0 + nb) * ng
            && q8.nb8.len() >= (k0 + nb) * ng,
        "q8_gemm_pass: bad shapes (nb={nb}, k0={k0}, ng={ng})"
    );
    macro_rules! by_b {
        ($k:ident) => {
            match nb {
                1 => $k::<1>(u, sw, q8, k0, out),
                2 => $k::<2>(u, sw, q8, k0, out),
                3 => $k::<3>(u, sw, q8, k0, out),
                4 => $k::<4>(u, sw, q8, k0, out),
                _ => unreachable!(),
            }
        };
    }
    match isa {
        // SAFETY: AVX2+FMA+AVX-VNNI verified by `detect_q8_isa`; bounds asserted above.
        Q8Isa::AvxVnni => unsafe { by_b!(q8_gemm_pass_avxvnni_k) },
        // SAFETY: AVX2+FMA+AVX-512-VNNI/VL verified by `detect_q8_isa`; bounds asserted above.
        Q8Isa::Avx512Vnni => unsafe { by_b!(q8_gemm_pass_avx512vnni_k) },
        // SAFETY: AVX2+FMA verified by `detect_q8_isa`; bounds asserted above.
        Q8Isa::Avx2 => unsafe { by_b!(q8_gemm_pass_avx2_k) },
        Q8Isa::Scalar => unreachable!("q8_gemm_pass: no scalar pass kernel"),
    }
}

/// The GEMV kernel on one full 8-row block (`p8` / `s8`: 8 row-major rows)
/// and token 0 of `q8`, on a SIMD `isa`, bounds checked.
#[cfg(target_arch = "x86_64")]
fn q8_gemv_block(isa: Q8Isa, p8: &[u8], s8: &[u8], q8: &Q8Act, out: &mut [f32; Q8_BLOCK_ROWS]) {
    let ng = q8.ng;
    let in_dim = ng * INT4_GROUP_SIZE;
    assert!(
        p8.len() >= Q8_BLOCK_ROWS * in_dim / 2
            && s8.len() >= Q8_BLOCK_ROWS * ng * 2
            && q8.qx.len() >= in_dim
            && q8.sx.len() >= ng
            && q8.nb8.len() >= ng,
        "q8_gemv_block: bad shapes (ng={ng})"
    );
    match isa {
        // SAFETY: AVX2+FMA+AVX-VNNI verified by `detect_q8_isa`; bounds asserted above.
        Q8Isa::AvxVnni => unsafe { q8_gemv_block_avxvnni_k(p8, s8, q8, out) },
        // SAFETY: AVX2+FMA+AVX-512-VNNI/VL verified by `detect_q8_isa`; bounds asserted above.
        Q8Isa::Avx512Vnni => unsafe { q8_gemv_block_avx512vnni_k(p8, s8, q8, out) },
        // SAFETY: AVX2+FMA verified by `detect_q8_isa`; bounds asserted above.
        Q8Isa::Avx2 => unsafe { q8_gemv_block_avx2_k(p8, s8, q8, out) },
        Q8Isa::Scalar => unreachable!("q8_gemv_block: no scalar block kernel"),
    }
}

/// Bytes of one (8-row block, group) of [`Prepacked`] nibbles: 4 chunk vectors.
#[cfg(target_arch = "x86_64")]
const PP_CHUNK_BG: usize = 4 * 32;
/// Bytes of one (8-row block, group) of [`Prepacked`] bf16 scales: 8 rows.
#[cfg(target_arch = "x86_64")]
const PP_SCALE_BG: usize = Q8_BLOCK_ROWS * 2;

/// One 64-byte cache line: the [`Prepacked`] buffers' unit, so they start
/// on a line and no 32-byte chunk or 16-byte scale load splits one (a
/// `Vec<u8>` is only allocator-aligned).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

/// `n` zero bytes on whole, 64-byte-aligned lines.
#[cfg(target_arch = "x86_64")]
fn zeroed_lines(n: usize) -> Vec<Line> {
    vec![Line([0; 64]); n.div_ceil(64)]
}

#[cfg(target_arch = "x86_64")]
fn line_bytes(v: &[Line]) -> &[u8] {
    // SAFETY: `Line` is `repr(C)` over `[u8; 64]` (size 64, no padding), so
    // `v` is `v.len() * 64` initialized bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 64) }
}

#[cfg(target_arch = "x86_64")]
fn line_bytes_mut(v: &mut [Line]) -> &mut [u8] {
    // SAFETY: as `line_bytes`, borrowed mutably.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 64) }
}

/// [`q8_block_chunks`] of group `g`, stored to `dst` (128 bytes).
///
/// # Safety
/// AVX2; as `q8_block_chunks`; `dst..dst + 128` writable.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn store_block_chunks(p8: *const u8, ps: usize, g: usize, dst: *mut u8) {
    use core::arch::x86_64::*;
    for (c, v) in q8_block_chunks(p8, ps, g).iter().enumerate() {
        _mm256_storeu_si256(dst.add(c * 32) as *mut __m256i, *v);
    }
}

/// One int4 matrix in the layout the decode GEMV reads with plain loads,
/// built once at load from the row-major `packed` / `scales` (which stay,
/// for prompt GEMM and row slices). Per 8-row block `b` and group `g`,
/// ascending (`(b * ng + g)` order): `chunks[.. * PP_CHUNK_BG..]` = the 4
/// vectors [`q8_block_chunks`] returns for that group, stored back to back,
/// and `scales[.. * PP_SCALE_BG..]` = the 8 rows' bf16 scales of that group
/// in row order (the transpose [`q8_block_scales`] does, left as bf16 so
/// the layout moves the same bytes as the row-major one). The kernel
/// decodes them with [`bf16x8_to_f32_avx2`], the decode `q8_block_scales`
/// uses (bit-identical to `half`'s for the partial 8-group blocks). The
/// last block's missing rows are zero nibbles and zero scales, as
/// [`q8_gemv_rows`] pads them. Integer sums are exact and the float steps
/// run in the row-major kernel's order, so every output equals
/// [`q8_gemv_rows`]' bit for bit. Both buffers are 64-byte aligned.
#[cfg(target_arch = "x86_64")]
pub(crate) struct Prepacked {
    chunks: Vec<Line>,
    scales: Vec<Line>,
    out_dim: usize,
    ng: usize,
}

#[cfg(target_arch = "x86_64")]
impl Prepacked {
    /// Converts row-major `packed` / `scales` (`out_dim x in_dim`), 8-row
    /// blocks in parallel. Needs AVX2 (it stores `q8_block_chunks`).
    fn build(packed: &[u8], scales: &[u8], out_dim: usize, in_dim: usize) -> Self {
        assert!(
            is_x86_feature_detected!("avx2"),
            "Prepacked::build: AVX2 required"
        );
        assert!(
            in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
            "Prepacked::build: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
        );
        let ng = in_dim / INT4_GROUP_SIZE;
        let (ps, ss) = (in_dim / 2, ng * 2);
        assert!(
            packed.len() == out_dim * ps && scales.len() == out_dim * ss,
            "Prepacked::build: buffer lengths"
        );
        let blocks = out_dim.div_ceil(Q8_BLOCK_ROWS);
        let (cb, sb) = (ng * PP_CHUNK_BG, ng * PP_SCALE_BG);
        let mut chunks = zeroed_lines(blocks * cb);
        let mut sc_lines = zeroed_lines(blocks * sb);
        line_bytes_mut(&mut chunks)[..blocks * cb]
            .par_chunks_mut(cb)
            .zip(line_bytes_mut(&mut sc_lines)[..blocks * sb].par_chunks_mut(sb))
            .enumerate()
            .for_each(|(b, (cdst, sdst))| {
                let r0 = b * Q8_BLOCK_ROWS;
                let nr = Q8_BLOCK_ROWS.min(out_dim - r0);
                let padded;
                let p8: &[u8] = if nr == Q8_BLOCK_ROWS {
                    &packed[r0 * ps..(r0 + nr) * ps]
                } else {
                    let mut v = vec![0u8; Q8_BLOCK_ROWS * ps];
                    v[..nr * ps].copy_from_slice(&packed[r0 * ps..(r0 + nr) * ps]);
                    padded = v;
                    &padded
                };
                for g in 0..ng {
                    // SAFETY: AVX2 asserted above; `p8` holds 8 rows of `ps`
                    // bytes, `cdst` 128 bytes at `g * PP_CHUNK_BG`.
                    unsafe {
                        store_block_chunks(p8.as_ptr(), ps, g, cdst[g * PP_CHUNK_BG..].as_mut_ptr())
                    };
                    for j in 0..nr {
                        let so = (r0 + j) * ss + g * 2;
                        let d = g * PP_SCALE_BG + j * 2;
                        sdst[d..d + 2].copy_from_slice(&scales[so..so + 2]);
                    }
                }
            });
        Self {
            chunks,
            scales: sc_lines,
            out_dim,
            ng,
        }
    }

    /// Bytes this copy holds (nibbles and scales, whole lines).
    fn bytes(&self) -> usize {
        (self.chunks.len() + self.scales.len()) * 64
    }

    /// The nibble and scale buffers' base addresses `% 64` (0 for both:
    /// printed by the prepack bench as a check).
    #[cfg(test)]
    fn base_mod64(&self) -> (usize, usize) {
        (
            self.chunks.as_ptr() as usize % 64,
            self.scales.as_ptr() as usize % 64,
        )
    }

    /// Rows `r0..r0 + out.len()` (`r0` a multiple of 8) for token 0 of `q8`
    /// on the SIMD kernel set `isa`, bf16-rounded if asked, as
    /// [`q8_gemv_rows`] computes them from the row-major bytes.
    fn rows(&self, isa: Q8Isa, r0: usize, q8: &Q8Act, round_bf16: bool, out: &mut [f32]) {
        let ng = self.ng;
        assert!(
            r0.is_multiple_of(Q8_BLOCK_ROWS)
                && r0 + out.len() <= self.out_dim
                && q8.ng == ng
                && q8.qx.len() >= ng * INT4_GROUP_SIZE
                && q8.sx.len() >= ng
                && q8.nb8.len() >= ng,
            "Prepacked::rows: bad shapes (r0={r0}, n={}, ng={ng})",
            out.len()
        );
        let (cb, sb) = (ng * PP_CHUNK_BG, ng * PP_SCALE_BG);
        let (cbytes, sbytes) = (line_bytes(&self.chunks), line_bytes(&self.scales));
        let mut o = [0.0f32; Q8_BLOCK_ROWS];
        for (bi, ob) in out.chunks_mut(Q8_BLOCK_ROWS).enumerate() {
            let b = r0 / Q8_BLOCK_ROWS + bi;
            let ch = cbytes[b * cb..(b + 1) * cb].as_ptr();
            let sc = sbytes[b * sb..(b + 1) * sb].as_ptr();
            match isa {
                // SAFETY: AVX2+FMA+AVX-VNNI verified by `detect_q8_isa`; block
                // `b` in bounds (sliced above).
                Q8Isa::AvxVnni => unsafe { q8_gemv_pp_avxvnni_k(ch, sc, q8, &mut o) },
                // SAFETY: AVX2+FMA+AVX-512-VNNI/VL verified by `detect_q8_isa`; as above.
                Q8Isa::Avx512Vnni => unsafe { q8_gemv_pp_avx512vnni_k(ch, sc, q8, &mut o) },
                // SAFETY: AVX2+FMA verified by `detect_q8_isa`; as above.
                Q8Isa::Avx2 => unsafe { q8_gemv_pp_avx2_k(ch, sc, q8, &mut o) },
                Q8Isa::Scalar => unreachable!("Prepacked::rows: no scalar kernel"),
            }
            for (slot, &v) in ob.iter_mut().zip(&o) {
                *slot = if round_bf16 { to_bf16(v) } else { v };
            }
        }
    }
}

/// The prepacked decode GEMV: `y[r] = dot(W[r], token 0 of q8)` from `pk`,
/// rayon over `Q8_ROW_CHUNK`-row tasks as [`int4_gemv_raw`] runs the
/// `u4 x s8` path, so its bits equal `int4_gemv_raw`'s.
#[cfg(target_arch = "x86_64")]
fn q8_gemv_prepacked(isa: Q8Isa, pk: &Prepacked, q8: &Q8Act, round_bf16: bool, y: &mut [f32]) {
    assert_eq!(y.len(), pk.out_dim, "q8_gemv_prepacked: y length");
    y.par_chunks_mut(Q8_ROW_CHUNK)
        .enumerate()
        .for_each(|(ci, out)| pk.rows(isa, ci * Q8_ROW_CHUNK, q8, round_bf16, out));
}

#[inline]
fn int4_dot_tile_with_isa(
    isa: Int4Isa,
    p_row: &[u8],
    s_row: &[u8],
    x_tile: &[f32],
    in_dim: usize,
    b: usize,
    out: &mut [f32],
) {
    match isa {
        #[cfg(target_arch = "x86_64")]
        Int4Isa::Avx512 => unsafe {
            // SAFETY: AVX-512F/BW/VL verified by `detect_int4_isa`; slice bounds validated by caller.
            match b {
                1 => int4_dot_tile_avx512_k::<1>(p_row, s_row, x_tile, in_dim, out),
                2 => int4_dot_tile_avx512_k::<2>(p_row, s_row, x_tile, in_dim, out),
                3 => int4_dot_tile_avx512_k::<3>(p_row, s_row, x_tile, in_dim, out),
                4 => int4_dot_tile_avx512_k::<4>(p_row, s_row, x_tile, in_dim, out),
                5 => int4_dot_tile_avx512_k::<5>(p_row, s_row, x_tile, in_dim, out),
                6 => int4_dot_tile_avx512_k::<6>(p_row, s_row, x_tile, in_dim, out),
                7 => int4_dot_tile_avx512_k::<7>(p_row, s_row, x_tile, in_dim, out),
                8 => int4_dot_tile_avx512_k::<8>(p_row, s_row, x_tile, in_dim, out),
                _ => unreachable!(),
            }
        },
        #[cfg(target_arch = "x86_64")]
        Int4Isa::Avx2 => unsafe {
            // SAFETY: AVX2+FMA verified by `detect_int4_isa`; slice bounds validated by caller.
            match b {
                1 => int4_dot_tile_avx2_k::<1>(p_row, s_row, x_tile, in_dim, out),
                2 => int4_dot_tile_avx2_k::<2>(p_row, s_row, x_tile, in_dim, out),
                3 => int4_dot_tile_avx2_k::<3>(p_row, s_row, x_tile, in_dim, out),
                4 => int4_dot_tile_avx2_k::<4>(p_row, s_row, x_tile, in_dim, out),
                _ => unreachable!(),
            }
        },
        Int4Isa::Scalar => int4_dot_tile_scalar(p_row, s_row, x_tile, in_dim, b, out),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn int4_dot_tile_avx512_k<const B: usize>(
    p_row: &[u8],
    s_row: &[u8],
    x_tile: &[f32],
    in_dim: usize,
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let ng = in_dim / INT4_GROUP_SIZE;
    let lo_mask = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);
    let mut acc_lo = [_mm512_setzero_ps(); B];
    let mut acc_hi = [_mm512_setzero_ps(); B];
    let xp = x_tile.as_ptr();
    for g in 0..ng {
        let s = half::bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
        let sv = _mm512_set1_ps(s);
        let pk = _mm_loadu_si128(p_row.as_ptr().add(g * 16) as *const __m128i);
        let low = _mm_sub_epi8(_mm_and_si128(pk, lo_mask), bias);
        let high = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(pk), lo_mask), bias);
        let il = _mm_unpacklo_epi8(low, high);
        let ih = _mm_unpackhi_epi8(low, high);
        let w0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(il)), sv);
        let w1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(ih)), sv);
        let base = g * INT4_GROUP_SIZE;
        for k in 0..B {
            let xk = xp.add(k * in_dim + base);
            acc_lo[k] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xk), acc_lo[k]);
            acc_hi[k] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xk.add(16)), acc_hi[k]);
        }
    }
    for k in 0..B {
        out[k] = _mm512_reduce_add_ps(_mm512_add_ps(acc_lo[k], acc_hi[k]));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn int4_dot_tile_avx2_k<const B: usize>(
    p_row: &[u8],
    s_row: &[u8],
    x_tile: &[f32],
    in_dim: usize,
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let ng = in_dim / INT4_GROUP_SIZE;
    let lo_mask = _mm_set1_epi8(0x0F);
    let bias = _mm_set1_epi8(8);
    let mut acc0 = [_mm256_setzero_ps(); B];
    let mut acc1 = [_mm256_setzero_ps(); B];
    let xp = x_tile.as_ptr();
    for g in 0..ng {
        let s = half::bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
        let sv = _mm256_set1_ps(s);
        let pk = _mm_loadu_si128(p_row.as_ptr().add(g * 16) as *const __m128i);
        let low = _mm_sub_epi8(_mm_and_si128(pk, lo_mask), bias);
        let high = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(pk), lo_mask), bias);
        let il = _mm_unpacklo_epi8(low, high); // cols 0..15
        let ih = _mm_unpackhi_epi8(low, high); // cols 16..31
        let w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(il)), sv);
        let w1 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(il))),
            sv,
        );
        let w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ih)), sv);
        let w3 = _mm256_mul_ps(
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(ih))),
            sv,
        );
        let base = g * INT4_GROUP_SIZE;
        for k in 0..B {
            let xk = xp.add(k * in_dim + base);
            acc0[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xk), acc0[k]);
            acc1[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk.add(8)), acc1[k]);
            acc0[k] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xk.add(16)), acc0[k]);
            acc1[k] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xk.add(24)), acc1[k]);
        }
    }
    for k in 0..B {
        let sum = _mm256_add_ps(acc0[k], acc1[k]);
        let s128 = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        out[k] = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    }
}

fn int4_dot_tile_scalar(
    p_row: &[u8],
    s_row: &[u8],
    x_tile: &[f32],
    in_dim: usize,
    b: usize,
    out: &mut [f32],
) {
    let ng = in_dim / INT4_GROUP_SIZE;
    let mut acc = [0.0f32; MAX_TILE_AVX512];
    for g in 0..ng {
        let s = bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
        let p_base = g * (INT4_GROUP_SIZE / 2);
        let base = g * INT4_GROUP_SIZE;
        for i in 0..INT4_GROUP_SIZE / 2 {
            let byte = p_row[p_base + i];
            let w0 = ((byte & 0x0F) as i32 - 8) as f32 * s;
            let w1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32 * s;
            for k in 0..b {
                let xk = &x_tile[k * in_dim + base..];
                acc[k] += w0 * xk[2 * i] + w1 * xk[2 * i + 1];
            }
        }
    }
    out[..b].copy_from_slice(&acc[..b]);
}

/// `out[k] = dot(w_row, token k of x_tile)` for `B` tokens (`x_tile` is
/// `B * in_dim`, token-major), each computed exactly as `dot_bf16w`'s AVX2
/// path: two FMA chains per output (`a` over elements `i..i+8`, `c` over
/// `i+8..i+16` of each 16-element step), the 8-element tail into `a`,
/// `a + c`, the horizontal sum, then the scalar tail in column order.
///
/// # Safety
/// AVX2 and FMA must be available, `w_row.len() >= in_dim`,
/// `x_tile.len() >= B * in_dim` and `out.len() >= B`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_dot_tile_avx2_k<const B: usize>(
    w_row: &[u16],
    x_tile: &[f32],
    in_dim: usize,
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let widen = |p: *const u16| -> __m256 {
        _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast())),
            16,
        ))
    };
    let mut a = [_mm256_setzero_ps(); B];
    let mut c = [_mm256_setzero_ps(); B];
    let wp = w_row.as_ptr();
    let xp = x_tile.as_ptr();
    let mut i = 0;
    while i + 16 <= in_dim {
        let w0 = widen(wp.add(i));
        let w1 = widen(wp.add(i + 8));
        for k in 0..B {
            let xk = xp.add(k * in_dim + i);
            a[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xk), a[k]);
            c[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk.add(8)), c[k]);
        }
        i += 16;
    }
    if i + 8 <= in_dim {
        let w0 = widen(wp.add(i));
        for (k, ak) in a.iter_mut().enumerate() {
            *ak = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(k * in_dim + i)), *ak);
        }
        i += 8;
    }
    for k in 0..B {
        let acc = _mm256_add_ps(a[k], c[k]);
        let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
        let shuf = _mm_movehdup_ps(s);
        let sums = _mm_add_ps(s, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        for col in i..in_dim {
            total += f32::from_bits((w_row[col] as u32) << 16) * x_tile[k * in_dim + col];
        }
        out[k] = total;
    }
}

/// `out[j][k] = dot(row j of w_rows, token k of x_tile)` for 2 weight rows
/// (`w_rows` is `2 * in_dim`, row-major) and 3 tokens (`x_tile` is
/// `3 * in_dim`, token-major). Each output gets exactly
/// [`bf16_dot_tile_avx2_k`]'s operations in its order (its own `a` and `c`
/// FMA chains, the 8-element tail into `a`, `a + c`, the same horizontal sum,
/// the scalar tail in column order); only independent outputs interleave, so
/// the bits match it. Each widened weight vector serves 3 tokens and each
/// loaded activation vector 2 rows: 12 accumulators, 4 weight and 2
/// activation registers, within AVX2's 16.
///
/// # Safety
/// AVX2 and FMA must be available, `w_rows.len() == 2 * in_dim` and
/// `x_tile.len() == 3 * in_dim` (both asserted).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bf16_dot_tile_2x3_avx2(
    w_rows: &[u16],
    x_tile: &[f32],
    in_dim: usize,
    out: &mut [[f32; BF16_TILE_TOKENS]; BF16_TILE_ROWS],
) {
    use core::arch::x86_64::*;
    const RW: usize = BF16_TILE_ROWS;
    const BT: usize = BF16_TILE_TOKENS;
    assert_eq!(w_rows.len(), RW * in_dim);
    assert_eq!(x_tile.len(), BT * in_dim);
    let widen = |p: *const u16| -> __m256 {
        _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(p.cast())),
            16,
        ))
    };
    let mut a = [[_mm256_setzero_ps(); BT]; RW];
    let mut c = [[_mm256_setzero_ps(); BT]; RW];
    let wp = w_rows.as_ptr();
    let xp = x_tile.as_ptr();
    let mut i = 0;
    while i + 16 <= in_dim {
        let mut w0 = [_mm256_setzero_ps(); RW];
        let mut w1 = [_mm256_setzero_ps(); RW];
        for j in 0..RW {
            w0[j] = widen(wp.add(j * in_dim + i));
            w1[j] = widen(wp.add(j * in_dim + i + 8));
        }
        for k in 0..BT {
            let xk = xp.add(k * in_dim + i);
            let x0 = _mm256_loadu_ps(xk);
            let x1 = _mm256_loadu_ps(xk.add(8));
            for j in 0..RW {
                a[j][k] = _mm256_fmadd_ps(w0[j], x0, a[j][k]);
                c[j][k] = _mm256_fmadd_ps(w1[j], x1, c[j][k]);
            }
        }
        i += 16;
    }
    if i + 8 <= in_dim {
        for (j, aj) in a.iter_mut().enumerate() {
            let w0 = widen(wp.add(j * in_dim + i));
            for (k, ajk) in aj.iter_mut().enumerate() {
                let x0 = _mm256_loadu_ps(xp.add(k * in_dim + i));
                *ajk = _mm256_fmadd_ps(w0, x0, *ajk);
            }
        }
        i += 8;
    }
    for j in 0..RW {
        let w_row = &w_rows[j * in_dim..(j + 1) * in_dim];
        for k in 0..BT {
            let acc = _mm256_add_ps(a[j][k], c[j][k]);
            let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps::<1>(acc));
            let shuf = _mm_movehdup_ps(s);
            let sums = _mm_add_ps(s, shuf);
            let shuf2 = _mm_movehl_ps(shuf, sums);
            let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
            for col in i..in_dim {
                total += f32::from_bits((w_row[col] as u32) << 16) * x_tile[k * in_dim + col];
            }
            out[j][k] = total;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `int4_gemm_raw` before the weights-outer loop interchange (tokens
    /// outer: one parallel region and one full weight pass per token tile),
    /// verbatim on the `u4 x f32` path; on the `u4 x s8` path every output is
    /// the frozen scalar model ([`frozen_q8`]). The reference the drivers
    /// must match bit for bit, and the bench baseline.
    #[allow(clippy::too_many_arguments)]
    fn int4_gemm_raw_reference(
        packed: &[u8],
        scales: &[u8],
        out_dim: usize,
        in_dim: usize,
        xs: &[f32],
        rows: usize,
        ys: &mut [f32],
        round_bf16: bool,
    ) {
        if rows == 0 {
            return;
        }
        if use_q8_activations() {
            ys.copy_from_slice(&frozen_q8(
                packed, scales, out_dim, in_dim, xs, rows, round_bf16,
            ));
            return;
        }
        if rows == 1 {
            int4_gemv_raw(packed, scales, out_dim, in_dim, xs, ys, round_bf16);
            return;
        }
        assert!(
            in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
            "int4_gemm_raw: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
        );
        let ps = in_dim / 2;
        let ss = (in_dim / INT4_GROUP_SIZE) * 2;
        assert_eq!(packed.len(), out_dim * ps);
        assert_eq!(scales.len(), out_dim * ss);
        assert_eq!(xs.len(), rows * in_dim);
        assert_eq!(ys.len(), rows * out_dim);
        let isa = detect_int4_isa();
        let max_tile = match isa {
            #[cfg(target_arch = "x86_64")]
            Int4Isa::Avx512 => MAX_TILE_AVX512,
            _ => MAX_TILE_AVX2,
        };
        // Process token tiles of up to `max_tile` rows (8 on AVX-512, 4 on AVX2/scalar)
        // so all SIMD accumulators stay in hardware registers with zero stack spills.
        let mut t0 = 0;
        while t0 < rows {
            let b = (rows - t0).min(max_tile);
            let x_tile = &xs[t0 * in_dim..(t0 + b) * in_dim];
            let mut tile_t = vec![0.0f32; out_dim * b];
            const ROW_CHUNK: usize = 16;
            tile_t
                .par_chunks_mut(ROW_CHUNK * b)
                .enumerate()
                .for_each(|(ci, dst)| {
                    let r0 = ci * ROW_CHUNK;
                    let n_here = dst.len() / b;
                    let mut acc = [0.0f32; MAX_TILE_AVX512];
                    for off in 0..n_here {
                        let r = r0 + off;
                        let p_row = &packed[r * ps..(r + 1) * ps];
                        let s_row = &scales[r * ss..(r + 1) * ss];
                        int4_dot_tile_with_isa(isa, p_row, s_row, x_tile, in_dim, b, &mut acc[..b]);
                        let out_r = &mut dst[off * b..(off + 1) * b];
                        for k in 0..b {
                            out_r[k] = if round_bf16 { to_bf16(acc[k]) } else { acc[k] };
                        }
                    }
                });
            for k in 0..b {
                let y_row = &mut ys[(t0 + k) * out_dim..(t0 + k + 1) * out_dim];
                for r in 0..out_dim {
                    y_row[r] = tile_t[r * b + k];
                }
            }
            t0 += b;
        }
    }

    /// The `u4 x s8` arithmetic ([`Q8Act`]) frozen as a portable scalar
    /// model, written apart from the production kernels: per group, column
    /// by column from the row-major packed bytes, `d = sum((u - 8) * q)` in
    /// i32, then `acc = fma(d as f32, sw * sx, acc)` from 0 in group order.
    /// Do not edit: it pins the bits every `u4 x s8` path must give.
    fn frozen_q8_row(p_row: &[u8], s_row: &[u8], qx: &[i8], sx: &[f32]) -> f32 {
        let mut acc = 0.0f32;
        for (g, &sxg) in sx.iter().enumerate() {
            let mut d = 0i32;
            for col in 0..INT4_GROUP_SIZE {
                let byte = p_row[g * 16 + col / 2];
                let (u, qpos) = if col % 2 == 0 {
                    (byte & 0x0F, col / 2)
                } else {
                    (byte >> 4, 16 + col / 2)
                };
                d += (u as i32 - 8) * qx[g * INT4_GROUP_SIZE + qpos] as i32;
            }
            let sw = bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
            acc = (d as f32).mul_add(sw * sxg, acc);
        }
        acc
    }

    /// Every token of `xs` quantized by [`frozen_q8_tile_quantize`] and run
    /// through [`frozen_q8_row`] (`[t * out_dim + r]`), bf16-rounded if asked.
    #[allow(clippy::too_many_arguments)]
    fn frozen_q8(
        packed: &[u8],
        scales: &[u8],
        out_dim: usize,
        in_dim: usize,
        xs: &[f32],
        rows: usize,
        round_bf16: bool,
    ) -> Vec<f32> {
        let ng = in_dim / INT4_GROUP_SIZE;
        let (ps, ss) = (in_dim / 2, ng * 2);
        let (qx, sx, _) = frozen_q8_tile_quantize(xs, in_dim, rows);
        let mut y = vec![0.0f32; rows * out_dim];
        if out_dim == 0 {
            return y;
        }
        y.par_chunks_mut(out_dim).enumerate().for_each(|(t, yt)| {
            for (r, v) in yt.iter_mut().enumerate() {
                let a = frozen_q8_row(
                    &packed[r * ps..(r + 1) * ps],
                    &scales[r * ss..(r + 1) * ss],
                    &qx[t * in_dim..(t + 1) * in_dim],
                    &sx[t * ng..(t + 1) * ng],
                );
                *v = if round_bf16 { to_bf16(a) } else { a };
            }
        });
        y
    }

    /// The `u4 x s8` arithmetic this one replaced (the AVX2 / AVX-VNNI tile
    /// kernel on `main`), emulated in scalar code for the
    /// closeness comparison only: per group, 8 lanes of 4 `u * q` products
    /// (bytes `4i..4i + 4` of the 16 low nibbles then the 16 high nibbles,
    /// `u` unsigned), `acc[i] = fma(p_i, sw * sx, acc[i])` and
    /// `bias = fma(sw, (8 * sum(q)) * sx, bias)`; then the AVX horizontal sum
    /// `((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7))` minus `bias`.
    fn old_q8_row(p_row: &[u8], s_row: &[u8], qx: &[i8], sx: &[f32], nb8: &[i32]) -> f32 {
        let mut acc = [0.0f32; 8];
        let mut bias = 0.0f32;
        for (g, &sxg) in sx.iter().enumerate() {
            let sw = bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
            let sv = sw * sxg;
            bias = sw.mul_add(nb8[g] as f32 * sxg, bias);
            for (i, a) in acc.iter_mut().enumerate() {
                let mut p = 0i32;
                for b in 4 * i..4 * i + 4 {
                    let u = if b < 16 {
                        p_row[g * 16 + b] & 0x0F
                    } else {
                        p_row[g * 16 + b - 16] >> 4
                    };
                    p += u as i32 * qx[g * INT4_GROUP_SIZE + b] as i32;
                }
                *a = (p as f32).mul_add(sv, *a);
            }
        }
        let s = [
            acc[0] + acc[4],
            acc[1] + acc[5],
            acc[2] + acc[6],
            acc[3] + acc[7],
        ];
        ((s[0] + s[1]) + (s[2] + s[3])) - bias
    }

    /// `bf16_gemm_raw` before the loop interchange, verbatim (see
    /// [`int4_gemm_raw_reference`]): one weight row against up to four
    /// tokens ([`bf16_dot_tile_avx2_k`]) with AVX2+FMA. Do not edit: it pins
    /// the bits the 2 x 3 tiles must give.
    fn bf16_gemm_raw_reference(
        w: &[u16],
        out_dim: usize,
        in_dim: usize,
        xs: &[f32],
        rows: usize,
        ys: &mut [f32],
        round_bf16: bool,
    ) {
        assert_eq!(w.len(), out_dim * in_dim);
        assert_eq!(xs.len(), rows * in_dim);
        assert_eq!(ys.len(), rows * out_dim);
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let mut t0 = 0;
        while t0 < rows {
            let b = (rows - t0).min(MAX_TILE_AVX2);
            let x_tile = &xs[t0 * in_dim..(t0 + b) * in_dim];
            let mut tile_t = vec![0.0f32; out_dim * b];
            const ROW_CHUNK: usize = 16;
            tile_t
                .par_chunks_mut(ROW_CHUNK * b)
                .enumerate()
                .for_each(|(ci, dst)| {
                    let r0 = ci * ROW_CHUNK;
                    let n_here = dst.len() / b;
                    let mut acc = [0.0f32; MAX_TILE_AVX2];
                    for off in 0..n_here {
                        let r = r0 + off;
                        let w_row = &w[r * in_dim..(r + 1) * in_dim];
                        #[cfg(target_arch = "x86_64")]
                        if has_avx2 {
                            // SAFETY: AVX2+FMA detected at runtime; lengths validated by caller.
                            unsafe {
                                match b {
                                    1 => bf16_dot_tile_avx2_k::<1>(
                                        w_row,
                                        x_tile,
                                        in_dim,
                                        &mut acc[..1],
                                    ),
                                    2 => bf16_dot_tile_avx2_k::<2>(
                                        w_row,
                                        x_tile,
                                        in_dim,
                                        &mut acc[..2],
                                    ),
                                    3 => bf16_dot_tile_avx2_k::<3>(
                                        w_row,
                                        x_tile,
                                        in_dim,
                                        &mut acc[..3],
                                    ),
                                    4 => bf16_dot_tile_avx2_k::<4>(
                                        w_row,
                                        x_tile,
                                        in_dim,
                                        &mut acc[..4],
                                    ),
                                    _ => unreachable!(),
                                }
                            }
                        } else {
                            for k in 0..b {
                                acc[k] = dot_bf16w(w_row, &x_tile[k * in_dim..(k + 1) * in_dim]);
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        for k in 0..b {
                            acc[k] = dot_bf16w(w_row, &x_tile[k * in_dim..(k + 1) * in_dim]);
                        }
                        let out_r = &mut dst[off * b..(off + 1) * b];
                        for k in 0..b {
                            out_r[k] = if round_bf16 { to_bf16(acc[k]) } else { acc[k] };
                        }
                    }
                });
            for k in 0..b {
                let y_row = &mut ys[(t0 + k) * out_dim..(t0 + k + 1) * out_dim];
                for r in 0..out_dim {
                    y_row[r] = tile_t[r * b + k];
                }
            }
            t0 += b;
        }
    }

    /// `int4_gemv_raw` before the `Int4Act` refactor, verbatim on the
    /// `u4 x f32` path; on the `u4 x s8` path the frozen scalar model
    /// ([`frozen_q8`]). The reference the refactored version must match bit
    /// for bit.
    fn int4_gemv_raw_pre_refactor(
        packed: &[u8],
        scales: &[u8],
        in_dim: usize,
        x: &[f32],
        y: &mut [f32],
        round_bf16: bool,
    ) {
        let ps = in_dim / 2;
        let ss = (in_dim / INT4_GROUP_SIZE) * 2;
        let isa = detect_int4_isa();
        if use_q8_activations() {
            y.copy_from_slice(&frozen_q8(
                packed,
                scales,
                y.len(),
                in_dim,
                x,
                1,
                round_bf16,
            ));
            return;
        }
        for (r, slot) in y.iter_mut().enumerate() {
            let mut v = [0.0f32; 1];
            int4_dot_tile_with_isa(
                isa,
                &packed[r * ps..(r + 1) * ps],
                &scales[r * ss..(r + 1) * ss],
                x,
                in_dim,
                1,
                &mut v,
            );
            *slot = if round_bf16 { to_bf16(v[0]) } else { v[0] };
        }
    }

    #[test]
    fn int4_gemv_raw_matches_pre_refactor_bitwise() {
        let mut seed = 0x0bad_5eed_0000_0042u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 40) as f32 / 16777216.0 - 0.5) * 0.4
        };
        for (out_dim, in_dim) in [(1usize, 32usize), (37, 64), (100, 160), (512, 256)] {
            let w: Vec<u16> = (0..out_dim * in_dim)
                .map(|_| bf16::from_f32(next()).to_bits())
                .collect();
            let (packed, scales) = quantize_bf16_to_int4(&w, out_dim, in_dim);
            let x: Vec<f32> = (0..in_dim).map(|_| next() * 3.0).collect();
            for round_bf16 in [true, false] {
                let mut got = vec![0.0f32; out_dim];
                int4_gemv_raw(&packed, &scales, out_dim, in_dim, &x, &mut got, round_bf16);
                let mut want = vec![0.0f32; out_dim];
                int4_gemv_raw_pre_refactor(&packed, &scales, in_dim, &x, &mut want, round_bf16);
                let gb: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                let wb: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    gb, wb,
                    "out_dim={out_dim} in_dim={in_dim} round={round_bf16}"
                );
            }
        }
    }

    #[test]
    fn int4_gemv_and_gemm_are_bit_exact_and_accurate() {
        let out_dim = 48;
        let in_dim = 128;
        let rows = 11; // non-multiple of both 4 and 8
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 40) as f32 / 16777216.0 - 0.5) * 0.4
        };
        let w_bf16: Vec<u16> = (0..out_dim * in_dim)
            .map(|_| bf16::from_f32(next()).to_bits())
            .collect();
        let xs: Vec<f32> = (0..rows * in_dim).map(|_| next()).collect();

        let q_bf16 = QLinear::from_bf16_vec(w_bf16.clone(), out_dim, in_dim, ShellQuant::Bf16);
        let q_int4 = QLinear::from_bf16_vec(w_bf16, out_dim, in_dim, ShellQuant::Int4);
        assert!(q_int4.is_int4());

        // 1. Batched INT4 GEMM == per-token INT4 GEMV (bit-exact, both bf16-rounded & f32-out!)
        for round_bf16 in [true, false] {
            let mut ys_bat = vec![0.0f32; rows * out_dim];
            q_int4.forward_batch(&xs, rows, &mut ys_bat, round_bf16);
            let mut ys_tok = vec![0.0f32; rows * out_dim];
            for r in 0..rows {
                q_int4.forward_vec(
                    &xs[r * in_dim..(r + 1) * in_dim],
                    &mut ys_tok[r * out_dim..(r + 1) * out_dim],
                    round_bf16,
                );
            }
            let bat_bits: Vec<u32> = ys_bat.iter().map(|v| v.to_bits()).collect();
            let tok_bits: Vec<u32> = ys_tok.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                bat_bits, tok_bits,
                "INT4 batched GEMM must match GEMV bit-for-bit (round_bf16={round_bf16})"
            );

            // Row-slice parity (used by QSA dense fast-path)
            let (rs, rc) = (12, 19);
            let mut sr_bat = vec![0.0f32; rows * rc];
            q_int4.forward_row_slice_batch(rs, rc, &xs, rows, &mut sr_bat, round_bf16);
            let mut sr_tok = vec![0.0f32; rows * rc];
            for r in 0..rows {
                q_int4.forward_row_slice_vec(
                    rs,
                    rc,
                    &xs[r * in_dim..(r + 1) * in_dim],
                    &mut sr_tok[r * rc..(r + 1) * rc],
                    round_bf16,
                );
            }
            let sr_bat_bits: Vec<u32> = sr_bat.iter().map(|v| v.to_bits()).collect();
            let sr_tok_bits: Vec<u32> = sr_tok.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                sr_bat_bits, sr_tok_bits,
                "INT4 row-slice batch vs vec mismatch"
            );
        }

        // 2. Batched BF16 GEMM == per-token BF16 GEMV (bit-exact, including non-16-aligned tail!)
        let mut yb_bat = vec![0.0f32; rows * out_dim];
        q_bf16.forward_batch(&xs, rows, &mut yb_bat, true);
        let mut yb_tok = vec![0.0f32; rows * out_dim];
        for r in 0..rows {
            q_bf16.forward_vec(
                &xs[r * in_dim..(r + 1) * in_dim],
                &mut yb_tok[r * out_dim..(r + 1) * out_dim],
                true,
            );
        }
        assert_eq!(
            yb_bat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            yb_tok.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "BF16 batched GEMM must match GEMV bit-for-bit"
        );

        let tail_in = 29;
        let tail_out = 10;
        let w_tail: Vec<u16> = (0..tail_out * tail_in)
            .map(|_| bf16::from_f32(next()).to_bits())
            .collect();
        let x_tail: Vec<f32> = (0..rows * tail_in).map(|_| next()).collect();
        let qt = QLinear::from_bf16_vec(w_tail, tail_out, tail_in, ShellQuant::Bf16);
        let mut yt_bat = vec![0.0f32; rows * tail_out];
        qt.forward_batch(&x_tail, rows, &mut yt_bat, false);
        let mut yt_tok = vec![0.0f32; rows * tail_out];
        for r in 0..rows {
            qt.forward_vec(
                &x_tail[r * tail_in..(r + 1) * tail_in],
                &mut yt_tok[r * tail_out..(r + 1) * tail_out],
                false,
            );
        }
        assert_eq!(
            yt_bat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            yt_tok.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "BF16 tail GEMM must match GEMV bit-for-bit"
        );

        // 3. INT4 quantization stays close to BF16 reference (cosine similarity > 0.99)
        let mut ys_bat = vec![0.0f32; rows * out_dim];
        q_int4.forward_batch(&xs, rows, &mut ys_bat, true);
        let dot_ab: f32 = ys_bat.iter().zip(&yb_bat).map(|(a, b)| a * b).sum();
        let na = ys_bat.iter().map(|v| v * v).sum::<f32>().sqrt();
        let nb = yb_bat.iter().map(|v| v * v).sum::<f32>().sqrt();
        let cos = dot_ab / (na * nb);
        assert!(cos > 0.99, "INT4 vs BF16 cosine similarity too low: {cos}");

        // 4. All-zero weights and all-zero activations produce exact zeros without NaN/Inf
        let q_zero = QLinear::from_bf16_vec(vec![0u16; 4 * 64], 4, 64, ShellQuant::Int4);
        let mut y_zero = vec![1.0f32; 4];
        q_zero.forward_vec(&vec![0.5f32; 64], &mut y_zero, false);
        assert_eq!(y_zero, vec![0.0f32; 4]);

        let mut y_zero_x = vec![1.0f32; out_dim];
        q_int4.forward_vec(&vec![0.0f32; in_dim], &mut y_zero_x, false);
        assert_eq!(y_zero_x, vec![0.0f32; out_dim]);

        // 5. The `u4 x s8` path (when on) against a plain scalar `u4 x s8`
        // sum over the same quantized activations, mixed signs.
        if q8_path_active() {
            if let QLinearInner::Int4 { packed, scales, .. } = &q_int4.0 {
                let b = 5usize;
                let q8 = Q8Act::quantize(&xs[..b * in_dim], in_dim, b);
                let mut ys_q8 = vec![f32::NAN; b * out_dim];
                int4_gemm_raw(
                    packed,
                    scales,
                    out_dim,
                    in_dim,
                    &xs[..b * in_dim],
                    b,
                    &mut ys_q8,
                    false,
                );
                let ps = in_dim / 2;
                let ss = (in_dim / INT4_GROUP_SIZE) * 2;
                for o in 0..out_dim {
                    let p_row = &packed[o * ps..(o + 1) * ps];
                    let s_row = &scales[o * ss..(o + 1) * ss];
                    for k in 0..b {
                        let got_k = ys_q8[k * out_dim + o];
                        let mut ref_sum = 0.0f32;
                        for g in 0..q8.ng {
                            let sw = bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
                            let sx = q8.sx[k * q8.ng + g];
                            let mut gi = 0i32;
                            for i in 0..16 {
                                let byte = p_row[g * 16 + i];
                                let lo = (byte & 0x0F) as i32 - 8;
                                let hi = ((byte >> 4) & 0x0F) as i32 - 8;
                                let q_even = q8.qx[k * in_dim + g * 32 + i] as i32;
                                let q_odd = q8.qx[k * in_dim + g * 32 + 16 + i] as i32;
                                gi += lo * q_even + hi * q_odd;
                            }
                            ref_sum += (gi as f32) * sw * sx;
                        }
                        assert!(
                            (got_k - ref_sum).abs() < 1e-4,
                            "Q8 path vs scalar u4*s8 mismatch row={o} k={k}: got={got_k} ref={ref_sum}"
                        );
                    }
                }
            }
        }
    }

    /// Tiny deterministic generator for the kernel tests and benchmark.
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

        fn bytes(&mut self, n: usize) -> Vec<u8> {
            let mut v = vec![0u8; n];
            for c in v.chunks_mut(8) {
                let r = self.next_u64().to_le_bytes();
                c.copy_from_slice(&r[..c.len()]);
            }
            v
        }

        /// `n` bf16-LE scales, signed, magnitudes spread over 1e-4..1e2.
        fn scales(&mut self, n: usize) -> Vec<u8> {
            let mut v = Vec::with_capacity(n * 2);
            for _ in 0..n {
                let mag = 10f32.powf(-4.0 + 6.0 * (self.unit() * 0.5 + 0.5));
                let s = if self.next_u64() & 1 == 0 { mag } else { -mag };
                v.extend_from_slice(&bf16::from_f32(s).to_le_bytes());
            }
            v
        }

        /// Activations with magnitudes `10^e` per element, `e` in -3..=5, plus
        /// one large spike, so Q8 groups see both tiny and huge `amax`.
        fn activations(&mut self, n: usize) -> Vec<f32> {
            let mut x: Vec<f32> = (0..n)
                .map(|_| {
                    let e = (self.next_u64() % 9) as i32 - 3;
                    self.unit() * 10f32.powi(e)
                })
                .collect();
            let spike = (self.next_u64() as usize) % n;
            x[spike] = 3.0e6;
            x
        }
    }

    fn bits_of(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Every `u4 x f32` ISA this host supports.
    fn host_f32_isas() -> Vec<Int4Isa> {
        #[allow(unused_mut)]
        let mut v = vec![Int4Isa::Scalar];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            v.push(Int4Isa::Avx2);
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
            {
                v.push(Int4Isa::Avx512);
            }
        }
        v
    }

    /// Every `u4 x s8` kernel set this host supports (not only the one
    /// `detect_q8_isa` picks), so one run covers e.g. `AvxVnni`, `Avx2` and
    /// `Scalar`.
    fn host_q8_isas() -> Vec<Q8Isa> {
        #[allow(unused_mut)]
        let mut v = vec![Q8Isa::Scalar];
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            v.push(Q8Isa::Avx2);
            if is_x86_feature_detected!("avxvnni") {
                v.push(Q8Isa::AvxVnni);
            }
            if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") {
                v.push(Q8Isa::Avx512Vnni);
            }
        }
        v
    }

    /// Every Int4Act configuration this host can run: `(u4 x f32 ISA,
    /// u4 x s8 kernels or None for the u4 x f32 path)`.
    fn host_act_configs() -> Vec<(Int4Isa, Option<Q8Isa>)> {
        let mut v: Vec<(Int4Isa, Option<Q8Isa>)> =
            host_f32_isas().into_iter().map(|i| (i, None)).collect();
        v.extend(
            host_q8_isas()
                .into_iter()
                .map(|q| (Int4Isa::Scalar, Some(q))),
        );
        v
    }

    /// `Int4Act::rows` over the whole matrix and over pieces of 1, 3, 8, 9
    /// and 32 rows (full 8-row blocks and remainders) equals `Int4Act::row`
    /// on each row, bit for bit, on every configuration the host has.
    #[test]
    fn multi_row_kernel_matches_single_row_bitwise() {
        let mut rng = Lcg(0x6d75_6c74_6972_6f77);
        // in_dim: 1 group, 5 groups (tail only), 8 (one block), 9 (block +
        // tail), 16 and 64 (the expert shapes 512 / 2048).
        let shapes = [
            (1usize, 32usize),
            (3, 160),
            (4, 256),
            (7, 288),
            (13, 512),
            (37, 2048),
            (64, 256),
        ];
        let configs = host_act_configs();
        eprintln!("multi_row_kernel_matches_single_row_bitwise: configs {configs:?}");
        for &(out_dim, in_dim) in &shapes {
            let ps = in_dim / 2;
            let ss = (in_dim / INT4_GROUP_SIZE) * 2;
            let packed = rng.bytes(out_dim * ps);
            let scales = rng.scales(out_dim * ss / 2);
            for trial in 0..3 {
                let x = if trial == 0 {
                    (0..in_dim).map(|_| rng.unit()).collect::<Vec<f32>>()
                } else {
                    rng.activations(in_dim)
                };
                for &(isa, q8) in &configs {
                    let act = Int4Act::with_isa(&x, in_dim, isa, q8);
                    for round_bf16 in [false, true] {
                        let want: Vec<f32> = (0..out_dim)
                            .map(|r| {
                                act.row(
                                    &packed[r * ps..(r + 1) * ps],
                                    &scales[r * ss..(r + 1) * ss],
                                    round_bf16,
                                )
                            })
                            .collect();
                        let ctx = format!(
                            "isa={isa:?} q8={q8:?} out={out_dim} in={in_dim} trial={trial} round={round_bf16}"
                        );
                        let mut got = vec![f32::NAN; out_dim];
                        act.rows(&packed, &scales, round_bf16, &mut got);
                        assert_eq!(bits_of(&got), bits_of(&want), "rows: {ctx}");
                        for piece in [1usize, 3, 8, 9, 32] {
                            let mut got = vec![f32::NAN; out_dim];
                            for (i, out) in got.chunks_mut(piece).enumerate() {
                                let (r0, r1) = (i * piece, i * piece + out.len());
                                act.rows(
                                    &packed[r0 * ps..r1 * ps],
                                    &scales[r0 * ss..r1 * ss],
                                    round_bf16,
                                    out,
                                );
                            }
                            assert_eq!(bits_of(&got), bits_of(&want), "rows by {piece}: {ctx}");
                        }
                    }
                }
            }
        }
    }

    /// `int4_gemv_raw` (now built on `Int4Act::rows`) still equals one `row`
    /// per output, including chunk tails (out_dim not a multiple of 32 or 4).
    #[test]
    fn int4_gemv_raw_matches_row_by_row_bitwise() {
        let mut rng = Lcg(0x6765_6d76_7461_696c);
        for (out_dim, in_dim) in [(1usize, 64usize), (35, 288), (66, 512), (97, 2048)] {
            let ps = in_dim / 2;
            let ss = (in_dim / INT4_GROUP_SIZE) * 2;
            let packed = rng.bytes(out_dim * ps);
            let scales = rng.scales(out_dim * ss / 2);
            let x = rng.activations(in_dim);
            let act = Int4Act::prepare(&x, in_dim);
            for round_bf16 in [false, true] {
                let mut got = vec![0.0f32; out_dim];
                int4_gemv_raw(&packed, &scales, out_dim, in_dim, &x, &mut got, round_bf16);
                let want: Vec<f32> = (0..out_dim)
                    .map(|r| {
                        act.row(
                            &packed[r * ps..(r + 1) * ps],
                            &scales[r * ss..(r + 1) * ss],
                            round_bf16,
                        )
                    })
                    .collect();
                assert_eq!(bits_of(&got), bits_of(&want), "out={out_dim} in={in_dim}");
            }
        }
    }

    /// The vectorized bf16 scale decode equals `half::bf16::to_f32` for all
    /// 65,536 bit patterns (NaN quieting included).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn bf16x8_decode_matches_half_for_every_bit_pattern() {
        if !is_x86_feature_detected!("avx2") {
            eprintln!(
                "bf16x8_decode_matches_half_for_every_bit_pattern: no AVX2 on this host, skipped"
            );
            return;
        }
        let all: Vec<u8> = (0..=u16::MAX).flat_map(|b| b.to_le_bytes()).collect();
        let mut got = [0.0f32; 8];
        for (c, chunk) in all.chunks_exact(16).enumerate() {
            // SAFETY: AVX2 detected above; `chunk` is exactly 16 readable bytes.
            unsafe {
                let v = bf16x8_to_f32_avx2(chunk.as_ptr());
                core::arch::x86_64::_mm256_storeu_ps(got.as_mut_ptr(), v);
            }
            for (i, g) in got.iter().enumerate() {
                let b = (c * 8 + i) as u16;
                assert_eq!(
                    g.to_bits(),
                    bf16::from_bits(b).to_f32().to_bits(),
                    "bf16 bits {b:#06x}"
                );
            }
        }
    }

    /// Every SIMD `u4 x s8` kernel equals the portable code bit for bit, on
    /// every SIMD kernel set the host has: the full-block AVX2 unpack
    /// (nibble transpose and 8x8 scale transpose) equals the portable
    /// unpack byte for byte, and the GEMM pass (1..=4 tokens at every token
    /// offset of an 8-token tile) and the GEMV block kernel equal
    /// [`q8_dot_scalar`] on every (row, token).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q8_simd_kernels_match_scalar_bitwise() {
        let isas: Vec<Q8Isa> = host_q8_isas()
            .into_iter()
            .filter(|i| !matches!(i, Q8Isa::Scalar))
            .collect();
        if isas.is_empty() {
            eprintln!("q8_simd_kernels_match_scalar_bitwise: no AVX2+FMA on this host, skipped");
            return;
        }
        let mut rng = Lcg(0x766e_6e69_5f61_7678);
        let mut cases = 0usize;
        // 1, 5, 8, 9 and 64 groups: the 8-group scale transpose and its tails.
        for in_dim in [32usize, 160, 256, 288, 2048] {
            let ng = in_dim / INT4_GROUP_SIZE;
            let (ps, ss) = (in_dim / 2, ng * 2);
            let packed = rng.bytes(Q8_BLOCK_ROWS * ps);
            let scales = rng.scales(Q8_BLOCK_ROWS * ng);
            let mut u_ref = vec![0u8; ng * Q8_UNPACKED_BG];
            let mut sw_ref = vec![0.0f32; ng * Q8_BLOCK_ROWS];
            q8_unpack_block(
                Q8Isa::Scalar,
                &packed,
                &scales,
                Q8_BLOCK_ROWS,
                ng,
                &mut u_ref,
                &mut sw_ref,
            );
            for trial in 0..3 {
                let b = Q8_TILE_TOKENS;
                let xs: Vec<f32> = match trial {
                    0 => (0..b * in_dim).map(|_| rng.unit()).collect(),
                    1 => rng.activations(b * in_dim),
                    _ => (0..b * in_dim).map(|_| rng.unit() * 1e-7).collect(),
                };
                let q8 = Q8Act::quantize(&xs, in_dim, b);
                let q1 = Q8Act::quantize(&xs[..in_dim], in_dim, 1);
                // want[k][j]: token k, row j.
                let want: Vec<[f32; Q8_BLOCK_ROWS]> = (0..b)
                    .map(|k| {
                        std::array::from_fn(|j| {
                            q8_dot_scalar(
                                &packed[j * ps..(j + 1) * ps],
                                &scales[j * ss..(j + 1) * ss],
                                &q8,
                                k,
                            )
                        })
                    })
                    .collect();
                for &isa in &isas {
                    let ctx = format!("isa={isa:?} in={in_dim} trial={trial}");
                    let mut u = vec![0xA5u8; ng * Q8_UNPACKED_BG];
                    let mut sw = vec![f32::NAN; ng * Q8_BLOCK_ROWS];
                    q8_unpack_block(isa, &packed, &scales, Q8_BLOCK_ROWS, ng, &mut u, &mut sw);
                    assert_eq!(u, u_ref, "unpack nibbles: {ctx}");
                    assert_eq!(bits_of(&sw), bits_of(&sw_ref), "unpack scales: {ctx}");
                    for k0 in 0..b {
                        for nb in 1..=Q8_PASS_TOKENS.min(b - k0) {
                            let mut out = [[f32::NAN; Q8_BLOCK_ROWS]; Q8_PASS_TOKENS];
                            q8_gemm_pass(isa, &u, &sw, &q8, k0, &mut out[..nb]);
                            for k in 0..nb {
                                assert_eq!(
                                    bits_of(&out[k]),
                                    bits_of(&want[k0 + k]),
                                    "gemm pass k0={k0} nb={nb} k={k}: {ctx}"
                                );
                                cases += 1;
                            }
                        }
                    }
                    let mut out = [f32::NAN; Q8_BLOCK_ROWS];
                    q8_gemv_block(isa, &packed, &scales, &q1, &mut out);
                    assert_eq!(bits_of(&out), bits_of(&want[0]), "gemv block: {ctx}");
                    cases += 1;
                }
            }
        }
        eprintln!("q8_simd_kernels_match_scalar_bitwise: {cases} 8-row results on {isas:?}");
    }

    /// Every production `u4 x s8` path equals the frozen scalar model
    /// ([`frozen_q8`]) bit for bit, rounded and not, so a token's output is
    /// the same alone or in any batch: on every `u4 x s8` kernel set the host
    /// has, `Int4Act::rows` (decode and the fused expert regions) for single
    /// tokens and the GEMM driver `q8_gemm` at 1..=17 and 33 tokens; then,
    /// on the detected kernels when `CASCADIA_QWEN4_Q8_ACT` is on,
    /// `int4_gemv_raw`, `int4_gemm_raw`, `int4_gemm_raw_q8rows` and
    /// `QLinear`'s row-slice paths. `out_dim` is never a multiple of 8, so
    /// every shape ends in a zero-padded 8-row block; each kernel set's
    /// single-token rows are also compared with its own GEMM rows directly.
    #[test]
    fn kernels_match_frozen_q8_bitwise() {
        const MAX_ROWS: usize = 33;
        let isas = host_q8_isas();
        let q8_on = q8_path_active();
        eprintln!(
            "kernels_match_frozen_q8_bitwise: rows/q8_gemm on {isas:?}; gemv/gemm/q8rows/row-slice on detected {:?} (q8 activations: {q8_on})",
            detect_q8_isa()
        );
        if !q8_on {
            eprintln!(
                "kernels_match_frozen_q8_bitwise: CASCADIA_QWEN4_Q8_ACT is off, detected-path part skipped"
            );
        }
        let mut rng = Lcg(0x6672_6f7a_656e_5f70);
        // in_dim 160 / 288: odd group counts (5, 9) for the 8-group scale
        // blocks' tails.
        let shapes = [
            (5usize, 160usize),
            (7, 288),
            (13, 2048),
            (37, 512),
            (66, 256),
        ];
        let tokens = [0usize, 9, MAX_ROWS - 1];
        let mut row_counts: Vec<usize> = (1..=17).collect();
        row_counts.push(MAX_ROWS);
        for &(out_dim, in_dim) in &shapes {
            let ps = in_dim / 2;
            let ss = (in_dim / INT4_GROUP_SIZE) * 2;
            let packed = rng.bytes(out_dim * ps);
            let scales = rng.scales(out_dim * ss / 2);
            let q_lin = QLinear(QLinearInner::Int4 {
                packed: packed.clone(),
                scales: scales.clone(),
                out_dim,
                in_dim,
                #[cfg(target_arch = "x86_64")]
                prepacked: None,
            });
            for trial in 0..3 {
                // Plain, spiky (tiny .. 3e6 in one vector), and all-tiny.
                let xs: Vec<f32> = match trial {
                    0 => (0..MAX_ROWS * in_dim).map(|_| rng.unit()).collect(),
                    1 => rng.activations(MAX_ROWS * in_dim),
                    _ => (0..MAX_ROWS * in_dim).map(|_| rng.unit() * 1e-7).collect(),
                };
                let x_of = |t: usize| &xs[t * in_dim..(t + 1) * in_dim];
                for round_bf16 in [false, true] {
                    let ctx = format!("out={out_dim} in={in_dim} trial={trial} round={round_bf16}");
                    let want =
                        frozen_q8(&packed, &scales, out_dim, in_dim, &xs, MAX_ROWS, round_bf16);
                    let want_of = |t: usize| &want[t * out_dim..(t + 1) * out_dim];
                    for &isa in &isas {
                        // The same kernel set's GEMM over all tokens: each
                        // decoded token must equal its batch row directly
                        // (the padded last block included), not only via
                        // the frozen model.
                        let tiles = token_tiles(MAX_ROWS, Q8_TILE_TOKENS);
                        let acts: Vec<Q8Act> = tiles
                            .iter()
                            .map(|&(t0, b)| {
                                Q8Act::quantize(&xs[t0 * in_dim..(t0 + b) * in_dim], in_dim, b)
                            })
                            .collect();
                        let mut batch = vec![f32::NAN; MAX_ROWS * out_dim];
                        q8_gemm(
                            isa, &packed, &scales, out_dim, in_dim, MAX_ROWS, &tiles, &acts,
                            &mut batch, round_bf16,
                        );
                        for &t in &tokens {
                            let act =
                                Int4Act::with_isa(x_of(t), in_dim, Int4Isa::Scalar, Some(isa));
                            let mut got = vec![f32::NAN; out_dim];
                            act.rows(&packed, &scales, round_bf16, &mut got);
                            assert_eq!(
                                bits_of(&got),
                                bits_of(&batch[t * out_dim..(t + 1) * out_dim]),
                                "gemv vs gemm {isa:?} t={t}: {ctx}"
                            );
                            assert_eq!(
                                bits_of(&got),
                                bits_of(want_of(t)),
                                "rows {isa:?} t={t}: {ctx}"
                            );
                        }
                        for &rows in &row_counts {
                            let tiles = token_tiles(rows, Q8_TILE_TOKENS);
                            let acts: Vec<Q8Act> = tiles
                                .iter()
                                .map(|&(t0, b)| {
                                    Q8Act::quantize(&xs[t0 * in_dim..(t0 + b) * in_dim], in_dim, b)
                                })
                                .collect();
                            let mut got = vec![f32::NAN; rows * out_dim];
                            q8_gemm(
                                isa, &packed, &scales, out_dim, in_dim, rows, &tiles, &acts,
                                &mut got, round_bf16,
                            );
                            assert_eq!(
                                bits_of(&got),
                                bits_of(&want[..rows * out_dim]),
                                "q8_gemm {isa:?} rows={rows}: {ctx}"
                            );
                        }
                    }

                    if !q8_on {
                        continue;
                    }
                    for &t in &tokens {
                        let mut got = vec![f32::NAN; out_dim];
                        int4_gemv_raw(
                            &packed,
                            &scales,
                            out_dim,
                            in_dim,
                            x_of(t),
                            &mut got,
                            round_bf16,
                        );
                        assert_eq!(bits_of(&got), bits_of(want_of(t)), "gemv t={t}: {ctx}");
                    }
                    for rows in [2usize, 8, 9, 17, MAX_ROWS] {
                        let mut got = vec![f32::NAN; rows * out_dim];
                        int4_gemm_raw(
                            &packed,
                            &scales,
                            out_dim,
                            in_dim,
                            &xs[..rows * in_dim],
                            rows,
                            &mut got,
                            round_bf16,
                        );
                        assert_eq!(
                            bits_of(&got),
                            bits_of(&want[..rows * out_dim]),
                            "gemm rows={rows}: {ctx}"
                        );
                    }
                    let q8_rows = Q8Rows::quantize(&xs, MAX_ROWS, in_dim);
                    for n in [1usize, 8, 9, MAX_ROWS] {
                        let idx = scattered_rows(&mut rng, MAX_ROWS, n);
                        let mut got = vec![f32::NAN; n * out_dim];
                        int4_gemm_raw_q8rows(
                            &packed, &scales, out_dim, in_dim, &q8_rows, &idx, &mut got, round_bf16,
                        );
                        let w: Vec<f32> = idx.iter().flat_map(|&t| want_of(t).to_vec()).collect();
                        assert_eq!(bits_of(&got), bits_of(&w), "q8rows n={n}: {ctx}");
                    }
                    let (rs, rc) = (out_dim / 3, out_dim - out_dim / 3);
                    let rows = 9usize;
                    let mut got = vec![f32::NAN; rows * rc];
                    q_lin.forward_row_slice_batch(
                        rs,
                        rc,
                        &xs[..rows * in_dim],
                        rows,
                        &mut got,
                        round_bf16,
                    );
                    let w: Vec<f32> = (0..rows)
                        .flat_map(|t| want_of(t)[rs..rs + rc].to_vec())
                        .collect();
                    assert_eq!(bits_of(&got), bits_of(&w), "row slice batch: {ctx}");
                    let mut got = vec![f32::NAN; rc];
                    q_lin.forward_row_slice_vec(rs, rc, x_of(9), &mut got, round_bf16);
                    assert_eq!(
                        bits_of(&got),
                        bits_of(&want_of(9)[rs..rs + rc]),
                        "row slice vec: {ctx}"
                    );
                }
            }
        }
    }

    /// The `u4 x s8` arithmetic is no further from exact than the one it
    /// replaced: against an f64 reference over the same quantized values
    /// (`sum_g sw * sx * d`, `d` the exact integer group sum), the max
    /// error relative to each token's output scale (`max_r |want|`) of
    /// [`frozen_q8_row`] (which every path matches bit for bit) is at most
    /// that of [`old_q8_row`], on realistic weights and activations and on
    /// adversarial ones (random nibbles and scales, spiky activations).
    #[test]
    fn q8_arith_is_closer_to_exact_than_old() {
        let mut rng = Lcg(0x7238_5f70_726f_746f);
        let tokens = 8usize;
        for adversarial in [false, true] {
            let (mut new_err, mut old_err, mut outputs) = (0.0f64, 0.0f64, 0usize);
            for (out_dim, in_dim) in [(64usize, 256usize), (77, 512), (96, 2048), (40, 4096)] {
                let ng = in_dim / INT4_GROUP_SIZE;
                let (ps, ss) = (in_dim / 2, ng * 2);
                let (packed, scales) = if adversarial {
                    (rng.bytes(out_dim * ps), rng.scales(out_dim * ng))
                } else {
                    let w: Vec<u16> = (0..out_dim * in_dim)
                        .map(|_| bf16::from_f32(rng.unit() * 0.05).to_bits())
                        .collect();
                    quantize_bf16_to_int4(&w, out_dim, in_dim)
                };
                let xs: Vec<f32> = if adversarial {
                    rng.activations(tokens * in_dim)
                } else {
                    (0..tokens * in_dim).map(|_| rng.unit()).collect()
                };
                let (qx, sx, nb8) = frozen_q8_tile_quantize(&xs, in_dim, tokens);
                for t in 0..tokens {
                    let (qt, st, nt) = (
                        &qx[t * in_dim..(t + 1) * in_dim],
                        &sx[t * ng..(t + 1) * ng],
                        &nb8[t * ng..(t + 1) * ng],
                    );
                    let mut want = vec![0.0f64; out_dim];
                    let mut new = vec![0.0f32; out_dim];
                    let mut old = vec![0.0f32; out_dim];
                    for r in 0..out_dim {
                        let (p_row, s_row) =
                            (&packed[r * ps..(r + 1) * ps], &scales[r * ss..(r + 1) * ss]);
                        let mut acc = 0.0f64;
                        for g in 0..ng {
                            let mut d = 0i64;
                            for i in 0..16 {
                                let byte = p_row[g * 16 + i];
                                d += ((byte & 0x0F) as i64 - 8) * qt[g * 32 + i] as i64
                                    + ((byte >> 4) as i64 - 8) * qt[g * 32 + 16 + i] as i64;
                            }
                            let sw = bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
                            acc += sw as f64 * st[g] as f64 * d as f64;
                        }
                        want[r] = acc;
                        new[r] = frozen_q8_row(p_row, s_row, qt, st);
                        old[r] = old_q8_row(p_row, s_row, qt, st, nt);
                    }
                    let scale = want
                        .iter()
                        .fold(0.0f64, |m, v| m.max(v.abs()))
                        .max(f64::MIN_POSITIVE);
                    for r in 0..out_dim {
                        new_err = new_err.max((new[r] as f64 - want[r]).abs() / scale);
                        old_err = old_err.max((old[r] as f64 - want[r]).abs() / scale);
                        outputs += 1;
                    }
                }
            }
            eprintln!(
                "q8_arith_is_closer_to_exact_than_old: adversarial={adversarial} outputs={outputs} new_max_rel={new_err:.3e} old_max_rel={old_err:.3e}"
            );
            assert!(
                new_err <= old_err,
                "adversarial={adversarial}: new max rel error {new_err:.3e} > old {old_err:.3e}"
            );
        }
    }

    #[test]
    #[ignore]
    fn bench_qlinear_int4_vs_q8() {
        use std::time::Instant;
        let isa = detect_int4_isa();
        let q8 = use_q8_activations();
        let in_dim = 2048usize;
        let shell_out = 8192usize;
        let head_out = 248_320usize;
        let make = |out_dim: usize| {
            let packed = vec![0x9Au8; out_dim * (in_dim / 2)];
            let scales = vec![0x80u8; out_dim * (in_dim / INT4_GROUP_SIZE) * 2];
            QLinear(QLinearInner::Int4 {
                packed,
                scales,
                out_dim,
                in_dim,
                #[cfg(target_arch = "x86_64")]
                prepacked: None,
            })
        };
        let shell = make(shell_out);
        let head = make(head_out);
        let x1: Vec<f32> = (0..in_dim)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.02)
            .collect();
        let x64: Vec<f32> = (0..64 * in_dim)
            .map(|i| ((i % 97) as f32 - 48.0) * 0.02)
            .collect();
        let mut y1 = vec![0.0f32; shell_out];
        let mut y64 = vec![0.0f32; 64 * shell_out];
        let mut yh = vec![0.0f32; head_out];

        for _ in 0..3 {
            shell.forward_vec(&x1, &mut y1, true);
            shell.forward_batch(&x64, 64, &mut y64, true);
            head.forward_vec(&x1, &mut yh, false);
        }

        let t0 = Instant::now();
        for _ in 0..40 {
            shell.forward_vec(&x1, &mut y1, true);
        }
        let shell_b1_ms = t0.elapsed().as_secs_f64() * 1e3 / 40.0;

        let t1 = Instant::now();
        for _ in 0..10 {
            shell.forward_batch(&x64, 64, &mut y64, true);
        }
        let shell_b64_ms = t1.elapsed().as_secs_f64() * 1e3 / 10.0;

        let t2 = Instant::now();
        for _ in 0..10 {
            head.forward_vec(&x1, &mut yh, false);
        }
        let head_b1_ms = t2.elapsed().as_secs_f64() * 1e3 / 10.0;

        eprintln!(
            "isa={isa:?} q8_act={q8} | shell[8192x2048] B=1: {shell_b1_ms:.2} ms, B=64: {shell_b64_ms:.2} ms ({:.0} tok/s/proj) | lm_head[248320x2048] B=1: {head_b1_ms:.2} ms",
            64_000.0 / shell_b64_ms
        );
    }

    /// Cost of one rayon parallel region issued the way decode issues ~700 per
    /// token: from a thread outside the pool (each region injects a job and
    /// parks the caller, rayon-core `in_worker_cold`) or inside it
    /// (`rayon::scope`), with a serial gap after each region standing in for
    /// decode's serial HC / norm / gate code, during which idle workers go to
    /// sleep after 32 yields. The region itself does almost no work, so its
    /// time is the dispatch cost. Prints the median of 5 rounds:
    /// `cargo test --release -p cascadia-engine-sparse-moe bench_rayon_dispatch -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_rayon_dispatch_overhead() {
        use rayon::prelude::*;
        use std::time::Instant;
        const REGIONS: usize = 700;
        let region = |y: &mut [f32], k: usize| {
            y.par_chunks_mut(32).enumerate().for_each(|(ci, c)| {
                for (i, v) in c.iter_mut().enumerate() {
                    *v = (ci * 32 + i + k) as f32;
                }
            });
        };
        let spin = |us: u64| {
            let t = Instant::now();
            while t.elapsed().as_micros() < us as u128 {
                std::hint::spin_loop();
            }
        };
        let mut y = vec![0.0f32; 2048];
        eprintln!("DISPATCH threads={}", rayon::current_num_threads());
        for gap in [0u64, 30, 200] {
            for inside in [false, true] {
                let mut per: Vec<f64> = Vec::new();
                for _ in 0..5 {
                    let mut run = || {
                        let t = Instant::now();
                        for k in 0..REGIONS {
                            region(&mut y, k);
                            spin(gap);
                        }
                        t.elapsed().as_secs_f64()
                    };
                    let secs = if inside {
                        rayon::scope(|_| run())
                    } else {
                        run()
                    };
                    per.push((secs * 1e6 - (gap * REGIONS as u64) as f64) / REGIONS as f64);
                }
                per.sort_by(f64::total_cmp);
                eprintln!(
                    "DISPATCH mode={} gap_us={gap} regions={REGIONS} per_region_us={:.1} (min {:.1} max {:.1}) ms_per_720_regions={:.2}",
                    if inside { "inside" } else { "outside" },
                    per[2],
                    per[0],
                    per[4],
                    per[2] * 720.0 / 1000.0
                );
            }
        }
        assert!(y.iter().all(|v| v.is_finite()));
    }

    /// The weights-outer batched GEMM equals, bit for bit, both the old
    /// tokens-outer loop ([`int4_gemm_raw_reference`] /
    /// [`bf16_gemm_raw_reference`]) and the single-token path run per token,
    /// for INT4 (the `u4 x s8` path by default, else `u4 x f32` on whatever
    /// `detect_int4_isa` picks) and BF16. Shapes include `out_dim` values that are
    /// not multiples of either row chunk (16, 32), and token counts on both
    /// sides of the 4- and 8-token tile sizes.
    #[test]
    fn batched_gemm_matches_reference_and_gemv_bitwise() {
        let mut rng = Lcg(0x6765_6d6d_6f75_7465);
        let shapes = [(1usize, 32usize), (37, 64), (50, 96), (100, 256), (300, 64)];
        for &(out_dim, in_dim) in &shapes {
            let ng = in_dim / INT4_GROUP_SIZE;
            let packed = rng.bytes(out_dim * in_dim / 2);
            let scales = rng.scales(out_dim * ng);
            let w_bf16: Vec<u16> = (0..out_dim * in_dim)
                .map(|_| bf16::from_f32(rng.unit()).to_bits())
                .collect();
            let q_bf16 = QLinear::from_bf16_vec(w_bf16.clone(), out_dim, in_dim, ShellQuant::Bf16);
            for rows in [2usize, 3, 7, 8, 9, 17, 33, 100] {
                let xs = rng.activations(rows * in_dim);
                for round_bf16 in [true, false] {
                    let ctx = format!(
                        "out_dim={out_dim} in_dim={in_dim} rows={rows} round_bf16={round_bf16}"
                    );

                    let mut got = vec![f32::NAN; rows * out_dim];
                    int4_gemm_raw(
                        &packed, &scales, out_dim, in_dim, &xs, rows, &mut got, round_bf16,
                    );
                    let mut want = vec![f32::NAN; rows * out_dim];
                    int4_gemm_raw_reference(
                        &packed, &scales, out_dim, in_dim, &xs, rows, &mut want, round_bf16,
                    );
                    assert_eq!(bits_of(&got), bits_of(&want), "int4 vs old loop: {ctx}");
                    let mut per_tok = vec![f32::NAN; rows * out_dim];
                    for t in 0..rows {
                        int4_gemv_raw(
                            &packed,
                            &scales,
                            out_dim,
                            in_dim,
                            &xs[t * in_dim..(t + 1) * in_dim],
                            &mut per_tok[t * out_dim..(t + 1) * out_dim],
                            round_bf16,
                        );
                    }
                    assert_eq!(bits_of(&got), bits_of(&per_tok), "int4 vs gemv: {ctx}");

                    let mut got = vec![f32::NAN; rows * out_dim];
                    q_bf16.forward_batch(&xs, rows, &mut got, round_bf16);
                    let mut want = vec![f32::NAN; rows * out_dim];
                    bf16_gemm_raw_reference(
                        &w_bf16, out_dim, in_dim, &xs, rows, &mut want, round_bf16,
                    );
                    assert_eq!(bits_of(&got), bits_of(&want), "bf16 vs old loop: {ctx}");
                    let mut per_tok = vec![f32::NAN; rows * out_dim];
                    for t in 0..rows {
                        q_bf16.forward_vec(
                            &xs[t * in_dim..(t + 1) * in_dim],
                            &mut per_tok[t * out_dim..(t + 1) * out_dim],
                            round_bf16,
                        );
                    }
                    assert_eq!(bits_of(&got), bits_of(&per_tok), "bf16 vs gemv: {ctx}");
                }
            }
        }
    }

    /// The 2 weight rows x 3 tokens AVX2 tiles of [`bf16_gemm_raw`] equal
    /// the frozen 1 row x 4 tokens loop ([`bf16_gemm_raw_reference`]) bit
    /// for bit, rounded and not: at the HC mix's down (256 x 8192) and up
    /// (8192 x 256) shapes, and at shapes whose `in_dim` exercises the
    /// 8-element and scalar tails (and only the scalar tail) and whose
    /// `out_dim` leaves an odd row or a short chunk; token counts 1..=7
    /// (every short last tile) and 100.
    #[test]
    fn bf16_gemm_2x3_matches_frozen_bitwise() {
        #[cfg(target_arch = "x86_64")]
        let avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2_fma = false;
        if !avx2_fma {
            println!("GEMM_2X3_TEST: skipped (no AVX2+FMA on this host)");
            return;
        }
        let mut rng = Lcg(0x6765_6d6d_5f32_7833);
        // (out_dim, in_dim): HC down, HC up, then tails.
        let shapes = [
            (256usize, 8192usize),
            (8192, 256),
            (37, 8192 + 8 + 3),
            (50, 29),
            (19, 37),
            (3, 24),
            (7, 5),
            (5, 12),
        ];
        let mut n = 0usize;
        for &(out_dim, in_dim) in &shapes {
            let w: Vec<u16> = (0..out_dim * in_dim)
                .map(|_| bf16::from_f32(rng.unit()).to_bits())
                .collect();
            for rows in (1usize..=7).chain([100]) {
                let xs = rng.activations(rows * in_dim);
                for round_bf16 in [true, false] {
                    let mut want = vec![f32::NAN; rows * out_dim];
                    bf16_gemm_raw_reference(&w, out_dim, in_dim, &xs, rows, &mut want, round_bf16);
                    let mut got = vec![f32::NAN; rows * out_dim];
                    bf16_gemm_raw(&w, out_dim, in_dim, &xs, rows, &mut got, round_bf16);
                    assert_eq!(
                        bits_of(&got),
                        bits_of(&want),
                        "out={out_dim} in={in_dim} rows={rows} round={round_bf16}"
                    );
                    n += 1;
                }
            }
        }
        println!("GEMM_2X3_TEST: {n} matrix results");
    }

    /// `Q8Tile::quantize` before its per-row body moved into
    /// `q8_quantize_row`, verbatim but returning `(qx, sx, 8 * sum(q))` per
    /// group. Do not edit: it pins the quantized bytes `Q8Rows` and `Q8Act`
    /// must give.
    fn frozen_q8_tile_quantize(
        x_tile: &[f32],
        in_dim: usize,
        b: usize,
    ) -> (Vec<i8>, Vec<f32>, Vec<i32>) {
        let ng = in_dim / INT4_GROUP_SIZE;
        let mut qx = vec![0i8; b * in_dim];
        let mut sx = vec![0.0f32; b * ng];
        let mut nb8 = vec![0i32; b * ng];
        for k in 0..b {
            let xk = &x_tile[k * in_dim..(k + 1) * in_dim];
            let qk = &mut qx[k * in_dim..(k + 1) * in_dim];
            let sk = &mut sx[k * ng..(k + 1) * ng];
            let nk = &mut nb8[k * ng..(k + 1) * ng];
            for g in 0..ng {
                let base = g * INT4_GROUP_SIZE;
                let mut amax = 0.0f32;
                for i in 0..INT4_GROUP_SIZE {
                    let a = xk[base + i].abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let s = (amax / 127.0).max(1e-12);
                let inv_s = 1.0 / s;
                let mut sum_q = 0i32;
                for i in 0..16 {
                    let qe = (xk[base + 2 * i] * inv_s).round().clamp(-127.0, 127.0) as i8;
                    let qo = (xk[base + 2 * i + 1] * inv_s).round().clamp(-127.0, 127.0) as i8;
                    qk[base + i] = qe;
                    qk[base + 16 + i] = qo;
                    sum_q += (qe as i32) + (qo as i32);
                }
                sk[g] = s;
                nk[g] = 8 * sum_q;
            }
        }
        (qx, sx, nb8)
    }

    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "walks all 2^32 f32 bit patterns; run with --release"
    )]
    fn q8_round_matches_round_clamp_for_every_f32() {
        const CHUNK: u64 = 1 << 20;
        let first_mismatch = (0..(1u64 << 32) / CHUNK)
            .into_par_iter()
            .filter_map(|c| {
                (c * CHUNK..(c + 1) * CHUNK).map(|x| x as u32).find(|&x| {
                    let v = f32::from_bits(x);
                    q8_round(v) != v.round().clamp(-127.0, 127.0) as i8
                })
            })
            .min();
        if let Some(x) = first_mismatch {
            panic!("q8_round differs from round+clamp for f32 bits {x:#010x} (first mismatch)");
        }
    }

    /// Distinct indices into `0..pool`, `n` of them, unsorted and with gaps.
    fn scattered_rows(rng: &mut Lcg, pool: usize, n: usize) -> Vec<usize> {
        assert!(n <= pool);
        let mut all: Vec<usize> = (0..pool).collect();
        for i in (1..pool).rev() {
            all.swap(i, (rng.next_u64() as usize) % (i + 1));
        }
        all.truncate(n);
        all
    }

    /// `Q8Rows::quantize` and `Q8Act::quantize` give, row by row, exactly the
    /// bytes and numbers of the frozen quantizer (any host), and a gathered
    /// `Q8Rows` tile equals `Q8Act::quantize` of the gathered f32 rows.
    #[test]
    fn q8_rows_match_tile_quantize_bitwise() {
        let mut rng = Lcg(0x7138_726f_7773_5f71);
        for (rows, in_dim) in [(1usize, 32usize), (5, 160), (17, 512), (40, 2048)] {
            for trial in 0..3 {
                let xs: Vec<f32> = match trial {
                    0 => (0..rows * in_dim).map(|_| rng.unit()).collect(),
                    1 => rng.activations(rows * in_dim),
                    _ => (0..rows * in_dim).map(|_| rng.unit() * 1e-7).collect(),
                };
                let ctx = format!("rows={rows} in={in_dim} trial={trial}");
                let (qx, sx, nb8) = frozen_q8_tile_quantize(&xs, in_dim, rows);
                let q = Q8Rows::quantize(&xs, rows, in_dim);
                assert_eq!(
                    (q.rows, q.in_dim, q.ng),
                    (rows, in_dim, in_dim / 32),
                    "{ctx}"
                );
                assert_eq!(q.qx, qx, "qx: {ctx}");
                assert_eq!(bits_of(&q.sx), bits_of(&sx), "sx: {ctx}");
                assert_eq!(q.nb8, nb8, "nb8: {ctx}");
                let t = Q8Act::quantize(&xs, in_dim, rows);
                assert_eq!(t.ng, in_dim / 32, "act ng: {ctx}");
                assert_eq!(t.qx, qx, "act qx: {ctx}");
                assert_eq!(bits_of(&t.sx), bits_of(&sx), "act sx: {ctx}");
                assert_eq!(t.nb8, nb8, "act nb8: {ctx}");
                let idx = scattered_rows(&mut rng, rows, rows.min(Q8_TILE_TOKENS));
                let mut gathered = Vec::with_capacity(idx.len() * in_dim);
                for &r in &idx {
                    gathered.extend_from_slice(&xs[r * in_dim..(r + 1) * in_dim]);
                }
                let want = Q8Act::quantize(&gathered, in_dim, idx.len());
                let got = q.gather(&idx);
                assert_eq!(got.ng, want.ng, "gather ng: {ctx}");
                assert_eq!(got.qx, want.qx, "gather qx: {ctx}");
                assert_eq!(bits_of(&got.sx), bits_of(&want.sx), "gather sx: {ctx}");
                assert_eq!(got.nb8, want.nb8, "gather nb8: {ctx}");
            }
        }
    }

    /// `int4_gemm_raw_q8rows` over scattered rows equals `int4_gemm_raw` on
    /// those f32 rows gathered into one `xs`, bit for bit, at the expert
    /// shapes and token counts around the 8-token tile. Needs the `u4 x s8`
    /// path (`CASCADIA_QWEN4_Q8_ACT` on, the default); skipped otherwise.
    #[test]
    fn int4_gemm_raw_q8rows_matches_gathered_gemm_bitwise() {
        if !q8_path_active() {
            eprintln!("int4_gemm_raw_q8rows_matches_gathered_gemm_bitwise: u4 x s8 path not active on this host, skipped");
            return;
        }
        let mut rng = Lcg(0x7138_6765_6d6d_5f72);
        let pool = 50usize;
        for (out_dim, in_dim) in [(512usize, 2048usize), (64, 256)] {
            let ps = in_dim / 2;
            let ss = (in_dim / INT4_GROUP_SIZE) * 2;
            let packed = rng.bytes(out_dim * ps);
            let scales = rng.scales(out_dim * ss / 2);
            let xs = rng.activations(pool * in_dim);
            let q8 = Q8Rows::quantize(&xs, pool, in_dim);
            for n in [1usize, 2, 7, 8, 9, 17, 33] {
                let idx = scattered_rows(&mut rng, pool, n);
                let mut gathered = Vec::with_capacity(n * in_dim);
                for &r in &idx {
                    gathered.extend_from_slice(&xs[r * in_dim..(r + 1) * in_dim]);
                }
                for round_bf16 in [true, false] {
                    let ctx = format!("out={out_dim} in={in_dim} n={n} round={round_bf16}");
                    let mut want = vec![f32::NAN; n * out_dim];
                    int4_gemm_raw(
                        &packed, &scales, out_dim, in_dim, &gathered, n, &mut want, round_bf16,
                    );
                    let mut got = vec![f32::NAN; n * out_dim];
                    int4_gemm_raw_q8rows(
                        &packed, &scales, out_dim, in_dim, &q8, &idx, &mut got, round_bf16,
                    );
                    assert_eq!(bits_of(&got), bits_of(&want), "{ctx}");
                }
            }
        }
    }

    /// Prefill GEMM time, median of 3 timed runs after one warm-up, on random
    /// weights: `int4_gemm_raw` (`kind=int4`, checked bit for bit against
    /// per-token `int4_gemv_raw`), at the routed-expert shapes also
    /// `int4_gemm_raw_q8rows` on once-quantized tokens against
    /// `int4_gemm_raw` on the gathered rows (`kind=int4_q8rows`), activation
    /// quantization alone (`kind=quantize`), the `u4 x s8` GEMM pass kernel
    /// alone (`kind=pass`, x86_64 SIMD), and BF16 old loop vs driver
    /// (`kind=bf16`). The model-shape totals are `bench_int4_unpack_reuse`.
    /// Run on the target box:
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib bench_prefill_gemm -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_prefill_gemm() {
        use std::time::Instant;
        fn median_ms(mut f: impl FnMut()) -> f64 {
            f();
            let mut v: Vec<f64> = (0..3)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            v.sort_by(f64::total_cmp);
            v[1]
        }
        let report = |kind: &str, out: usize, inn: usize, rows: usize, old: f64, new: f64| {
            eprintln!(
                "GEMM_BENCH kind={kind} out={out} in={inn} rows={rows} old_ms={old:.2} new_ms={new:.2} speedup={:.2}",
                old / new
            );
        };
        eprintln!(
            "GEMM_BENCH isa={} threads={}",
            int4_isa_name(),
            rayon::current_num_threads()
        );
        let mut rng = Lcg(0x6265_6e63_6867_656d);
        for (out_dim, in_dim) in [(8192usize, 2048usize), (2048, 8192), (768, 2048)] {
            let packed = rng.bytes(out_dim * in_dim / 2);
            let scales = rng.scales(out_dim * (in_dim / INT4_GROUP_SIZE));
            for rows in [17usize, 128, 547] {
                let xs: Vec<f32> = (0..rows * in_dim).map(|_| rng.unit()).collect();
                let mut y = vec![0.0f32; rows * out_dim];
                let ms = median_ms(|| {
                    int4_gemm_raw(&packed, &scales, out_dim, in_dim, &xs, rows, &mut y, true)
                });
                let mut per_tok = vec![0.0f32; rows * out_dim];
                for t in 0..rows {
                    int4_gemv_raw(
                        &packed,
                        &scales,
                        out_dim,
                        in_dim,
                        &xs[t * in_dim..(t + 1) * in_dim],
                        &mut per_tok[t * out_dim..(t + 1) * out_dim],
                        true,
                    );
                }
                assert_eq!(bits_of(&y), bits_of(&per_tok));
                eprintln!("GEMM_BENCH kind=int4 out={out_dim} in={in_dim} rows={rows} ms={ms:.2}");
            }
        }

        // Routed-expert shapes (w1/w3: 512 x 2048, w2: 2048 x 512) at the
        // per-expert token counts of a 547-token prompt (~17 avg). The rows
        // are scattered picks from 547 tokens; `kind=int4_q8rows` times
        // `int4_gemm_raw_q8rows` on the once-quantized tokens against
        // `int4_gemm_raw` on the gathered f32 rows (quantize included).
        let pool = 547usize;
        for (out_dim, in_dim) in [(512usize, 2048usize), (2048, 512)] {
            let packed = rng.bytes(out_dim * in_dim / 2);
            let scales = rng.scales(out_dim * (in_dim / INT4_GROUP_SIZE));
            let all: Vec<f32> = (0..pool * in_dim).map(|_| rng.unit()).collect();
            let q8 = q8_path_active().then(|| Q8Rows::quantize(&all, pool, in_dim));
            for rows in [9usize, 17, 33, 64] {
                let idx = scattered_rows(&mut rng, pool, rows);
                let mut xs = Vec::with_capacity(rows * in_dim);
                for &r in &idx {
                    xs.extend_from_slice(&all[r * in_dim..(r + 1) * in_dim]);
                }
                let mut y = vec![0.0f32; rows * out_dim];
                let ms = median_ms(|| {
                    int4_gemm_raw(&packed, &scales, out_dim, in_dim, &xs, rows, &mut y, true)
                });
                eprintln!("GEMM_BENCH kind=int4 out={out_dim} in={in_dim} rows={rows} ms={ms:.2}");
                if let Some(q8) = &q8 {
                    let mut y_q8 = vec![0.0f32; rows * out_dim];
                    let q8_ms = median_ms(|| {
                        int4_gemm_raw_q8rows(
                            &packed, &scales, out_dim, in_dim, q8, &idx, &mut y_q8, true,
                        )
                    });
                    assert_eq!(bits_of(&y_q8), bits_of(&y));
                    report("int4_q8rows", out_dim, in_dim, rows, ms, q8_ms);
                }
            }
        }

        // Activation quantization of a 547-token prompt at hidden 2048: once
        // per row (`Q8Rows`), and as `int4_gemm_raw` does it, one `Q8Act`
        // per 8-token tile.
        {
            let (rows, in_dim) = (547usize, 2048usize);
            let xs: Vec<f32> = (0..rows * in_dim).map(|_| rng.unit()).collect();
            let ms = median_ms(|| {
                std::hint::black_box(Q8Rows::quantize(&xs, rows, in_dim));
            });
            let tiles = token_tiles(rows, Q8_TILE_TOKENS);
            let tiles_ms = median_ms(|| {
                let q: Vec<Q8Act> = tiles
                    .par_iter()
                    .map(|&(t0, b)| Q8Act::quantize(&xs[t0 * in_dim..(t0 + b) * in_dim], in_dim, b))
                    .collect();
                std::hint::black_box(q);
            });
            eprintln!(
                "GEMM_BENCH kind=quantize rows={rows} in={in_dim} ms={ms:.2} tiles_ms={tiles_ms:.2}"
            );
        }

        // GEMM pass kernel alone, one thread: 8 tokens (two passes) over
        // every 8-row block of a 512 x 2048 matrix unpacked once, `reps`
        // times (L2 resident, so this is kernel compute, not memory).
        #[cfg(target_arch = "x86_64")]
        if !matches!(detect_q8_isa(), Q8Isa::Scalar) {
            let isa = detect_q8_isa();
            let (out_dim, in_dim, b, reps) = (512usize, 2048usize, Q8_TILE_TOKENS, 50usize);
            let ng = in_dim / INT4_GROUP_SIZE;
            let (ps, ss) = (in_dim / 2, ng * 2);
            let packed = rng.bytes(out_dim * ps);
            let scales = rng.scales(out_dim * ng);
            let xs: Vec<f32> = (0..b * in_dim).map(|_| rng.unit()).collect();
            let q8 = Q8Act::quantize(&xs, in_dim, b);
            let blocks = out_dim / Q8_BLOCK_ROWS;
            let mut u = vec![0u8; blocks * ng * Q8_UNPACKED_BG];
            let mut sw = vec![0.0f32; blocks * ng * Q8_BLOCK_ROWS];
            for (bi, (ub, sb)) in u
                .chunks_mut(ng * Q8_UNPACKED_BG)
                .zip(sw.chunks_mut(ng * Q8_BLOCK_ROWS))
                .enumerate()
            {
                let r = bi * Q8_BLOCK_ROWS;
                q8_unpack_block(
                    isa,
                    &packed[r * ps..(r + Q8_BLOCK_ROWS) * ps],
                    &scales[r * ss..(r + Q8_BLOCK_ROWS) * ss],
                    Q8_BLOCK_ROWS,
                    ng,
                    ub,
                    sb,
                );
            }
            let mut out = [[0.0f32; Q8_BLOCK_ROWS]; Q8_PASS_TOKENS];
            let ms = median_ms(|| {
                for _ in 0..reps {
                    for (ub, sb) in u
                        .chunks(ng * Q8_UNPACKED_BG)
                        .zip(sw.chunks(ng * Q8_BLOCK_ROWS))
                    {
                        for k0 in (0..b).step_by(Q8_PASS_TOKENS) {
                            q8_gemm_pass(isa, ub, sb, &q8, k0, &mut out);
                            std::hint::black_box(&out);
                        }
                    }
                }
            });
            eprintln!(
                "GEMM_BENCH kind=pass b={b} out={out_dim} in={in_dim} ms={ms:.2} reps={reps} isa={isa:?}"
            );
        }

        let (out_dim, in_dim, rows) = (8192usize, 2048usize, 547usize);
        let w: Vec<u16> = (0..out_dim * in_dim)
            .map(|_| bf16::from_f32(rng.unit()).to_bits())
            .collect();
        let xs: Vec<f32> = (0..rows * in_dim).map(|_| rng.unit()).collect();
        let mut y_old = vec![0.0f32; rows * out_dim];
        let mut y_new = vec![0.0f32; rows * out_dim];
        let old =
            median_ms(|| bf16_gemm_raw_reference(&w, out_dim, in_dim, &xs, rows, &mut y_old, true));
        let new = median_ms(|| bf16_gemm_raw(&w, out_dim, in_dim, &xs, rows, &mut y_new, true));
        assert_eq!(bits_of(&y_old), bits_of(&y_new));
        report("bf16", out_dim, in_dim, rows, old, new);
    }

    /// Prefill time of `int4_gemm_raw` at the model's projection shapes
    /// (shells at 547 rows; routed experts w1 / w3 / w2 at 9, the average
    /// and 33 rows), at 1 thread (pinned to the first fast core) and 4
    /// threads (pinned to the fast cores) when pinning applies. Prints one
    /// `PREFILL_BENCH` per shape and thread count and `PREFILL_TOTAL` per
    /// thread count: shapes weighted by their calls in a 547-token prompt
    /// (the R8 prototype's `R8_TOTAL r8_ms`). Shapes from
    /// `$CASCADIA_QWEN4_EXPORT`'s manifest when set, else the built-in
    /// Qwen4-35B-A3B dimensions.
    ///
    /// `CASCADIA_QWEN4_EXPORT=<export dir> cargo test --release -p
    /// cascadia-engine-sparse-moe --lib bench_int4_unpack_reuse -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_int4_unpack_reuse() {
        bench_model::prefill();
    }

    /// Decode time of the int4 GEMVs per decoded token: shells through
    /// `int4_gemv_raw`, routed experts through `swiglu_mmap_token_fused`'s
    /// two `Int4Act::rows` regions (w1 + w3 of every routed expert on one
    /// activation, then w2 per expert on its own), cycling through >= 96 MiB
    /// of distinct matrices per shape, at 1 and 4 pinned threads. Prints
    /// `DECODE_BENCH` per shape and thread count and `DECODE_TOTAL` per
    /// thread count, weighted by calls per decoded token (the R8
    /// prototype's `R8G_TOTAL r8_ms_per_token`). Shapes from
    /// `$CASCADIA_QWEN4_EXPORT`'s manifest when set, else built-in 35B.
    ///
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib
    /// bench_int4_decode_kernels -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_int4_decode_kernels() {
        bench_model::decode();
    }

    /// [`bench_int4_decode_kernels`]' shell shapes, working set and pinned
    /// 1 / 4 thread pools, timing the row-major GEMV kernel (`current`)
    /// against the [`Prepacked`] one (`prepacked`) on every SIMD `u4 x s8`
    /// kernel set the host has, both through the production driver shape
    /// (32-row rayon tasks, activation quantization in the timed call),
    /// interleaved in a rotated order. The prepacked copies are built before
    /// timing (a one-off load cost). Prints `PREPACK_BENCH shape=...` per
    /// shape, variant, kernel set and thread count (with the buffers' base
    /// `% 64`), and `PREPACK_BENCH variant=<v> isa=<isa> threads=<n>
    /// total_ms_per_token=<x>` per variant, kernel set and thread count
    /// (weighted as `DECODE_TOTAL`, shells only).
    ///
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib
    /// qwen4::qlinear::tests::bench_int4_prepack_decode -- --ignored
    /// --nocapture --test-threads=1`
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_int4_prepack_decode() {
        bench_model::prepack();
    }

    /// The prepacked decode GEMV ([`q8_gemv_prepacked`]) equals the
    /// row-major one ([`q8_gemv_rows`]) bit for bit, rounded and not, on
    /// every SIMD `u4 x s8` kernel set the host has: at the decode bench's
    /// shapes (qkv / q, z, out / o, k / v / shared wg / wu, idx, shared wd,
    /// experts) and at odd shapes: group counts that are not a multiple of
    /// 8 and `out_dim % 8 != 0` (the zero-padded last block).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn prepacked_decode_matches_row_major_bitwise() {
        let isas: Vec<Q8Isa> = host_q8_isas()
            .into_iter()
            .filter(|i| !matches!(i, Q8Isa::Scalar))
            .collect();
        if isas.is_empty() {
            eprintln!(
                "prepacked_decode_matches_row_major_bitwise: no SIMD u4 x s8 kernels, skipped"
            );
            return;
        }
        let mut shapes: Vec<(usize, usize)> = bench_model::decode_shapes()
            .into_iter()
            .map(|(_, o, i)| (o, i))
            .collect();
        // ng 1, 5, 9, 65: 8-group scale-block tails; out_dim % 8 != 0: the
        // zero-padded last block (out 3: a single partial block).
        shapes.extend([
            (3usize, 32usize),
            (13, 160),
            (21, 288),
            (37, 2080),
            (45, 512),
        ]);
        let mut rng = Lcg(0x7072_6570_6163_6b5f);
        let mut cases = 0usize;
        for &(out_dim, in_dim) in &shapes {
            let ng = in_dim / INT4_GROUP_SIZE;
            let packed = rng.bytes(out_dim * in_dim / 2);
            let scales = rng.scales(out_dim * ng);
            let pk = Prepacked::build(&packed, &scales, out_dim, in_dim);
            assert_eq!(pk.base_mod64(), (0, 0));
            for trial in 0..2 {
                let x: Vec<f32> = if trial == 0 {
                    (0..in_dim).map(|_| rng.unit()).collect()
                } else {
                    rng.activations(in_dim)
                };
                let q8 = Q8Act::quantize(&x, in_dim, 1);
                for &isa in &isas {
                    for round_bf16 in [false, true] {
                        let mut want = vec![f32::NAN; out_dim];
                        q8_gemv_rows(isa, &packed, &scales, &q8, in_dim, round_bf16, &mut want);
                        let mut got = vec![f32::NAN; out_dim];
                        q8_gemv_prepacked(isa, &pk, &q8, round_bf16, &mut got);
                        assert_eq!(
                            bits_of(&got),
                            bits_of(&want),
                            "{isa:?} out={out_dim} in={in_dim} trial={trial} round={round_bf16}"
                        );
                        cases += 1;
                    }
                }
            }
        }
        eprintln!("prepacked_decode_matches_row_major_bitwise: {cases} matrix results on {isas:?}");
    }

    /// End to end: an INT4 `QLinear` with its decode prepack built gives
    /// the same `forward_vec` bits as one without, rounded and not, on the
    /// kernel set this host detects (skipped without a SIMD `u4 x s8` set or
    /// with `CASCADIA_QWEN4_Q8_ACT` off, where prepack is never built).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn qlinear_prepack_on_off_forward_vec_bitwise() {
        if !use_q8_activations() || matches!(detect_q8_isa(), Q8Isa::Scalar) {
            eprintln!("qlinear_prepack_on_off_forward_vec_bitwise: no SIMD u4 x s8 path, skipped");
            return;
        }
        let mut rng = Lcg(0x6f6e_5f6f_6666_5f70);
        for (out_dim, in_dim) in [(13usize, 160usize), (45, 512), (512, 2048), (2048, 512)] {
            let w: Vec<u16> = (0..out_dim * in_dim)
                .map(|_| bf16::from_f32(rng.unit() * 0.05).to_bits())
                .collect();
            let off = QLinear::from_bf16_vec(w.clone(), out_dim, in_dim, ShellQuant::Int4);
            let mut on = QLinear::from_bf16_vec(w, out_dim, in_dim, ShellQuant::Int4);
            let bytes = on.build_decode_prepack();
            assert!(off.prepacked().is_none() && on.prepacked().is_some());
            assert_eq!(
                bytes,
                (out_dim.div_ceil(8) * (in_dim / INT4_GROUP_SIZE) * (128 + 16))
                    .next_multiple_of(64)
            );
            let x: Vec<f32> = rng.activations(in_dim);
            for round_bf16 in [false, true] {
                let mut y_off = vec![f32::NAN; out_dim];
                let mut y_on = vec![f32::NAN; out_dim];
                off.forward_vec(&x, &mut y_off, round_bf16);
                on.forward_vec(&x, &mut y_on, round_bf16);
                assert_eq!(
                    bits_of(&y_on),
                    bits_of(&y_off),
                    "out={out_dim} in={in_dim} round={round_bf16}"
                );
            }
        }
    }

    /// The model-shape int4 benches.
    mod bench_model {
        use super::*;
        use crate::qwen4::moe::tests::{bench_pin_mask, bench_pool};
        use std::hint::black_box;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Instant;

        /// The model's dimensions the benches need.
        struct Dims {
            src: String,
            h: usize,
            qkv: usize,
            v_dim: usize,
            q_out: usize,
            kv_out: usize,
            o_in: usize,
            idx_out: usize,
            sh: usize,
            inter: usize,
            n_exp: usize,
            top_k: usize,
            layers: usize,
            qsa: usize,
        }

        /// From `$CASCADIA_QWEN4_EXPORT`'s manifest (as the loader sizes
        /// each projection), else the built-in Qwen4-35B-A3B dimensions.
        fn dims() -> Dims {
            let builtin = |src: String| Dims {
                src,
                h: 2048,
                qkv: 16 * 128 * 2 + 32 * 128,
                v_dim: 32 * 128,
                q_out: 16 * 2 * 256,
                kv_out: 2 * 256,
                o_in: 16 * 256,
                idx_out: (4 + 1) * 128,
                sh: 512,
                inter: 512,
                n_exp: 256,
                top_k: 8,
                layers: 40,
                qsa: 10,
            };
            let Some(dir) = std::env::var_os("CASCADIA_QWEN4_EXPORT") else {
                return builtin("builtin_35b(CASCADIA_QWEN4_EXPORT_unset)".into());
            };
            match crate::qwen4::loader::read_manifest(std::path::Path::new(&dir)) {
                Ok(m) => Dims {
                    src: "export_manifest".into(),
                    h: m.hidden_size,
                    qkv: m.linear_num_key_heads * m.linear_key_head_dim * 2
                        + m.linear_num_value_heads * m.linear_value_head_dim,
                    v_dim: m.linear_num_value_heads * m.linear_value_head_dim,
                    q_out: m.num_attention_heads * 2 * m.head_dim,
                    kv_out: m.num_key_value_heads * m.head_dim,
                    o_in: m.num_attention_heads * m.head_dim,
                    idx_out: (m.indexer_n_heads + 1) * m.indexer_head_dim,
                    sh: m.shared_expert_intermediate_size,
                    inter: m.moe_intermediate_size,
                    n_exp: m.num_experts,
                    top_k: m.num_experts_per_tok,
                    layers: m.num_layers,
                    qsa: (0..m.num_layers).filter(|&l| m.is_qsa(l)).count(),
                },
                Err(e) => builtin(format!("builtin_35b(manifest_unreadable:{e})")),
            }
        }

        /// The shell projections `(name, out, in, calls per layer pass)`,
        /// merged by shape (names joined with `+`, counts summed).
        fn shell_shapes(d: &Dims, tag: &str) -> Vec<(String, usize, usize, usize)> {
            let gdn = d.layers - d.qsa;
            let named = [
                ("gdn_in_proj_qkv", d.qkv, d.h, gdn),
                ("gdn_in_proj_z", d.v_dim, d.h, gdn),
                ("gdn_out_proj", d.h, d.v_dim, gdn),
                ("qsa_q_proj", d.q_out, d.h, d.qsa),
                ("qsa_k_proj", d.kv_out, d.h, d.qsa),
                ("qsa_v_proj", d.kv_out, d.h, d.qsa),
                ("qsa_idx_qk_proj", d.idx_out, d.h, d.qsa),
                ("qsa_o_proj", d.h, d.o_in, d.qsa),
                ("shared_wg", d.sh, d.h, d.layers),
                ("shared_wu", d.sh, d.h, d.layers),
                ("shared_wd", d.h, d.sh, d.layers),
            ];
            let mut out: Vec<(String, usize, usize, usize)> = Vec::new();
            for (name, out_dim, in_dim, count) in named {
                if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(INT4_GROUP_SIZE) {
                    println!("{tag} skip shape={name} out={out_dim} in={in_dim} reason=not_int4");
                    continue;
                }
                match out.iter_mut().find(|c| (c.1, c.2) == (out_dim, in_dim)) {
                    Some(c) => {
                        c.0.push('+');
                        c.0.push_str(name);
                        c.3 += count;
                    }
                    None => out.push((name.to_string(), out_dim, in_dim, count)),
                }
            }
            out
        }

        /// Pools of 1 and 4 workers pinned as the server pins its pool
        /// (1 thread: the first fast core), with their thread counts.
        fn pools(tag: &str) -> Vec<(usize, rayon::ThreadPool)> {
            let (fast, why) = bench_pin_mask();
            let mut pools = Vec::new();
            for threads in [1usize, 4] {
                let mask = if threads == 1 {
                    fast.map(|m| m & m.wrapping_neg())
                } else {
                    fast
                };
                let pinned = Arc::new(AtomicUsize::new(0));
                let pool = bench_pool(threads, mask, &pinned);
                println!(
                    "{tag} threads={threads} pin={} mask={} fast_mask={} reason={why} pinned_workers={}/{threads}",
                    if mask.is_some() { "applied" } else { "none" },
                    mask.map_or("none".to_string(), |m| format!("{m:#x}")),
                    fast.map_or("none".to_string(), |m| format!("{m:#x}")),
                    pinned.load(Ordering::Relaxed),
                );
                pools.push((threads, pool));
            }
            pools
        }

        /// Median over `reps` of `f`'s per-call time (after one warm-up).
        fn median(reps: usize, mut f: impl FnMut() -> f64) -> f64 {
            f();
            let mut v: Vec<f64> = (0..reps).map(|_| f()).collect();
            v.sort_by(f64::total_cmp);
            v[reps / 2]
        }

        pub(super) fn prefill() {
            const PROMPT: usize = 547;
            const REPS: usize = 5;
            let d = dims();
            // Routed experts: expected active experts per layer for a
            // 547-token prompt with uniform top-k routing, and the average
            // tokens per active expert.
            let p_miss = (1.0 - d.top_k as f64 / d.n_exp as f64).powi(PROMPT as i32);
            let active = (d.n_exp as f64 * (1.0 - p_miss)).round() as usize;
            let exp_rows = ((PROMPT * d.top_k) as f64 / active as f64).round() as usize;
            println!(
                "PREFILL_BENCH config src={} hidden={} layers={} qsa={} experts={} top_k={} active_experts={active} expert_rows={exp_rows} prompt={PROMPT} isa={} reps={REPS}",
                d.src,
                d.h,
                d.layers,
                d.qsa,
                d.n_exp,
                d.top_k,
                int4_isa_name()
            );
            // (shape, out, in, rows, distinct matrices, calls per timing,
            // calls in a 547-token prompt).
            let mut cases: Vec<(String, usize, usize, usize, usize, usize, usize)> =
                shell_shapes(&d, "PREFILL_BENCH")
                    .into_iter()
                    .map(|(n, o, i, c)| (n, o, i, PROMPT, 2, 2, c))
                    .collect();
            // Only the average-row expert cases count toward the total.
            for rows in [9usize, exp_rows, 33] {
                let w = usize::from(rows == exp_rows);
                cases.push((
                    "expert_w1+w3".into(),
                    d.inter,
                    d.h,
                    rows,
                    64,
                    128,
                    w * 2 * active * d.layers,
                ));
                cases.push((
                    "expert_w2".into(),
                    d.h,
                    d.inter,
                    rows,
                    64,
                    128,
                    w * active * d.layers,
                ));
            }
            let pools = pools("PREFILL_BENCH");
            let mut rng = Lcg(0x7238_5f62_656e_6368);
            let mut totals = vec![0.0f64; pools.len()];
            for (shape, out_dim, in_dim, rows, mats_n, calls, prompt_calls) in &cases {
                let (out_dim, in_dim, rows, mats_n, calls) =
                    (*out_dim, *in_dim, *rows, *mats_n, *calls);
                let mats: Vec<(Vec<u8>, Vec<u8>)> = (0..mats_n)
                    .map(|_| {
                        let w: Vec<u16> = (0..out_dim * in_dim)
                            .map(|_| bf16::from_f32(rng.unit() * 0.05).to_bits())
                            .collect();
                        quantize_bf16_to_int4(&w, out_dim, in_dim)
                    })
                    .collect();
                let xs: Vec<Vec<f32>> = (0..mats_n)
                    .map(|_| (0..rows * in_dim).map(|_| rng.unit()).collect())
                    .collect();
                for (pi, (threads, pool)) in pools.iter().enumerate() {
                    let ms = pool.install(|| {
                        median(REPS, || {
                            let t = Instant::now();
                            for i in 0..calls {
                                let j = i % mats_n;
                                let (p, s) = &mats[j];
                                let mut out = vec![0.0f32; rows * out_dim];
                                int4_gemm_raw(p, s, out_dim, in_dim, &xs[j], rows, &mut out, true);
                                black_box(&out);
                            }
                            t.elapsed().as_secs_f64() * 1e3 / calls as f64
                        })
                    });
                    totals[pi] += ms * *prompt_calls as f64;
                    println!(
                        "PREFILL_BENCH shape={shape} rows={rows} out={out_dim} in={in_dim} threads={threads} ms={ms:.3} prompt_calls={prompt_calls}"
                    );
                }
            }
            for (pi, (threads, _)) in pools.iter().enumerate() {
                println!(
                    "PREFILL_TOTAL threads={threads} ms={:.1} (sum over shapes of median per-call ms x prompt_calls; 547-token prompt; int4 shell + routed expert GEMMs only)",
                    totals[pi]
                );
            }
        }

        /// The distinct `(name, out, in)` GEMV shapes [`decode`] times.
        #[cfg(target_arch = "x86_64")]
        pub(super) fn decode_shapes() -> Vec<(String, usize, usize)> {
            let d = dims();
            let mut v: Vec<(String, usize, usize)> = shell_shapes(&d, "DECODE_SHAPES")
                .into_iter()
                .map(|(n, o, i, _)| (n, o, i))
                .collect();
            v.push(("expert_w1+w3".into(), d.inter, d.h));
            v.push(("expert_w2".into(), d.h, d.inter));
            v
        }

        /// [`super::bench_int4_prepack_decode`]: [`decode`]'s shell cases,
        /// data (same seed) and pools, `current` (row-major) and `prepacked`
        /// per shape on every SIMD `u4 x s8` kernel set the host has. The two
        /// run interleaved, one pass over the sets each per repetition, in
        /// an order rotated by one every repetition, so clock or thermal
        /// drift is spread over both; each one's median over `REPS` (after
        /// one discarded warm-up round) is reported.
        #[cfg(target_arch = "x86_64")]
        pub(super) fn prepack() {
            const REPS: usize = 8;
            const WORKING_SET: usize = 96 << 20;
            const VARIANTS: [&str; 2] = ["current", "prepacked"];
            const NV: usize = VARIANTS.len();
            let isas: Vec<Q8Isa> = host_q8_isas()
                .into_iter()
                .filter(|i| !matches!(i, Q8Isa::Scalar))
                .collect();
            if isas.is_empty() {
                println!("PREPACK_BENCH skip reason=no_simd_u4xs8_kernels");
                return;
            }
            let d = dims();
            println!(
                "PREPACK_BENCH config src={} hidden={} layers={} qsa={} isas={isas:?} detected={:?} reps={REPS} order=rotated working_set_min_mib={} row_chunk={Q8_ROW_CHUNK} (prepack convert not timed)",
                d.src,
                d.h,
                d.layers,
                d.qsa,
                detect_q8_isa(),
                WORKING_SET >> 20
            );
            let cases = shell_shapes(&d, "PREPACK_BENCH");
            let pools = pools("PREPACK_BENCH");
            let mut rng = Lcg(0x7238_6765_6d76_6265);
            // [pool][isa][variant].
            let mut totals = vec![vec![[0.0f64; NV]; isas.len()]; pools.len()];
            for (shape, out_dim, in_dim, per_token) in &cases {
                let (out_dim, in_dim) = (*out_dim, *in_dim);
                let ng = in_dim / INT4_GROUP_SIZE;
                let (ps, ss) = (in_dim / 2, ng * 2);
                let mat_bytes = out_dim * ps + out_dim * ss;
                let sets = WORKING_SET.div_ceil(mat_bytes).max(2);
                let mats: Vec<(Vec<u8>, Vec<u8>)> = (0..sets)
                    .map(|_| {
                        let p = rng.bytes(out_dim * ps);
                        let s: Vec<u8> = (0..out_dim * ng)
                            .flat_map(|_| bf16::from_f32(rng.unit() * 0.01).to_le_bytes())
                            .collect();
                        (p, s)
                    })
                    .collect();
                let xs: Vec<Vec<f32>> = (0..sets)
                    .map(|_| (0..in_dim).map(|_| rng.unit()).collect())
                    .collect();
                // The one-off load-time conversion, outside every timing.
                let pks: Vec<Prepacked> = mats
                    .iter()
                    .map(|(p, s)| Prepacked::build(p, s, out_dim, in_dim))
                    .collect();
                // Worst base `% 64` over the prepacked buffers (0: aligned).
                let (cmod, smod) = pks.iter().fold((0, 0), |(c, s), pk| {
                    let (pc, psc) = pk.base_mod64();
                    (c.max(pc), s.max(psc))
                });
                // One decode call of variant `vi` on kernel set `isa` and set
                // `i`, activation quantization included (as
                // `Int4Act::prepare` does it).
                let call = |isa: Q8Isa, vi: usize, i: usize| {
                    let q8 = Q8Act::quantize(&xs[i], in_dim, 1);
                    let mut y = vec![0.0f32; out_dim];
                    if vi == 0 {
                        let (p, s) = (&mats[i].0, &mats[i].1);
                        y.par_chunks_mut(Q8_ROW_CHUNK)
                            .enumerate()
                            .for_each(|(ci, out)| {
                                let r0 = ci * Q8_ROW_CHUNK;
                                let r1 = r0 + out.len();
                                q8_gemv_rows(
                                    isa,
                                    &p[r0 * ps..r1 * ps],
                                    &s[r0 * ss..r1 * ss],
                                    &q8,
                                    in_dim,
                                    true,
                                    out,
                                );
                            });
                    } else {
                        q8_gemv_prepacked(isa, &pks[i], &q8, true, &mut y);
                    }
                    black_box(&y);
                };
                for (pi, (threads, pool)) in pools.iter().enumerate() {
                    for (ii, &isa) in isas.iter().enumerate() {
                        // `samples[vi]`: per-call us of each repetition.
                        let samples = pool.install(|| {
                            let mut samples: Vec<Vec<f64>> =
                                (0..NV).map(|_| Vec::with_capacity(REPS)).collect();
                            for r in 0..=REPS {
                                for k in 0..NV {
                                    let vi = (r + k) % NV;
                                    let t = Instant::now();
                                    for i in 0..sets {
                                        call(isa, vi, i);
                                    }
                                    let us = t.elapsed().as_secs_f64() * 1e6 / sets as f64;
                                    // Round 0 is the warm-up.
                                    if r > 0 {
                                        samples[vi].push(us);
                                    }
                                }
                            }
                            samples
                        });
                        for (vi, mut v_us) in samples.into_iter().enumerate() {
                            v_us.sort_by(f64::total_cmp);
                            let us = v_us[REPS / 2];
                            totals[pi][ii][vi] += us * *per_token as f64;
                            println!(
                                "PREPACK_BENCH shape={shape} out={out_dim} in={in_dim} variant={} isa={isa:?} threads={threads} us={us:.1} sets={sets} calls_per_token={per_token} chunks_mod64={cmod} scales_mod64={smod}",
                                VARIANTS[vi]
                            );
                        }
                    }
                }
            }
            for (pi, (threads, _)) in pools.iter().enumerate() {
                for (ii, isa) in isas.iter().enumerate() {
                    for (vi, v) in VARIANTS.into_iter().enumerate() {
                        println!(
                            "PREPACK_BENCH variant={v} isa={isa:?} threads={threads} total_ms_per_token={:.3}",
                            totals[pi][ii][vi] / 1e3
                        );
                    }
                }
            }
        }

        pub(super) fn decode() {
            const REPS: usize = 7;
            /// Minimum weight bytes cycled through per shape (well above L3).
            const WORKING_SET: usize = 96 << 20;
            /// `swiglu_mmap_token_fused`'s rows per rayon task.
            const FUSED_ROW_CHUNK: usize = 32;
            let d = dims();
            println!(
                "DECODE_BENCH config src={} hidden={} layers={} qsa={} top_k={} isa={} reps={REPS} working_set_min_mib={}",
                d.src,
                d.h,
                d.layers,
                d.qsa,
                d.top_k,
                int4_isa_name(),
                WORKING_SET >> 20
            );
            // (shape, out, in, matrices per call, one shared activation,
            // calls per decoded token).
            let mut cases: Vec<(String, usize, usize, usize, bool, usize)> =
                shell_shapes(&d, "DECODE_BENCH")
                    .into_iter()
                    .map(|(n, o, i, c)| (n, o, i, 1, true, c))
                    .collect();
            cases.push((
                "expert_w1+w3_fused".into(),
                d.inter,
                d.h,
                2 * d.top_k,
                true,
                d.layers,
            ));
            cases.push((
                "expert_w2_fused".into(),
                d.h,
                d.inter,
                d.top_k,
                false,
                d.layers,
            ));
            let pools = pools("DECODE_BENCH");
            let mut rng = Lcg(0x7238_6765_6d76_6265);
            let mut totals = vec![0.0f64; pools.len()];
            for (shape, out_dim, in_dim, per_call, shared, per_token) in &cases {
                let (out_dim, in_dim, per_call, shared) = (*out_dim, *in_dim, *per_call, *shared);
                let ng = in_dim / INT4_GROUP_SIZE;
                let (ps, ss) = (in_dim / 2, ng * 2);
                let mat_bytes = out_dim * ps + out_dim * ss;
                let sets = WORKING_SET.div_ceil(mat_bytes * per_call).max(2);
                // `sets` call inputs, each `per_call` matrices and their
                // activations; random nibbles, scales ~U(-0.01, 0.01).
                let mats: Vec<Vec<(Vec<u8>, Vec<u8>)>> = (0..sets)
                    .map(|_| {
                        (0..per_call)
                            .map(|_| {
                                let p = rng.bytes(out_dim * ps);
                                let s: Vec<u8> = (0..out_dim * ng)
                                    .flat_map(|_| bf16::from_f32(rng.unit() * 0.01).to_le_bytes())
                                    .collect();
                                (p, s)
                            })
                            .collect()
                    })
                    .collect();
                let n_act = if shared { 1 } else { per_call };
                let xs: Vec<Vec<Vec<f32>>> = (0..sets)
                    .map(|_| {
                        (0..n_act)
                            .map(|_| (0..in_dim).map(|_| rng.unit()).collect())
                            .collect()
                    })
                    .collect();
                // One decode call on set `i`, activation quantization included.
                let call = |i: usize| {
                    let set = &mats[i];
                    let mut y = vec![0.0f32; per_call * out_dim];
                    if per_call == 1 {
                        int4_gemv_raw(
                            &set[0].0, &set[0].1, out_dim, in_dim, &xs[i][0], &mut y, true,
                        );
                    } else {
                        // `swiglu_mmap_token_fused`'s region, step for step.
                        let acts: Vec<Int4Act<'_>> =
                            xs[i].iter().map(|x| Int4Act::prepare(x, in_dim)).collect();
                        y.par_chunks_mut(FUSED_ROW_CHUNK)
                            .enumerate()
                            .for_each(|(ci, out)| {
                                let base = ci * FUSED_ROW_CHUNK;
                                let (m, r0) = (base / out_dim, base % out_dim);
                                let (p, s) = (&set[m].0, &set[m].1);
                                let r1 = r0 + out.len();
                                let a = &acts[if acts.len() == 1 { 0 } else { m }];
                                a.rows(&p[r0 * ps..r1 * ps], &s[r0 * ss..r1 * ss], true, out);
                            });
                    }
                    black_box(&y);
                };
                for (pi, (threads, pool)) in pools.iter().enumerate() {
                    let us = pool.install(|| {
                        median(REPS, || {
                            let t = Instant::now();
                            for i in 0..sets {
                                call(i);
                            }
                            t.elapsed().as_secs_f64() * 1e6 / sets as f64
                        })
                    });
                    totals[pi] += us * *per_token as f64;
                    println!(
                        "DECODE_BENCH shape={shape} out={out_dim} in={in_dim} mats_per_call={per_call} threads={threads} us={us:.1} sets={sets} calls_per_token={per_token}"
                    );
                }
            }
            for (pi, (threads, _)) in pools.iter().enumerate() {
                println!(
                    "DECODE_TOTAL threads={threads} ms_per_token={:.3} (sum over shapes of median per-call us x calls_per_token; int4 shell + routed expert GEMVs only)",
                    totals[pi] / 1e3
                );
            }
        }
    }
}
