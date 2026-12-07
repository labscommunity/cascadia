//! Quantized (INT4 group-32) and BF16 linear projections with runtime-dispatched
//! AVX-512 / AVX2+FMA / scalar GEMV and multi-token tiled GEMM.
//!
//! Why this exists for Qwen4-35B-A3B:
//! - In BF16, `lm_head` (`248,320 x 2048` = `1,017 MB`) and the 40 attention +
//!   shared-expert shells (`~3,053 MB`) dominate per-token DRAM reads (`~4.07 GB`
//!   vs `~560 MB` for the 8 active `int4_bin` routed experts).
//! - One-shot load-time INT4 group-32 quantization cuts `lm_head` + shell bytes
//!   by **3.55x** (`4.07 GB -> 1.15 GB`), dropping total per-token reads from
//!   `~4.63 GB` to `~1.71 GB` and saving `~2.86 GiB` of resident RAM.
//! - Multi-token tiled GEMM (`forward_batch`) dequantizes each weight group once
//!   across up to 8 tokens (AVX-512) or 4 tokens (AVX2) in SIMD registers with
//!   zero spills, cutting prefill weight traffic while staying **bit-exact**
//!   with `forward_vec`.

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
            } => {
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

#[derive(Clone, Copy, Debug)]
enum Int4Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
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
                if is_x86_feature_detected!("avx512vnni") {
                    return Int4Isa::Avx512Vnni;
                }
                return Int4Isa::Avx512;
            }
            return Int4Isa::Avx2;
        }
    }
    Int4Isa::Scalar
}

/// Whether to use per-32-group dynamic INT8 activation quantization (`u4 x s8`
/// via AVX-512-VNNI `vpdpbusd` or AVX2 `vpmaddubsw + vpmaddwd`) on x86_64.
/// Default: enabled (`CASCADIA_QWEN4_Q8_ACT=0` reverts to `u4 x f32`).
#[cfg(target_arch = "x86_64")]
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

/// Per-32-group quantized activations for `B` tokens, packed in even/odd half-group
/// order (`[x0,x2,...,x30, x1,x3,...,x31]`) so INT4 nibble unpack needs zero shuffles.
#[cfg(target_arch = "x86_64")]
struct Q8Tile {
    qx: Vec<i8>,
    sx: Vec<f32>,
    bias_scaled: Vec<f32>, // 8.0 * sum(qx_group) * sx
    ng: usize,
}

#[cfg(target_arch = "x86_64")]
impl Q8Tile {
    fn quantize(x_tile: &[f32], in_dim: usize, b: usize) -> Self {
        let ng = in_dim / INT4_GROUP_SIZE;
        let mut qx = vec![0i8; b * in_dim];
        let mut sx = vec![0.0f32; b * ng];
        let mut bias_scaled = vec![0.0f32; b * ng];
        for k in 0..b {
            let xk = &x_tile[k * in_dim..(k + 1) * in_dim];
            let qk = &mut qx[k * in_dim..(k + 1) * in_dim];
            let sk = &mut sx[k * ng..(k + 1) * ng];
            let bk = &mut bias_scaled[k * ng..(k + 1) * ng];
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
                // Pack 16 even cols then 16 odd cols so low/high nibbles align directly.
                for i in 0..16 {
                    let qe = (xk[base + 2 * i] * inv_s).round().clamp(-127.0, 127.0) as i8;
                    let qo = (xk[base + 2 * i + 1] * inv_s).round().clamp(-127.0, 127.0) as i8;
                    qk[base + i] = qe;
                    qk[base + 16 + i] = qo;
                    sum_q += (qe as i32) + (qo as i32);
                }
                sk[g] = s;
                bk[g] = (8 * sum_q) as f32 * s;
            }
        }
        Self {
            qx,
            sx,
            bias_scaled,
            ng,
        }
    }
}

/// One single-token activation vector prepared for INT4 group-32 rows, exactly
/// as `int4_gemv_raw` prepares it: the runtime ISA, plus the per-32-group Q8
/// quantization of `x` when the `u4 x s8` path is active (x86_64 SIMD with
/// `CASCADIA_QWEN4_Q8_ACT` on). Every row computed through [`Int4Act::row`] is
/// bit-identical to the matching `int4_gemv_raw` output row, because
/// `int4_gemv_raw` itself computes each row through it.
pub(crate) struct Int4Act<'a> {
    isa: Int4Isa,
    x: &'a [f32],
    in_dim: usize,
    #[cfg(target_arch = "x86_64")]
    q8: Option<Q8Tile>,
}

impl<'a> Int4Act<'a> {
    pub(crate) fn prepare(x: &'a [f32], in_dim: usize) -> Self {
        assert!(
            in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
            "Int4Act: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
        );
        assert_eq!(x.len(), in_dim);
        let isa = detect_int4_isa();
        #[cfg(target_arch = "x86_64")]
        let q8 = if !matches!(isa, Int4Isa::Scalar) && use_q8_activations() {
            Some(Q8Tile::quantize(x, in_dim, 1))
        } else {
            None
        };
        Self {
            isa,
            x,
            in_dim,
            #[cfg(target_arch = "x86_64")]
            q8,
        }
    }

    /// Rows per rayon task `int4_gemv_raw` uses for this activation (32 on the
    /// `u4 x s8` path, 16 otherwise).
    fn gemv_chunk(&self) -> usize {
        #[cfg(target_arch = "x86_64")]
        if self.q8.is_some() {
            return 32;
        }
        16
    }

    /// One output row: `dot(W[r], x)` over a packed row (`in_dim / 2` bytes) and
    /// its bf16-LE scale row (`in_dim / 32 * 2` bytes), bf16-rounded if asked.
    #[inline]
    pub(crate) fn row(&self, p_row: &[u8], s_row: &[u8], round_bf16: bool) -> f32 {
        let mut v = [0.0f32; 1];
        #[cfg(target_arch = "x86_64")]
        if let Some(q8) = &self.q8 {
            int4_q8_dot_tile_with_isa(self.isa, p_row, s_row, q8, self.in_dim, 1, &mut v);
            return if round_bf16 { to_bf16(v[0]) } else { v[0] };
        }
        int4_dot_tile_with_isa(self.isa, p_row, s_row, self.x, self.in_dim, 1, &mut v);
        if round_bf16 {
            to_bf16(v[0])
        } else {
            v[0]
        }
    }
}

/// Raw INT4 group-32 GEMV (`y[r] = dot(W[r], x)`). Uses AVX-512-VNNI / AVX2
/// `u4 x s8` (default on x86_64), AVX-512 / AVX2 `u4 x f32`, or scalar.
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
        for (off, slot) in out.iter_mut().enumerate() {
            let r = r0 + off;
            let p_row = &packed[r * ps..(r + 1) * ps];
            let s_row = &scales[r * ss..(r + 1) * ss];
            *slot = act.row(p_row, s_row, round_bf16);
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

    let isa = detect_int4_isa();
    #[cfg(target_arch = "x86_64")]
    if !matches!(isa, Int4Isa::Scalar) && use_q8_activations() {
        // Each token needs only 1 YMM vector accumulator in the u4 x s8 kernel,
        // enabling 8-token tiles on both AVX-512 and AVX2 (only tiny scalar
        // bias_acc spills on 16-reg AVX2).
        let mut t0 = 0;
        while t0 < rows {
            let b = (rows - t0).min(MAX_TILE_AVX512);
            let x_tile = &xs[t0 * in_dim..(t0 + b) * in_dim];
            let q8 = Q8Tile::quantize(x_tile, in_dim, b);
            let mut tile_t = vec![0.0f32; out_dim * b];
            const ROW_CHUNK: usize = 32;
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
                        int4_q8_dot_tile_with_isa(isa, p_row, s_row, &q8, in_dim, b, &mut acc[..b]);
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
        return;
    }

    let max_tile = match isa {
        #[cfg(target_arch = "x86_64")]
        Int4Isa::Avx512Vnni | Int4Isa::Avx512 => MAX_TILE_AVX512,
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

/// Raw BF16 multi-token tiled GEMM, bit-exact with `dot_bf16w`.
fn bf16_gemm_raw(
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
                                1 => {
                                    bf16_dot_tile_avx2_k::<1>(w_row, x_tile, in_dim, &mut acc[..1])
                                }
                                2 => {
                                    bf16_dot_tile_avx2_k::<2>(w_row, x_tile, in_dim, &mut acc[..2])
                                }
                                3 => {
                                    bf16_dot_tile_avx2_k::<3>(w_row, x_tile, in_dim, &mut acc[..3])
                                }
                                4 => {
                                    bf16_dot_tile_avx2_k::<4>(w_row, x_tile, in_dim, &mut acc[..4])
                                }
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

#[cfg(target_arch = "x86_64")]
#[inline]
fn int4_q8_dot_tile_with_isa(
    isa: Int4Isa,
    p_row: &[u8],
    s_row: &[u8],
    q8: &Q8Tile,
    in_dim: usize,
    b: usize,
    out: &mut [f32],
) {
    match isa {
        Int4Isa::Avx512Vnni => unsafe {
            // SAFETY: AVX-512F/BW/VL/VNNI verified by `detect_int4_isa`; slice bounds validated by caller.
            match b {
                1 => int4_q8_dot_tile_avx512vnni_k::<1>(p_row, s_row, q8, in_dim, out),
                2 => int4_q8_dot_tile_avx512vnni_k::<2>(p_row, s_row, q8, in_dim, out),
                3 => int4_q8_dot_tile_avx512vnni_k::<3>(p_row, s_row, q8, in_dim, out),
                4 => int4_q8_dot_tile_avx512vnni_k::<4>(p_row, s_row, q8, in_dim, out),
                5 => int4_q8_dot_tile_avx512vnni_k::<5>(p_row, s_row, q8, in_dim, out),
                6 => int4_q8_dot_tile_avx512vnni_k::<6>(p_row, s_row, q8, in_dim, out),
                7 => int4_q8_dot_tile_avx512vnni_k::<7>(p_row, s_row, q8, in_dim, out),
                8 => int4_q8_dot_tile_avx512vnni_k::<8>(p_row, s_row, q8, in_dim, out),
                _ => unreachable!(),
            }
        },
        Int4Isa::Avx512 | Int4Isa::Avx2 => unsafe {
            // SAFETY: AVX2+FMA verified by `detect_int4_isa`; slice bounds validated by caller.
            match b {
                1 => int4_q8_dot_tile_avx2_k::<1>(p_row, s_row, q8, in_dim, out),
                2 => int4_q8_dot_tile_avx2_k::<2>(p_row, s_row, q8, in_dim, out),
                3 => int4_q8_dot_tile_avx2_k::<3>(p_row, s_row, q8, in_dim, out),
                4 => int4_q8_dot_tile_avx2_k::<4>(p_row, s_row, q8, in_dim, out),
                5 => int4_q8_dot_tile_avx2_k::<5>(p_row, s_row, q8, in_dim, out),
                6 => int4_q8_dot_tile_avx2_k::<6>(p_row, s_row, q8, in_dim, out),
                7 => int4_q8_dot_tile_avx2_k::<7>(p_row, s_row, q8, in_dim, out),
                8 => int4_q8_dot_tile_avx2_k::<8>(p_row, s_row, q8, in_dim, out),
                _ => unreachable!(),
            }
        },
        Int4Isa::Scalar => unreachable!("Q8 path only dispatched on x86_64 SIMD"),
    }
}

/// AVX-512-VNNI `u4 x s8` tiled dot product (256-bit `_mm256_dpbusd_epi32` —
/// avoids Zen 4 512-bit double-pumping and cross-lane insert stalls),
/// zero nibble-shuffle unpack (matches `Q8Tile`'s even/odd split layout),
/// zero inner horizontal sums, 1 YMM accumulator per token (B=1..=8 in registers).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn int4_q8_dot_tile_avx512vnni_k<const B: usize>(
    p_row: &[u8],
    s_row: &[u8],
    q8: &Q8Tile,
    in_dim: usize,
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let ng = q8.ng;
    let lo_mask = _mm_set1_epi8(0x0F);
    let zero_i = _mm256_setzero_si256();
    let mut acc = [_mm256_setzero_ps(); B];
    let mut bias_acc = [0.0f32; B];
    let qxp = q8.qx.as_ptr();
    let sxp = q8.sx.as_ptr();
    let bsp = q8.bias_scaled.as_ptr();
    for g in 0..ng {
        let sw = half::bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
        let pk = _mm_loadu_si128(p_row.as_ptr().add(g * 16) as *const __m128i);
        let lo = _mm_and_si128(pk, lo_mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(pk), lo_mask);
        let u32v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
        let base = g * INT4_GROUP_SIZE;
        for k in 0..B {
            let qx = _mm256_loadu_si256(qxp.add(k * in_dim + base) as *const __m256i);
            let p32 = _mm256_dpbusd_epi32(zero_i, u32v, qx);
            let sv = _mm256_set1_ps(sw * *sxp.add(k * ng + g));
            acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), sv, acc[k]);
            bias_acc[k] = sw.mul_add(*bsp.add(k * ng + g), bias_acc[k]);
        }
    }
    for k in 0..B {
        let s128 = _mm_add_ps(
            _mm256_castps256_ps128(acc[k]),
            _mm256_extractf128_ps::<1>(acc[k]),
        );
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        out[k] = _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) - bias_acc[k];
    }
}

/// AVX2+FMA `u4 x s8` tiled dot product (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`):
/// runs on every AVX2 CPU (Intel Core Ultra Arrow Lake/Meteor Lake, AMD Ryzen Zen 2/3/4/5)
/// with zero nibble-shuffle unpack, zero inner horizontal sums, and 1 YMM accumulator per token.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn int4_q8_dot_tile_avx2_k<const B: usize>(
    p_row: &[u8],
    s_row: &[u8],
    q8: &Q8Tile,
    in_dim: usize,
    out: &mut [f32],
) {
    use core::arch::x86_64::*;
    let ng = q8.ng;
    let lo_mask = _mm_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = [_mm256_setzero_ps(); B];
    let mut bias_acc = [0.0f32; B];
    let qxp = q8.qx.as_ptr();
    let sxp = q8.sx.as_ptr();
    let bsp = q8.bias_scaled.as_ptr();
    for g in 0..ng {
        let sw = half::bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
        let pk = _mm_loadu_si128(p_row.as_ptr().add(g * 16) as *const __m128i);
        let lo = _mm_and_si128(pk, lo_mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(pk), lo_mask);
        let u32v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
        let base = g * INT4_GROUP_SIZE;
        for k in 0..B {
            let qx = _mm256_loadu_si256(qxp.add(k * in_dim + base) as *const __m256i);
            let p16 = _mm256_maddubs_epi16(u32v, qx);
            let p32 = _mm256_madd_epi16(p16, ones16);
            let sv = _mm256_set1_ps(sw * *sxp.add(k * ng + g));
            acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), sv, acc[k]);
            bias_acc[k] = sw.mul_add(*bsp.add(k * ng + g), bias_acc[k]);
        }
    }
    for k in 0..B {
        let s128 = _mm_add_ps(
            _mm256_castps256_ps128(acc[k]),
            _mm256_extractf128_ps::<1>(acc[k]),
        );
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        out[k] = _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) - bias_acc[k];
    }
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
        Int4Isa::Avx512Vnni | Int4Isa::Avx512 => unsafe {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// `int4_gemv_raw` before the `Int4Act` refactor, verbatim, as the
    /// reference the refactored version must match bit for bit.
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
        #[cfg(target_arch = "x86_64")]
        if !matches!(isa, Int4Isa::Scalar) && use_q8_activations() {
            let q8 = Q8Tile::quantize(x, in_dim, 1);
            for (r, slot) in y.iter_mut().enumerate() {
                let mut v = [0.0f32; 1];
                int4_q8_dot_tile_with_isa(
                    isa,
                    &packed[r * ps..(r + 1) * ps],
                    &scales[r * ss..(r + 1) * ss],
                    &q8,
                    in_dim,
                    1,
                    &mut v,
                );
                *slot = if round_bf16 { to_bf16(v[0]) } else { v[0] };
            }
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

        // 5. Direct Q8Tile SIMD vs scalar u4 x s8 reference parity across mixed signs
        #[cfg(target_arch = "x86_64")]
        if let QLinearInner::Int4 { packed, scales, .. } = &q_int4.0 {
            let isa = detect_int4_isa();
            if !matches!(isa, Int4Isa::Scalar) {
                let b = 5usize;
                let q8 = Q8Tile::quantize(&xs[..b * in_dim], in_dim, b);
                let ps = in_dim / 2;
                let ss = (in_dim / INT4_GROUP_SIZE) * 2;
                for o in 0..out_dim {
                    let p_row = &packed[o * ps..(o + 1) * ps];
                    let s_row = &scales[o * ss..(o + 1) * ss];
                    let mut got = [0.0f32; 5];
                    int4_q8_dot_tile_with_isa(isa, p_row, s_row, &q8, in_dim, b, &mut got);
                    for k in 0..b {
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
                            (got[k] - ref_sum).abs() < 1e-4,
                            "Q8 SIMD vs scalar u4*s8 mismatch row={o} k={k}: got={} ref={ref_sum}",
                            got[k]
                        );
                    }
                }
            }
        }
    }

    // `use_q8_activations` exists only on x86_64.
    #[cfg(target_arch = "x86_64")]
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
}
