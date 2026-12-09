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
/// Rows of one token the `u4 x s8` decode kernel computes per pass
/// ([`Int4Act::rows`]): enough independent FMA chains to hide the FMA latency
/// while every accumulator stays in a YMM register on 16-register AVX2.
const INT4_DECODE_ROWS: usize = 4;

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

#[derive(Clone, Copy, Debug)]
enum Int4Isa {
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
    #[cfg(target_arch = "x86_64")]
    Avx512,
    /// AVX2 + FMA + AVX-VNNI (VEX `vpdpbusd`) without AVX-512: Alder Lake and
    /// later client cores (Meteor / Lunar / Arrow Lake). Same results as `Avx2`.
    #[cfg(target_arch = "x86_64")]
    AvxVnni,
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
            if is_x86_feature_detected!("avxvnni") {
                return Int4Isa::AvxVnni;
            }
            return Int4Isa::Avx2;
        }
    }
    Int4Isa::Scalar
}

/// The detected int4 kernel ISA's name, for benchmark output.
#[cfg(test)]
pub(crate) fn int4_isa_name() -> String {
    format!("{:?}", detect_int4_isa())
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
    /// `sx` group-major, `[g][k]` padded to 8 tokens (pad lanes 0.0): one
    /// 8-lane load gives group `g`'s scale for every token of the tile.
    sx_gk: Vec<f32>,
    /// `bias_scaled` group-major, `[g][k]` padded to 8 tokens (pad lanes 0.0).
    bias_gk: Vec<f32>,
    ng: usize,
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
/// `qk` (`in_dim` int8, even/odd packed per group), `sk` (`ng` scales) and
/// `bk` (`ng` values of `8 * sum(qk_group) * s`). The single definition both
/// [`Q8Tile::quantize`] and [`Q8Rows::quantize`] use, so a row's bytes and
/// floats are the same whichever of them quantized it.
fn q8_quantize_row(xk: &[f32], qk: &mut [i8], sk: &mut [f32], bk: &mut [f32]) {
    let ng = sk.len();
    debug_assert_eq!(xk.len(), ng * INT4_GROUP_SIZE);
    debug_assert_eq!(qk.len(), ng * INT4_GROUP_SIZE);
    debug_assert_eq!(bk.len(), ng);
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
            let qe = q8_round(xk[base + 2 * i] * inv_s);
            let qo = q8_round(xk[base + 2 * i + 1] * inv_s);
            qk[base + i] = qe;
            qk[base + 16 + i] = qo;
            sum_q += (qe as i32) + (qo as i32);
        }
        sk[g] = s;
        bk[g] = (8 * sum_q) as f32 * s;
    }
}

/// Token lanes of `Q8Tile`'s group-major `sx_gk` / `bias_gk` (one YMM).
#[cfg(target_arch = "x86_64")]
const Q8_GK_LANES: usize = 8;

#[cfg(target_arch = "x86_64")]
impl Q8Tile {
    fn quantize(x_tile: &[f32], in_dim: usize, b: usize) -> Self {
        let ng = in_dim / INT4_GROUP_SIZE;
        let mut qx = vec![0i8; b * in_dim];
        let mut sx = vec![0.0f32; b * ng];
        let mut bias_scaled = vec![0.0f32; b * ng];
        for k in 0..b {
            q8_quantize_row(
                &x_tile[k * in_dim..(k + 1) * in_dim],
                &mut qx[k * in_dim..(k + 1) * in_dim],
                &mut sx[k * ng..(k + 1) * ng],
                &mut bias_scaled[k * ng..(k + 1) * ng],
            );
        }
        Self::from_parts(qx, sx, bias_scaled, ng, b)
    }

    /// A tile from token-major `qx` (`b * in_dim`), `sx` and `bias_scaled`
    /// (`b * ng` each), as [`Q8Tile::quantize`] lays them out.
    /// Also builds the group-major copies the tile kernel reads; a tile of
    /// more than 8 tokens (never given to the kernel, which asserts their
    /// length) gets empty ones.
    fn from_parts(qx: Vec<i8>, sx: Vec<f32>, bias_scaled: Vec<f32>, ng: usize, b: usize) -> Self {
        debug_assert_eq!(sx.len(), b * ng);
        debug_assert_eq!(bias_scaled.len(), b * ng);
        let gk_len = if b <= Q8_GK_LANES {
            ng * Q8_GK_LANES
        } else {
            0
        };
        let mut sx_gk = vec![0.0f32; gk_len];
        let mut bias_gk = vec![0.0f32; gk_len];
        if gk_len > 0 {
            for k in 0..b {
                for g in 0..ng {
                    sx_gk[g * Q8_GK_LANES + k] = sx[k * ng + g];
                    bias_gk[g * Q8_GK_LANES + k] = bias_scaled[k * ng + g];
                }
            }
        }
        Self {
            qx,
            sx,
            bias_scaled,
            sx_gk,
            bias_gk,
            ng,
        }
    }
}

/// Per-token Q8 quantization of `rows` activation rows, each row exactly as
/// [`Q8Tile::quantize`] quantizes it (same per-row function), so any tile of
/// rows gathered from here equals `Q8Tile::quantize` of the gathered f32 rows
/// byte for byte. Lets a batched prefill quantize each token once per layer
/// instead of once per (expert, projection) it visits. Layout: row `t` owns
/// `qx[t * in_dim..]`, `sx[t * ng..]` and `bias_scaled[t * ng..]`.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) struct Q8Rows {
    qx: Vec<i8>,
    sx: Vec<f32>,
    bias_scaled: Vec<f32>,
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
        let mut bias_scaled = vec![0.0f32; rows * ng];
        if rows > 0 {
            qx.par_chunks_mut(in_dim)
                .zip(sx.par_chunks_mut(ng))
                .zip(bias_scaled.par_chunks_mut(ng))
                .zip(xs.par_chunks(in_dim))
                .for_each(|(((qk, sk), bk), xk)| q8_quantize_row(xk, qk, sk, bk));
        }
        Self {
            qx,
            sx,
            bias_scaled,
            in_dim,
            ng,
            rows,
        }
    }

    /// The tile of rows `idx` (in that order), equal to `Q8Tile::quantize`
    /// over those f32 rows copied into one contiguous tile.
    #[cfg(target_arch = "x86_64")]
    fn gather(&self, idx: &[usize]) -> Q8Tile {
        let (in_dim, ng, b) = (self.in_dim, self.ng, idx.len());
        let mut qx = vec![0i8; b * in_dim];
        let mut sx = vec![0.0f32; b * ng];
        let mut bias_scaled = vec![0.0f32; b * ng];
        for (k, &t) in idx.iter().enumerate() {
            qx[k * in_dim..(k + 1) * in_dim]
                .copy_from_slice(&self.qx[t * in_dim..(t + 1) * in_dim]);
            sx[k * ng..(k + 1) * ng].copy_from_slice(&self.sx[t * ng..(t + 1) * ng]);
            bias_scaled[k * ng..(k + 1) * ng]
                .copy_from_slice(&self.bias_scaled[t * ng..(t + 1) * ng]);
        }
        Q8Tile::from_parts(qx, sx, bias_scaled, ng, b)
    }
}

/// Whether `int4_gemm_raw` (for 2+ rows) takes the `u4 x s8` path on this
/// host: x86_64 with a SIMD ISA and `CASCADIA_QWEN4_Q8_ACT` on. Only then may
/// a caller use [`int4_gemm_raw_q8rows`] in its place.
pub(crate) fn q8_path_active() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !matches!(detect_int4_isa(), Int4Isa::Scalar) && use_q8_activations()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// One single-token activation vector prepared for INT4 group-32 rows, exactly
/// as `int4_gemv_raw` prepares it: the runtime ISA, plus the per-32-group Q8
/// quantization of `x` when the `u4 x s8` path is active (x86_64 SIMD with
/// `CASCADIA_QWEN4_Q8_ACT` on). Every row computed through [`Int4Act::row`] or
/// [`Int4Act::rows`] is bit-identical to the matching `int4_gemv_raw` output
/// row, because `int4_gemv_raw` itself computes its rows through `rows`, and
/// `rows` equals `row` on every row (same per-row operations and order).
pub(crate) struct Int4Act<'a> {
    isa: Int4Isa,
    x: &'a [f32],
    in_dim: usize,
    #[cfg(target_arch = "x86_64")]
    q8: Option<Q8Tile>,
}

impl<'a> Int4Act<'a> {
    pub(crate) fn prepare(x: &'a [f32], in_dim: usize) -> Self {
        let isa = detect_int4_isa();
        #[cfg(target_arch = "x86_64")]
        let use_q8 = !matches!(isa, Int4Isa::Scalar) && use_q8_activations();
        #[cfg(not(target_arch = "x86_64"))]
        let use_q8 = false;
        Self::with_isa(x, in_dim, isa, use_q8)
    }

    /// [`Int4Act::prepare`] with the ISA and the `u4 x s8` choice given instead
    /// of detected (tests and benchmarks compare ISAs on one host). `isa` must
    /// be supported by the CPU; `use_q8` is ignored off x86_64 and with `Scalar`.
    fn with_isa(x: &'a [f32], in_dim: usize, isa: Int4Isa, use_q8: bool) -> Self {
        assert!(
            in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE),
            "Int4Act: in_dim={in_dim} must be > 0 and multiple of {INT4_GROUP_SIZE}"
        );
        assert_eq!(x.len(), in_dim);
        #[cfg(target_arch = "x86_64")]
        let q8 = if !matches!(isa, Int4Isa::Scalar) && use_q8 {
            Some(Q8Tile::quantize(x, in_dim, 1))
        } else {
            None
        };
        #[cfg(not(target_arch = "x86_64"))]
        let _ = use_q8;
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

    /// `out.len()` consecutive output rows: `p_rows` / `s_rows` hold exactly
    /// that many packed / scale rows back to back. Bit-identical to calling
    /// [`Int4Act::row`] on each row; on the `u4 x s8` path it runs
    /// [`INT4_DECODE_ROWS`] rows per kernel pass (shared activation loads,
    /// independent FMA chains), the rest of the rows and every other path go
    /// through `row`.
    #[inline]
    pub(crate) fn rows(&self, p_rows: &[u8], s_rows: &[u8], round_bf16: bool, out: &mut [f32]) {
        self.rows_with::<INT4_DECODE_ROWS, true>(p_rows, s_rows, round_bf16, out);
    }

    /// [`Int4Act::rows`] with the rows per pass (`R`) and the scale decode
    /// (`VEC_SCALES`) chosen by the caller, for tests and benchmarks.
    #[inline]
    fn rows_with<const R: usize, const VEC_SCALES: bool>(
        &self,
        p_rows: &[u8],
        s_rows: &[u8],
        round_bf16: bool,
        out: &mut [f32],
    ) {
        let n = out.len();
        let ps = self.in_dim / 2;
        let ss = (self.in_dim / INT4_GROUP_SIZE) * 2;
        assert_eq!(p_rows.len(), n * ps, "Int4Act::rows: packed length");
        assert_eq!(s_rows.len(), n * ss, "Int4Act::rows: scales length");
        #[allow(unused_mut)]
        let mut done = 0;
        #[cfg(target_arch = "x86_64")]
        if let Some(q8) = &self.q8 {
            while done + R <= n {
                let dst = &mut out[done..done + R];
                int4_q8_rows_with_isa::<R, VEC_SCALES>(
                    self.isa,
                    &p_rows[done * ps..(done + R) * ps],
                    &s_rows[done * ss..(done + R) * ss],
                    q8,
                    self.in_dim,
                    dst,
                );
                if round_bf16 {
                    for v in dst.iter_mut() {
                        *v = to_bf16(*v);
                    }
                }
                done += R;
            }
        }
        for (i, slot) in out.iter_mut().enumerate().skip(done) {
            *slot = self.row(
                &p_rows[i * ps..(i + 1) * ps],
                &s_rows[i * ss..(i + 1) * ss],
                round_bf16,
            );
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
        let r1 = r0 + out.len();
        act.rows(
            &packed[r0 * ps..r1 * ps],
            &scales[r0 * ss..r1 * ss],
            round_bf16,
            out,
        );
    });
}

/// Token tiles `(t0, b)` of up to `max_tile` tokens each, from `t0 = 0`: the
/// same tile boundaries the batched kernels have always used, so every tile
/// kernel call sees the same tile composition and `b`.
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
/// Scratch: `out_dim * rows` f32 (the size of `ys`), laid out per row chunk as
/// `[token][row in chunk]`, then copied into `ys` with one contiguous copy per
/// (token, chunk).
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
    debug_assert_eq!(ys.len(), rows * out_dim);
    if out_dim == 0 || rows == 0 {
        return;
    }
    let mut scratch = vec![0.0f32; out_dim * rows];
    scratch
        .par_chunks_mut(row_chunk * rows)
        .enumerate()
        .for_each(|(ci, dst)| {
            let r0 = ci * row_chunk;
            let n_here = dst.len() / rows;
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

/// Token tiles (of 8) from which `int4_gemm_raw`'s `u4 x s8` path on AVX2 /
/// AVX-VNNI runs [`int4_q8_gemm_unpack_reuse`] (8 tiles = 57+ rows). Measured
/// on Lunar Lake (AVX-VNNI, one pinned core, whole call): a 2048x2048
/// projection at 547 rows (69 tiles) took 253 ms instead of 280 (1.107x);
/// the expert shapes 512x2048 / 2048x512 at 8, 17 and 33 rows (1 to 5 tiles)
/// were 0.963x to 1.018x, so short batches keep [`gemm_weights_outer`].
#[cfg(target_arch = "x86_64")]
const UNPACK_REUSE_MIN_TILES: usize = 8;

/// Bytes of one unpacked int4 group: the tile kernel's `u32v`, the 16 low
/// nibbles then the 16 high nibbles, one per byte.
#[cfg(target_arch = "x86_64")]
const UNPACKED_GROUP_BYTES: usize = 32;

/// `int4_gemm_raw`'s `u4 x s8` weights-outer pass (AVX2 / AVX-VNNI only),
/// with each weight row unpacked once per call instead of once per token
/// tile. It is [`gemm_weights_outer`] with row_chunk 32 and
/// [`int4_q8_dot_tile_with_isa`] as the kernel, step for step (same chunks,
/// scratch layout, bf16 rounding, stores and copy-out), except that each
/// chunk first unpacks its rows' nibbles and bf16 scales into a buffer reused
/// per rayon job, and the tiles then run [`int4_q8_dot_tile_unpacked_with_isa`],
/// which does the tile kernel's float ops in the same order: the output is
/// bit-identical.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn int4_q8_gemm_unpack_reuse(
    isa: Int4Isa,
    packed: &[u8],
    scales: &[u8],
    out_dim: usize,
    in_dim: usize,
    rows: usize,
    tiles: &[(usize, usize)],
    q8s: &[Q8Tile],
    ys: &mut [f32],
    round_bf16: bool,
) {
    /// Output rows per parallel chunk, as `int4_gemm_raw`'s `gemm_weights_outer` call.
    const ROW_CHUNK: usize = 32;
    assert!(
        matches!(isa, Int4Isa::Avx2 | Int4Isa::AvxVnni),
        "int4_q8_gemm_unpack_reuse: {isa:?} has no unpacked tile kernel"
    );
    debug_assert_eq!(ys.len(), rows * out_dim);
    if out_dim == 0 || rows == 0 {
        return;
    }
    let ng = in_dim / INT4_GROUP_SIZE;
    let ps = in_dim / 2;
    let ss = ng * 2;
    let ub = ng * UNPACKED_GROUP_BYTES;
    let mut scratch = vec![0.0f32; out_dim * rows];
    scratch
        .par_chunks_mut(ROW_CHUNK * rows)
        .enumerate()
        .for_each_init(
            || (Vec::<u8>::new(), Vec::<f32>::new()),
            |(u_buf, sw_buf), (ci, dst)| {
                let r0 = ci * ROW_CHUNK;
                let n_here = dst.len() / rows;
                u_buf.resize(n_here * ub, 0);
                sw_buf.resize(n_here * ng, 0.0);
                for off in 0..n_here {
                    let r = r0 + off;
                    // SAFETY: AVX2 is part of both ISAs allowed above, which
                    // the caller verified on this CPU; `int4_unpack_row_avx2`
                    // asserts its slice bounds.
                    unsafe {
                        int4_unpack_row_avx2(
                            &packed[r * ps..(r + 1) * ps],
                            &scales[r * ss..(r + 1) * ss],
                            ng,
                            &mut u_buf[off * ub..(off + 1) * ub],
                            &mut sw_buf[off * ng..(off + 1) * ng],
                        );
                    }
                }
                let mut acc = [0.0f32; MAX_TILE_AVX512];
                for (ti, &(t0, b)) in tiles.iter().enumerate() {
                    for off in 0..n_here {
                        int4_q8_dot_tile_unpacked_with_isa(
                            isa,
                            &u_buf[off * ub..(off + 1) * ub],
                            &sw_buf[off * ng..(off + 1) * ng],
                            &q8s[ti],
                            in_dim,
                            b,
                            &mut acc[..b],
                        );
                        for k in 0..b {
                            dst[(t0 + k) * n_here + off] =
                                if round_bf16 { to_bf16(acc[k]) } else { acc[k] };
                        }
                    }
                }
            },
        );
    let n_chunks = out_dim.div_ceil(ROW_CHUNK);
    ys.par_chunks_mut(out_dim)
        .enumerate()
        .for_each(|(t, y_row)| {
            for ci in 0..n_chunks {
                let r0 = ci * ROW_CHUNK;
                let n_here = ROW_CHUNK.min(out_dim - r0);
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

    let isa = detect_int4_isa();
    #[cfg(target_arch = "x86_64")]
    if !matches!(isa, Int4Isa::Scalar) && use_q8_activations() {
        // Each token needs only 1 YMM vector accumulator in the u4 x s8 kernel,
        // enabling 8-token tiles on both AVX-512 and AVX2 (only tiny scalar
        // bias_acc spills on 16-reg AVX2). Every tile is quantized up front,
        // exactly as it was quantized per tile before.
        let tiles = token_tiles(rows, MAX_TILE_AVX512);
        let q8s: Vec<Q8Tile> = tiles
            .par_iter()
            .map(|&(t0, b)| Q8Tile::quantize(&xs[t0 * in_dim..(t0 + b) * in_dim], in_dim, b))
            .collect();
        if tiles.len() >= UNPACK_REUSE_MIN_TILES && matches!(isa, Int4Isa::Avx2 | Int4Isa::AvxVnni)
        {
            int4_q8_gemm_unpack_reuse(
                isa, packed, scales, out_dim, in_dim, rows, &tiles, &q8s, ys, round_bf16,
            );
            return;
        }
        gemm_weights_outer(out_dim, rows, &tiles, 32, ys, round_bf16, |r, ti, acc| {
            let p_row = &packed[r * ps..(r + 1) * ps];
            let s_row = &scales[r * ss..(r + 1) * ss];
            int4_q8_dot_tile_with_isa(isa, p_row, s_row, &q8s[ti], in_dim, acc.len(), acc);
        });
        return;
    }

    let max_tile = match isa {
        #[cfg(target_arch = "x86_64")]
        Int4Isa::Avx512Vnni | Int4Isa::Avx512 => MAX_TILE_AVX512,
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
/// `int4_gemm_raw` on those f32 rows gathered into one contiguous `xs`: the
/// same 8-token tiles from `t0 = 0` over `row_idx`, each tile's `Q8Tile` equal
/// to `Q8Tile::quantize` of the gathered rows (see [`Q8Rows`]), and the same
/// weights-outer loop and tile kernel. With one row it runs the `B = 1` tile
/// kernel where `int4_gemm_raw` runs `int4_gemv_raw`'s multi-row kernel; the
/// two are bit-identical per row (`multi_row_kernel_matches_single_row_bitwise`).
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
    #[cfg(target_arch = "x86_64")]
    {
        let isa = detect_int4_isa();
        let tiles = token_tiles(rows, MAX_TILE_AVX512);
        let q8s: Vec<Q8Tile> = tiles
            .par_iter()
            .map(|&(t0, b)| q8.gather(&row_idx[t0..t0 + b]))
            .collect();
        gemm_weights_outer(out_dim, rows, &tiles, 32, ys, round_bf16, |r, ti, acc| {
            let p_row = &packed[r * ps..(r + 1) * ps];
            let s_row = &scales[r * ss..(r + 1) * ss];
            int4_q8_dot_tile_with_isa(isa, p_row, s_row, &q8s[ti], in_dim, acc.len(), acc);
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = round_bf16;
}

/// Raw BF16 multi-token tiled GEMM, bit-exact with `dot_bf16w`.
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
    let has_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let tiles = token_tiles(rows, MAX_TILE_AVX2);
    gemm_weights_outer(out_dim, rows, &tiles, 16, ys, round_bf16, |r, ti, acc| {
        let (t0, b) = tiles[ti];
        let x_tile = &xs[t0 * in_dim..(t0 + b) * in_dim];
        let w_row = &w[r * in_dim..(r + 1) * in_dim];
        #[cfg(target_arch = "x86_64")]
        if has_avx2 {
            // SAFETY: AVX2+FMA detected at runtime; lengths validated above.
            unsafe {
                match b {
                    1 => bf16_dot_tile_avx2_k::<1>(w_row, x_tile, in_dim, acc),
                    2 => bf16_dot_tile_avx2_k::<2>(w_row, x_tile, in_dim, acc),
                    3 => bf16_dot_tile_avx2_k::<3>(w_row, x_tile, in_dim, acc),
                    4 => bf16_dot_tile_avx2_k::<4>(w_row, x_tile, in_dim, acc),
                    _ => unreachable!(),
                }
            }
            return;
        }
        for k in 0..b {
            acc[k] = dot_bf16w(w_row, &x_tile[k * in_dim..(k + 1) * in_dim]);
        }
    });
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
    let ng = in_dim / INT4_GROUP_SIZE;
    assert!(
        (1..=MAX_TILE_AVX512).contains(&b)
            && q8.ng == ng
            && q8.qx.len() >= b * in_dim
            && q8.sx.len() >= b * ng
            && q8.bias_scaled.len() >= b * ng
            && q8.sx_gk.len() >= ng * Q8_GK_LANES
            && q8.bias_gk.len() >= ng * Q8_GK_LANES
            && p_row.len() >= in_dim / 2
            && s_row.len() >= ng * 2
            && out.len() >= b,
        "int4_q8_dot_tile: bad shapes (b={b}, in_dim={in_dim})"
    );
    match isa {
        Int4Isa::Avx512Vnni => unsafe {
            // SAFETY: AVX-512F/BW/VL/VNNI verified by `detect_int4_isa`; slice bounds asserted above.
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
        Int4Isa::AvxVnni => unsafe {
            // SAFETY: AVX2+FMA+AVX-VNNI verified by `detect_int4_isa`; slice bounds asserted above.
            match b {
                1 => int4_q8_dot_tile_avxvnni_k::<1>(p_row, s_row, q8, in_dim, out),
                2 => int4_q8_dot_tile_avxvnni_k::<2>(p_row, s_row, q8, in_dim, out),
                3 => int4_q8_dot_tile_avxvnni_k::<3>(p_row, s_row, q8, in_dim, out),
                4 => int4_q8_dot_tile_avxvnni_k::<4>(p_row, s_row, q8, in_dim, out),
                5 => int4_q8_dot_tile_avxvnni_k::<5>(p_row, s_row, q8, in_dim, out),
                6 => int4_q8_dot_tile_avxvnni_k::<6>(p_row, s_row, q8, in_dim, out),
                7 => int4_q8_dot_tile_avxvnni_k::<7>(p_row, s_row, q8, in_dim, out),
                8 => int4_q8_dot_tile_avxvnni_k::<8>(p_row, s_row, q8, in_dim, out),
                _ => unreachable!(),
            }
        },
        Int4Isa::Avx512 | Int4Isa::Avx2 => unsafe {
            // SAFETY: AVX2+FMA verified by `detect_int4_isa`; slice bounds asserted above.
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

/// `R` consecutive rows of one token (`B = 1`) through the `u4 x s8` path in
/// one pass: `p_rows` / `s_rows` hold at least `R` packed / scale rows back to
/// back, `out[..R]` gets one value per row (not bf16-rounded). Each row's value
/// is bit-identical to `int4_q8_dot_tile_with_isa(isa, .., 1, ..)` on that row:
/// see [`int4_q8_rows_avx2_k`]. `VEC_SCALES` decodes bf16 scales 8 groups at a
/// time (same f32 values as `half::bf16::to_f32`).
#[cfg(target_arch = "x86_64")]
#[inline]
fn int4_q8_rows_with_isa<const R: usize, const VEC_SCALES: bool>(
    isa: Int4Isa,
    p_rows: &[u8],
    s_rows: &[u8],
    q8: &Q8Tile,
    in_dim: usize,
    out: &mut [f32],
) {
    let ng = in_dim / INT4_GROUP_SIZE;
    assert!(
        R > 0
            && in_dim > 0
            && in_dim.is_multiple_of(INT4_GROUP_SIZE)
            && q8.ng == ng
            && q8.qx.len() >= in_dim
            && q8.sx.len() >= ng
            && q8.bias_scaled.len() >= ng
            && p_rows.len() >= R * (in_dim / 2)
            && s_rows.len() >= R * ng * 2
            && out.len() >= R,
        "int4_q8_rows: bad shapes (R={R}, in_dim={in_dim})"
    );
    match isa {
        Int4Isa::Avx512Vnni => unsafe {
            // SAFETY: AVX-512F/BW/VL/VNNI verified by `detect_int4_isa`; slice bounds asserted above.
            int4_q8_rows_avx512vnni_k::<R, VEC_SCALES>(p_rows, s_rows, q8, in_dim, out)
        },
        Int4Isa::AvxVnni => unsafe {
            // SAFETY: AVX2+FMA+AVX-VNNI verified by `detect_int4_isa`; slice bounds asserted above.
            int4_q8_rows_avxvnni_k::<R, VEC_SCALES>(p_rows, s_rows, q8, in_dim, out)
        },
        Int4Isa::Avx512 | Int4Isa::Avx2 => unsafe {
            // SAFETY: AVX2+FMA verified by `detect_int4_isa`; slice bounds asserted above.
            int4_q8_rows_avx2_k::<R, VEC_SCALES>(p_rows, s_rows, q8, in_dim, out)
        },
        Int4Isa::Scalar => unreachable!("Q8 path only dispatched on x86_64 SIMD"),
    }
}

/// `u4 x s8` group dot product, AVX2: `vpmaddubsw` then `vpmaddwd` with ones.
/// `u` holds nibbles (0..=15) and `q` int8 in -127..=127, so each `vpmaddubsw`
/// pair sum is at most `2 * 15 * 127` and never saturates: the i32 lanes are
/// the exact sums of 4 products.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn u4s8_dot_avx2(
    u: core::arch::x86_64::__m256i,
    q: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    _mm256_madd_epi16(_mm256_maddubs_epi16(u, q), _mm256_set1_epi16(1))
}

/// `u4 x s8` group dot product, AVX-VNNI (VEX `vpdpbusd`): the exact i32 sum of
/// 4 products per lane, the same values [`u4s8_dot_avx2`] gives because that
/// one never saturates.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,avxvnni")]
#[inline]
unsafe fn u4s8_dot_avxvnni(
    u: core::arch::x86_64::__m256i,
    q: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, q)
}

/// `u4 x s8` group dot product, AVX-512-VNNI (EVEX 256-bit `vpdpbusd`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn u4s8_dot_avx512vnni(
    u: core::arch::x86_64::__m256i,
    q: core::arch::x86_64::__m256i,
) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, q)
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

/// Generates, for one `u4 x s8` group dot product (`$dot`), the token-tiled
/// kernel (`$tile`, `B` tokens x 1 row) and the multi-row decode kernel
/// (`$rows`, 1 token x `R` rows).
///
/// Both compute every (row, token) pair with the same operations in the same
/// order: per group `g`, `sw = bf16 scale`, `p32 = $dot(nibbles, qx)`,
/// `acc = fma(cvt(p32), set1(sw * sx[g]), acc)` and
/// `bias = sw.mul_add(bias_scaled[g], bias)` on one accumulator pair per
/// (row, token), then the same horizontal sum minus `bias`. The multi-row
/// kernel only interleaves the `R` independent chains (so the FMAs overlap
/// instead of waiting on each other) and loads each group's `qx` once for all
/// `R` rows, so every row is bit-identical to the `B = 1` tile kernel. The
/// tile kernel takes the `B` products `sw * sx[k, g]` with one 8-lane multiply
/// and the `B` bias FMAs with one 8-lane FMA (lane k = token k, read from
/// `Q8Tile`'s group-major `sx_gk` / `bias_gk`): the same IEEE products and
/// fused multiply-adds, in the same per-token order over `g`.
macro_rules! int4_q8_kernels {
    (
        $(#[$tile_doc:meta])*
        tile: $tile:ident,
        $(#[$rows_doc:meta])*
        rows: $rows:ident,
        features: $feat:literal,
        dot: $dot:ident $(,)?
    ) => {
        $(#[$tile_doc])*
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        unsafe fn $tile<const B: usize>(
            p_row: &[u8],
            s_row: &[u8],
            q8: &Q8Tile,
            in_dim: usize,
            out: &mut [f32],
        ) {
            use core::arch::x86_64::*;
            let ng = q8.ng;
            let lo_mask = _mm_set1_epi8(0x0F);
            let mut acc = [_mm256_setzero_ps(); B];
            // Lane k: token k's bias, `fma(sw, bias_scaled[k, g], bias)` per
            // group in order, the same fused op as the scalar `mul_add`.
            let mut bias_v = _mm256_setzero_ps();
            let mut sv_buf = [0.0f32; Q8_GK_LANES];
            let qxp = q8.qx.as_ptr();
            let sxp = q8.sx_gk.as_ptr();
            let bsp = q8.bias_gk.as_ptr();
            for g in 0..ng {
                let sw = half::bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
                let swv = _mm256_set1_ps(sw);
                // Lane k: `sw * sx[k, g]`, the same IEEE product as scalar.
                let sx8 = _mm256_loadu_ps(sxp.add(g * Q8_GK_LANES));
                _mm256_storeu_ps(sv_buf.as_mut_ptr(), _mm256_mul_ps(swv, sx8));
                let bs8 = _mm256_loadu_ps(bsp.add(g * Q8_GK_LANES));
                bias_v = _mm256_fmadd_ps(swv, bs8, bias_v);
                let pk = _mm_loadu_si128(p_row.as_ptr().add(g * 16) as *const __m128i);
                let lo = _mm_and_si128(pk, lo_mask);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(pk), lo_mask);
                let u32v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                let base = g * INT4_GROUP_SIZE;
                for k in 0..B {
                    let qx = _mm256_loadu_si256(qxp.add(k * in_dim + base) as *const __m256i);
                    let p32 = $dot(u32v, qx);
                    let sv = _mm256_broadcast_ss(&sv_buf[k]);
                    acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), sv, acc[k]);
                }
            }
            let mut bias_acc = [0.0f32; Q8_GK_LANES];
            _mm256_storeu_ps(bias_acc.as_mut_ptr(), bias_v);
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

        $(#[$rows_doc])*
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        unsafe fn $rows<const R: usize, const VEC_SCALES: bool>(
            p_rows: &[u8],
            s_rows: &[u8],
            q8: &Q8Tile,
            in_dim: usize,
            out: &mut [f32],
        ) {
            use core::arch::x86_64::*;
            let ng = q8.ng;
            let ps = in_dim / 2;
            let ss = ng * 2;
            let lo_mask = _mm_set1_epi8(0x0F);
            let mut acc = [_mm256_setzero_ps(); R];
            let mut bias_acc = [0.0f32; R];
            let pp = p_rows.as_ptr();
            let sp = s_rows.as_ptr();
            let qxp = q8.qx.as_ptr();
            let sxp = q8.sx.as_ptr();
            let bsp = q8.bias_scaled.as_ptr();
            let mut g = 0usize;
            if VEC_SCALES {
                // Per row, 8 groups' `sw` and `sw * sx[g]` decoded at once; the
                // products are the same scalar f32 multiplies, lane by lane.
                let mut sw_blk = [[0.0f32; 8]; R];
                let mut sv_blk = [[0.0f32; 8]; R];
                while g + 8 <= ng {
                    let sx8 = _mm256_loadu_ps(sxp.add(g));
                    for j in 0..R {
                        let sw8 = bf16x8_to_f32_avx2(sp.add(j * ss + g * 2));
                        _mm256_storeu_ps(sw_blk[j].as_mut_ptr(), sw8);
                        _mm256_storeu_ps(sv_blk[j].as_mut_ptr(), _mm256_mul_ps(sw8, sx8));
                    }
                    for i in 0..8 {
                        let gg = g + i;
                        let qx = _mm256_loadu_si256(
                            qxp.add(gg * INT4_GROUP_SIZE) as *const __m256i
                        );
                        let bs = *bsp.add(gg);
                        for j in 0..R {
                            let pk = _mm_loadu_si128(pp.add(j * ps + gg * 16) as *const __m128i);
                            let lo = _mm_and_si128(pk, lo_mask);
                            let hi = _mm_and_si128(_mm_srli_epi16::<4>(pk), lo_mask);
                            let u32v =
                                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                            let p32 = $dot(u32v, qx);
                            let sv = _mm256_broadcast_ss(&sv_blk[j][i]);
                            acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), sv, acc[j]);
                            bias_acc[j] = sw_blk[j][i].mul_add(bs, bias_acc[j]);
                        }
                    }
                    g += 8;
                }
            }
            while g < ng {
                let qx = _mm256_loadu_si256(qxp.add(g * INT4_GROUP_SIZE) as *const __m256i);
                let sx = *sxp.add(g);
                let bs = *bsp.add(g);
                for j in 0..R {
                    let so = j * ss + g * 2;
                    let sw = half::bf16::from_le_bytes([*sp.add(so), *sp.add(so + 1)]).to_f32();
                    let pk = _mm_loadu_si128(pp.add(j * ps + g * 16) as *const __m128i);
                    let lo = _mm_and_si128(pk, lo_mask);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(pk), lo_mask);
                    let u32v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                    let p32 = $dot(u32v, qx);
                    let sv = _mm256_set1_ps(sw * sx);
                    acc[j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), sv, acc[j]);
                    bias_acc[j] = sw.mul_add(bs, bias_acc[j]);
                }
                g += 1;
            }
            for j in 0..R {
                let s128 = _mm_add_ps(
                    _mm256_castps256_ps128(acc[j]),
                    _mm256_extractf128_ps::<1>(acc[j]),
                );
                let shuf = _mm_movehdup_ps(s128);
                let sums = _mm_add_ps(s128, shuf);
                let shuf2 = _mm_movehl_ps(shuf, sums);
                out[j] = _mm_cvtss_f32(_mm_add_ss(sums, shuf2)) - bias_acc[j];
            }
        }
    };
}

int4_q8_kernels! {
    /// AVX-512-VNNI `u4 x s8` tiled dot product (256-bit `_mm256_dpbusd_epi32` —
    /// avoids Zen 4 512-bit double-pumping and cross-lane insert stalls),
    /// zero nibble-shuffle unpack (matches `Q8Tile`'s even/odd split layout),
    /// zero inner horizontal sums, 1 YMM accumulator per token (B=1..=8 in registers).
    tile: int4_q8_dot_tile_avx512vnni_k,
    /// AVX-512-VNNI multi-row `B = 1` decode kernel (see `int4_q8_kernels!`).
    rows: int4_q8_rows_avx512vnni_k,
    features: "avx512f,avx512bw,avx512vl,avx512vnni",
    dot: u4s8_dot_avx512vnni,
}

int4_q8_kernels! {
    /// AVX-VNNI `u4 x s8` tiled dot product (VEX 256-bit `vpdpbusd`, Alder Lake
    /// and later incl. Lunar / Arrow Lake): one instruction where AVX2 needs
    /// `vpmaddubsw + vpmaddwd`, with identical i32 sums.
    tile: int4_q8_dot_tile_avxvnni_k,
    /// AVX-VNNI multi-row `B = 1` decode kernel (see `int4_q8_kernels!`).
    rows: int4_q8_rows_avxvnni_k,
    features: "avx2,fma,avxvnni",
    dot: u4s8_dot_avxvnni,
}

int4_q8_kernels! {
    /// AVX2+FMA `u4 x s8` tiled dot product (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`):
    /// runs on every AVX2 CPU (Intel Core Ultra Arrow Lake/Meteor Lake, AMD Ryzen Zen 2/3/4/5)
    /// with zero nibble-shuffle unpack, zero inner horizontal sums, and 1 YMM accumulator per token.
    tile: int4_q8_dot_tile_avx2_k,
    /// AVX2+FMA multi-row `B = 1` decode kernel (see `int4_q8_kernels!`).
    rows: int4_q8_rows_avx2_k,
    features: "avx2,fma",
    dot: u4s8_dot_avx2,
}

/// One int4 weight row unpacked for [`int4_q8_dot_tile_unpacked_with_isa`]:
/// `out_u[g * 32..]` gets exactly the 32 bytes the `int4_q8_kernels!` tile
/// kernel builds as `u32v` for group `g` (same `and` / `srli_epi16` / `and` /
/// `inserti128`), and `out_sw[g]` the same `half` bf16 scale decode as its `sw`.
///
/// # Safety
/// AVX2 must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn int4_unpack_row_avx2(
    p_row: &[u8],
    s_row: &[u8],
    ng: usize,
    out_u: &mut [u8],
    out_sw: &mut [f32],
) {
    use core::arch::x86_64::*;
    assert!(
        p_row.len() >= ng * 16
            && s_row.len() >= ng * 2
            && out_u.len() >= ng * UNPACKED_GROUP_BYTES
            && out_sw.len() >= ng,
        "int4_unpack_row: bad shapes (ng={ng})"
    );
    let lo_mask = _mm_set1_epi8(0x0F);
    for g in 0..ng {
        out_sw[g] = half::bf16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
        let pk = _mm_loadu_si128(p_row.as_ptr().add(g * 16) as *const __m128i);
        let lo = _mm_and_si128(pk, lo_mask);
        let hi = _mm_and_si128(_mm_srli_epi16::<4>(pk), lo_mask);
        let u32v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
        _mm256_storeu_si256(
            out_u.as_mut_ptr().add(g * UNPACKED_GROUP_BYTES) as *mut __m256i,
            u32v,
        );
    }
}

/// Generates the `int4_q8_kernels!` tile kernel for `$dot` on a row already
/// unpacked by [`int4_unpack_row_avx2`]: the same body, but `sw` and `u32v`
/// are loaded instead of decoded, so every float op runs on the same values
/// in the same order and the outputs are bit-identical.
macro_rules! int4_q8_unpacked_tile_kernel {
    ($(#[$doc:meta])* $name:ident, $feat:literal, $dot:ident) => {
        $(#[$doc])*
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = $feat)]
        unsafe fn $name<const B: usize>(
            u_row: &[u8],
            sw_row: &[f32],
            q8: &Q8Tile,
            in_dim: usize,
            out: &mut [f32],
        ) {
            use core::arch::x86_64::*;
            let ng = q8.ng;
            let mut acc = [_mm256_setzero_ps(); B];
            let mut bias_v = _mm256_setzero_ps();
            let mut sv_buf = [0.0f32; Q8_GK_LANES];
            let qxp = q8.qx.as_ptr();
            let sxp = q8.sx_gk.as_ptr();
            let bsp = q8.bias_gk.as_ptr();
            let up = u_row.as_ptr();
            let swp = sw_row.as_ptr();
            for g in 0..ng {
                let sw = *swp.add(g);
                let swv = _mm256_set1_ps(sw);
                let sx8 = _mm256_loadu_ps(sxp.add(g * Q8_GK_LANES));
                _mm256_storeu_ps(sv_buf.as_mut_ptr(), _mm256_mul_ps(swv, sx8));
                let bs8 = _mm256_loadu_ps(bsp.add(g * Q8_GK_LANES));
                bias_v = _mm256_fmadd_ps(swv, bs8, bias_v);
                let u32v = _mm256_loadu_si256(up.add(g * UNPACKED_GROUP_BYTES) as *const __m256i);
                let base = g * INT4_GROUP_SIZE;
                for k in 0..B {
                    let qx = _mm256_loadu_si256(qxp.add(k * in_dim + base) as *const __m256i);
                    let p32 = $dot(u32v, qx);
                    let sv = _mm256_broadcast_ss(&sv_buf[k]);
                    acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), sv, acc[k]);
                }
            }
            let mut bias_acc = [0.0f32; Q8_GK_LANES];
            _mm256_storeu_ps(bias_acc.as_mut_ptr(), bias_v);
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
    };
}

int4_q8_unpacked_tile_kernel!(
    /// [`int4_q8_dot_tile_avxvnni_k`] on a pre-unpacked row.
    int4_q8_dot_tile_unpacked_avxvnni_k,
    "avx2,fma,avxvnni",
    u4s8_dot_avxvnni
);
int4_q8_unpacked_tile_kernel!(
    /// [`int4_q8_dot_tile_avx2_k`] on a pre-unpacked row.
    int4_q8_dot_tile_unpacked_avx2_k,
    "avx2,fma",
    u4s8_dot_avx2
);

/// [`int4_q8_dot_tile_with_isa`] on a row unpacked by
/// [`int4_unpack_row_avx2`] (`u_row`: `ng * 32` bytes, `sw_row`: `ng` scales),
/// bit-identical to it on the packed row. AVX2 and AVX-VNNI only.
#[cfg(target_arch = "x86_64")]
#[inline]
fn int4_q8_dot_tile_unpacked_with_isa(
    isa: Int4Isa,
    u_row: &[u8],
    sw_row: &[f32],
    q8: &Q8Tile,
    in_dim: usize,
    b: usize,
    out: &mut [f32],
) {
    let ng = in_dim / INT4_GROUP_SIZE;
    assert!(
        (1..=MAX_TILE_AVX512).contains(&b)
            && q8.ng == ng
            && q8.qx.len() >= b * in_dim
            && q8.sx_gk.len() >= ng * Q8_GK_LANES
            && q8.bias_gk.len() >= ng * Q8_GK_LANES
            && u_row.len() >= ng * UNPACKED_GROUP_BYTES
            && sw_row.len() >= ng
            && out.len() >= b,
        "int4_q8_dot_tile_unpacked: bad shapes (b={b}, in_dim={in_dim})"
    );
    macro_rules! by_b {
        ($k:ident) => {
            match b {
                1 => $k::<1>(u_row, sw_row, q8, in_dim, out),
                2 => $k::<2>(u_row, sw_row, q8, in_dim, out),
                3 => $k::<3>(u_row, sw_row, q8, in_dim, out),
                4 => $k::<4>(u_row, sw_row, q8, in_dim, out),
                5 => $k::<5>(u_row, sw_row, q8, in_dim, out),
                6 => $k::<6>(u_row, sw_row, q8, in_dim, out),
                7 => $k::<7>(u_row, sw_row, q8, in_dim, out),
                8 => $k::<8>(u_row, sw_row, q8, in_dim, out),
                _ => unreachable!(),
            }
        };
    }
    match isa {
        // SAFETY: AVX2+FMA+AVX-VNNI verified by the caller's ISA; bounds asserted above.
        Int4Isa::AvxVnni => unsafe { by_b!(int4_q8_dot_tile_unpacked_avxvnni_k) },
        // SAFETY: AVX2+FMA verified by the caller's ISA; bounds asserted above.
        Int4Isa::Avx2 => unsafe { by_b!(int4_q8_dot_tile_unpacked_avx2_k) },
        other => unreachable!("int4_q8_dot_tile_unpacked: {other:?} has no unpacked kernel"),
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
        Int4Isa::AvxVnni | Int4Isa::Avx2 => unsafe {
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

    /// `int4_gemm_raw` before the weights-outer loop interchange, verbatim (tokens
    /// outer: one parallel region and one full weight pass per token tile): the
    /// reference the new driver must match bit for bit, and the bench baseline.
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
                            int4_q8_dot_tile_with_isa(
                                isa,
                                p_row,
                                s_row,
                                &q8,
                                in_dim,
                                b,
                                &mut acc[..b],
                            );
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

    /// `bf16_gemm_raw` before the loop interchange, verbatim (see
    /// [`int4_gemm_raw_reference`]).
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
                    for (k, &got_k) in got.iter().enumerate().take(b) {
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
                            "Q8 SIMD vs scalar u4*s8 mismatch row={o} k={k}: got={got_k} ref={ref_sum}"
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

    /// A rows kernel under test: `(act, p_rows, s_rows, round_bf16, out)`.
    type RowsFn = fn(&Int4Act<'_>, &[u8], &[u8], bool, &mut [f32]);

    fn bits_of(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// Every Int4Act configuration this host can run: `(isa, use_q8)`.
    fn host_act_configs() -> Vec<(Int4Isa, bool)> {
        #[allow(unused_mut)]
        let mut v = vec![(Int4Isa::Scalar, false)];
        #[cfg(target_arch = "x86_64")]
        for isa in host_q8_isas() {
            v.push((isa, true));
            v.push((isa, false));
        }
        v
    }

    /// Every SIMD ISA this host supports (not only the one `detect_int4_isa`
    /// picks), so one run covers e.g. both `AvxVnni` and `Avx2`.
    #[cfg(target_arch = "x86_64")]
    fn host_q8_isas() -> Vec<Int4Isa> {
        let mut v = Vec::new();
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            v.push(Int4Isa::Avx2);
            if is_x86_feature_detected!("avxvnni") {
                v.push(Int4Isa::AvxVnni);
            }
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vl")
            {
                v.push(Int4Isa::Avx512);
                if is_x86_feature_detected!("avx512vnni") {
                    v.push(Int4Isa::Avx512Vnni);
                }
            }
        }
        v
    }

    /// `Int4Act::rows` (and every `R` / scale-decode variant, with tails) must
    /// equal `Int4Act::row` on each row, bit for bit, on every ISA the host has.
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
                for &(isa, use_q8) in &configs {
                    let act = Int4Act::with_isa(&x, in_dim, isa, use_q8);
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
                            "isa={isa:?} q8={use_q8} out={out_dim} in={in_dim} trial={trial} round={round_bf16}"
                        );
                        let mut got = vec![f32::NAN; out_dim];
                        act.rows(&packed, &scales, round_bf16, &mut got);
                        assert_eq!(bits_of(&got), bits_of(&want), "rows: {ctx}");
                        let variants: [(&str, RowsFn); 7] = [
                            ("1v", |a, p, s, r, o| a.rows_with::<1, true>(p, s, r, o)),
                            ("2v", |a, p, s, r, o| a.rows_with::<2, true>(p, s, r, o)),
                            ("3s", |a, p, s, r, o| a.rows_with::<3, false>(p, s, r, o)),
                            ("4s", |a, p, s, r, o| a.rows_with::<4, false>(p, s, r, o)),
                            ("4v", |a, p, s, r, o| a.rows_with::<4, true>(p, s, r, o)),
                            ("5v", |a, p, s, r, o| a.rows_with::<5, true>(p, s, r, o)),
                            ("8v", |a, p, s, r, o| a.rows_with::<8, true>(p, s, r, o)),
                        ];
                        for (name, f) in variants {
                            let mut got = vec![f32::NAN; out_dim];
                            f(&act, &packed, &scales, round_bf16, &mut got);
                            assert_eq!(bits_of(&got), bits_of(&want), "rows_with {name}: {ctx}");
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

    /// Every VNNI `u4 x s8` kernel (AVX-VNNI, AVX-512-VNNI) equals the AVX2
    /// `vpmaddubsw + vpmaddwd` kernel bit for bit: tile kernels for B = 1..=8
    /// and the multi-row kernels. Runs only where a VNNI ISA is detected.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vnni_kernels_match_avx2_bitwise() {
        let isas = host_q8_isas();
        let vnni: Vec<Int4Isa> = isas
            .iter()
            .copied()
            .filter(|i| matches!(i, Int4Isa::AvxVnni | Int4Isa::Avx512Vnni))
            .collect();
        if vnni.is_empty() {
            eprintln!("vnni_kernels_match_avx2_bitwise: no AVX-VNNI / AVX-512-VNNI on this host ({isas:?}), skipped");
            return;
        }
        eprintln!("vnni_kernels_match_avx2_bitwise: comparing {vnni:?} against Avx2");
        let mut rng = Lcg(0x766e_6e69_6176_7832);
        for (out_dim, in_dim) in [(9usize, 160usize), (16, 512), (11, 2048)] {
            let ps = in_dim / 2;
            let ss = (in_dim / INT4_GROUP_SIZE) * 2;
            let packed = rng.bytes(out_dim * ps);
            let scales = rng.scales(out_dim * ss / 2);
            let xs = rng.activations(MAX_TILE_AVX512 * in_dim);
            for b in 1..=MAX_TILE_AVX512 {
                let q8 = Q8Tile::quantize(&xs[..b * in_dim], in_dim, b);
                for r in 0..out_dim {
                    let (p_row, s_row) =
                        (&packed[r * ps..(r + 1) * ps], &scales[r * ss..(r + 1) * ss]);
                    let mut want = [0.0f32; MAX_TILE_AVX512];
                    int4_q8_dot_tile_with_isa(
                        Int4Isa::Avx2,
                        p_row,
                        s_row,
                        &q8,
                        in_dim,
                        b,
                        &mut want,
                    );
                    for &isa in &vnni {
                        let mut got = [0.0f32; MAX_TILE_AVX512];
                        int4_q8_dot_tile_with_isa(isa, p_row, s_row, &q8, in_dim, b, &mut got);
                        assert_eq!(
                            bits_of(&got[..b]),
                            bits_of(&want[..b]),
                            "{isa:?} tile b={b} row={r} in={in_dim}"
                        );
                    }
                }
            }
            let x = &xs[..in_dim];
            let avx2 = Int4Act::with_isa(x, in_dim, Int4Isa::Avx2, true);
            let mut want = vec![0.0f32; out_dim];
            avx2.rows(&packed, &scales, false, &mut want);
            for &isa in &vnni {
                let act = Int4Act::with_isa(x, in_dim, isa, true);
                let mut got = vec![0.0f32; out_dim];
                act.rows(&packed, &scales, false, &mut got);
                assert_eq!(bits_of(&got), bits_of(&want), "{isa:?} rows in={in_dim}");
            }
        }
    }

    /// Frozen copy of `int4_q8_dot_tile_avx2_k` as of 63d0c4288 (the parent of
    /// the `int4_q8_kernels!` refactor), verbatim but for the name. Do not
    /// edit: it is the reference the production `u4 x s8` kernels must match
    /// bit for bit, so a change made the same way in every production kernel
    /// still fails `kernels_match_frozen_parent_bitwise`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn frozen_parent_q8_tile_avx2_k<const B: usize>(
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

    /// Frozen copy of `int4_q8_dot_tile_avx512vnni_k` as of 63d0c4288,
    /// verbatim but for the name (see [`frozen_parent_q8_tile_avx2_k`]).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn frozen_parent_q8_tile_avx512vnni_k<const B: usize>(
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

    /// The parent's `int4_q8_dot_tile_with_isa` dispatch onto the frozen
    /// kernels: AVX-512-VNNI ran its own kernel, every other SIMD ISA (AVX2,
    /// AVX-512, and AVX-VNNI, which the parent did not know) the AVX2 one.
    #[cfg(target_arch = "x86_64")]
    fn frozen_parent_q8_tile(
        isa: Int4Isa,
        p_row: &[u8],
        s_row: &[u8],
        q8: &Q8Tile,
        in_dim: usize,
        b: usize,
        out: &mut [f32],
    ) {
        let ng = in_dim / INT4_GROUP_SIZE;
        assert!(
            (1..=MAX_TILE_AVX512).contains(&b)
                && q8.ng == ng
                && q8.qx.len() >= b * in_dim
                && q8.sx.len() >= b * ng
                && q8.bias_scaled.len() >= b * ng
                && p_row.len() >= in_dim / 2
                && s_row.len() >= ng * 2
                && out.len() >= b,
            "frozen_parent_q8_tile: bad shapes (b={b}, in_dim={in_dim})"
        );
        macro_rules! by_b {
            ($k:ident) => {
                match b {
                    1 => $k::<1>(p_row, s_row, q8, in_dim, out),
                    2 => $k::<2>(p_row, s_row, q8, in_dim, out),
                    3 => $k::<3>(p_row, s_row, q8, in_dim, out),
                    4 => $k::<4>(p_row, s_row, q8, in_dim, out),
                    5 => $k::<5>(p_row, s_row, q8, in_dim, out),
                    6 => $k::<6>(p_row, s_row, q8, in_dim, out),
                    7 => $k::<7>(p_row, s_row, q8, in_dim, out),
                    8 => $k::<8>(p_row, s_row, q8, in_dim, out),
                    _ => unreachable!(),
                }
            };
        }
        match isa {
            // SAFETY: the caller only passes ISAs from `host_q8_isas`; bounds asserted above.
            Int4Isa::Avx512Vnni => unsafe { by_b!(frozen_parent_q8_tile_avx512vnni_k) },
            // SAFETY: as above (AVX2+FMA present for every SIMD ISA).
            Int4Isa::Avx512 | Int4Isa::AvxVnni | Int4Isa::Avx2 => unsafe {
                by_b!(frozen_parent_q8_tile_avx2_k)
            },
            Int4Isa::Scalar => unreachable!("frozen Q8 kernels are SIMD only"),
        }
    }

    /// The frozen parent kernel on one token (`B = 1`) and one row, rounded
    /// to bf16 when asked, as the parent's `Int4Act::row` did.
    #[cfg(target_arch = "x86_64")]
    fn frozen_parent_row(
        isa: Int4Isa,
        p_row: &[u8],
        s_row: &[u8],
        q8: &Q8Tile,
        in_dim: usize,
        round_bf16: bool,
    ) -> f32 {
        let mut v = [0.0f32; 1];
        frozen_parent_q8_tile(isa, p_row, s_row, q8, in_dim, 1, &mut v);
        if round_bf16 {
            to_bf16(v[0])
        } else {
            v[0]
        }
    }

    /// Every production `u4 x s8` path equals the frozen parent kernels (from
    /// 63d0c4288, before `int4_q8_kernels!`) bit for bit, so "bit-identical
    /// to the previous kernel" is pinned by a test rather than by reading:
    /// the B = 1..=8 tile kernel, `Int4Act::row`, `Int4Act::rows` (and its
    /// `R` / scale-decode variants) on every SIMD ISA the host has, plus
    /// `int4_gemv_raw` and the B > 1 `int4_gemm_raw` tile path on the detected
    /// ISA, with and without the final bf16 rounding.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn kernels_match_frozen_parent_bitwise() {
        let isas = host_q8_isas();
        if isas.is_empty() {
            eprintln!("kernels_match_frozen_parent_bitwise: no AVX2+FMA on this host, skipped");
            return;
        }
        let detected = detect_int4_isa();
        let q8_on = use_q8_activations();
        eprintln!(
            "kernels_match_frozen_parent_bitwise: row/rows/tile on {isas:?}; \
             gemv/gemm on detected {detected:?} (q8 activations: {q8_on})"
        );
        if !q8_on {
            eprintln!(
                "kernels_match_frozen_parent_bitwise: CASCADIA_QWEN4_Q8_ACT is off, gemv/gemm part skipped"
            );
        }
        let mut rng = Lcg(0x6672_6f7a_656e_5f70);
        // in_dim 160 / 288: odd group counts (5, 9) for the 8-group scale
        // blocks' tails; out_dim never a multiple of 4.
        let shapes = [
            (5usize, 160usize),
            (7, 288),
            (13, 2048),
            (37, 512),
            (66, 256),
        ];
        for &(out_dim, in_dim) in &shapes {
            let ps = in_dim / 2;
            let ss = (in_dim / INT4_GROUP_SIZE) * 2;
            let packed = rng.bytes(out_dim * ps);
            let scales = rng.scales(out_dim * ss / 2);
            for trial in 0..3 {
                // Plain, spiky (tiny .. 3e6 in one vector), and all-tiny.
                let xs: Vec<f32> = match trial {
                    0 => (0..MAX_TILE_AVX512 * in_dim).map(|_| rng.unit()).collect(),
                    1 => rng.activations(MAX_TILE_AVX512 * in_dim),
                    _ => (0..MAX_TILE_AVX512 * in_dim)
                        .map(|_| rng.unit() * 1e-7)
                        .collect(),
                };
                let x = &xs[..in_dim];
                let q8_1 = Q8Tile::quantize(x, in_dim, 1);
                let ctx = format!("out={out_dim} in={in_dim} trial={trial}");

                for &isa in &isas {
                    // Tile kernel, B = 1..=8, against the frozen tile kernel.
                    for b in 1..=MAX_TILE_AVX512 {
                        let q8 = Q8Tile::quantize(&xs[..b * in_dim], in_dim, b);
                        for r in 0..out_dim {
                            let (p_row, s_row) =
                                (&packed[r * ps..(r + 1) * ps], &scales[r * ss..(r + 1) * ss]);
                            let mut want = [0.0f32; MAX_TILE_AVX512];
                            frozen_parent_q8_tile(isa, p_row, s_row, &q8, in_dim, b, &mut want);
                            let mut got = [0.0f32; MAX_TILE_AVX512];
                            int4_q8_dot_tile_with_isa(isa, p_row, s_row, &q8, in_dim, b, &mut got);
                            assert_eq!(
                                bits_of(&got[..b]),
                                bits_of(&want[..b]),
                                "tile {isa:?} b={b} row={r} {ctx}"
                            );
                        }
                    }

                    let act = Int4Act::with_isa(x, in_dim, isa, true);
                    for round_bf16 in [false, true] {
                        let want: Vec<f32> = (0..out_dim)
                            .map(|r| {
                                frozen_parent_row(
                                    isa,
                                    &packed[r * ps..(r + 1) * ps],
                                    &scales[r * ss..(r + 1) * ss],
                                    &q8_1,
                                    in_dim,
                                    round_bf16,
                                )
                            })
                            .collect();
                        let rctx = format!("{isa:?} round={round_bf16} {ctx}");
                        let got: Vec<f32> = (0..out_dim)
                            .map(|r| {
                                act.row(
                                    &packed[r * ps..(r + 1) * ps],
                                    &scales[r * ss..(r + 1) * ss],
                                    round_bf16,
                                )
                            })
                            .collect();
                        assert_eq!(bits_of(&got), bits_of(&want), "row: {rctx}");
                        let mut got = vec![f32::NAN; out_dim];
                        act.rows(&packed, &scales, round_bf16, &mut got);
                        assert_eq!(bits_of(&got), bits_of(&want), "rows: {rctx}");
                        let variants: [(&str, RowsFn); 4] = [
                            ("1v", |a, p, s, r, o| a.rows_with::<1, true>(p, s, r, o)),
                            ("3s", |a, p, s, r, o| a.rows_with::<3, false>(p, s, r, o)),
                            ("4s", |a, p, s, r, o| a.rows_with::<4, false>(p, s, r, o)),
                            ("8v", |a, p, s, r, o| a.rows_with::<8, true>(p, s, r, o)),
                        ];
                        for (name, f) in variants {
                            let mut got = vec![f32::NAN; out_dim];
                            f(&act, &packed, &scales, round_bf16, &mut got);
                            assert_eq!(bits_of(&got), bits_of(&want), "rows_with {name}: {rctx}");
                        }
                    }
                }

                if !q8_on {
                    continue;
                }
                for round_bf16 in [false, true] {
                    let gctx = format!("{detected:?} round={round_bf16} {ctx}");
                    // int4_gemv_raw on the detected ISA.
                    let want: Vec<f32> = (0..out_dim)
                        .map(|r| {
                            frozen_parent_row(
                                detected,
                                &packed[r * ps..(r + 1) * ps],
                                &scales[r * ss..(r + 1) * ss],
                                &q8_1,
                                in_dim,
                                round_bf16,
                            )
                        })
                        .collect();
                    let mut got = vec![f32::NAN; out_dim];
                    int4_gemv_raw(&packed, &scales, out_dim, in_dim, x, &mut got, round_bf16);
                    assert_eq!(bits_of(&got), bits_of(&want), "gemv: {gctx}");

                    // int4_gemm_raw, B > 1: the parent's tiling (tiles of up
                    // to 8 tokens, one Q8Tile per tile) through the frozen
                    // tile kernel, row by row.
                    for rows in 2..=MAX_TILE_AVX512 {
                        let xs_r = &xs[..rows * in_dim];
                        let q8 = Q8Tile::quantize(xs_r, in_dim, rows);
                        let mut want = vec![0.0f32; rows * out_dim];
                        for r in 0..out_dim {
                            let mut acc = [0.0f32; MAX_TILE_AVX512];
                            frozen_parent_q8_tile(
                                detected,
                                &packed[r * ps..(r + 1) * ps],
                                &scales[r * ss..(r + 1) * ss],
                                &q8,
                                in_dim,
                                rows,
                                &mut acc,
                            );
                            for k in 0..rows {
                                want[k * out_dim + r] =
                                    if round_bf16 { to_bf16(acc[k]) } else { acc[k] };
                            }
                        }
                        let mut got = vec![f32::NAN; rows * out_dim];
                        int4_gemm_raw(
                            &packed, &scales, out_dim, in_dim, xs_r, rows, &mut got, round_bf16,
                        );
                        assert_eq!(bits_of(&got), bits_of(&want), "gemm rows={rows}: {gctx}");
                    }
                }
            }
        }
    }

    /// No `u4 x s8` kernels exist off x86_64: say so instead of passing silently.
    #[cfg(not(target_arch = "x86_64"))]
    #[test]
    fn kernels_match_frozen_parent_bitwise() {
        eprintln!("kernels_match_frozen_parent_bitwise: not x86_64 (no u4 x s8 kernels), skipped");
    }

    /// Old single-row decode (`Int4Act::row` per row) vs the multi-row kernel
    /// (`R` = 1/2/4/8, scalar or 8-wide bf16 scale decode), per SIMD ISA the
    /// host has, at 1 thread and at the rayon default. Shapes: `lm_head`
    /// (248320 x 2048, f32 out) and an expert-shaped DRAM-resident set (320
    /// distinct 512 x 2048 plus 320 distinct 2048 x 512 matrices, far beyond
    /// L3, each read once per iteration in two rayon regions like
    /// `swiglu_mmap_token_fused`). Every kernel's output is checked bit for bit
    /// against the old path. One `BENCH ` line per case:
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib bench_int4_decode_kernels -- --ignored --nocapture`
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn bench_int4_decode_kernels() {
        use std::time::Instant;

        type Kern = RowsFn;
        fn k_row(a: &Int4Act<'_>, p: &[u8], s: &[u8], round: bool, out: &mut [f32]) {
            let ps = a.in_dim / 2;
            let ss = (a.in_dim / INT4_GROUP_SIZE) * 2;
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = a.row(&p[i * ps..(i + 1) * ps], &s[i * ss..(i + 1) * ss], round);
            }
        }
        fn k_rows<const R: usize, const VS: bool>(
            a: &Int4Act<'_>,
            p: &[u8],
            s: &[u8],
            round: bool,
            out: &mut [f32],
        ) {
            a.rows_with::<R, VS>(p, s, round, out);
        }
        let kernels: [(&str, Kern); 7] = [
            ("row_old", k_row),
            ("rows1_vecscale", k_rows::<1, true>),
            ("rows2_vecscale", k_rows::<2, true>),
            ("rows4_scalarscale", k_rows::<4, false>),
            ("rows4_vecscale(prod)", k_rows::<4, true>),
            ("rows8_scalarscale", k_rows::<8, false>),
            ("rows8_vecscale", k_rows::<8, true>),
        ];

        /// One GEMV region exactly like `int4_gemv_raw` on the Q8 path:
        /// 32-row rayon tasks over the whole (stacked) matrix.
        fn region(
            a: &Int4Act<'_>,
            packed: &[u8],
            scales: &[u8],
            round: bool,
            y: &mut [f32],
            k: Kern,
        ) {
            let ps = a.in_dim / 2;
            let ss = (a.in_dim / INT4_GROUP_SIZE) * 2;
            y.par_chunks_mut(32).enumerate().for_each(|(ci, out)| {
                let r0 = ci * 32;
                let r1 = r0 + out.len();
                k(
                    a,
                    &packed[r0 * ps..r1 * ps],
                    &scales[r0 * ss..r1 * ss],
                    round,
                    out,
                );
            });
        }

        struct Mat {
            packed: Vec<u8>,
            scales: Vec<u8>,
            rows: usize,
            in_dim: usize,
        }
        let mut rng = Lcg(0x6265_6e63_6864_6563);
        let mut mat = |rows: usize, in_dim: usize| Mat {
            packed: rng.bytes(rows * in_dim / 2),
            scales: rng.scales(rows * in_dim / INT4_GROUP_SIZE),
            rows,
            in_dim,
        };
        // name, regions run back to back per iteration, round_bf16
        let cases: Vec<(&str, Vec<Mat>, bool)> = vec![
            ("lm_head_248320x2048", vec![mat(248_320, 2048)], false),
            (
                "experts_320x(512x2048)+320x(2048x512)",
                vec![mat(320 * 512, 2048), mat(320 * 2048, 512)],
                true,
            ),
        ];
        let x2048: Vec<f32> = (0..2048).map(|i| ((i % 97) as f32 - 48.0) * 0.02).collect();
        let x512: Vec<f32> = (0..512).map(|i| ((i % 89) as f32 - 44.0) * 0.03).collect();

        let isas = host_q8_isas();
        let pool1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        eprintln!(
            "BENCH host detected={:?} simd_isas={isas:?} rayon_default_threads={}",
            detect_int4_isa(),
            rayon::current_num_threads()
        );
        for &isa in isas.iter().filter(|i| !matches!(i, Int4Isa::Avx512)) {
            for (case, mats, round) in &cases {
                let bytes: usize = mats.iter().map(|m| m.packed.len() + m.scales.len()).sum();
                let acts: Vec<Int4Act<'_>> = mats
                    .iter()
                    .map(|m| {
                        let x = if m.in_dim == 2048 {
                            &x2048[..]
                        } else {
                            &x512[..]
                        };
                        Int4Act::with_isa(x, m.in_dim, isa, true)
                    })
                    .collect();
                let mut ys: Vec<Vec<f32>> = mats.iter().map(|m| vec![0.0f32; m.rows]).collect();
                let run = |k: Kern, ys: &mut [Vec<f32>]| {
                    for ((m, a), y) in mats.iter().zip(&acts).zip(ys.iter_mut()) {
                        region(a, &m.packed, &m.scales, *round, y, k);
                    }
                };
                let mut reference: Vec<Vec<u32>> = Vec::new();
                for (tname, single) in [("1", true), ("default", false)] {
                    let mut base_ms = 0.0f64;
                    for (ki, &(kname, k)) in kernels.iter().enumerate() {
                        let mut time_it = || {
                            run(k, &mut ys); // warm-up
                            let t = Instant::now();
                            let mut iters = 0u32;
                            while iters < 3 || (t.elapsed().as_secs_f64() < 1.0 && iters < 50) {
                                run(k, &mut ys);
                                iters += 1;
                            }
                            t.elapsed().as_secs_f64() * 1e3 / iters as f64
                        };
                        let ms = if single {
                            pool1.install(time_it)
                        } else {
                            time_it()
                        };
                        let got: Vec<Vec<u32>> = ys.iter().map(|y| bits_of(y)).collect();
                        if reference.is_empty() {
                            reference = got;
                        } else {
                            assert!(
                                got == reference,
                                "{isa:?} {case} {kname}: output differs from row_old"
                            );
                        }
                        if ki == 0 {
                            base_ms = ms;
                        }
                        eprintln!(
                            "BENCH isa={isa:?} case={case} threads={tname} kernel={kname} ms={ms:.3} GB/s={:.2} speedup_vs_row_old={:.2}x",
                            bytes as f64 / (ms * 1e-3) / 1e9,
                            base_ms / ms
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
    /// for INT4 (whatever `detect_int4_isa` picks on this host, `u4 x s8` on
    /// x86_64 by default) and BF16. Shapes include `out_dim` values that are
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

    /// `Q8Tile::quantize` before its per-row body moved into
    /// `q8_quantize_row`, verbatim but returning `(qx, sx, bias_scaled)`. Do
    /// not edit: it pins the quantized bytes `Q8Rows` and `Q8Tile` must give.
    fn frozen_q8_tile_quantize(
        x_tile: &[f32],
        in_dim: usize,
        b: usize,
    ) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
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
        (qx, sx, bias_scaled)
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

    /// `Q8Rows::quantize` gives, row by row, exactly the bytes and floats of
    /// the frozen `Q8Tile::quantize` (any host); on x86_64 the current
    /// `Q8Tile::quantize` does too, and a gathered `Q8Rows` tile equals
    /// `Q8Tile::quantize` of the gathered f32 rows.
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
                let (qx, sx, bs) = frozen_q8_tile_quantize(&xs, in_dim, rows);
                let q = Q8Rows::quantize(&xs, rows, in_dim);
                assert_eq!(
                    (q.rows, q.in_dim, q.ng),
                    (rows, in_dim, in_dim / 32),
                    "{ctx}"
                );
                assert_eq!(q.qx, qx, "qx: {ctx}");
                assert_eq!(bits_of(&q.sx), bits_of(&sx), "sx: {ctx}");
                assert_eq!(bits_of(&q.bias_scaled), bits_of(&bs), "bias: {ctx}");
                #[cfg(target_arch = "x86_64")]
                {
                    let t = Q8Tile::quantize(&xs, in_dim, rows);
                    assert_eq!(t.qx, qx, "tile qx: {ctx}");
                    assert_eq!(bits_of(&t.sx), bits_of(&sx), "tile sx: {ctx}");
                    assert_eq!(bits_of(&t.bias_scaled), bits_of(&bs), "tile bias: {ctx}");
                    let idx = scattered_rows(&mut rng, rows, rows.min(MAX_TILE_AVX512));
                    let mut gathered = Vec::with_capacity(idx.len() * in_dim);
                    for &r in &idx {
                        gathered.extend_from_slice(&xs[r * in_dim..(r + 1) * in_dim]);
                    }
                    let want = Q8Tile::quantize(&gathered, in_dim, idx.len());
                    let got = q.gather(&idx);
                    assert_eq!(got.ng, want.ng, "gather ng: {ctx}");
                    assert_eq!(got.qx, want.qx, "gather qx: {ctx}");
                    assert_eq!(bits_of(&got.sx), bits_of(&want.sx), "gather sx: {ctx}");
                    assert_eq!(
                        bits_of(&got.bias_scaled),
                        bits_of(&want.bias_scaled),
                        "gather bias: {ctx}"
                    );
                    assert_eq!(
                        bits_of(&got.sx_gk),
                        bits_of(&want.sx_gk),
                        "gather sx_gk: {ctx}"
                    );
                    assert_eq!(
                        bits_of(&got.bias_gk),
                        bits_of(&want.bias_gk),
                        "gather bias_gk: {ctx}"
                    );
                    // The group-major copies are the token-major values, zero-padded.
                    let ng = in_dim / INT4_GROUP_SIZE;
                    for g in 0..ng {
                        for k in 0..Q8_GK_LANES {
                            let (s, b) = if k < idx.len() {
                                (want.sx[k * ng + g], want.bias_scaled[k * ng + g])
                            } else {
                                (0.0, 0.0)
                            };
                            assert_eq!(want.sx_gk[g * Q8_GK_LANES + k].to_bits(), s.to_bits());
                            assert_eq!(want.bias_gk[g * Q8_GK_LANES + k].to_bits(), b.to_bits());
                        }
                    }
                }
            }
        }
    }

    /// `int4_gemm_raw_q8rows` over scattered rows equals `int4_gemm_raw` on
    /// those f32 rows gathered into one `xs`, bit for bit, at the expert
    /// shapes and token counts around the 8-token tile. Needs the `u4 x s8`
    /// path (x86_64 SIMD, `CASCADIA_QWEN4_Q8_ACT` on); skipped elsewhere.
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

    /// Prefill GEMM time, old tokens-outer loop vs the weights-outer driver,
    /// median of 3 timed runs after one warm-up, on random weights, including
    /// the routed-expert shapes, the once-per-row quantized path
    /// (`kind=int4_q8rows`), activation quantization alone (`kind=quantize`)
    /// and the `u4 x s8` tile kernel alone (`kind=tile`). The old/new pairs
    /// share the tile kernel, so they compare loop structure only; compare
    /// `kind=tile` across commits for kernel changes. Run on the target box:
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
            "GEMM_BENCH isa={:?} threads={}",
            detect_int4_isa(),
            rayon::current_num_threads()
        );
        let mut rng = Lcg(0x6265_6e63_6867_656d);
        for (out_dim, in_dim) in [(8192usize, 2048usize), (2048, 8192), (768, 2048)] {
            let packed = rng.bytes(out_dim * in_dim / 2);
            let scales = rng.scales(out_dim * (in_dim / INT4_GROUP_SIZE));
            for rows in [17usize, 128, 547] {
                let xs: Vec<f32> = (0..rows * in_dim).map(|_| rng.unit()).collect();
                let mut y_old = vec![0.0f32; rows * out_dim];
                let mut y_new = vec![0.0f32; rows * out_dim];
                let old = median_ms(|| {
                    int4_gemm_raw_reference(
                        &packed, &scales, out_dim, in_dim, &xs, rows, &mut y_old, true,
                    )
                });
                let new = median_ms(|| {
                    int4_gemm_raw(
                        &packed, &scales, out_dim, in_dim, &xs, rows, &mut y_new, true,
                    )
                });
                assert_eq!(bits_of(&y_old), bits_of(&y_new));
                report("int4", out_dim, in_dim, rows, old, new);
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
                let mut y_old = vec![0.0f32; rows * out_dim];
                let mut y_new = vec![0.0f32; rows * out_dim];
                let old = median_ms(|| {
                    int4_gemm_raw_reference(
                        &packed, &scales, out_dim, in_dim, &xs, rows, &mut y_old, true,
                    )
                });
                let new = median_ms(|| {
                    int4_gemm_raw(
                        &packed, &scales, out_dim, in_dim, &xs, rows, &mut y_new, true,
                    )
                });
                assert_eq!(bits_of(&y_old), bits_of(&y_new));
                report("int4", out_dim, in_dim, rows, old, new);
                if let Some(q8) = &q8 {
                    let mut y_q8 = vec![0.0f32; rows * out_dim];
                    let q8_ms = median_ms(|| {
                        int4_gemm_raw_q8rows(
                            &packed, &scales, out_dim, in_dim, q8, &idx, &mut y_q8, true,
                        )
                    });
                    assert_eq!(bits_of(&y_q8), bits_of(&y_new));
                    report("int4_q8rows", out_dim, in_dim, rows, new, q8_ms);
                }
            }
        }

        // Activation quantization of a 547-token prompt at hidden 2048: once
        // per row (`Q8Rows`), and (x86_64) as `int4_gemm_raw` does it, one
        // `Q8Tile` per 8-token tile.
        {
            let (rows, in_dim) = (547usize, 2048usize);
            let xs: Vec<f32> = (0..rows * in_dim).map(|_| rng.unit()).collect();
            let ms = median_ms(|| {
                std::hint::black_box(Q8Rows::quantize(&xs, rows, in_dim));
            });
            #[cfg(not(target_arch = "x86_64"))]
            let extra = String::new();
            #[cfg(target_arch = "x86_64")]
            let extra = {
                let tiles = token_tiles(rows, MAX_TILE_AVX512);
                let tiles_ms = median_ms(|| {
                    let q: Vec<Q8Tile> = tiles
                        .par_iter()
                        .map(|&(t0, b)| {
                            Q8Tile::quantize(&xs[t0 * in_dim..(t0 + b) * in_dim], in_dim, b)
                        })
                        .collect();
                    std::hint::black_box(q);
                });
                format!(" tiles_ms={tiles_ms:.2}")
            };
            eprintln!("GEMM_BENCH kind=quantize rows={rows} in={in_dim} ms={ms:.2}{extra}");
        }

        // Tile kernel alone, one thread: `int4_q8_dot_tile_with_isa` with
        // b = 8 over every row of a 512 x 2048 matrix, `reps` passes (L2
        // resident, so this is kernel compute, not memory).
        #[cfg(target_arch = "x86_64")]
        if q8_path_active() {
            let (out_dim, in_dim, b, reps) = (512usize, 2048usize, 8usize, 50usize);
            let ps = in_dim / 2;
            let ss = (in_dim / INT4_GROUP_SIZE) * 2;
            let packed = rng.bytes(out_dim * ps);
            let scales = rng.scales(out_dim * ss / 2);
            let xs: Vec<f32> = (0..b * in_dim).map(|_| rng.unit()).collect();
            let q8 = Q8Tile::quantize(&xs, in_dim, b);
            let isa = detect_int4_isa();
            let mut acc = [0.0f32; MAX_TILE_AVX512];
            let ms = median_ms(|| {
                for _ in 0..reps {
                    for r in 0..out_dim {
                        int4_q8_dot_tile_with_isa(
                            isa,
                            &packed[r * ps..(r + 1) * ps],
                            &scales[r * ss..(r + 1) * ss],
                            &q8,
                            in_dim,
                            b,
                            &mut acc[..b],
                        );
                        std::hint::black_box(&acc);
                    }
                }
            });
            eprintln!(
                "GEMM_BENCH kind=tile b={b} out={out_dim} in={in_dim} ms={ms:.2} reps={reps} isa={isa:?}"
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

    // ---- bench_int4_gemm_split ----------------------------------------

    /// [`split_drive`] modes: tile results only to `black_box`.
    const SPLIT_KERNEL: u8 = 0;
    /// [`split_drive`] mode: `to_bf16` on each result, then `black_box`.
    const SPLIT_ROUND: u8 = 1;
    /// [`split_drive`] mode: the old `half` rounding
    /// (`bf16::from_f32(v).to_f32()`) on each result, then `black_box`.
    const SPLIT_ROUND_OLD: u8 = 2;
    /// [`split_drive`] mode: the driver's real inner store.
    const SPLIT_ROUND_STORE: u8 = 3;

    /// `gemm_weights_outer`'s first pass, verbatim except that `MODE`
    /// chooses between the driver's real inner store (`SPLIT_ROUND_STORE`:
    /// `to_bf16` and the strided write into `scratch`, `round_bf16 = true` as
    /// the MoE passes it), rounding without the store (`SPLIT_ROUND` with
    /// `to_bf16`, `SPLIT_ROUND_OLD` with half's branchy rounding) and only
    /// handing the tile results to `black_box` (`SPLIT_KERNEL`: no rounding,
    /// no store). Outside `SPLIT_ROUND_STORE`, `scratch` only gives the chunk
    /// layout and is never written.
    fn split_drive<K, const MODE: u8>(
        rows: usize,
        tiles: &[(usize, usize)],
        row_chunk: usize,
        scratch: &mut [f32],
        kernel: &K,
    ) where
        K: Fn(usize, usize, &mut [f32]) + Sync,
    {
        scratch
            .par_chunks_mut(row_chunk * rows)
            .enumerate()
            .for_each(|(ci, dst)| {
                let r0 = ci * row_chunk;
                let n_here = dst.len() / rows;
                let mut acc = [0.0f32; MAX_TILE_AVX512];
                for (ti, &(t0, b)) in tiles.iter().enumerate() {
                    for off in 0..n_here {
                        kernel(r0 + off, ti, &mut acc[..b]);
                        match MODE {
                            SPLIT_ROUND_STORE => {
                                for k in 0..b {
                                    dst[(t0 + k) * n_here + off] = to_bf16(acc[k]);
                                }
                            }
                            SPLIT_ROUND => {
                                for v in &mut acc[..b] {
                                    *v = to_bf16(*v);
                                }
                                std::hint::black_box(&acc[..b]);
                            }
                            SPLIT_ROUND_OLD => {
                                for v in &mut acc[..b] {
                                    *v = bf16::from_f32(*v).to_f32();
                                }
                                std::hint::black_box(&acc[..b]);
                            }
                            _ => {
                                std::hint::black_box(&acc[..b]);
                            }
                        }
                    }
                }
            });
    }

    /// `gemm_weights_outer`'s second pass (scratch → `ys`), verbatim.
    fn split_copy_out(
        scratch: &[f32],
        ys: &mut [f32],
        out_dim: usize,
        rows: usize,
        row_chunk: usize,
    ) {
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

    /// One batched `int4_gemm_raw` call split into its parts, to see where
    /// the routed expert's down projection (w2: out 2048, in 512) loses time
    /// against w1 (out 512, in 2048) at the same multiply work. Per shape and
    /// row count (17 = a 547-token prompt's average per expert, then 8 and
    /// 33), one "layer" is `calls` calls (256 on the `u4 x s8` path, as many
    /// as there are experts) cycling over 64 distinct int4 matrices and 64
    /// inputs, so the weights stream from memory as 256 real experts' do; the
    /// min of 3 layers is printed per step:
    ///
    /// - `full`: `int4_gemm_raw` with a fresh zeroed output, as the MoE calls
    ///   it (and `full_q8rows`: `int4_gemm_raw_q8rows` on pre-quantized rows,
    ///   w1 only, as the MoE calls w1/w3; `gather` is its tile build alone).
    /// - `quantize`: the `Q8Tile` per token tile that `int4_gemm_raw` builds;
    ///   `quantize_old`: the same per-tile quantize through the frozen copy
    ///   with the old `.round()` (a libm `roundf` call per value on baseline
    ///   x86-64; it skips `Q8Tile`'s group-major copies), so one run shows both.
    /// - `kernel_only`: every (row chunk, tile, row) tile-kernel call of the
    ///   driver, results only given to `black_box`.
    /// - `kernel_round`: the same plus `to_bf16` on each result (no store);
    ///   `kernel_round_old`: the same with half's branchy
    ///   `bf16::from_f32(v).to_f32()` instead, so one run shows both.
    /// - `kernel_round_store`: the same plus the driver's `to_bf16` and
    ///   strided store into a (reused, warm) scratch.
    /// - `copy_out`: the scratch → output copy pass alone.
    /// - `alloc_zero`: allocating the zeroed scratch and output and freeing
    ///   them; each 4 KiB page is written once, so any first-touch page
    ///   faults land here, not in the store steps.
    ///
    /// The derived line gives `round_store_ms` (kernel_round_store −
    /// kernel_only), `round_ms` (kernel_round − kernel_only), `round_old_ms`
    /// (kernel_round_old − kernel_only) and `sum_parts_ms` (quantize + kernel_round_store +
    /// copy_out + alloc_zero) against `full`. Runs on a 1-worker pool pinned
    /// to the first core of the server's fast-core mask when that applies.
    /// Off the `u4 x s8` path (e.g. the Mac's scalar path) it splits the
    /// `u4 x f32` path instead (no quantize step) with 16 calls per layer.
    ///
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib
    /// bench_int4_gemm_split -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_int4_gemm_split() {
        use crate::qwen4::moe::tests::{bench_pin_mask, bench_pool};
        use std::hint::black_box;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Instant;

        const MATS: usize = 64;
        const REPS: usize = 3;
        let q8 = q8_path_active();
        let isa = detect_int4_isa();
        let calls = if q8 { 256usize } else { 16 };
        let (tile_max, row_chunk) = if q8 {
            (MAX_TILE_AVX512, 32usize)
        } else {
            let t = match isa {
                #[cfg(target_arch = "x86_64")]
                Int4Isa::Avx512Vnni | Int4Isa::Avx512 => MAX_TILE_AVX512,
                _ => MAX_TILE_AVX2,
            };
            (t, 16usize)
        };

        let (fast, why) = bench_pin_mask();
        let first = fast.map(|m| m & m.wrapping_neg());
        let pinned = Arc::new(AtomicUsize::new(0));
        let pool = bench_pool(1, first, &pinned);
        println!(
            "SPLIT_BENCH pin={} mask={} fast_mask={} reason={why} pinned_workers={}/1",
            if first.is_some() { "applied" } else { "none" },
            first.map_or("none".to_string(), |m| format!("{m:#x}")),
            fast.map_or("none".to_string(), |m| format!("{m:#x}")),
            pinned.load(Ordering::Relaxed),
        );
        println!(
            "SPLIT_BENCH isa={isa:?} q8_path_active={q8} path={} tile_max={tile_max} row_chunk={row_chunk} calls_per_layer={calls} mats={MATS} reps={REPS}",
            if q8 {
                "u4xs8"
            } else {
                "u4xf32 (not the target: no Q8 path on this host)"
            }
        );

        // Min over REPS layers of `calls` calls of `f(i)`, in ms.
        let layer_ms = |f: &mut dyn FnMut(usize)| -> f64 {
            (0..REPS)
                .map(|_| {
                    let t = Instant::now();
                    for i in 0..calls {
                        f(i);
                    }
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::INFINITY, f64::min)
        };

        let mut rng = Lcg(0x7370_6c69_745f_6265);
        for (shape, out_dim, in_dim) in [("w1", 512usize, 2048usize), ("w2", 2048, 512)] {
            let ps = in_dim / 2;
            let ss = (in_dim / INT4_GROUP_SIZE) * 2;
            let mats: Vec<(Vec<u8>, Vec<u8>)> = (0..MATS)
                .map(|_| {
                    let w: Vec<u16> = (0..out_dim * in_dim)
                        .map(|_| bf16::from_f32(rng.unit() * 0.05).to_bits())
                        .collect();
                    quantize_bf16_to_int4(&w, out_dim, in_dim)
                })
                .collect();
            for rows in [17usize, 8, 33] {
                let n = rows * out_dim;
                let tiles = token_tiles(rows, tile_max);
                let xs: Vec<Vec<f32>> = (0..MATS)
                    .map(|_| (0..rows * in_dim).map(|_| rng.unit()).collect())
                    .collect();
                let q8rows: Vec<Q8Rows> = if q8 {
                    xs.iter()
                        .map(|x| Q8Rows::quantize(x, rows, in_dim))
                        .collect()
                } else {
                    Vec::new()
                };
                let row_idx: Vec<usize> = (0..rows).collect();
                #[cfg(target_arch = "x86_64")]
                let q8s: Vec<Vec<Q8Tile>> = if q8 {
                    xs.iter()
                        .map(|x| {
                            tiles
                                .iter()
                                .map(|&(t0, b)| {
                                    Q8Tile::quantize(&x[t0 * in_dim..(t0 + b) * in_dim], in_dim, b)
                                })
                                .collect()
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                // The production tile kernel for matrix/input `j`, row `r`, tile `ti`.
                let kern = |j: usize, r: usize, ti: usize, acc: &mut [f32]| {
                    let (packed, scales) = &mats[j];
                    let p_row = &packed[r * ps..(r + 1) * ps];
                    let s_row = &scales[r * ss..(r + 1) * ss];
                    #[cfg(target_arch = "x86_64")]
                    if q8 {
                        int4_q8_dot_tile_with_isa(
                            isa,
                            p_row,
                            s_row,
                            &q8s[j][ti],
                            in_dim,
                            acc.len(),
                            acc,
                        );
                        return;
                    }
                    let (t0, b) = tiles[ti];
                    let x_tile = &xs[j][t0 * in_dim..(t0 + b) * in_dim];
                    int4_dot_tile_with_isa(isa, p_row, s_row, x_tile, in_dim, b, acc);
                };
                let mut scratch = vec![0.0f32; n];
                let mut ys = vec![0.0f32; n];

                // Sanity: kernel_round_store + copy_out is the production output.
                for j in 0..3 {
                    let mut want = vec![f32::NAN; n];
                    let (packed, scales) = &mats[j];
                    int4_gemm_raw(
                        packed, scales, out_dim, in_dim, &xs[j], rows, &mut want, true,
                    );
                    let mut sc = vec![0.0f32; n];
                    let mut got = vec![f32::NAN; n];
                    pool.install(|| {
                        split_drive::<_, SPLIT_ROUND_STORE>(
                            rows,
                            &tiles,
                            row_chunk,
                            &mut sc,
                            &|r, ti, acc| kern(j, r, ti, acc),
                        );
                        split_copy_out(&sc, &mut got, out_dim, rows, row_chunk);
                    });
                    assert_eq!(
                        bits_of(&got),
                        bits_of(&want),
                        "split vs full: {shape} rows={rows} j={j}"
                    );
                    if q8 {
                        let mut got_q8 = vec![f32::NAN; n];
                        int4_gemm_raw_q8rows(
                            packed,
                            scales,
                            out_dim,
                            in_dim,
                            &q8rows[j],
                            &row_idx,
                            &mut got_q8,
                            true,
                        );
                        assert_eq!(
                            bits_of(&got_q8),
                            bits_of(&want),
                            "q8rows vs full: {shape} rows={rows} j={j}"
                        );
                    }
                }

                let mut res: Vec<(&str, f64)> = Vec::new();
                pool.install(|| {
                    res.push((
                        "full",
                        layer_ms(&mut |i| {
                            let j = i % MATS;
                            let (packed, scales) = &mats[j];
                            let mut out = vec![0.0f32; n];
                            int4_gemm_raw(
                                packed, scales, out_dim, in_dim, &xs[j], rows, &mut out, true,
                            );
                            black_box(&out);
                        }),
                    ));
                    if q8 && shape == "w1" {
                        res.push((
                            "full_q8rows",
                            layer_ms(&mut |i| {
                                let j = i % MATS;
                                let (packed, scales) = &mats[j];
                                let mut out = vec![0.0f32; n];
                                int4_gemm_raw_q8rows(
                                    packed, scales, out_dim, in_dim, &q8rows[j], &row_idx,
                                    &mut out, true,
                                );
                                black_box(&out);
                            }),
                        ));
                    }
                    #[cfg(target_arch = "x86_64")]
                    if q8 {
                        res.push((
                            "quantize",
                            layer_ms(&mut |i| {
                                let x = &xs[i % MATS];
                                let t: Vec<Q8Tile> = tiles
                                    .par_iter()
                                    .map(|&(t0, b)| {
                                        Q8Tile::quantize(
                                            &x[t0 * in_dim..(t0 + b) * in_dim],
                                            in_dim,
                                            b,
                                        )
                                    })
                                    .collect();
                                black_box(&t);
                            }),
                        ));
                        res.push((
                            "quantize_old",
                            layer_ms(&mut |i| {
                                let x = &xs[i % MATS];
                                let t: Vec<(Vec<i8>, Vec<f32>, Vec<f32>)> = tiles
                                    .par_iter()
                                    .map(|&(t0, b)| {
                                        frozen_q8_tile_quantize(
                                            &x[t0 * in_dim..(t0 + b) * in_dim],
                                            in_dim,
                                            b,
                                        )
                                    })
                                    .collect();
                                black_box(&t);
                            }),
                        ));
                        if shape == "w1" {
                            res.push((
                                "gather",
                                layer_ms(&mut |i| {
                                    let q = &q8rows[i % MATS];
                                    let t: Vec<Q8Tile> = tiles
                                        .par_iter()
                                        .map(|&(t0, b)| q.gather(&row_idx[t0..t0 + b]))
                                        .collect();
                                    black_box(&t);
                                }),
                            ));
                        }
                    }
                    res.push((
                        "kernel_only",
                        layer_ms(&mut |i| {
                            let j = i % MATS;
                            split_drive::<_, SPLIT_KERNEL>(
                                rows,
                                &tiles,
                                row_chunk,
                                &mut scratch,
                                &|r, ti, acc| kern(j, r, ti, acc),
                            );
                        }),
                    ));
                    res.push((
                        "kernel_round",
                        layer_ms(&mut |i| {
                            let j = i % MATS;
                            split_drive::<_, SPLIT_ROUND>(
                                rows,
                                &tiles,
                                row_chunk,
                                &mut scratch,
                                &|r, ti, acc| kern(j, r, ti, acc),
                            );
                        }),
                    ));
                    res.push((
                        "kernel_round_old",
                        layer_ms(&mut |i| {
                            let j = i % MATS;
                            split_drive::<_, SPLIT_ROUND_OLD>(
                                rows,
                                &tiles,
                                row_chunk,
                                &mut scratch,
                                &|r, ti, acc| kern(j, r, ti, acc),
                            );
                        }),
                    ));
                    res.push((
                        "kernel_round_store",
                        layer_ms(&mut |i| {
                            let j = i % MATS;
                            split_drive::<_, SPLIT_ROUND_STORE>(
                                rows,
                                &tiles,
                                row_chunk,
                                &mut scratch,
                                &|r, ti, acc| kern(j, r, ti, acc),
                            );
                            black_box(&scratch);
                        }),
                    ));
                    res.push((
                        "copy_out",
                        layer_ms(&mut |_| {
                            split_copy_out(&scratch, &mut ys, out_dim, rows, row_chunk);
                            black_box(&ys);
                        }),
                    ));
                    res.push((
                        "alloc_zero",
                        layer_ms(&mut |_| {
                            let mut s = vec![0.0f32; n];
                            let mut y = vec![0.0f32; n];
                            for p in (0..n).step_by(1024) {
                                s[p] = 1.0;
                                y[p] = 1.0;
                            }
                            black_box((&s, &y));
                        }),
                    ));
                });

                let get = |name: &str| res.iter().find(|(s, _)| *s == name).map(|&(_, ms)| ms);
                let tiles_s: Vec<String> = tiles.iter().map(|&(_, b)| b.to_string()).collect();
                let full = get("full").unwrap();
                let sum_parts = get("quantize").unwrap_or(0.0)
                    + get("kernel_round_store").unwrap()
                    + get("copy_out").unwrap()
                    + get("alloc_zero").unwrap();
                for (step, ms) in &res {
                    let extra = if *step == "full" {
                        format!(" sum_parts_ms={sum_parts:.2}")
                    } else {
                        String::new()
                    };
                    println!(
                        "SPLIT_BENCH shape={shape} out={out_dim} in={in_dim} rows={rows} tiles={} step={step} ms={ms:.2} per_call_us={:.2}{extra}",
                        tiles_s.join(","),
                        ms * 1e3 / calls as f64,
                    );
                }
                let kernel_only = get("kernel_only").unwrap();
                let round_store = get("kernel_round_store").unwrap() - kernel_only;
                let round = get("kernel_round").unwrap() - kernel_only;
                let round_old = get("kernel_round_old").unwrap() - kernel_only;
                println!(
                    "SPLIT_BENCH shape={shape} out={out_dim} in={in_dim} rows={rows} step=derived round_store_ms={round_store:.2} round_ms={round:.2} round_old_ms={round_old:.2} sum_parts_ms={sum_parts:.2} full_ms={full:.2} residual_ms={:.2}",
                    full - sum_parts
                );
            }
        }
    }

    // ---- int4 GEMM unpack-reuse driver ---------------------------------

    /// `int4_q8_gemm_unpack_reuse` must equal the `gemm_weights_outer` path it
    /// replaces for large batches, bit for bit, on every AVX2 / AVX-VNNI ISA
    /// the host has, below and above `UNPACK_REUSE_MIN_TILES`; and
    /// `int4_gemm_raw` itself (detected ISA, when the `u4 x s8` path is
    /// active) must equal the `gemm_weights_outer` path on the same cases.
    #[test]
    fn int4_gemm_unpack_reuse_matches_weights_outer_bitwise() {
        #[cfg(target_arch = "x86_64")]
        unpack_reuse::check_bitwise();
        #[cfg(not(target_arch = "x86_64"))]
        eprintln!("int4_gemm_unpack_reuse_matches_weights_outer_bitwise: skipped (not x86_64)");
    }

    /// Times the `u4 x s8` path of `int4_gemm_raw` with the ISA forced to
    /// AVX-VNNI when the host has it, else AVX2: `step=old` runs
    /// `gemm_weights_outer` with the tile kernel, `step=new` runs
    /// `int4_q8_gemm_unpack_reuse`, both after the same per-tile quantize.
    /// Cases:
    ///
    /// - the model's int4 shell projections (GDN in_proj_qkv / in_proj_z /
    ///   out_proj, QSA q / k / v / o_proj, shared expert wg / wu / wd), sized
    ///   from `$CASCADIA_QWEN4_EXPORT`'s manifest as the loader sizes them, at
    ///   547 rows, 4 calls over 4 distinct matrices (shapes shared by several
    ///   projections run once, named `a+b`);
    /// - the routed expert w2 (out 2048, in 512) at 64 and 128 rows, 256 calls
    ///   over 64 matrices;
    /// - a synthetic 2048x2048 projection at 547 rows, 8 calls over 8
    ///   matrices, as the prototype measured.
    ///
    /// Each step's time is the min of 3 layers (fresh zeroed output per
    /// call), on a 1-worker pool pinned to the first fast core when that
    /// applies; old and new are asserted bit-identical once per case.
    ///
    /// `CASCADIA_QWEN4_EXPORT=<export dir> cargo test --release -p
    /// cascadia-engine-sparse-moe --lib bench_int4_unpack_reuse -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_int4_unpack_reuse() {
        #[cfg(target_arch = "x86_64")]
        unpack_reuse::bench();
        #[cfg(not(target_arch = "x86_64"))]
        eprintln!("bench_int4_unpack_reuse: skipped (not x86_64)");
    }

    #[cfg(target_arch = "x86_64")]
    mod unpack_reuse {
        use super::*;

        /// `int4_gemm_raw`'s per-tile quantize, verbatim.
        fn quantize_tiles(
            xs: &[f32],
            rows: usize,
            in_dim: usize,
        ) -> (Vec<(usize, usize)>, Vec<Q8Tile>) {
            let tiles = token_tiles(rows, MAX_TILE_AVX512);
            let q8s: Vec<Q8Tile> = tiles
                .par_iter()
                .map(|&(t0, b)| Q8Tile::quantize(&xs[t0 * in_dim..(t0 + b) * in_dim], in_dim, b))
                .collect();
            (tiles, q8s)
        }

        fn check_shapes(
            packed: &[u8],
            scales: &[u8],
            out_dim: usize,
            in_dim: usize,
            xs: &[f32],
            rows: usize,
            ys: &[f32],
        ) {
            assert!(in_dim > 0 && in_dim.is_multiple_of(INT4_GROUP_SIZE));
            assert_eq!(packed.len(), out_dim * (in_dim / 2));
            assert_eq!(scales.len(), out_dim * (in_dim / INT4_GROUP_SIZE) * 2);
            assert_eq!(xs.len(), rows * in_dim);
            assert_eq!(ys.len(), rows * out_dim);
        }

        /// The `gemm_weights_outer` path of `int4_gemm_raw`'s `u4 x s8`
        /// branch (row_chunk 32, `int4_q8_dot_tile_with_isa`) with the ISA
        /// forced, for any row count.
        #[allow(clippy::too_many_arguments)]
        pub(super) fn old_forced(
            isa: Int4Isa,
            packed: &[u8],
            scales: &[u8],
            out_dim: usize,
            in_dim: usize,
            xs: &[f32],
            rows: usize,
            ys: &mut [f32],
            round_bf16: bool,
        ) {
            check_shapes(packed, scales, out_dim, in_dim, xs, rows, ys);
            let ps = in_dim / 2;
            let ss = (in_dim / INT4_GROUP_SIZE) * 2;
            let (tiles, q8s) = quantize_tiles(xs, rows, in_dim);
            gemm_weights_outer(out_dim, rows, &tiles, 32, ys, round_bf16, |r, ti, acc| {
                let p_row = &packed[r * ps..(r + 1) * ps];
                let s_row = &scales[r * ss..(r + 1) * ss];
                int4_q8_dot_tile_with_isa(isa, p_row, s_row, &q8s[ti], in_dim, acc.len(), acc);
            });
        }

        /// `int4_q8_gemm_unpack_reuse` with the ISA forced, for any row count
        /// (production runs it only from `UNPACK_REUSE_MIN_TILES` tiles).
        #[allow(clippy::too_many_arguments)]
        pub(super) fn new_forced(
            isa: Int4Isa,
            packed: &[u8],
            scales: &[u8],
            out_dim: usize,
            in_dim: usize,
            xs: &[f32],
            rows: usize,
            ys: &mut [f32],
            round_bf16: bool,
        ) {
            check_shapes(packed, scales, out_dim, in_dim, xs, rows, ys);
            let (tiles, q8s) = quantize_tiles(xs, rows, in_dim);
            int4_q8_gemm_unpack_reuse(
                isa, packed, scales, out_dim, in_dim, rows, &tiles, &q8s, ys, round_bf16,
            );
        }

        /// `Int4Isa` has no `PartialEq`.
        fn same_isa(a: Int4Isa, b: Int4Isa) -> bool {
            std::mem::discriminant(&a) == std::mem::discriminant(&b)
        }

        /// The ISAs with an unpacked tile kernel that this host has.
        fn reuse_isas() -> Vec<Int4Isa> {
            host_q8_isas()
                .into_iter()
                .filter(|i| matches!(i, Int4Isa::Avx2 | Int4Isa::AvxVnni))
                .collect()
        }

        /// Random int4 weights with some all-zero groups and some zero or
        /// large (~1e4) bf16 scales.
        fn weights(rng: &mut Lcg, out_dim: usize, in_dim: usize) -> (Vec<u8>, Vec<u8>) {
            let ng = in_dim / INT4_GROUP_SIZE;
            let mut packed = rng.bytes(out_dim * in_dim / 2);
            let mut scales = rng.scales(out_dim * ng);
            for i in 0..out_dim * ng {
                match rng.next_u64() % 23 {
                    0 => packed[i * 16..(i + 1) * 16].fill(0),
                    1 => scales[i * 2..i * 2 + 2].copy_from_slice(&bf16::ZERO.to_le_bytes()),
                    2 => {
                        let s = bf16::from_f32(1.0e4 * rng.unit());
                        scales[i * 2..i * 2 + 2].copy_from_slice(&s.to_le_bytes());
                    }
                    _ => {}
                }
            }
            (packed, scales)
        }

        /// [`Lcg::activations`] (magnitudes 1e-3..1e5 plus a 3e6 spike) with
        /// some all-zero 32-groups.
        fn inputs(rng: &mut Lcg, rows: usize, in_dim: usize) -> Vec<f32> {
            let mut xs = rng.activations(rows * in_dim);
            for grp in xs.chunks_mut(INT4_GROUP_SIZE) {
                if rng.next_u64().is_multiple_of(13) {
                    grp.fill(0.0);
                }
            }
            xs
        }

        pub(super) fn check_bitwise() {
            const NAME: &str = "int4_gemm_unpack_reuse_matches_weights_outer_bitwise";
            let isas = reuse_isas();
            if isas.is_empty() {
                eprintln!("{NAME}: skipped (no AVX2+FMA on this host)");
                return;
            }
            let detected = detect_int4_isa();
            let q8 = q8_path_active();
            let mut rng = Lcg(0x7265_7573_655f_7031);
            let (mut checked, mut prod_checked) = (0usize, 0usize);
            for (out_dim, in_dim) in [
                (512usize, 2048usize),
                (2048, 512),
                (256, 2048),
                (2048, 4096),
                // Not a multiple of 32: the last row chunk has 16 rows.
                (80, 512),
            ] {
                let (packed, scales) = weights(&mut rng, out_dim, in_dim);
                // Tiles of 8: 1, 1, 5, 7 | 8, 8, 13, 17, 69 (threshold 8).
                for rows in [1usize, 8, 33, 56, 57, 64, 100, 129, 547] {
                    let xs = inputs(&mut rng, rows, in_dim);
                    let n = rows * out_dim;
                    for round in [false, true] {
                        let ctx = format!("out={out_dim} in={in_dim} rows={rows} round={round}");
                        let mut want_detected = None;
                        for &isa in &isas {
                            let mut want = vec![f32::NAN; n];
                            old_forced(
                                isa, &packed, &scales, out_dim, in_dim, &xs, rows, &mut want, round,
                            );
                            let mut got = vec![f32::NAN; n];
                            new_forced(
                                isa, &packed, &scales, out_dim, in_dim, &xs, rows, &mut got, round,
                            );
                            assert_eq!(
                                bits_of(&got),
                                bits_of(&want),
                                "new vs old: isa={isa:?} {ctx}"
                            );
                            checked += 1;
                            if same_isa(isa, detected) {
                                want_detected = Some(want);
                            }
                        }
                        if q8 {
                            let want = want_detected.unwrap_or_else(|| {
                                let mut w = vec![f32::NAN; n];
                                old_forced(
                                    detected, &packed, &scales, out_dim, in_dim, &xs, rows, &mut w,
                                    round,
                                );
                                w
                            });
                            let mut real = vec![f32::NAN; n];
                            int4_gemm_raw(
                                &packed, &scales, out_dim, in_dim, &xs, rows, &mut real, round,
                            );
                            assert_eq!(
                                bits_of(&real),
                                bits_of(&want),
                                "int4_gemm_raw vs old: isa={detected:?} {ctx}"
                            );
                            prod_checked += 1;
                        }
                    }
                }
            }
            eprintln!(
                "{NAME}: {checked} new-vs-old cases and {prod_checked} int4_gemm_raw cases bit-identical, isas={isas:?} detected={detected:?} q8_path_active={q8}"
            );
        }

        /// The model's int4 shell projection shapes `(names, out, in)`, from
        /// `$CASCADIA_QWEN4_EXPORT`'s manifest, sized exactly as
        /// `load_stage_model_with_quant` (qwen4/loader.rs) sizes them;
        /// projections sharing a shape are merged (`a+b`). `Err` is the skip
        /// reason.
        fn real_shapes() -> Result<Vec<(String, usize, usize)>, String> {
            let dir = std::env::var_os("CASCADIA_QWEN4_EXPORT")
                .ok_or_else(|| "CASCADIA_QWEN4_EXPORT_unset".to_string())?;
            let m = crate::qwen4::loader::read_manifest(std::path::Path::new(&dir))
                .map_err(|e| format!("manifest_unreadable error={e}"))?;
            let h = m.hidden_size;
            let qkv_dim = m.linear_num_key_heads * m.linear_key_head_dim * 2
                + m.linear_num_value_heads * m.linear_value_head_dim;
            let v_dim = m.linear_num_value_heads * m.linear_value_head_dim;
            let q_out = m.num_attention_heads * 2 * m.head_dim;
            let kv_out = m.num_key_value_heads * m.head_dim;
            let o_in = m.num_attention_heads * m.head_dim;
            let sh = m.shared_expert_intermediate_size;
            let named = [
                ("gdn_in_proj_qkv", qkv_dim, h),
                ("gdn_in_proj_z", v_dim, h),
                ("gdn_out_proj", h, v_dim),
                ("qsa_q_proj", q_out, h),
                ("qsa_k_proj", kv_out, h),
                ("qsa_v_proj", kv_out, h),
                ("qsa_o_proj", h, o_in),
                ("shared_wg", sh, h),
                ("shared_wu", sh, h),
                ("shared_wd", h, sh),
            ];
            let mut shapes: Vec<(String, usize, usize)> = Vec::new();
            for (name, out_dim, in_dim) in named {
                if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(INT4_GROUP_SIZE) {
                    return Err(format!("not_int4 shape={name} out={out_dim} in={in_dim}"));
                }
                match shapes.iter_mut().find(|s| (s.1, s.2) == (out_dim, in_dim)) {
                    Some(s) => {
                        s.0.push('+');
                        s.0.push_str(name);
                    }
                    None => shapes.push((name.to_string(), out_dim, in_dim)),
                }
            }
            Ok(shapes)
        }

        pub(super) fn bench() {
            use crate::qwen4::moe::tests::{bench_pin_mask, bench_pool};
            use std::hint::black_box;
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Arc;
            use std::time::Instant;

            const REPS: usize = 3;
            let isas = reuse_isas();
            let Some(&isa) = isas
                .iter()
                .find(|i| matches!(i, Int4Isa::AvxVnni))
                .or(isas.first())
            else {
                println!("REUSE_BENCH skipped: no AVX2+FMA on this host");
                return;
            };

            let (fast, why) = bench_pin_mask();
            let first = fast.map(|m| m & m.wrapping_neg());
            let pinned = Arc::new(AtomicUsize::new(0));
            let pool = bench_pool(1, first, &pinned);
            println!(
                "REUSE_BENCH pin={} mask={} fast_mask={} reason={why} pinned_workers={}/1",
                if first.is_some() { "applied" } else { "none" },
                first.map_or("none".to_string(), |m| format!("{m:#x}")),
                fast.map_or("none".to_string(), |m| format!("{m:#x}")),
                pinned.load(Ordering::Relaxed),
            );
            println!(
                "REUSE_BENCH isa={isa:?} detected={:?} q8_path_active={} min_tiles={UNPACK_REUSE_MIN_TILES} reps={REPS}",
                detect_int4_isa(),
                q8_path_active(),
            );

            // (shape, out, in, row counts, distinct matrices, calls per layer)
            let mut cases: Vec<(String, usize, usize, Vec<usize>, usize, usize)> = Vec::new();
            match real_shapes() {
                Ok(shapes) => {
                    for (name, out_dim, in_dim) in shapes {
                        cases.push((name, out_dim, in_dim, vec![547], 4, 4));
                    }
                }
                Err(reason) => println!("REUSE_BENCH real_shapes=skipped reason={reason}"),
            }
            cases.push(("expert_w2".into(), 2048, 512, vec![64, 128], 64, 256));
            cases.push(("synthetic_proj".into(), 2048, 2048, vec![547], 8, 8));

            let mut rng = Lcg(0x7265_7573_655f_6265);
            for (shape, out_dim, in_dim, row_set, mats_n, calls) in cases {
                let ng = in_dim / INT4_GROUP_SIZE;
                let mats: Vec<(Vec<u8>, Vec<u8>)> = (0..mats_n)
                    .map(|_| {
                        let packed = rng.bytes(out_dim * in_dim / 2);
                        let scales: Vec<u8> = (0..out_dim * ng)
                            .flat_map(|_| bf16::from_f32(rng.unit() * 0.01).to_le_bytes())
                            .collect();
                        (packed, scales)
                    })
                    .collect();
                for rows in row_set {
                    let n = rows * out_dim;
                    let xs: Vec<Vec<f32>> = (0..mats_n)
                        .map(|_| (0..rows * in_dim).map(|_| rng.unit()).collect())
                        .collect();
                    let run = |new: bool, j: usize, out: &mut [f32]| {
                        let (packed, scales) = &mats[j];
                        let f = if new { new_forced } else { old_forced };
                        f(
                            isa, packed, scales, out_dim, in_dim, &xs[j], rows, out, true,
                        );
                    };
                    let mut res: Vec<(&str, f64)> = Vec::new();
                    pool.install(|| {
                        let mut old = vec![f32::NAN; n];
                        let mut new = vec![f32::NAN; n];
                        run(false, 0, &mut old);
                        run(true, 0, &mut new);
                        assert_eq!(
                            bits_of(&new),
                            bits_of(&old),
                            "new vs old: {shape} rows={rows}"
                        );
                        for (step, is_new) in [("old", false), ("new", true)] {
                            let ms = (0..REPS)
                                .map(|_| {
                                    let t = Instant::now();
                                    for i in 0..calls {
                                        let mut out = vec![0.0f32; n];
                                        run(is_new, i % mats_n, &mut out);
                                        black_box(&out);
                                    }
                                    t.elapsed().as_secs_f64() * 1e3
                                })
                                .fold(f64::INFINITY, f64::min);
                            res.push((step, ms));
                        }
                    });
                    for &(step, ms) in &res {
                        println!(
                            "REUSE_BENCH isa={isa:?} shape={shape} out={out_dim} in={in_dim} rows={rows} step={step} ms={ms:.2} per_call_us={:.2}",
                            ms * 1e3 / calls as f64
                        );
                    }
                    println!(
                        "REUSE_BENCH isa={isa:?} shape={shape} out={out_dim} in={in_dim} rows={rows} step=derived speedup={:.3}",
                        res[0].1 / res[1].1
                    );
                }
            }
        }
    }

    /// `bf16_gemm_convert_once` (below) must equal `bf16_gemm_raw` bit for
    /// bit on AVX2+FMA: the HC mix's down (256x8192) and up (8192x256)
    /// shapes, the router (256x2048), and 80x520 (a 16-row partial last
    /// chunk and an `in_dim % 8` scalar tail), at 1 to 547 rows, rounded and
    /// not.
    #[test]
    fn bf16_gemm_convert_once_matches_raw_bitwise() {
        #[cfg(target_arch = "x86_64")]
        bf16_convert_once::check_bitwise();
        #[cfg(not(target_arch = "x86_64"))]
        eprintln!("bf16_gemm_convert_once_matches_raw_bitwise: skipped (not x86_64)");
    }

    /// Times the batched HC mix's two bf16 multiplies (down: out 256, in
    /// 8192; up: out 8192, in 256) and the router (256x2048) at 547 rows:
    /// `step=current` is `bf16_gemm_raw`, `step=convert_once` widens each
    /// 16-row weight chunk to f32 once and reuses it across token tiles.
    /// Each step's `ms` is the min of 5 layers of 4 calls over 4 distinct
    /// matrices (fresh zeroed output per call), on a 1-worker pool pinned to
    /// the first fast core and a 4-worker pool pinned to the fast cores, when
    /// that applies. `step=share` gives the down / up per-call split.
    ///
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib
    /// bench_bf16_mix_split -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_bf16_mix_split() {
        #[cfg(target_arch = "x86_64")]
        bf16_convert_once::bench();
        #[cfg(not(target_arch = "x86_64"))]
        eprintln!("bench_bf16_mix_split: skipped (not x86_64)");
    }

    #[cfg(target_arch = "x86_64")]
    mod bf16_convert_once {
        use super::*;

        const ROW_CHUNK: usize = 16;

        fn has_avx2_fma() -> bool {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        }

        /// Widens bf16 `src` to f32 `dst` exactly (`bits << 16`), the same
        /// widening `bf16_dot_tile_avx2_k` does per 8 weights.
        #[target_feature(enable = "avx2")]
        unsafe fn widen_avx2(src: &[u16], dst: &mut [f32]) {
            use core::arch::x86_64::*;
            assert_eq!(src.len(), dst.len());
            let n = src.len();
            let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
            let mut i = 0;
            while i + 8 <= n {
                let v =
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(sp.add(i).cast())), 16);
                _mm256_storeu_ps(dp.add(i), _mm256_castsi256_ps(v));
                i += 8;
            }
            for (d, &s) in dst[i..].iter_mut().zip(&src[i..]) {
                *d = f32::from_bits((s as u32) << 16);
            }
        }

        /// `bf16_dot_tile_avx2_k` with the weights read from an f32 row that
        /// holds the exactly widened bf16 values: same op order, so same bits.
        #[target_feature(enable = "avx2,fma")]
        unsafe fn bf16_dot_tile_f32w_avx2_k<const B: usize>(
            w_row: &[f32],
            x_tile: &[f32],
            in_dim: usize,
            out: &mut [f32],
        ) {
            use core::arch::x86_64::*;
            let mut a = [_mm256_setzero_ps(); B];
            let mut c = [_mm256_setzero_ps(); B];
            let wp = w_row.as_ptr();
            let xp = x_tile.as_ptr();
            let mut i = 0;
            while i + 16 <= in_dim {
                let w0 = _mm256_loadu_ps(wp.add(i));
                let w1 = _mm256_loadu_ps(wp.add(i + 8));
                for k in 0..B {
                    let xk = xp.add(k * in_dim + i);
                    a[k] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xk), a[k]);
                    c[k] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xk.add(8)), c[k]);
                }
                i += 16;
            }
            if i + 8 <= in_dim {
                let w0 = _mm256_loadu_ps(wp.add(i));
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
                    total += w_row[col] * x_tile[k * in_dim + col];
                }
                out[k] = total;
            }
        }

        /// `bf16_gemm_raw` on AVX2+FMA (4-token tiles, 16-row chunks, the
        /// `gemm_weights_outer` scratch layout, store and copy-out), except
        /// that each row chunk's bf16 weights are widened to f32 once, into a
        /// buffer reused per rayon job, and every tile reads them from there.
        /// Panics without AVX2+FMA.
        pub(super) fn bf16_gemm_convert_once(
            w: &[u16],
            out_dim: usize,
            in_dim: usize,
            xs: &[f32],
            rows: usize,
            ys: &mut [f32],
            round_bf16: bool,
        ) {
            assert!(has_avx2_fma(), "bf16_gemm_convert_once needs AVX2+FMA");
            assert_eq!(w.len(), out_dim * in_dim);
            assert_eq!(xs.len(), rows * in_dim);
            assert_eq!(ys.len(), rows * out_dim);
            if out_dim == 0 || rows == 0 {
                return;
            }
            let tiles = token_tiles(rows, MAX_TILE_AVX2);
            let mut scratch = vec![0.0f32; out_dim * rows];
            scratch
                .par_chunks_mut(ROW_CHUNK * rows)
                .enumerate()
                .for_each_init(
                    || vec![0.0f32; ROW_CHUNK * in_dim],
                    |wf, (ci, dst)| {
                        let r0 = ci * ROW_CHUNK;
                        let n_here = dst.len() / rows;
                        let wf = &mut wf[..n_here * in_dim];
                        // SAFETY: AVX2 checked above; equal lengths asserted inside.
                        unsafe { widen_avx2(&w[r0 * in_dim..(r0 + n_here) * in_dim], wf) };
                        let mut acc = [0.0f32; MAX_TILE_AVX2];
                        for &(t0, b) in &tiles {
                            let x_tile = &xs[t0 * in_dim..(t0 + b) * in_dim];
                            for off in 0..n_here {
                                let w_row = &wf[off * in_dim..(off + 1) * in_dim];
                                let out = &mut acc[..b];
                                // SAFETY: AVX2+FMA checked above; lengths validated.
                                unsafe {
                                    match b {
                                        1 => bf16_dot_tile_f32w_avx2_k::<1>(
                                            w_row, x_tile, in_dim, out,
                                        ),
                                        2 => bf16_dot_tile_f32w_avx2_k::<2>(
                                            w_row, x_tile, in_dim, out,
                                        ),
                                        3 => bf16_dot_tile_f32w_avx2_k::<3>(
                                            w_row, x_tile, in_dim, out,
                                        ),
                                        4 => bf16_dot_tile_f32w_avx2_k::<4>(
                                            w_row, x_tile, in_dim, out,
                                        ),
                                        _ => unreachable!(),
                                    }
                                }
                                for k in 0..b {
                                    dst[(t0 + k) * n_here + off] =
                                        if round_bf16 { to_bf16(acc[k]) } else { acc[k] };
                                }
                            }
                        }
                    },
                );
            let n_chunks = out_dim.div_ceil(ROW_CHUNK);
            ys.par_chunks_mut(out_dim)
                .enumerate()
                .for_each(|(t, y_row)| {
                    for ci in 0..n_chunks {
                        let r0 = ci * ROW_CHUNK;
                        let n_here = ROW_CHUNK.min(out_dim - r0);
                        let src = &scratch[r0 * rows + t * n_here..r0 * rows + (t + 1) * n_here];
                        y_row[r0..r0 + n_here].copy_from_slice(src);
                    }
                });
        }

        /// Random bf16 weights: `to_bf16` of uniform values times `scale`.
        fn weights(rng: &mut Lcg, n: usize, scale: f32) -> Vec<u16> {
            (0..n)
                .map(|_| bf16::from_f32(rng.unit() * scale).to_bits())
                .collect()
        }

        pub(super) fn check_bitwise() {
            const NAME: &str = "bf16_gemm_convert_once_matches_raw_bitwise";
            if !has_avx2_fma() {
                eprintln!("{NAME}: skipped (no AVX2+FMA on this host)");
                return;
            }
            let mut rng = Lcg(0x6266_3136_5f63_6f31);
            let mut checked = 0usize;
            for (out_dim, in_dim) in [(256usize, 8192usize), (8192, 256), (256, 2048), (80, 520)] {
                let w = weights(&mut rng, out_dim * in_dim, 0.05);
                for rows in [1usize, 3, 4, 5, 17, 64, 547] {
                    let xs = rng.activations(rows * in_dim);
                    let n = rows * out_dim;
                    for round in [false, true] {
                        let mut want = vec![f32::NAN; n];
                        bf16_gemm_raw(&w, out_dim, in_dim, &xs, rows, &mut want, round);
                        let mut got = vec![f32::NAN; n];
                        bf16_gemm_convert_once(&w, out_dim, in_dim, &xs, rows, &mut got, round);
                        assert_eq!(
                            bits_of(&got),
                            bits_of(&want),
                            "convert_once vs raw: out={out_dim} in={in_dim} rows={rows} round={round}"
                        );
                        checked += 1;
                    }
                }
            }
            eprintln!("{NAME}: {checked} cases bit-identical");
        }

        pub(super) fn bench() {
            use crate::qwen4::moe::tests::{bench_pin_mask, bench_pool};
            use std::hint::black_box;
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Arc;
            use std::time::Instant;

            const ROWS: usize = 547;
            const MATS: usize = 4;
            const CALLS: usize = 4;
            const REPS: usize = 5;
            if !has_avx2_fma() {
                println!("BF16_BENCH skipped: no AVX2+FMA on this host");
                return;
            }
            let (fast, why) = bench_pin_mask();
            let cases = [
                ("down", 256usize, 8192usize),
                ("up", 8192, 256),
                ("router", 256, 2048),
            ];

            let mut rng = Lcg(0x6266_3136_5f62_656e);
            /// (shape, out, in, weights per matrix, inputs per matrix)
            type Case = (&'static str, usize, usize, Vec<Vec<u16>>, Vec<Vec<f32>>);
            let data: Vec<Case> = cases
                .iter()
                .map(|&(shape, out_dim, in_dim)| {
                    let ws = (0..MATS)
                        .map(|_| weights(&mut rng, out_dim * in_dim, 0.05))
                        .collect();
                    let xs = (0..MATS)
                        .map(|_| {
                            (0..ROWS * in_dim)
                                .map(|_| to_bf16(rng.unit() * 3.0))
                                .collect()
                        })
                        .collect();
                    (shape, out_dim, in_dim, ws, xs)
                })
                .collect();

            for threads in [1usize, 4] {
                let mask = if threads == 1 {
                    fast.map(|m| m & m.wrapping_neg())
                } else {
                    fast
                };
                let pinned = Arc::new(AtomicUsize::new(0));
                let pool = bench_pool(threads, mask, &pinned);
                println!(
                    "BF16_BENCH threads={threads} pin={} mask={} fast_mask={} reason={why} pinned_workers={}/{threads} rows={ROWS} mats={MATS} calls_per_layer={CALLS} reps={REPS}",
                    if mask.is_some() { "applied" } else { "none" },
                    mask.map_or("none".to_string(), |m| format!("{m:#x}")),
                    fast.map_or("none".to_string(), |m| format!("{m:#x}")),
                    pinned.load(Ordering::Relaxed),
                );
                let mut per_call_ms: Vec<(&str, f64)> = Vec::new();
                for (shape, out_dim, in_dim, ws, xs) in &data {
                    let (shape, out_dim, in_dim) = (*shape, *out_dim, *in_dim);
                    let n = ROWS * out_dim;
                    let run = |once: bool, j: usize, out: &mut [f32]| {
                        let f = if once {
                            bf16_gemm_convert_once
                        } else {
                            bf16_gemm_raw
                        };
                        f(&ws[j], out_dim, in_dim, &xs[j], ROWS, out, true);
                    };
                    let mut res: Vec<(&str, f64)> = Vec::new();
                    pool.install(|| {
                        let mut cur = vec![f32::NAN; n];
                        let mut once = vec![f32::NAN; n];
                        run(false, 0, &mut cur);
                        run(true, 0, &mut once);
                        assert_eq!(
                            bits_of(&once),
                            bits_of(&cur),
                            "convert_once vs current: threads={threads} {shape}"
                        );
                        for (step, is_once) in [("current", false), ("convert_once", true)] {
                            let ms = (0..REPS)
                                .map(|_| {
                                    let t = Instant::now();
                                    for i in 0..CALLS {
                                        let mut out = vec![0.0f32; n];
                                        run(is_once, i % MATS, &mut out);
                                        black_box(&out);
                                    }
                                    t.elapsed().as_secs_f64() * 1e3
                                })
                                .fold(f64::INFINITY, f64::min);
                            res.push((step, ms));
                        }
                    });
                    for &(step, ms) in &res {
                        println!(
                            "BF16_BENCH threads={threads} shape={shape} out={out_dim} in={in_dim} rows={ROWS} step={step} ms={ms:.2} per_call_us={:.2}",
                            ms * 1e3 / CALLS as f64
                        );
                    }
                    println!(
                        "BF16_BENCH threads={threads} shape={shape} out={out_dim} in={in_dim} rows={ROWS} step=derived speedup={:.3}",
                        res[0].1 / res[1].1
                    );
                    per_call_ms.push((shape, res[0].1 / CALLS as f64));
                }
                let get = |s: &str| {
                    per_call_ms
                        .iter()
                        .find(|p| p.0 == s)
                        .map_or(f64::NAN, |p| p.1)
                };
                let (down, up) = (get("down"), get("up"));
                println!(
                    "BF16_BENCH threads={threads} rows={ROWS} step=share down_ms={down:.3} up_ms={up:.3} down_pct={:.1} (current, per call)",
                    100.0 * down / (down + up)
                );
            }
        }
    }
}
