//! Prefill-only inter-stage pipeline activation compression (`int8_rot_had128`, `int4_rot_had128`).
//!
//! Block-128 deterministic Rademacher sign flip + normalized Fast Walsh-Hadamard Transform
//! (FWHT, AVX2 on x86_64 with bit-identical portable scalar fallback) + symmetric INT8 or INT4
//! with per-128-block FP16 scale. Position 0 (BOS / attention sink) travels verbatim to guarantee
//! zero sink perturbation.
//!
//! Zero external crate dependencies: pure-Rust IEEE-754 `f32 <-> f16` conversions match the wire
//! format cleanly across all targets.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use crate::{DType, MAX_TENSOR_BYTES};

/// Block width for per-block Rademacher + FWHT rotation and quantization scaling.
pub const HAD128_BLOCK: usize = 128;
/// Encoded bytes per 128-element INT8 block: 2-byte FP16 scale + 128 signed INT8 values.
pub const HAD128_BLOCK_BYTES: usize = 2 + HAD128_BLOCK;
/// Encoded bytes per 128-element INT4 block: 2-byte FP16 scale + 64 packed nibble bytes
/// (two symmetric signed INT4 values in `[-7, 7]` per byte).
pub const HAD128_INT4_BLOCK_BYTES: usize = 2 + HAD128_BLOCK / 2;
/// Minimum sequence length (`dim1`) for prefill activation compression; decode (`S=1`) and short
/// prompts stay raw unconditionally.
pub const MIN_PREFILL_SEQ_LEN: u32 = 64;

/// Wire-only `dtype_code` values for compressed activation tensors. An older peer's
/// `DType::from_code` maps unknown codes to `F32` and rejects the frame on `payload_len != raw_len`
/// (`TransportError::MalformedFrame`).
///
/// The byte format behind codes 16/17/18/19 is frozen once released (pinned by the
/// `wire_format_golden_vectors` test). Any change to signs, seed, scale encoding, rounding,
/// nibble order or layout must use a new code: an old receiver's length check would accept a
/// same-length frame in the changed format and misdecode it silently.
pub(crate) const WIRE_DTYPE_F16_INT8_ROT_HAD128: u32 = 16;
pub(crate) const WIRE_DTYPE_F32_INT8_ROT_HAD128: u32 = 17;
/// Wire-only `dtype_code` values for `int4_rot_had128`-compressed tensors.
pub(crate) const WIRE_DTYPE_F16_INT4_ROT_HAD128: u32 = 18;
pub(crate) const WIRE_DTYPE_F32_INT4_ROT_HAD128: u32 = 19;

/// Minimum FP16 scale clamp (`~1e-6`, representable as finite positive normal/subnormal in FP16).
const SCALE_MIN: f32 = 1.0e-6;
/// Fixed seed mixed with `block_idx` for deterministic Rademacher signs (no seed sent on wire).
const SIGN_SEED_BASE: u64 = 0x517c_c1b7_2722_0a95;

/// Pipeline activation wire compression policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum ActivationCompression {
    #[default]
    Raw = 0,
    Int8RotHad128 = 1,
    Int4RotHad128 = 2,
}

impl ActivationCompression {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "raw" | "none" | "off" => Some(Self::Raw),
            "int8_rot_had128" => Some(Self::Int8RotHad128),
            "int4_rot_had128" => Some(Self::Int4RotHad128),
            _ => None,
        }
    }

    pub(crate) fn block_bytes(self) -> Option<usize> {
        match self {
            Self::Raw => None,
            Self::Int8RotHad128 => Some(HAD128_BLOCK_BYTES),
            Self::Int4RotHad128 => Some(HAD128_INT4_BLOCK_BYTES),
        }
    }

    fn wire_code(self, dtype: DType) -> Option<u32> {
        match (self, dtype) {
            (Self::Int8RotHad128, DType::F16) => Some(WIRE_DTYPE_F16_INT8_ROT_HAD128),
            (Self::Int8RotHad128, DType::F32) => Some(WIRE_DTYPE_F32_INT8_ROT_HAD128),
            (Self::Int4RotHad128, DType::F16) => Some(WIRE_DTYPE_F16_INT4_ROT_HAD128),
            (Self::Int4RotHad128, DType::F32) => Some(WIRE_DTYPE_F32_INT4_ROT_HAD128),
            _ => None,
        }
    }
}

/// Process-wide config override (0 = unset -> check cached env -> default Raw; 1 = Raw;
/// 2 = Int8RotHad128; 3 = Int4RotHad128).
static ACTIVATION_COMPRESSION_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// Cached parse of `CASCADIA_ACTIVATION_COMPRESSION` so hot send paths never call `std::env::var`.
static ACTIVATION_COMPRESSION_ENV: OnceLock<ActivationCompression> = OnceLock::new();

/// Programmatic override of the inter-stage activation compression mode, for tests and
/// embedders; takes precedence over `CASCADIA_ACTIVATION_COMPRESSION`. There is no node-config
/// key for it yet. Pass `None` to clear the override back to env/default.
pub fn set_activation_compression(mode: Option<ActivationCompression>) {
    let v = match mode {
        None => 0,
        Some(ActivationCompression::Raw) => 1,
        Some(ActivationCompression::Int8RotHad128) => 2,
        Some(ActivationCompression::Int4RotHad128) => 3,
    };
    ACTIVATION_COMPRESSION_OVERRIDE.store(v, Ordering::Relaxed);
}

/// Effective inter-stage activation compression mode: config override >
/// cached `CASCADIA_ACTIVATION_COMPRESSION` > `Raw` (default).
pub fn activation_compression() -> ActivationCompression {
    match ACTIVATION_COMPRESSION_OVERRIDE.load(Ordering::Relaxed) {
        1 => ActivationCompression::Raw,
        2 => ActivationCompression::Int8RotHad128,
        3 => ActivationCompression::Int4RotHad128,
        _ => *ACTIVATION_COMPRESSION_ENV.get_or_init(|| {
            match std::env::var("CASCADIA_ACTIVATION_COMPRESSION") {
                Ok(v) => match ActivationCompression::parse(&v) {
                    Some(ActivationCompression::Int8RotHad128) => {
                        tracing::info!(
                            mode = "int8_rot_had128",
                            wire_dtype_codes = "16,17",
                            in_host_links = "raw",
                            "CASCADIA_ACTIVATION_COMPRESSION: inter-stage prefill hidden states \
                             are lossily compressed; every downstream rank must run a build that \
                             decodes wire dtype codes 16/17 (an older peer drops the link with \
                             MalformedFrame); loopback/UDS links stay raw; changing this needs a \
                             process restart"
                        );
                        ActivationCompression::Int8RotHad128
                    }
                    Some(ActivationCompression::Int4RotHad128) => {
                        tracing::info!(
                            mode = "int4_rot_had128",
                            wire_dtype_codes = "18,19",
                            in_host_links = "raw",
                            "CASCADIA_ACTIVATION_COMPRESSION: inter-stage prefill hidden states \
                             are lossily compressed; every downstream rank must run a build that \
                             decodes wire dtype codes 18/19 (an older peer drops the link with \
                             MalformedFrame); loopback/UDS links stay raw; changing this needs a \
                             process restart"
                        );
                        ActivationCompression::Int4RotHad128
                    }
                    Some(m) => m,
                    None => {
                        tracing::warn!(
                            value = %v,
                            "unrecognized CASCADIA_ACTIVATION_COMPRESSION; expected `raw`, `int8_rot_had128`, or `int4_rot_had128`"
                        );
                        ActivationCompression::Raw
                    }
                },
                Err(_) => ActivationCompression::Raw,
            }
        }),
    }
}

/// Returns the target `DType` and compression mode if `wire_dtype_code` is a compressed frame.
pub(crate) fn decoded_spec_for_wire_code(
    wire_dtype_code: u32,
) -> Option<(DType, ActivationCompression)> {
    match wire_dtype_code {
        WIRE_DTYPE_F16_INT8_ROT_HAD128 => Some((DType::F16, ActivationCompression::Int8RotHad128)),
        WIRE_DTYPE_F32_INT8_ROT_HAD128 => Some((DType::F32, ActivationCompression::Int8RotHad128)),
        WIRE_DTYPE_F16_INT4_ROT_HAD128 => Some((DType::F16, ActivationCompression::Int4RotHad128)),
        WIRE_DTYPE_F32_INT4_ROT_HAD128 => Some((DType::F32, ActivationCompression::Int4RotHad128)),
        _ => None,
    }
}

/// Returns the target `DType` if `wire_dtype_code` is a compressed activation frame.
#[cfg(test)]
pub(crate) fn decoded_dtype_for_wire_code(wire_dtype_code: u32) -> Option<DType> {
    decoded_spec_for_wire_code(wire_dtype_code).map(|(dt, _)| dt)
}

/// Fast pre-check for shape/dtype eligibility before reading compression mode atomics.
#[inline]
pub(crate) fn is_eligible_shape_dtype(dtype: DType, shape: [u32; 3]) -> bool {
    matches!(dtype, DType::F16 | DType::F32)
        && shape[0] == 1
        && shape[1] >= MIN_PREFILL_SEQ_LEN
        && shape[2] >= HAD128_BLOCK as u32
        && shape[2] % (HAD128_BLOCK as u32) == 0
}

/// Exact expected wire payload length and decoded raw byte length for a compressed `[d0, d1, d2]`
/// tensor under `mode`. Returns `None` if `mode` is `Raw`, the shape is ineligible, overflows, or
/// exceeds `MAX_TENSOR_BYTES`.
pub(crate) fn expected_compressed_lengths_for(
    mode: ActivationCompression,
    dtype: DType,
    shape: [u32; 3],
) -> Option<(usize, usize)> {
    let block_bytes = mode.block_bytes()?;
    let elem_bytes = match dtype {
        DType::F16 => 2usize,
        DType::F32 => 4usize,
        _ => return None,
    };
    if !is_eligible_shape_dtype(dtype, shape) {
        return None;
    }
    let s = shape[1] as usize;
    let h = shape[2] as usize;
    let raw_len = s.checked_mul(h)?.checked_mul(elem_bytes)?;
    if raw_len > MAX_TENSOR_BYTES {
        return None;
    }
    let pos0_bytes = h.checked_mul(elem_bytes)?;
    let blocks_per_tok = h / HAD128_BLOCK;
    let quant_bytes = (s - 1)
        .checked_mul(blocks_per_tok)?
        .checked_mul(block_bytes)?;
    let wire_len = pos0_bytes.checked_add(quant_bytes)?;
    if wire_len >= raw_len || wire_len > MAX_TENSOR_BYTES {
        return None;
    }
    Some((wire_len, raw_len))
}

#[inline(always)]
fn sign_extend_i4(nibble: u8) -> i8 {
    ((nibble << 4) as i8) >> 4
}

/// Encodes an eligible prefill `[1, S >= 64, H % 128 == 0]` F16/F32 tensor with `mode`,
/// returning `(wire_dtype_code, encoded_bytes)`. Returns `None` when `mode` is `Raw`, ineligible,
/// non-finite, or when compression does not strictly shrink the payload.
pub(crate) fn try_encode_with_mode(
    mode: ActivationCompression,
    dtype: DType,
    shape: [u32; 3],
    raw: &[u8],
) -> Option<(u32, Vec<u8>)> {
    let wire_code = mode.wire_code(dtype)?;
    let (wire_len, raw_len) = expected_compressed_lengths_for(mode, dtype, shape)?;
    if raw.len() != raw_len {
        return None;
    }
    let s = shape[1] as usize;
    let h = shape[2] as usize;
    let elem_bytes = dtype.bytes_per_element();
    let tok_bytes = h * elem_bytes;
    let blocks_per_tok = h / HAD128_BLOCK;

    let mut out = Vec::with_capacity(wire_len);
    // Row 0 (BOS / attention sink on chunk 0) travels verbatim.
    out.extend_from_slice(&raw[..tok_bytes]);

    let q_max = match mode {
        ActivationCompression::Int8RotHad128 => 127.0f32,
        ActivationCompression::Int4RotHad128 => 7.0f32,
        ActivationCompression::Raw => return None,
    };

    let mut block_buf = [0.0f32; HAD128_BLOCK];
    for t in 1..s {
        let tok_slice = &raw[t * tok_bytes..(t + 1) * tok_bytes];
        for b in 0..blocks_per_tok {
            let b_off = b * HAD128_BLOCK * elem_bytes;
            let src = &tok_slice[b_off..b_off + HAD128_BLOCK * elem_bytes];
            if !load_block_finite(dtype, src, &mut block_buf) {
                return None;
            }
            apply_rademacher_signs(&mut block_buf, b as u64);
            fwht128_inplace(&mut block_buf);

            let mut max_abs = 0.0f32;
            for &v in &block_buf {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale_raw = (max_abs / q_max).max(SCALE_MIN);
            let scale_f16 = f32_to_f16_bits(scale_raw);
            let scale_eff = f16_bits_to_f32(scale_f16);
            if !scale_eff.is_finite() || scale_eff <= 0.0 {
                return None;
            }
            let inv_scale = 1.0f32 / scale_eff;
            out.extend_from_slice(&scale_f16.to_le_bytes());
            match mode {
                ActivationCompression::Int8RotHad128 => {
                    for &v in &block_buf {
                        let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                        out.push(q as u8);
                    }
                }
                ActivationCompression::Int4RotHad128 => {
                    for pair in block_buf.chunks_exact(2) {
                        let q0 = (pair[0] * inv_scale).round().clamp(-7.0, 7.0) as i8;
                        let q1 = (pair[1] * inv_scale).round().clamp(-7.0, 7.0) as i8;
                        out.push(((q0 as u8) & 0x0f) | (((q1 as u8) & 0x0f) << 4));
                    }
                }
                ActivationCompression::Raw => return None,
            }
        }
    }
    debug_assert_eq!(out.len(), wire_len);
    Some((wire_code, out))
}

/// Encodes an eligible prefill `[1, S >= 64, H % 128 == 0]` F16/F32 tensor with `int8_rot_had128`.
#[cfg(test)]
pub(crate) fn try_encode(dtype: DType, shape: [u32; 3], raw: &[u8]) -> Option<(u32, Vec<u8>)> {
    try_encode_with_mode(ActivationCompression::Int8RotHad128, dtype, shape, raw)
}

/// Decodes a validated compressed payload back to `dtype` raw bytes of exact length `raw_len`.
/// Caller must have validated `wire.len() == expected_wire_len`.
pub(crate) fn decode_with_mode(
    mode: ActivationCompression,
    dtype: DType,
    shape: [u32; 3],
    wire: &[u8],
) -> Option<Vec<u8>> {
    let (wire_len, raw_len) = expected_compressed_lengths_for(mode, dtype, shape)?;
    if wire.len() != wire_len {
        return None;
    }
    let s = shape[1] as usize;
    let h = shape[2] as usize;
    let elem_bytes = dtype.bytes_per_element();
    let tok_bytes = h * elem_bytes;
    let blocks_per_tok = h / HAD128_BLOCK;

    let mut out = Vec::with_capacity(raw_len);
    // Token 0 verbatim copy.
    out.extend_from_slice(&wire[..tok_bytes]);

    let mut block_buf = [0.0f32; HAD128_BLOCK];
    let mut off = tok_bytes;
    for _t in 1..s {
        for b in 0..blocks_per_tok {
            let scale_bits = u16::from_le_bytes([wire[off], wire[off + 1]]);
            off += 2;
            let scale = f16_bits_to_f32(scale_bits);
            if !scale.is_finite() || scale <= 0.0 {
                return None;
            }
            match mode {
                ActivationCompression::Int8RotHad128 => {
                    let q_slice = &wire[off..off + HAD128_BLOCK];
                    off += HAD128_BLOCK;
                    for (dst, &qb) in block_buf.iter_mut().zip(q_slice.iter()) {
                        *dst = (qb as i8 as f32) * scale;
                    }
                }
                ActivationCompression::Int4RotHad128 => {
                    let q_bytes = HAD128_BLOCK / 2;
                    let q_slice = &wire[off..off + q_bytes];
                    off += q_bytes;
                    for (i, &byte) in q_slice.iter().enumerate() {
                        block_buf[2 * i] = (sign_extend_i4(byte & 0x0f) as f32) * scale;
                        block_buf[2 * i + 1] = (sign_extend_i4(byte >> 4) as f32) * scale;
                    }
                }
                ActivationCompression::Raw => return None,
            }
            fwht128_inplace(&mut block_buf);
            apply_rademacher_signs(&mut block_buf, b as u64);
            store_block(dtype, &block_buf, &mut out);
        }
    }
    debug_assert_eq!(off, wire.len());
    debug_assert_eq!(out.len(), raw_len);
    Some(out)
}

/// Decodes a validated `int8_rot_had128` payload back to `dtype` raw bytes of exact length `raw_len`.
#[cfg(test)]
pub(crate) fn decode(dtype: DType, shape: [u32; 3], wire: &[u8]) -> Option<Vec<u8>> {
    decode_with_mode(ActivationCompression::Int8RotHad128, dtype, shape, wire)
}

#[inline]
fn load_block_finite(dtype: DType, src: &[u8], dst: &mut [f32; HAD128_BLOCK]) -> bool {
    match dtype {
        DType::F16 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                let v = f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]));
                if !v.is_finite() {
                    return false;
                }
                *d = v;
            }
            true
        }
        DType::F32 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if !v.is_finite() {
                    return false;
                }
                *d = v;
            }
            true
        }
        _ => false,
    }
}

#[inline]
fn store_block(dtype: DType, src: &[f32; HAD128_BLOCK], out: &mut Vec<u8>) {
    match dtype {
        DType::F16 => {
            for &v in src {
                // Clamp to the largest finite f16 so quantization overshoot near saturation
                // (e.g. an input of 65504) never decodes to +-inf.
                let v = v.clamp(-65504.0, 65504.0);
                out.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
        }
        DType::F32 => {
            for &v in src {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        _ => {}
    }
}

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn apply_rademacher_signs(buf: &mut [f32; HAD128_BLOCK], block_idx: u64) {
    let seed = SIGN_SEED_BASE ^ block_idx.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let w0 = splitmix64(seed);
    let w1 = splitmix64(seed.wrapping_add(1));
    for (i, v) in buf[..64].iter_mut().enumerate() {
        let sign_bit = (((w0 >> i) & 1) as u32) << 31;
        *v = f32::from_bits(v.to_bits() ^ sign_bit);
    }
    for (i, v) in buf[64..].iter_mut().enumerate() {
        let sign_bit = (((w1 >> i) & 1) as u32) << 31;
        *v = f32::from_bits(v.to_bits() ^ sign_bit);
    }
}

fn fwht128_scalar(buf: &mut [f32; HAD128_BLOCK]) {
    let mut h = 1usize;
    while h < HAD128_BLOCK {
        let step = h << 1;
        let mut i = 0usize;
        while i < HAD128_BLOCK {
            for j in i..i + h {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
            i += step;
        }
        h = step;
    }
    let inv = 1.0f32 / (HAD128_BLOCK as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwht128_avx2(buf: &mut [f32; HAD128_BLOCK]) {
    use std::arch::x86_64::*;

    // Stages 1, 2, 4 within 8-element blocks match scalar butterfly order bit-for-bit.
    let mut i = 0usize;
    while i < HAD128_BLOCK {
        for o in (0..8).step_by(2) {
            let x = buf[i + o];
            let y = buf[i + o + 1];
            buf[i + o] = x + y;
            buf[i + o + 1] = x - y;
        }
        for o in [0, 1, 4, 5] {
            let x = buf[i + o];
            let y = buf[i + o + 2];
            buf[i + o] = x + y;
            buf[i + o + 2] = x - y;
        }
        for o in 0..4 {
            let x = buf[i + o];
            let y = buf[i + o + 4];
            buf[i + o] = x + y;
            buf[i + o + 4] = x - y;
        }
        i += 8;
    }

    let ptr = buf.as_mut_ptr();
    let mut h = 8usize;
    while h < HAD128_BLOCK {
        let step = h << 1;
        let mut base = 0usize;
        while base < HAD128_BLOCK {
            let mut j = base;
            let end = base + h;
            while j < end {
                // SAFETY: HAD128_BLOCK = 128 and h is a power of two >= 8, so j+8 and j+h+8 <= 128.
                let va = unsafe { _mm256_loadu_ps(ptr.add(j)) };
                let vb = unsafe { _mm256_loadu_ps(ptr.add(j + h)) };
                let sum = _mm256_add_ps(va, vb);
                let diff = _mm256_sub_ps(va, vb);
                unsafe {
                    _mm256_storeu_ps(ptr.add(j), sum);
                    _mm256_storeu_ps(ptr.add(j + h), diff);
                }
                j += 8;
            }
            base += step;
        }
        h = step;
    }

    let inv = _mm256_set1_ps(1.0f32 / (HAD128_BLOCK as f32).sqrt());
    let mut k = 0usize;
    while k < HAD128_BLOCK {
        // SAFETY: k + 8 <= 128.
        let v = unsafe { _mm256_loadu_ps(ptr.add(k)) };
        unsafe { _mm256_storeu_ps(ptr.add(k), _mm256_mul_ps(v, inv)) };
        k += 8;
    }
}

#[inline]
fn fwht128_inplace(buf: &mut [f32; HAD128_BLOCK]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: avx2 feature checked and buf has fixed length HAD128_BLOCK = 128.
            unsafe { fwht128_avx2(buf) };
            return;
        }
    }
    fwht128_scalar(buf);
}

// ============================================================================
// Pure-Rust IEEE-754 binary16 (FP16) <-> binary32 (FP32) bit conversions
// ============================================================================

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (m << 13))
    } else if exp == 31 {
        let f_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        f32::from_bits(sign | 0x7f80_0000 | f_mant)
    } else {
        let f_exp = (exp + 112) << 23;
        f32::from_bits(sign | f_exp | (mant << 13))
    }
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        return if mant == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((mant >> 13) as u16)
        };
    }
    let half_exp = exp - 112;
    if half_exp >= 31 {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let shift = (14 - half_exp) as u32;
        let full = mant | 0x0080_0000;
        let mut q = full >> shift;
        let rem = full & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (q & 1) == 1) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let round_bit = 0x0000_1000u32;
    let mut h_exp = half_exp as u32;
    let mut h_mant = mant + round_bit - 1 + ((mant >> 13) & 1);
    if (h_mant & 0x0080_0000) != 0 {
        h_mant = 0;
        h_exp += 1;
        if h_exp >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((h_exp as u16) << 10) | ((h_mant >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = splitmix64(s);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                u * 3.0
            })
            .collect()
    }

    #[test]
    fn fwht128_avx2_matches_scalar_bit_for_bit_and_is_involution() {
        let vals = sample_values(HAD128_BLOCK, 12345);
        let mut a = [0.0f32; HAD128_BLOCK];
        a.copy_from_slice(&vals);
        let mut b = a;
        fwht128_scalar(&mut a);
        fwht128_inplace(&mut b);
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        fwht128_inplace(&mut b);
        let max_err = vals
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "involution max_err={max_err}");
    }

    #[test]
    fn f16_roundtrip_exhaustive_all_finite_and_inf_bit_patterns() {
        for bits in 0u16..=u16::MAX {
            let f = f16_bits_to_f32(bits);
            let back = f32_to_f16_bits(f);
            if f.is_nan() {
                assert!(f16_bits_to_f32(back).is_nan(), "NaN bits={bits:#06x}");
            } else {
                assert_eq!(back, bits, "roundtrip mismatch for bits={bits:#06x} f={f}");
            }
        }
    }

    #[test]
    fn prefill_f16_and_f32_roundtrip_preserve_pos0_verbatim_and_compress_near_2x() {
        for dtype in [DType::F16, DType::F32] {
            let s = 128u32;
            let h = 1536u32; // Non-power-of-two hidden dim (Qwen2.5-1.5B), divisible by 128.
            let mut vals = sample_values((s * h) as usize, 777);
            // Massive attention-sink spike at pos=0 (must survive bit-identically).
            vals[5] = 24_576.0;
            // Heavy outlier at pos=10 (must survive cleanly through Had128 rotation).
            vals[10 * h as usize + 3] = 352.0;

            let raw: Vec<u8> = match dtype {
                DType::F16 => vals
                    .iter()
                    .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
                    .collect(),
                DType::F32 => vals.iter().flat_map(|&v| v.to_le_bytes()).collect(),
                _ => unreachable!(),
            };
            let (code, wire) = try_encode(dtype, [1, s, h], &raw).expect("eligible prefill");
            assert_eq!(decoded_dtype_for_wire_code(code), Some(dtype));
            let ratio = raw.len() as f64 / wire.len() as f64;
            if dtype == DType::F16 {
                assert!(ratio > 1.94 && ratio < 1.99, "F16 ratio={ratio:.4}");
            } else {
                assert!(ratio > 3.85 && ratio < 4.0, "F32 ratio={ratio:.4}");
            }

            let restored = decode(dtype, [1, s, h], &wire).expect("decode ok");
            assert_eq!(restored.len(), raw.len());
            let tok_bytes = h as usize * dtype.bytes_per_element();
            assert_eq!(
                &restored[..tok_bytes],
                &raw[..tok_bytes],
                "pos=0 attention sink must be bit-identical verbatim"
            );

            // Check NMSE on pos>=1 tokens (rotated INT8 is < 1e-4 NMSE).
            let mut num = 0.0f64;
            let mut den = 0.0f64;
            match dtype {
                DType::F16 => {
                    for (a, b) in raw[tok_bytes..]
                        .chunks_exact(2)
                        .zip(restored[tok_bytes..].chunks_exact(2))
                    {
                        let x = f16_bits_to_f32(u16::from_le_bytes([a[0], a[1]])) as f64;
                        let y = f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
                        num += (x - y) * (x - y);
                        den += x * x;
                    }
                }
                DType::F32 => {
                    for (a, b) in raw[tok_bytes..]
                        .chunks_exact(4)
                        .zip(restored[tok_bytes..].chunks_exact(4))
                    {
                        let x = f32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64;
                        let y = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
                        num += (x - y) * (x - y);
                        den += x * x;
                    }
                }
                _ => unreachable!(),
            }
            let nmse = num / den;
            assert!(nmse < 2e-4, "{dtype:?} NMSE too high: {nmse}");
        }
    }

    fn encode_raw(dtype: DType, vals: &[f32]) -> Vec<u8> {
        match dtype {
            DType::F16 => vals
                .iter()
                .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
                .collect(),
            DType::F32 => vals.iter().flat_map(|&v| v.to_le_bytes()).collect(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn f16_decode_near_saturation_stays_finite() {
        let (s, h) = (64usize, 128usize);
        let mut vals: Vec<f32> = sample_values(s * h, 4242)
            .into_iter()
            .map(|v| v * 100.0)
            .collect();
        for t in 1..s {
            vals[t * h + (t * 7) % h] = 65504.0;
        }
        let raw = encode_raw(DType::F16, &vals);
        let (code, wire) =
            try_encode(DType::F16, [1, s as u32, h as u32], &raw).expect("eligible prefill");
        assert_eq!(code, WIRE_DTYPE_F16_INT8_ROT_HAD128);
        let restored = decode(DType::F16, [1, s as u32, h as u32], &wire).expect("decode ok");
        let non_finite = restored
            .chunks_exact(2)
            .filter(|c| !f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])).is_finite())
            .count();
        assert_eq!(non_finite, 0, "decoded F16 values must all be finite");
    }

    /// Pins the `int8_rot_had128` (codes 16/17) and `int4_rot_had128` (codes 18/19) wire formats.
    /// If this fails, the encoded bytes changed: a released format must not change; use a new wire
    /// dtype code instead.
    #[test]
    fn wire_format_golden_vectors() {
        fn fnv1a64(bytes: &[u8]) -> u64 {
            bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
                (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
            })
        }
        let shape = [1u32, 64, 256];
        let vals = sample_values(64 * 256, 2024);
        let cases = [
            (
                ActivationCompression::Int8RotHad128,
                DType::F16,
                WIRE_DTYPE_F16_INT8_ROT_HAD128,
                GOLDEN_F16,
            ),
            (
                ActivationCompression::Int8RotHad128,
                DType::F32,
                WIRE_DTYPE_F32_INT8_ROT_HAD128,
                GOLDEN_F32,
            ),
            (
                ActivationCompression::Int4RotHad128,
                DType::F16,
                WIRE_DTYPE_F16_INT4_ROT_HAD128,
                GOLDEN_F16_INT4,
            ),
            (
                ActivationCompression::Int4RotHad128,
                DType::F32,
                WIRE_DTYPE_F32_INT4_ROT_HAD128,
                GOLDEN_F32_INT4,
            ),
        ];
        for (mode, dtype, want_code, (want_len, want_hash)) in cases {
            let raw = encode_raw(dtype, &vals);
            let (code, wire) =
                try_encode_with_mode(mode, dtype, shape, &raw).expect("eligible prefill");
            assert_eq!(code, want_code, "{mode:?} {dtype:?} wire code");
            assert_eq!(wire.len(), want_len, "{mode:?} {dtype:?} wire length");
            let got_hash = fnv1a64(&wire);
            assert_eq!(
                got_hash, want_hash,
                "{mode:?} {dtype:?} wire bytes changed (got {got_hash:#018x})"
            );
        }
    }
    const GOLDEN_F16: (usize, u64) = (16_892, 0x6995_68fb_f830_dae2);
    const GOLDEN_F32: (usize, u64) = (17_404, 0x8582_58f5_4de0_d832);
    const GOLDEN_F16_INT4: (usize, u64) = (8_828, 0xf81f_44e9_3a87_7733);
    const GOLDEN_F32_INT4: (usize, u64) = (9_340, 0x74a7_05c9_dad5_aefd);

    #[test]
    fn decode_s1_short_seq_non_multiple_128_and_nan_stay_raw() {
        let f16_zeros = |elems: usize| vec![0u8; elems * 2];
        // Decode S=1 bypassed unconditionally.
        assert!(try_encode(DType::F16, [1, 1, 5120], &f16_zeros(5120)).is_none());
        // S=63 below threshold bypassed.
        assert!(try_encode(DType::F16, [1, 63, 256], &f16_zeros(63 * 256)).is_none());
        // Non-multiple of 128 hidden dim bypassed.
        assert!(try_encode(DType::F16, [1, 64, 192], &f16_zeros(64 * 192)).is_none());
        // Batch > 1 bypassed.
        assert!(try_encode(DType::F16, [2, 64, 256], &f16_zeros(2 * 64 * 256)).is_none());
        // Integer dtypes bypassed.
        assert!(try_encode(DType::I32, [1, 64, 256], &vec![0u8; 64 * 256 * 4]).is_none());
        // Non-finite value in pos>=1 falls back cleanly to raw.
        let mut with_nan = f16_zeros(64 * 128);
        let nan_off = 128 * 2 + 4;
        with_nan[nan_off..nan_off + 2].copy_from_slice(&0x7e00u16.to_le_bytes());
        assert!(try_encode(DType::F16, [1, 64, 128], &with_nan).is_none());
    }

    fn gaussian_values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut next_u01 = || {
            s = splitmix64(s);
            let v = ((s >> 40) as f64) / ((1u64 << 24) as f64);
            v.clamp(1e-7, 1.0 - 1e-7)
        };
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let u1 = next_u01();
            let u2 = next_u01();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            out.push((r * theta.cos()) as f32);
            if out.len() < n {
                out.push((r * theta.sin()) as f32);
            }
        }
        out
    }

    fn nmse_f64(dtype: DType, raw: &[u8], restored: &[u8], start_byte: usize) -> f64 {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        match dtype {
            DType::F16 => {
                for (a, b) in raw[start_byte..]
                    .chunks_exact(2)
                    .zip(restored[start_byte..].chunks_exact(2))
                {
                    let x = f16_bits_to_f32(u16::from_le_bytes([a[0], a[1]])) as f64;
                    let y = f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64;
                    num += (x - y) * (x - y);
                    den += x * x;
                }
            }
            DType::F32 => {
                for (a, b) in raw[start_byte..]
                    .chunks_exact(4)
                    .zip(restored[start_byte..].chunks_exact(4))
                {
                    let x = f32::from_le_bytes([a[0], a[1], a[2], a[3]]) as f64;
                    let y = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
                    num += (x - y) * (x - y);
                    den += x * x;
                }
            }
            _ => unreachable!(),
        }
        num / den
    }

    #[test]
    fn int4_rot_had128_parse_and_wire_codes_are_additive() {
        assert_eq!(
            ActivationCompression::parse("int4_rot_had128"),
            Some(ActivationCompression::Int4RotHad128)
        );
        assert_eq!(
            ActivationCompression::parse("  INT4_ROT_HAD128 "),
            Some(ActivationCompression::Int4RotHad128)
        );
        assert_eq!(
            ActivationCompression::parse("int8_rot_had128"),
            Some(ActivationCompression::Int8RotHad128)
        );
        assert_eq!(
            ActivationCompression::parse("raw"),
            Some(ActivationCompression::Raw)
        );
        assert_eq!(ActivationCompression::default(), ActivationCompression::Raw);
        assert_eq!(
            decoded_spec_for_wire_code(WIRE_DTYPE_F16_INT8_ROT_HAD128),
            Some((DType::F16, ActivationCompression::Int8RotHad128))
        );
        assert_eq!(
            decoded_spec_for_wire_code(WIRE_DTYPE_F32_INT8_ROT_HAD128),
            Some((DType::F32, ActivationCompression::Int8RotHad128))
        );
        assert_eq!(
            decoded_spec_for_wire_code(WIRE_DTYPE_F16_INT4_ROT_HAD128),
            Some((DType::F16, ActivationCompression::Int4RotHad128))
        );
        assert_eq!(
            decoded_spec_for_wire_code(WIRE_DTYPE_F32_INT4_ROT_HAD128),
            Some((DType::F32, ActivationCompression::Int4RotHad128))
        );
        assert_eq!(WIRE_DTYPE_F16_INT4_ROT_HAD128, 18);
        assert_eq!(WIRE_DTYPE_F32_INT4_ROT_HAD128, 19);
        assert_eq!(HAD128_INT4_BLOCK_BYTES, 66);
        assert_eq!(decoded_spec_for_wire_code(20), None);
    }

    #[test]
    fn int4_and_int8_roundtrip_h7168_gaussian_with_outliers_and_s1_bypass() {
        let h = 7168u32;
        // S=1 decode must always stay raw for both codecs.
        let s1_vals = gaussian_values(h as usize, 99);
        for dtype in [DType::F16, DType::F32] {
            let s1_raw = encode_raw(dtype, &s1_vals);
            assert!(try_encode_with_mode(
                ActivationCompression::Int4RotHad128,
                dtype,
                [1, 1, h],
                &s1_raw
            )
            .is_none());
            assert!(try_encode_with_mode(
                ActivationCompression::Int8RotHad128,
                dtype,
                [1, 1, h],
                &s1_raw
            )
            .is_none());
        }

        let s = 64u32;
        let mut vals = gaussian_values((s * h) as usize, 2026_1222);
        // Attention-sink spike at BOS token 0 (must survive bit-exact).
        vals[17] = 16_384.0;
        // Heavy activation outliers in later tokens (spread smoothly by Rademacher + FWHT).
        vals[7 * h as usize + 5] = 256.0;
        vals[31 * h as usize + 129] = -192.0;

        let blocks_per_tok = (h as usize) / HAD128_BLOCK;
        for dtype in [DType::F16, DType::F32] {
            let raw = encode_raw(dtype, &vals);
            let tok_bytes = (h as usize) * dtype.bytes_per_element();

            // INT4: exact 66 B / 128 elems for tokens 1..s, BOS token 0 verbatim.
            let (code4, wire4) =
                try_encode_with_mode(ActivationCompression::Int4RotHad128, dtype, [1, s, h], &raw)
                    .expect("eligible prefill INT4");
            let want_code4 = match dtype {
                DType::F16 => WIRE_DTYPE_F16_INT4_ROT_HAD128,
                DType::F32 => WIRE_DTYPE_F32_INT4_ROT_HAD128,
                _ => unreachable!(),
            };
            assert_eq!(code4, want_code4);
            let want_body4 = (s as usize - 1) * blocks_per_tok * HAD128_INT4_BLOCK_BYTES;
            assert_eq!(wire4.len(), tok_bytes + want_body4);
            let raw_body = raw.len() - tok_bytes;
            let body_ratio4 = raw_body as f64 / want_body4 as f64;
            if dtype == DType::F32 {
                assert!((body_ratio4 - 512.0 / 66.0).abs() < 1e-12);
            } else {
                assert!((body_ratio4 - 256.0 / 66.0).abs() < 1e-12);
            }

            let restored4 = decode_with_mode(
                ActivationCompression::Int4RotHad128,
                dtype,
                [1, s, h],
                &wire4,
            )
            .expect("INT4 decode ok");
            assert_eq!(restored4.len(), raw.len());
            assert_eq!(
                &restored4[..tok_bytes],
                &raw[..tok_bytes],
                "INT4 pos=0 BOS must be bit-exact"
            );
            let nmse4 = nmse_f64(dtype, &raw, &restored4, tok_bytes);
            assert!(nmse4 < 0.015, "{dtype:?} INT4 NMSE={nmse4:.6}");

            // INT8 on the same input: exact 130 B / 128 elems, NMSE < 2e-4.
            let (code8, wire8) =
                try_encode_with_mode(ActivationCompression::Int8RotHad128, dtype, [1, s, h], &raw)
                    .expect("eligible prefill INT8");
            let want_code8 = match dtype {
                DType::F16 => WIRE_DTYPE_F16_INT8_ROT_HAD128,
                DType::F32 => WIRE_DTYPE_F32_INT8_ROT_HAD128,
                _ => unreachable!(),
            };
            assert_eq!(code8, want_code8);
            let want_body8 = (s as usize - 1) * blocks_per_tok * HAD128_BLOCK_BYTES;
            assert_eq!(wire8.len(), tok_bytes + want_body8);

            let restored8 = decode_with_mode(
                ActivationCompression::Int8RotHad128,
                dtype,
                [1, s, h],
                &wire8,
            )
            .expect("INT8 decode ok");
            assert_eq!(&restored8[..tok_bytes], &raw[..tok_bytes]);
            let nmse8 = nmse_f64(dtype, &raw, &restored8, tok_bytes);
            assert!(nmse8 < 2e-4, "{dtype:?} INT8 NMSE={nmse8:.6}");
            assert!(
                nmse8 < nmse4,
                "INT8 NMSE ({nmse8}) must be < INT4 ({nmse4})"
            );
        }
    }

    #[test]
    fn int4_rejects_bad_scale_and_nan_input() {
        let mut with_nan = vec![0u8; 64 * 128 * 4];
        let nan_off = 128 * 4 + 8;
        with_nan[nan_off..nan_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(try_encode_with_mode(
            ActivationCompression::Int4RotHad128,
            DType::F32,
            [1, 64, 128],
            &with_nan
        )
        .is_none());

        // Bad FP16 scale in block 0 (0.0, NaN, -1.0) must be rejected on decode.
        let tok_bytes = 128 * 4;
        let wire_len = tok_bytes + 63 * HAD128_INT4_BLOCK_BYTES;
        for bad_scale in [0x0000u16, 0x7e00u16, 0xbc00u16] {
            let mut bad_wire = vec![0u8; wire_len];
            for t in 0..63usize {
                let off = tok_bytes + t * HAD128_INT4_BLOCK_BYTES;
                bad_wire[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            }
            bad_wire[tok_bytes..tok_bytes + 2].copy_from_slice(&bad_scale.to_le_bytes());
            assert!(decode_with_mode(
                ActivationCompression::Int4RotHad128,
                DType::F32,
                [1, 64, 128],
                &bad_wire
            )
            .is_none());
        }
    }

    #[test]
    fn int4_sign_extension_covers_full_signed_range() {
        for q in -7i8..=7i8 {
            assert_eq!(sign_extend_i4((q as u8) & 0x0f), q);
        }
        assert_eq!(sign_extend_i4(0x08), -8);
    }
}
