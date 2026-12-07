//! Prefill-only inter-stage pipeline activation compression (`int8_rot_had128`).
//!
//! Block-128 deterministic Rademacher sign flip + normalized Fast Walsh-Hadamard Transform
//! (FWHT, AVX2 on x86_64 with bit-identical portable scalar fallback) + symmetric INT8 with
//! per-128-block FP16 scale. Position 0 (BOS / attention sink) travels verbatim to guarantee zero
//! sink perturbation.
//!
//! Zero external crate dependencies: pure-Rust IEEE-754 `f32 <-> f16` conversions match the wire
//! format cleanly across all targets.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::OnceLock;

use crate::{DType, MAX_TENSOR_BYTES};

/// Block width for per-block Rademacher + FWHT rotation and INT8 scaling.
pub const HAD128_BLOCK: usize = 128;
/// Encoded bytes per 128-element block: 2-byte FP16 scale + 128 signed INT8 values.
pub const HAD128_BLOCK_BYTES: usize = 2 + HAD128_BLOCK;
/// Minimum sequence length (`dim1`) for prefill activation compression; decode (`S=1`) and short
/// prompts stay raw unconditionally.
pub const MIN_PREFILL_SEQ_LEN: u32 = 64;

/// Wire-only `dtype_code` values for `int8_rot_had128`-compressed tensors. An older peer's
/// `DType::from_code` maps unknown codes to `F32` and rejects the frame on `payload_len != raw_len`
/// (`TransportError::MalformedFrame`).
///
/// The byte format behind codes 16/17 is frozen once released (pinned by the
/// `wire_format_golden_vectors` test). Any change to signs, seed, scale encoding, rounding or
/// layout must use a new code: an old receiver's length check would accept a same-length frame
/// in the changed format and misdecode it silently.
pub(crate) const WIRE_DTYPE_F16_INT8_ROT_HAD128: u32 = 16;
pub(crate) const WIRE_DTYPE_F32_INT8_ROT_HAD128: u32 = 17;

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
}

impl ActivationCompression {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "raw" | "none" | "off" => Some(Self::Raw),
            "int8_rot_had128" => Some(Self::Int8RotHad128),
            _ => None,
        }
    }
}

/// Process-wide config override (0 = unset -> check cached env -> default Raw; 1 = Raw; 2 = Int8RotHad128).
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
    };
    ACTIVATION_COMPRESSION_OVERRIDE.store(v, Ordering::Relaxed);
}

/// Effective inter-stage activation compression mode: config override >
/// cached `CASCADIA_ACTIVATION_COMPRESSION` > `Raw` (default).
pub fn activation_compression() -> ActivationCompression {
    match ACTIVATION_COMPRESSION_OVERRIDE.load(Ordering::Relaxed) {
        1 => ActivationCompression::Raw,
        2 => ActivationCompression::Int8RotHad128,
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
                    Some(m) => m,
                    None => {
                        tracing::warn!(
                            value = %v,
                            "unrecognized CASCADIA_ACTIVATION_COMPRESSION; expected `raw` or `int8_rot_had128`"
                        );
                        ActivationCompression::Raw
                    }
                },
                Err(_) => ActivationCompression::Raw,
            }
        }),
    }
}

/// Returns the target `DType` if `wire_dtype_code` is a compressed `int8_rot_had128` frame.
pub(crate) fn decoded_dtype_for_wire_code(wire_dtype_code: u32) -> Option<DType> {
    match wire_dtype_code {
        WIRE_DTYPE_F16_INT8_ROT_HAD128 => Some(DType::F16),
        WIRE_DTYPE_F32_INT8_ROT_HAD128 => Some(DType::F32),
        _ => None,
    }
}

/// Exact expected wire payload length and decoded raw byte length for a compressed `[d0, d1, d2]`
/// tensor. Returns `None` if the shape is ineligible, overflows, or exceeds `MAX_TENSOR_BYTES`.
pub(crate) fn expected_compressed_lengths(dtype: DType, shape: [u32; 3]) -> Option<(usize, usize)> {
    let elem_bytes = match dtype {
        DType::F16 => 2usize,
        DType::F32 => 4usize,
        _ => return None,
    };
    let [d0, d1, d2] = shape;
    if d0 != 1
        || d1 < MIN_PREFILL_SEQ_LEN
        || d2 < HAD128_BLOCK as u32
        || d2 % (HAD128_BLOCK as u32) != 0
    {
        return None;
    }
    let s = d1 as usize;
    let h = d2 as usize;
    let raw_len = s.checked_mul(h)?.checked_mul(elem_bytes)?;
    if raw_len > MAX_TENSOR_BYTES {
        return None;
    }
    let pos0_bytes = h.checked_mul(elem_bytes)?;
    let blocks_per_tok = h / HAD128_BLOCK;
    let quant_bytes = (s - 1)
        .checked_mul(blocks_per_tok)?
        .checked_mul(HAD128_BLOCK_BYTES)?;
    let wire_len = pos0_bytes.checked_add(quant_bytes)?;
    if wire_len >= raw_len || wire_len > MAX_TENSOR_BYTES {
        return None;
    }
    Some((wire_len, raw_len))
}

/// Encodes an eligible prefill `[1, S >= 64, H % 128 == 0]` F16/F32 tensor with `int8_rot_had128`,
/// returning `(wire_dtype_code, encoded_bytes)`. Returns `None` when ineligible, non-finite, or
/// when compression does not strictly shrink the payload.
pub(crate) fn try_encode(dtype: DType, shape: [u32; 3], raw: &[u8]) -> Option<(u32, Vec<u8>)> {
    let wire_code = match dtype {
        DType::F16 => WIRE_DTYPE_F16_INT8_ROT_HAD128,
        DType::F32 => WIRE_DTYPE_F32_INT8_ROT_HAD128,
        _ => return None,
    };
    let (wire_len, raw_len) = expected_compressed_lengths(dtype, shape)?;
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
            let scale_raw = (max_abs / 127.0).max(SCALE_MIN);
            let scale_f16 = f32_to_f16_bits(scale_raw);
            let scale_eff = f16_bits_to_f32(scale_f16);
            if !scale_eff.is_finite() || scale_eff <= 0.0 {
                return None;
            }
            let inv_scale = 1.0f32 / scale_eff;
            out.extend_from_slice(&scale_f16.to_le_bytes());
            for &v in &block_buf {
                let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
                out.push(q as u8);
            }
        }
    }
    debug_assert_eq!(out.len(), wire_len);
    Some((wire_code, out))
}

/// Decodes a validated `int8_rot_had128` payload back to `dtype` raw bytes of exact length
/// `raw_len`. Caller must have validated `wire.len() == expected_wire_len`.
pub(crate) fn decode(dtype: DType, shape: [u32; 3], wire: &[u8]) -> Option<Vec<u8>> {
    let (wire_len, raw_len) = expected_compressed_lengths(dtype, shape)?;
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
            let q_slice = &wire[off..off + HAD128_BLOCK];
            off += HAD128_BLOCK;
            for (dst, &qb) in block_buf.iter_mut().zip(q_slice.iter()) {
                *dst = (qb as i8 as f32) * scale;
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

    /// Pins the `int8_rot_had128` wire format behind codes 16/17. If this fails, the encoded
    /// bytes changed: a released format must not change; use a new wire dtype code instead.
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
            (DType::F16, WIRE_DTYPE_F16_INT8_ROT_HAD128, GOLDEN_F16),
            (DType::F32, WIRE_DTYPE_F32_INT8_ROT_HAD128, GOLDEN_F32),
        ];
        for (dtype, want_code, (want_len, want_hash)) in cases {
            let raw = encode_raw(dtype, &vals);
            let (code, wire) = try_encode(dtype, shape, &raw).expect("eligible prefill");
            assert_eq!(code, want_code, "{dtype:?} wire code");
            assert_eq!(wire.len(), want_len, "{dtype:?} wire length");
            assert_eq!(
                fnv1a64(&wire),
                want_hash,
                "{dtype:?} wire bytes changed (got {:#018x})",
                fnv1a64(&wire)
            );
        }
    }
    const GOLDEN_F16: (usize, u64) = (16_892, 0x6995_68fb_f830_dae2);
    const GOLDEN_F32: (usize, u64) = (17_404, 0x8582_58f5_4de0_d832);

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
}
