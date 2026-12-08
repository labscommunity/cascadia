//! Layer-1 PLE (Per-Layer N-gram Engram) for Qwen4-35B-A3B.
//!
//! Only Layer 1 touches the 20.48 B-parameter N-gram table, so Stage 0 owns
//! this module exclusively and downstream pipeline stages hold zero PLE RAM,
//! VRAM, or disk state.
//!
//! Binary table format (`XE4NGR1\0`, 4096-byte header, compatible with
//! `xe-serve/src/qwen4_ngram.hpp` and `tools/export_qwen4.py`):
//! - Format 0 (`BF16`): 256 B/row (128 x bf16)
//! - Format 1 (`INT8_ROW128`): 130 B/row (128 x i8 + 1 x bf16 scale)
//! - Format 2 (`INT4_HAD128`): 66 B/row (64 x packed nibbles biased +8 + 1 x bf16 scale;
//!   decoded via orthonormal FWHT-128)
//!
//! Rows are fetched on demand with positioned file reads (`read_at` / `seek_read`)
//! — 16 rows (~1–4 KiB) per token — keeping resident memory near zero regardless
//! of whether the table is 9.8 GiB (`int4_had128`) or 38.2 GiB (`bf16`).

use std::fs::File;
use std::io;
use std::path::Path;

use half::bf16;

use crate::dsv4::math::{linear_bf16_w, to_bf16};

use super::math::{fwht_orthonormal, gemma_rmsnorm, sigmoid, silu};

pub const NGRAM_MAGIC: &[u8; 8] = b"XE4NGR1\0";
pub const NGRAM_DATA_OFFSET: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgramFormat {
    Bf16 = 0,
    Int8Row128 = 1,
    Int4Had128 = 2,
}

impl NgramFormat {
    pub fn from_u32(v: u32) -> io::Result<Self> {
        match v {
            0 => Ok(Self::Bf16),
            1 => Ok(Self::Int8Row128),
            2 => Ok(Self::Int4Had128),
            other => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported XE4NGR1 format code {other}"),
            )),
        }
    }
}

/// Parsed header of a `XE4NGR1\0` N-gram table file.
#[derive(Debug, Clone)]
pub struct NgramHeader {
    pub format: NgramFormat,
    pub num_rows: u64,
    pub head_dim: usize,
    pub row_bytes: usize,
    pub eos_id: i64,
    pub multipliers: [i64; 3],
    pub vocab_sizes: [u64; 16],
    pub offsets: [u64; 16],
}

/// Positioned read helper (cross-platform: `read_at` on Unix, `seek_read` on Windows),
/// retrying on `EINTR` (`ErrorKind::Interrupted`).
fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
    while !buf.is_empty() {
        #[cfg(unix)]
        let res = {
            use std::os::unix::fs::FileExt;
            file.read_at(buf, offset)
        };
        #[cfg(windows)]
        let res = {
            use std::os::windows::fs::FileExt;
            file.seek_read(buf, offset)
        };
        let n = match res {
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("unexpected EOF reading ngram table at offset {offset}"),
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// File-backed host/NVMe N-gram embedding table (zero RAM residency overhead).
pub struct NgramTable {
    file: File,
    pub header: NgramHeader,
    pub total_heads: usize,
}

impl NgramTable {
    pub fn open(path: &Path, total_heads: usize) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut hdr = [0u8; 4096];
        read_exact_at(&file, 0, &mut hdr)?;
        if &hdr[0..8] != NGRAM_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad ngram magic in {}", path.display()),
            ));
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported XE4NGR1 version {version}"),
            ));
        }
        let format = NgramFormat::from_u32(u32::from_le_bytes(hdr[12..16].try_into().unwrap()))?;
        let num_rows = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let head_dim = u32::from_le_bytes(hdr[24..28].try_into().unwrap()) as usize;
        let row_bytes = u32::from_le_bytes(hdr[28..32].try_into().unwrap()) as usize;
        let eos_id = i64::from_le_bytes(hdr[32..40].try_into().unwrap());

        let mut multipliers = [0i64; 3];
        for (i, slot) in multipliers.iter_mut().enumerate() {
            let off = 40 + i * 8;
            *slot = i64::from_le_bytes(hdr[off..off + 8].try_into().unwrap());
        }
        let mut vocab_sizes = [0u64; 16];
        for (i, slot) in vocab_sizes.iter_mut().enumerate() {
            let off = 64 + i * 8;
            *slot = u64::from_le_bytes(hdr[off..off + 8].try_into().unwrap());
        }
        let mut offsets = [0u64; 16];
        for (i, slot) in offsets.iter_mut().enumerate() {
            let off = 192 + i * 8;
            *slot = u64::from_le_bytes(hdr[off..off + 8].try_into().unwrap());
        }

        if head_dim == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "ngram head_dim must be > 0",
            ));
        }
        if format == NgramFormat::Int4Had128 && (head_dim < 2 || !head_dim.is_power_of_two()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Int4Had128 requires power-of-two head_dim >= 2, got {head_dim}"),
            ));
        }
        let expected_rb = match format {
            NgramFormat::Bf16 => head_dim * 2,
            NgramFormat::Int8Row128 => head_dim + 2,
            NgramFormat::Int4Had128 => head_dim / 2 + 2,
        };
        if row_bytes != expected_rb {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "ngram row_bytes mismatch: header has {row_bytes}, expected {expected_rb} for {:?} head_dim={head_dim}",
                    format
                ),
            ));
        }
        let data_bytes = num_rows
            .checked_mul(row_bytes as u64)
            .and_then(|n| n.checked_add(NGRAM_DATA_OFFSET))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "ngram table byte size overflow")
            })?;
        let file_len = file.metadata()?.len();
        if file_len < data_bytes {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "truncated ngram table {}: file is {file_len} bytes, header requires {data_bytes}",
                    path.display()
                ),
            ));
        }
        if total_heads == 0 || total_heads > 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("total_heads {total_heads} out of range 1..=16"),
            ));
        }
        for h in 0..total_heads {
            if vocab_sizes[h] == 0 || offsets[h].saturating_add(vocab_sizes[h]) > num_rows {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "ngram head {h} range [{}, {}) exceeds num_rows {num_rows}",
                        offsets[h],
                        offsets[h].saturating_add(vocab_sizes[h])
                    ),
                ));
            }
        }
        Ok(Self {
            file,
            header: NgramHeader {
                format,
                num_rows,
                head_dim,
                row_bytes,
                eos_id,
                multipliers,
                vocab_sizes,
                offsets,
            },
            total_heads,
        })
    }

    /// Compute the exact `total_heads` (16) table row indices for `(t0, prev1, prev2)`,
    /// matching HF `Qwen4MoeTextNGramEmbedding.forward` (bit-exact on 1M-token gate).
    pub fn hash_token(&self, t0: i64, prev1: i64, prev2: i64) -> [u64; 16] {
        let eos = self.header.eos_id;
        let t1 = prev1;
        let t2 = if t1 == eos { eos } else { prev2 };
        let m0 = self.header.multipliers[0];
        let m1 = self.header.multipliers[1];
        let m2 = self.header.multipliers[2];
        let b2 = (t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1)) as u64;
        let b3 = ((b2 as i64) ^ t2.wrapping_mul(m2)) as u64;
        let half = self.total_heads / 2;
        let mut out = [0u64; 16];
        for h in 0..half {
            out[h] = (b2 % self.header.vocab_sizes[h]) + self.header.offsets[h];
        }
        for h in half..self.total_heads {
            out[h] = (b3 % self.header.vocab_sizes[h]) + self.header.offsets[h];
        }
        out
    }

    /// Read and decode the `total_heads` rows into a flat `[total_heads * head_dim]`
    /// BF16-rounded f32 vector.
    pub fn gather(&self, row_ids: &[u64]) -> io::Result<Vec<f32>> {
        let d = self.header.head_dim;
        let rb = self.header.row_bytes;
        let mut out = vec![0.0f32; self.total_heads * d];
        let mut raw = vec![0u8; rb];
        for h in 0..self.total_heads {
            let rid = row_ids[h];
            let off = NGRAM_DATA_OFFSET + rid * rb as u64;
            read_exact_at(&self.file, off, &mut raw)?;
            let dst = &mut out[h * d..(h + 1) * d];
            match self.header.format {
                NgramFormat::Bf16 => {
                    for i in 0..d {
                        let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                        dst[i] = bf16::from_bits(bits).to_f32();
                    }
                }
                NgramFormat::Int8Row128 => {
                    let s = bf16::from_le_bytes([raw[d], raw[d + 1]]).to_f32();
                    for i in 0..d {
                        dst[i] = to_bf16((raw[i] as i8) as f32 * s);
                    }
                }
                NgramFormat::Int4Had128 => {
                    let half = d / 2;
                    let s = bf16::from_le_bytes([raw[half], raw[half + 1]]).to_f32();
                    for i in 0..half {
                        let b = raw[i];
                        let lo = (b & 0x0F) as i32 - 8;
                        let hi = ((b >> 4) & 0x0F) as i32 - 8;
                        dst[2 * i] = lo as f32 * s;
                        dst[2 * i + 1] = hi as f32 * s;
                    }
                    fwht_orthonormal(dst);
                    for v in dst.iter_mut() {
                        *v = to_bf16(*v);
                    }
                }
            }
        }
        Ok(out)
    }
}

/// Snapshot-able recurrent state for Layer-1 PLE:
/// - `prev1`, `prev2`: last two token ids (initialized to `eos_id`) for O(1) N-gram hashing
/// - `conv_ring`: rolling causal dilated conv1d history (`delay = (k - 1) * dilation`,
///   9 steps for `k = 4, dilation = 3`, ~295 KiB at width 8192).
#[derive(Clone, Debug)]
pub struct PleState {
    pub prev1: i64,
    pub prev2: i64,
    pub delay: usize,
    pub width: usize,
    /// Circular buffer of `delay` vectors of length `width`, indexed by `ring_pos % delay`.
    pub conv_ring: Vec<f32>,
    pub ring_pos: usize,
}

impl PleState {
    pub fn new(eos_id: i64, kernel_size: usize, dilation: usize, width: usize) -> Self {
        let delay = (kernel_size.saturating_sub(1)) * dilation;
        Self {
            prev1: eos_id,
            prev2: eos_id,
            delay,
            width,
            conv_ring: vec![0.0f32; delay * width],
            ring_pos: 0,
        }
    }

    pub fn reset(&mut self, eos_id: i64) {
        self.prev1 = eos_id;
        self.prev2 = eos_id;
        self.conv_ring.fill(0.0);
        self.ring_pos = 0;
    }

    /// Return the vector pushed `back` steps ago (`1 <= back <= delay`).
    #[inline]
    fn hist(&self, back: usize) -> &[f32] {
        let idx = (self.ring_pos + self.delay - (back % self.delay)) % self.delay;
        &self.conv_ring[idx * self.width..(idx + 1) * self.width]
    }

    #[inline]
    fn push(&mut self, v: &[f32]) {
        if self.delay == 0 {
            return;
        }
        let idx = self.ring_pos % self.delay;
        self.conv_ring[idx * self.width..(idx + 1) * self.width].copy_from_slice(v);
        self.ring_pos = (self.ring_pos + 1) % self.delay;
    }
}

/// Complete Layer-1 PLE weights + runtime state.
pub struct PleLayer {
    pub table: NgramTable,
    pub key_proj: Vec<u16>,   // [hc_count * hidden, ple_dim] bf16
    pub value_proj: Vec<u16>, // [hidden, ple_dim] bf16
    pub norm_key: Vec<f32>,   // [hc_count * hidden]
    pub norm_query: Vec<f32>, // [hc_count * hidden]
    pub norm_conv: Vec<f32>,  // [hc_count * hidden]
    pub conv1d_w: Vec<f32>,   // [hc_count * hidden, conv_k]
    pub hc_count: usize,
    pub hidden_size: usize,
    pub ple_dim: usize,
    pub conv_k: usize,
    pub dilation: usize,
    pub eps: f32,
    pub state: PleState,
}

impl PleLayer {
    pub fn reset(&mut self) {
        self.state.reset(self.table.header.eos_id);
    }

    pub fn snapshot(&self) -> PleState {
        self.state.clone()
    }

    pub fn restore(&mut self, snap: &PleState) {
        self.state = snap.clone();
    }

    /// Apply Layer-1 PLE in-place to the `[hc_count * hidden_size]` stream `h`
    /// for `token`, advancing `self.state`.
    pub fn forward_token_inplace(&mut self, h: &mut [f32], token: u32) -> io::Result<()> {
        let width = self.hc_count * self.hidden_size;
        assert_eq!(h.len(), width);

        let t0 = token as i64;
        let row_ids = self
            .table
            .hash_token(t0, self.state.prev1, self.state.prev2);
        // Perform the positioned file read BEFORE mutating `self.state` so an
        // I/O error never leaves the token history desynced from `conv_ring`.
        let embs = self.table.gather(&row_ids)?;
        self.state.prev2 = self.state.prev1;
        self.state.prev1 = t0;

        let mut key_raw = vec![0.0f32; width];
        linear_bf16_w(&embs, &self.key_proj, width, self.ple_dim, &mut key_raw);
        let kn = gemma_rmsnorm(&key_raw, &self.norm_key, self.eps, Some(self.hidden_size));

        let mut val = vec![0.0f32; self.hidden_size];
        linear_bf16_w(
            &embs,
            &self.value_proj,
            self.hidden_size,
            self.ple_dim,
            &mut val,
        );

        let qn = gemma_rmsnorm(h, &self.norm_query, self.eps, Some(self.hidden_size));

        let inv_sqrt_d = (self.hidden_size as f32).sqrt().recip();
        let mut gv = vec![0.0f32; width];
        for c in 0..self.hc_count {
            let base = c * self.hidden_size;
            let mut dot_val = 0.0f32;
            for d in 0..self.hidden_size {
                dot_val += kn[base + d] * qn[base + d];
            }
            let g_raw = dot_val * inv_sqrt_d;
            let sign = if g_raw > 0.0 {
                1.0f32
            } else if g_raw < 0.0 {
                -1.0f32
            } else {
                0.0f32
            };
            let g_shaped = g_raw.abs().max(1e-6).sqrt() * sign;
            let g_sig = sigmoid(g_shaped);
            for d in 0..self.hidden_size {
                gv[base + d] = to_bf16(g_sig * val[d]);
            }
        }

        let gvn = gemma_rmsnorm(&gv, &self.norm_conv, self.eps, Some(self.hidden_size));

        // Causal dilated depthwise conv1d: taps at t - (k-1-j)*dilation for j = 0..k
        let k = self.conv_k;
        let dil = self.dilation;
        let mut conv_out = vec![0.0f32; width];
        for c in 0..width {
            let w_base = c * k;
            let mut acc = 0.0f32;
            for j in 0..(k - 1) {
                let back = (k - 1 - j) * dil;
                acc += self.state.hist(back)[c] * self.conv1d_w[w_base + j];
            }
            acc += gvn[c] * self.conv1d_w[w_base + (k - 1)];
            conv_out[c] = to_bf16(silu(to_bf16(acc)));
        }
        self.state.push(&gvn);

        for c in 0..width {
            h[c] = to_bf16(h[c] + to_bf16(gv[c] + conv_out[c]));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_state_dilated_conv_ring_taps_exact_delays() {
        let mut st = PleState::new(248044, 4, 3, 2);
        assert_eq!(st.delay, 9);
        for t in 1..=12 {
            st.push(&[t as f32, -(t as f32)]);
        }
        // After pushing t=1..=12: 3 steps ago is t=10, 6 ago is t=7, 9 ago is t=4
        assert_eq!(st.hist(3), &[10.0, -10.0]);
        assert_eq!(st.hist(6), &[7.0, -7.0]);
        assert_eq!(st.hist(9), &[4.0, -4.0]);
    }
}
