//! End-to-end duplex tests for prefill-only `int8_rot_had128` activation compression over
//! `send_tensor` / `recv_tensor`.

use cascadia_transport::{
    activation_compression, recv_tensor, send_tensor, set_activation_compression,
    ActivationCompression, DType, Tensor, TransportError, HAD128_BLOCK, HAD128_BLOCK_BYTES,
};
use tokio::io::AsyncWriteExt;
use tokio::sync::Mutex;

/// Serializes tests mutating the process-wide `set_activation_compression` override.
static COMPRESSION_LOCK: Mutex<()> = Mutex::const_new(());

struct CompressionGuard;
impl Drop for CompressionGuard {
    fn drop(&mut self) {
        set_activation_compression(None);
    }
}

fn f32_to_f16_le(v: f32) -> [u8; 2] {
    // Simple normal/zero encoder for test values in [-32000, 32000].
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    let h = if exp == 0 {
        sign
    } else {
        let he = (exp - 112).clamp(1, 30) as u16;
        sign | (he << 10) | ((mant >> 13) as u16)
    };
    h.to_le_bytes()
}

#[tokio::test]
async fn prefill_f16_compresses_over_stream_and_decode_s1_stays_raw() {
    let _lock = COMPRESSION_LOCK.lock().await;
    let _guard = CompressionGuard;

    assert_eq!(activation_compression(), ActivationCompression::Raw);
    set_activation_compression(Some(ActivationCompression::Int8RotHad128));

    // 1. Eligible prefill tensor: [1, 128, 512] F16 -> shrinks ~1.96x on wire, pos=0 bit-exact.
    let s = 128u32;
    let h = 512u32;
    let mut raw = Vec::with_capacity((s * h * 2) as usize);
    for t in 0..s {
        for c in 0..h {
            let val = if t == 0 && c == 7 {
                24_576.0f32 // Massive attention sink spike at pos=0
            } else if t == 5 && c == 19 {
                352.0f32 // Heavy channel outlier at pos>=1
            } else {
                (((t * 31 + c * 17) % 97) as f32 - 48.0) * 0.05
            };
            raw.extend_from_slice(&f32_to_f16_le(val));
        }
    }
    let tensor = Tensor::new(DType::F16, [1, s, h], raw.clone());
    let (mut tx, mut rx) = tokio::io::duplex(1 << 20);
    let send_t = tensor.clone();
    let writer = tokio::spawn(async move { send_tensor(&mut tx, &send_t).await.unwrap() });
    let (got, recv_stats) = recv_tensor(&mut rx).await.unwrap();
    let send_stats = writer.await.unwrap();

    assert_eq!(send_stats.bytes, recv_stats.bytes);
    let expected_wire = 20
        + (h as usize * 2)
        + ((s - 1) as usize * (h as usize / HAD128_BLOCK) * HAD128_BLOCK_BYTES);
    assert_eq!(send_stats.bytes, expected_wire);
    assert!(
        send_stats.bytes < raw.len() * 55 / 100,
        "wire={} vs raw={}",
        send_stats.bytes,
        raw.len()
    );
    assert_eq!(got.dtype, DType::F16);
    assert_eq!(got.shape, [1, s, h]);
    assert_eq!(got.data.len(), raw.len());
    // pos=0 verbatim check
    let tok0_bytes = h as usize * 2;
    assert_eq!(&got.data[..tok0_bytes], &raw[..tok0_bytes]);

    // 2. Decode S=1 tensor: bypassed unconditionally (exact raw bytes on wire).
    let dec_raw: Vec<u8> = (0..h)
        .flat_map(|c| f32_to_f16_le((c as f32) * 0.01))
        .collect();
    let dec = Tensor::new(DType::F16, [1, 1, h], dec_raw.clone());
    let (mut tx2, mut rx2) = tokio::io::duplex(1 << 16);
    let dec_send = dec.clone();
    let w2 = tokio::spawn(async move { send_tensor(&mut tx2, &dec_send).await.unwrap() });
    let (got_dec, _) = recv_tensor(&mut rx2).await.unwrap();
    let s2 = w2.await.unwrap();
    assert_eq!(s2.bytes, 20 + dec_raw.len(), "S=1 decode must travel raw");
    assert_eq!(got_dec.data, dec_raw);
}

#[tokio::test]
async fn malformed_compressed_headers_and_nonfinite_scale_are_rejected() {
    // 1. Forged dtype_code=16 with ineligible S=1 -> MalformedFrame before allocation.
    let (mut tx, mut rx) = tokio::io::duplex(1024);
    let mut hdr = [0u8; 20];
    hdr[0..4].copy_from_slice(&256u32.to_be_bytes());
    hdr[4..8].copy_from_slice(&16u32.to_be_bytes());
    hdr[8..12].copy_from_slice(&1u32.to_be_bytes());
    hdr[12..16].copy_from_slice(&1u32.to_be_bytes());
    hdr[16..20].copy_from_slice(&128u32.to_be_bytes());
    tx.write_all(&hdr).await.unwrap();
    drop(tx);
    assert!(matches!(
        recv_tensor(&mut rx).await,
        Err(TransportError::MalformedFrame { dtype_code: 16, .. })
    ));

    // 2. Valid header for [1, 64, 128] F16 but NaN FP16 scale in block 0 -> MalformedFrame.
    let wire_len = 128 * 2 + 63 * HAD128_BLOCK_BYTES;
    let (mut tx2, mut rx2) = tokio::io::duplex(1 << 16);
    let mut hdr2 = [0u8; 20];
    hdr2[0..4].copy_from_slice(&(wire_len as u32).to_be_bytes());
    hdr2[4..8].copy_from_slice(&16u32.to_be_bytes());
    hdr2[8..12].copy_from_slice(&1u32.to_be_bytes());
    hdr2[12..16].copy_from_slice(&64u32.to_be_bytes());
    hdr2[16..20].copy_from_slice(&128u32.to_be_bytes());
    let mut body = vec![0u8; wire_len];
    // Write FP16 NaN (0x7e00) into the first block's scale field (right after pos=0).
    body[256..258].copy_from_slice(&0x7e00u16.to_le_bytes());
    let w = tokio::spawn(async move {
        tx2.write_all(&hdr2).await.unwrap();
        tx2.write_all(&body).await.unwrap();
    });
    assert!(matches!(
        recv_tensor(&mut rx2).await,
        Err(TransportError::MalformedFrame { dtype_code: 16, .. })
    ));
    w.await.unwrap();
}
