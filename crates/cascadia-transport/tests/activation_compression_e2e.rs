//! End-to-end duplex tests for prefill-only `int8_rot_had128` activation compression over
//! `send_prefill_hidden` / `send_tensor` / `recv_tensor` / `recv_tensor_reply_prefill`.

use cascadia_transport::{
    recv_tensor, recv_tensor_reply_prefill, send_prefill_hidden, send_tensor,
    set_activation_compression, ActivationClient, ActivationCompression, ActivationServer, DType,
    Tensor, TransportError, HAD128_BLOCK, HAD128_BLOCK_BYTES,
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
async fn send_prefill_hidden_compresses_f16_and_f32_while_send_tensor_and_s1_stay_raw() {
    let _lock = COMPRESSION_LOCK.lock().await;
    let _guard = CompressionGuard;

    set_activation_compression(Some(ActivationCompression::Int8RotHad128));

    // 1. Eligible F16 prefill hidden state [1, 128, 512] -> shrinks ~1.96x, pos=0 bit-exact.
    let s = 128u32;
    let h = 512u32;
    let mut raw_f16 = Vec::with_capacity((s * h * 2) as usize);
    for t in 0..s {
        for c in 0..h {
            let val = if t == 0 && c == 7 {
                24_576.0f32
            } else if t == 5 && c == 19 {
                352.0f32
            } else {
                (((t * 31 + c * 17) % 97) as f32 - 48.0) * 0.05
            };
            raw_f16.extend_from_slice(&f32_to_f16_le(val));
        }
    }
    let tensor = Tensor::new(DType::F16, [1, s, h], raw_f16.clone());
    let (mut tx, mut rx) = tokio::io::duplex(1 << 20);
    let send_t = tensor.clone();
    let writer = tokio::spawn(async move { send_prefill_hidden(&mut tx, &send_t).await.unwrap() });
    let (got, recv_stats) = recv_tensor_reply_prefill(&mut rx).await.unwrap();
    let send_stats = writer.await.unwrap();

    assert_eq!(send_stats.bytes, recv_stats.bytes);
    let expected_wire = 20
        + (h as usize * 2)
        + ((s - 1) as usize * (h as usize / HAD128_BLOCK) * HAD128_BLOCK_BYTES);
    assert_eq!(send_stats.bytes, expected_wire);
    assert!(send_stats.bytes < raw_f16.len() * 55 / 100);
    assert_eq!(got.dtype, DType::F16);
    assert_eq!(got.shape, [1, s, h]);
    assert_eq!(got.data.len(), raw_f16.len());
    assert_eq!(&got.data[..h as usize * 2], &raw_f16[..h as usize * 2]);

    // 2. Eligible F32 prefill hidden state [1, 64, 256] (wire code 17) -> shrinks ~3.9x.
    let raw_f32: Vec<u8> = (0..(64 * 256))
        .flat_map(|i| (((i % 73) as f32 - 36.0) * 0.05).to_le_bytes())
        .collect();
    let f32_t = Tensor::new(DType::F32, [1, 64, 256], raw_f32.clone());
    let (mut tx_f32, mut rx_f32) = tokio::io::duplex(1 << 20);
    let f32_send = f32_t.clone();
    let w_f32 =
        tokio::spawn(async move { send_prefill_hidden(&mut tx_f32, &f32_send).await.unwrap() });
    let (got_f32, r_f32) = recv_tensor(&mut rx_f32).await.unwrap();
    let s_f32 = w_f32.await.unwrap();
    assert_eq!(s_f32.bytes, r_f32.bytes);
    assert!(s_f32.bytes < raw_f32.len() / 3);
    assert_eq!(got_f32.dtype, DType::F32);
    assert_eq!(got_f32.data.len(), raw_f32.len());
    assert_eq!(&got_f32.data[..256 * 4], &raw_f32[..256 * 4]);

    // 3. F32 scale overflow (~1e38 -> FP16 Inf scale) falls back cleanly to raw.
    let mut huge_f32 = raw_f32.clone();
    let off = 256 * 4; // pos=1, channel 0
    huge_f32[off..off + 4].copy_from_slice(&1.0e38f32.to_le_bytes());
    let huge_t = Tensor::new(DType::F32, [1, 64, 256], huge_f32.clone());
    let (mut tx_h, mut rx_h) = tokio::io::duplex(1 << 20);
    let w_h = tokio::spawn(async move { send_prefill_hidden(&mut tx_h, &huge_t).await.unwrap() });
    let (got_h, _) = recv_tensor(&mut rx_h).await.unwrap();
    let s_h = w_h.await.unwrap();
    assert_eq!(
        s_h.bytes,
        20 + huge_f32.len(),
        "FP16 scale overflow must fall back to raw"
    );
    assert_eq!(got_h.data, huge_f32);

    // 4. Plain `send_tensor` ALWAYS stays bit-exact raw even for [1, 128, 256] F32 (e.g. Gemma-4
    //    cross_kv frames or MoE batched StreamDecode), even while compression is enabled.
    let kv_like: Vec<u8> = (0..(128 * 256))
        .flat_map(|i| ((i as f32) * 0.001).to_le_bytes())
        .collect();
    let kv_t = Tensor::new(DType::F32, [1, 128, 256], kv_like.clone());
    let (mut tx_kv, mut rx_kv) = tokio::io::duplex(1 << 20);
    let w_kv = tokio::spawn(async move { send_tensor(&mut tx_kv, &kv_t).await.unwrap() });
    let (got_kv, _) = recv_tensor(&mut rx_kv).await.unwrap();
    let s_kv = w_kv.await.unwrap();
    assert_eq!(s_kv.bytes, 20 + kv_like.len(), "send_tensor must stay raw");
    assert_eq!(got_kv.data, kv_like, "send_tensor must be bit-exact");

    // 5. Decode S=1 via `send_prefill_hidden` stays bit-exact raw unconditionally.
    let dec_raw: Vec<u8> = (0..h)
        .flat_map(|c| f32_to_f16_le((c as f32) * 0.01))
        .collect();
    let dec = Tensor::new(DType::F16, [1, 1, h], dec_raw.clone());
    let (mut tx2, mut rx2) = tokio::io::duplex(1 << 16);
    let dec_send = dec.clone();
    let w2 = tokio::spawn(async move { send_prefill_hidden(&mut tx2, &dec_send).await.unwrap() });
    let (got_dec, _) = recv_tensor(&mut rx2).await.unwrap();
    let s2 = w2.await.unwrap();
    assert_eq!(s2.bytes, 20 + dec_raw.len(), "S=1 decode must travel raw");
    assert_eq!(got_dec.data, dec_raw);
}

#[tokio::test]
async fn malformed_compressed_headers_and_bad_scales_are_rejected_while_finite_control_passes() {
    let wire_len = 128 * 2 + 63 * HAD128_BLOCK_BYTES;
    let make_hdr = |d1: u32, len: usize| {
        let mut h = [0u8; 20];
        h[0..4].copy_from_slice(&(len as u32).to_be_bytes());
        h[4..8].copy_from_slice(&16u32.to_be_bytes());
        h[8..12].copy_from_slice(&1u32.to_be_bytes());
        h[12..16].copy_from_slice(&d1.to_be_bytes());
        h[16..20].copy_from_slice(&128u32.to_be_bytes());
        h
    };

    // Positive control: same valid header with finite positive FP16 scale 1.0 (0x3c00) in every
    // block decodes cleanly — proves the bad-scale rejections below come from decode, not header.
    let mut good_body = vec![0u8; wire_len];
    for t in 0..63usize {
        let off = 256 + t * HAD128_BLOCK_BYTES;
        good_body[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    let (mut tx_ok, mut rx_ok) = tokio::io::duplex(1 << 16);
    let hdr_ok = make_hdr(64, wire_len);
    let w_ok = tokio::spawn(async move {
        tx_ok.write_all(&hdr_ok).await.unwrap();
        tx_ok.write_all(&good_body).await.unwrap();
    });
    let (decoded, _) = recv_tensor(&mut rx_ok).await.unwrap();
    assert_eq!(decoded.dtype, DType::F16);
    assert_eq!(decoded.shape, [1, 64, 128]);
    assert_eq!(decoded.data.len(), 64 * 128 * 2);
    w_ok.await.unwrap();

    // Forged dtype_code=16 with ineligible S=1 -> MalformedFrame before allocation.
    let (mut tx, mut rx) = tokio::io::duplex(1024);
    tx.write_all(&make_hdr(1, 256)).await.unwrap();
    drop(tx);
    assert!(matches!(
        recv_tensor(&mut rx).await,
        Err(TransportError::MalformedFrame { dtype_code: 16, .. })
    ));

    // Bad FP16 scales in block 0: NaN (0x7e00), +0.0 (0x0000), negative -1.0 (0xbc00) -> rejected.
    for bad_scale in [0x7e00u16, 0x0000u16, 0xbc00u16] {
        let mut bad_body = vec![0u8; wire_len];
        for t in 0..63usize {
            let off = 256 + t * HAD128_BLOCK_BYTES;
            bad_body[off..off + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
        }
        bad_body[256..258].copy_from_slice(&bad_scale.to_le_bytes());
        let (mut tx_b, mut rx_b) = tokio::io::duplex(1 << 16);
        let hdr_b = make_hdr(64, wire_len);
        let w_b = tokio::spawn(async move {
            tx_b.write_all(&hdr_b).await.unwrap();
            tx_b.write_all(&bad_body).await.unwrap();
        });
        assert!(
            matches!(
                recv_tensor(&mut rx_b).await,
                Err(TransportError::MalformedFrame { dtype_code: 16, .. })
            ),
            "bad scale {bad_scale:#06x} must be rejected"
        );
        w_b.await.unwrap();
    }
}

#[tokio::test]
async fn activation_client_on_loopback_sends_prefill_hidden_raw_even_when_compression_forced() {
    let _lock = COMPRESSION_LOCK.lock().await;
    let _guard = CompressionGuard;
    set_activation_compression(Some(ActivationCompression::Int8RotHad128));

    let mut server = ActivationServer::new("127.0.0.1", 0);
    server.start().await.unwrap();
    let port = server.port();
    let server_handle = tokio::spawn(async move {
        server.accept().await.unwrap();
        server.recv().await.unwrap()
    });

    // Eligible F32 prefill hidden state [1, 64, 256]: compressed on an off-host link.
    let raw: Vec<u8> = (0..(64 * 256))
        .flat_map(|i| (((i % 73) as f32 - 36.0) * 0.05).to_le_bytes())
        .collect();
    let tensor = Tensor::new(DType::F32, [1, 64, 256], raw.clone());
    let mut client = ActivationClient::new("127.0.0.1", port);
    client.connect().await.unwrap();
    let stats = client.send_prefill_hidden(&tensor).await.unwrap();
    let (got, recv_stats) = server_handle.await.unwrap();

    assert_eq!(stats.bytes, 20 + raw.len(), "loopback link must stay raw");
    assert_eq!(recv_stats.bytes, stats.bytes);
    assert_eq!(got.data, raw, "raw frame must arrive bit-exact");
}

/// An injected link has no target address, so it counts as off-host: also when the client was
/// built for a loopback target before the stream was attached.
#[tokio::test]
async fn attached_client_with_a_loopback_target_compresses_prefill_hidden() {
    let _lock = COMPRESSION_LOCK.lock().await;
    let _guard = CompressionGuard;
    set_activation_compression(Some(ActivationCompression::Int8RotHad128));

    let raw: Vec<u8> = (0..(64 * 256))
        .flat_map(|i| (((i % 73) as f32 - 36.0) * 0.05).to_le_bytes())
        .collect();
    let tensor = Tensor::new(DType::F32, [1, 64, 256], raw.clone());
    // The buffer holds a full raw frame, so the send completes before the receive starts.
    let (near, far) = tokio::io::duplex(1 << 20);
    let mut client = ActivationClient::new("127.0.0.1", 0);
    client.attach(Box::new(near));
    let mut server = ActivationServer::from_stream(Box::new(far));
    let stats = client.send_prefill_hidden(&tensor).await.unwrap();
    let (got, recv_stats) = server.recv().await.unwrap();

    assert!(
        stats.bytes < raw.len() / 3,
        "injected link must compress, sent {} bytes",
        stats.bytes
    );
    assert_eq!(recv_stats.bytes, stats.bytes);
    assert_eq!(got.dtype, DType::F32);
    assert_eq!(got.shape, [1, 64, 256]);
    assert_eq!(got.data.len(), raw.len());
    // Position 0 is sent bit-exact; the other positions are lossy.
    assert_eq!(&got.data[..256 * 4], &raw[..256 * 4]);
    for (g, r) in got.data.chunks_exact(4).zip(raw.chunks_exact(4)) {
        let g = f32::from_le_bytes(g.try_into().unwrap());
        let r = f32::from_le_bytes(r.try_into().unwrap());
        assert!((g - r).abs() < 0.1, "decoded {g}, sent {r}");
    }
}
