//! Wire protocol for pipeline-parallel sparse-MoE inference.
//!
//! Frames flow over the existing cascadia-transport TCP sockets. Each
//! frame begins with a 4-byte big-endian `FrameKind` code; some frames
//! carry length-prefixed tensors after the code via the standard
//! `ActivationServer::send` / `recv` path.
//!
//! Directions:
//! - `Forward` and `Reset` flow downstream (rank N → rank N+1).
//! - `Token` flows upstream (last rank → rank 0).
//!
//! Each rank holds at most one upstream socket (server-side, accepting
//! incoming connection from rank-1) and one downstream socket
//! (client-side, connected outbound to rank+1). The first rank has no
//! upstream; the last rank has no downstream.
//!
//! `Forward` is the workhorse: one per decoded token. Body:
//!   - 4 B big-endian u32 past_seq_len
//!   - 28 B SamplingConfig payload (see [`SamplingWire`]):
//!       - 4 B f32 BE temperature
//!       - 4 B f32 BE top_p
//!       - 4 B f32 BE repetition_penalty
//!       - 8 B u64 BE repetition_window
//!       - 8 B u64 BE seed (0 sentinel = no seed / use entropy)
//!   - F32 hidden tensor [1, 1, hidden_size]
//!
//! `Reset` clears KV state on downstream for a new generation. No body.
//!
//! `Token` returns one sampled token i64 to upstream after the last
//! rank runs head + sample. Body:
//!   - 8 B big-endian i64 token_id
//!
//! `ForwardBatch` carries K hidden states in one frame, used by the
//! pipeline-parallel speculative-decode path. Body:
//!   - 4 B big-endian u32 past_seq_len (KV slot for the FIRST hidden
//!     in the batch; subsequent hiddens occupy past_seq_len+1, +2, ...)
//!   - 4 B big-endian u32 batch_count (K — the number of hidden rows
//!     in the tensor)
//!   - 28 B SamplingConfig payload (same as `Forward` — the sampler
//!     applies the same config to all K positions)
//!   - F32 hidden tensor [1, K, hidden_size]
//!
//! `TokenBatch` returns K sampled token ids upstream in one frame —
//! the response shape that pairs with `ForwardBatch`. Body:
//!   - 4 B big-endian u32 batch_count (K)
//!   - K × 8 B big-endian i64 token_ids
//!
//! Backward compatibility: an older worker that doesn't recognize the
//! new codes returns an error from `parse_kind`. The rank-0 driver
//! defaults to the existing single-token Forward path; the
//! pipeline-parallel spec-decode caller must explicitly opt in.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};

use cascadia_engine::{check_reattach_streams, EngineError, EngineResult, LinkShape, StreamLinks};
use cascadia_transport::{
    ActivationClient, ActivationServer, DType, Tensor, TransportError, TransportResult,
    MAX_RAW_BYTES,
};
use tokio::sync::Mutex;

use crate::sampling::SamplingConfig;

/// Process-wide override for sparse-MoE prefill activation compression opt-in:
/// `0` = unset (consult cached `CASCADIA_SPARSE_MOE_ACTIVATION_COMPRESSION`, default off),
/// `1` = forced off, `2` = forced on.
static SPARSE_MOE_ACTIVATION_COMPRESSION_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// Cached parse of `CASCADIA_SPARSE_MOE_ACTIVATION_COMPRESSION` so hot send paths never call
/// `std::env::var`.
static SPARSE_MOE_ACTIVATION_COMPRESSION_ENV: OnceLock<bool> = OnceLock::new();

fn parse_bool_opt_in(value: &str) -> bool {
    matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true")
}

/// Programmatic override of the sparse-MoE prefill activation compression opt-in gate, for unit
/// tests; takes precedence over `CASCADIA_SPARSE_MOE_ACTIVATION_COMPRESSION`. Pass `None` to clear
/// the override back to env/default (off).
#[cfg(test)]
pub(crate) fn set_sparse_moe_activation_compression_opt_in(enabled: Option<bool>) {
    let v = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    SPARSE_MOE_ACTIVATION_COMPRESSION_OVERRIDE.store(v, Ordering::Relaxed);
}

/// Whether sparse-MoE prefill frames may route through `send_prefill_hidden`.
///
/// Gated independently from `CASCADIA_ACTIVATION_COMPRESSION` (already used by OpenVINO pipelines)
/// so lossy prefill compression stays off in sparse-MoE until MoE KL divergence and router top-k
/// flip rates are measured. Opt in with `CASCADIA_SPARSE_MOE_ACTIVATION_COMPRESSION=1|true`.
pub fn sparse_moe_activation_compression_enabled() -> bool {
    match SPARSE_MOE_ACTIVATION_COMPRESSION_OVERRIDE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => *SPARSE_MOE_ACTIVATION_COMPRESSION_ENV.get_or_init(|| {
            match std::env::var("CASCADIA_SPARSE_MOE_ACTIVATION_COMPRESSION") {
                Ok(v) => {
                    let enabled = parse_bool_opt_in(&v);
                    if enabled {
                        tracing::info!(
                            "CASCADIA_SPARSE_MOE_ACTIVATION_COMPRESSION enabled: sparse-MoE \
                             prefill frames may route through send_prefill_hidden when \
                             CASCADIA_ACTIVATION_COMPRESSION is also set"
                        );
                    } else if !v.trim().is_empty()
                        && !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false")
                    {
                        tracing::warn!(
                            value = %v,
                            "unrecognized CASCADIA_SPARSE_MOE_ACTIVATION_COMPRESSION; \
                             expected `1` or `true` to opt in (defaulting to off)"
                        );
                    }
                    enabled
                }
                Err(_) => false,
            }
        }),
    }
}

/// Sends a prefill hidden tensor through `send_prefill_hidden` only when the dedicated sparse-MoE
/// opt-in gate is enabled; otherwise sends raw as on `main`.
async fn send_prefill_hidden_if_opted_in(
    guard: &mut ActivationClient,
    tensor: &Tensor,
) -> TransportResult<()> {
    if sparse_moe_activation_compression_enabled() {
        guard.send_prefill_hidden(tensor).await?;
    } else {
        guard.send(tensor).await?;
    }
    Ok(())
}

/// 4-byte big-endian frame kinds. Chosen to be disjoint from
/// `dist_spec`'s `FrameKind` so a stray cross-engine connection would
/// fail fast on an unrecognized code.
///
/// Versioning convention: the low byte of `Forward` is bumped whenever
/// the Forward body layout changes in a wire-incompatible way. Old
/// peers reject the new code at `parse_kind` rather than mis-parsing
/// the body. `Reset` / `Token` have stable bodies and don't need
/// versioning.
///
/// History:
/// - 0x01 — past_seq_len + hidden tensor only (pre-PR #10)
/// - 0x02 — adds 28-byte SamplingConfig between past_seq_len and tensor (PR #10)
/// - 0x03 — adds ForwardBatch + TokenBatch (PR #11, spec-decode forward
///   batching). Forward / Reset / Token codes unchanged so a pre-0x03
///   worker is still wire-compatible for the single-token path; only
///   peers that explicitly send a ForwardBatch trip the unknown-kind
///   check on an old worker.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    // Forward / ForwardBatch carry the SamplingConfig block, which grew from
    // 28 to 40 bytes when top_k + frequency/presence penalties were added
    // (#14). Their codes were bumped (0x02→0x04, 0x03→0x05) so a peer running
    // the old 28-byte layout trips the unknown-kind check in `parse_kind`
    // instead of mis-reading the larger frame. Reset/Token carry no sampling
    // and keep their codes.
    //
    // The single-token Forward family (Forward / ForwardNoSample / ForwardPrefill)
    // then grew the 1-byte `push_history` flag (issue #34), so those three codes
    // were bumped again (0x04→0x0C, 0x06→0x0D, 0x07→0x0E): the transport is a raw
    // byte stream with no message boundary, so an old peer reading the new body
    // would leave the extra byte in the stream and shift every later field by one.
    // The batch forwards did not gain the byte and keep their codes.
    Forward = 0x53_4D_45_0C, // "SME\x0C" — was 0x04 (no push_history byte)
    Reset = 0x53_4D_45_10,   // "SME\x10"
    Token = 0x53_4D_45_20,   // "SME\x20"
    ForwardBatch = 0x53_4D_45_05, // "SME\x05" — was 0x03; batched K-step verify
    TokenBatch = 0x53_4D_45_21, // "SME\x21" — batched K-step response
    /// Prefill-intermediate Forward (0x06): identical body to `Forward`,
    /// but the last rank must run its layers WITHOUT head/sample/record and
    /// reply with a dummy `Token(-1)`. Rank 0 discards intermediate prefill
    /// tokens anyway — but before this kind existed the last rank still
    /// *sampled* one token per prompt token and pushed each into its
    /// repetition/frequency/presence-penalty history, so the first real
    /// token was sampled against a history full of phantom prompt
    /// continuations (e.g. " Paris" is sampled after the prefix "The
    /// capital of France is" and recorded — then the default rep-penalty
    /// 1.05 demotes the real " Paris"). Single-stage `generate()` never
    /// records prompt-loop samples, so only distributed runs corrupted.
    /// Also skips the pointless vocab-width head GEMV per prompt token.
    ForwardNoSample = 0x53_4D_45_0D, // "SME\x0D" — was 0x06 (no push_history byte)
    /// Streamed prefill Forward (0x07): identical body to `ForwardNoSample`
    /// (the receiver advances KV but skips head/sample/record), except it is
    /// **one-way** — no `Token(-1)` ack. Rank 0 fires one per prompt token
    /// (except the last) WITHOUT blocking, and mid ranks relay downstream
    /// without waiting for a reply, so the prompt tokens pipeline through the
    /// ranks (per-rank compute overlaps) instead of one blocking 6-hop
    /// round-trip each. The final prompt token still goes as a sampling
    /// `Forward`, whose returned token is the first generated token.
    ForwardPrefill = 0x53_4D_45_0E, // "SME\x0E" — was 0x07 (no push_history byte)
    /// Batched prefill Forward (0x08): identical body to `ForwardBatch`, but the
    /// last rank runs its layers over ALL rows (batch-union) and samples ONLY
    /// the final row — the first generated token — pushing just that one into
    /// its penalty history (the earlier prompt rows must NOT be recorded, same
    /// reason as `ForwardNoSample`). Replies with a single `Token`, not a
    /// `TokenBatch`. Lets rank 0 push the whole prompt in one frame while the
    /// MoE dedups overlapping experts across the prompt's positions.
    ForwardBatchPrefill = 0x53_4D_45_08, // "SME\x08"
    /// Distributed KV-prefix cache (glm5). One-way, relayed downstream; body is
    /// an 8 B big-endian u64 prefix key. `RestorePrefix`: restore the cached KV
    /// slice for the key before the suffix prefill. `CachePrefix`: snapshot the
    /// current KV slice under the key after prefill. Runners without prefix
    /// caching (dsv4) treat both as no-ops.
    RestorePrefix = 0x53_4D_45_09, // "SME\x09"
    CachePrefix = 0x53_4D_45_0A, // "SME\x0A"
    /// Intermediate batched prefill (0x0B): identical body to `ForwardBatchPrefill`,
    /// but the last rank advances KV over ALL rows and samples NOTHING — it replies
    /// with a dummy `Token(-1)` ack and records no penalty history. Lets rank 0
    /// prefill a prompt longer than `MAX_BATCH_COUNT` as a sequence of ≤256-row
    /// windows: every window but the last is `NoSample`, and only the final
    /// `ForwardBatchPrefill` samples the first generated token.
    ForwardBatchPrefillNoSample = 0x53_4D_45_0B, // "SME\x0B"
    // Issue-34 Task 1.3 (multi-stage KV capture, §8). Appended codes only — never reorder existing
    // ones; an older peer that lacks these rejects them in `from_code` (loud, not silent corruption).
    Capture = 0x53_4D_45_30, // "SME\x30" — head→down: snapshot each stage's KV under epoch E
    CaptureAck = 0x53_4D_45_31, // "SME\x31" — up: "captured @ E" (propagates head-ward like Token)
    // Issue-34 consume path (§8). Appended codes only — never reorder existing ones. RESTORE(E) flows
    // downstream like Capture; each rank restores its slice captured under E from its own stash.
    // RestoreAck(E, verdict) flows upstream like CaptureAck, carrying the all-or-nothing verdict
    // (1 ⇒ that rank AND its whole downstream restored). An older peer lacking these rejects them in
    // `from_code` (loud, not silent corruption).
    Restore = 0x53_4D_45_40, // "SME\x40" — head→down: restore each stage's KV captured under epoch E
    RestoreAck = 0x53_4D_45_41, // "SME\x41" — up: verdict byte (1 = restored, 0 = missed ⇒ head cold)
    // Issue-34 cross-chain: like Restore but CARRIES the pulled slice blob inline (epoch + len + blob).
    // The moved-to head sends this to a moved-to tail that has NO local capture for a FOREIGN chain's
    // epoch; the tail applies the carried blob directly. Appended code — never reorder existing ones.
    RestoreCarry = 0x53_4D_45_42, // "SME\x42" — head→down: RESTORE carrying the pulled slice blob
    // H.1a close: CAPTURE carrying the head's turn tenant, so a worker rank — which never sees the
    // GenerationTask — can tag its stashed slice and `export` can confine it to that tenant. Sent
    // only when the tenant is non-empty; an empty tenant keeps sending the legacy `Capture` frame
    // byte-identical to today. Appended code — never reorder existing ones.
    CaptureV2 = 0x53_4D_4532, // "SME\x32" — head→down: CAPTURE(epoch, tenant, tokens)
    // Inkling expert-parallel dispatch (star topology: one driver, W expert workers; see
    // `crate::inkling::ep`). Appended codes — never reorder existing ones. The driver sends one
    // `ExpertDispatch` per involved worker per MoE layer and awaits one `ExpertResult` from each;
    // a worker is stateless and replies `ExpertResult{status 1}` to any other kind.
    ExpertDispatch = 0x53_4D_45_50, // "SME\x50" — driver → worker: layer, rows, k, hidden, ids
    /// Version 1 weighted fused-shard request; result uses ExpertResult with k=1.
    FusedExpertDispatch = 0x53_4D_45_52,
    ExpertResult = 0x53_4D_45_51, // "SME\x51" — worker → driver: status + outputs | message
    // Multi-stream pipeline decode (continuous batching across ranks; see
    // `PipelineEngine::step_streams`). Appended codes — never reorder existing
    // ones. Every rank keeps one KV slot per stream; rank 0 picks the slot ids.
    /// down: `batch_id u32 | slot u32 | rows u32 | 40 B SamplingConfig | tensor [1, rows, H]` —
    /// open `slot` on every rank and prefill its prompt rows; the last rank
    /// samples the final row with a fresh per-slot sampler and replies
    /// `StreamTokens{batch_id, [(slot, token)]}`.
    StreamOpen = 0x53_4D_45_60, // "SME\x60"
    /// down: `batch_id u32 | rows u32 | (slot u32, pos u32) × rows | tensor [1, rows, H]` — one
    /// decode token per listed stream; the last rank samples each row with that
    /// slot's sampler and replies `StreamTokens`.
    StreamDecode = 0x53_4D_45_61, // "SME\x61"
    /// down, one-way: `slot u32` — release the slot on every rank.
    StreamClose = 0x53_4D_45_62, // "SME\x62"
    /// up: `batch_id u32 | rows u32 | (slot u32, token i64) × rows`.
    StreamTokens = 0x53_4D_45_63, // "SME\x63"
    /// down: `batch_id u32 | slot u32 | rows u32 | flags u32 | SamplingConfig | tensor [1, rows, H]`
    /// — one window of a prompt longer than a `StreamOpen` may carry
    /// ([`MAX_STREAM_ROWS`]). [`STREAM_FEED_OPEN`] on the first window opens
    /// the slot, the rows append at the slot's position, and only the window
    /// with [`STREAM_FEED_FINAL`] is sampled and answered with `StreamTokens`.
    /// Windows travel the pipeline back to back, so rank 1 works on the first
    /// while rank 0 computes the second.
    StreamFeed = 0x534D_4564, // "SME\x64"
}

impl FrameKind {
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            x if x == FrameKind::Forward as u32 => Some(FrameKind::Forward),
            x if x == FrameKind::Reset as u32 => Some(FrameKind::Reset),
            x if x == FrameKind::Token as u32 => Some(FrameKind::Token),
            x if x == FrameKind::ForwardBatch as u32 => Some(FrameKind::ForwardBatch),
            x if x == FrameKind::TokenBatch as u32 => Some(FrameKind::TokenBatch),
            x if x == FrameKind::ForwardNoSample as u32 => Some(FrameKind::ForwardNoSample),
            x if x == FrameKind::ForwardPrefill as u32 => Some(FrameKind::ForwardPrefill),
            x if x == FrameKind::ForwardBatchPrefill as u32 => Some(FrameKind::ForwardBatchPrefill),
            x if x == FrameKind::ForwardBatchPrefillNoSample as u32 => {
                Some(FrameKind::ForwardBatchPrefillNoSample)
            }
            x if x == FrameKind::RestorePrefix as u32 => Some(FrameKind::RestorePrefix),
            x if x == FrameKind::CachePrefix as u32 => Some(FrameKind::CachePrefix),
            x if x == FrameKind::Capture as u32 => Some(FrameKind::Capture),
            x if x == FrameKind::CaptureAck as u32 => Some(FrameKind::CaptureAck),
            x if x == FrameKind::Restore as u32 => Some(FrameKind::Restore),
            x if x == FrameKind::RestoreAck as u32 => Some(FrameKind::RestoreAck),
            x if x == FrameKind::RestoreCarry as u32 => Some(FrameKind::RestoreCarry),
            x if x == FrameKind::CaptureV2 as u32 => Some(FrameKind::CaptureV2),
            x if x == FrameKind::ExpertDispatch as u32 => Some(FrameKind::ExpertDispatch),
            x if x == FrameKind::FusedExpertDispatch as u32 => Some(FrameKind::FusedExpertDispatch),
            x if x == FrameKind::ExpertResult as u32 => Some(FrameKind::ExpertResult),
            x if x == FrameKind::StreamOpen as u32 => Some(FrameKind::StreamOpen),
            x if x == FrameKind::StreamDecode as u32 => Some(FrameKind::StreamDecode),
            x if x == FrameKind::StreamClose as u32 => Some(FrameKind::StreamClose),
            x if x == FrameKind::StreamTokens as u32 => Some(FrameKind::StreamTokens),
            x if x == FrameKind::StreamFeed as u32 => Some(FrameKind::StreamFeed),
            _ => None,
        }
    }
}

/// Read one frame-kind code from the wire. Returns `None` on a clean
/// socket close (peer closed during recv on no in-flight frame), which
/// callers should treat as end-of-task rather than an error.
pub async fn recv_kind_server(srv: &Mutex<ActivationServer>) -> TransportResult<Option<FrameKind>> {
    let raw = {
        let mut guard = srv.lock().await;
        guard.recv_raw(4).await
    };
    match raw {
        Ok(bytes) => parse_kind(&bytes).map(Some),
        Err(TransportError::SocketClosed) => Ok(None),
        Err(e) => Err(e),
    }
}

pub async fn recv_kind_client(cli: &Mutex<ActivationClient>) -> TransportResult<Option<FrameKind>> {
    let raw = {
        let mut guard = cli.lock().await;
        guard.recv_raw(4).await
    };
    match raw {
        Ok(bytes) => parse_kind(&bytes).map(Some),
        Err(TransportError::SocketClosed) => Ok(None),
        Err(e) => Err(e),
    }
}

fn parse_kind(bytes: &[u8]) -> TransportResult<FrameKind> {
    // `recv_raw(4)` always returns exactly 4 bytes on success.
    debug_assert_eq!(bytes.len(), 4);
    let code = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    FrameKind::from_code(code).ok_or_else(|| {
        TransportError::Io(std::io::Error::other(format!(
            "unknown sparse-MoE frame kind 0x{code:08x}; peer may be on an older Forward layout"
        )))
    })
}

/// Encode hidden state f32 values + shape into a wire tensor.
fn hidden_to_tensor(hidden_f32: &[f32], shape3: [u32; 3]) -> Tensor {
    let mut bytes = Vec::with_capacity(hidden_f32.len() * 4);
    for v in hidden_f32 {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tensor::new(DType::F32, shape3, bytes)
}

fn tensor_to_hidden(t: &Tensor) -> TransportResult<(Vec<f32>, [u32; 3])> {
    if t.dtype != DType::F32 {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "expected F32 hidden tensor, got {:?}",
            t.dtype
        ))));
    }
    let n = t.data.len() / 4;
    let mut out = Vec::with_capacity(n);
    for c in t.data.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok((out, t.shape))
}

/// On-wire encoding of `SamplingConfig`. Fixed 40 bytes BE; the `seed`
/// field uses 0 as the sentinel for "no seed" (the engine treats 0 as
/// invalid anyway — `init_rng` clamps to `max(seed, 1)`). Bytes 28..40 were
/// added in #14 (top_k + frequency/presence penalties); the Forward frame
/// kind was bumped alongside so a 28-byte peer fails fast.
pub const SAMPLING_WIRE_BYTES: usize = 40;

pub fn encode_sampling(cfg: &SamplingConfig, out: &mut [u8; SAMPLING_WIRE_BYTES]) {
    out[0..4].copy_from_slice(&cfg.temperature.to_be_bytes());
    out[4..8].copy_from_slice(&cfg.top_p.to_be_bytes());
    out[8..12].copy_from_slice(&cfg.repetition_penalty.to_be_bytes());
    out[12..20].copy_from_slice(&(cfg.repetition_window as u64).to_be_bytes());
    let seed = cfg.seed.unwrap_or(0);
    out[20..28].copy_from_slice(&seed.to_be_bytes());
    out[28..32].copy_from_slice(&cfg.top_k.to_be_bytes());
    out[32..36].copy_from_slice(&cfg.frequency_penalty.to_be_bytes());
    out[36..40].copy_from_slice(&cfg.presence_penalty.to_be_bytes());
}

pub fn decode_sampling(bytes: &[u8; SAMPLING_WIRE_BYTES]) -> SamplingConfig {
    // Defensive: a malformed or out-of-version peer could send NaN /
    // negative / out-of-range values that would silently poison the
    // sampler (NaN temperature → 1/NaN → all logits NaN → argmax 0
    // every step). Clamp each f32 field to its valid domain and drop
    // NaN to the default.
    let temperature = sanitize_f32(
        f32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        0.0,
        0.0,
    );
    let top_p = sanitize_f32(
        f32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        1.0,
        0.0,
    )
    .min(1.0);
    // repetition_penalty is a divisor in the sampler (`logit / α`), so a wire
    // value of 0 from a corrupt/out-of-version peer would map a positive logit
    // to +inf. Clamp anything <= 0 (and NaN) back to 1.0 (no-op) — the min is
    // MIN_POSITIVE, not 0.0, so exactly-zero falls back too.
    let repetition_penalty = sanitize_f32(
        f32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
        1.0,
        f32::MIN_POSITIVE,
    );
    let rep_window = u64::from_be_bytes([
        bytes[12], bytes[13], bytes[14], bytes[15], bytes[16], bytes[17], bytes[18], bytes[19],
    ]) as usize;
    let seed_raw = u64::from_be_bytes([
        bytes[20], bytes[21], bytes[22], bytes[23], bytes[24], bytes[25], bytes[26], bytes[27],
    ]);
    let top_k = u32::from_be_bytes([bytes[28], bytes[29], bytes[30], bytes[31]]);
    // Penalties may legitimately be negative (OpenAI range -2.0..=2.0), so
    // only guard NaN here rather than clamping to a min like the others.
    let frequency_penalty = sanitize_f32(
        f32::from_be_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]),
        0.0,
        f32::NEG_INFINITY,
    );
    let presence_penalty = sanitize_f32(
        f32::from_be_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]),
        0.0,
        f32::NEG_INFINITY,
    );
    SamplingConfig {
        temperature,
        top_p,
        top_k,
        frequency_penalty,
        presence_penalty,
        repetition_penalty,
        repetition_window: rep_window,
        seed: if seed_raw == 0 { None } else { Some(seed_raw) },
    }
}

/// Replace NaN / -inf / values below `min` with `fallback`. Used by
/// `decode_sampling` to keep wire input from poisoning the sampler.
fn sanitize_f32(x: f32, fallback: f32, min: f32) -> f32 {
    if x.is_nan() || x < min {
        fallback
    } else {
        x
    }
}

/// Send a Forward-shaped frame downstream: kind + past_seq_len (u32 BE) +
/// SamplingConfig block + 1 B `push_history` flag + hidden tensor. Shared by
/// [`send_forward`], [`send_forward_nosample`] and [`send_forward_prefill`] —
/// the kinds carry identical bodies.
///
/// `push_history` tells the last rank whether this forward's sampled token is a
/// *kept* generated token (true ⇒ include it in the rep-penalty history) vs a
/// discarded prefill sample (false). It lets the multi-stage rep-penalty window
/// cover generated tokens only — matching the single-stage path — and is what
/// makes a warm-resumed run byte-identical to a cold one (the skipped prefill
/// forwards would otherwise desync the history). The layout is extended
/// unconditionally (no version byte); mixed builds are covered by the frame-kind
/// bump (0x04→0x0C etc.) — an old peer rejects the new code at `parse_kind`
/// instead of leaving the extra byte in the raw stream.
async fn send_forward_kind(
    cli: &Mutex<ActivationClient>,
    kind: FrameKind,
    past_seq_len: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
    push_history: bool,
) -> TransportResult<()> {
    let mut header = [0u8; 8 + SAMPLING_WIRE_BYTES + 1];
    header[0..4].copy_from_slice(&(kind as u32).to_be_bytes());
    header[4..8].copy_from_slice(&past_seq_len.to_be_bytes());
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    encode_sampling(sampling, &mut sbytes);
    header[8..8 + SAMPLING_WIRE_BYTES].copy_from_slice(&sbytes);
    header[8 + SAMPLING_WIRE_BYTES] = u8::from(push_history);
    let tensor = hidden_to_tensor(hidden_f32, hidden_shape);
    let mut guard = cli.lock().await;
    guard.send_raw(&header).await?;
    match kind {
        FrameKind::ForwardNoSample | FrameKind::ForwardPrefill => {
            send_prefill_hidden_if_opted_in(&mut guard, &tensor).await?;
        }
        _ => {
            guard.send(&tensor).await?;
        }
    }
    Ok(())
}

/// Send a sampling Forward frame downstream: kind + past_seq_len (u32 BE) +
/// 28 B SamplingConfig + 1 B `push_history` + hidden tensor.
pub async fn send_forward(
    cli: &Mutex<ActivationClient>,
    past_seq_len: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
    push_history: bool,
) -> TransportResult<()> {
    send_forward_kind(
        cli,
        FrameKind::Forward,
        past_seq_len,
        sampling,
        hidden_f32,
        hidden_shape,
        push_history,
    )
    .await
}

/// Send a prefill-intermediate Forward ([`FrameKind::ForwardNoSample`]):
/// identical body to [`send_forward`], but the last rank runs its layers
/// without head/sample/record and replies with a dummy `Token(-1)`. Rank 0
/// sends this for every prompt token except the last, so intermediate
/// prefill samples never pollute the last rank's penalty history.
pub async fn send_forward_nosample(
    cli: &Mutex<ActivationClient>,
    past_seq_len: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
) -> TransportResult<()> {
    send_forward_kind(
        cli,
        FrameKind::ForwardNoSample,
        past_seq_len,
        sampling,
        hidden_f32,
        hidden_shape,
        // the sample is discarded, so it never enters the rep-penalty history
        false,
    )
    .await
}

/// Send a STREAMED prefill Forward ([`FrameKind::ForwardPrefill`]): identical
/// body to [`send_forward_nosample`], but one-way — the receiver advances KV
/// and does NOT reply. Rank 0 fires these back-to-back for the prompt tokens
/// (except the last) so they pipeline through the ranks.
pub async fn send_forward_prefill(
    cli: &Mutex<ActivationClient>,
    past_seq_len: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
) -> TransportResult<()> {
    send_forward_kind(
        cli,
        FrameKind::ForwardPrefill,
        past_seq_len,
        sampling,
        hidden_f32,
        hidden_shape,
        // the sample is discarded, so it never enters the rep-penalty history
        false,
    )
    .await
}

/// Receive a Forward frame's body (the kind code has already been
/// consumed by `recv_kind_*`). Returns
/// `(past_seq_len, sampling, push_history, hidden_f32, shape)`.
pub async fn recv_forward_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, SamplingConfig, bool, Vec<f32>, [u32; 3])> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(4 + SAMPLING_WIRE_BYTES + 1).await?;
    if raw.len() != 4 + SAMPLING_WIRE_BYTES + 1 {
        return Err(TransportError::SocketClosed);
    }
    let past_seq_len = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    sbytes.copy_from_slice(&raw[4..4 + SAMPLING_WIRE_BYTES]);
    let sampling = decode_sampling(&sbytes);
    let push_history = raw[4 + SAMPLING_WIRE_BYTES] != 0;
    let (tensor, _) = guard.recv().await?;
    drop(guard);
    let (h, shape) = tensor_to_hidden(&tensor)?;
    Ok((past_seq_len, sampling, push_history, h, shape))
}

/// Send a Reset frame downstream — clears KV state for a new task.
pub async fn send_reset(cli: &Mutex<ActivationClient>) -> TransportResult<()> {
    let mut header = [0u8; 4];
    header[0..4].copy_from_slice(&(FrameKind::Reset as u32).to_be_bytes());
    let mut guard = cli.lock().await;
    guard.send_raw(&header).await?;
    Ok(())
}

async fn send_key_frame(
    cli: &Mutex<ActivationClient>,
    kind: FrameKind,
    key: u64,
) -> TransportResult<()> {
    let mut bytes = [0u8; 12];
    bytes[0..4].copy_from_slice(&(kind as u32).to_be_bytes());
    bytes[4..12].copy_from_slice(&key.to_be_bytes());
    let mut guard = cli.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Send a RestorePrefix frame downstream (one-way): the receiver restores its
/// cached KV slice for `key` before the suffix prefill, then relays.
pub async fn send_restore_prefix(cli: &Mutex<ActivationClient>, key: u64) -> TransportResult<()> {
    send_key_frame(cli, FrameKind::RestorePrefix, key).await
}

/// Send a CachePrefix frame downstream (one-way): the receiver snapshots its
/// current KV slice under `key` after prefill, then relays.
pub async fn send_cache_prefix(cli: &Mutex<ActivationClient>, key: u64) -> TransportResult<()> {
    send_key_frame(cli, FrameKind::CachePrefix, key).await
}

/// Receive an 8 B big-endian u64 key body from upstream (kind already consumed).
pub async fn recv_key_body_server(srv: &Mutex<ActivationServer>) -> TransportResult<u64> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(8).await?;
    drop(guard);
    if raw.len() != 8 {
        return Err(TransportError::SocketClosed);
    }
    Ok(u64::from_be_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]))
}

/// Send a Token frame upstream (last rank → rank 0 path).
/// Body: 8 B big-endian i64 token id.
pub async fn send_token_upstream(
    srv: &Mutex<ActivationServer>,
    token_id: i64,
) -> TransportResult<()> {
    let mut bytes = [0u8; 12];
    bytes[0..4].copy_from_slice(&(FrameKind::Token as u32).to_be_bytes());
    bytes[4..12].copy_from_slice(&token_id.to_be_bytes());
    let mut guard = srv.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Receive a Token frame's body (kind already consumed). Returns the
/// sampled token id.
pub async fn recv_token_body_client(cli: &Mutex<ActivationClient>) -> TransportResult<i64> {
    let mut guard = cli.lock().await;
    let raw = guard.recv_raw(8).await?;
    drop(guard);
    if raw.len() != 8 {
        return Err(TransportError::SocketClosed);
    }
    Ok(i64::from_be_bytes([
        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
    ]))
}

/// Await the single `Token` reply owed to a `Forward` we just sent `down`,
/// bounded by `deadline`.
///
/// Design rule: a reply to in-flight work uses a strict deadline, never the
/// idle ceiling. The underlying [`recv_kind_client`] is idle-tolerant — it
/// waits up to the ~900 s frame-idle ceiling for the next frame to *start* so
/// legitimately idle relays are not killed. That tolerance is exactly wrong
/// here: the frame is already owed. A downstream that dies mid-request (killed
/// peer, black-holed socket with no FIN/RST) would otherwise pin this recv on
/// the idle ceiling — the task never finalizes, and every upstream rank plus
/// the driving API request wedges behind it instead of surfacing a fast error.
/// On timeout this drops the connection and returns `Err`; later sends fail
/// fast with `NotConnected` until the link is re-dialed. The caller
/// picks `deadline` for the frame it just sent; for dsv4's token-at-a-time
/// forwarding that is a single per-token budget
/// ([`cascadia_transport::recv_timeout`]) whether the token is prefill or
/// decode, since each reply carries the same single-token downstream compute.
///
/// Dropping the socket is not optional. Timing out does not cancel the work
/// downstream: the peer is usually alive and still computing, and its `Token`
/// lands on the socket after we stopped waiting. The body is eight raw bytes
/// with no sequence number, so a reused connection hands that reply to the
/// NEXT request — every later token off by one frame, and coherent enough that
/// nothing looks wrong. Where the stale reply is an intermediate window's `-1`
/// ack it is worse than wrong output: rank 0 embeds it as `u32::MAX` and
/// panics out of bounds.
///
/// This is the same hazard [`cascadia_transport::ActivationServer`] poisons its
/// own connection for on a failed reply recv; the deadline here made this the
/// one reply-wait that kept its socket.
pub async fn recv_token_reply(
    down: &Mutex<ActivationClient>,
    deadline: std::time::Duration,
) -> Result<i64, String> {
    match tokio::time::timeout(deadline, async {
        match recv_kind_client(down).await {
            Ok(Some(FrameKind::Token)) => recv_token_body_client(down)
                .await
                .map_err(|e| format!("recv_token: {e}")),
            Ok(Some(other)) => Err(format!("expected Token reply, got {other:?}")),
            Ok(None) => Err("downstream closed before Token".into()),
            Err(e) => Err(format!("recv_kind: {e}")),
        }
    })
    .await
    {
        Ok(res) => res,
        Err(_) => {
            // The inner future — and any guard it held mid-read — is dropped by
            // the time we get here, so re-locking cannot deadlock.
            down.lock().await.close().await;
            Err(format!(
                "reply timeout after {deadline:?}: downstream silent (dead peer?); \
                 connection dropped to avoid reading this reply as the next request's"
            ))
        }
    }
}

// ───────────────────────── Issue-34 Task 1.3: multi-stage KV capture (§8) ─────────────────────────
//
// CAPTURE(epoch, tokens) flows downstream like Forward; each stage snapshots its KV slice under the
// head-assigned `epoch` (so workers never derive it locally, §8) and keys it by `tokens` (so its
// served Manifest carries the prefix the consumer re-validates). CaptureAck(epoch) flows upstream like
// Token; a mid-stage acks up only after its downstream acked, so the head's single ack = "all captured".

/// Hard cap on a Capture frame's token count — bounds the recv-side allocation from the 4-byte count
/// field against a corrupt/adversarial peer (mirrors `MAX_BATCH_COUNT`). 1 Mi ids = 4 MiB worst case.
pub const MAX_CAPTURE_TOKENS: u32 = 1 << 20;

/// Cap on a CaptureV2 frame's tenant byte length — bounds the recv-side allocation the same way
/// `MAX_CAPTURE_TOKENS` does, and no legitimate tenant id approaches it.
pub const MAX_CAPTURE_TENANT_BYTES: u16 = 256;

/// Bound on every CaptureAck wait. An older peer that meets `CaptureV2` errors WITHOUT acking
/// (`from_code` → None), and the only ceiling otherwise is the transport's frame-idle default —
/// reached BEFORE the turn's chunks are returned, so an unbounded wait withholds a finished turn.
/// Capture is best-effort: on timeout the sender warns, skips the capture, and delivers the turn.
pub const CAPTURE_ACK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// Pure frame encoder (testable): kind(4) + epoch(8 BE) + count(4 BE) + count×i32 (BE).
fn capture_frame_bytes(epoch: u64, tokens: &[i32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(16 + tokens.len() * 4);
    b.extend_from_slice(&(FrameKind::Capture as u32).to_be_bytes());
    b.extend_from_slice(&epoch.to_be_bytes());
    b.extend_from_slice(&(tokens.len() as u32).to_be_bytes());
    for &t in tokens {
        b.extend_from_slice(&t.to_be_bytes());
    }
    b
}

/// Pure V2 frame encoder (testable): kind(4) + epoch(8 BE) + tenant_len(2 BE) + tenant UTF-8 +
/// count(4 BE) + count×i32 (BE). Only ever built with a non-empty tenant (empty stays v1).
fn capture_frame_bytes_v2(epoch: u64, tokens: &[i32], tenant: &str) -> Vec<u8> {
    let t = tenant.as_bytes();
    debug_assert!(!t.is_empty() && t.len() <= MAX_CAPTURE_TENANT_BYTES as usize);
    let mut b = Vec::with_capacity(18 + t.len() + tokens.len() * 4);
    b.extend_from_slice(&(FrameKind::CaptureV2 as u32).to_be_bytes());
    b.extend_from_slice(&epoch.to_be_bytes());
    b.extend_from_slice(&(t.len() as u16).to_be_bytes());
    b.extend_from_slice(t);
    b.extend_from_slice(&(tokens.len() as u32).to_be_bytes());
    for &tok in tokens {
        b.extend_from_slice(&tok.to_be_bytes());
    }
    b
}

/// Send a Capture frame downstream (head/mid → next stage). A non-empty `tenant` upgrades the
/// frame to `CaptureV2` so the downstream rank — which never sees the `GenerationTask` — can tag
/// its stashed slice; an empty tenant sends the legacy `Capture` frame byte-identical to today.
pub async fn send_capture(
    cli: &Mutex<ActivationClient>,
    epoch: u64,
    tokens: &[i32],
    tenant: &str,
) -> TransportResult<()> {
    // An oversized tenant must FAIL the capture, never silently fall back to the untagged v1
    // frame: untagged ("") stashes are deliberately servable to ANY partner, so the fallback
    // would convert a length overrun into a cross-tenant read with every guard passing. The
    // caller treats the error as "capture skipped" (best-effort; the turn is still delivered).
    if tenant.len() > MAX_CAPTURE_TENANT_BYTES as usize {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "capture tenant of {} bytes exceeds MAX_CAPTURE_TENANT_BYTES {MAX_CAPTURE_TENANT_BYTES}; \
             refusing the untagged-v1 downgrade",
            tenant.len()
        ))));
    }
    let bytes = if tenant.is_empty() {
        capture_frame_bytes(epoch, tokens)
    } else {
        capture_frame_bytes_v2(epoch, tokens, tenant)
    };
    let mut guard = cli.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Receive a Capture body from upstream (kind already consumed). Returns `(epoch, tokens)`.
pub async fn recv_capture_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u64, Vec<i32>)> {
    let mut guard = srv.lock().await;
    let head = guard.recv_raw(12).await?;
    if head.len() != 12 {
        return Err(TransportError::SocketClosed);
    }
    let epoch = u64::from_be_bytes(head[0..8].try_into().unwrap());
    let count = u32::from_be_bytes(head[8..12].try_into().unwrap());
    if count > MAX_CAPTURE_TOKENS {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "capture token count {count} exceeds MAX_CAPTURE_TOKENS {MAX_CAPTURE_TOKENS}"
        ))));
    }
    let n = count as usize;
    // Chunked: n*4 can exceed the transport's single-read cap (see recv_exact_chunked).
    let body = recv_exact_chunked(&mut guard, n * 4).await?;
    drop(guard);
    let mut tokens = Vec::with_capacity(n);
    for c in body.chunks_exact(4) {
        tokens.push(i32::from_be_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok((epoch, tokens))
}

/// Receive a CaptureV2 body from upstream (kind already consumed). Returns `(epoch, tokens, tenant)`.
pub async fn recv_capture_v2_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u64, Vec<i32>, String)> {
    let mut guard = srv.lock().await;
    let head = guard.recv_raw(10).await?;
    if head.len() != 10 {
        return Err(TransportError::SocketClosed);
    }
    let epoch = u64::from_be_bytes(head[0..8].try_into().unwrap());
    let t_len = u16::from_be_bytes(head[8..10].try_into().unwrap());
    if t_len == 0 || t_len > MAX_CAPTURE_TENANT_BYTES {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "capture tenant length {t_len} outside (0, {MAX_CAPTURE_TENANT_BYTES}]"
        ))));
    }
    let t_raw = guard.recv_raw(t_len as usize).await?;
    if t_raw.len() != t_len as usize {
        return Err(TransportError::SocketClosed);
    }
    let tenant = String::from_utf8(t_raw)
        .map_err(|_| TransportError::Io(std::io::Error::other("capture tenant not UTF-8")))?;
    let cnt_raw = guard.recv_raw(4).await?;
    if cnt_raw.len() != 4 {
        return Err(TransportError::SocketClosed);
    }
    let count = u32::from_be_bytes(cnt_raw[0..4].try_into().unwrap());
    if count > MAX_CAPTURE_TOKENS {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "capture token count {count} exceeds MAX_CAPTURE_TOKENS {MAX_CAPTURE_TOKENS}"
        ))));
    }
    let n = count as usize;
    // Chunked: n*4 can exceed the transport's single-read cap (see recv_exact_chunked).
    let body = recv_exact_chunked(&mut guard, n * 4).await?;
    drop(guard);
    let mut tokens = Vec::with_capacity(n);
    for c in body.chunks_exact(4) {
        tokens.push(i32::from_be_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok((epoch, tokens, tenant))
}

/// Read exactly `total` bytes as ≤[`MAX_RAW_BYTES`] chunks. `recv_raw` refuses any single read
/// over the transport cap BEFORE consuming a byte, so one over-cap read of an in-band frame body
/// leaves the body in the stream and desyncs every later frame (token payload parsed as frame
/// kinds). RESTORE's carried blob already reads chunked; CAPTURE's token body was missed — its
/// ceiling was ≈16,381 tokens, and `tokens = prompt ++ generated` grows past that in any long
/// session. `total` must already be validated against its own cap by the caller.
async fn recv_exact_chunked(
    guard: &mut ActivationServer,
    total: usize,
) -> TransportResult<Vec<u8>> {
    let mut out = Vec::with_capacity(total);
    let mut remaining = total;
    while remaining > 0 {
        let take = remaining.min(MAX_RAW_BYTES);
        let chunk = guard.recv_raw(take).await?;
        if chunk.len() != take {
            return Err(TransportError::SocketClosed);
        }
        out.extend_from_slice(&chunk);
        remaining -= take;
    }
    Ok(out)
}

/// Send a CaptureAck frame upstream (stage → head-ward). Body: 8 B BE epoch.
pub async fn send_capture_ack_upstream(
    srv: &Mutex<ActivationServer>,
    epoch: u64,
) -> TransportResult<()> {
    let mut bytes = [0u8; 12];
    bytes[0..4].copy_from_slice(&(FrameKind::CaptureAck as u32).to_be_bytes());
    bytes[4..12].copy_from_slice(&epoch.to_be_bytes());
    let mut guard = srv.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Receive a CaptureAck body from downstream (kind already consumed). Returns the acked epoch.
pub async fn recv_capture_ack_body_client(cli: &Mutex<ActivationClient>) -> TransportResult<u64> {
    let mut guard = cli.lock().await;
    let raw = guard.recv_raw(8).await?;
    drop(guard);
    if raw.len() != 8 {
        return Err(TransportError::SocketClosed);
    }
    Ok(u64::from_be_bytes(raw[0..8].try_into().unwrap()))
}

// ───────────────────────── Issue-34 consume path: multi-stage KV RESTORE (§8) ─────────────────────────
//
// RESTORE(epoch) flows downstream like Capture but carries NO token body — the epoch alone keys each
// rank's existing CAPTURE stash. RestoreAck(epoch, verdict) flows upstream like CaptureAck; a mid-stage
// folds its downstream verdict into its own (local && down) so the head's single verdict==1 means every
// stage restored. Any miss anywhere ⇒ verdict 0 ⇒ the head discards and cold-runs (all-or-nothing).

/// Pure frame encoder (testable): kind(4) + epoch(8 BE). No token body (unlike Capture).
fn restore_frame_bytes(epoch: u64) -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    b.extend_from_slice(&(FrameKind::Restore as u32).to_be_bytes());
    b.extend_from_slice(&epoch.to_be_bytes());
    b
}

/// Pure ack encoder (testable): kind(4) + epoch(8 BE) + verdict(1).
fn restore_ack_bytes(epoch: u64, verdict: u8) -> [u8; 13] {
    let mut bytes = [0u8; 13];
    bytes[0..4].copy_from_slice(&(FrameKind::RestoreAck as u32).to_be_bytes());
    bytes[4..12].copy_from_slice(&epoch.to_be_bytes());
    bytes[12] = verdict;
    bytes
}

/// Send a Restore frame downstream (head/mid → next stage).
pub async fn send_restore(cli: &Mutex<ActivationClient>, epoch: u64) -> TransportResult<()> {
    let bytes = restore_frame_bytes(epoch);
    let mut guard = cli.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Receive a Restore body from upstream (kind already consumed). Returns the epoch to restore under.
pub async fn recv_restore_body_server(srv: &Mutex<ActivationServer>) -> TransportResult<u64> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(8).await?;
    drop(guard);
    if raw.len() != 8 {
        return Err(TransportError::SocketClosed);
    }
    Ok(u64::from_be_bytes(raw[0..8].try_into().unwrap()))
}

/// Hard cap on a RestoreCarry blob — bounds the recv-side allocation from the 4-byte length field
/// against a corrupt/adversarial peer (mirrors `MAX_CAPTURE_TOKENS`). The opaque f32 KV slice is
/// ~tens of MiB for a small model; 512 MiB is a generous upper bound.
pub const MAX_RESTORE_BLOB_BYTES: u32 = 512 << 20;

/// Pure RestoreCarry encoder (testable): kind(4) + epoch(8 BE) + blob_len(4 BE) + blob.
fn restore_carry_bytes(epoch: u64, blob: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(16 + blob.len());
    b.extend_from_slice(&(FrameKind::RestoreCarry as u32).to_be_bytes());
    b.extend_from_slice(&epoch.to_be_bytes());
    b.extend_from_slice(&(blob.len() as u32).to_be_bytes());
    b.extend_from_slice(blob);
    b
}

/// Send a RestoreCarry frame downstream (head → next stage), carrying the pulled slice blob inline.
pub async fn send_restore_carry(
    cli: &Mutex<ActivationClient>,
    epoch: u64,
    blob: &[u8],
) -> TransportResult<()> {
    let bytes = restore_carry_bytes(epoch, blob);
    let mut guard = cli.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Receive a RestoreCarry body from upstream (kind already consumed). Returns `(epoch, blob)`.
///
/// The KV blob routinely exceeds `recv_raw`'s per-read cap ([`MAX_RAW_BYTES`], 64 KiB) — a real
/// model's slice is many MiB — so read it in `MAX_RAW_BYTES` chunks. ALWAYS consume exactly `len`
/// bytes off the wire (accept OR drain), so a rejected/oversized frame never leaves the framed pipeline
/// stream desynced. A blob over [`MAX_RESTORE_BLOB_BYTES`] is drained in-chunks (bounded allocation)
/// and rejected. The sender writes the blob contiguously (`send_raw` is uncapped), so the wire format
/// is unchanged — only the read is chunked.
pub async fn recv_restore_carry_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u64, Vec<u8>)> {
    let mut guard = srv.lock().await;
    let head = guard.recv_raw(12).await?;
    if head.len() != 12 {
        return Err(TransportError::SocketClosed);
    }
    let epoch = u64::from_be_bytes(head[0..8].try_into().unwrap());
    let len = u32::from_be_bytes(head[8..12].try_into().unwrap()) as usize;
    // Over the accept ceiling ⇒ drain (discard) rather than assemble, but still consume every byte.
    let accept = len <= MAX_RESTORE_BLOB_BYTES as usize;
    let mut blob = Vec::new();
    let mut remaining = len;
    while remaining > 0 {
        let take = remaining.min(MAX_RAW_BYTES);
        let chunk = guard.recv_raw(take).await?;
        if chunk.len() != take {
            return Err(TransportError::SocketClosed);
        }
        if accept {
            blob.extend_from_slice(&chunk);
        }
        remaining -= take;
    }
    drop(guard);
    if !accept {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "restore-carry blob {len} exceeds MAX_RESTORE_BLOB_BYTES {MAX_RESTORE_BLOB_BYTES}"
        ))));
    }
    Ok((epoch, blob))
}

/// Send a RestoreAck frame upstream (stage → head-ward). Body: kind(4) + epoch(8 BE) + verdict(1).
pub async fn send_restore_ack_upstream(
    srv: &Mutex<ActivationServer>,
    epoch: u64,
    verdict: u8,
) -> TransportResult<()> {
    let bytes = restore_ack_bytes(epoch, verdict);
    let mut guard = srv.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Receive a RestoreAck body from downstream (kind already consumed). Returns `(epoch, verdict)`.
pub async fn recv_restore_ack_body_client(
    cli: &Mutex<ActivationClient>,
) -> TransportResult<(u64, u8)> {
    let mut guard = cli.lock().await;
    let raw = guard.recv_raw(9).await?;
    drop(guard);
    if raw.len() != 9 {
        return Err(TransportError::SocketClosed);
    }
    let epoch = u64::from_be_bytes(raw[0..8].try_into().unwrap());
    Ok((epoch, raw[8]))
}

/// Bound on every RestoreAck wait. Same design rule as [`recv_token_reply`]: a reply to in-flight
/// work uses a strict deadline, never the ~900 s frame-idle ceiling — RESTORE runs at admission
/// (`step_first`), so an unbounded wait stalls every warm-hit request behind a silent downstream,
/// and an older peer that errors on the frame never acks at all. Matches ov-runtime's
/// `RESTORE_ACK_TIMEOUT`.
pub const RESTORE_ACK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// Await the RestoreAck verdict for a RESTORE/RESTORE_CARRY just sent on `down`, bounded by
/// [`RESTORE_ACK_TIMEOUT`]. On timeout the connection is dropped — same hazard
/// [`recv_token_reply`] documents: the late ack (13 raw bytes, no sequence number) would otherwise
/// be read as the next exchange's reply on a reused connection.
pub async fn recv_restore_verdict(down: &Mutex<ActivationClient>) -> Result<bool, String> {
    match tokio::time::timeout(RESTORE_ACK_TIMEOUT, async {
        match recv_kind_client(down).await {
            Ok(Some(FrameKind::RestoreAck)) => recv_restore_ack_body_client(down)
                .await
                .map(|(_, v)| v == 1)
                .map_err(|e| format!("recv_restore_ack: {e}")),
            Ok(Some(other)) => Err(format!("expected RestoreAck, got {other:?}")),
            Ok(None) => Err("downstream closed during restore-ack".into()),
            Err(e) => Err(format!("recv_kind (restore-ack): {e}")),
        }
    })
    .await
    {
        Ok(res) => res,
        Err(_) => {
            // The inner future — and any guard it held mid-read — is dropped by
            // the time we get here, so re-locking cannot deadlock.
            down.lock().await.close().await;
            Err(format!(
                "restore ack timeout after {RESTORE_ACK_TIMEOUT:?}: downstream silent (dead peer?); \
                 connection dropped to avoid reading the late ack as the next exchange's reply"
            ))
        }
    }
}

#[cfg(test)]
mod capture_frame_tests {
    use super::*;

    #[test]
    fn capture_frame_bytes_layout_roundtrips() {
        let toks = vec![1, -2, 300, i32::MIN, i32::MAX, 0];
        let epoch = 0xDEAD_BEEF_0000_0001u64;
        let b = capture_frame_bytes(epoch, &toks);
        assert_eq!(b[0..4], (FrameKind::Capture as u32).to_be_bytes());
        assert_eq!(u64::from_be_bytes(b[4..12].try_into().unwrap()), epoch);
        assert_eq!(
            u32::from_be_bytes(b[12..16].try_into().unwrap()),
            toks.len() as u32
        );
        let got: Vec<i32> = b[16..]
            .chunks_exact(4)
            .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got, toks);
        assert_eq!(b.len(), 16 + toks.len() * 4);
    }

    #[test]
    fn capture_v2_frame_bytes_layout_roundtrips() {
        let toks = vec![7, -8, 0, i32::MAX];
        let epoch = 0xCAFE_F00D_0000_0002u64;
        let tenant = "tenant-a";
        let b = capture_frame_bytes_v2(epoch, &toks, tenant);
        assert_eq!(b[0..4], (FrameKind::CaptureV2 as u32).to_be_bytes());
        assert_eq!(u64::from_be_bytes(b[4..12].try_into().unwrap()), epoch);
        let t_len = u16::from_be_bytes(b[12..14].try_into().unwrap()) as usize;
        assert_eq!(t_len, tenant.len());
        assert_eq!(&b[14..14 + t_len], tenant.as_bytes());
        let c0 = 14 + t_len;
        assert_eq!(
            u32::from_be_bytes(b[c0..c0 + 4].try_into().unwrap()),
            toks.len() as u32
        );
        let got: Vec<i32> = b[c0 + 4..]
            .chunks_exact(4)
            .map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got, toks);
        assert_eq!(b.len(), 18 + t_len + toks.len() * 4);
    }

    #[test]
    fn capture_v2_code_is_appended_and_distinct() {
        // The legacy v1 frame must stay byte-identical (an empty tenant keeps sending it), and the
        // v2 code must collide with nothing existing.
        assert_eq!(FrameKind::CaptureV2 as u32, 0x53_4D_4532);
        for k in [
            FrameKind::Forward,
            FrameKind::Reset,
            FrameKind::Token,
            FrameKind::ForwardBatch,
            FrameKind::TokenBatch,
            FrameKind::ForwardNoSample,
            FrameKind::ForwardPrefill,
            FrameKind::Capture,
            FrameKind::CaptureAck,
            FrameKind::Restore,
            FrameKind::RestoreAck,
            FrameKind::RestoreCarry,
        ] {
            assert_ne!(FrameKind::CaptureV2 as u32, k as u32);
        }
        assert_eq!(
            FrameKind::from_code(FrameKind::CaptureV2 as u32),
            Some(FrameKind::CaptureV2)
        );
    }

    #[test]
    fn restore_carry_bytes_layout_roundtrips() {
        let blob = vec![0u8, 1, 2, 255, 128, 7, 42];
        let epoch = 0x0102_0304_0506_0708u64;
        let b = restore_carry_bytes(epoch, &blob);
        assert_eq!(b[0..4], (FrameKind::RestoreCarry as u32).to_be_bytes());
        assert_eq!(u64::from_be_bytes(b[4..12].try_into().unwrap()), epoch);
        assert_eq!(
            u32::from_be_bytes(b[12..16].try_into().unwrap()),
            blob.len() as u32
        );
        assert_eq!(&b[16..], &blob[..]);
        assert_eq!(b.len(), 16 + blob.len());
        // Empty blob: header only, len field 0.
        let e = restore_carry_bytes(epoch, &[]);
        assert_eq!(u32::from_be_bytes(e[12..16].try_into().unwrap()), 0);
        assert_eq!(e.len(), 16);
        // Appended code, distinct from Restore/RestoreAck.
        assert_ne!(FrameKind::RestoreCarry as u32, FrameKind::Restore as u32);
        assert_eq!(
            FrameKind::from_code(FrameKind::RestoreCarry as u32),
            Some(FrameKind::RestoreCarry)
        );
    }

    #[test]
    fn capture_frame_bytes_empty_tokens() {
        let b = capture_frame_bytes(7, &[]);
        assert_eq!(b.len(), 16);
        assert_eq!(u32::from_be_bytes(b[12..16].try_into().unwrap()), 0);
    }

    #[test]
    fn restore_frame_bytes_layout() {
        let epoch = 0xDEAD_BEEF_0000_0001u64;
        let b = restore_frame_bytes(epoch);
        assert_eq!(b.len(), 12);
        assert_eq!(b[0..4], (FrameKind::Restore as u32).to_be_bytes());
        assert_eq!(u64::from_be_bytes(b[4..12].try_into().unwrap()), epoch);
    }

    #[test]
    fn restore_ack_bytes_verdict_roundtrips() {
        let epoch = 0x0102_0304_0506_0708u64;
        for verdict in [0u8, 1u8] {
            let b = restore_ack_bytes(epoch, verdict);
            assert_eq!(b.len(), 13);
            assert_eq!(b[0..4], (FrameKind::RestoreAck as u32).to_be_bytes());
            // Decode exactly as `recv_restore_ack_body_client` does (after the 4-byte kind is consumed).
            assert_eq!(u64::from_be_bytes(b[4..12].try_into().unwrap()), epoch);
            assert_eq!(b[12], verdict);
        }
    }

    #[test]
    fn restore_and_ack_codes_are_distinct_and_recognized() {
        // Appended codes must round-trip through `from_code` and not collide with existing kinds.
        assert_eq!(
            FrameKind::from_code(FrameKind::Restore as u32),
            Some(FrameKind::Restore)
        );
        assert_eq!(
            FrameKind::from_code(FrameKind::RestoreAck as u32),
            Some(FrameKind::RestoreAck)
        );
        assert_ne!(FrameKind::Restore as u32, FrameKind::Capture as u32);
        assert_ne!(FrameKind::RestoreAck as u32, FrameKind::CaptureAck as u32);
    }
}

/// Hard cap on the number of hidden positions one ForwardBatch /
/// TokenBatch frame can carry. Caps the worst-case allocation on the
/// receiving side so an adversarial / corrupt peer cannot ask us to
/// allocate megabytes of token-buffer or hidden-state buffer from a
/// 4-byte count field. 256 is well above any sensible spec-decode K
/// (the reference implementation uses K=8; even K=64 is extreme).
pub const MAX_BATCH_COUNT: u32 = 256;

/// Send a ForwardBatch frame downstream: kind + past_seq_len_start
/// (u32 BE) + batch_count (u32 BE) + 28 B SamplingConfig + hidden tensor.
///
/// `hidden_f32` must be `[1, batch_count, hidden_size]` row-major. The
/// receiver runs `batch_count` sequential single-token forwards
/// internally, each occupying KV slot `past_seq_len_start + i`.
pub async fn send_forward_batch(
    cli: &Mutex<ActivationClient>,
    past_seq_len_start: u32,
    batch_count: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
) -> TransportResult<()> {
    send_forward_batch_kind(
        FrameKind::ForwardBatch,
        cli,
        past_seq_len_start,
        batch_count,
        sampling,
        hidden_f32,
        hidden_shape,
    )
    .await
}

/// Like [`send_forward_batch`], but tags the frame [`FrameKind::ForwardBatchPrefill`]
/// so the last rank samples only the final row (prompt prefill, not spec-verify).
pub async fn send_forward_batch_prefill(
    cli: &Mutex<ActivationClient>,
    past_seq_len_start: u32,
    batch_count: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
) -> TransportResult<()> {
    send_forward_batch_kind(
        FrameKind::ForwardBatchPrefill,
        cli,
        past_seq_len_start,
        batch_count,
        sampling,
        hidden_f32,
        hidden_shape,
    )
    .await
}

/// Like [`send_forward_batch_prefill`], but tags the frame
/// [`FrameKind::ForwardBatchPrefillNoSample`] so the last rank advances KV over
/// the rows without sampling or recording — an intermediate window of a prompt
/// longer than [`MAX_BATCH_COUNT`]. Replies with a dummy `Token(-1)` ack.
pub async fn send_forward_batch_prefill_nosample(
    cli: &Mutex<ActivationClient>,
    past_seq_len_start: u32,
    batch_count: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
) -> TransportResult<()> {
    send_forward_batch_kind(
        FrameKind::ForwardBatchPrefillNoSample,
        cli,
        past_seq_len_start,
        batch_count,
        sampling,
        hidden_f32,
        hidden_shape,
    )
    .await
}

async fn send_forward_batch_kind(
    kind: FrameKind,
    cli: &Mutex<ActivationClient>,
    past_seq_len_start: u32,
    batch_count: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
) -> TransportResult<()> {
    if batch_count == 0 || batch_count > MAX_BATCH_COUNT {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "send_forward_batch: batch_count {batch_count} out of range 1..={MAX_BATCH_COUNT}"
        ))));
    }
    if hidden_shape[1] != batch_count {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "send_forward_batch: shape[1]={} does not match batch_count={batch_count}",
            hidden_shape[1]
        ))));
    }
    let expected =
        (hidden_shape[0] as usize) * (hidden_shape[1] as usize) * (hidden_shape[2] as usize);
    if hidden_f32.len() != expected {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "send_forward_batch: hidden.len={} != prod(shape)={expected}",
            hidden_f32.len()
        ))));
    }
    let mut header = [0u8; 12 + SAMPLING_WIRE_BYTES];
    header[0..4].copy_from_slice(&(kind as u32).to_be_bytes());
    header[4..8].copy_from_slice(&past_seq_len_start.to_be_bytes());
    header[8..12].copy_from_slice(&batch_count.to_be_bytes());
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    encode_sampling(sampling, &mut sbytes);
    header[12..12 + SAMPLING_WIRE_BYTES].copy_from_slice(&sbytes);
    let tensor = hidden_to_tensor(hidden_f32, hidden_shape);
    let mut guard = cli.lock().await;
    guard.send_raw(&header).await?;
    match kind {
        FrameKind::ForwardBatchPrefill | FrameKind::ForwardBatchPrefillNoSample => {
            send_prefill_hidden_if_opted_in(&mut guard, &tensor).await?;
        }
        _ => {
            guard.send(&tensor).await?;
        }
    }
    Ok(())
}

/// Receive a ForwardBatch frame's body (kind already consumed). Returns
/// `(past_seq_len_start, batch_count, sampling, hidden_f32, shape)`.
///
/// The receiver is expected to run `batch_count` sequential forwards
/// internally, each pulling the corresponding `[hidden_size]` row out of
/// the returned `hidden_f32` buffer.
pub async fn recv_forward_batch_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, u32, SamplingConfig, Vec<f32>, [u32; 3])> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(8 + SAMPLING_WIRE_BYTES).await?;
    if raw.len() != 8 + SAMPLING_WIRE_BYTES {
        return Err(TransportError::SocketClosed);
    }
    let past_seq_len_start = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let batch_count = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if batch_count == 0 || batch_count > MAX_BATCH_COUNT {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "recv_forward_batch_body: batch_count {batch_count} out of range 1..={MAX_BATCH_COUNT}"
        ))));
    }
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    sbytes.copy_from_slice(&raw[8..8 + SAMPLING_WIRE_BYTES]);
    let sampling = decode_sampling(&sbytes);
    let (tensor, _) = guard.recv().await?;
    drop(guard);
    if tensor.shape[1] != batch_count {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "recv_forward_batch_body: tensor shape[1]={} != batch_count={batch_count}",
            tensor.shape[1]
        ))));
    }
    let (h, shape) = tensor_to_hidden(&tensor)?;
    Ok((past_seq_len_start, batch_count, sampling, h, shape))
}

/// Send a TokenBatch frame upstream: K sampled token ids in one frame.
pub async fn send_token_batch_upstream(
    srv: &Mutex<ActivationServer>,
    tokens: &[i64],
) -> TransportResult<()> {
    let n = tokens.len();
    if n == 0 || n > MAX_BATCH_COUNT as usize {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "send_token_batch_upstream: tokens.len={n} out of range 1..={MAX_BATCH_COUNT}"
        ))));
    }
    let mut bytes = Vec::with_capacity(8 + n * 8);
    bytes.extend_from_slice(&(FrameKind::TokenBatch as u32).to_be_bytes());
    bytes.extend_from_slice(&(n as u32).to_be_bytes());
    for &t in tokens {
        bytes.extend_from_slice(&t.to_be_bytes());
    }
    let mut guard = srv.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Receive a TokenBatch frame's body (kind already consumed). Returns
/// the K sampled token ids.
pub async fn recv_token_batch_body_client(
    cli: &Mutex<ActivationClient>,
) -> TransportResult<Vec<i64>> {
    let mut guard = cli.lock().await;
    let header = guard.recv_raw(4).await?;
    if header.len() != 4 {
        return Err(TransportError::SocketClosed);
    }
    let n = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    if n == 0 || n > MAX_BATCH_COUNT {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "recv_token_batch_body: batch_count {n} out of range 1..={MAX_BATCH_COUNT}"
        ))));
    }
    let raw = guard.recv_raw((n as usize) * 8).await?;
    drop(guard);
    if raw.len() != (n as usize) * 8 {
        return Err(TransportError::SocketClosed);
    }
    let mut tokens = Vec::with_capacity(n as usize);
    for i in 0..(n as usize) {
        let off = i * 8;
        tokens.push(i64::from_be_bytes([
            raw[off],
            raw[off + 1],
            raw[off + 2],
            raw[off + 3],
            raw[off + 4],
            raw[off + 5],
            raw[off + 6],
            raw[off + 7],
        ]));
    }
    Ok(tokens)
}

// ───────────────────────── multi-stream pipeline frames ─────────────────────────

/// Rows one stream frame may carry (streams per decode step, or prompt rows
/// of one prefill).
pub const MAX_STREAM_ROWS: u32 = MAX_BATCH_COUNT;

fn be_u32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

/// down: open `slot` with `rows` prompt positions (`hidden` = `[rows, h]`).
pub async fn send_stream_open(
    cli: &Mutex<ActivationClient>,
    batch_id: u32,
    slot: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    rows: u32,
    h: u32,
) -> TransportResult<()> {
    let mut header = [0u8; 16 + SAMPLING_WIRE_BYTES];
    header[0..4].copy_from_slice(&(FrameKind::StreamOpen as u32).to_be_bytes());
    header[4..8].copy_from_slice(&batch_id.to_be_bytes());
    header[8..12].copy_from_slice(&slot.to_be_bytes());
    header[12..16].copy_from_slice(&rows.to_be_bytes());
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    encode_sampling(sampling, &mut sbytes);
    header[16..].copy_from_slice(&sbytes);
    let tensor = hidden_to_tensor(hidden_f32, [1, rows, h]);
    let mut guard = cli.lock().await;
    guard.send_raw(&header).await?;
    send_prefill_hidden_if_opted_in(&mut guard, &tensor).await?;
    Ok(())
}

/// Body of a `StreamOpen` (kind consumed): `(batch_id, slot, rows, sampling, hidden)`.
pub async fn recv_stream_open_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, u32, u32, SamplingConfig, Vec<f32>)> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(12 + SAMPLING_WIRE_BYTES).await?;
    if raw.len() != 12 + SAMPLING_WIRE_BYTES {
        return Err(TransportError::SocketClosed);
    }
    let (batch_id, slot, rows) = (be_u32(&raw[0..4]), be_u32(&raw[4..8]), be_u32(&raw[8..12]));
    if rows == 0 || rows > MAX_STREAM_ROWS {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream open: rows {rows} out of range 1..={MAX_STREAM_ROWS}"
        ))));
    }
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    sbytes.copy_from_slice(&raw[12..]);
    let sampling = decode_sampling(&sbytes);
    let (tensor, _) = guard.recv().await?;
    drop(guard);
    if tensor.shape[1] != rows {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream open: tensor shape[1]={} != rows {rows}",
            tensor.shape[1]
        ))));
    }
    let (h, _) = tensor_to_hidden(&tensor)?;
    Ok((batch_id, slot, rows, sampling, h))
}

/// `StreamFeed` flag: this is the prompt's first window, open the slot.
pub const STREAM_FEED_OPEN: u32 = 1;
/// `StreamFeed` flag: this is the prompt's last window, sample its final row
/// and reply `StreamTokens`.
pub const STREAM_FEED_FINAL: u32 = 2;

/// down: `rows` more prompt positions of `slot` (see [`FrameKind::StreamFeed`]).
#[allow(clippy::too_many_arguments)]
pub async fn send_stream_feed(
    cli: &Mutex<ActivationClient>,
    batch_id: u32,
    slot: u32,
    flags: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    rows: u32,
    h: u32,
) -> TransportResult<()> {
    let mut header = [0u8; 20 + SAMPLING_WIRE_BYTES];
    header[0..4].copy_from_slice(&(FrameKind::StreamFeed as u32).to_be_bytes());
    header[4..8].copy_from_slice(&batch_id.to_be_bytes());
    header[8..12].copy_from_slice(&slot.to_be_bytes());
    header[12..16].copy_from_slice(&rows.to_be_bytes());
    header[16..20].copy_from_slice(&flags.to_be_bytes());
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    encode_sampling(sampling, &mut sbytes);
    header[20..].copy_from_slice(&sbytes);
    let tensor = hidden_to_tensor(hidden_f32, [1, rows, h]);
    let mut guard = cli.lock().await;
    guard.send_raw(&header).await?;
    send_prefill_hidden_if_opted_in(&mut guard, &tensor).await?;
    Ok(())
}

/// Body of a `StreamFeed` (kind consumed): `(batch_id, slot, rows, flags, sampling, hidden)`.
pub async fn recv_stream_feed_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, u32, u32, u32, SamplingConfig, Vec<f32>)> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(16 + SAMPLING_WIRE_BYTES).await?;
    if raw.len() != 16 + SAMPLING_WIRE_BYTES {
        return Err(TransportError::SocketClosed);
    }
    let (batch_id, slot, rows, flags) = (
        be_u32(&raw[0..4]),
        be_u32(&raw[4..8]),
        be_u32(&raw[8..12]),
        be_u32(&raw[12..16]),
    );
    if rows == 0 || rows > MAX_STREAM_ROWS {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream feed: rows {rows} out of range 1..={MAX_STREAM_ROWS}"
        ))));
    }
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    sbytes.copy_from_slice(&raw[16..]);
    let sampling = decode_sampling(&sbytes);
    let (tensor, _) = guard.recv().await?;
    drop(guard);
    if tensor.shape[1] != rows {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream feed: tensor shape[1]={} != rows {rows}",
            tensor.shape[1]
        ))));
    }
    let (h, _) = tensor_to_hidden(&tensor)?;
    Ok((batch_id, slot, rows, flags, sampling, h))
}

/// down: one decode token for each `(slot, pos)` (`hidden` = `[rows.len(), h]`).
pub async fn send_stream_decode(
    cli: &Mutex<ActivationClient>,
    batch_id: u32,
    rows: &[(u32, u32)],
    hidden_f32: &[f32],
    h: u32,
) -> TransportResult<()> {
    let n = rows.len() as u32;
    if n == 0 || n > MAX_STREAM_ROWS {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream decode: rows {n} out of range 1..={MAX_STREAM_ROWS}"
        ))));
    }
    let mut header = Vec::with_capacity(12 + rows.len() * 8);
    header.extend_from_slice(&(FrameKind::StreamDecode as u32).to_be_bytes());
    header.extend_from_slice(&batch_id.to_be_bytes());
    header.extend_from_slice(&n.to_be_bytes());
    for &(slot, pos) in rows {
        header.extend_from_slice(&slot.to_be_bytes());
        header.extend_from_slice(&pos.to_be_bytes());
    }
    let tensor = hidden_to_tensor(hidden_f32, [1, n, h]);
    let mut guard = cli.lock().await;
    guard.send_raw(&header).await?;
    guard.send(&tensor).await?;
    Ok(())
}

/// Body of a `StreamDecode` (kind consumed): `(batch_id, [(slot, pos)], hidden)`.
pub async fn recv_stream_decode_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, Vec<(u32, u32)>, Vec<f32>)> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(8).await?;
    if raw.len() != 8 {
        return Err(TransportError::SocketClosed);
    }
    let (batch_id, n) = (be_u32(&raw[0..4]), be_u32(&raw[4..8]));
    if n == 0 || n > MAX_STREAM_ROWS {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream decode: rows {n} out of range 1..={MAX_STREAM_ROWS}"
        ))));
    }
    let raw = guard.recv_raw(n as usize * 8).await?;
    if raw.len() != n as usize * 8 {
        return Err(TransportError::SocketClosed);
    }
    let rows: Vec<(u32, u32)> = raw
        .chunks_exact(8)
        .map(|c| (be_u32(&c[0..4]), be_u32(&c[4..8])))
        .collect();
    let (tensor, _) = guard.recv().await?;
    drop(guard);
    if tensor.shape[1] != n {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream decode: tensor shape[1]={} != rows {n}",
            tensor.shape[1]
        ))));
    }
    let (h, _) = tensor_to_hidden(&tensor)?;
    Ok((batch_id, rows, h))
}

/// down, one-way: release `slot` on every downstream rank.
pub async fn send_stream_close(cli: &Mutex<ActivationClient>, slot: u32) -> TransportResult<()> {
    let mut bytes = [0u8; 8];
    bytes[0..4].copy_from_slice(&(FrameKind::StreamClose as u32).to_be_bytes());
    bytes[4..8].copy_from_slice(&slot.to_be_bytes());
    let mut guard = cli.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Body of a `StreamClose` (kind consumed): the slot.
pub async fn recv_stream_close_body_server(srv: &Mutex<ActivationServer>) -> TransportResult<u32> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(4).await?;
    drop(guard);
    if raw.len() != 4 {
        return Err(TransportError::SocketClosed);
    }
    Ok(be_u32(&raw))
}

/// up: the sampled token of each `(slot, token)` for `batch_id`.
pub async fn send_stream_tokens_upstream(
    srv: &Mutex<ActivationServer>,
    batch_id: u32,
    tokens: &[(u32, i64)],
) -> TransportResult<()> {
    let n = tokens.len() as u32;
    if n == 0 || n > MAX_STREAM_ROWS {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream tokens: rows {n} out of range 1..={MAX_STREAM_ROWS}"
        ))));
    }
    let mut bytes = Vec::with_capacity(12 + tokens.len() * 12);
    bytes.extend_from_slice(&(FrameKind::StreamTokens as u32).to_be_bytes());
    bytes.extend_from_slice(&batch_id.to_be_bytes());
    bytes.extend_from_slice(&n.to_be_bytes());
    for &(slot, tok) in tokens {
        bytes.extend_from_slice(&slot.to_be_bytes());
        bytes.extend_from_slice(&tok.to_be_bytes());
    }
    let mut guard = srv.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Body of a `StreamTokens` (kind consumed): `(batch_id, [(slot, token)])`.
pub async fn recv_stream_tokens_body_client(
    cli: &Mutex<ActivationClient>,
) -> TransportResult<(u32, Vec<(u32, i64)>)> {
    let mut guard = cli.lock().await;
    let raw = guard.recv_raw(8).await?;
    if raw.len() != 8 {
        return Err(TransportError::SocketClosed);
    }
    let (batch_id, n) = (be_u32(&raw[0..4]), be_u32(&raw[4..8]));
    if n == 0 || n > MAX_STREAM_ROWS {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream tokens: rows {n} out of range 1..={MAX_STREAM_ROWS}"
        ))));
    }
    let raw = guard.recv_raw(n as usize * 12).await?;
    drop(guard);
    if raw.len() != n as usize * 12 {
        return Err(TransportError::SocketClosed);
    }
    let toks = raw
        .chunks_exact(12)
        .map(|c| {
            (
                be_u32(&c[0..4]),
                i64::from_be_bytes([c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11]]),
            )
        })
        .collect();
    Ok((batch_id, toks))
}

/// Await the `StreamTokens` reply owed to a stream frame just sent `down`,
/// bounded by `deadline` (same drop-on-timeout rule as [`recv_token_reply`]).
pub async fn recv_stream_tokens_reply(
    down: &Mutex<ActivationClient>,
    deadline: std::time::Duration,
) -> Result<(u32, Vec<(u32, i64)>), String> {
    match tokio::time::timeout(deadline, async {
        match recv_kind_client(down).await {
            Ok(Some(FrameKind::StreamTokens)) => recv_stream_tokens_body_client(down)
                .await
                .map_err(|e| format!("recv_stream_tokens: {e}")),
            Ok(Some(other)) => Err(format!("expected StreamTokens reply, got {other:?}")),
            Ok(None) => Err("downstream closed before StreamTokens".into()),
            Err(e) => Err(format!("recv_kind: {e}")),
        }
    })
    .await
    {
        Ok(res) => res,
        Err(_) => {
            down.lock().await.close().await;
            Err(format!(
                "stream reply timeout after {deadline:?}: downstream silent (dead peer?); \
                 connection dropped"
            ))
        }
    }
}

/// Forward a Reset frame downstream — used by mid ranks after consuming
/// the kind code from upstream. The body is empty so this is just a
/// `send_reset` to the next peer; the `upstream` argument is held by the
/// caller and the kind is already consumed before this point.
pub async fn forward_reset(downstream: &Mutex<ActivationClient>) -> TransportResult<()> {
    send_reset(downstream).await
}

/// Issue #76: the shared handle a validated re-attach swaps into. Validation
/// (`check_reattach_streams`) guarantees it is present; an error here means
/// that guarantee broke. Callers resolve every target before swapping
/// anything, so even then nothing has been swapped, hence `PeerRejected`
/// (engine untouched; the runner does not fence), never `Backend`.
pub(crate) fn reattach_target<'a, T>(
    link: &'a Option<Arc<Mutex<T>>>,
    side: &str,
) -> EngineResult<&'a Arc<Mutex<T>>> {
    link.as_ref().ok_or_else(|| {
        EngineError::PeerRejected(format!(
            "reattach: validated {side} link has no handle on this stage"
        ))
    })
}

/// Bundle of the per-rank transport state. The Builder constructs this
/// during `connect()` and hands it to the Engine.
#[derive(Default)]
pub struct StageTransport {
    pub upstream: Option<Arc<Mutex<ActivationServer>>>,
    pub downstream: Option<Arc<Mutex<ActivationClient>>>,
}

impl StageTransport {
    pub fn is_first(&self) -> bool {
        self.upstream.is_none()
    }

    pub fn is_last(&self) -> bool {
        self.downstream.is_none()
    }

    /// Issue #76: this stage's pipeline [`LinkShape`]. EP links are not carried
    /// here — an EP driver holds those on its `PipelineEngine`, not on the
    /// transport.
    pub(crate) fn link_shape(&self) -> LinkShape {
        LinkShape::pipeline(self.upstream.is_some(), self.downstream.is_some())
    }

    /// Issue #76: swap one or both pipeline streams in place after a link
    /// failure, through `cascadia_transport::attach_server`/`attach_client`.
    /// Validation runs FIRST via `check_reattach_streams`, so a rejection
    /// leaves the transport untouched and the caller can return
    /// `PeerRejected` knowing nothing was swapped. Used by the pipeline-only
    /// engines (`SparseMoEEngine`, `OvMoeEngine`); `PipelineEngine` validates
    /// the combined pipeline+EP shape itself and swaps with the same helpers.
    /// Sparse-moe never detaches a task holding one of these handles across
    /// steps, so the handle's mutex is the only ordering point.
    pub(crate) fn reattach(
        &self,
        handle: &tokio::runtime::Handle,
        links: StreamLinks,
    ) -> EngineResult<()> {
        check_reattach_streams(self.link_shape(), &links)?;
        self.check_closed_links_replaced(handle, &links)?;
        let up = match links.upstream {
            Some(s) => Some((reattach_target(&self.upstream, "upstream")?, s)),
            None => None,
        };
        let down = match links.downstream {
            Some(s) => Some((reattach_target(&self.downstream, "downstream")?, s)),
            None => None,
        };
        cascadia_runner::run_async(handle, async move {
            if let Some((srv, s)) = up {
                cascadia_transport::attach_server(srv, s).await;
            }
            if let Some((cli, s)) = down {
                cascadia_transport::attach_client(cli, s).await;
            }
        });
        Ok(())
    }
}

impl StageTransport {
    /// Issue #76 (stream mode): close every injected pipeline link this stage
    /// holds. Called by `close_injected_links_on_latch` for a latch whose
    /// upstream is still live (a protocol latch): see there. TCP/UDS links are
    /// left alone: a TCP worker drops and re-links them in place
    /// (`relink_worker`). Returns how many links were closed.
    pub(crate) fn close_injected_links(&self, handle: &tokio::runtime::Handle) -> usize {
        let (up, down) = (self.upstream.clone(), self.downstream.clone());
        cascadia_runner::run_async(handle, async move {
            let mut closed = 0;
            if let Some(srv) = up {
                let mut g = srv.lock().await;
                if g.is_injected() && g.holds_stream() {
                    g.close().await;
                    closed += 1;
                }
            }
            if let Some(cli) = down {
                let mut g = cli.lock().await;
                if g.is_injected() && g.holds_stream() {
                    g.close().await;
                    closed += 1;
                }
            }
            closed
        })
    }

    /// Issue #76: whether the upstream / downstream link is an injected stream.
    /// For engine setup only, before anything else shares the links: a link
    /// whose lock is held counts as not injected.
    pub(crate) fn injected_sides(&self) -> (bool, bool) {
        let up = self
            .upstream
            .as_ref()
            .is_some_and(|s| s.try_lock().is_ok_and(|g| g.is_injected()));
        let down = self
            .downstream
            .as_ref()
            .is_some_and(|c| c.try_lock().is_ok_and(|g| g.is_injected()));
        (up, down)
    }

    /// Issue #76: whether this stage's upstream link can still carry frames
    /// (`is_connected`: held, not dropped, peer has not closed it). A stage
    /// with no upstream (the head) counts as live.
    pub(crate) fn upstream_is_live(&self, handle: &tokio::runtime::Handle) -> bool {
        match self.upstream.clone() {
            Some(srv) => {
                cascadia_runner::run_async(handle, async move { srv.lock().await.is_connected() })
            }
            None => true,
        }
    }

    /// Issue #76: a re-attach may keep a link only while it can still carry
    /// frames. One that was closed (`close_injected_links`), dropped by the
    /// transport, or closed by its peer is dead for good, so keeping it would
    /// park the stage again on its first frame: `PeerRejected` (nothing
    /// swapped) naming the side ([`cascadia_engine::kept_link_dead`]). A
    /// peer's close is seen once this stage has read the EOF.
    pub(crate) fn check_closed_links_replaced(
        &self,
        handle: &tokio::runtime::Handle,
        links: &StreamLinks,
    ) -> EngineResult<()> {
        let up = self.upstream.clone().filter(|_| links.upstream.is_none());
        let down = self
            .downstream
            .clone()
            .filter(|_| links.downstream.is_none());
        let (up_dead, down_dead) = cascadia_runner::run_async(handle, async move {
            let up_dead = match up {
                Some(srv) => !srv.lock().await.is_connected(),
                None => false,
            };
            let down_dead = match down {
                Some(cli) => !cli.lock().await.is_connected(),
                None => false,
            };
            (up_dead, down_dead)
        });
        for (dead, side) in [(up_dead, "upstream"), (down_dead, "downstream")] {
            if dead {
                return Err(cascadia_engine::kept_link_dead(side));
            }
        }
        Ok(())
    }
}

/// Issue #76: a worker's `step()` latched (`peer_disconnected` went from
/// false to true). Only a PROTOCOL latch closes links: one whose upstream is
/// still live (a failed prefill frame, a prefix-restore miss, a bad hidden
/// width, a downstream failure mid-frame). That worker parks and serves
/// nothing over links that look healthy, so without closing them its
/// neighbours would notice only at the head's reply deadline; closing its
/// injected links makes each peer, and the embedder's ends, see EOF at once.
/// A DEAD-UPSTREAM latch (EOF, a dead-link error, the idle ceiling) closes
/// nothing: the embedder already sees that link die, and closing the healthy
/// downstream would cascade the outage to the tail. No-op on TCP/UDS.
pub(crate) fn close_injected_links_on_latch(
    was_latched: bool,
    latched: bool,
    transport: &StageTransport,
    handle: &tokio::runtime::Handle,
) {
    if !latched || was_latched {
        return;
    }
    if !transport.upstream_is_live(handle) {
        tracing::debug!("worker latched on a dead upstream; its other links stay open");
        return;
    }
    let closed = transport.close_injected_links(handle);
    if closed > 0 {
        tracing::warn!(
            closed,
            "worker latched on a protocol failure; closed its injected links so peers see EOF \
             (re-attach all of them)"
        );
    }
}

// ───────────────────── Inkling expert-parallel dispatch (`crate::inkling::ep`) ─────────────────────
//
// Star topology: the driver (rank 0 of a `total = 1` pipeline) routes every MoE layer locally and
// sends each involved expert worker the layer's hidden rows plus the expert ids that worker must
// serve; the worker replies with the RAW expert outputs (no weights applied — the driver applies
// the gate weights and sums in gate order, so the result is bit-identical to the single-process
// `MoeLayer`). Bodies, after the 4-byte kind:
//
//   ExpertDispatch:  u32 layer | u32 rows | u32 k        (big-endian, like every header field)
//                    Tensor F32 [rows, hidden, 1]         the MoE input rows
//                    Tensor I32 [rows, k, 1]              expert ids; EXPERT_PAD (-1) = padding slot
//   ExpertResult:    u8 status                            0 = ok, 1 = error
//                    ok:  Tensor F32 [rows, k, hidden]    E_id(h_row) per slot; zeros in pad slots
//                    err: u32 len | UTF-8 message         (len <= MAX_EXPERT_ERR_BYTES)
//
// Tensor payloads are little-endian element bytes (the transport's convention — see
// `hidden_to_tensor`). `rows` is capped at MAX_BATCH_COUNT per frame; the driver chunks longer
// prefills. A worker owns no sequence state, so no Reset / prefix frame is ever sent to it.

/// Padding expert id in an `ExpertDispatch` ids tensor: the worker skips the slot and returns
/// zeros for it; the driver never reads a pad slot back.
pub const EXPERT_PAD: i32 = -1;

/// Cap on an `ExpertResult` error message (bounds the recv-side allocation from the 4-byte length
/// field; must fit one `recv_raw`, i.e. <= [`MAX_RAW_BYTES`]).
pub const MAX_EXPERT_ERR_BYTES: usize = 4096;

/// A decoded `ExpertDispatch` body. Shapes are returned as carried on the wire; the worker
/// validates them against `rows` / `k` / its hidden size (a mismatch is a status-1 reply, not a
/// transport error — the frame has been consumed whole, so the stream stays aligned).
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertDispatchBody {
    pub layer: u32,
    pub rows: u32,
    pub k: u32,
    /// `[rows · hidden]` row-major (`hidden` = `hidden_shape[1]`).
    pub hidden: Vec<f32>,
    pub hidden_shape: [u32; 3],
    /// `[rows · k]` row-major; [`EXPERT_PAD`] marks an unused slot.
    pub ids: Vec<i32>,
    pub ids_shape: [u32; 3],
}

impl ExpertDispatchBody {
    /// The hidden width this frame carries (`hidden_shape[1]`).
    pub fn hidden_size(&self) -> usize {
        self.hidden_shape[1] as usize
    }
}

fn ids_to_tensor(ids: &[i32], shape3: [u32; 3]) -> Tensor {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for v in ids {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tensor::new(DType::I32, shape3, bytes)
}

fn tensor_to_ids(t: &Tensor) -> TransportResult<(Vec<i32>, [u32; 3])> {
    if t.dtype != DType::I32 {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "expected I32 expert-id tensor, got {:?}",
            t.dtype
        ))));
    }
    let out = t
        .data
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((out, t.shape))
}

/// Send an `ExpertDispatch` frame to one expert worker: kind + layer + rows + k (u32 BE each) +
/// the hidden rows `[rows, hidden, 1]` (F32) + the expert ids `[rows, k, 1]` (I32, [`EXPERT_PAD`]
/// in unused slots). `hidden` is `[rows · hidden_size]`, `ids` is `[rows · k]`, both row-major.
pub async fn send_expert_dispatch(
    cli: &Mutex<ActivationClient>,
    layer: u32,
    rows: u32,
    k: u32,
    hidden_size: u32,
    hidden: &[f32],
    ids: &[i32],
) -> TransportResult<()> {
    send_expert_dispatch_impl(cli, layer, rows, k, hidden_size, hidden, ids, None).await
}

/// Versioned fused request: the normal dispatch body plus original F32 gate
/// weights [rows,k,1]. The worker replies with one weighted partial per row.
#[allow(clippy::too_many_arguments)]
pub async fn send_fused_expert_dispatch(
    cli: &Mutex<ActivationClient>,
    layer: u32,
    rows: u32,
    k: u32,
    hidden_size: u32,
    hidden: &[f32],
    ids: &[i32],
    weights: &[f32],
) -> TransportResult<()> {
    send_expert_dispatch_impl(cli, layer, rows, k, hidden_size, hidden, ids, Some(weights)).await
}

#[allow(clippy::too_many_arguments)]
async fn send_expert_dispatch_impl(
    cli: &Mutex<ActivationClient>,
    layer: u32,
    rows: u32,
    k: u32,
    hidden_size: u32,
    hidden: &[f32],
    ids: &[i32],
    weights: Option<&[f32]>,
) -> TransportResult<()> {
    if weights.is_some_and(|w| w.len() != ids.len() || w.iter().any(|x| !x.is_finite())) {
        return Err(TransportError::Io(std::io::Error::other(
            "invalid fused routing weights",
        )));
    }
    if rows == 0 || rows > MAX_BATCH_COUNT {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "send_expert_dispatch: rows {rows} out of range 1..={MAX_BATCH_COUNT}"
        ))));
    }
    if k == 0 {
        return Err(TransportError::Io(std::io::Error::other(
            "send_expert_dispatch: k must be >= 1 (an uninvolved worker gets no frame)",
        )));
    }
    if hidden.len() != rows as usize * hidden_size as usize {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "send_expert_dispatch: hidden.len={} != rows·hidden={}",
            hidden.len(),
            rows as usize * hidden_size as usize
        ))));
    }
    if ids.len() != rows as usize * k as usize {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "send_expert_dispatch: ids.len={} != rows·k={}",
            ids.len(),
            rows as usize * k as usize
        ))));
    }
    let mut header = [0u8; 16];
    let kind = if weights.is_some() {
        FrameKind::FusedExpertDispatch
    } else {
        FrameKind::ExpertDispatch
    };
    header[0..4].copy_from_slice(&(kind as u32).to_be_bytes());
    header[4..8].copy_from_slice(&layer.to_be_bytes());
    header[8..12].copy_from_slice(&rows.to_be_bytes());
    header[12..16].copy_from_slice(&k.to_be_bytes());
    let ht = hidden_to_tensor(hidden, [rows, hidden_size, 1]);
    let it = ids_to_tensor(ids, [rows, k, 1]);
    let mut guard = cli.lock().await;
    guard.send_raw(&header).await?;
    guard.send(&ht).await?;
    guard.send(&it).await?;
    if let Some(weights) = weights {
        guard.send(&hidden_to_tensor(weights, [rows, k, 1])).await?;
    }
    Ok(())
}

/// Receive an `ExpertDispatch` body on the worker (kind already consumed). Reads the whole frame
/// (header + both tensors) before returning so a semantic mismatch can be answered with a status-1
/// reply on an aligned stream; only dtype / transport failures are errors here. `rows` above
/// [`MAX_BATCH_COUNT`] is rejected AFTER the tensors are consumed (their own byte caps bound the
/// allocation).
pub async fn recv_expert_dispatch_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<ExpertDispatchBody> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(12).await?;
    if raw.len() != 12 {
        return Err(TransportError::SocketClosed);
    }
    let layer = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let rows = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let k = u32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let (ht, _) = guard.recv().await?;
    let (it, _) = guard.recv().await?;
    drop(guard);
    if rows == 0 || rows > MAX_BATCH_COUNT {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "recv_expert_dispatch_body: rows {rows} out of range 1..={MAX_BATCH_COUNT}"
        ))));
    }
    let (hidden, hidden_shape) = tensor_to_hidden(&ht)?;
    let (ids, ids_shape) = tensor_to_ids(&it)?;
    Ok(ExpertDispatchBody {
        layer,
        rows,
        k,
        hidden,
        hidden_shape,
        ids,
        ids_shape,
    })
}

/// Receive the entire weighted request before semantic validation.
pub async fn recv_fused_expert_dispatch_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(ExpertDispatchBody, Vec<f32>, [u32; 3])> {
    let mut guard = srv.lock().await;
    let raw = guard.recv_raw(12).await?;
    if raw.len() != 12 {
        return Err(TransportError::SocketClosed);
    }
    let (ht, _) = guard.recv().await?;
    let (it, _) = guard.recv().await?;
    let (wt, _) = guard.recv().await?;
    drop(guard);
    // Drain all three tensors even if the header, IDs, or weights are
    // semantically invalid. Reusing the two-tensor decoder here would leave
    // weights unread when that decoder rejects an oversized row count.
    let layer = u32::from_be_bytes(raw[0..4].try_into().unwrap());
    let rows = u32::from_be_bytes(raw[4..8].try_into().unwrap());
    let k = u32::from_be_bytes(raw[8..12].try_into().unwrap());
    if rows == 0 || rows > MAX_BATCH_COUNT {
        return Err(TransportError::Io(std::io::Error::other(
            "fused dispatch row count out of range",
        )));
    }
    let (hidden, hidden_shape) = tensor_to_hidden(&ht)?;
    let (ids, ids_shape) = tensor_to_ids(&it)?;
    let (weights, shape) = tensor_to_hidden(&wt)?;
    Ok((
        ExpertDispatchBody {
            layer,
            rows,
            k,
            hidden,
            hidden_shape,
            ids,
            ids_shape,
        },
        weights,
        shape,
    ))
}

/// Reply `ExpertResult{status 0}` from the worker: kind + status byte + the outputs
/// `[rows, k, hidden]` (F32; `out` is `[rows · k · hidden]` row-major, zeros in pad slots).
pub async fn send_expert_result_ok(
    srv: &Mutex<ActivationServer>,
    rows: u32,
    k: u32,
    hidden_size: u32,
    out: &[f32],
) -> TransportResult<()> {
    let want = rows as usize * k as usize * hidden_size as usize;
    if out.len() != want {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "send_expert_result_ok: out.len={} != rows·k·hidden={want}",
            out.len()
        ))));
    }
    let mut header = [0u8; 5];
    header[0..4].copy_from_slice(&(FrameKind::ExpertResult as u32).to_be_bytes());
    header[4] = 0;
    let t = hidden_to_tensor(out, [rows, k, hidden_size]);
    let mut guard = srv.lock().await;
    guard.send_raw(&header).await?;
    guard.send(&t).await?;
    Ok(())
}

/// Losslessly encode an expert reply as FP16 * 2^exponent (status 2), falling
/// back to the original F32 frame for any finite value f16 cannot represent
/// exactly (checked bit for bit, signed zero included, BEFORE anything is
/// sent). A nonfinite value, wrong length, or exponent > 8 is a hard error,
/// not a fallback. Older clients reject status 2; enable only after upgrading
/// all peers. Returns true when the compact frame was sent.
pub async fn send_expert_result_lossless(
    srv: &Mutex<ActivationServer>,
    rows: u32,
    k: u32,
    hidden_size: u32,
    out: &[f32],
    exponent: u8,
) -> TransportResult<bool> {
    let want = (rows as usize)
        .checked_mul(k as usize)
        .and_then(|n| n.checked_mul(hidden_size as usize));
    if want != Some(out.len()) || exponent > 8 || out.iter().any(|v| !v.is_finite()) {
        return Err(TransportError::Io(std::io::Error::other(
            "invalid lossless expert reply",
        )));
    }
    let scale = 2.0f32.powi(exponent as i32);
    let mut bytes = Vec::with_capacity(out.len() * 2);
    for &v in out {
        let half = half::f16::from_f32(v / scale);
        if (half.to_f32() * scale).to_bits() != v.to_bits() {
            send_expert_result_ok(srv, rows, k, hidden_size, out).await?;
            return Ok(false);
        }
        bytes.extend_from_slice(&half.to_le_bytes());
    }
    let mut header = [0u8; 6];
    header[..4].copy_from_slice(&(FrameKind::ExpertResult as u32).to_be_bytes());
    header[4] = 2;
    header[5] = exponent;
    let tensor = Tensor::new(DType::F16, [rows, k, hidden_size], bytes);
    let mut guard = srv.lock().await;
    guard.send_raw(&header).await?;
    guard.send(&tensor).await?;
    Ok(true)
}

/// Reply `ExpertResult{status 1}` from the worker: kind + status byte + u32 BE length + UTF-8
/// message (truncated to [`MAX_EXPERT_ERR_BYTES`] on a char boundary).
pub async fn send_expert_result_err(
    srv: &Mutex<ActivationServer>,
    msg: &str,
) -> TransportResult<()> {
    let mut end = msg.len().min(MAX_EXPERT_ERR_BYTES);
    while end > 0 && !msg.is_char_boundary(end) {
        end -= 1;
    }
    let m = &msg.as_bytes()[..end];
    let mut bytes = Vec::with_capacity(9 + m.len());
    bytes.extend_from_slice(&(FrameKind::ExpertResult as u32).to_be_bytes());
    bytes.push(1);
    bytes.extend_from_slice(&(m.len() as u32).to_be_bytes());
    bytes.extend_from_slice(m);
    let mut guard = srv.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Receive an `ExpertResult` body on the driver (kind already consumed). `Ok(Ok((out, shape)))`
/// for status 0 — `out` is `[rows · k · hidden]`, `shape` is `[rows, k, hidden]` as carried;
/// `Ok(Err(message))` for status 1; `Err` only for transport / framing failures.
pub async fn recv_expert_result_body_client(
    cli: &Mutex<ActivationClient>,
) -> TransportResult<Result<(Vec<f32>, [u32; 3]), String>> {
    let mut guard = cli.lock().await;
    let status = guard.recv_raw(1).await?;
    if status.len() != 1 {
        return Err(TransportError::SocketClosed);
    }
    match status[0] {
        0 => {
            let (t, _) = guard.recv().await?;
            drop(guard);
            let (out, shape) = tensor_to_hidden(&t)?;
            Ok(Ok((out, shape)))
        }
        2 => {
            let exponent = guard.recv_raw(1).await?;
            if exponent.len() != 1 {
                return Err(TransportError::SocketClosed);
            }
            // Consume the tensor before validating the new status payload, so
            // a malformed scale/dtype cannot leave the next frame misaligned.
            let (tensor, _) = guard.recv().await?;
            drop(guard);
            let size = tensor
                .shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d as usize));
            if exponent[0] > 8
                || tensor.dtype != DType::F16
                || size.and_then(|n| n.checked_mul(2)) != Some(tensor.data.len())
            {
                return Err(TransportError::Io(std::io::Error::other(
                    "invalid scaled FP16 expert tensor",
                )));
            }
            let scale = 2.0f32.powi(exponent[0] as i32);
            let out: Vec<f32> = tensor
                .data
                .chunks_exact(2)
                .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32() * scale)
                .collect();
            if out.iter().any(|v| !v.is_finite()) {
                return Err(TransportError::Io(std::io::Error::other(
                    "nonfinite scaled FP16 expert tensor",
                )));
            }
            Ok(Ok((out, tensor.shape)))
        }
        1 => {
            let raw = guard.recv_raw(4).await?;
            if raw.len() != 4 {
                return Err(TransportError::SocketClosed);
            }
            let len = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
            if len > MAX_EXPERT_ERR_BYTES {
                return Err(TransportError::Io(std::io::Error::other(format!(
                    "expert result error message of {len} bytes exceeds MAX_EXPERT_ERR_BYTES {MAX_EXPERT_ERR_BYTES}"
                ))));
            }
            let msg = if len == 0 {
                Vec::new()
            } else {
                let m = guard.recv_raw(len).await?;
                if m.len() != len {
                    return Err(TransportError::SocketClosed);
                }
                m
            };
            drop(guard);
            Ok(Err(String::from_utf8_lossy(&msg).into_owned()))
        }
        s => Err(TransportError::Io(std::io::Error::other(format!(
            "expert result: unknown status byte {s}"
        )))),
    }
}

#[cfg(test)]
mod expert_frame_tests {
    use super::*;

    #[test]
    fn expert_codes_are_appended_and_distinct() {
        assert_eq!(FrameKind::ExpertDispatch as u32, 0x53_4D_45_50);
        assert_eq!(FrameKind::ExpertResult as u32, 0x53_4D_45_51);
        for k in [
            FrameKind::Forward,
            FrameKind::Reset,
            FrameKind::Token,
            FrameKind::ForwardBatch,
            FrameKind::TokenBatch,
            FrameKind::ForwardNoSample,
            FrameKind::ForwardPrefill,
            FrameKind::ForwardBatchPrefill,
            FrameKind::ForwardBatchPrefillNoSample,
            FrameKind::RestorePrefix,
            FrameKind::CachePrefix,
            FrameKind::Capture,
            FrameKind::CaptureAck,
            FrameKind::Restore,
            FrameKind::RestoreAck,
            FrameKind::RestoreCarry,
            FrameKind::CaptureV2,
        ] {
            assert_ne!(FrameKind::ExpertDispatch as u32, k as u32);
            assert_ne!(FrameKind::ExpertResult as u32, k as u32);
        }
        assert_eq!(
            FrameKind::from_code(FrameKind::ExpertDispatch as u32),
            Some(FrameKind::ExpertDispatch)
        );
        assert_eq!(
            FrameKind::from_code(FrameKind::ExpertResult as u32),
            Some(FrameKind::ExpertResult)
        );
    }

    #[test]
    fn ids_tensor_roundtrips_including_pad() {
        let ids = [3i32, EXPERT_PAD, 0, i32::MAX, -7];
        let t = ids_to_tensor(&ids, [1, 5, 1]);
        assert_eq!(t.dtype, DType::I32);
        assert_eq!(t.data.len(), 20);
        let (back, shape) = tensor_to_ids(&t).unwrap();
        assert_eq!(back, ids);
        assert_eq!(shape, [1, 5, 1]);
        // An F32 tensor where ids are expected is a framing error, not a silent reinterpretation.
        let f = hidden_to_tensor(&[1.0, 2.0], [1, 2, 1]);
        assert!(tensor_to_ids(&f).is_err());
    }

    static COMPRESSION_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn sparse_moe_opt_in_parser_only_accepts_1_or_true() {
        for yes in ["1", "true", "TRUE", " True "] {
            assert!(parse_bool_opt_in(yes), "expected {yes:?} to enable opt-in");
        }
        for no in ["", "0", "false", "FALSE", "yes", "on", "int8_rot_had128"] {
            assert!(!parse_bool_opt_in(no), "expected {no:?} to stay off");
        }
    }

    #[test]
    fn prefill_frames_stay_raw_without_sparse_moe_opt_in() {
        use cascadia_transport::{set_activation_compression, ActivationCompression};

        struct Guard {
            _lock: std::sync::MutexGuard<'static, ()>,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                set_activation_compression(None);
                set_sparse_moe_activation_compression_opt_in(None);
            }
        }

        let _guard = Guard {
            _lock: COMPRESSION_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        };
        // Only the shared CASCADIA_ACTIVATION_COMPRESSION lever is enabled; the dedicated
        // sparse-MoE opt-in gate stays unset/default off.
        set_activation_compression(Some(ActivationCompression::Int8RotHad128));
        set_sparse_moe_activation_compression_opt_in(None);
        assert!(!sparse_moe_activation_compression_enabled());

        let rows = 64u32;
        let h = 256u32;
        let hidden: Vec<f32> = (0..(rows * h) as usize)
            .map(|i| (((i % 73) as f32) - 36.0) * 0.05)
            .collect();
        let want_bytes = hidden_to_tensor(&hidden, [1, rows, h]).data;
        let raw_bytes = want_bytes.len();
        let cfg = SamplingConfig::default();

        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            for mode in [
                ActivationCompression::Int8RotHad128,
                ActivationCompression::Int4RotHad128,
            ] {
                set_activation_compression(Some(mode));

                // 1. ForwardPrefill stays raw bit-exact.
                let (near, far) = tokio::io::duplex(1 << 20);
                let cli = Mutex::new(ActivationClient::from_stream(Box::new(near)));
                let srv = Mutex::new(ActivationServer::from_stream(Box::new(far)));
                send_forward_prefill(&cli, 0, &cfg, &hidden, [1, rows, h])
                    .await
                    .unwrap();
                assert_eq!(
                    recv_kind_server(&srv).await.unwrap(),
                    Some(FrameKind::ForwardPrefill)
                );
                let mut sg = srv.lock().await;
                let _hdr = sg.recv_raw(4 + SAMPLING_WIRE_BYTES + 1).await.unwrap();
                let (t, stats) = sg.recv().await.unwrap();
                assert_eq!(stats.bytes, 20 + raw_bytes);
                assert_eq!(t.data, want_bytes);
                drop(sg);

                // 2. ForwardBatchPrefill stays raw bit-exact.
                let (near, far) = tokio::io::duplex(1 << 20);
                let cli = Mutex::new(ActivationClient::from_stream(Box::new(near)));
                let srv = Mutex::new(ActivationServer::from_stream(Box::new(far)));
                send_forward_batch_prefill(&cli, 0, rows, &cfg, &hidden, [1, rows, h])
                    .await
                    .unwrap();
                assert_eq!(
                    recv_kind_server(&srv).await.unwrap(),
                    Some(FrameKind::ForwardBatchPrefill)
                );
                let mut sg = srv.lock().await;
                let _hdr = sg.recv_raw(8 + SAMPLING_WIRE_BYTES).await.unwrap();
                let (t, stats) = sg.recv().await.unwrap();
                assert_eq!(stats.bytes, 20 + raw_bytes);
                assert_eq!(t.data, want_bytes);
                drop(sg);

                // 3. StreamOpen stays raw bit-exact.
                let (near, far) = tokio::io::duplex(1 << 20);
                let cli = Mutex::new(ActivationClient::from_stream(Box::new(near)));
                let srv = Mutex::new(ActivationServer::from_stream(Box::new(far)));
                send_stream_open(&cli, 1, 0, &cfg, &hidden, rows, h)
                    .await
                    .unwrap();
                assert_eq!(
                    recv_kind_server(&srv).await.unwrap(),
                    Some(FrameKind::StreamOpen)
                );
                let mut sg = srv.lock().await;
                let _hdr = sg.recv_raw(12 + SAMPLING_WIRE_BYTES).await.unwrap();
                let (t, stats) = sg.recv().await.unwrap();
                assert_eq!(stats.bytes, 20 + raw_bytes);
                assert_eq!(t.data, want_bytes);
                drop(sg);

                // 4. StreamFeed stays raw bit-exact.
                let (near, far) = tokio::io::duplex(1 << 20);
                let cli = Mutex::new(ActivationClient::from_stream(Box::new(near)));
                let srv = Mutex::new(ActivationServer::from_stream(Box::new(far)));
                send_stream_feed(&cli, 1, 0, STREAM_FEED_OPEN, &cfg, &hidden, rows, h)
                    .await
                    .unwrap();
                assert_eq!(
                    recv_kind_server(&srv).await.unwrap(),
                    Some(FrameKind::StreamFeed)
                );
                let mut sg = srv.lock().await;
                let _hdr = sg.recv_raw(16 + SAMPLING_WIRE_BYTES).await.unwrap();
                let (t, stats) = sg.recv().await.unwrap();
                assert_eq!(stats.bytes, 20 + raw_bytes);
                assert_eq!(t.data, want_bytes);
                drop(sg);
            }
        });
    }

    #[test]
    fn prefill_frames_compress_when_enabled_while_verify_and_decode_stay_raw() {
        use cascadia_transport::{
            set_activation_compression, ActivationCompression, HAD128_BLOCK,
            HAD128_INT4_BLOCK_BYTES,
        };

        struct Guard {
            _lock: std::sync::MutexGuard<'static, ()>,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                set_activation_compression(None);
                set_sparse_moe_activation_compression_opt_in(None);
            }
        }

        let _guard = Guard {
            _lock: COMPRESSION_TEST_LOCK
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        };
        set_activation_compression(Some(ActivationCompression::Int4RotHad128));
        set_sparse_moe_activation_compression_opt_in(Some(true));

        let rows = 64u32;
        let h = 256u32;
        let hidden: Vec<f32> = (0..(rows * h) as usize)
            .map(|i| (((i % 73) as f32) - 36.0) * 0.05)
            .collect();
        let raw_bytes = hidden.len() * 4;
        let want_compressed_bytes = (h as usize * 4)
            + (rows as usize - 1) * (h as usize / HAD128_BLOCK) * HAD128_INT4_BLOCK_BYTES;
        let cfg = SamplingConfig::default();

        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            // 1. ForwardBatchPrefill compresses over an injected (off-host) link.
            let (near, far) = tokio::io::duplex(1 << 20);
            let cli = Mutex::new(ActivationClient::from_stream(Box::new(near)));
            let srv = Mutex::new(ActivationServer::from_stream(Box::new(far)));
            send_forward_batch_prefill(&cli, 0, rows, &cfg, &hidden, [1, rows, h])
                .await
                .unwrap();
            let kind = recv_kind_server(&srv).await.unwrap().unwrap();
            assert_eq!(kind, FrameKind::ForwardBatchPrefill);
            let mut sg = srv.lock().await;
            let _hdr = sg.recv_raw(8 + SAMPLING_WIRE_BYTES).await.unwrap();
            let (t, stats) = sg.recv().await.unwrap();
            assert_eq!(stats.bytes, 20 + want_compressed_bytes);
            assert!(stats.bytes < raw_bytes / 4);
            assert_eq!(t.dtype, DType::F32);
            assert_eq!(t.shape, [1, rows, h]);
            assert_eq!(
                &t.data[..h as usize * 4],
                &hidden_to_tensor(&hidden, [1, rows, h]).data[..h as usize * 4]
            );
            drop(sg);

            // 2. ForwardBatch (spec-verify) stays raw bit-exact.
            let (near, far) = tokio::io::duplex(1 << 20);
            let cli = Mutex::new(ActivationClient::from_stream(Box::new(near)));
            let srv = Mutex::new(ActivationServer::from_stream(Box::new(far)));
            send_forward_batch(&cli, 0, rows, &cfg, &hidden, [1, rows, h])
                .await
                .unwrap();
            assert_eq!(
                recv_kind_server(&srv).await.unwrap(),
                Some(FrameKind::ForwardBatch)
            );
            let mut sg = srv.lock().await;
            let _hdr = sg.recv_raw(8 + SAMPLING_WIRE_BYTES).await.unwrap();
            let (t, stats) = sg.recv().await.unwrap();
            assert_eq!(stats.bytes, 20 + raw_bytes);
            assert_eq!(t.data, hidden_to_tensor(&hidden, [1, rows, h]).data);
            drop(sg);

            // 3. StreamOpen compresses.
            let (near, far) = tokio::io::duplex(1 << 20);
            let cli = Mutex::new(ActivationClient::from_stream(Box::new(near)));
            let srv = Mutex::new(ActivationServer::from_stream(Box::new(far)));
            send_stream_open(&cli, 1, 0, &cfg, &hidden, rows, h)
                .await
                .unwrap();
            assert_eq!(
                recv_kind_server(&srv).await.unwrap(),
                Some(FrameKind::StreamOpen)
            );
            let mut sg = srv.lock().await;
            let _hdr = sg.recv_raw(12 + SAMPLING_WIRE_BYTES).await.unwrap();
            let (_, stats) = sg.recv().await.unwrap();
            assert_eq!(stats.bytes, 20 + want_compressed_bytes);
            drop(sg);

            // 4. StreamFeed compresses.
            let (near, far) = tokio::io::duplex(1 << 20);
            let cli = Mutex::new(ActivationClient::from_stream(Box::new(near)));
            let srv = Mutex::new(ActivationServer::from_stream(Box::new(far)));
            send_stream_feed(&cli, 1, 0, STREAM_FEED_OPEN, &cfg, &hidden, rows, h)
                .await
                .unwrap();
            assert_eq!(
                recv_kind_server(&srv).await.unwrap(),
                Some(FrameKind::StreamFeed)
            );
            let mut sg = srv.lock().await;
            let _hdr = sg.recv_raw(16 + SAMPLING_WIRE_BYTES).await.unwrap();
            let (_, stats) = sg.recv().await.unwrap();
            assert_eq!(stats.bytes, 20 + want_compressed_bytes);
            drop(sg);

            // 5. StreamDecode stays raw bit-exact.
            let (near, far) = tokio::io::duplex(1 << 20);
            let cli = Mutex::new(ActivationClient::from_stream(Box::new(near)));
            let srv = Mutex::new(ActivationServer::from_stream(Box::new(far)));
            let slot_rows: Vec<(u32, u32)> = (0..rows).map(|i| (i, 0)).collect();
            send_stream_decode(&cli, 1, &slot_rows, &hidden, h)
                .await
                .unwrap();
            assert_eq!(
                recv_kind_server(&srv).await.unwrap(),
                Some(FrameKind::StreamDecode)
            );
            let mut sg = srv.lock().await;
            let _hdr = sg.recv_raw(8 + rows as usize * 8).await.unwrap();
            let (t, stats) = sg.recv().await.unwrap();
            assert_eq!(stats.bytes, 20 + raw_bytes);
            assert_eq!(t.data, hidden_to_tensor(&hidden, [1, rows, h]).data);
        });
    }
}

#[cfg(test)]
mod reattach_tests {
    use super::*;
    use cascadia_engine::{EngineError, StreamLinks};

    fn tensor() -> Tensor {
        // [1,1,2] F32 = 1.0, 2.0 little-endian (8 bytes). MAX_RANK == 3.
        Tensor::new(DType::F32, [1, 1, 2], vec![0, 0, 128, 63, 0, 0, 0, 64])
    }

    /// The helper swaps a fresh DOWNSTREAM (client) stream INTO the existing Arc
    /// — the one SparseActive/OvMoeActive/PipeActive clone — and never replaces
    /// the Arc.
    #[test]
    fn reattach_swaps_downstream_into_the_cloned_arc() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (near, far) = tokio::io::duplex(1 << 16);
        let cli = Arc::new(Mutex::new(ActivationClient::from_stream(Box::new(near))));
        let cli_clone = Arc::clone(&cli); // stand-in for an Active's downstream clone
        let transport = StageTransport {
            upstream: None,
            downstream: Some(cli),
        };
        drop(far); // old link dead (embedder closed its end — contract item 3)

        let (near2, far2) = tokio::io::duplex(1 << 16);
        transport
            .reattach(
                rt.handle(),
                StreamLinks::pipeline(None, Some(Box::new(near2))),
            )
            .expect("downstream-only reattach");

        assert!(
            Arc::ptr_eq(&cli_clone, transport.downstream.as_ref().unwrap()),
            "the Arc must be swapped in place, never replaced"
        );
        rt.block_on(async {
            let mut peer = ActivationServer::from_stream(Box::new(far2));
            cli_clone.lock().await.send(&tensor()).await.unwrap();
            let (got, _) = peer.recv().await.unwrap();
            assert_eq!(
                got.data,
                tensor().data,
                "the clone carries the fresh stream"
            );
        });
    }

    /// Same for a fresh UPSTREAM (server) stream.
    #[test]
    fn reattach_swaps_upstream_into_the_cloned_arc() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (near, far) = tokio::io::duplex(1 << 16);
        let srv = Arc::new(Mutex::new(ActivationServer::from_stream(Box::new(near))));
        let srv_clone = Arc::clone(&srv);
        let transport = StageTransport {
            upstream: Some(srv),
            downstream: None,
        };
        drop(far);

        let (near2, far2) = tokio::io::duplex(1 << 16);
        transport
            .reattach(
                rt.handle(),
                StreamLinks::pipeline(Some(Box::new(near2)), None),
            )
            .expect("upstream-only reattach");

        assert!(Arc::ptr_eq(
            &srv_clone,
            transport.upstream.as_ref().unwrap()
        ));
        rt.block_on(async {
            let mut peer = ActivationClient::from_stream(Box::new(far2));
            peer.send(&tensor()).await.unwrap();
            let (got, _) = srv_clone.lock().await.recv().await.unwrap();
            assert_eq!(got.data, tensor().data);
        });
    }

    /// Validation (replacing nothing, a side the stage lacks, or an EP link a
    /// pipeline transport cannot carry) rejects with PeerRejected and leaves the
    /// transport untouched — before any swap.
    #[test]
    fn reattach_validation_rejects_bad_shapes() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (near, _far) = tokio::io::duplex(64);
        let transport = StageTransport {
            upstream: None,
            downstream: Some(Arc::new(Mutex::new(ActivationClient::from_stream(
                Box::new(near),
            )))),
        };
        // Both None → replaces nothing.
        assert!(matches!(
            transport.reattach(rt.handle(), StreamLinks::default()),
            Err(EngineError::PeerRejected(_))
        ));
        // An upstream this stage lacks.
        assert!(matches!(
            transport.reattach(
                rt.handle(),
                StreamLinks::pipeline(Some(Box::new(tokio::io::duplex(64).0)), None),
            ),
            Err(EngineError::PeerRejected(_))
        ));
        // An EP link on a pipeline-only transport.
        assert!(matches!(
            transport.reattach(
                rt.handle(),
                StreamLinks::ep_driver(Box::new(tokio::io::duplex(64).0)),
            ),
            Err(EngineError::PeerRejected(_))
        ));
    }

    /// A missing re-attach target is reported before any swap, so it must not
    /// fence the runner: `PeerRejected`, never `Backend`.
    #[test]
    fn a_missing_reattach_target_is_peer_rejected() {
        let none: Option<Arc<Mutex<ActivationClient>>> = None;
        assert!(matches!(
            reattach_target(&none, "downstream"),
            Err(EngineError::PeerRejected(m)) if m.contains("downstream")
        ));
    }

    /// The errors a dead injected link (#76) reports latch a worker: an
    /// injected upstream arrives connected (`upstream_seen` starts set), so even
    /// `NotConnected` is a dropped link. A retryable frame-start timeout is not.
    /// Workers classify with `worker_recv_failure_is_fatal`, shared with
    /// TCP/UDS since #187, so an error raised above the transport also latches:
    /// an unknown frame kind (`parse_kind`'s `Io(Other)`, which
    /// `normalize_injected` never sees) would leave the rest of the frame to be
    /// read as a header. On a live injected upstream that is a protocol latch,
    /// which closes the worker's injected links (see
    /// `an_unknown_frame_kind_latches_an_injected_worker_and_closes_its_links`).
    #[test]
    fn dead_link_recv_errors_latch_an_injected_worker() {
        use crate::engine::worker_recv_failure_is_fatal;
        use std::io::{Error, ErrorKind};
        for dead in [
            TransportError::StreamFailed(Error::other("p2p")),
            TransportError::NotConnected,
            TransportError::FrameIdleCeiling(std::time::Duration::from_secs(1)),
            TransportError::SocketClosed,
            TransportError::Io(Error::from(ErrorKind::ConnectionReset)),
        ] {
            assert!(worker_recv_failure_is_fatal(&dead, true), "{dead:?}");
        }
        let unknown_kind = parse_kind(&0xDEAD_BEEFu32.to_be_bytes()).unwrap_err();
        assert!(
            worker_recv_failure_is_fatal(&unknown_kind, true),
            "{unknown_kind:?}"
        );
        let live = TransportError::FrameStartTimeout(std::time::Duration::from_secs(1));
        assert!(!worker_recv_failure_is_fatal(&live, true), "{live:?}");
    }
}
