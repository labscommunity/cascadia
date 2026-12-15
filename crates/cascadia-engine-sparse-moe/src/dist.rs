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

use std::sync::Arc;

use cascadia_engine::{check_reattach_streams, EngineError, EngineResult, LinkShape, StreamLinks};
use cascadia_grammar::{MaskRecvCache, MaskSendCache, MASK_MISS_TOKEN, REPEAT};
use cascadia_transport::{
    ActivationClient, ActivationServer, DType, Tensor, TransportError, TransportResult,
    MAX_RAW_BYTES,
};
use tokio::sync::Mutex;

use crate::sampling::SamplingConfig;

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
    /// up: `token i64 | tag u32 | status u32` — the reply to a sampling
    /// frame that carried a structured-output mask (see [`MaskCols`]). Only
    /// stages that apply masks send it; `tag` echoes the masked row's tag and
    /// `status` is [`MASK_ACK`] (token `-1` = this step could not be served)
    /// or [`MASK_UNCONFIRMED`] (a stage further down did not acknowledge).
    TokenAck = 0x53_4D_45_22, // "SME\x22"
    /// up: `batch_id u32 | status u32 | rows u32 | (slot u32, token i64) × rows`
    /// — the reply to a stream frame that carried masks.
    StreamTokensAck = 0x53_4D_45_65, // "SME\x65"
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
            x if x == FrameKind::TokenAck as u32 => Some(FrameKind::TokenAck),
            x if x == FrameKind::StreamTokensAck as u32 => Some(FrameKind::StreamTokensAck),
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

/// Read the next reply frame's kind from downstream, first reading and
/// dropping any late structured-output reply (`TokenAck`,
/// `StreamTokensAck`): a masked step that timed out keeps its socket, and
/// its reply may land in front of any later exchange (token waits, KV
/// capture/restore acks, batched replies). The waits that own such replies
/// use [`recv_kind_client_raw`]. A stage that keeps a [`MaskLatch`] uses
/// [`recv_kind_client_noting`], so a dropped acknowledged reply is noted.
pub async fn recv_kind_client(cli: &Mutex<ActivationClient>) -> TransportResult<Option<FrameKind>> {
    recv_kind_client_noting(cli, None).await
}

/// [`recv_kind_client`], noting each late acknowledged reply it drops in
/// `latch` (see [`note_stale_ack`]): rank 0's latch clears, a middle stage
/// owes the news upstream.
pub async fn recv_kind_client_noting(
    cli: &Mutex<ActivationClient>,
    latch: Option<&MaskLatch>,
) -> TransportResult<Option<FrameKind>> {
    loop {
        match recv_kind_client_raw(cli).await? {
            Some(FrameKind::TokenAck) => {
                let (stale_token, _, status) = recv_token_ack_body_client(cli).await?;
                note_stale_ack(latch, status, &[stale_token]);
            }
            Some(FrameKind::StreamTokensAck) => {
                let (_, status, stale_rows) = recv_stream_tokens_ack_body_client(cli).await?;
                note_stale_ack(latch, status, &rows_tokens(&stale_rows));
            }
            other => return Ok(other),
        }
    }
}

/// [`recv_kind_client`] without dropping late acknowledged replies.
pub async fn recv_kind_client_raw(
    cli: &Mutex<ActivationClient>,
) -> TransportResult<Option<FrameKind>> {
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
    guard.send(&tensor).await?;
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
///
/// A structured-output step's late acknowledged reply (`TokenAck` /
/// `StreamTokensAck`, see [`recv_token_reply_masked`]) is read and dropped
/// first: no unmasked step is ever answered with one.
pub async fn recv_token_reply(
    down: &Mutex<ActivationClient>,
    deadline: std::time::Duration,
) -> Result<i64, String> {
    recv_token_reply_with(down, deadline, None).await
}

/// [`recv_token_reply`] that clears rank 0's `latch` when the late reply it
/// drops was acknowledged (the stage behind is slow, not old).
pub async fn recv_token_reply_with(
    down: &Mutex<ActivationClient>,
    deadline: std::time::Duration,
    latch: Option<&MaskLatch>,
) -> Result<i64, String> {
    match tokio::time::timeout(deadline, async {
        loop {
            match recv_kind_client_raw(down).await {
                Ok(Some(FrameKind::Token)) => {
                    return recv_token_body_client(down)
                        .await
                        .map_err(|e| format!("recv_token: {e}"))
                }
                Ok(Some(FrameKind::TokenAck)) => {
                    let (stale_token, _, status) = recv_token_ack_body_client(down)
                        .await
                        .map_err(|e| format!("recv_token_ack: {e}"))?;
                    note_stale_ack(latch, status, &[stale_token]);
                }
                Ok(Some(FrameKind::StreamTokensAck)) => {
                    let (_, status, stale_rows) = recv_stream_tokens_ack_body_client(down)
                        .await
                        .map_err(|e| format!("recv_stream_tokens_ack: {e}"))?;
                    note_stale_ack(latch, status, &rows_tokens(&stale_rows));
                }
                Ok(Some(other)) => return Err(format!("expected Token reply, got {other:?}")),
                Ok(None) => return Err("downstream closed before Token".into()),
                Err(e) => return Err(format!("recv_kind: {e}")),
            }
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
/// be read as the next exchange's reply on a reused connection. A late
/// acknowledged reply read on the way is noted in `latch` (rank 0's latch
/// or a middle's owed record; see [`recv_kind_client_noting`]).
pub async fn recv_restore_verdict(
    down: &Mutex<ActivationClient>,
    latch: Option<&MaskLatch>,
) -> Result<bool, String> {
    match tokio::time::timeout(RESTORE_ACK_TIMEOUT, async {
        match recv_kind_client_noting(down, latch).await {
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
    guard.send(&tensor).await?;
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
    guard.send(&tensor).await?;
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
    guard.send(&tensor).await?;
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

// ───────────────────── structured-output masks on the stage wire ─────────────────────
//
// A json request's sampling steps (the last prompt row and every decode row) carry the
// grammar mask rank 0 computed, so the last stage, which samples but has no grammar, can
// apply it. Frame kinds and headers stay as they are; only the trailing tensor changes:
// I32 `[a, b, H + X]` instead of F32 `[a, b, H]`, `rows = a·b`. Its payload is the f32
// bits of the `rows × H` hidden values, then the mask section
// `[W, n, n × (row, tag, W mask words)]`, zero-padded to `rows · (H + X)` words, with X
// the smallest count that fits it (all u32, little-endian, like every tensor payload).
// Only masked rows are listed, in increasing row order, each under a non-zero tag; an
// unlisted row has no mask. Bit `i` of a row's words allows token `i`, and tokens past
// the last word are not allowed.
//
// A stage on an older build reads the whole tensor and then fails on its dtype in
// `tensor_to_hidden`, so the byte stream stays aligned. Such a stage never answers the
// step; a masked step is only answered by `TokenAck` / `StreamTokensAck`, kinds only
// stages on this build send. Requests without a grammar send exactly the old bytes: the
// `*_step` encoders hand an unmasked frame to the original encoder.
//
// Repeated masks: a frame with exactly one masked row whose mask equals the
// last one sent on the link (on the same connection) carries the marker
// section `[REPEAT, 1, row, tag]` instead, with no words (the W field is the
// marker, so it is never read as a word count or as the probe's W = 0). The
// receiver resolves it from the last single-row mask it decoded on the link
// ([`MaskSendLink`] / [`MaskRecvLink`]); a receiver with none answers that
// row with the acknowledged mask-miss token. Frames with several masked
// rows, batched frames and the probe always go full and leave both caches
// alone.

/// Acknowledgement status: every stage down the chain applied the mask.
pub const MASK_ACK: u32 = 0x4D41_534B; // "MASK"
/// Acknowledgement status from a middle stage: its downstream did not
/// acknowledge the mask (timed out, closed, or replied without an ack).
pub const MASK_UNCONFIRMED: u32 = 0x4E4F_4D4B; // "NOMK"
/// Acknowledgement status: the link below the sender failed, or the sender
/// is dropping its upstream link (it lost a neighbour, or failed a frame).
/// Sent as `TokenAck(-1, tag, MASK_LINK_DOWN)`, with tag 0 when it answers
/// no frame, right before a stage on this build closes its upstream, so the
/// stage above reads a failed link, never a stage that closed the link at
/// a probe it could not read (only an older build does that).
pub const MASK_LINK_DOWN: u32 = 0x4C4E_4B44; // "LNKD"
/// How long a link that could not mask stays refused before the next json
/// request probes it again.
pub const MASK_REPROBE: std::time::Duration = std::time::Duration::from_secs(600);

/// The masks of a masked frame's rows: `[tag, mask words…]` for each
/// masked row, nothing for the others.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskCols {
    rows: usize,
    words: usize,
    /// `(row, tag)` of each masked row, in increasing row order; its words
    /// are at the same index of `data`, `words` per entry.
    masked: Vec<(usize, u32)>,
    data: Vec<u32>,
    /// The repeat marker: one masked row, no words; the link's last mask
    /// applies (see [`MaskRecvLink::resolve`]).
    repeat: bool,
}

impl MaskCols {
    /// `rows` unmasked rows; a masked row carries `words` mask words.
    pub fn new(rows: usize, words: usize) -> Self {
        Self {
            rows,
            words,
            masked: Vec::new(),
            data: Vec::new(),
            repeat: false,
        }
    }

    /// The repeat marker, unresolved. After [`MaskRecvLink::resolve`] only a
    /// marker with no mask to repeat (a miss) is still one.
    pub fn is_repeat(&self) -> bool {
        self.repeat
    }

    /// The words of a frame the repeat caches cover: exactly one masked row,
    /// carrying words. `None` for any other frame (several masked rows, the
    /// probe, a marker).
    fn single_words(&self) -> Option<&[u32]> {
        (!self.repeat && self.masked.len() == 1 && self.words > 0).then_some(&self.data[..])
    }

    /// The marker standing for this frame's single masked row: same row and
    /// tag, no words.
    pub fn to_repeat(&self) -> MaskCols {
        MaskCols {
            rows: self.rows,
            words: 0,
            masked: self.masked.clone(),
            data: Vec::new(),
            repeat: true,
        }
    }

    /// Mask `row` with `words` under the non-zero `tag`.
    pub fn set(&mut self, row: usize, tag: u32, words: &[u32]) {
        assert_ne!(tag, 0, "tag 0 marks an unmasked row");
        assert!(row < self.rows, "row {row} of {}", self.rows);
        assert_eq!(words.len(), self.words, "mask word count");
        let w = self.words;
        match self.masked.binary_search_by_key(&row, |&(r, _)| r) {
            Ok(i) => {
                self.masked[i].1 = tag;
                self.data[i * w..(i + 1) * w].copy_from_slice(words);
            }
            Err(i) => {
                self.masked.insert(i, (row, tag));
                self.data.splice(i * w..i * w, words.iter().copied());
            }
        }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Columns of a masked row (tag + mask words).
    pub fn width(&self) -> usize {
        1 + self.words
    }

    fn entry(&self, row: usize) -> Option<usize> {
        self.masked.binary_search_by_key(&row, |&(r, _)| r).ok()
    }

    /// The row's tag; 0 for an unmasked row.
    pub fn tag(&self, row: usize) -> u32 {
        self.entry(row).map_or(0, |i| self.masked[i].1)
    }

    /// The row's mask words: `None` for an unmasked row, and also for a
    /// masked row that carries no word (a frame this stage can't serve).
    pub fn words(&self, row: usize) -> Option<&[u32]> {
        let i = self.entry(row)?;
        if self.words == 0 {
            return None;
        }
        Some(&self.data[i * self.words..(i + 1) * self.words])
    }

    /// Whether any row is masked.
    pub fn any(&self) -> bool {
        !self.masked.is_empty()
    }

    /// The mask section on the wire: `[W, n, n × (row, tag, W words)]`, or
    /// for the marker `[REPEAT, 1, row, tag]`.
    fn section(&self) -> Vec<u32> {
        if self.repeat {
            let (row, tag) = self.masked[0];
            return vec![REPEAT, 1, row as u32, tag];
        }
        let mut out = Vec::with_capacity(2 + self.masked.len() * (2 + self.words));
        out.push(self.words as u32);
        out.push(self.masked.len() as u32);
        for (i, &(row, tag)) in self.masked.iter().enumerate() {
            out.push(row as u32);
            out.push(tag);
            out.extend_from_slice(&self.data[i * self.words..(i + 1) * self.words]);
        }
        out
    }

    /// Reads a mask section (padding after it is ignored).
    fn from_section(rows: usize, sec: &[u32]) -> Result<Self, String> {
        let bad = |why: &str| format!("masked frame: bad mask section ({why})");
        let (&w, &n) = match sec {
            [w, n, ..] => (w, n),
            _ => return Err(bad("too short")),
        };
        // The marker first: its W is no word count.
        if w == REPEAT {
            let (row, tag) = match sec {
                [_, 1, row, tag, ..] => (*row as usize, *tag),
                _ => return Err(bad("a repeat marker lists exactly one row")),
            };
            if row >= rows || tag == 0 {
                return Err(bad("row out of range or tag 0"));
            }
            let mut cols = Self::new(rows, 0);
            cols.masked.push((row, tag));
            cols.repeat = true;
            return Ok(cols);
        }
        let (w, n) = (w as usize, n as usize);
        let need = w
            .checked_add(2)
            .and_then(|e| e.checked_mul(n))
            .and_then(|b| b.checked_add(2))
            .filter(|&need| need <= sec.len())
            .ok_or_else(|| bad("longer than the tensor"))?;
        let mut cols = Self::new(rows, w);
        cols.masked.reserve(n);
        cols.data.reserve(n * w);
        for e in sec[2..need].chunks_exact(2 + w) {
            let (row, tag) = (e[0] as usize, e[1]);
            if row >= rows || tag == 0 {
                return Err(bad("row out of range or tag 0"));
            }
            if cols.masked.last().is_some_and(|&(r, _)| r >= row) {
                return Err(bad("rows out of order"));
            }
            cols.masked.push((row, tag));
            cols.data.extend_from_slice(&e[2..]);
        }
        Ok(cols)
    }
}

/// `hidden` (`shape` = `[a, b, h]`) plus `cols` as one I32 tensor
/// `[a, b, h + x]` (see the layout above). Refused when it would exceed the
/// transport's tensor cap.
fn masked_tensor(hidden: &[f32], shape: [u32; 3], cols: &MaskCols) -> TransportResult<Tensor> {
    let rows = shape[0] as usize * shape[1] as usize;
    let h = shape[2] as usize;
    if hidden.len() != rows * h || cols.rows() != rows || rows == 0 {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "masked frame: {} floats and {} mask rows for shape {shape:?}",
            hidden.len(),
            cols.rows()
        ))));
    }
    let section = cols.section();
    let total = h + section.len().div_ceil(rows);
    let bytes = rows
        .checked_mul(total)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= cascadia_transport::MAX_TENSOR_BYTES && total <= u32::MAX as usize)
        .ok_or_else(|| {
            TransportError::Io(std::io::Error::other(format!(
                "masked frame of {rows} rows x {total} columns exceeds the tensor cap"
            )))
        })?;
    let mut data = Vec::with_capacity(bytes);
    for v in hidden {
        data.extend_from_slice(&v.to_le_bytes());
    }
    for w in &section {
        data.extend_from_slice(&w.to_le_bytes());
    }
    data.resize(bytes, 0);
    Ok(Tensor::new(
        DType::I32,
        [shape[0], shape[1], total as u32],
        data,
    ))
}

/// A step tensor's hidden rows, the shape a plain frame would carry, and
/// the mask columns of a masked frame.
pub type SplitStep = (Vec<f32>, [u32; 3], Option<MaskCols>);

/// The trailing tensor of a sampling-family frame as this build reads it.
#[derive(Debug)]
pub enum StepTensor {
    /// F32 hidden rows, as every older build sends.
    Plain(Vec<f32>, [u32; 3]),
    /// Hidden rows plus mask columns; [`StepTensor::split`] separates them.
    Masked(Tensor),
}

fn step_tensor(t: Tensor) -> TransportResult<StepTensor> {
    match t.dtype {
        DType::F32 => {
            let (h, shape) = tensor_to_hidden(&t)?;
            Ok(StepTensor::Plain(h, shape))
        }
        DType::I32 => Ok(StepTensor::Masked(t)),
        other => Err(TransportError::Io(std::io::Error::other(format!(
            "expected F32 hidden tensor, got {other:?}"
        )))),
    }
}

impl StepTensor {
    pub fn is_masked(&self) -> bool {
        matches!(self, StepTensor::Masked(_))
    }

    /// Rows of hidden width `h`, the shape a plain frame would have carried,
    /// and the mask columns of a masked frame. `Err` when a masked frame's
    /// rows are narrower than `h`.
    pub fn split(self, h: usize) -> Result<SplitStep, String> {
        let t = match self {
            StepTensor::Plain(hidden, shape) => return Ok((hidden, shape, None)),
            StepTensor::Masked(t) => t,
        };
        let [a, b, total] = t.shape;
        let total = total as usize;
        if total < h {
            return Err(format!(
                "masked frame rows are {total} wide, narrower than the hidden width {h}"
            ));
        }
        let rows = a as usize * b as usize;
        let Some(len) = rows
            .checked_mul(total)
            .filter(|&n| n.checked_mul(4) == Some(t.data.len()))
        else {
            return Err(format!(
                "masked frame of shape {:?} carries {} bytes",
                t.shape,
                t.data.len()
            ));
        };
        let word = |i: usize| {
            let c = &t.data[i * 4..i * 4 + 4];
            u32::from_le_bytes([c[0], c[1], c[2], c[3]])
        };
        let section: Vec<u32> = (rows * h..len).map(word).collect();
        let cols = MaskCols::from_section(rows, &section)?;
        let hidden = (0..rows * h).map(|i| f32::from_bits(word(i))).collect();
        Ok((hidden, [a, b, h as u32], Some(cols)))
    }
}

fn forward_header(
    kind: FrameKind,
    past_seq_len: u32,
    sampling: &SamplingConfig,
    push_history: bool,
) -> [u8; 8 + SAMPLING_WIRE_BYTES + 1] {
    let mut header = [0u8; 8 + SAMPLING_WIRE_BYTES + 1];
    header[0..4].copy_from_slice(&(kind as u32).to_be_bytes());
    header[4..8].copy_from_slice(&past_seq_len.to_be_bytes());
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    encode_sampling(sampling, &mut sbytes);
    header[8..8 + SAMPLING_WIRE_BYTES].copy_from_slice(&sbytes);
    header[8 + SAMPLING_WIRE_BYTES] = u8::from(push_history);
    header
}

async fn send_header_and_tensor(
    cli: &Mutex<ActivationClient>,
    header: &[u8],
    tensor: &Tensor,
) -> TransportResult<()> {
    let mut guard = cli.lock().await;
    guard.send_raw(header).await?;
    guard.send(tensor).await?;
    Ok(())
}

/// Writes `header` and the masked tensor of `hidden` + `cols` under the
/// link's lock. With `link`, a frame with one masked row whose mask equals the
/// last one written on this connection goes as the marker, and the link
/// records what went; a failed write clears it.
async fn send_header_and_masked(
    cli: &Mutex<ActivationClient>,
    header: &[u8],
    hidden: &[f32],
    shape: [u32; 3],
    cols: &MaskCols,
    link: Option<&MaskSendLink>,
) -> TransportResult<()> {
    let mut guard = cli.lock().await;
    let generation = link.map_or(0, MaskSendLink::generation);
    let single = link.and(cols.single_words());
    let repeat = match (link, single) {
        (Some(l), Some(words)) => l.cache().repeats(generation, words),
        _ => false,
    };
    let sent = async {
        let tensor = if repeat {
            masked_tensor(hidden, shape, &cols.to_repeat())?
        } else {
            masked_tensor(hidden, shape, cols)?
        };
        guard.send_raw(header).await?;
        guard.send(&tensor).await?;
        Ok(())
    }
    .await;
    if let Some(l) = link {
        match (&sent, single) {
            (Err(_), _) => l.clear(),
            (Ok(()), Some(words)) => {
                l.cache().record(generation, words);
                if repeat {
                    l.markers.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
            }
            (Ok(()), None) => {}
        }
    }
    sent
}

/// A single-row Forward-family frame (`Forward`, `ForwardNoSample`,
/// `ForwardPrefill`); `cols: None` sends exactly what [`send_forward`] and
/// its siblings send.
#[allow(clippy::too_many_arguments)]
pub async fn send_forward_step(
    cli: &Mutex<ActivationClient>,
    kind: FrameKind,
    past_seq_len: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
    push_history: bool,
    cols: Option<&MaskCols>,
    link: Option<&MaskSendLink>,
) -> TransportResult<()> {
    let Some(cols) = cols else {
        return send_forward_kind(
            cli,
            kind,
            past_seq_len,
            sampling,
            hidden_f32,
            hidden_shape,
            push_history,
        )
        .await;
    };
    let header = forward_header(kind, past_seq_len, sampling, push_history);
    send_header_and_masked(cli, &header, hidden_f32, hidden_shape, cols, link).await
}

/// Body of a Forward-family frame (kind consumed), masked or not:
/// `(past_seq_len, sampling, push_history, tensor)`. Reads the whole frame
/// before returning.
pub async fn recv_forward_step_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, SamplingConfig, bool, StepTensor)> {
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
    Ok((past_seq_len, sampling, push_history, step_tensor(tensor)?))
}

/// A batched forward (`ForwardBatch`, `ForwardBatchPrefill`,
/// `ForwardBatchPrefillNoSample`); `cols: None` sends exactly what
/// [`send_forward_batch_prefill`] and its siblings send.
#[allow(clippy::too_many_arguments)]
pub async fn send_forward_batch_step(
    kind: FrameKind,
    cli: &Mutex<ActivationClient>,
    past_seq_len_start: u32,
    batch_count: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    hidden_shape: [u32; 3],
    cols: Option<&MaskCols>,
) -> TransportResult<()> {
    let Some(cols) = cols else {
        return send_forward_batch_kind(
            kind,
            cli,
            past_seq_len_start,
            batch_count,
            sampling,
            hidden_f32,
            hidden_shape,
        )
        .await;
    };
    if batch_count == 0 || batch_count > MAX_BATCH_COUNT || hidden_shape[1] != batch_count {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "send_forward_batch: batch_count {batch_count} (shape {hidden_shape:?}) out of range 1..={MAX_BATCH_COUNT}"
        ))));
    }
    let tensor = masked_tensor(hidden_f32, hidden_shape, cols)?;
    let mut header = [0u8; 12 + SAMPLING_WIRE_BYTES];
    header[0..4].copy_from_slice(&(kind as u32).to_be_bytes());
    header[4..8].copy_from_slice(&past_seq_len_start.to_be_bytes());
    header[8..12].copy_from_slice(&batch_count.to_be_bytes());
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    encode_sampling(sampling, &mut sbytes);
    header[12..12 + SAMPLING_WIRE_BYTES].copy_from_slice(&sbytes);
    send_header_and_tensor(cli, &header, &tensor).await
}

/// Body of a batched forward (kind consumed), masked or not:
/// `(past_seq_len_start, batch_count, sampling, tensor)`.
pub async fn recv_forward_batch_step_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, u32, SamplingConfig, StepTensor)> {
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
    Ok((
        past_seq_len_start,
        batch_count,
        sampling,
        step_tensor(tensor)?,
    ))
}

/// [`send_stream_open`] with optional mask columns (`None`: the same bytes).
#[allow(clippy::too_many_arguments)]
pub async fn send_stream_open_step(
    cli: &Mutex<ActivationClient>,
    batch_id: u32,
    slot: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    rows: u32,
    h: u32,
    cols: Option<&MaskCols>,
    link: Option<&MaskSendLink>,
) -> TransportResult<()> {
    let Some(cols) = cols else {
        return send_stream_open(cli, batch_id, slot, sampling, hidden_f32, rows, h).await;
    };
    let mut header = [0u8; 16 + SAMPLING_WIRE_BYTES];
    header[0..4].copy_from_slice(&(FrameKind::StreamOpen as u32).to_be_bytes());
    header[4..8].copy_from_slice(&batch_id.to_be_bytes());
    header[8..12].copy_from_slice(&slot.to_be_bytes());
    header[12..16].copy_from_slice(&rows.to_be_bytes());
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    encode_sampling(sampling, &mut sbytes);
    header[16..].copy_from_slice(&sbytes);
    send_header_and_masked(cli, &header, hidden_f32, [1, rows, h], cols, link).await
}

/// Body of a `StreamOpen` (kind consumed), masked or not:
/// `(batch_id, slot, rows, sampling, tensor)`.
pub async fn recv_stream_open_step_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, u32, u32, SamplingConfig, StepTensor)> {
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
    Ok((batch_id, slot, rows, sampling, step_tensor(tensor)?))
}

/// [`send_stream_feed`] with optional mask columns (`None`: the same bytes).
#[allow(clippy::too_many_arguments)]
pub async fn send_stream_feed_step(
    cli: &Mutex<ActivationClient>,
    batch_id: u32,
    slot: u32,
    flags: u32,
    sampling: &SamplingConfig,
    hidden_f32: &[f32],
    rows: u32,
    h: u32,
    cols: Option<&MaskCols>,
    link: Option<&MaskSendLink>,
) -> TransportResult<()> {
    let Some(cols) = cols else {
        return send_stream_feed(cli, batch_id, slot, flags, sampling, hidden_f32, rows, h).await;
    };
    let mut header = [0u8; 20 + SAMPLING_WIRE_BYTES];
    header[0..4].copy_from_slice(&(FrameKind::StreamFeed as u32).to_be_bytes());
    header[4..8].copy_from_slice(&batch_id.to_be_bytes());
    header[8..12].copy_from_slice(&slot.to_be_bytes());
    header[12..16].copy_from_slice(&rows.to_be_bytes());
    header[16..20].copy_from_slice(&flags.to_be_bytes());
    let mut sbytes = [0u8; SAMPLING_WIRE_BYTES];
    encode_sampling(sampling, &mut sbytes);
    header[20..].copy_from_slice(&sbytes);
    send_header_and_masked(cli, &header, hidden_f32, [1, rows, h], cols, link).await
}

/// Body of a `StreamFeed` (kind consumed), masked or not:
/// `(batch_id, slot, rows, flags, sampling, tensor)`.
pub async fn recv_stream_feed_step_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, u32, u32, u32, SamplingConfig, StepTensor)> {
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
    Ok((batch_id, slot, rows, flags, sampling, step_tensor(tensor)?))
}

/// [`send_stream_decode`] with optional mask columns (`None`: the same bytes).
pub async fn send_stream_decode_step(
    cli: &Mutex<ActivationClient>,
    batch_id: u32,
    rows: &[(u32, u32)],
    hidden_f32: &[f32],
    h: u32,
    cols: Option<&MaskCols>,
    link: Option<&MaskSendLink>,
) -> TransportResult<()> {
    let Some(cols) = cols else {
        return send_stream_decode(cli, batch_id, rows, hidden_f32, h).await;
    };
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
    send_header_and_masked(cli, &header, hidden_f32, [1, n, h], cols, link).await
}

/// Body of a `StreamDecode` (kind consumed), masked or not:
/// `(batch_id, [(slot, pos)], tensor)`.
pub async fn recv_stream_decode_step_body_server(
    srv: &Mutex<ActivationServer>,
) -> TransportResult<(u32, Vec<(u32, u32)>, StepTensor)> {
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
    Ok((batch_id, rows, step_tensor(tensor)?))
}

fn token_ack_bytes(token_id: i64, tag: u32, status: u32) -> [u8; 20] {
    let mut bytes = [0u8; 20];
    bytes[0..4].copy_from_slice(&(FrameKind::TokenAck as u32).to_be_bytes());
    bytes[4..12].copy_from_slice(&token_id.to_be_bytes());
    bytes[12..16].copy_from_slice(&tag.to_be_bytes());
    bytes[16..20].copy_from_slice(&status.to_be_bytes());
    bytes
}

/// Reply to a masked step: `TokenAck(token, tag, status)`.
pub async fn send_token_ack_upstream(
    srv: &Mutex<ActivationServer>,
    token_id: i64,
    tag: u32,
    status: u32,
) -> TransportResult<()> {
    let bytes = token_ack_bytes(token_id, tag, status);
    let mut guard = srv.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// A worker's answer to a single-row masked frame whose repeat marker it
/// can't resolve: the acknowledged mask-miss token for `tag`, with no layer
/// run and nothing forwarded.
pub async fn send_mask_miss_upstream(
    srv: &Mutex<ActivationServer>,
    tag: u32,
) -> TransportResult<()> {
    tracing::warn!(
        tag,
        "a repeat token mask arrived with no mask to repeat; answering a mask miss"
    );
    send_token_ack_upstream(srv, MASK_MISS_TOKEN.into(), tag, MASK_ACK).await
}

/// Body of a `TokenAck` (kind consumed): `(token, tag, status)`.
pub async fn recv_token_ack_body_client(
    cli: &Mutex<ActivationClient>,
) -> TransportResult<(i64, u32, u32)> {
    let mut guard = cli.lock().await;
    let raw = guard.recv_raw(16).await?;
    drop(guard);
    if raw.len() != 16 {
        return Err(TransportError::SocketClosed);
    }
    Ok((
        i64::from_be_bytes(raw[0..8].try_into().unwrap()),
        be_u32(&raw[8..12]),
        be_u32(&raw[12..16]),
    ))
}

/// Reply to a masked stream frame: `StreamTokensAck(batch_id, status, rows)`.
pub async fn send_stream_tokens_ack_upstream(
    srv: &Mutex<ActivationServer>,
    batch_id: u32,
    status: u32,
    tokens: &[(u32, i64)],
) -> TransportResult<()> {
    let n = tokens.len() as u32;
    if n == 0 || n > MAX_STREAM_ROWS {
        return Err(TransportError::Io(std::io::Error::other(format!(
            "stream tokens: rows {n} out of range 1..={MAX_STREAM_ROWS}"
        ))));
    }
    let mut bytes = Vec::with_capacity(16 + tokens.len() * 12);
    bytes.extend_from_slice(&(FrameKind::StreamTokensAck as u32).to_be_bytes());
    bytes.extend_from_slice(&batch_id.to_be_bytes());
    bytes.extend_from_slice(&status.to_be_bytes());
    bytes.extend_from_slice(&n.to_be_bytes());
    for &(slot, tok) in tokens {
        bytes.extend_from_slice(&slot.to_be_bytes());
        bytes.extend_from_slice(&tok.to_be_bytes());
    }
    let mut guard = srv.lock().await;
    guard.send_raw(&bytes).await?;
    Ok(())
}

/// Body of a `StreamTokensAck` (kind consumed): `(batch_id, status, rows)`.
pub async fn recv_stream_tokens_ack_body_client(
    cli: &Mutex<ActivationClient>,
) -> TransportResult<(u32, u32, Vec<(u32, i64)>)> {
    let mut guard = cli.lock().await;
    let raw = guard.recv_raw(12).await?;
    if raw.len() != 12 {
        return Err(TransportError::SocketClosed);
    }
    let (batch_id, status, n) = (be_u32(&raw[0..4]), be_u32(&raw[4..8]), be_u32(&raw[8..12]));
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
                i64::from_be_bytes(c[4..12].try_into().unwrap()),
            )
        })
        .collect();
    Ok((batch_id, status, toks))
}

/// Rank 0's per-engine memory that its pipeline could not apply a mask: set
/// after a masked step that timed out or came back without an
/// acknowledgement, so later json requests fail at once instead of stalling
/// the pipeline each time. It outlives a re-dial, is cleared when a late
/// acknowledged reply turns up (the stage was slow, not old), and stops
/// refusing after [`MASK_REPROBE`] so the next json request probes again.
///
/// On a middle stage the same record notes a late acknowledged reply it
/// dropped ([`MaskLatch::take_owed`]), so it can tell the stages above with
/// its next reply (see [`send_owed_late_ack`]), and whether the stages
/// below acknowledged a mask on the current connection below
/// ([`MaskLatch::below_masks`]).
///
/// A latch set by an unanswered mask-support probe refuses for
/// [`cascadia_grammar::MASK_PROBE_REPROBE_AFTER`] instead: a probe costs a
/// json request only a short wait.
#[derive(Debug, Default)]
pub struct MaskLatch {
    /// When it was set, for how long it refuses, and whether it outlives a
    /// new downstream connection (see [`MaskLatch::set_probe_closed`]).
    at: std::sync::Mutex<Option<(std::time::Instant, std::time::Duration, bool)>>,
    owed: std::sync::atomic::AtomicBool,
    /// A middle stage: the stages below acknowledged a mask (a relayed probe
    /// or masked step) on the current connection below.
    below_masks: std::sync::atomic::AtomicBool,
}

impl MaskLatch {
    fn slot(
        &self,
    ) -> std::sync::MutexGuard<'_, Option<(std::time::Instant, std::time::Duration, bool)>> {
        self.at.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether a late acknowledged reply was dropped since the last call.
    pub fn take_owed(&self) -> bool {
        self.owed.swap(false, std::sync::atomic::Ordering::SeqCst)
    }

    pub fn set(&self) {
        self.set_at(std::time::Instant::now());
    }

    pub fn set_at(&self, at: std::time::Instant) {
        *self.slot() = Some((at, MASK_REPROBE, false));
    }

    /// Set by an unanswered mask-support probe.
    pub fn set_probe(&self) {
        self.set_probe_at(std::time::Instant::now());
    }

    pub fn set_probe_at(&self, at: std::time::Instant) {
        *self.slot() = Some((at, cascadia_grammar::MASK_PROBE_REPROBE_AFTER, false));
    }

    /// Set by a probe the downstream answered by closing the link
    /// ([`ProbeFailure::ClosedAtProbe`]): refuses as long as an unanswered
    /// probe's latch, and outlives the re-dial that close brings, since it
    /// is about a stage's build, not about the old connection.
    pub fn set_probe_closed(&self) {
        self.set_probe_closed_at(std::time::Instant::now());
    }

    pub fn set_probe_closed_at(&self, at: std::time::Instant) {
        *self.slot() = Some((at, cascadia_grammar::MASK_PROBE_REPROBE_AFTER, true));
    }

    /// A middle stage: whether the stages below acknowledged a mask on the
    /// current connection below. With it, silence or a failed link below on
    /// a masked step or probe is a link failure (`MASK_LINK_DOWN`), not an
    /// older build.
    pub fn below_masks(&self) -> bool {
        self.below_masks.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub(crate) fn note_below_masks(&self) {
        self.below_masks
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// A middle stage's connection below is gone or replaced (a failed
    /// link, a re-dial, a re-link): its evidence goes with it.
    pub fn forget_below(&self) {
        self.below_masks
            .store(false, std::sync::atomic::Ordering::SeqCst);
    }

    /// A new downstream connection: clear the latch, unless a probe the
    /// downstream closed the link at set it and it still refuses.
    pub fn forget_link(&self) {
        let mut slot = self.slot();
        let keep = slot.is_some_and(|(t, window, outlives)| {
            outlives && std::time::Instant::now().saturating_duration_since(t) < window
        });
        if !keep {
            *slot = None;
        }
    }

    pub fn clear(&self) {
        *self.slot() = None;
    }

    pub fn is_set(&self) -> bool {
        self.slot().is_some()
    }

    /// Whether a json request must be refused now.
    pub fn refuses(&self) -> bool {
        self.refuses_at(std::time::Instant::now())
    }

    pub fn refuses_at(&self, now: std::time::Instant) -> bool {
        self.slot()
            .is_some_and(|(t, window, _)| now.saturating_duration_since(t) < window)
    }
}

/// The tokens of a stream reply's rows.
pub(crate) fn rows_tokens(rows: &[(u32, i64)]) -> Vec<i64> {
    rows.iter().map(|&(_, t)| t).collect()
}

/// A late acknowledged reply read and dropped: the stage behind it does mask.
/// `tokens` are the reply's tokens: one carrying the mask-miss token proves
/// nothing about the chain, so it is no evidence.
pub(crate) fn note_stale_ack(latch: Option<&MaskLatch>, status: u32, tokens: &[i64]) {
    if tokens.contains(&i64::from(MASK_MISS_TOKEN)) {
        return;
    }
    if status == MASK_ACK {
        if let Some(l) = latch {
            l.clear();
            l.owed.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

/// Tag of the marker a middle stage sends up for a late acknowledged reply
/// it dropped. Rank 0 never tags a step 0, so every wait above reads the
/// marker as a stale acknowledged reply: it is dropped, and it clears rank
/// 0's latch.
pub const LATE_ACK_TAG: u32 = 0;

/// A middle stage: before its next reply upstream, pass on a late
/// acknowledged reply it dropped (`TokenAck(-1, LATE_ACK_TAG, MASK_ACK)`).
pub async fn send_owed_late_ack(
    up: &Mutex<ActivationServer>,
    late: &MaskLatch,
) -> TransportResult<()> {
    if late.take_owed() {
        send_token_ack_upstream(up, -1, LATE_ACK_TAG, MASK_ACK).await?;
    }
    Ok(())
}

/// Rank 0: a reply its downstream link still owes after a wait that gave up
/// (a mask-support probe left unanswered: a slow but new stage answers it
/// late), expected until a grace time. While one is owed, bytes on the idle
/// link are that reply, read through the stale-discard path, not a dead
/// link (see [`drain_idle_link`]). Shared by the engine and its link keeper.
#[derive(Debug, Default)]
pub struct OwedLateReply {
    until: std::sync::Mutex<Option<std::time::Instant>>,
    acked: std::sync::atomic::AtomicBool,
}

impl OwedLateReply {
    /// A late reply is expected until `until`.
    pub fn owe_until(&self, until: std::time::Instant) {
        *self.until.lock().unwrap_or_else(|e| e.into_inner()) = Some(until);
    }

    /// Whether a late reply is still expected now.
    pub fn is_owed(&self) -> bool {
        self.until
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some_and(|t| std::time::Instant::now() < t)
    }

    /// A reply to a frame sent after the wait that gave up was read: the
    /// late reply, which the link carries in front of it, is past (read by
    /// that reply's wait, or never coming).
    pub fn settle(&self) {
        *self.until.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// A late reply was read: `status` and its tokens. An acknowledged one
    /// that isn't a mask miss is evidence that the stages mask.
    pub(crate) fn note(&self, status: u32, tokens: &[i64]) {
        if status == MASK_ACK && !tokens.contains(&i64::from(MASK_MISS_TOKEN)) {
            self.acked.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Whether an acknowledged late reply was read since the last call.
    pub fn take_acked(&self) -> bool {
        self.acked.swap(false, std::sync::atomic::Ordering::SeqCst)
    }

    /// Whether an acknowledged late reply was read and not yet taken (tests:
    /// the idle-link keeper may read it before a request does).
    #[cfg(test)]
    pub fn has_acked(&self) -> bool {
        self.acked.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// One reply frame off an idle link, under the caller's lock: its status
/// (0 for a plain `Token`) and tokens. `Err` for anything that isn't a
/// reply, EOF included. `kind`: the frame's kind bytes when already read
/// (see [`injected_frame_start`]). On an injected link the body is read
/// with a bound (see [`read_reply_body`]).
async fn read_idle_reply(
    c: &mut ActivationClient,
    kind: Option<Vec<u8>>,
) -> Result<(u32, Vec<i64>), String> {
    let kind = match kind {
        Some(kind) => kind,
        None => c.recv_raw(4).await.map_err(|e| e.to_string())?,
    };
    let kind = parse_kind(&kind).map_err(|e| e.to_string())?;
    let body = |n: usize, raw: &[u8]| {
        if raw.len() == n {
            Ok(())
        } else {
            Err("short reply body".to_string())
        }
    };
    match kind {
        FrameKind::Token => {
            let raw = read_reply_body(c, 8).await?;
            body(8, &raw)?;
            Ok((0, vec![i64::from_be_bytes(raw[..8].try_into().unwrap())]))
        }
        FrameKind::TokenAck => {
            let raw = read_reply_body(c, 16).await?;
            body(16, &raw)?;
            let token = i64::from_be_bytes(raw[0..8].try_into().unwrap());
            Ok((be_u32(&raw[12..16]), vec![token]))
        }
        FrameKind::StreamTokensAck => {
            let raw = read_reply_body(c, 12).await?;
            body(12, &raw)?;
            let (status, n) = (be_u32(&raw[4..8]), be_u32(&raw[8..12]));
            if n == 0 || n > MAX_STREAM_ROWS {
                return Err(format!("stream tokens: rows {n} out of range"));
            }
            let rows = read_reply_body(c, n as usize * 12).await?;
            body(n as usize * 12, &rows)?;
            let tokens = rows
                .chunks_exact(12)
                .map(|r| i64::from_be_bytes(r[4..12].try_into().unwrap()))
                .collect();
            Ok((status, tokens))
        }
        other => Err(format!("unexpected {other:?} on an idle link")),
    }
}

/// `n` bytes of a reply body whose kind was read. On an injected link the
/// read is bounded by the transport's
/// [`FRAME_PHASE_GRACE`](cascadia_transport::FRAME_PHASE_GRACE) to start
/// (and as much again to finish), so a stalled body doesn't hold the link's
/// lock up to the frame-start idle ceiling; the caller then closes the link,
/// which is out of step. A TCP link keeps the unbounded read.
async fn read_reply_body(c: &mut ActivationClient, n: usize) -> Result<Vec<u8>, String> {
    let res = if c.is_injected() {
        c.recv_raw_token(n, cascadia_transport::FRAME_PHASE_GRACE)
            .await
    } else {
        c.recv_raw(n).await
    };
    res.map_err(|e| e.to_string())
}

/// Rank 0, on an idle link (no frame in flight), under the caller's lock:
/// whether the link is alive. Nothing to read: alive. Bytes while a late
/// reply is owed ([`OwedLateReply`]): each waiting reply is read and noted,
/// and the link is alive unless one of them is not a reply (or EOF). Bytes
/// with nothing owed: the downstream never sends unsolicited bytes, so the
/// link is dead or out of step.
pub async fn drain_idle_link(c: &mut ActivationClient, owed: &OwedLateReply) -> bool {
    let alive = drain_idle_link_inner(c, owed).await;
    // An injected link is never re-dialed: one found dead, or out of step
    // after a frame start was read, is closed for the embedder to re-attach.
    if !alive && c.is_injected() {
        c.close().await;
    }
    alive
}

async fn drain_idle_link_inner(c: &mut ActivationClient, owed: &OwedLateReply) -> bool {
    loop {
        let kind = if c.is_injected() {
            match injected_frame_start(c).await {
                Ok(None) => return true,
                Ok(Some(kind)) => Some(kind),
                Err(_) => return false,
            }
        } else {
            // Timing out means nothing to read: idle and alive.
            let readable =
                tokio::time::timeout(std::time::Duration::from_millis(1), c.wait_readable())
                    .await
                    .is_ok();
            if !readable {
                return true;
            }
            None
        };
        if !owed.is_owed() {
            return false;
        }
        match read_idle_reply(c, kind).await {
            Ok((MASK_LINK_DOWN, _)) => {
                tracing::warn!("the stage below dropped the idle link");
                return false;
            }
            Ok((status, tokens)) => {
                tracing::debug!(status, ?tokens, "late reply read on an idle link");
                owed.note(status, &tokens);
            }
            Err(e) => {
                tracing::warn!(error = %e, "idle link carried something other than a late reply");
                return false;
            }
        }
    }
}

/// Whether `cols` is the mask-support probe: one masked row with no mask
/// words. A stage on this build answers it without running its layers or
/// touching any state (middles pass it on); see [`probe_mask_support`].
pub fn is_mask_probe(cols: &MaskCols) -> bool {
    // The marker is checked first: it too has one masked row and no words.
    !cols.is_repeat() && cols.rows() == 1 && cols.width() == 1 && cols.tag(0) != 0
}

/// The sending end of one link's repeat state: the last single-row mask
/// written on it and the connection it went on. Shared by everything that
/// writes to the link; checked and updated under the link's lock, around
/// the write.
#[derive(Debug, Default)]
pub struct MaskSendLink {
    cache: std::sync::Mutex<MaskSendCache>,
    /// The link's connection generation, bumped on every re-dial while the
    /// client's lock is held. `None`: the link never re-dials.
    generation: Option<Arc<std::sync::atomic::AtomicU64>>,
    /// Frames sent as the marker (for logs and tests).
    markers: std::sync::atomic::AtomicU64,
}

impl MaskSendLink {
    /// A link whose connection is re-dialed in place: `generation` counts the
    /// connections.
    pub fn on_link(generation: Arc<std::sync::atomic::AtomicU64>) -> Self {
        Self {
            generation: Some(generation),
            ..Self::default()
        }
    }

    fn cache(&self) -> std::sync::MutexGuard<'_, MaskSendCache> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn generation(&self) -> u64 {
        self.generation
            .as_ref()
            .map_or(0, |g| g.load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Forget the last mask: the next single-row masked frame goes full.
    /// On any failed step on the link, an abort, a latch.
    pub fn clear(&self) {
        self.cache().clear();
    }

    pub fn is_empty(&self) -> bool {
        self.cache().is_empty()
    }

    /// Frames sent as the marker so far.
    pub fn markers_sent(&self) -> u64 {
        self.markers.load(std::sync::atomic::Ordering::SeqCst)
    }

    #[cfg(test)]
    pub(crate) fn record_for_tests(&self, words: &[u32]) {
        let g = self.generation();
        self.cache().record(g, words);
    }
}

/// The receiving end of one link's repeat state: the last single-row mask
/// decoded on it. A worker's upstream link is accepted once; a re-attach
/// that replaces it clears this (see `forget_replaced_mask_links`).
#[derive(Debug, Default)]
pub struct MaskRecvLink {
    cache: std::sync::Mutex<MaskRecvCache>,
}

impl MaskRecvLink {
    fn cache(&self) -> std::sync::MutexGuard<'_, MaskRecvCache> {
        self.cache.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A decoded frame's mask columns, with a marker resolved to the last
    /// single-row mask decoded on the link (same row and tag). A marker with
    /// no mask to repeat comes back as it went in: still
    /// [`MaskCols::is_repeat`], which is a miss. A full single-row frame is
    /// committed; every other frame passes through untouched. Call it once
    /// every frame of the step is read, before any layer runs.
    pub fn resolve(&self, cols: MaskCols) -> MaskCols {
        let mut cache = self.cache();
        if cols.is_repeat() {
            let Some(words) = cache.last() else {
                return cols;
            };
            let (row, tag) = cols.masked[0];
            let mut full = MaskCols::new(cols.rows, words.len());
            full.set(row, tag, words);
            return full;
        }
        if let Some(words) = cols.single_words() {
            cache.commit(words);
        }
        cols
    }

    /// Forget the last mask: a marker now misses. On a decode error of a
    /// masked frame.
    pub fn clear(&self) {
        self.cache().clear();
    }
}

/// The kind bytes of a frame already on an injected link, read without
/// waiting: an injected stream can't be peeked, and a zero frame-start
/// budget consumes nothing when no frame has started. `Ok(None)`: nothing
/// there. `Err`: EOF or a failed link.
async fn injected_frame_start(c: &mut ActivationClient) -> Result<Option<Vec<u8>>, String> {
    match c.recv_raw_token(4, std::time::Duration::ZERO).await {
        Ok(kind) => Ok(Some(kind)),
        Err(TransportError::FrameStartTimeout(_)) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// [`link_idle`] on an injected link: nothing there is idle; EOF or a
/// failed link is not. A frame there is not idle either; a reply is read
/// whole, so the link stays aligned, and dropped as the next wait would drop
/// a stale reply (an acknowledged one noted on `latch`). A link-down notice
/// (see [`drop_upstream_link_down`]), or anything that isn't a whole reply,
/// closes the link: it is dead or out of step, and the probe then fails as a
/// link error.
async fn injected_link_idle(c: &mut ActivationClient, latch: Option<&MaskLatch>) -> bool {
    let kind = match injected_frame_start(c).await {
        Ok(None) => return true,
        Ok(Some(kind)) => kind,
        Err(_) => return false,
    };
    match read_idle_reply(c, Some(kind)).await {
        Ok((MASK_LINK_DOWN, _)) => {
            tracing::warn!("the stage below dropped the link before a probe");
            c.close().await;
        }
        Ok((status, tokens)) => {
            tracing::debug!(status, ?tokens, "stale reply read on a link before a probe");
            note_stale_ack(latch, status, &tokens);
        }
        Err(e) => {
            tracing::warn!(error = %e, "a link before a probe carried something other than a reply");
            c.close().await;
        }
    }
    false
}

/// Whether a link has nothing to read (no bytes, no EOF): a close read after
/// a frame sent on it then answers that frame. Waits up to 1 ms for the
/// runtime to see what is already on the socket. An injected link is looked
/// at without waiting (see [`injected_link_idle`]).
async fn link_idle(down: &Mutex<ActivationClient>, latch: Option<&MaskLatch>) -> bool {
    let mut c = down.lock().await;
    if c.is_injected() {
        return injected_link_idle(&mut c, latch).await;
    }
    tokio::time::timeout(std::time::Duration::from_millis(1), c.wait_readable())
        .await
        .is_err()
}

/// [`link_idle`] without the wait: only what the runtime has already seen
/// on the socket (a middle's check, inside rank 0's probe wait).
async fn link_idle_now(down: &Mutex<ActivationClient>, latch: Option<&MaskLatch>) -> bool {
    let mut c = down.lock().await;
    if c.is_injected() {
        return injected_link_idle(&mut c, latch).await;
    }
    let mut readable = std::pin::pin!(c.wait_readable());
    std::future::poll_fn(|cx| {
        std::task::Poll::Ready(std::future::Future::poll(readable.as_mut(), cx).is_pending())
    })
    .await
}

/// A worker dropping its upstream link (under the caller's lock): first a
/// best-effort `TokenAck(-1, 0, MASK_LINK_DOWN)`, so a stage above waiting on
/// a probe reads a failed link rather than a close at the probe (see
/// [`MASK_LINK_DOWN`]); then the drop. The listener stays.
pub async fn drop_upstream_link_down(srv: &mut ActivationServer) {
    if srv.is_connected() {
        let bytes = token_ack_bytes(-1, LATE_ACK_TAG, MASK_LINK_DOWN);
        let _ =
            tokio::time::timeout(std::time::Duration::from_millis(200), srv.send_raw(&bytes)).await;
    }
    srv.disconnect().await;
}

/// Rank 0: ask every stage whether it applies masks, with a masked
/// single-row `Forward` that carries no mask words. Every stage on this
/// build acknowledges it without touching any state; a stage on an older
/// build fails to decode it, survives (a failed `Forward` is not fatal on
/// any older worker), and never answers; a stage on a later older build
/// (one that drops its links on a failed frame) closes the link instead.
/// `Err` says why there was no acknowledgement, telling a failed link apart;
/// the socket is kept as on any masked step.
pub async fn probe_mask_support(
    down: &Mutex<ActivationClient>,
    h: usize,
    deadline: std::time::Duration,
    tag: u32,
    latch: &MaskLatch,
) -> Result<(), ProbeFailure> {
    let mut cols = MaskCols::new(1, 0);
    cols.set(0, tag, &[]);
    // A link with bytes or an EOF on it before the probe goes is dead or out
    // of step already: a close the wait then reads says nothing about how
    // the stages answer the probe.
    let idle = link_idle(down, Some(latch)).await;
    send_forward_step(
        down,
        FrameKind::Forward,
        0,
        &SamplingConfig::default(),
        &vec![0.0; h],
        [1, 1, h as u32],
        false,
        Some(&cols),
        None,
    )
    .await
    .map_err(|e| ProbeFailure::Link(format!("send mask probe: {e}")))?;
    match wait_token_ack(down, deadline, tag, Some(latch)).await {
        AckWait::Acked(_, MASK_ACK) => Ok(()),
        // A middle whose own wait below ran out: silent below, as a
        // restarted stage still loading its model is.
        AckWait::Acked(_, MASK_UNCONFIRMED) => Err(ProbeFailure::Unanswered(format!(
            "a later stage did not acknowledge the mask-support probe; {PROBE_LOADING_NOTE}"
        ))),
        AckWait::Acked(_, s) => Err(ProbeFailure::Unanswered(format!(
            "unknown acknowledgement status 0x{s:08x}"
        ))),
        AckWait::NoAck(reason) => Err(ProbeFailure::Unanswered(reason)),
        AckWait::TimedOut(_) => Err(ProbeFailure::Unanswered(format!(
            "the mask-support probe got no acknowledged answer within {deadline:?}; \
             {PROBE_LOADING_NOTE}"
        ))),
        AckWait::Closed(_) if idle => Err(ProbeFailure::ClosedAtProbe(
            "a later stage closed the link at the mask-support probe".into(),
        )),
        AckWait::LinkFailed(reason) | AckWait::Closed(reason) => Err(ProbeFailure::Link(reason)),
    }
}

/// A worker that read a mask-support probe (see [`is_mask_probe`]): the
/// last stage answers `TokenAck(-1, tag, MASK_ACK)` at once; a middle
/// passes the probe on unchanged and relays the answer within `budget`
/// (its share of rank 0's probe wait, [`mid_mask_budget`]). No layer runs
/// and no state changes: the caller hands it the frame as read, before any
/// KV, position or repeat cache is touched. The middle reads its link below
/// as rank 0 does: silence, an unacknowledged answer, or a close of a link
/// that was idle before the probe go up as [`MASK_UNCONFIRMED`] (an older
/// stage); any other failure of the link below as [`MASK_LINK_DOWN`].
#[allow(clippy::too_many_arguments)]
pub async fn answer_mask_probe(
    up: &Mutex<ActivationServer>,
    down: Option<&Mutex<ActivationClient>>,
    cols: &MaskCols,
    past_seq_len: u32,
    cfg: &SamplingConfig,
    hidden: &[f32],
    push_history: bool,
    budget: std::time::Duration,
    mid_late: &MaskLatch,
) -> Result<(), String> {
    let tag = cols.tag(0);
    let Some(down) = down else {
        return send_token_ack_upstream(up, -1, tag, MASK_ACK)
            .await
            .map_err(|e| format!("send_token_ack (probe): {e}"));
    };
    let idle = link_idle_now(down, Some(mid_late)).await;
    if let Err(e) = send_forward_step(
        down,
        FrameKind::Forward,
        past_seq_len,
        cfg,
        hidden,
        [1, 1, hidden.len() as u32],
        push_history,
        Some(cols),
        // The probe never touches the repeat caches.
        None,
    )
    .await
    {
        // The link below is down: say so (the caller then drops its links).
        mid_late.forget_below();
        let _ = send_token_ack_upstream(up, -1, tag, MASK_LINK_DOWN).await;
        return Err(format!("relay mask probe: {e}"));
    }
    let mut closed_at_probe = false;
    // Stages below that acknowledged a mask on this connection are not an
    // older build: their silence or a close is a link failure.
    let proven = mid_late.below_masks();
    let (token, status) = match wait_token_ack(down, budget, tag, Some(mid_late)).await {
        AckWait::Acked(token, status) => {
            if status == MASK_ACK {
                mid_late.note_below_masks();
            }
            (token, status)
        }
        AckWait::TimedOut(reason) if proven => {
            tracing::warn!(%reason, "the stages below acknowledged masks, then left a probe unanswered");
            (-1, MASK_LINK_DOWN)
        }
        AckWait::NoAck(reason) | AckWait::TimedOut(reason) => {
            tracing::warn!(%reason, "mask-support probe not acknowledged downstream");
            (-1, MASK_UNCONFIRMED)
        }
        AckWait::Closed(reason) if idle => {
            tracing::warn!(%reason, proven, "the stage below closed the link at the mask-support probe");
            closed_at_probe = true;
            (
                -1,
                if proven {
                    MASK_LINK_DOWN
                } else {
                    MASK_UNCONFIRMED
                },
            )
        }
        AckWait::LinkFailed(reason) | AckWait::Closed(reason) => {
            tracing::warn!(%reason, "the link below failed a mask-support probe");
            mid_late.forget_below();
            (-1, MASK_LINK_DOWN)
        }
    };
    send_owed_late_ack(up, mid_late)
        .await
        .map_err(|e| format!("relay late ack: {e}"))?;
    send_token_ack_upstream(up, token, tag, status)
        .await
        .map_err(|e| format!("relay probe answer: {e}"))?;
    if closed_at_probe {
        mid_late.forget_below();
        redial_after_probe_close(down).await;
    }
    Ok(())
}

/// How long a middle stage tries to re-dial the stage below after it closed
/// the link at a probe (an older build drops its links on the probe frame,
/// then takes a new connection).
const PROBE_CLOSE_REDIAL: std::time::Duration = std::time::Duration::from_secs(2);

/// A middle stage whose link below was closed at the mask-support probe:
/// dial it again now, so the next frame (a plain request) is not relayed
/// onto the closed socket. A failed dial leaves the link closed; the next
/// frame then fails and the worker re-links both sides.
async fn redial_after_probe_close(down: &Mutex<ActivationClient>) {
    let mut cli = down.lock().await;
    cli.close().await;
    match tokio::time::timeout(PROBE_CLOSE_REDIAL, cli.try_connect()).await {
        Ok(Ok(())) => tracing::info!("re-dialed the stage below after it closed at the probe"),
        Ok(Err(e)) => {
            tracing::warn!(error = %e, "re-dial after a close at the probe failed")
        }
        Err(_) => tracing::warn!("re-dial after a close at the probe timed out"),
    }
}

/// How a masked step's reply wait ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MaskedReply {
    /// Every later stage applied the mask; the token it sampled.
    Token(i64),
    /// The stages apply masks, but the last one could not serve this step
    /// (its mask columns did not fit, or nothing in the row was allowed).
    Refused,
    /// A reply without an ack, or a middle stage whose downstream did not
    /// acknowledge. The likely cause is a stage on an older build.
    Unconfirmed(String),
    /// No reply within the deadline: a stage on an older build that never
    /// answers, or, on a link whose stages proved they mask, a stalled one.
    TimedOut(String),
    /// The link failed before the reply: it closed, broke, or a later stage
    /// said its own link went down. An older build is the likely cause only
    /// on a link without evidence that every stage masks.
    LinkFailed(String),
    /// A stage got a repeat marker with no mask to repeat (the mask-miss
    /// token, acknowledged).
    MaskMiss,
}

enum AckWait {
    Acked(i64, u32),
    /// A reply without the acknowledgement.
    NoAck(String),
    /// No reply within the deadline (the socket is kept).
    TimedOut(String),
    /// The stream went out of step, or the receive failed, before a reply.
    LinkFailed(String),
    /// The downstream closed the link cleanly (an EOF where a reply would
    /// start) before a reply.
    Closed(String),
}

/// Added to an unanswered probe's error: a stage on this build that
/// restarted connects before it loads its model and reads nothing until the
/// load ends, so it is as silent as an older build. Never added to a close
/// at the probe, which only an older build does.
const PROBE_LOADING_NOTE: &str = cascadia_grammar::STAGE_LOADING_NOTE;

/// Why a mask-support probe got no acknowledged answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProbeFailure {
    /// Silence, or an answer without the acknowledgement: a later stage is
    /// likely on an older build.
    Unanswered(String),
    /// The link failed (out of step, an I/O error, a send error, or a close
    /// on a link already dead before the probe): says nothing about the
    /// stages' builds.
    Link(String),
    /// The downstream closed an idle, healthy link in answer to the probe: a
    /// later stage on an older build that drops its links on a frame it
    /// can't decode. Read like [`Self::Unanswered`]; the link is gone, so no
    /// late answer is owed.
    ClosedAtProbe(String),
}

impl std::fmt::Display for ProbeFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unanswered(r) | Self::Link(r) | Self::ClosedAtProbe(r) => f.write_str(r),
        }
    }
}

/// Wait for the `TokenAck` tagged `tag`, dropping stale acknowledged replies
/// on the way. The socket is kept on timeout (a stage on an older build
/// stays aligned and simply never answers; a slow new stage's late reply is
/// recognised and dropped by the next wait), and dropped only when the
/// stream is out of step (an unexpected frame).
async fn wait_token_ack(
    down: &Mutex<ActivationClient>,
    deadline: std::time::Duration,
    tag: u32,
    latch: Option<&MaskLatch>,
) -> AckWait {
    let waited = tokio::time::timeout(deadline, async {
        loop {
            match recv_kind_client_raw(down).await {
                Ok(Some(FrameKind::TokenAck)) => {
                    let (token, got, status) = recv_token_ack_body_client(down)
                        .await
                        .map_err(|e| (true, AckWait::LinkFailed(format!("recv_token_ack: {e}"))))?;
                    // A link-down answer tagged for an earlier step is
                    // stale; tag 0 is sent before a close and fails any wait.
                    if status == MASK_LINK_DOWN && (got == tag || got == LATE_ACK_TAG) {
                        return Err((
                            false,
                            AckWait::LinkFailed("a later stage's link failed".to_string()),
                        ));
                    }
                    if got != tag {
                        note_stale_ack(latch, status, &[token]);
                        continue;
                    }
                    return Ok((token, status));
                }
                Ok(Some(FrameKind::StreamTokensAck)) => {
                    let (_, status, stale_rows) = recv_stream_tokens_ack_body_client(down)
                        .await
                        .map_err(|e| {
                            (
                                true,
                                AckWait::LinkFailed(format!("recv_stream_tokens_ack: {e}")),
                            )
                        })?;
                    note_stale_ack(latch, status, &rows_tokens(&stale_rows));
                }
                Ok(Some(FrameKind::Token)) => {
                    recv_token_body_client(down)
                        .await
                        .map_err(|e| (true, AckWait::LinkFailed(format!("recv_token: {e}"))))?;
                    return Err((
                        false,
                        AckWait::NoAck("a reply without acknowledgement".to_string()),
                    ));
                }
                Ok(Some(other)) => {
                    return Err((
                        true,
                        AckWait::LinkFailed(format!("unexpected {other:?} reply")),
                    ))
                }
                Ok(None) => {
                    return Err((
                        false,
                        AckWait::Closed("downstream closed before the reply".to_string()),
                    ))
                }
                Err(e) => return Err((true, AckWait::LinkFailed(format!("recv_kind: {e}")))),
            }
        }
    })
    .await;
    match waited {
        Ok(Ok((token, status))) => AckWait::Acked(token, status),
        Ok(Err((out_of_step, wait))) => {
            if out_of_step {
                down.lock().await.close().await;
            }
            wait
        }
        Err(_) => AckWait::TimedOut(format!("no reply within {deadline:?}")),
    }
}

/// Rank 0: await the reply to a masked step tagged `tag`, bounded by
/// `deadline`, keeping the socket on timeout (see [`wait_token_ack`]).
pub async fn recv_token_reply_masked(
    down: &Mutex<ActivationClient>,
    deadline: std::time::Duration,
    tag: u32,
    latch: &MaskLatch,
) -> MaskedReply {
    match wait_token_ack(down, deadline, tag, Some(latch)).await {
        AckWait::Acked(token, MASK_ACK) if token >= 0 => MaskedReply::Token(token),
        AckWait::Acked(token, MASK_ACK) if token == i64::from(MASK_MISS_TOKEN) => {
            MaskedReply::MaskMiss
        }
        AckWait::Acked(_, MASK_ACK) => MaskedReply::Refused,
        AckWait::Acked(_, MASK_UNCONFIRMED) => {
            MaskedReply::Unconfirmed("a later stage did not acknowledge the mask".into())
        }
        AckWait::Acked(_, s) => {
            MaskedReply::Unconfirmed(format!("unknown acknowledgement status 0x{s:08x}"))
        }
        AckWait::NoAck(reason) => MaskedReply::Unconfirmed(reason),
        AckWait::TimedOut(reason) => MaskedReply::TimedOut(reason),
        AckWait::LinkFailed(reason) | AckWait::Closed(reason) => MaskedReply::LinkFailed(reason),
    }
}

/// A middle stage on a masked step: pass the downstream's acknowledged reply
/// up as it came, or `TokenAck(-1, tag, MASK_UNCONFIRMED)` when the
/// downstream did not acknowledge within `deadline` (socket kept, as on
/// rank 0). The answer upstream is always a `TokenAck`, so a late one is
/// recognised as stale there too. A mask-miss token goes up unchanged.
/// Anything but a token clears `link`, this stage's send state for the link
/// below.
pub async fn relay_masked_token_reply(
    up: &Mutex<ActivationServer>,
    down: &Mutex<ActivationClient>,
    deadline: std::time::Duration,
    tag: u32,
    late: &MaskLatch,
    link: Option<&MaskSendLink>,
) -> Result<(), String> {
    let proven = late.below_masks();
    let (token, status) = match wait_token_ack(down, deadline, tag, Some(late)).await {
        AckWait::Acked(token, status) => {
            if status == MASK_ACK {
                late.note_below_masks();
            }
            (token, status)
        }
        // Stages below that acknowledged a mask on this connection and then
        // stall (a hung device) are not an older build: a link failure,
        // which rank 0 with evidence reads as its own timeout would read.
        AckWait::TimedOut(reason) if proven => {
            tracing::warn!(%reason, "the stages below acknowledged masks, then left a masked step unanswered");
            (-1, MASK_LINK_DOWN)
        }
        // Silence below without that evidence, or a reply without the
        // acknowledgement: rank 0 reads it as a reply without the
        // acknowledgement, as on the stream path.
        AckWait::NoAck(reason) | AckWait::TimedOut(reason) => {
            tracing::warn!(%reason, "masked step not acknowledged downstream");
            (-1, MASK_UNCONFIRMED)
        }
        // Rank 0 reads it as a link failure, as it would its own.
        AckWait::LinkFailed(reason) | AckWait::Closed(reason) => {
            tracing::warn!(%reason, "the link below failed a masked step");
            late.forget_below();
            (-1, MASK_LINK_DOWN)
        }
    };
    if token < 0 || status != MASK_ACK {
        if let Some(l) = link {
            l.clear();
        }
    }
    send_owed_late_ack(up, late)
        .await
        .map_err(|e| format!("relay late ack: {e}"))?;
    send_token_ack_upstream(up, token, tag, status)
        .await
        .map_err(|e| format!("relay token ack: {e}"))
}

/// The masked-step budget of the stage at `rank` of `total`, given rank 0's
/// budget `head` for that step: `head · (total − rank) / total`. Each stage
/// waits less than the one upstream of it (by `head / total`), so a middle
/// stage whose downstream never answers sends its unconfirmed reply before
/// any stage above it gives up.
pub fn mid_mask_budget(head: std::time::Duration, rank: u32, total: u32) -> std::time::Duration {
    let total = total.max(1);
    head * total.saturating_sub(rank) / total
}

/// A middle stage's unbounded wait for the `Token` owed to an unmasked frame
/// it relayed, dropping any late acknowledged reply first.
///
/// A dropped acknowledged reply is noted in `late` (see
/// [`send_owed_late_ack`]).
pub async fn recv_token_relay(
    down: &Mutex<ActivationClient>,
    late: Option<&MaskLatch>,
) -> Result<i64, String> {
    loop {
        match recv_kind_client_raw(down).await {
            Ok(Some(FrameKind::Token)) => {
                return recv_token_body_client(down)
                    .await
                    .map_err(|e| format!("recv_token: {e}"))
            }
            Ok(Some(FrameKind::TokenAck)) => {
                let (stale_token, _, status) = recv_token_ack_body_client(down)
                    .await
                    .map_err(|e| format!("recv_token_ack: {e}"))?;
                note_stale_ack(late, status, &[stale_token]);
            }
            Ok(Some(other)) => return Err(format!("mid rank expected Token, got {other:?}")),
            Ok(None) => return Err("downstream closed before Token".into()),
            Err(e) => return Err(format!("recv_kind: {e}")),
        }
    }
}

/// One reply to a stream frame: plain (`ack: None`) or acknowledged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamReply {
    pub batch_id: u32,
    pub tokens: Vec<(u32, i64)>,
    pub ack: Option<u32>,
}

/// Await the reply to the stream frame `expect`, bounded by `deadline`
/// (dropping the connection on timeout, as [`recv_stream_tokens_reply`]
/// does: the frames of other groups share the reply order). Acknowledged
/// replies for other frames are stale and dropped; a plain reply is returned
/// whatever its batch id, for the caller's mismatch check.
pub async fn recv_stream_reply(
    down: &Mutex<ActivationClient>,
    deadline: std::time::Duration,
    expect: u32,
    latch: Option<&MaskLatch>,
) -> Result<StreamReply, String> {
    match tokio::time::timeout(deadline, async {
        loop {
            match recv_kind_client_raw(down).await {
                Ok(Some(FrameKind::StreamTokens)) => {
                    let (batch_id, tokens) = recv_stream_tokens_body_client(down)
                        .await
                        .map_err(|e| format!("recv_stream_tokens: {e}"))?;
                    return Ok(StreamReply {
                        batch_id,
                        tokens,
                        ack: None,
                    });
                }
                Ok(Some(FrameKind::StreamTokensAck)) => {
                    let (batch_id, status, tokens) = recv_stream_tokens_ack_body_client(down)
                        .await
                        .map_err(|e| format!("recv_stream_tokens_ack: {e}"))?;
                    if batch_id != expect {
                        note_stale_ack(latch, status, &rows_tokens(&tokens));
                        continue;
                    }
                    return Ok(StreamReply {
                        batch_id,
                        tokens,
                        ack: Some(status),
                    });
                }
                Ok(Some(FrameKind::TokenAck)) => {
                    let (stale_token, _, status) = recv_token_ack_body_client(down)
                        .await
                        .map_err(|e| format!("recv_token_ack: {e}"))?;
                    note_stale_ack(latch, status, &[stale_token]);
                }
                Ok(Some(other)) => {
                    return Err(format!("expected StreamTokens reply, got {other:?}"))
                }
                Ok(None) => return Err("downstream closed before StreamTokens".into()),
                Err(e) => return Err(format!("recv_kind: {e}")),
            }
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

#[cfg(test)]
mod mask_wire_tests {
    use super::*;
    use std::time::Duration;

    async fn pair() -> (Arc<Mutex<ActivationServer>>, Arc<Mutex<ActivationClient>>) {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let server = Arc::new(Mutex::new(server));
        let s = server.clone();
        let accept = tokio::spawn(async move { s.lock().await.accept().await.unwrap() });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client
            .connect_with_timeout(Duration::from_secs(5))
            .await
            .unwrap();
        accept.await.unwrap();
        (server, Arc::new(Mutex::new(client)))
    }

    /// Every byte the client sent since the last call (reads until 200 ms
    /// pass without one).
    async fn raw_bytes(srv: &Mutex<ActivationServer>) -> Vec<u8> {
        let mut out = Vec::new();
        loop {
            let read = tokio::time::timeout(Duration::from_millis(200), async {
                srv.lock().await.recv_raw(1).await
            })
            .await;
            match read {
                Ok(Ok(b)) => out.extend(b),
                _ => return out,
            }
        }
    }

    fn cfg() -> SamplingConfig {
        SamplingConfig {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 5,
            seed: Some(11),
            ..SamplingConfig::default()
        }
    }

    fn rows_hidden(rows: usize, h: usize) -> Vec<f32> {
        (0..rows * h).map(|i| i as f32 * 0.25 - 1.0).collect()
    }

    fn one_mask(rows: usize, tag: u32) -> MaskCols {
        let mut c = MaskCols::new(rows, 2);
        c.set(rows - 1, tag, &[0b1010, 1 << 31]);
        c
    }

    #[test]
    fn ack_kinds_are_new_codes() {
        for (k, code) in [
            (FrameKind::TokenAck, 0x53_4D_45_22u32),
            (FrameKind::StreamTokensAck, 0x53_4D_45_65),
        ] {
            assert_eq!(k as u32, code);
            assert_eq!(FrameKind::from_code(code), Some(k));
        }
        assert_eq!(token_ack_bytes(-1, 7, MASK_ACK).len(), 20);
    }

    #[tokio::test]
    async fn unmasked_forward_bytes_are_the_original_encoders() {
        let (srv, cli) = pair().await;
        let h = rows_hidden(1, 3);
        send_forward(&cli, 9, &cfg(), &h, [1, 1, 3], true)
            .await
            .unwrap();
        let old = raw_bytes(&srv).await;
        send_forward_step(
            &cli,
            FrameKind::Forward,
            9,
            &cfg(),
            &h,
            [1, 1, 3],
            true,
            None,
            None,
        )
        .await
        .unwrap();
        assert_eq!(raw_bytes(&srv).await, old);
        // Pinned layout: kind, past_seq_len, sampling, push byte, then the
        // F32 tensor frame (len, dtype 0, shape, little-endian payload).
        let mut want = Vec::new();
        want.extend((FrameKind::Forward as u32).to_be_bytes());
        want.extend(9u32.to_be_bytes());
        let mut sb = [0u8; SAMPLING_WIRE_BYTES];
        encode_sampling(&cfg(), &mut sb);
        want.extend(sb);
        want.push(1);
        want.extend(12u32.to_be_bytes());
        want.extend(0u32.to_be_bytes());
        for d in [1u32, 1, 3] {
            want.extend(d.to_be_bytes());
        }
        for v in &h {
            want.extend(v.to_le_bytes());
        }
        assert_eq!(old, want);
    }

    #[tokio::test]
    async fn unmasked_batch_and_stream_bytes_are_the_original_encoders() {
        let (srv, cli) = pair().await;
        let h = rows_hidden(3, 2);
        let c = cfg();
        send_forward_batch_prefill(&cli, 4, 3, &c, &h, [1, 3, 2])
            .await
            .unwrap();
        let old = raw_bytes(&srv).await;
        send_forward_batch_step(
            FrameKind::ForwardBatchPrefill,
            &cli,
            4,
            3,
            &c,
            &h,
            [1, 3, 2],
            None,
        )
        .await
        .unwrap();
        assert_eq!(raw_bytes(&srv).await, old, "ForwardBatchPrefill");

        send_stream_open(&cli, 5, 1, &c, &h, 3, 2).await.unwrap();
        let old = raw_bytes(&srv).await;
        send_stream_open_step(&cli, 5, 1, &c, &h, 3, 2, None, None)
            .await
            .unwrap();
        assert_eq!(raw_bytes(&srv).await, old, "StreamOpen");

        send_stream_feed(&cli, 6, 1, STREAM_FEED_FINAL, &c, &h, 3, 2)
            .await
            .unwrap();
        let old = raw_bytes(&srv).await;
        send_stream_feed_step(&cli, 6, 1, STREAM_FEED_FINAL, &c, &h, 3, 2, None, None)
            .await
            .unwrap();
        assert_eq!(raw_bytes(&srv).await, old, "StreamFeed");

        let rows = [(0u32, 7u32), (2, 9), (1, 4)];
        send_stream_decode(&cli, 8, &rows, &h, 2).await.unwrap();
        let old = raw_bytes(&srv).await;
        send_stream_decode_step(&cli, 8, &rows, &h, 2, None, None)
            .await
            .unwrap();
        assert_eq!(raw_bytes(&srv).await, old, "StreamDecode");
    }

    #[tokio::test]
    async fn masked_forward_round_trips_hidden_and_mask() {
        let (srv, cli) = pair().await;
        let h = rows_hidden(1, 4);
        let cols = one_mask(1, 42);
        send_forward_step(
            &cli,
            FrameKind::Forward,
            3,
            &cfg(),
            &h,
            [1, 1, 4],
            true,
            Some(&cols),
            None,
        )
        .await
        .unwrap();
        assert_eq!(
            recv_kind_server(&srv).await.unwrap(),
            Some(FrameKind::Forward)
        );
        let (psl, sampling, push, step) = recv_forward_step_body_server(&srv).await.unwrap();
        assert_eq!((psl, push, sampling.top_k), (3, true, 5));
        assert!(step.is_masked());
        let (hidden, shape, got) = step.split(4).unwrap();
        assert_eq!(hidden, h);
        assert_eq!(shape, [1, 1, 4]);
        let got = got.unwrap();
        assert_eq!(got, cols);
        assert_eq!(got.tag(0), 42);
        assert_eq!(got.words(0), Some(&[0b1010, 1 << 31][..]));

        // The last stage applies it: the favoured token 0 is not allowed,
        // so the pick is the best allowed one (3 over 1 and 63).
        let mut logits = vec![0.0f32; 64];
        logits[0] = 9.0;
        logits[3] = 5.0;
        logits[1] = 4.0;
        logits[63] = 1.0;
        let mut rng = 1;
        let greedy = SamplingConfig::default();
        let words = got.words(0).unwrap();
        let t = crate::sampling::sample_with_words(&logits, &[], &greedy, &mut rng, words);
        assert_eq!(t.unwrap(), 3);
        // A row the mask leaves empty is an error, not an unmasked pick.
        assert!(
            crate::sampling::sample_with_words(&logits[..1], &[], &greedy, &mut rng, words)
                .is_err()
        );
    }

    #[tokio::test]
    async fn masked_batch_and_stream_frames_round_trip() {
        let (srv, cli) = pair().await;
        let h = rows_hidden(3, 2);
        let cols = one_mask(3, 5);
        send_forward_batch_step(
            FrameKind::ForwardBatchPrefill,
            &cli,
            0,
            3,
            &cfg(),
            &h,
            [1, 3, 2],
            Some(&cols),
        )
        .await
        .unwrap();
        recv_kind_server(&srv).await.unwrap();
        let (_, n, _, step) = recv_forward_batch_step_body_server(&srv).await.unwrap();
        assert_eq!(n, 3);
        let (hidden, shape, got) = step.split(2).unwrap();
        assert_eq!(
            (hidden, shape, got),
            (h.clone(), [1, 3, 2], Some(cols.clone()))
        );
        let got = cols.clone();
        assert_eq!((got.tag(0), got.tag(1), got.tag(2)), (0, 0, 5));
        assert_eq!(got.words(0), None);

        let mut dec = MaskCols::new(2, 2);
        dec.set(0, 9, &[1, 2]);
        let rows = [(1u32, 4u32), (0, 6)];
        send_stream_decode_step(&cli, 3, &rows, &h[..4], 2, Some(&dec), None)
            .await
            .unwrap();
        recv_kind_server(&srv).await.unwrap();
        let (bid, got_rows, step) = recv_stream_decode_step_body_server(&srv).await.unwrap();
        assert_eq!((bid, got_rows), (3, rows.to_vec()));
        let (hidden, _, got) = step.split(2).unwrap();
        assert_eq!(hidden, h[..4].to_vec());
        let got = got.unwrap();
        assert_eq!((got.tag(0), got.tag(1)), (9, 0));
    }

    /// A frame carries mask words only for its masked rows: a prompt
    /// window whose last row is masked costs one column per row plus that
    /// row's words, not the words on every row.
    #[test]
    fn a_masked_frame_carries_words_only_for_its_masked_rows() {
        let (rows, h, words) = (256usize, 8usize, 100usize);
        let hidden = rows_hidden(rows, h);
        let mut cols = MaskCols::new(rows, words);
        cols.set(rows - 1, 7, &vec![u32::MAX; words]);
        let t = masked_tensor(&hidden, [1, rows as u32, h as u32], &cols).unwrap();
        assert_eq!(t.dtype, DType::I32);
        assert_eq!(t.shape, [1, rows as u32, h as u32 + 1]);
        assert_eq!(t.data.len(), rows * (h + 1) * 4);
        // Pinned layout: the hidden bits, `[W, n, row, tag, words…]`, zeros.
        let le: Vec<u32> = t
            .data
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let hb: Vec<u32> = hidden.iter().map(|v| v.to_bits()).collect();
        assert_eq!(le[..rows * h], hb[..]);
        let sec = &le[rows * h..];
        assert_eq!(sec[..4], [words as u32, 1, rows as u32 - 1, 7]);
        assert!(sec[4..4 + words].iter().all(|&w| w == u32::MAX));
        assert!(sec[4 + words..].iter().all(|&w| w == 0));
        let (got_h, shape, got) = StepTensor::Masked(t).split(h).unwrap();
        assert_eq!((got_h, shape), (hidden, [1, rows as u32, h as u32]));
        let got = got.unwrap();
        assert_eq!(got, cols);
        assert_eq!(got.tag(rows - 1), 7);
        assert_eq!(got.words(rows - 1).map(<[u32]>::len), Some(words));
        assert_eq!((got.tag(0), got.words(0)), (0, None));
        assert!(got.any());

        // Two of three stream rows masked: two rows of words.
        let mut cols = MaskCols::new(3, 4);
        cols.set(2, 9, &[1, 2, 3, 4]);
        cols.set(0, 8, &[5, 6, 7, 8]);
        let t = masked_tensor(&rows_hidden(3, 2), [1, 3, 2], &cols).unwrap();
        let trailer: usize = 2 + 2 * (2 + 4);
        assert_eq!(t.shape[2] as usize, 2 + trailer.div_ceil(3));
        let (_, _, got) = StepTensor::Masked(t).split(2).unwrap();
        let got = got.unwrap();
        assert_eq!(got, cols);
        assert_eq!((got.tag(0), got.tag(1), got.tag(2)), (8, 0, 9));
        assert_eq!(got.words(0), Some(&[5, 6, 7, 8][..]));
        assert_eq!(got.words(2), Some(&[1, 2, 3, 4][..]));
    }

    /// A masked tensor whose mask section names a row out of range or runs
    /// past the tensor is refused, not read out of bounds.
    #[test]
    fn a_malformed_mask_section_is_refused_by_split() {
        let tensor = |words: &[u32]| {
            let mut data = Vec::new();
            for v in [1.0f32, 2.0] {
                data.extend(v.to_le_bytes());
            }
            for w in words {
                data.extend(w.to_le_bytes());
            }
            let total = data.len() / 4;
            assert_eq!(total % 2, 0);
            StepTensor::Masked(Tensor::new(DType::I32, [1, 2, total as u32 / 2], data))
        };
        // h = 1, two rows: words per row 0, one masked row.
        assert!(tensor(&[0, 1, 1, 5]).split(1).is_ok());
        // Row 2 of 2.
        assert!(tensor(&[0, 1, 2, 5]).split(1).is_err());
        // Tag 0 on a listed row.
        assert!(tensor(&[0, 1, 1, 0]).split(1).is_err());
        // More rows listed than the section holds.
        assert!(tensor(&[0, 3, 1, 5]).split(1).is_err());
        // A word count past the tensor (u32::MAX itself is the repeat
        // marker, read before any word count).
        assert!(tensor(&[u32::MAX - 1, 1, 1, 5]).split(1).is_err());
        let (_, _, marker) = tensor(&[u32::MAX, 1, 1, 5]).split(1).unwrap();
        assert!(marker.unwrap().is_repeat());
        // The same row twice.
        assert!(tensor(&[0, 2, 1, 5, 1, 6, 0, 0]).split(1).is_err());
    }

    #[test]
    fn a_masked_frame_narrower_than_the_hidden_is_refused_by_split() {
        let t = masked_tensor(&[1.0, 2.0], [1, 1, 2], &MaskCols::new(1, 0)).unwrap();
        assert!(StepTensor::Masked(t).split(4).is_err());
        let cols = MaskCols::new(1, 0);
        assert_eq!(cols.words(0), None);
    }

    /// An older stage's body decoders (the original functions, unchanged)
    /// read the whole masked frame, fail on its dtype, and leave the stream
    /// aligned: the next plain frame decodes.
    #[tokio::test]
    async fn old_decoders_consume_a_masked_frame_and_stay_aligned() {
        let (srv, cli) = pair().await;
        let c = cfg();
        let h1 = rows_hidden(1, 4);
        let h3 = rows_hidden(3, 4);
        let next_plain_forward = |s: Arc<Mutex<ActivationServer>>| async move {
            assert_eq!(
                recv_kind_server(&s).await.unwrap(),
                Some(FrameKind::Forward)
            );
            let (psl, _, _, h, shape) = recv_forward_body_server(&s).await.unwrap();
            assert_eq!((psl, shape), (77, [1, 1, 4]));
            h
        };

        // Forward.
        send_forward_step(
            &cli,
            FrameKind::Forward,
            1,
            &c,
            &h1,
            [1, 1, 4],
            true,
            Some(&one_mask(1, 1)),
            None,
        )
        .await
        .unwrap();
        send_forward(&cli, 77, &c, &h1, [1, 1, 4], true)
            .await
            .unwrap();
        recv_kind_server(&srv).await.unwrap();
        let e = recv_forward_body_server(&srv).await.unwrap_err();
        assert!(e.to_string().contains("expected F32 hidden tensor"), "{e}");
        assert_eq!(next_plain_forward(srv.clone()).await, h1);

        // ForwardBatchPrefill.
        send_forward_batch_step(
            FrameKind::ForwardBatchPrefill,
            &cli,
            0,
            3,
            &c,
            &h3,
            [1, 3, 4],
            Some(&one_mask(3, 2)),
        )
        .await
        .unwrap();
        send_forward(&cli, 77, &c, &h1, [1, 1, 4], true)
            .await
            .unwrap();
        recv_kind_server(&srv).await.unwrap();
        assert!(recv_forward_batch_body_server(&srv).await.is_err());
        assert_eq!(next_plain_forward(srv.clone()).await, h1);

        // StreamOpen.
        send_stream_open_step(&cli, 1, 0, &c, &h3, 3, 4, Some(&one_mask(3, 3)), None)
            .await
            .unwrap();
        send_forward(&cli, 77, &c, &h1, [1, 1, 4], true)
            .await
            .unwrap();
        recv_kind_server(&srv).await.unwrap();
        assert!(recv_stream_open_body_server(&srv).await.is_err());
        assert_eq!(next_plain_forward(srv.clone()).await, h1);

        // StreamFeed.
        send_stream_feed_step(
            &cli,
            2,
            0,
            STREAM_FEED_FINAL,
            &c,
            &h3,
            3,
            4,
            Some(&one_mask(3, 4)),
            None,
        )
        .await
        .unwrap();
        send_forward(&cli, 77, &c, &h1, [1, 1, 4], true)
            .await
            .unwrap();
        recv_kind_server(&srv).await.unwrap();
        assert!(recv_stream_feed_body_server(&srv).await.is_err());
        assert_eq!(next_plain_forward(srv.clone()).await, h1);

        // StreamDecode.
        send_stream_decode_step(&cli, 3, &[(0, 5)], &h1, 4, Some(&one_mask(1, 5)), None)
            .await
            .unwrap();
        send_forward(&cli, 77, &c, &h1, [1, 1, 4], true)
            .await
            .unwrap();
        recv_kind_server(&srv).await.unwrap();
        assert!(recv_stream_decode_body_server(&srv).await.is_err());
        assert_eq!(next_plain_forward(srv.clone()).await, h1);
    }

    const SHORT: Duration = Duration::from_millis(300);

    #[tokio::test]
    async fn masked_wait_takes_only_an_acknowledged_reply() {
        let (srv, cli) = pair().await;
        let latch = MaskLatch::default();
        // Acknowledged token.
        send_token_ack_upstream(&srv, 5, 3, MASK_ACK).await.unwrap();
        assert_eq!(
            recv_token_reply_masked(&cli, SHORT, 3, &latch).await,
            MaskedReply::Token(5)
        );
        // Acknowledged NACK: the stages mask, this step failed.
        send_token_ack_upstream(&srv, -1, 4, MASK_ACK)
            .await
            .unwrap();
        assert_eq!(
            recv_token_reply_masked(&cli, SHORT, 4, &latch).await,
            MaskedReply::Refused
        );
        // A plain reply (no acknowledgement) is not accepted.
        send_token_upstream(&srv, 6).await.unwrap();
        assert!(matches!(
            recv_token_reply_masked(&cli, SHORT, 5, &latch).await,
            MaskedReply::Unconfirmed(r) if r.contains("without acknowledgement")
        ));
        // A plain NACK neither.
        send_token_upstream(&srv, -1).await.unwrap();
        assert!(matches!(
            recv_token_reply_masked(&cli, SHORT, 6, &latch).await,
            MaskedReply::Unconfirmed(_)
        ));
        // A middle stage whose downstream did not acknowledge.
        send_token_ack_upstream(&srv, -1, 7, MASK_UNCONFIRMED)
            .await
            .unwrap();
        assert!(matches!(
            recv_token_reply_masked(&cli, SHORT, 7, &latch).await,
            MaskedReply::Unconfirmed(_)
        ));
        // A stale acknowledged reply is dropped, and clears the latch.
        latch.set();
        send_token_ack_upstream(&srv, 1, 99, MASK_ACK)
            .await
            .unwrap();
        send_token_ack_upstream(&srv, 2, 8, MASK_ACK).await.unwrap();
        assert_eq!(
            recv_token_reply_masked(&cli, SHORT, 8, &latch).await,
            MaskedReply::Token(2)
        );
        assert!(!latch.is_set());
    }

    /// A link-down answer counts for the step it answers (its tag) or for
    /// no step in particular (tag 0, sent before a close); one tagged for an
    /// earlier step is stale and dropped like any stale reply.
    #[tokio::test]
    async fn only_a_current_or_untagged_link_down_answer_fails_the_step() {
        let (srv, cli) = pair().await;
        let latch = MaskLatch::default();
        send_token_ack_upstream(&srv, -1, 9, MASK_LINK_DOWN)
            .await
            .unwrap();
        send_token_ack_upstream(&srv, 5, 10, MASK_ACK)
            .await
            .unwrap();
        assert_eq!(
            recv_token_reply_masked(&cli, SHORT, 10, &latch).await,
            MaskedReply::Token(5)
        );
        send_token_ack_upstream(&srv, -1, 11, MASK_LINK_DOWN)
            .await
            .unwrap();
        let r = recv_token_reply_masked(&cli, SHORT, 11, &latch).await;
        assert!(matches!(r, MaskedReply::LinkFailed(_)), "{r:?}");
        send_token_ack_upstream(&srv, -1, LATE_ACK_TAG, MASK_LINK_DOWN)
            .await
            .unwrap();
        let r = recv_token_reply_masked(&cli, SHORT, 12, &latch).await;
        assert!(matches!(r, MaskedReply::LinkFailed(_)), "{r:?}");
    }

    #[tokio::test]
    async fn masked_timeout_keeps_the_socket_and_the_late_ack_is_dropped() {
        let (srv, cli) = pair().await;
        let latch = MaskLatch::default();
        let r = recv_token_reply_masked(&cli, SHORT, 11, &latch).await;
        assert!(
            matches!(r, MaskedReply::TimedOut(ref m) if m.starts_with("no reply within")),
            "{r:?}"
        );
        latch.set();
        // The slow stage's reply lands late, then the next (plain) request's.
        send_token_ack_upstream(&srv, 3, 11, MASK_ACK)
            .await
            .unwrap();
        send_forward(&cli, 0, &cfg(), &[0.0; 4], [1, 1, 4], true)
            .await
            .expect("socket still open after the masked timeout");
        send_token_upstream(&srv, 21).await.unwrap();
        assert_eq!(
            recv_token_reply_with(&cli, SHORT, Some(&latch)).await,
            Ok(21)
        );
        assert!(
            !latch.is_set(),
            "an acknowledged late reply clears the latch"
        );
        // The server side still reads the plain request in order.
        assert_eq!(
            recv_kind_server(&srv).await.unwrap(),
            Some(FrameKind::Forward)
        );
    }

    #[tokio::test]
    async fn unmasked_waits_drop_late_acks() {
        let (srv, cli) = pair().await;
        send_stream_tokens_ack_upstream(&srv, 4, MASK_ACK, &[(0, 1)])
            .await
            .unwrap();
        send_token_ack_upstream(&srv, 3, 1, MASK_UNCONFIRMED)
            .await
            .unwrap();
        send_token_upstream(&srv, 8).await.unwrap();
        assert_eq!(recv_token_reply(&cli, SHORT).await, Ok(8));
        send_token_ack_upstream(&srv, 3, 1, MASK_ACK).await.unwrap();
        send_token_upstream(&srv, 9).await.unwrap();
        assert_eq!(recv_token_relay(&cli, None).await, Ok(9));
        // Stream waits: a stale ack is dropped, the expected one returned.
        send_stream_tokens_ack_upstream(&srv, 1, MASK_ACK, &[(0, 1)])
            .await
            .unwrap();
        send_stream_tokens_ack_upstream(&srv, 2, MASK_ACK, &[(0, 5), (1, 6)])
            .await
            .unwrap();
        send_stream_tokens_upstream(&srv, 3, &[(1, 7)])
            .await
            .unwrap();
        let r = recv_stream_reply(&cli, SHORT, 2, None).await.unwrap();
        assert_eq!(
            r,
            StreamReply {
                batch_id: 2,
                tokens: vec![(0, 5), (1, 6)],
                ack: Some(MASK_ACK)
            }
        );
        let r = recv_stream_reply(&cli, SHORT, 3, None).await.unwrap();
        assert_eq!((r.batch_id, r.ack), (3, None));
    }

    #[tokio::test]
    async fn a_middle_stage_passes_up_an_ack_only_when_downstream_acked() {
        // head --cli_up/srv_up-- mid --cli_dn/srv_dn-- tail
        let (srv_up, cli_up) = pair().await;
        let (srv_dn, cli_dn) = pair().await;
        // Downstream acknowledged: relayed as it came.
        send_token_ack_upstream(&srv_dn, 12, 5, MASK_ACK)
            .await
            .unwrap();
        relay_masked_token_reply(&srv_up, &cli_dn, SHORT, 5, &MaskLatch::default(), None)
            .await
            .unwrap();
        recv_kind_client_raw(&cli_up).await.unwrap();
        assert_eq!(
            recv_token_ack_body_client(&cli_up).await.unwrap(),
            (12, 5, MASK_ACK)
        );
        // Downstream silent (an older tail): unconfirmed, socket kept.
        relay_masked_token_reply(&srv_up, &cli_dn, SHORT, 6, &MaskLatch::default(), None)
            .await
            .unwrap();
        recv_kind_client_raw(&cli_up).await.unwrap();
        assert_eq!(
            recv_token_ack_body_client(&cli_up).await.unwrap(),
            (-1, 6, MASK_UNCONFIRMED)
        );
        // Downstream replied plain: unconfirmed.
        send_token_upstream(&srv_dn, 4).await.unwrap();
        relay_masked_token_reply(&srv_up, &cli_dn, SHORT, 7, &MaskLatch::default(), None)
            .await
            .unwrap();
        recv_kind_client_raw(&cli_up).await.unwrap();
        assert_eq!(
            recv_token_ack_body_client(&cli_up).await.unwrap(),
            (-1, 7, MASK_UNCONFIRMED)
        );
        // The link below closed: a link failure, which rank 0 reads as
        // its own (no latch on a link with evidence).
        srv_dn.lock().await.disconnect().await;
        relay_masked_token_reply(&srv_up, &cli_dn, SHORT, 8, &MaskLatch::default(), None)
            .await
            .unwrap();
        recv_kind_client_raw(&cli_up).await.unwrap();
        assert_eq!(
            recv_token_ack_body_client(&cli_up).await.unwrap(),
            (-1, 8, MASK_LINK_DOWN)
        );
    }

    /// A middle's evidence that the stages below mask lasts one connection
    /// below. Without it, silence on a masked step answers unconfirmed (an
    /// older stage); after an acknowledged step, silence answers link-down
    /// (a stall); a closed link answers link-down and forgets the evidence,
    /// so on the next connection silence answers unconfirmed again.
    #[tokio::test]
    async fn a_middles_evidence_below_lasts_one_connection() {
        let (srv_up, cli_up) = pair().await;
        let (srv_dn, cli_dn) = pair().await;
        let mid = MaskLatch::default();
        let relayed = |tag: u32| {
            let (srv_up, cli_up, cli_dn, mid) = (&srv_up, &cli_up, &cli_dn, &mid);
            async move {
                relay_masked_token_reply(srv_up, cli_dn, SHORT, tag, mid, None)
                    .await
                    .unwrap();
                recv_kind_client_raw(cli_up).await.unwrap();
                recv_token_ack_body_client(cli_up).await.unwrap()
            }
        };
        assert_eq!(relayed(1).await, (-1, 1, MASK_UNCONFIRMED));
        send_token_ack_upstream(&srv_dn, 5, 2, MASK_ACK)
            .await
            .unwrap();
        assert_eq!(relayed(2).await, (5, 2, MASK_ACK));
        assert!(mid.below_masks());
        assert_eq!(relayed(3).await, (-1, 3, MASK_LINK_DOWN));
        assert!(mid.below_masks(), "a stall keeps the connection");
        srv_dn.lock().await.disconnect().await;
        assert_eq!(relayed(4).await, (-1, 4, MASK_LINK_DOWN));
        assert!(!mid.below_masks());
        // A new connection below: nothing acknowledged on it yet.
        let s = srv_dn.clone();
        let accept = tokio::spawn(async move { s.lock().await.accept().await.unwrap() });
        cli_dn.lock().await.close().await;
        cli_dn.lock().await.try_connect().await.unwrap();
        accept.await.unwrap();
        assert_eq!(relayed(5).await, (-1, 5, MASK_UNCONFIRMED));
    }

    /// A masked step's reply that lands late must not shift any later
    /// read: a control exchange in between (KV restore and capture acks)
    /// still reads its own reply, and the next plain step its own token.
    #[tokio::test]
    async fn a_late_ack_before_a_control_exchange_does_not_shift_later_reads() {
        let (srv, cli) = pair().await;
        send_token_ack_upstream(&srv, 3, 1, MASK_ACK).await.unwrap();
        send_restore_ack_upstream(&srv, 9, 1).await.unwrap();
        assert_eq!(recv_restore_verdict(&cli, None).await, Ok(true));
        send_stream_tokens_ack_upstream(&srv, 2, MASK_ACK, &[(0, 4)])
            .await
            .unwrap();
        send_token_ack_upstream(&srv, 5, 2, MASK_UNCONFIRMED)
            .await
            .unwrap();
        send_capture_ack_upstream(&srv, 77).await.unwrap();
        assert_eq!(
            recv_kind_client(&cli).await.unwrap(),
            Some(FrameKind::CaptureAck)
        );
        assert_eq!(recv_capture_ack_body_client(&cli).await.unwrap(), 77);
        send_token_ack_upstream(&srv, 6, 3, MASK_ACK).await.unwrap();
        send_token_batch_upstream(&srv, &[10, 11]).await.unwrap();
        assert_eq!(
            recv_kind_client(&cli).await.unwrap(),
            Some(FrameKind::TokenBatch)
        );
        assert_eq!(
            recv_token_batch_body_client(&cli).await.unwrap(),
            vec![10, 11]
        );
        send_token_upstream(&srv, 42).await.unwrap();
        assert_eq!(recv_token_reply(&cli, SHORT).await, Ok(42));
    }

    /// A late acknowledged reply read in front of a control exchange (a KV
    /// restore verdict, a capture ack) is noted like one read by a token
    /// wait: rank 0's latch clears, and a middle owes it upstream.
    #[tokio::test]
    async fn a_late_ack_before_a_control_reply_clears_the_latch_and_is_owed() {
        let (srv, cli) = pair().await;
        let latch = MaskLatch::default();
        latch.set();
        send_token_ack_upstream(&srv, 3, 1, MASK_ACK).await.unwrap();
        send_restore_ack_upstream(&srv, 9, 1).await.unwrap();
        assert_eq!(recv_restore_verdict(&cli, Some(&latch)).await, Ok(true));
        assert!(!latch.is_set(), "rank 0: latch cleared");
        assert!(latch.take_owed(), "a middle: owed upstream");

        latch.set();
        send_stream_tokens_ack_upstream(&srv, 2, MASK_ACK, &[(0, 4)])
            .await
            .unwrap();
        send_capture_ack_upstream(&srv, 77).await.unwrap();
        assert_eq!(
            recv_kind_client_noting(&cli, Some(&latch)).await.unwrap(),
            Some(FrameKind::CaptureAck)
        );
        assert_eq!(recv_capture_ack_body_client(&cli).await.unwrap(), 77);
        assert!(!latch.is_set());
        assert!(latch.take_owed());

        // An unconfirmed late reply proves nothing.
        latch.set();
        send_token_ack_upstream(&srv, -1, 4, MASK_UNCONFIRMED)
            .await
            .unwrap();
        send_restore_ack_upstream(&srv, 9, 0).await.unwrap();
        assert_eq!(recv_restore_verdict(&cli, Some(&latch)).await, Ok(false));
        assert!(latch.is_set());
        assert!(!latch.take_owed());
    }

    /// A middle that drops a slow tail's late acknowledged reply passes it on
    /// with its next reply, so rank 0's latch clears.
    #[tokio::test]
    async fn a_middle_passes_a_dropped_late_ack_up_with_its_next_reply() {
        let (srv_up, cli_up) = pair().await;
        let (srv_dn, cli_dn) = pair().await;
        let late = MaskLatch::default();
        send_token_ack_upstream(&srv_dn, 3, 9, MASK_ACK)
            .await
            .unwrap();
        send_token_upstream(&srv_dn, 5).await.unwrap();
        assert_eq!(recv_token_relay(&cli_dn, Some(&late)).await, Ok(5));
        send_owed_late_ack(&srv_up, &late).await.unwrap();
        send_token_upstream(&srv_up, 5).await.unwrap();
        let head = MaskLatch::default();
        head.set();
        assert_eq!(
            recv_token_reply_with(&cli_up, SHORT, Some(&head)).await,
            Ok(5)
        );
        assert!(!head.is_set(), "the late ack cleared rank 0's latch");
        // Owed once only.
        assert!(!late.take_owed());
        // The masked relay carries it too.
        send_token_ack_upstream(&srv_dn, 1, 2, MASK_ACK)
            .await
            .unwrap();
        send_token_ack_upstream(&srv_dn, 7, 4, MASK_ACK)
            .await
            .unwrap();
        relay_masked_token_reply(&srv_up, &cli_dn, SHORT, 4, &late, None)
            .await
            .unwrap();
        head.set();
        assert_eq!(
            recv_token_reply_masked(&cli_up, SHORT, 4, &head).await,
            MaskedReply::Token(7)
        );
        assert!(!head.is_set());
    }

    #[tokio::test]
    async fn the_probe_is_acknowledged_without_a_mask_word() {
        let (srv, cli) = pair().await;
        let latch = MaskLatch::default();
        let tail = tokio::spawn(async move {
            recv_kind_server(&srv).await.unwrap();
            let (_, _, _, step) = recv_forward_step_body_server(&srv).await.unwrap();
            let (_, _, cols) = step.split(4).unwrap();
            let cols = cols.unwrap();
            assert!(is_mask_probe(&cols));
            send_token_ack_upstream(&srv, -1, cols.tag(0), MASK_ACK)
                .await
                .unwrap();
            srv
        });
        assert_eq!(probe_mask_support(&cli, 4, SHORT, 3, &latch).await, Ok(()));
        let srv = tail.await.unwrap();
        // Unanswered (an older stage): an error, socket kept.
        assert!(probe_mask_support(&cli, 4, SHORT, 4, &latch).await.is_err());
        send_token_upstream(&srv, 8).await.unwrap();
        assert_eq!(recv_token_reply(&cli, SHORT).await, Ok(8));
        let mut real = MaskCols::new(1, 1);
        real.set(0, 1, &[1]);
        assert!(!is_mask_probe(&real));
    }

    #[test]
    fn each_stage_waits_less_than_the_one_upstream() {
        for head in [Duration::from_secs(60), Duration::from_secs(600)] {
            for total in 2..=12u32 {
                let mut upstream = head;
                for rank in 1..total {
                    let b = mid_mask_budget(head, rank, total);
                    assert!(b + head / total <= upstream, "{head:?} {rank}/{total}");
                    assert!(b > Duration::ZERO);
                    upstream = b;
                }
            }
        }
    }

    #[test]
    fn latch_refuses_until_the_reprobe_interval_passes() {
        let latch = MaskLatch::default();
        let t0 = std::time::Instant::now();
        assert!(!latch.refuses_at(t0));
        latch.set_at(t0);
        assert!(latch.refuses_at(t0 + Duration::from_secs(599)));
        assert!(!latch.refuses_at(t0 + MASK_REPROBE));
        latch.clear();
        assert!(!latch.refuses_at(t0));
    }

    #[test]
    fn largest_masked_frames_fit_the_tensor_cap() {
        // 256 rows (the frame row cap) of a 7168-wide hidden, every row
        // masked with a 262144-token vocab mask.
        let rows = MAX_BATCH_COUNT as usize;
        let section = 2 + rows * (2 + 262_144 / 32);
        let bytes = rows * (7168 + section.div_ceil(rows)) * 4;
        assert!(bytes <= cascadia_transport::MAX_TENSOR_BYTES, "{bytes}");
    }
}

#[cfg(test)]
mod repeat_mask_tests {
    use super::*;
    use cascadia_grammar::{MASK_MISS_TOKEN, REPEAT};
    use std::time::Duration;

    const SHORT: Duration = Duration::from_secs(5);
    const A: [u32; 3] = [0b1010, 1 << 31, 7];
    const B: [u32; 3] = [0b0110, 1, 7];

    async fn pair() -> (Arc<Mutex<ActivationServer>>, Arc<Mutex<ActivationClient>>) {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let server = Arc::new(Mutex::new(server));
        let s = server.clone();
        let accept = tokio::spawn(async move { s.lock().await.accept().await.unwrap() });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect_with_timeout(SHORT).await.unwrap();
        accept.await.unwrap();
        (server, Arc::new(Mutex::new(client)))
    }

    fn hidden(rows: usize) -> Vec<f32> {
        (0..rows * 4).map(|i| i as f32 * 0.5).collect()
    }

    /// `rows` rows, the last masked with `words` under `tag`.
    fn last_row(rows: usize, tag: u32, words: &[u32]) -> MaskCols {
        let mut c = MaskCols::new(rows, words.len());
        c.set(rows - 1, tag, words);
        c
    }

    async fn send_one(cli: &Mutex<ActivationClient>, cols: &MaskCols, link: &MaskSendLink) {
        send_forward_step(
            cli,
            FrameKind::Forward,
            3,
            &SamplingConfig::default(),
            &hidden(1),
            [1, 1, 4],
            true,
            Some(cols),
            Some(link),
        )
        .await
        .unwrap();
    }

    /// The step tensor of the next `Forward` and its mask columns.
    async fn recv_one(srv: &Mutex<ActivationServer>) -> (Tensor, MaskCols) {
        assert_eq!(
            recv_kind_server(srv).await.unwrap(),
            Some(FrameKind::Forward)
        );
        let (_, _, _, step) = recv_forward_step_body_server(srv).await.unwrap();
        let StepTensor::Masked(t) = step else {
            panic!("expected a masked frame")
        };
        let (_, _, cols) = StepTensor::Masked(t.clone()).split(4).unwrap();
        (t, cols.unwrap())
    }

    /// The marker's exact tensor for one row of the sample hidden under
    /// `tag`: the hidden's bits, then `[REPEAT, 1, row 0, tag]`.
    fn marker_tensor(tag: u32) -> Tensor {
        let mut data = Vec::new();
        for v in hidden(1) {
            data.extend_from_slice(&v.to_le_bytes());
        }
        for w in [REPEAT, 1, 0, tag] {
            data.extend_from_slice(&w.to_le_bytes());
        }
        Tensor::new(DType::I32, [1, 1, 8], data)
    }

    /// A repeated single-row mask goes as the marker section `[REPEAT, 1,
    /// row, tag]` with no words, whatever the vocab; the receiver resolves it
    /// to the mask it last decoded, under the frame's own tag.
    #[tokio::test]
    async fn a_repeated_single_row_mask_goes_as_a_marker() {
        let (srv, cli) = pair().await;
        let send = MaskSendLink::default();
        let recv = MaskRecvLink::default();
        let wide: Vec<u32> = (0..4096u32).map(|i| i | 1).collect();
        for (i, words) in [&wide, &wide, &wide].into_iter().enumerate() {
            let tag = 10 + i as u32;
            send_one(&cli, &last_row(1, tag, words), &send).await;
            let (t, cols) = recv_one(&srv).await;
            if i == 0 {
                assert!(!cols.is_repeat());
                assert!(t.data.len() > words.len() * 4);
            } else {
                assert!(cols.is_repeat());
                assert_eq!(t, marker_tensor(tag), "exact marker bytes");
                assert_eq!(t.data.len(), 32, "no mask words");
            }
            let got = recv.resolve(cols);
            assert!(!got.is_repeat());
            assert_eq!(got.words(0), Some(words.as_slice()));
            assert_eq!(got.tag(0), tag);
        }
    }

    /// The first frame and every changed mask go full; a frame on a new
    /// connection generation goes full too.
    #[tokio::test]
    async fn changed_masks_and_a_new_connection_go_full() {
        let (srv, cli) = pair().await;
        let generation = Arc::new(std::sync::atomic::AtomicU64::new(0));
        let send = MaskSendLink::on_link(generation.clone());
        let steps: [(&[u32], bool, bool); 5] = [
            (&A, false, false),
            (&A, true, false),
            (&B, false, false),
            (&B, true, false),
            (&B, false, true),
        ];
        for (i, (words, repeat, redial)) in steps.into_iter().enumerate() {
            if redial {
                generation.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            send_one(&cli, &last_row(1, 1 + i as u32, words), &send).await;
            let (_, cols) = recv_one(&srv).await;
            assert_eq!(cols.is_repeat(), repeat, "step {i}");
        }
    }

    /// The probe (one masked row, no words) is never the marker and never
    /// touches either cache; the marker is never read as the probe.
    #[tokio::test]
    async fn the_marker_is_not_the_probe_and_the_probe_skips_the_caches() {
        let (srv, cli) = pair().await;
        let send = MaskSendLink::default();
        let recv = MaskRecvLink::default();
        let mut probe = MaskCols::new(1, 0);
        probe.set(0, 5, &[]);
        assert!(is_mask_probe(&probe));
        send_one(&cli, &probe, &send).await;
        send_one(&cli, &probe, &send).await;
        assert!(send.is_empty());
        for _ in 0..2 {
            let (_, cols) = recv_one(&srv).await;
            assert!(is_mask_probe(&cols), "the probe goes as it always did");
            let cols = recv.resolve(cols);
            assert!(is_mask_probe(&cols));
        }
        // The receiver committed nothing: a marker now misses.
        let marker = last_row(1, 6, &A).to_repeat();
        assert!(!is_mask_probe(&marker), "the marker is not the probe");
        assert!(recv.resolve(marker).is_repeat());
    }

    /// Frames with more than one masked row, and batched frames, always go
    /// full and leave both caches alone.
    #[tokio::test]
    async fn multi_row_and_batch_frames_never_carry_the_marker() {
        let (srv, cli) = pair().await;
        let send = MaskSendLink::default();
        let recv = MaskRecvLink::default();
        let mut two = MaskCols::new(2, A.len());
        two.set(0, 1, &A);
        two.set(1, 2, &A);
        for _ in 0..2 {
            send_stream_decode_step(
                &cli,
                9,
                &[(0, 1), (1, 1)],
                &hidden(2),
                4,
                Some(&two),
                Some(&send),
            )
            .await
            .unwrap();
            assert_eq!(
                recv_kind_server(&srv).await.unwrap(),
                Some(FrameKind::StreamDecode)
            );
            let (_, _, step) = recv_stream_decode_step_body_server(&srv).await.unwrap();
            let (_, _, cols) = step.split(4).unwrap();
            let cols = cols.unwrap();
            assert!(!cols.is_repeat());
            assert_eq!(recv.resolve(cols), two);
        }
        assert!(send.is_empty());
        // A batched frame has no send link at all: always full.
        let one = last_row(2, 3, &A);
        for _ in 0..2 {
            send_forward_batch_step(
                FrameKind::ForwardBatchPrefill,
                &cli,
                0,
                2,
                &SamplingConfig::default(),
                &hidden(2),
                [1, 2, 4],
                Some(&one),
            )
            .await
            .unwrap();
            recv_kind_server(&srv).await.unwrap();
            let (_, _, _, step) = recv_forward_batch_step_body_server(&srv).await.unwrap();
            let (_, _, cols) = step.split(4).unwrap();
            assert!(!cols.unwrap().is_repeat());
        }
        // Nothing was committed: a marker misses.
        assert!(recv.resolve(last_row(1, 4, &A).to_repeat()).is_repeat());
    }

    /// A malformed marker section is a decode error: more than one entry, a
    /// row out of range, tag 0.
    #[test]
    fn malformed_marker_sections_are_refused() {
        for sec in [
            vec![REPEAT, 2, 0, 1, 1, 2],
            vec![REPEAT, 1, 3, 1],
            vec![REPEAT, 1, 0, 0],
            vec![REPEAT, 1],
        ] {
            assert!(MaskCols::from_section(2, &sec).is_err(), "{sec:?}");
        }
        let ok = MaskCols::from_section(2, &[REPEAT, 1, 1, 9, 0, 0]).unwrap();
        assert!(ok.is_repeat());
        assert_eq!((ok.tag(1), ok.words(1)), (9, None));
    }

    /// A write error clears the send link: the next frame on a link goes
    /// full.
    #[tokio::test]
    async fn a_write_error_clears_the_send_link() {
        let (srv, cli) = pair().await;
        let send = MaskSendLink::default();
        send_one(&cli, &last_row(1, 1, &A), &send).await;
        assert!(!send.is_empty());
        drop(srv);
        cli.lock().await.close().await;
        let res = send_forward_step(
            &cli,
            FrameKind::Forward,
            3,
            &SamplingConfig::default(),
            &hidden(1),
            [1, 1, 4],
            true,
            Some(&last_row(1, 2, &A)),
            Some(&send),
        )
        .await;
        assert!(res.is_err());
        assert!(send.is_empty());
    }

    /// The mask-miss reply: rank 0 reads it as its own outcome (not a
    /// refusal, no latch); a middle passes it up unchanged and forgets its
    /// downstream mask; a late one is dropped by tag like any stale reply.
    #[tokio::test]
    async fn a_mask_miss_reply_is_relayed_unchanged_and_never_latches() {
        let (srv_up, cli_up) = pair().await;
        let (srv_dn, cli_dn) = pair().await;
        let latch = MaskLatch::default();
        let mid_send = MaskSendLink::default();
        mid_send.record_for_tests(&A);
        send_token_ack_upstream(&srv_dn, MASK_MISS_TOKEN.into(), 4, MASK_ACK)
            .await
            .unwrap();
        relay_masked_token_reply(
            &srv_up,
            &cli_dn,
            SHORT,
            4,
            &MaskLatch::default(),
            Some(&mid_send),
        )
        .await
        .unwrap();
        assert!(
            mid_send.is_empty(),
            "the middle forgets its downstream mask"
        );
        assert_eq!(
            recv_token_reply_masked(&cli_up, SHORT, 4, &latch).await,
            MaskedReply::MaskMiss
        );
        assert!(!latch.is_set());

        // A late mask-miss reply for an older tag is dropped.
        send_token_ack_upstream(&srv_up, MASK_MISS_TOKEN.into(), 4, MASK_ACK)
            .await
            .unwrap();
        send_token_ack_upstream(&srv_up, 9, 5, MASK_ACK)
            .await
            .unwrap();
        assert_eq!(
            recv_token_reply_masked(&cli_up, SHORT, 5, &latch).await,
            MaskedReply::Token(9)
        );
    }

    /// Head → middle → tail at the wire level: the middle resolves the head's
    /// marker with its receive cache and re-encodes with its own send cache.
    /// When it fails a step it decoded without forwarding it, the head's next
    /// marker for that mask goes down full: the tail never saw it.
    #[tokio::test]
    async fn a_middle_re_encodes_and_a_dropped_step_goes_down_full() {
        let (mid_srv, head_cli) = pair().await;
        let (tail_srv, mid_cli) = pair().await;
        let head_send = MaskSendLink::default();
        let (mid_recv, mid_send) = (MaskRecvLink::default(), MaskSendLink::default());
        let tail_recv = MaskRecvLink::default();
        // (mask, the middle fails the step after decoding it)
        let steps: [(&[u32], bool); 4] = [(&A, false), (&A, false), (&B, true), (&B, false)];
        let mut at_tail = Vec::new();
        for (i, (words, fail)) in steps.into_iter().enumerate() {
            let tag = 1 + i as u32;
            send_one(&head_cli, &last_row(1, tag, words), &head_send).await;
            let (_, cols) = recv_one(&mid_srv).await;
            let cols = mid_recv.resolve(cols);
            assert_eq!(cols.words(0), Some(words));
            if fail {
                continue;
            }
            send_one(&mid_cli, &cols, &mid_send).await;
            let (_, got) = recv_one(&tail_srv).await;
            at_tail.push(got.is_repeat());
            assert_eq!(tail_recv.resolve(got).words(0), Some(words));
        }
        assert_eq!(at_tail, vec![false, true, false], "b goes down full");
    }

    /// A late mask-miss reply is dropped like any stale reply but is no
    /// evidence that the stages mask: the latch stays set and nothing is
    /// owed upstream. A late reply that really was acknowledged still clears
    /// it.
    #[tokio::test]
    async fn a_late_mask_miss_reply_is_no_evidence() {
        let (srv, cli) = pair().await;
        let latch = MaskLatch::default();
        latch.set();
        let miss = i64::from(MASK_MISS_TOKEN);
        send_token_ack_upstream(&srv, miss, 4, MASK_ACK)
            .await
            .unwrap();
        send_stream_tokens_ack_upstream(&srv, 1, MASK_ACK, &[(0, 5), (1, miss)])
            .await
            .unwrap();
        send_token_ack_upstream(&srv, 9, 5, MASK_ACK).await.unwrap();
        assert_eq!(
            recv_token_reply_masked(&cli, SHORT, 5, &latch).await,
            MaskedReply::Token(9)
        );
        assert!(latch.is_set(), "a late miss does not clear the latch");
        assert!(!latch.take_owed());
        send_stream_tokens_ack_upstream(&srv, 1, MASK_ACK, &[(0, miss)])
            .await
            .unwrap();
        send_stream_tokens_upstream(&srv, 2, &[(0, 3)])
            .await
            .unwrap();
        let r = recv_stream_reply(&cli, SHORT, 2, Some(&latch))
            .await
            .unwrap();
        assert_eq!(r.batch_id, 2);
        assert!(latch.is_set());
        // A real late acknowledgement still clears it.
        send_token_ack_upstream(&srv, 7, 6, MASK_ACK).await.unwrap();
        send_token_ack_upstream(&srv, 8, 7, MASK_ACK).await.unwrap();
        assert_eq!(
            recv_token_reply_masked(&cli, SHORT, 7, &latch).await,
            MaskedReply::Token(8)
        );
        assert!(!latch.is_set());
    }
}

#[cfg(test)]
mod mask_probe_tests {
    use super::*;
    use cascadia_grammar::{MASK_MISS_TOKEN, MASK_PROBE_REPROBE_AFTER, MASK_PROBE_TIMEOUT};
    use std::time::Duration;

    async fn pair() -> (Arc<Mutex<ActivationServer>>, Arc<Mutex<ActivationClient>>) {
        let mut srv = ActivationServer::new("127.0.0.1", 0);
        srv.start().await.unwrap();
        let port = srv.port();
        let srv = Arc::new(Mutex::new(srv));
        let s = srv.clone();
        let accept = tokio::spawn(async move { s.lock().await.accept().await.unwrap() });
        let mut cli = ActivationClient::new("127.0.0.1", port);
        cli.connect_with_timeout(Duration::from_secs(5))
            .await
            .unwrap();
        accept.await.unwrap();
        (srv, Arc::new(Mutex::new(cli)))
    }

    /// Waits (up to 5 s) until bytes written on loopback are readable on
    /// `cli`'s socket.
    async fn readable(cli: &Mutex<ActivationClient>) {
        let mut c = cli.lock().await;
        // An error is a closed socket: readable too, as EOF.
        let _ = tokio::time::timeout(Duration::from_secs(5), c.wait_readable())
            .await
            .expect("bytes reach the socket");
    }

    /// A latch set by an unanswered probe refuses for a minute; one set by
    /// a masked step keeps ten.
    #[test]
    fn a_probe_latch_re_probes_after_a_minute() {
        let sec = Duration::from_secs(1);
        let t0 = std::time::Instant::now();
        let latch = MaskLatch::default();
        latch.set_probe_at(t0);
        assert!(latch.refuses_at(t0 + MASK_PROBE_REPROBE_AFTER - sec));
        assert!(!latch.refuses_at(t0 + MASK_PROBE_REPROBE_AFTER));
        latch.set_at(t0);
        assert!(latch.refuses_at(t0 + MASK_PROBE_REPROBE_AFTER));
        assert!(latch.refuses_at(t0 + MASK_REPROBE - sec));
        assert!(!latch.refuses_at(t0 + MASK_REPROBE));
    }

    /// Every middle waits less for a probe's answer than the stage above.
    #[test]
    fn a_middle_waits_less_for_a_probe_than_the_head() {
        for total in 2..=12u32 {
            let mut upstream = MASK_PROBE_TIMEOUT;
            for rank in 1..total {
                let b = mid_mask_budget(MASK_PROBE_TIMEOUT, rank, total);
                assert!(b < upstream && b > Duration::ZERO, "{rank}/{total}");
                upstream = b;
            }
        }
    }

    /// An idle link with a late reply owed: the reply waiting on it is read
    /// through the stale-discard path (an acknowledged one noted, a late
    /// mask miss not), and the link is alive. Without a reply owed, bytes on
    /// an idle link mean it is dead or out of step, as before; so does EOF
    /// either way.
    #[tokio::test]
    async fn an_owed_late_reply_on_an_idle_link_is_read_not_taken_for_a_dead_link() {
        let (srv, cli) = pair().await;
        let owed = OwedLateReply::default();
        assert!(
            drain_idle_link(&mut *cli.lock().await, &owed).await,
            "nothing to read"
        );

        owed.owe_until(std::time::Instant::now() + Duration::from_secs(60));
        send_token_ack_upstream(&srv, MASK_MISS_TOKEN.into(), 3, MASK_ACK)
            .await
            .unwrap();
        readable(&cli).await;
        assert!(drain_idle_link(&mut *cli.lock().await, &owed).await);
        assert!(!owed.take_acked(), "a late mask miss proves nothing");

        send_token_ack_upstream(&srv, -1, 4, MASK_ACK)
            .await
            .unwrap();
        send_token_upstream(&srv, 9).await.unwrap();
        readable(&cli).await;
        assert!(drain_idle_link(&mut *cli.lock().await, &owed).await);
        // The plain late token, if it came after the drain's look.
        if tokio::time::timeout(Duration::from_millis(50), cli.lock().await.wait_readable())
            .await
            .is_ok()
        {
            assert!(drain_idle_link(&mut *cli.lock().await, &owed).await);
        }
        assert!(owed.take_acked(), "the late probe answer");
        assert!(!owed.take_acked(), "taken once");

        // The link still carries the next exchange.
        send_token_upstream(&srv, 8).await.unwrap();
        assert_eq!(recv_token_reply(&cli, Duration::from_secs(5)).await, Ok(8));

        // Nothing owed: data on an idle link is a dead link.
        let idle = OwedLateReply::default();
        send_token_ack_upstream(&srv, -1, 5, MASK_ACK)
            .await
            .unwrap();
        readable(&cli).await;
        assert!(!drain_idle_link(&mut *cli.lock().await, &idle).await);

        // An owed reply that has expired is no longer expected.
        let (srv, cli) = pair().await;
        let expired = OwedLateReply::default();
        expired.owe_until(std::time::Instant::now());
        send_token_ack_upstream(&srv, -1, 5, MASK_ACK)
            .await
            .unwrap();
        readable(&cli).await;
        assert!(!drain_idle_link(&mut *cli.lock().await, &expired).await);

        // EOF while owed is still a dead link.
        let (srv, cli) = pair().await;
        owed.owe_until(std::time::Instant::now() + Duration::from_secs(60));
        srv.lock().await.close().await;
        readable(&cli).await;
        assert!(!drain_idle_link(&mut *cli.lock().await, &owed).await);
    }

    /// A downstream that closes a healthy idle link when it reads the probe
    /// (main's build drops its links on a frame it can't decode) is a stage
    /// that can't mask, as silence is; not a failed link.
    #[tokio::test]
    async fn a_link_closed_at_the_probe_reads_as_an_older_stage() {
        let latch = MaskLatch::default();
        let (srv, cli) = pair().await;
        let tail = tokio::spawn(async move {
            recv_kind_server(&srv).await.unwrap();
            assert!(recv_forward_body_server(&srv).await.is_err());
            srv.lock().await.disconnect().await;
        });
        let got = probe_mask_support(&cli, 4, MASK_PROBE_TIMEOUT, 3, &latch).await;
        tail.await.unwrap();
        assert!(
            matches!(got, Err(ProbeFailure::ClosedAtProbe(_))),
            "{got:?}"
        );
        let (_srv, cli) = pair().await;
        let got = probe_mask_support(&cli, 4, Duration::from_millis(50), 4, &latch).await;
        assert!(matches!(got, Err(ProbeFailure::Unanswered(_))), "{got:?}");
    }

    /// A dead link stays a link failure: one already closed before the probe
    /// goes, one that answers out of step (a frame that isn't a reply), and
    /// one the probe can't be sent on.
    #[tokio::test]
    async fn a_dead_or_out_of_step_link_fails_the_probe_as_a_link_error() {
        let latch = MaskLatch::default();
        let (srv, cli) = pair().await;
        srv.lock().await.close().await;
        readable(&cli).await;
        let got = probe_mask_support(&cli, 4, MASK_PROBE_TIMEOUT, 3, &latch).await;
        assert!(
            matches!(got, Err(ProbeFailure::Link(_))),
            "closed before: {got:?}"
        );

        let (srv, cli) = pair().await;
        let tail = tokio::spawn(async move {
            recv_kind_server(&srv).await.unwrap();
            let _ = recv_forward_step_body_server(&srv).await.unwrap();
            srv.lock()
                .await
                .send_raw(&[0xde, 0xad, 0xbe, 0xef])
                .await
                .unwrap();
            srv
        });
        let got = probe_mask_support(&cli, 4, MASK_PROBE_TIMEOUT, 4, &latch).await;
        let _srv = tail.await.unwrap();
        assert!(
            matches!(got, Err(ProbeFailure::Link(_))),
            "out of step: {got:?}"
        );

        let cli = Mutex::new(ActivationClient::new("127.0.0.1", 1));
        let got = probe_mask_support(&cli, 4, MASK_PROBE_TIMEOUT, 5, &latch).await;
        assert!(
            matches!(got, Err(ProbeFailure::Link(_))),
            "not sent: {got:?}"
        );
        assert!(!latch.is_set(), "the probe never sets the latch itself");
    }

    /// A stage on this build that drops its upstream says so first
    /// (`MASK_LINK_DOWN`): a probe waiting on that link reads a failed link,
    /// not a close at the probe, and an idle link carrying it is dead even
    /// while a late answer is owed.
    #[tokio::test]
    async fn a_link_down_answer_before_a_close_is_a_link_failure() {
        let latch = MaskLatch::default();
        let (srv, cli) = pair().await;
        let tail = tokio::spawn(async move {
            recv_kind_server(&srv).await.unwrap();
            let _ = recv_forward_step_body_server(&srv).await.unwrap();
            drop_upstream_link_down(&mut *srv.lock().await).await;
        });
        let got = probe_mask_support(&cli, 4, MASK_PROBE_TIMEOUT, 3, &latch).await;
        tail.await.unwrap();
        assert!(matches!(got, Err(ProbeFailure::Link(_))), "{got:?}");

        let (srv, cli) = pair().await;
        let owed = OwedLateReply::default();
        owed.owe_until(std::time::Instant::now() + Duration::from_secs(60));
        send_token_ack_upstream(&srv, -1, LATE_ACK_TAG, MASK_LINK_DOWN)
            .await
            .unwrap();
        readable(&cli).await;
        assert!(!drain_idle_link(&mut *cli.lock().await, &owed).await);
    }

    /// A middle whose link below is already dead answers a probe with
    /// `MASK_LINK_DOWN` (rank 0: a failed link); one whose stage below closes
    /// an idle link at the probe answers `MASK_UNCONFIRMED` (an older stage).
    #[tokio::test]
    async fn a_middle_tells_a_dead_link_below_from_a_close_at_the_probe() {
        for dead_first in [true, false] {
            let (up_srv, up_cli) = pair().await;
            let (down_srv, down_cli) = pair().await;
            if dead_first {
                down_srv.lock().await.disconnect().await;
                readable(&down_cli).await;
            }
            let below = tokio::spawn(async move {
                if !dead_first {
                    recv_kind_server(&down_srv).await.unwrap();
                    assert!(recv_forward_body_server(&down_srv).await.is_err());
                    down_srv.lock().await.disconnect().await;
                }
                down_srv
            });
            let mut cols = MaskCols::new(1, 0);
            cols.set(0, 7, &[]);
            let cfg = SamplingConfig::default();
            let r = answer_mask_probe(
                &up_srv,
                Some(&down_cli),
                &cols,
                0,
                &cfg,
                &[0.0; 4],
                false,
                MASK_PROBE_TIMEOUT,
                &MaskLatch::default(),
            )
            .await;
            // A failed send is also an error for the worker, which then drops
            // its links; the answer went up either way.
            assert!(r.is_ok() || dead_first, "{r:?}");
            let _down_srv = below.await.unwrap();
            assert_eq!(
                recv_kind_client_raw(&up_cli).await.unwrap(),
                Some(FrameKind::TokenAck)
            );
            let (_, tag, status) = recv_token_ack_body_client(&up_cli).await.unwrap();
            let want = if dead_first {
                MASK_LINK_DOWN
            } else {
                MASK_UNCONFIRMED
            };
            assert_eq!((tag, status), (7, want), "dead first: {dead_first}");
        }
    }

    /// A link as an embedder attaches it (#76): an injected stream, which
    /// can't be peeked for readiness.
    fn injected_pair() -> (Arc<Mutex<ActivationServer>>, Arc<Mutex<ActivationClient>>) {
        let (near, far) = tokio::io::duplex(1 << 16);
        (
            Arc::new(Mutex::new(ActivationServer::from_stream(Box::new(far)))),
            Arc::new(Mutex::new(ActivationClient::from_stream(Box::new(near)))),
        )
    }

    /// [`drain_idle_link`] on an injected link, as on TCP: an empty link is
    /// alive at once, even with a late reply owed; a late reply already
    /// written is read; bytes with nothing owed, or EOF, are a dead link.
    #[tokio::test]
    async fn an_injected_idle_link_is_drained_without_waiting() {
        let (srv, cli) = injected_pair();
        let owed = OwedLateReply::default();
        assert!(drain_within_2s(&cli, &owed).await, "nothing to read");
        owed.owe_until(std::time::Instant::now() + Duration::from_secs(60));
        assert!(
            drain_within_2s(&cli, &owed).await,
            "a late reply owed but not yet here"
        );

        send_token_ack_upstream(&srv, -1, 4, MASK_ACK)
            .await
            .unwrap();
        send_token_upstream(&srv, 9).await.unwrap();
        assert!(drain_within_2s(&cli, &owed).await);
        assert!(owed.take_acked(), "the late probe answer");
        assert!(drain_within_2s(&cli, &owed).await, "both replies were read");

        let unowed = OwedLateReply::default();
        send_token_upstream(&srv, 9).await.unwrap();
        assert!(
            !drain_within_2s(&cli, &unowed).await,
            "bytes with nothing owed"
        );
        assert!(
            !cli.lock().await.is_connected(),
            "the frame start was read: out of step, so closed"
        );

        let (srv, cli) = injected_pair();
        let owed = OwedLateReply::default();
        owed.owe_until(std::time::Instant::now() + Duration::from_secs(60));
        srv.lock().await.disconnect().await;
        assert!(!drain_within_2s(&cli, &owed).await, "EOF");
    }

    /// [`drain_idle_link`], failing the test if it waits 2 s.
    async fn drain_within_2s(cli: &Mutex<ActivationClient>, owed: &OwedLateReply) -> bool {
        tokio::time::timeout(Duration::from_secs(2), async {
            drain_idle_link(&mut *cli.lock().await, owed).await
        })
        .await
        .expect("the drain doesn't wait")
    }

    /// [`link_idle`] and [`link_idle_now`] on an injected link: an open,
    /// empty one is idle; one carrying a frame is not (the frame is read
    /// whole, so the next one stays aligned); one the far side closed is not.
    #[tokio::test]
    async fn injected_link_idleness_is_seen_without_a_peek() {
        let (srv, cli) = injected_pair();
        assert!(link_idle(&cli, None).await);
        assert!(link_idle_now(&cli, None).await);
        send_token_ack_upstream(&srv, -1, 4, MASK_ACK)
            .await
            .unwrap();
        send_token_ack_upstream(&srv, -1, 5, MASK_ACK)
            .await
            .unwrap();
        assert!(!link_idle(&cli, None).await);
        assert!(!link_idle_now(&cli, None).await);
        assert!(
            link_idle(&cli, None).await,
            "both stale replies were read whole"
        );

        let (srv, cli) = injected_pair();
        send_token_ack_upstream(&srv, -1, 4, MASK_ACK)
            .await
            .unwrap();
        assert!(!link_idle_now(&cli, None).await);
        send_token_upstream(&srv, 9).await.unwrap();
        assert_eq!(
            recv_kind_client_raw(&cli).await.unwrap(),
            Some(FrameKind::Token),
            "the next frame is intact"
        );

        let (srv, cli) = injected_pair();
        srv.lock().await.disconnect().await;
        assert!(!link_idle(&cli, None).await);
        let (srv, cli) = injected_pair();
        srv.lock().await.disconnect().await;
        assert!(!link_idle_now(&cli, None).await);
    }

    /// A frame on an injected link before a probe that isn't a reply leaves
    /// the link out of step: it is closed, as the wait closes one on TCP.
    #[tokio::test]
    async fn an_out_of_step_injected_link_is_closed_before_a_probe() {
        let (srv, cli) = injected_pair();
        srv.lock()
            .await
            .send_raw(&[0xde, 0xad, 0xbe, 0xef])
            .await
            .unwrap();
        assert!(!link_idle(&cli, None).await);
        assert!(!cli.lock().await.is_connected(), "closed");
    }

    /// A link-down notice on an injected link before a probe is a failed
    /// link, as [`drain_idle_link`] reads it: the probe fails as a link
    /// error, not as an unanswered (older) stage.
    #[tokio::test]
    async fn a_link_down_notice_on_an_injected_link_fails_the_probe() {
        let latch = MaskLatch::default();
        let (srv, cli) = injected_pair();
        send_token_ack_upstream(&srv, -1, LATE_ACK_TAG, MASK_LINK_DOWN)
            .await
            .unwrap();
        let got = probe_mask_support(&cli, 4, Duration::from_millis(300), 3, &latch).await;
        assert!(matches!(got, Err(ProbeFailure::Link(_))), "{got:?}");
        drop(srv);
    }

    /// A reply whose body stalls after its kind bytes doesn't hold the link's
    /// lock: the read is bounded, and the link, out of step, is closed.
    #[tokio::test]
    async fn a_stalled_reply_body_on_an_injected_link_is_bounded() {
        let (srv, cli) = injected_pair();
        srv.lock()
            .await
            .send_raw(&(FrameKind::TokenAck as u32).to_be_bytes())
            .await
            .unwrap();
        let idle = tokio::time::timeout(Duration::from_secs(5), link_idle(&cli, None))
            .await
            .expect("the body read is bounded");
        assert!(!idle);
        assert!(!cli.lock().await.is_connected(), "closed");
        drop(srv);
    }

    /// An acknowledged stale reply read on an injected link before a probe is
    /// evidence that the stages below mask: it clears the latch.
    #[tokio::test]
    async fn an_acknowledged_stale_reply_on_an_injected_link_clears_the_latch() {
        let latch = MaskLatch::default();
        latch.set();
        let (srv, cli) = injected_pair();
        send_token_ack_upstream(&srv, 5, 4, MASK_ACK).await.unwrap();
        assert!(!link_idle(&cli, Some(&latch)).await);
        assert!(!latch.is_set());
        assert!(cli.lock().await.is_connected(), "a reply keeps the link");
    }

    /// A close at the probe on an injected link reads as an older stage, at
    /// rank 0 and at a middle, as on TCP.
    #[tokio::test]
    async fn a_close_at_the_probe_on_an_injected_link_reads_as_an_older_stage() {
        let latch = MaskLatch::default();
        let (srv, cli) = injected_pair();
        let tail = tokio::spawn(async move {
            recv_kind_server(&srv).await.unwrap();
            assert!(recv_forward_body_server(&srv).await.is_err());
            srv.lock().await.disconnect().await;
        });
        let got = probe_mask_support(&cli, 4, MASK_PROBE_TIMEOUT, 3, &latch).await;
        tail.await.unwrap();
        assert!(
            matches!(got, Err(ProbeFailure::ClosedAtProbe(_))),
            "{got:?}"
        );

        let (up_srv, up_cli) = injected_pair();
        let (down_srv, down_cli) = injected_pair();
        let below = tokio::spawn(async move {
            recv_kind_server(&down_srv).await.unwrap();
            assert!(recv_forward_body_server(&down_srv).await.is_err());
            down_srv.lock().await.disconnect().await;
        });
        let mut cols = MaskCols::new(1, 0);
        cols.set(0, 7, &[]);
        let r = answer_mask_probe(
            &up_srv,
            Some(&down_cli),
            &cols,
            0,
            &SamplingConfig::default(),
            &[0.0; 4],
            false,
            MASK_PROBE_TIMEOUT,
            &MaskLatch::default(),
        )
        .await;
        assert!(r.is_ok(), "{r:?}");
        below.await.unwrap();
        assert_eq!(
            recv_kind_client_raw(&up_cli).await.unwrap(),
            Some(FrameKind::TokenAck)
        );
        let (_, tag, status) = recv_token_ack_body_client(&up_cli).await.unwrap();
        assert_eq!((tag, status), (7, MASK_UNCONFIRMED));
    }

    /// The latch a close at the probe set outlives a new connection while it
    /// refuses; every other latch, and an expired one, goes with the link.
    #[test]
    fn a_probe_close_latch_outlives_a_new_connection_while_it_refuses() {
        let latch = MaskLatch::default();
        latch.set_probe_closed();
        latch.forget_link();
        assert!(latch.refuses());
        latch.set_probe_closed_at(std::time::Instant::now() - MASK_PROBE_REPROBE_AFTER);
        latch.forget_link();
        assert!(!latch.is_set());
        latch.set_probe();
        latch.forget_link();
        assert!(!latch.is_set());
        latch.set();
        latch.forget_link();
        assert!(!latch.is_set());
        let t0 = std::time::Instant::now();
        latch.set_probe_closed_at(t0);
        assert!(latch.refuses_at(t0 + MASK_PROBE_REPROBE_AFTER - Duration::from_secs(1)));
        assert!(!latch.refuses_at(t0 + MASK_PROBE_REPROBE_AFTER));
    }
}
