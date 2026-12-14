//! Distributed speculative decoding (v5 shards, mask-based KV-cache rewind).
//!
//! Rust port of `cascadia/worker/engines/openvino/dist_spec.py` +
//! `dist_spec_protocol.py` + `spec_decode.py`. See those files for the
//! complete design rationale; the architecture-level summary:
//!
//! * **Driver (rank 0)** runs the spec-decode loop locally: holds a small
//!   draft model + a `DistributedMaskedReq` that wraps the multi-stage
//!   target across N stages.
//! * **Workers (rank 1..N-1)** run a per-stage portion of the target and
//!   service `FORWARD` / `RESET` frames from upstream. Last stage applies
//!   `lm_head` and returns logits.
//!
//! Wire frames (mirrors `dist_spec_protocol.py` exactly):
//! ```text
//! FORWARD          [4B kind=1 BE][4B logical_pos_start BE]
//!                  + send_tensor(attention_mask)   # i64 [1, total_seq_len]
//!                  + send_tensor(hidden_states)    # f16 [1, new_tokens, hidden_size]
//!
//! RESET            [4B kind=3 BE]
//!
//! LOGITS_RESPONSE  [4B kind=4 BE]
//!                  + send_tensor(logits)           # f16 [1, new_tokens, vocab_size]
//! ```

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::decode_keep::{decode_keeping, tool_marker_ids};
use crate::structured::{self, start_grammar};
use async_trait::async_trait;
use cascadia_engine::{Builder, Engine, EngineError, EngineResult, LoadStream};
#[cfg(test)]
use cascadia_grammar::GrammarFactory;
use cascadia_grammar::{CompiledGrammar, GrammarMask};
use cascadia_ov_genai_shim::{
    advance_emitted, DType as ShimDType, Error as OvError, PluginConfig, Runtime as OvRuntime,
};
#[cfg(feature = "kv_coord")]
use cascadia_transport::MAX_RAW_BYTES;
use cascadia_transport::{
    ActivationClient, ActivationServer, DType as WireDType, Tensor as WireTensor, MAX_RANK,
};
use cascadia_types::{
    Chunk, FinishReason, GenerationTask, LoadProgress, PeerLayout, ShardSpec, TaskId,
};
use futures::stream;
use serde::Deserialize;
use tokenizers::Tokenizer;
#[cfg(feature = "kv_coord")]
use tracing::error;
use tracing::{info, warn};

// -------- frame protocol --------

/// Ceiling on a carried RESTORE blob; guards against a desynced frame stream misreading the length
/// as garbage and triggering an unbounded read. One rank's whole-state KV is tens of MB.
#[cfg(feature = "kv_coord")]
const MAX_CARRY_BLOB_BYTES: usize = 256 * 1024 * 1024;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameKind {
    Forward = 1,
    Reset = 3,
    LogitsResponse = 4,
    // Issue-34 §8 multi-stage KV coordination (append-only; `kv_coord`-gated). CAPTURE snapshots a
    // rank's KV under the head epoch; RESTORE set_states a pulled slice (ACK body carries the
    // all-or-nothing verdict). The existing RESET is the cold fallback.
    #[cfg(feature = "kv_coord")]
    Capture = 5,
    #[cfg(feature = "kv_coord")]
    CaptureAck = 6,
    #[cfg(feature = "kv_coord")]
    Restore = 7,
    #[cfg(feature = "kv_coord")]
    RestoreAck = 8,
    /// H.1b (R2): CAPTURE whose body also carries the turn's TENANT
    /// (`capture_body_bytes_masked_v2`). A separate kind, not a wider `Capture` body: `from_u32`
    /// hard-errors on an unknown kind and the masked codec enforces an exact length, so widening
    /// in place would break any chain whose ranks run different builds. dist-spec's CAPTURE always
    /// carries a valid_mask, and mask and tenant are byte-indistinguishable suffixes — the kind is
    /// the ONLY thing that tells the two bodies apart.
    #[cfg(feature = "kv_coord")]
    CaptureV2 = 9,
}

impl FrameKind {
    fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::Forward),
            3 => Some(Self::Reset),
            4 => Some(Self::LogitsResponse),
            #[cfg(feature = "kv_coord")]
            5 => Some(Self::Capture),
            #[cfg(feature = "kv_coord")]
            6 => Some(Self::CaptureAck),
            #[cfg(feature = "kv_coord")]
            7 => Some(Self::Restore),
            #[cfg(feature = "kv_coord")]
            8 => Some(Self::RestoreAck),
            #[cfg(feature = "kv_coord")]
            9 => Some(Self::CaptureV2),
            _ => None,
        }
    }
}

// -------- helpers --------

fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    use half::f16;
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        let h = f16::from_f32(*x);
        out.extend_from_slice(&h.to_bits().to_le_bytes());
    }
    out
}

fn f16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    use half::f16;
    bytes
        .chunks_exact(2)
        .map(|c| {
            let bits = u16::from_le_bytes([c[0], c[1]]);
            f16::from_bits(bits).to_f32()
        })
        .collect()
}

fn i64_to_bytes(v: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_i64(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn argmax(slice: &[f32]) -> usize {
    // NaN propagates: `*v > best_v` is false for any NaN, so an all-NaN
    // logits row would silently return index 0 (often EOS-adjacent or
    // <bos> in Llama tokenizers — easy to miss). Track whether we ever
    // saw a finite value; if not, log and return 0 explicitly so the
    // failure is observable.
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut saw_finite = false;
    for (i, v) in slice.iter().enumerate() {
        if v.is_finite() {
            saw_finite = true;
            if *v > best_v {
                best_v = *v;
                best_i = i;
            }
        }
    }
    if !saw_finite {
        warn!(
            "argmax: all logits non-finite (NaN/Inf); returning token 0 — \
             likely indicates a numerically broken forward pass"
        );
    }
    best_i
}

/// Issue #76: validate a dist_spec WORKER `reattach_streams` request BEFORE any
/// stream is swapped. Pure (no engine state) so the rule is unit-testable
/// without model weights.
///
/// Delegates the base rules (>=1 replaced, only sides the stage has, no EP
/// links) to `check_reattach_streams`, then adds the worker rule: the
/// connection-fatal path in `OvDistSpecWorkerEngine::step` `close()`s BOTH the
/// upstream and the downstream, so a partial re-attach would keep a dead hop and
/// loop. Every link the stage has must be replaced: the upstream always, the
/// downstream iff the stage has one.
fn validate_worker_reattach(
    stage: cascadia_engine::LinkShape,
    links: &cascadia_engine::StreamLinks,
) -> EngineResult<()> {
    cascadia_engine::check_reattach_streams(stage, links)?;
    if links.upstream.is_none() || (stage.downstream && links.downstream.is_none()) {
        return Err(EngineError::PeerRejected(
            "ov-dist-spec worker re-attach must replace every link it has: its connection-fatal \
             path closes both the upstream and the downstream hop, so both must be re-attached"
                .into(),
        ));
    }
    Ok(())
}

// -------- structured output (grammar-masked verify) --------

/// Why a grammar task's round stopped before using every verify row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskedEnd {
    /// The JSON is complete and nothing may follow; the completing token was emitted.
    Finished,
    /// The masked pick was an EOS id (not emitted, as on the unmasked path).
    Eos,
    /// The token that reached `max_tokens` was emitted.
    Budget,
}

impl MaskedEnd {
    fn finish_reason(self) -> FinishReason {
        match self {
            MaskedEnd::Finished | MaskedEnd::Eos => FinishReason::Stop,
            MaskedEnd::Budget => FinishReason::Length,
        }
    }
}

/// Result of [`masked_accept`].
#[derive(Debug, PartialEq, Eq)]
struct MaskedRound {
    /// Tokens to append to the output, in order (all grammar-allowed).
    tokens: Vec<i64>,
    /// How many leading drafts were emitted as-is. Those stay in the target's
    /// (and draft's) KV; everything after them is rewound.
    kept: usize,
    /// `Some` when the task ends with this round.
    end: Option<MaskedEnd>,
}

/// Masked greedy pick: the argmax of `row` among the tokens the grammar
/// allows, the lowest allowed one when every allowed logit is `-inf`/NaN.
/// `Err` when nothing in the row is allowed.
fn masked_pick(mask: &mut GrammarMask, row: &[f32]) -> EngineResult<i64> {
    mask.pick_greedy(row).map(|t| t as i64)
}

/// Greedy acceptance for a grammar task. `rows[i]` is the target's logits
/// after the output so far plus `drafts[..i]` (row `drafts.len()` is the bonus
/// row); the drafts were proposed unmasked. Row `i` is masked with the
/// matcher advanced over the tokens accepted before it; a draft is accepted
/// while it equals the masked argmax, and the first mismatch's masked argmax
/// is the correction. Stops at a clean grammar finish (the completing token is
/// emitted, nothing after it), at EOS (not emitted) and once `remaining`
/// tokens were emitted. The matcher ends advanced over exactly `tokens`.
fn masked_accept(
    mask: &mut GrammarMask,
    rows: &[&[f32]],
    drafts: &[i64],
    eos: &[u32],
    remaining: usize,
) -> EngineResult<MaskedRound> {
    let mut tokens = Vec::with_capacity(drafts.len() + 1);
    let mut kept = 0usize;
    let mut end = None;
    for (i, row) in rows.iter().enumerate().take(drafts.len() + 1) {
        let m = masked_pick(mask, row)?;
        if eos.contains(&(m as u32)) {
            end = Some(MaskedEnd::Eos);
            break;
        }
        mask.accept(m as u32)?;
        tokens.push(m);
        let matched = drafts.get(i) == Some(&m);
        if matched {
            kept += 1;
        }
        if mask.finished() {
            end = Some(MaskedEnd::Finished);
            break;
        }
        if tokens.len() >= remaining {
            end = Some(MaskedEnd::Budget);
            break;
        }
        if !matched {
            // The correction (or the bonus token): the round ends here.
            break;
        }
    }
    Ok(MaskedRound { tokens, kept, end })
}

/// What the draft model is fed after a round, ahead of the next one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DraftFeed {
    /// The task ended: nothing more is fed.
    Nothing,
    /// The round's last token (the correction).
    Correction,
    /// Every draft was accepted: the last draft (which the draft model
    /// proposed but never fed) goes in ahead of the bonus token.
    LastDraftThenCorrection,
}

/// How a verify round leaves the target's and the draft's KV caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RoundKv {
    /// Positions to rewind off the end of the target's KV.
    target_rewind: usize,
    /// Positions to rewind off the end of the draft's KV.
    draft_rewind: usize,
    /// What to feed the draft model afterwards.
    draft_feed: DraftFeed,
}

/// KV bookkeeping for one spec round, shared by the plain and the masked
/// round. The target fed `[prev_correction, drafts...]`; the draft model fed
/// `prev_correction` before the round and then `d_advanced` drafts (every
/// draft but the last). `kept` leading drafts were emitted as-is and stay in
/// both caches; `ended` is true when the task stops with this round.
fn round_kv(drafts_len: usize, d_advanced: usize, kept: usize, ended: bool) -> RoundKv {
    debug_assert!(kept <= drafts_len, "kept {kept} of {drafts_len} drafts");
    debug_assert_eq!(d_advanced + 1, drafts_len, "the last draft is never fed");
    let target_rewind = drafts_len - kept;
    if ended {
        // Keep both caches on the emitted tokens only. With every draft kept the
        // draft model sits one behind the target, which a warm resume catches up.
        return RoundKv {
            target_rewind,
            draft_rewind: d_advanced - kept.min(d_advanced),
            draft_feed: DraftFeed::Nothing,
        };
    }
    if kept == drafts_len {
        RoundKv {
            target_rewind,
            draft_rewind: 0,
            draft_feed: DraftFeed::LastDraftThenCorrection,
        }
    } else {
        RoundKv {
            target_rewind,
            draft_rewind: d_advanced - kept,
            draft_feed: DraftFeed::Correction,
        }
    }
}

/// The rewinds that undo a verify round whose grammar failed before any token
/// of it was kept: the target back before `prev_correction` (the round fed
/// it and the `drafts_len` drafts), the draft model back to just after it.
/// The round then runs again from where it started.
fn dropped_round_kv(drafts_len: usize, d_advanced: usize) -> RoundKv {
    RoundKv {
        target_rewind: drafts_len + 1,
        draft_rewind: d_advanced,
        draft_feed: DraftFeed::Nothing,
    }
}

/// Picks the first generated token from the last prompt row: plain argmax for
/// a task without a grammar, else the masked argmax (accepted into the matcher
/// unless it is EOS). `Some(end)` when the grammar task ends on this token.
fn pick_first_token(
    row: &[f32],
    mask: Option<&mut GrammarMask>,
    eos: &[u32],
) -> EngineResult<(i64, Option<MaskedEnd>)> {
    let Some(mask) = mask else {
        return Ok((argmax(row) as i64, None));
    };
    let m = masked_pick(mask, row)?;
    if eos.contains(&(m as u32)) {
        return Ok((m, Some(MaskedEnd::Eos)));
    }
    mask.accept(m as u32)?;
    Ok((m, mask.finished().then_some(MaskedEnd::Finished)))
}

fn map_ov_err(err: OvError) -> EngineError {
    match err {
        OvError::Stub => {
            EngineError::Backend("openvino shim built without --features openvino".into())
        }
        OvError::Utf8(s) => EngineError::InvalidConfig(s),
        OvError::Native(s) => EngineError::Backend(s),
    }
}

/// Maximum tasks an engine will queue. The HTTP layer applies its own
/// concurrency cap upstream; this is a defense-in-depth bound so a
/// caller that bypasses the HTTP layer (e.g. tests, scripts) can't
/// drive `pending` to OOM with cheap submit() calls. 256 is far
/// above the steady-state queue any single-engine deployment will
/// see.
pub const MAX_PENDING_TASKS: usize = 256;

/// Most logits rows a verify reply carries (k drafts + the correction). A last stage
/// sends only the final row of a wider, prefill reply, so the driver refuses k + 1 above it.
pub const MAX_VERIFY_ROWS: usize = 16;

/// Prompt tokens per prefill FORWARD. Bounds each frame and the draft's f32 output copy:
/// an older worker still replies `[1, span, vocab]` f16, ~131 MB at the 128,256 Llama-3
/// vocab, half of `MAX_TENSOR_BYTES`; 1,024 would sit 2% under it.
const PREFILL_SPAN: usize = 512;

/// Re-dial budget for a dropped downstream; short because it runs under the engine lock.
const REDIAL_TIMEOUT: Duration = Duration::from_secs(5);

/// A worker waits this long per step for a re-dialing upstream, then releases the engine lock.
const REACCEPT_WAIT: Duration = Duration::from_millis(500);

fn validate_k(k: u32) -> EngineResult<()> {
    // A verify is max(k, 1) drafts plus the correction.
    let rows = k.max(1) as usize + 1;
    if rows > MAX_VERIFY_ROWS {
        return Err(EngineError::InvalidConfig(format!(
            "spec k={k} needs {rows} verify rows; the most a last stage returns is {MAX_VERIFY_ROWS}"
        )));
    }
    Ok(())
}

/// `[start, end)` prefill spans of at most `span` tokens.
fn prefill_spans(len: usize, span: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..len)
        .step_by(span.max(1))
        .map(move |s| s..s.saturating_add(span).min(len))
}

/// The last stage's LOGITS_RESPONSE body. A prefill (more rows than any verify) keeps only its
/// final row: the driver reads no other, and `[1, T, vocab]` passes `MAX_TENSOR_BYTES` on long
/// prompts. Older drivers already take the last `vocab` values of a prefill reply.
fn last_stage_reply(bytes: Vec<u8>, shape: [u32; MAX_RANK]) -> (Vec<u8>, [u32; MAX_RANK]) {
    let rows = shape[1] as usize;
    if shape[0] != 1 || rows <= MAX_VERIFY_ROWS || !bytes.len().is_multiple_of(rows) {
        return (bytes, shape);
    }
    let row = bytes.len() / rows;
    (bytes[bytes.len() - row..].to_vec(), [1, 1, shape[2]])
}

/// The longest prompt the driver admits. Only the model window bounds it: the driver prefills in
/// `PREFILL_SPAN` pieces and a prefill reply keeps one row, so no frame grows with the prompt.
fn driver_prompt_window(pipeline_dir: &std::path::Path) -> Option<u32> {
    crate::pipeline_model_window(pipeline_dir)
}

/// A verify needs one logits row per verified token.
fn check_verify_rows(shape: [usize; 3], logits_len: usize, need: usize) -> Result<(), EngineError> {
    if shape[1] < need || logits_len < need * shape[2] {
        return Err(EngineError::Backend(format!(
            "ov-dist-spec: verify reply has {} logits rows for {need} tokens (shape {shape:?})",
            shape[1]
        )));
    }
    Ok(())
}

/// Re-dial `link` if its socket was dropped, or if it is dead while idle (the next stage
/// dropped its side, e.g. at its idle ceiling). Call only when no reply is owed: the next
/// stage never sends unsolicited bytes, so a readable idle link is EOF, a reset or a stale
/// reply. `Ok(true)` when it dialed a new one.
async fn redial_if_disconnected(
    link: &mut ActivationClient,
    timeout: Duration,
) -> Result<bool, cascadia_transport::TransportError> {
    // An injected link (#76) cannot be peeked and is never dialed: the embedder
    // watches it and re-attaches a fresh one, so only a dropped one fails here.
    if link.is_injected() {
        return if link.is_connected() {
            Ok(false)
        } else {
            Err(cascadia_transport::TransportError::NotConnected)
        };
    }
    // Timing out means nothing to read: idle and alive.
    let dead = !link.is_connected()
        || tokio::time::timeout(Duration::from_millis(1), link.wait_readable())
            .await
            .is_ok();
    if !dead {
        return Ok(false);
    }
    link.close().await;
    match tokio::time::timeout(timeout, link.try_connect()).await {
        Ok(r) => r.map(|()| {
            info!("ov-dist-spec: re-dialed downstream");
            true
        }),
        Err(_) => Err(cascadia_transport::TransportError::ConnectTimeout(timeout)),
    }
}

/// A failed round leaves the link's framing unknown, and a clean EOF still holds the socket,
/// so close it: the next task's RESET re-dials.
async fn close_link_on_err<T>(
    link: &tokio::sync::Mutex<ActivationClient>,
    res: Result<T, cascadia_transport::TransportError>,
) -> Result<T, cascadia_transport::TransportError> {
    if res.is_err() {
        link.lock().await.close().await;
    }
    res
}

/// Worker: if the upstream has no peer, wait up to `wait` for one to dial in.
/// `Ok(true)` when a peer is connected.
async fn accept_upstream_within(
    up: &tokio::sync::Mutex<ActivationServer>,
    wait: Duration,
) -> Result<bool, cascadia_transport::TransportError> {
    let mut g = up.lock().await;
    if g.is_connected() {
        return Ok(true);
    }
    match tokio::time::timeout(wait, g.accept()).await {
        Ok(r) => r.map(|()| true),
        Err(_) => Ok(false),
    }
}

/// Whether a worker frame error must drop both peers: a link-fatal transport error, a peer
/// the transport already dropped (a rejected frame reads as no fatal text), or a FORWARD whose
/// reply the upstream is still waiting for.
fn frame_error_drops_links(fatal_text: bool, links_lost: bool, reply_owed: bool) -> bool {
    fatal_text || links_lost || reply_owed
}

/// Whether the transport has dropped either of a worker's peers.
async fn worker_links_lost(
    up: &tokio::sync::Mutex<ActivationServer>,
    down: Option<&tokio::sync::Mutex<ActivationClient>>,
) -> bool {
    if !up.lock().await.is_connected() {
        return true;
    }
    match down {
        Some(d) => !d.lock().await.is_connected(),
        None => false,
    }
}

/// Worker: drop both peers but keep listening. The upstream reads EOF at once instead of
/// waiting out its idle ceiling; it re-dials and is accepted on a later step.
async fn drop_worker_peers(
    up: &tokio::sync::Mutex<ActivationServer>,
    down: Option<&tokio::sync::Mutex<ActivationClient>>,
) {
    up.lock().await.disconnect().await;
    if let Some(d) = down {
        d.lock().await.close().await;
    }
}

/// Send RESET down `link`, re-dialing it first if it was dropped. `Ok(true)` when it re-dialed.
async fn send_reset_downstream(
    link: &mut ActivationClient,
    timeout: Duration,
) -> Result<bool, cascadia_transport::TransportError> {
    let redialed = redial_if_disconnected(link, timeout).await?;
    link.send_raw(&(FrameKind::Reset as u32).to_be_bytes())
        .await?;
    Ok(redialed)
}

/// Bridge sync code to an async future.
///
/// Two contexts hit this path:
///
/// * Driver via `ChunkStream::poll_next` — running inside a tokio
///   worker thread polling an async task. Naked `block_on` panics
///   with "Cannot start a runtime from within a runtime"; need
///   `block_in_place` to migrate other tasks off this worker first.
///
/// * Worker via `Runner::run_relay_loop`, dispatched through
///   `tokio::task::spawn_blocking`. Spawn_blocking threads are NOT
///   polling tasks; `Handle::block_on` works directly. Wrapping with
///   `block_in_place` is unnecessary AND expensive on Windows
///   (empirically ~20 ms per call vs ~5–30 µs the docs would suggest;
///   adds ~60 ms per worker frame round-trip with 3 wire I/O calls).
///
/// We dispatch via a thread-local flag managed by [`BlockingContextGuard`].
/// Workers acquire the guard once per `step()` (idempotent within a
/// single thread); the guard is RAII-scoped so the flag never leaks
/// across spawn_blocking thread reuse boundaries.
/// Bridge sync engine code to an async transport future. Thin wrapper
/// around `cascadia_runner::run_async` — the dispatch logic + thread-local
/// guard now live in the runner crate so both engines (ov-dist-spec and
/// sparse-moe) share the same fast path on spawn_blocking threads.
pub(crate) fn run_async_pub<F: std::future::Future>(
    handle: &tokio::runtime::Handle,
    fut: F,
) -> F::Output {
    cascadia_runner::run_async(handle, fut)
}

/// Private alias used by call sites within this file — keeps the
/// existing `run_async(&handle, async move { ... })` ergonomics without
/// every site importing `cascadia_runner::run_async` directly.
fn run_async<F: std::future::Future>(handle: &tokio::runtime::Handle, fut: F) -> F::Output {
    cascadia_runner::run_async(handle, fut)
}

// `BlockingContextGuard` / `BLOCKING_CONTEXT` moved to `cascadia_runner`.
// `Runner::run_relay_loop` enters the guard once per OS thread, so
// engines don't need to acquire it inside `step()` anymore.
pub(crate) use cascadia_runner::BlockingContextGuard;

// -------- pipeline / stage config --------

#[derive(Debug, Deserialize)]
struct PipelineConfig {
    #[allow(dead_code)]
    model_id: String,
    #[serde(default)]
    export_version: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct StageConfig {
    #[serde(default)]
    has_embed: bool,
    #[serde(default)]
    has_head: bool,
    #[serde(default)]
    export_version: Option<String>,
}

fn read_pipeline_config(p: &std::path::Path) -> Result<PipelineConfig, EngineError> {
    let bytes = std::fs::read(p.join("pipeline_config.json"))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| EngineError::InvalidConfig(format!("pipeline_config.json: {e}")))
}

fn read_stage_config(p: &std::path::Path) -> Result<StageConfig, EngineError> {
    let bytes = std::fs::read(p.join("stage_config.json"))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| EngineError::InvalidConfig(format!("stage_config.json: {e}")))
}

fn v5_inputs(
    runtime: &OvRuntime,
) -> Result<std::collections::HashMap<String, String>, EngineError> {
    // One shared resolver across the OV engines (mirrors the Python
    // _v5_inputs()); see runtime::resolve_canonical_inputs.
    crate::runtime::resolve_canonical_inputs(runtime)
}

// -------- MaskedReq (local draft / target wrapper with mask-based rewind) --------

/// Bound on every §8 CAPTURE/RESTORE ack wait — a reply to in-flight work must use a strict
/// deadline, never the transport's ~900 s frame-idle ceiling (capture runs inside
/// `finalize_active` holding the downstream lock; restore runs at admission). Matches
/// ov-runtime's `RESTORE_ACK_TIMEOUT`; every sibling engine bounds these waits.
#[cfg(feature = "kv_coord")]
const KV_ACK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// Cap on a §8 CAPTURE body (recv-side allocation bound). Worst case at `MAX_CAPTURE_TOKENS`
/// (1 Mi): 4 B/token + 8 B/mask-entry + headers ≈ 12 MiB; 16 MiB leaves headroom without
/// letting a corrupt length reserve unbounded memory.
#[cfg(feature = "kv_coord")]
const MAX_CAPTURE_BODY_BYTES: usize = 16 << 20;

pub struct MaskedReq {
    runtime: OvRuntime,
    has_beam: bool,
    valid_mask: Vec<i64>,
    cache_len: usize,
    logical_pos: usize,
    inputs: std::collections::HashMap<String, String>,
    /// A `set_state_blob` has been applied and not yet scrubbed by a rebuild, so the next cold
    /// clear must rebuild the request (see `crate::runtime::clear_ov_state`). Only ever true in
    /// `kv_coord` builds.
    state_restored: bool,
}

#[cfg(feature = "kv_coord")]
impl MaskedReq {
    pub(crate) fn kv_blob(&mut self) -> Option<Vec<u8>> {
        self.runtime.get_state_blob().ok()
    }
    pub(crate) fn kv_restore(&mut self, b: &[u8]) -> bool {
        // Set even on Err: a failed set may have applied PARTIALLY.
        self.state_restored = true;
        self.runtime.set_state_blob(b).is_ok()
    }
    /// Scrub after a `set_state_blob` this turn is abandoning — failed (the request may be
    /// PARTIALLY restored; entries apply as the blob parses) or applied-then-discarded (chain
    /// NAK). `reset_state` cannot clear post-`set_state` residue (see the shim's
    /// `recreate_request` doc), so rebuild the request, then `reset` the host cursors — the
    /// cold reprefill must not run over half the donor's KV.
    pub(crate) fn kv_scrub(&mut self) {
        match self.runtime.recreate_request() {
            Ok(()) => self.state_restored = false,
            Err(e) => {
                self.state_restored = true;
                error!(error = %e, "ov-dist-spec: draft recreate_request scrub failed; KV state may be dirty");
            }
        }
        let _ = self.reset();
    }
    /// After a warm `set_state_blob`, align the host-side cursors to the restored prefix length so
    /// the next `feed` appends the suffix at the right position (mirrors `reset`, but to `len`).
    pub(crate) fn kv_set_pos(&mut self, len: usize) {
        if len + 1 > self.valid_mask.len() {
            self.valid_mask.resize((len + 1) * 2, 1);
        }
        for m in self.valid_mask.iter_mut() {
            *m = 1;
        }
        self.cache_len = len;
        self.logical_pos = len;
    }
    /// Host valid_mask over the live KV ([0..cache_len)): 1=accepted, 0=rejected draft. Feeds
    /// `kv_compact_blob` at capture so the stored blob drops speculative positions.
    pub(crate) fn valid_prefix(&self) -> &[i64] {
        &self.valid_mask[..self.cache_len.min(self.valid_mask.len())]
    }
}

impl MaskedReq {
    pub fn new(runtime: OvRuntime) -> Result<Self, EngineError> {
        let n_inputs = runtime.input_count();
        let mut inputs = std::collections::HashMap::new();
        let mut has_beam = false;
        for canonical in ["input_ids", "attention_mask", "position_ids", "beam_idx"] {
            for idx in 0..n_inputs {
                let aliases = runtime.input_aliases(idx).map_err(map_ov_err)?;
                let primary = runtime.input_name(idx).map_err(map_ov_err)?;
                if aliases
                    .iter()
                    .any(|a| a == canonical || a.contains(canonical))
                {
                    if canonical == "beam_idx" {
                        has_beam = true;
                    }
                    inputs.insert(canonical.to_string(), primary);
                    break;
                }
            }
        }
        Ok(Self {
            runtime,
            has_beam,
            valid_mask: vec![1i64; 4096],
            cache_len: 0,
            logical_pos: 0,
            inputs,
            state_restored: false,
        })
    }

    pub fn reset(&mut self) -> Result<(), EngineError> {
        crate::runtime::clear_ov_state(&mut self.runtime, &mut self.state_restored)?;
        for m in self.valid_mask.iter_mut() {
            *m = 1;
        }
        self.cache_len = 0;
        self.logical_pos = 0;
        Ok(())
    }

    pub fn feed(&mut self, input_ids: &[i64]) -> Result<(Vec<f32>, [usize; 3]), EngineError> {
        let n = input_ids.len();
        let total = self.cache_len + n;
        if total > self.valid_mask.len() {
            let new_size = (total * 2).max(self.valid_mask.len() * 2);
            self.valid_mask.resize(new_size, 1);
        }
        let mut attn = vec![0i64; total];
        attn[..self.cache_len].copy_from_slice(&self.valid_mask[..self.cache_len]);
        for v in attn[self.cache_len..].iter_mut() {
            *v = 1;
        }
        let pos: Vec<i64> = (self.logical_pos as i64..(self.logical_pos + n) as i64).collect();

        let in_ids_name = self
            .inputs
            .get("input_ids")
            .ok_or_else(|| EngineError::Backend("missing input_ids name".into()))?
            .clone();
        let attn_name = self
            .inputs
            .get("attention_mask")
            .ok_or_else(|| EngineError::Backend("missing attention_mask name".into()))?
            .clone();
        let pos_name = self
            .inputs
            .get("position_ids")
            .ok_or_else(|| EngineError::Backend("missing position_ids name".into()))?
            .clone();

        let _ts_setup = std::time::Instant::now();
        self.runtime
            .set_input(
                &in_ids_name,
                ShimDType::I64,
                &[1, n],
                &i64_to_bytes(input_ids),
            )
            .map_err(map_ov_err)?;
        self.runtime
            .set_input(
                &attn_name,
                ShimDType::I64,
                &[1, total],
                &i64_to_bytes(&attn),
            )
            .map_err(map_ov_err)?;
        self.runtime
            .set_input(&pos_name, ShimDType::I64, &[1, n], &i64_to_bytes(&pos))
            .map_err(map_ov_err)?;
        if self.has_beam {
            if let Some(beam_name) = self.inputs.get("beam_idx").cloned() {
                let beam = vec![0i32];
                let mut bytes = Vec::with_capacity(4);
                for v in &beam {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                self.runtime
                    .set_input(&beam_name, ShimDType::I32, &[1], &bytes)
                    .map_err(map_ov_err)?;
            }
        }
        let setup_us = _ts_setup.elapsed().as_micros();
        let _ts_infer = std::time::Instant::now();
        self.runtime.infer().map_err(map_ov_err)?;
        let infer_us = _ts_infer.elapsed().as_micros();
        let _ts_out = std::time::Instant::now();
        let (dtype, shape, bytes) = self.runtime.output(0).map_err(map_ov_err)?;
        let output_us = _ts_out.elapsed().as_micros();
        let _ts_conv = std::time::Instant::now();
        let floats = match dtype {
            ShimDType::F32 => bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>(),
            ShimDType::F16 => f16_bytes_to_f32(&bytes),
            other => {
                return Err(EngineError::Backend(format!(
                    "unexpected output dtype {other:?}"
                )))
            }
        };
        let convert_us = _ts_conv.elapsed().as_micros();
        tracing::debug!(
            n,
            setup_us,
            infer_us,
            output_us,
            convert_us,
            vocab = floats.len(),
            "draft.feed timing"
        );
        self.cache_len += n;
        self.logical_pos += n;
        let mut out_shape = [1, 1, floats.len()];
        if shape.len() == 3 {
            out_shape = [shape[0], shape[1], shape[2]];
        } else if shape.len() == 2 {
            out_shape = [1, shape[0], shape[1]];
        }
        Ok((floats, out_shape))
    }

    pub fn rewind(&mut self, k: usize) {
        if k == 0 {
            return;
        }
        let lo = self.cache_len.saturating_sub(k);
        for i in lo..self.cache_len {
            self.valid_mask[i] = 0;
        }
        self.logical_pos = self.logical_pos.saturating_sub(k);
    }
}

// -------- DistributedMaskedReq (driver-side wrapper for multi-stage target) --------

/// Logits (as f32) and their wire shape from one FORWARD -> LOGITS_RESPONSE round-trip.
type ForwardReply = Result<(Vec<f32>, [usize; 3]), cascadia_transport::TransportError>;

/// Handle to a target.feed network round-trip in flight. Created by
/// `feed_send_async`, awaited by `feed_recv_async`.
///
/// **Drop semantics**: dropping a `TargetSendHandle` without calling
/// `feed_recv_async` (an early return between the two in `spec_decode_greedy`)
/// cancels the round-trip if it has not started writing yet: the task checks
/// `cancelled` once it holds the downstream lock and returns without touching
/// the stream. That lock is what a re-attach holds while it swaps the stream,
/// so an orphan can never put a stale FORWARD on a re-attached stream.
///
/// Not `JoinHandle::abort`: an abort lands at the next await point, which may
/// be mid-frame, and a truncated FORWARD on a live (kept) link desyncs every
/// later exchange. A round-trip that already started writing therefore runs to
/// completion and keeps the link frame-aligned, as it did before.
pub struct TargetSendHandle {
    join: tokio::task::JoinHandle<ForwardReply>,
    cancelled: Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for TargetSendHandle {
    fn drop(&mut self) {
        self.cancelled
            .store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Spawn the driver's FORWARD -> LOGITS_RESPONSE round-trip on `downstream` (the network half of
/// `DistributedMaskedReq::feed_send_async`). `attn` spans the whole `[0, total)` attention window.
fn spawn_forward_round_trip(
    runtime_handle: &tokio::runtime::Handle,
    downstream: Arc<tokio::sync::Mutex<ActivationClient>>,
    logical_pos_start: u32,
    attn: Vec<i64>,
    hidden_shape_wire: [u32; MAX_RANK],
    hidden_f16: Vec<u8>,
) -> TargetSendHandle {
    let total = attn.len();
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let task_cancelled = cancelled.clone();
    let join = runtime_handle.spawn(async move {
        let mut g = downstream.lock().await;
        // Orphaned before it got the lock (see `TargetSendHandle`): nothing written, nothing owed.
        if task_cancelled.load(std::sync::atomic::Ordering::Acquire) {
            return Err(cascadia_transport::TransportError::SocketClosed);
        }
        let mut header = [0u8; 8];
        header[0..4].copy_from_slice(&(FrameKind::Forward as u32).to_be_bytes());
        header[4..8].copy_from_slice(&logical_pos_start.to_be_bytes());
        g.send_raw(&header).await?;
        let attn_tensor =
            WireTensor::new(WireDType::I64, [1, 1, total as u32], i64_to_bytes(&attn));
        g.send(&attn_tensor).await?;
        let hidden_tensor = WireTensor::new(WireDType::F16, hidden_shape_wire, hidden_f16);
        g.send_prefill_hidden(&hidden_tensor).await?;
        let kind_bytes = g.recv_raw(4).await?;
        let kind = u32::from_be_bytes([kind_bytes[0], kind_bytes[1], kind_bytes[2], kind_bytes[3]]);
        if kind != FrameKind::LogitsResponse as u32 {
            return Err(cascadia_transport::TransportError::SocketClosed);
        }
        let (t, _) = g.recv().await?;
        let logits_f32 = match t.dtype {
            WireDType::F32 => t
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>(),
            WireDType::F16 => f16_bytes_to_f32(&t.data),
            _ => return Err(cascadia_transport::TransportError::SocketClosed),
        };
        Ok::<_, cascadia_transport::TransportError>((
            logits_f32,
            [
                t.shape[0] as usize,
                t.shape[1] as usize,
                t.shape[2] as usize,
            ],
        ))
    });
    TargetSendHandle { join, cancelled }
}

pub struct DistributedMaskedReq {
    stage0: OvRuntime,
    stage0_inputs: std::collections::HashMap<String, String>,
    downstream: Arc<tokio::sync::Mutex<ActivationClient>>,
    runtime_handle: tokio::runtime::Handle,
    valid_mask: Vec<i64>,
    cache_len: usize,
    logical_pos: usize,
    // Per-task accumulators — `spec_decode_greedy` resets these at task
    // start so the final `spec_decode timing` line attributes target
    // time correctly between rank-0-side compute and wire (downstream+net).
    pub t_alpha_setup: std::time::Duration,
    pub t_alpha_infer: std::time::Duration,
    pub t_alpha_output: std::time::Duration,
    pub t_wire: std::time::Duration,
    /// A `set_state_blob` has been applied and not yet scrubbed by a rebuild, so the next cold
    /// clear must rebuild the request (see `crate::runtime::clear_ov_state`). Only ever true in
    /// `kv_coord` builds.
    state_restored: bool,
}

#[cfg(feature = "kv_coord")]
impl DistributedMaskedReq {
    pub(crate) fn stage0_blob(&mut self) -> Option<Vec<u8>> {
        self.stage0.get_state_blob().ok()
    }
    pub(crate) fn stage0_restore(&mut self, b: &[u8]) -> bool {
        // Set even on Err: a failed set may have applied PARTIALLY.
        self.state_restored = true;
        self.stage0.set_state_blob(b).is_ok()
    }
    /// Scrub after an abandoned `set_state_blob` (see `MaskedReq::kv_scrub`): rebuild the
    /// stage-0 request — `reset_state` cannot clear post-`set_state` residue — then `reset`,
    /// which also re-broadcasts Reset down the chain.
    pub(crate) fn kv_scrub(&mut self) {
        match self.stage0.recreate_request() {
            Ok(()) => self.state_restored = false,
            Err(e) => {
                self.state_restored = true;
                error!(error = %e, "ov-dist-spec: target recreate_request scrub failed; KV state may be dirty");
            }
        }
        let _ = self.reset();
    }
    /// Align host-side cursors to a restored prefix (see `MaskedReq::kv_set_pos`).
    pub(crate) fn kv_set_pos(&mut self, len: usize) {
        if len + 1 > self.valid_mask.len() {
            self.valid_mask.resize((len + 1) * 2, 1);
        }
        for m in self.valid_mask.iter_mut() {
            *m = 1;
        }
        self.cache_len = len;
        self.logical_pos = len;
    }

    /// Driver valid_mask over the target chain's live KV ([0..cache_len)). Every stage shares the
    /// driver's per-FORWARD attn, so this one mask compacts stage0 locally AND every worker's blob.
    pub(crate) fn valid_prefix(&self) -> &[i64] {
        &self.valid_mask[..self.cache_len.min(self.valid_mask.len())]
    }

    /// §8 CAPTURE: broadcast `(epoch, tokens, valid_mask)` down the target chain; await the aggregate
    /// ACK. The mask lets each worker compact its own padded KV blob (workers hold no mask of their own).
    ///
    /// (Timeout const lives at module level: [`KV_ACK_TIMEOUT`].)
    /// A non-empty `tenant` upgrades the frame to `CaptureV2` so each worker — which never sees the
    /// `GenerationTask` — can tag its own capture with the same namespace.
    pub(crate) fn capture_downstream(
        &mut self,
        epoch: u64,
        tokens: &[i32],
        tenant: &str,
    ) -> Result<(), EngineError> {
        let (kind, body) = if tenant.is_empty() {
            (
                FrameKind::Capture,
                crate::kv_coordination::capture_body_bytes_masked(
                    epoch,
                    tokens,
                    self.valid_prefix(),
                ),
            )
        } else {
            (
                FrameKind::CaptureV2,
                crate::kv_coordination::capture_body_bytes_masked_v2(
                    epoch,
                    tokens,
                    self.valid_prefix(),
                    tenant,
                ),
            )
        };
        let downstream = self.downstream.clone();
        run_async(&self.runtime_handle, async move {
            let mut g = downstream.lock().await;
            g.send_raw(&(kind as u32).to_be_bytes()).await?;
            g.send_raw(&(body.len() as u32).to_be_bytes()).await?;
            g.send_raw(&body).await?;
            // Bounded: a reply to in-flight work must not ride the ~900 s frame-idle ceiling —
            // this runs inside finalize_active holding the downstream lock, so an unbounded wait
            // withholds a finished turn behind a silent peer (every sibling engine bounds this).
            // Close on elapse: the late ack has no sequence number and would pair with the next
            // exchange on a reused connection.
            match tokio::time::timeout(KV_ACK_TIMEOUT, g.recv_raw(4)).await {
                Ok(kb) => {
                    let kb = kb?;
                    if u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]])
                        != FrameKind::CaptureAck as u32
                    {
                        return Err(cascadia_transport::TransportError::SocketClosed);
                    }
                    Ok(())
                }
                Err(_) => {
                    g.close().await;
                    Err(cascadia_transport::TransportError::Io(
                        std::io::Error::other(
                            "capture ack timed out; connection dropped to avoid pairing the late \
                         ack with the next exchange",
                        ),
                    ))
                }
            }
        })
        .map_err(|e| EngineError::Backend(e.to_string()))
    }

    /// §8 RESTORE: broadcast `epoch` (+ the downstream rank's carried blob, if any) down the target
    /// chain; return the all-or-nothing verdict. `carried` is the head-pulled slice for the next rank on
    /// a cross-chain move (empty ⇒ same-chain: the rank restores from its own CAPTURE). Wire: [epoch:8]
    /// [carried_len:8 LE][carried].
    pub(crate) fn restore_downstream(
        &mut self,
        epoch: u64,
        carried: Vec<u8>,
    ) -> Result<bool, EngineError> {
        let downstream = self.downstream.clone();
        run_async(&self.runtime_handle, async move {
            let mut g = downstream.lock().await;
            g.send_raw(&(FrameKind::Restore as u32).to_be_bytes())
                .await?;
            g.send_raw(&epoch.to_le_bytes()).await?;
            g.send_raw(&(carried.len() as u64).to_le_bytes()).await?;
            if !carried.is_empty() {
                g.send_raw(&carried).await?;
            }
            // Bounded + close-on-elapse, same rationale as capture_downstream above — RESTORE
            // runs at admission, so an unbounded wait stalls every warm-hit request.
            match tokio::time::timeout(KV_ACK_TIMEOUT, async {
                let kb = g.recv_raw(4).await?;
                if u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]) != FrameKind::RestoreAck as u32
                {
                    return Err(cascadia_transport::TransportError::SocketClosed);
                }
                let vb = g.recv_raw(1).await?;
                Ok(vb.first() == Some(&1))
            })
            .await
            {
                Ok(r) => r,
                Err(_) => {
                    g.close().await;
                    Err(cascadia_transport::TransportError::Io(
                        std::io::Error::other(
                            "restore ack timed out; connection dropped to avoid pairing the late \
                         ack with the next exchange",
                        ),
                    ))
                }
            }
        })
        .map_err(|e| EngineError::Backend(e.to_string()))
    }
}

impl DistributedMaskedReq {
    pub fn new(
        stage0: OvRuntime,
        downstream: Arc<tokio::sync::Mutex<ActivationClient>>,
        runtime_handle: tokio::runtime::Handle,
    ) -> Result<Self, EngineError> {
        let inputs = v5_inputs(&stage0)?;
        for k in ["input_ids", "attention_mask", "position_ids", "beam_idx"] {
            if !inputs.contains_key(k) {
                return Err(EngineError::Backend(format!(
                    "stage 0 IR is missing v5 input: {k}"
                )));
            }
        }
        Ok(Self {
            stage0,
            stage0_inputs: inputs,
            downstream,
            runtime_handle,
            valid_mask: vec![1i64; 4096],
            cache_len: 0,
            logical_pos: 0,
            t_alpha_setup: std::time::Duration::ZERO,
            t_alpha_infer: std::time::Duration::ZERO,
            t_alpha_output: std::time::Duration::ZERO,
            t_wire: std::time::Duration::ZERO,
            state_restored: false,
        })
    }

    pub fn reset(&mut self) -> Result<(), EngineError> {
        crate::runtime::clear_ov_state(&mut self.stage0, &mut self.state_restored)?;
        let downstream = self.downstream.clone();
        run_async(&self.runtime_handle, async move {
            let mut g = downstream.lock().await;
            send_reset_downstream(&mut g, REDIAL_TIMEOUT).await
        })
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        for v in self.valid_mask.iter_mut() {
            *v = 1;
        }
        self.cache_len = 0;
        self.logical_pos = 0;
        Ok(())
    }

    /// Re-dial the downstream if a failed round dropped it. `Ok(true)` when it dialed.
    #[cfg(feature = "kv_coord")]
    pub(crate) fn redial_downstream(&mut self) -> Result<bool, EngineError> {
        let downstream = self.downstream.clone();
        run_async(&self.runtime_handle, async move {
            let mut g = downstream.lock().await;
            redial_if_disconnected(&mut g, REDIAL_TIMEOUT).await
        })
        .map_err(|e| EngineError::Backend(e.to_string()))
    }

    /// See [`close_link_on_err`].
    fn drop_link_on_err<T>(
        &self,
        res: Result<T, cascadia_transport::TransportError>,
    ) -> Result<T, cascadia_transport::TransportError> {
        let downstream = self.downstream.clone();
        run_async(&self.runtime_handle, async move {
            close_link_on_err(&downstream, res).await
        })
    }

    /// Async-split: does sync rank-0-side stage_0 work then spawns the network
    /// round-trip as a tokio task. Returns a handle the caller awaits via
    /// `feed_recv_async`. Lets the caller do other rank-0 work (next-round
    /// drafts, post-round draft.feed) DURING the downstream wait window.
    /// State (cache_len, logical_pos) is updated on send so back-to-back
    /// `feed_send_async` calls stay consistent.
    pub fn feed_send_async(&mut self, input_ids: &[i64]) -> Result<TargetSendHandle, EngineError> {
        let n = input_ids.len();
        let total = self.cache_len + n;
        if total > self.valid_mask.len() {
            let new_size = (total * 2).max(self.valid_mask.len() * 2);
            self.valid_mask.resize(new_size, 1);
        }
        let mut attn = vec![0i64; total];
        attn[..self.cache_len].copy_from_slice(&self.valid_mask[..self.cache_len]);
        for v in attn[self.cache_len..].iter_mut() {
            *v = 1;
        }
        let pos: Vec<i64> = (self.logical_pos as i64..(self.logical_pos + n) as i64).collect();

        // Run stage 0 locally (synchronous GPU compute).
        let in_ids = self.stage0_inputs.get("input_ids").unwrap().clone();
        let attn_name = self.stage0_inputs.get("attention_mask").unwrap().clone();
        let pos_name = self.stage0_inputs.get("position_ids").unwrap().clone();
        let beam_name = self.stage0_inputs.get("beam_idx").unwrap().clone();
        let _ts = std::time::Instant::now();
        self.stage0
            .set_input(&in_ids, ShimDType::I64, &[1, n], &i64_to_bytes(input_ids))
            .map_err(map_ov_err)?;
        self.stage0
            .set_input(
                &attn_name,
                ShimDType::I64,
                &[1, total],
                &i64_to_bytes(&attn),
            )
            .map_err(map_ov_err)?;
        self.stage0
            .set_input(&pos_name, ShimDType::I64, &[1, n], &i64_to_bytes(&pos))
            .map_err(map_ov_err)?;
        let beam_bytes = 0i32.to_le_bytes().to_vec();
        self.stage0
            .set_input(&beam_name, ShimDType::I32, &[1], &beam_bytes)
            .map_err(map_ov_err)?;
        let setup_us = _ts.elapsed().as_micros();
        let _ts = std::time::Instant::now();
        self.stage0.infer().map_err(map_ov_err)?;
        let infer_us = _ts.elapsed().as_micros();
        let _ts = std::time::Instant::now();
        let (dtype, hidden_shape, hidden_bytes) = self.stage0.output(0).map_err(map_ov_err)?;
        let output_us = _ts.elapsed().as_micros();
        // Pass-through f16 if possible (avoid f16→f32→f16 round-trip).
        let hidden_f16: Vec<u8> = match dtype {
            ShimDType::F32 => {
                let f = hidden_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<_>>();
                f32_to_f16_bytes(&f)
            }
            ShimDType::F16 => hidden_bytes,
            other => {
                return Err(EngineError::Backend(format!(
                    "unexpected stage0 dtype {other:?}"
                )))
            }
        };
        let mut hidden_shape_wire = [1u32; MAX_RANK];
        for (i, d) in hidden_shape.iter().enumerate().take(MAX_RANK) {
            hidden_shape_wire[i] = *d as u32;
        }

        let logical_pos_start = self.logical_pos as u32;
        self.cache_len += n;
        self.logical_pos += n;

        self.t_alpha_setup += std::time::Duration::from_micros(setup_us as u64);
        self.t_alpha_infer += std::time::Duration::from_micros(infer_us as u64);
        self.t_alpha_output += std::time::Duration::from_micros(output_us as u64);

        Ok(spawn_forward_round_trip(
            &self.runtime_handle,
            self.downstream.clone(),
            logical_pos_start,
            attn,
            hidden_shape_wire,
            hidden_f16,
        ))
    }

    /// Block on the network round-trip started by `feed_send_async`.
    pub fn feed_recv_async(
        &mut self,
        handle: TargetSendHandle,
    ) -> Result<(Vec<f32>, [usize; 3]), EngineError> {
        let _ts = std::time::Instant::now();
        let mut handle = handle;
        let result = run_async(&self.runtime_handle, async {
            (&mut handle.join)
                .await
                .map_err(|e| cascadia_transport::TransportError::Io(std::io::Error::other(e)))?
        });
        let wire_us = _ts.elapsed().as_micros();
        self.t_wire += std::time::Duration::from_micros(wire_us as u64);
        self.drop_link_on_err(result)
            .map_err(|e| EngineError::Backend(e.to_string()))
    }

    pub fn feed(&mut self, input_ids: &[i64]) -> Result<(Vec<f32>, [usize; 3]), EngineError> {
        let n = input_ids.len();
        let total = self.cache_len + n;
        if total > self.valid_mask.len() {
            let new_size = (total * 2).max(self.valid_mask.len() * 2);
            self.valid_mask.resize(new_size, 1);
        }
        let mut attn = vec![0i64; total];
        attn[..self.cache_len].copy_from_slice(&self.valid_mask[..self.cache_len]);
        for v in attn[self.cache_len..].iter_mut() {
            *v = 1;
        }
        let pos: Vec<i64> = (self.logical_pos as i64..(self.logical_pos + n) as i64).collect();

        // Run stage 0 locally.
        let in_ids = self.stage0_inputs.get("input_ids").unwrap().clone();
        let attn_name = self.stage0_inputs.get("attention_mask").unwrap().clone();
        let pos_name = self.stage0_inputs.get("position_ids").unwrap().clone();
        let beam_name = self.stage0_inputs.get("beam_idx").unwrap().clone();
        let _ts = std::time::Instant::now();
        self.stage0
            .set_input(&in_ids, ShimDType::I64, &[1, n], &i64_to_bytes(input_ids))
            .map_err(map_ov_err)?;
        self.stage0
            .set_input(
                &attn_name,
                ShimDType::I64,
                &[1, total],
                &i64_to_bytes(&attn),
            )
            .map_err(map_ov_err)?;
        self.stage0
            .set_input(&pos_name, ShimDType::I64, &[1, n], &i64_to_bytes(&pos))
            .map_err(map_ov_err)?;
        let beam_bytes = 0i32.to_le_bytes().to_vec();
        self.stage0
            .set_input(&beam_name, ShimDType::I32, &[1], &beam_bytes)
            .map_err(map_ov_err)?;
        let setup_us = _ts.elapsed().as_micros();
        let _ts = std::time::Instant::now();
        self.stage0.infer().map_err(map_ov_err)?;
        let infer_us = _ts.elapsed().as_micros();
        let _ts = std::time::Instant::now();
        let (dtype, hidden_shape, hidden_bytes) = self.stage0.output(0).map_err(map_ov_err)?;
        let output_us = _ts.elapsed().as_micros();
        let hidden_f32 = match dtype {
            ShimDType::F32 => hidden_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>(),
            ShimDType::F16 => f16_bytes_to_f32(&hidden_bytes),
            other => {
                return Err(EngineError::Backend(format!(
                    "unexpected stage0 dtype {other:?}"
                )))
            }
        };

        let hidden_f16 = f32_to_f16_bytes(&hidden_f32);
        let mut hidden_shape_wire = [1u32; MAX_RANK];
        for (i, d) in hidden_shape.iter().enumerate().take(MAX_RANK) {
            hidden_shape_wire[i] = *d as u32;
        }

        // Send FORWARD to downstream + recv LOGITS_RESPONSE.
        let logical_pos_start = self.logical_pos as u32;
        let downstream = self.downstream.clone();
        let attn_clone = attn.clone();
        let _ts = std::time::Instant::now();
        let _ts_lock = std::time::Instant::now();
        let round = run_async(&self.runtime_handle, async move {
            let mut g = downstream.lock().await;
            // We need raw socket access. The ActivationClient exposes
            // send_raw/recv_raw + send_tensor/recv_tensor; build the
            // FORWARD frame inline (kind+pos via send_raw, then
            // attention_mask + hidden via send_tensor).
            let _ts_send = std::time::Instant::now();
            let mut header = [0u8; 8];
            header[0..4].copy_from_slice(&(FrameKind::Forward as u32).to_be_bytes());
            header[4..8].copy_from_slice(&logical_pos_start.to_be_bytes());
            g.send_raw(&header).await?;
            let attn_tensor = WireTensor::new(
                WireDType::I64,
                [1, 1, total as u32],
                i64_to_bytes(&attn_clone),
            );
            g.send(&attn_tensor).await?;
            let hidden_tensor = WireTensor::new(WireDType::F16, hidden_shape_wire, hidden_f16);
            g.send_prefill_hidden(&hidden_tensor).await?;
            let send_dur = _ts_send.elapsed();

            // Read LOGITS_RESPONSE.
            let _ts_kind = std::time::Instant::now();
            let kind_bytes = g.recv_raw(4).await?;
            let recv_kind_dur = _ts_kind.elapsed();
            let kind =
                u32::from_be_bytes([kind_bytes[0], kind_bytes[1], kind_bytes[2], kind_bytes[3]]);
            if kind != FrameKind::LogitsResponse as u32 {
                return Err(cascadia_transport::TransportError::SocketClosed);
            }
            let _ts_payload = std::time::Instant::now();
            let (t, _) = g.recv().await?;
            let recv_payload_dur = _ts_payload.elapsed();
            let _ts_conv = std::time::Instant::now();
            let logits_f32 = match t.dtype {
                WireDType::F32 => t
                    .data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect::<Vec<_>>(),
                WireDType::F16 => f16_bytes_to_f32(&t.data),
                _ => return Err(cascadia_transport::TransportError::SocketClosed),
            };
            let convert_dur = _ts_conv.elapsed();
            tracing::debug!(
                recv_kind_us = recv_kind_dur.as_micros() as u64,
                recv_payload_us = recv_payload_dur.as_micros() as u64,
                convert_us = convert_dur.as_micros() as u64,
                payload_bytes = t.data.len(),
                "driver recv breakdown"
            );
            let recv_dur = _ts_send.elapsed() - send_dur;
            Ok::<_, cascadia_transport::TransportError>((
                logits_f32,
                [
                    t.shape[0] as usize,
                    t.shape[1] as usize,
                    t.shape[2] as usize,
                ],
                send_dur,
                recv_dur,
            ))
        });
        let (logits, _logits_shape, send_d, recv_d) = self
            .drop_link_on_err(round)
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let t_lock = _ts_lock.elapsed();
        let wire_us = _ts.elapsed().as_micros();
        let (t_send, t_recv) = (send_d, recv_d);
        tracing::debug!(
            wire_us,
            send_us = t_send.as_micros() as u64,
            recv_us = t_recv.as_micros() as u64,
            lock_us = t_lock.as_micros() as u64,
            "wire breakdown"
        );
        tracing::debug!(
            n = n,
            setup_us,
            infer_us,
            output_us,
            wire_us,
            "target.feed timing"
        );

        // Per-task accumulators for the spec_decode summary line.
        self.t_alpha_setup += std::time::Duration::from_micros(setup_us as u64);
        self.t_alpha_infer += std::time::Duration::from_micros(infer_us as u64);
        self.t_alpha_output += std::time::Duration::from_micros(output_us as u64);
        self.t_wire += std::time::Duration::from_micros(wire_us as u64);

        self.cache_len += n;
        self.logical_pos += n;
        let s3 = if hidden_shape.len() == 3 {
            [hidden_shape[0], hidden_shape[1], hidden_shape[2]]
        } else if hidden_shape.len() == 2 {
            [1, hidden_shape[0], hidden_shape[1]]
        } else {
            [1, 1, hidden_f32.len()]
        };
        let _ = s3;
        Ok((
            logits,
            [_logits_shape[0], _logits_shape[1], _logits_shape[2]],
        ))
    }

    pub fn rewind(&mut self, k: usize) {
        if k == 0 {
            return;
        }
        let lo = self.cache_len.saturating_sub(k);
        for i in lo..self.cache_len {
            self.valid_mask[i] = 0;
        }
        self.logical_pos = self.logical_pos.saturating_sub(k);
    }
}

// -------- spec_decode loop --------

#[derive(Debug, Default, Clone)]
pub struct SpecDecodeStats {
    pub n_steps: u32,
    pub total_drafts: u32,
    pub total_accepted: u32,
}

impl SpecDecodeStats {
    pub fn accept_rate(&self) -> f32 {
        if self.total_drafts == 0 {
            0.0
        } else {
            self.total_accepted as f32 / self.total_drafts as f32
        }
    }
}

/// Feed `ids` through the target chain in `PREFILL_SPAN` pieces; returns the last logits row.
fn target_prefill(target: &mut DistributedMaskedReq, ids: &[i64]) -> Result<Vec<f32>, EngineError> {
    let mut last = Vec::new();
    for span in prefill_spans(ids.len(), PREFILL_SPAN) {
        let (logits, shape) = target.feed(&ids[span])?;
        let vocab = shape[2];
        if vocab == 0 || logits.len() < vocab {
            return Err(EngineError::Backend(format!(
                "ov-dist-spec: prefill reply has {} logits for vocab {vocab}",
                logits.len()
            )));
        }
        last = logits[logits.len() - vocab..].to_vec();
    }
    if last.is_empty() {
        return Err(EngineError::Backend("ov-dist-spec: empty prefill".into()));
    }
    Ok(last)
}

/// Feed `ids` to the draft in `PREFILL_SPAN` pieces (bounds its f32 output copy).
fn draft_prefill(draft: &mut MaskedReq, ids: &[i64]) -> Result<(), EngineError> {
    for span in prefill_spans(ids.len(), PREFILL_SPAN) {
        draft.feed(&ids[span])?;
    }
    Ok(())
}

/// Run greedy speculative decoding to completion, accumulating tokens.
/// Mirrors `spec_decode_greedy_stream` from the Python port. Returns the
/// list of generated token ids.
pub fn spec_decode_greedy(
    target: &mut DistributedMaskedReq,
    draft: &mut MaskedReq,
    prompt_ids: &[i64],
    max_tokens: usize,
    k: usize,
    stats: &mut SpecDecodeStats,
) -> Result<Vec<i64>, EngineError> {
    let mut out: Vec<i64> = Vec::new();
    let mut t_target = std::time::Duration::ZERO;
    let mut t_draft = std::time::Duration::ZERO;
    let t_total = std::time::Instant::now();
    target.reset()?;
    target.t_alpha_setup = std::time::Duration::ZERO;
    target.t_alpha_infer = std::time::Duration::ZERO;
    target.t_alpha_output = std::time::Duration::ZERO;
    target.t_wire = std::time::Duration::ZERO;
    draft.reset()?;

    let _ts = std::time::Instant::now();
    let last_row = target_prefill(target, prompt_ids)?;
    t_target += _ts.elapsed();
    let _ts = std::time::Instant::now();
    draft_prefill(draft, prompt_ids)?;
    t_draft += _ts.elapsed();

    let first = argmax(&last_row) as i64;
    out.push(first);
    if out.len() >= max_tokens {
        return Ok(out);
    }

    let mut prev_correction = first;
    let _ts = std::time::Instant::now();
    let (d_logits, d_shape) = draft.feed(&[first])?;
    t_draft += _ts.elapsed();
    let dv = d_shape[2];
    let mut d_last_logit: Vec<f32> = d_logits[d_logits.len() - dv..].to_vec();

    while out.len() < max_tokens {
        stats.n_steps += 1;

        let mut drafts: Vec<i64> = vec![argmax(&d_last_logit) as i64];
        for _i in 1..k {
            if out.len() + drafts.len() >= max_tokens {
                break;
            }
            let prev = *drafts.last().unwrap();
            let _ts = std::time::Instant::now();
            let (l, sh) = draft.feed(&[prev])?;
            t_draft += _ts.elapsed();
            let dv2 = sh[2];
            drafts.push(argmax(&l[l.len() - dv2..]) as i64);
        }
        let d_advanced = drafts.len() - 1;
        stats.total_drafts += drafts.len() as u32;

        // Verify [prev_correction, drafts...] — ASYNC SPLIT.
        // Send target verify (rank-0 stage_0 sync, then spawn network task).
        // While the downstream rank computes stage_1 (~43ms), do the SPECULATIVE first
        // half of post-round draft work: draft.feed(drafts.last()) is needed
        // in the all-accepted case anyway. If speculation is wrong (some
        // drafts rejected), we'll rewind the draft state.
        let mut verify = Vec::with_capacity(drafts.len() + 1);
        verify.push(prev_correction);
        verify.extend_from_slice(&drafts);
        let _ts = std::time::Instant::now();
        let target_handle = target.feed_send_async(&verify)?;

        // Speculative draft.feed during target wait. Saves ~draft.feed time
        // when all K drafts are accepted (joint = p_single^K). For K=1 with
        // p=0.8 this is 80% beneficial; for K=3 with p=0.6 it's ~22%.
        // Cost when wrong: extra rewind (~free, just decrements counter).
        let speculative_draft_done = if !drafts.is_empty() {
            let _ts_d = std::time::Instant::now();
            let last_draft = *drafts.last().unwrap();
            let (l, sh) = draft.feed(&[last_draft])?;
            t_draft += _ts_d.elapsed();
            let dv = sh[2];
            // Save the would-be d_last_logit if all accepted
            Some(l[l.len() - dv..].to_vec())
        } else {
            None
        };

        // Now block on target.
        let (t_logits, t_shape) = target.feed_recv_async(target_handle)?;
        t_target += _ts.elapsed();
        check_verify_rows(t_shape, t_logits.len(), verify.len())?;
        let v = t_shape[2];
        let mut t_greedy = Vec::with_capacity(verify.len());
        for i in 0..verify.len() {
            let row = &t_logits[i * v..(i + 1) * v];
            t_greedy.push(argmax(row) as i64);
        }

        // Acceptance
        let mut accepted = 0;
        for i in 0..drafts.len() {
            if t_greedy[i] == drafts[i] {
                accepted += 1;
            } else {
                break;
            }
        }
        stats.total_accepted += accepted as u32;

        let correction = if accepted < drafts.len() {
            t_greedy[accepted]
        } else {
            t_greedy[drafts.len()]
        };

        for &t in drafts[..accepted]
            .iter()
            .chain(std::iter::once(&correction))
        {
            if out.len() >= max_tokens {
                break;
            }
            out.push(t);
        }

        target.rewind(drafts.len() - accepted);

        // Draft rewind / catch-up — RECONCILE WITH SPECULATION
        if accepted == drafts.len() {
            // ALL ACCEPTED — speculative draft.feed(drafts.last()) was correct.
            // Skip the redundant draft.feed and use cached d_last_logit if we have it,
            // OR just compute draft.feed(correction).
            let _ts = std::time::Instant::now();
            let (l, sh) = draft.feed(&[correction])?;
            t_draft += _ts.elapsed();
            let dv = sh[2];
            d_last_logit = l[l.len() - dv..].to_vec();
            let _ = speculative_draft_done; // discard saved logit
        } else {
            // Speculation wrong: drafts.last() wasn't on the accepted path.
            // Rewind 1 (for the speculative draft.feed) + (d_advanced - accepted)
            // for the rejected drafts already in cache.
            let total_rewind = 1 + d_advanced - accepted;
            draft.rewind(total_rewind);
            let _ts = std::time::Instant::now();
            let (l, sh) = draft.feed(&[correction])?;
            t_draft += _ts.elapsed();
            let dv = sh[2];
            d_last_logit = l[l.len() - dv..].to_vec();
        }
        prev_correction = correction;
    }

    let total = t_total.elapsed();
    let other = total.saturating_sub(t_target).saturating_sub(t_draft);
    info!(
        target_ms = t_target.as_millis() as u64,
        draft_ms = t_draft.as_millis() as u64,
        other_ms = other.as_millis() as u64,
        total_ms = total.as_millis() as u64,
        // Per-task target.feed breakdown:
        // alpha_setup (set_input) + alpha_infer (stage_0 GPU compute)
        // + alpha_output (read stage_0 output) + wire (send +
        // downstream stage_1 + recv).
        target_alpha_setup_ms = target.t_alpha_setup.as_millis() as u64,
        target_alpha_infer_ms = target.t_alpha_infer.as_millis() as u64,
        target_alpha_output_ms = target.t_alpha_output.as_millis() as u64,
        target_wire_ms = target.t_wire.as_millis() as u64,
        "spec_decode timing"
    );
    Ok(out)
}

// -------- Driver-side Engine + Builder --------

/// In-flight spec-decode state. The whole spec_decode_greedy loop is
/// rebuilt into a per-`step()` state machine so the engine emits one
/// chunk per spec round (1 + accepted-drafts tokens at a time) instead
/// of buffering all output and emitting one giant final chunk.
struct ActiveSpec {
    task: GenerationTask,
    /// Issue-34: the prompt tokens (capture key = prompt ++ out). `kv_coord` only.
    #[cfg(feature = "kv_coord")]
    prompt_ids: Vec<i64>,
    /// The prompt's token count as sent (resume ids included), for the first
    /// and the final chunk.
    prompt_tokens: u32,
    /// Accumulated accepted tokens (including the first sampled token;
    /// preceded by the resume seed on a resumed turn).
    out: Vec<i64>,
    /// Option B: length of the resume-seed prefix at the front of `out` (0 when
    /// not resuming). Unconditional (not `kv_coord`-gated) so both builds see
    /// the same `ActiveSpec` layout; used to keep the kv-capture key from
    /// double-counting the resume ids (they're already in `prompt_ids`).
    #[cfg_attr(not(feature = "kv_coord"), allow(dead_code))]
    resume_seed_len: usize,
    /// Cumulative byte-length of the detokenized text emitted so far.
    /// Used to compute the streaming delta on each step.
    /// Bytes already handed to the client (see `decode_delta`).
    emitted: Vec<u8>,
    /// Token id that became the "always-accepted" prefix for the next
    /// verify call (i.e. the correction from the previous round, or
    /// the first sampled token on the very first round).
    prev_correction: i64,
    /// Last draft logits (so we can argmax for the next round's first
    /// draft without re-feeding draft).
    d_last_logit: Vec<f32>,
    stats: SpecDecodeStats,
    /// Whether we already emitted the first sampled token's chunk.
    initialized: bool,
    /// The grammar matcher of a structured-output task, advanced over every
    /// token in `out`. `None` for every other task (unmasked path).
    grammar: Option<GrammarMask>,
    /// A grammar task that already ends on its first token.
    first_end: Option<MaskedEnd>,
}

/// A queued task with its grammar compiled at submit.
struct PendingSpec {
    task: GenerationTask,
    grammar: Option<CompiledGrammar>,
}

/// The non-final chunk for `active`'s first sampled token.
fn first_token_chunk(token: i64, text: String, active: &ActiveSpec) -> Chunk {
    Chunk {
        task_id: active.task.task_id.clone(),
        token_id: token,
        text,
        is_final: false,
        logprobs: None,
        n_tokens: Some(1),
        // The first chunk carries the prompt count (as sent,
        // resume ids included), as the final one does.
        prompt_tokens: Some(active.prompt_tokens),
        completion_tokens: None,
        error: None,
        invalid_request: false,
        grammar_dropped: false,
        token_ids: Vec::new(),
        decision_logits: None,
        warm_prefix: None,
        finish_reason: None,
    }
}

pub struct OvDistSpecEngine {
    target: DistributedMaskedReq,
    draft: MaskedReq,
    tokenizer: Arc<Tokenizer>,
    /// The model's window, which `submit` refuses a longer prompt against.
    prompt_window: Option<u32>,
    /// Tool-call marker tokens decoded as text (Gemma 4); empty for other
    /// vocabularies. See `decode_keep`.
    tool_markers: Vec<(u32, String)>,
    /// All EOS token ids configured for the model. Generation truncates
    /// at the first token that matches ANY of these.
    eos_token_ids: Vec<u32>,
    /// Builds structured-output grammars for this tokenizer; `Err` holds why
    /// it couldn't be built (structured-output tasks are then refused).
    grammar_factory: structured::LazyGrammarFactory,
    k: usize,
    pending: Vec<PendingSpec>,
    active: Option<ActiveSpec>,
    /// Issue-34: opaque KV blob cache + a stable model id (the target pipeline dir) for the
    /// coordination-plane fingerprint. `kv_coord` only.
    #[cfg(feature = "kv_coord")]
    kv: crate::kv_coordination::OvKvCache,
    /// Lock-free holder mirror of `kv` so a busy driver still answers cross-chain pulls.
    #[cfg(feature = "kv_coord")]
    kv_share: crate::kv_coordination::SharedKvCache,
    #[cfg(feature = "kv_coord")]
    kv_model_id: String,
}

impl Engine for OvDistSpecEngine {
    fn warmup(&mut self) {
        // Run a tiny spec-decode round to pre-pay the cold OV initialization
        // cost (kernel JIT, compiled-blob load, plugin first-touch).
        // Mirrors Python's `OvDistributedSpecEngine.warmup()` which does
        // `list(spec_decode_greedy_stream(target, draft, "Hi" tokens, max=2, k))`.
        // Without this the first user task pays ~700 ms of cold-init cost
        // and Rust shows up as 23% slower than Python in micro-benchmarks
        // even though the steady-state per-token cost is the same.
        let enc = match self.tokenizer.encode("Hi", false) {
            Ok(e) => e,
            Err(err) => {
                warn!(error = %err, "ov-dist-spec warmup tokenize failed");
                return;
            }
        };
        let prompt_ids: Vec<i64> = enc.get_ids().iter().map(|&u| u as i64).collect();
        let mut stats = SpecDecodeStats::default();
        match spec_decode_greedy(
            &mut self.target,
            &mut self.draft,
            &prompt_ids,
            2,
            self.k,
            &mut stats,
        ) {
            Ok(_) => info!(k = self.k, "ov-dist-spec warmup ok"),
            Err(err) => warn!(error = %err, "ov-dist-spec warmup failed"),
        }
    }

    fn submit(&mut self, mut task: GenerationTask) -> EngineResult<()> {
        if self.pending.iter().any(|p| p.task.task_id == task.task_id)
            || self
                .active
                .as_ref()
                .is_some_and(|s| s.task.task_id == task.task_id)
        {
            return Ok(());
        }
        if self.pending.len() >= MAX_PENDING_TASKS {
            warn!(
                queued = self.pending.len(),
                cap = MAX_PENDING_TASKS,
                "ov-dist-spec: pending queue at cap; rejecting task"
            );
            return Err(EngineError::QueueFull {
                queued: self.pending.len(),
                cap: MAX_PENDING_TASKS,
            });
        }
        crate::refuse_over_model_window(
            Some(&self.tokenizer),
            &task.prompt,
            self.prompt_window,
            task.resume_ids().map_or(0, <[i32]>::len),
        )?;
        let grammar = self
            .grammar_factory
            .admit(Some(&self.tokenizer), &mut task)?;
        structured::log_grammar_warnings("ov-dist-spec", &task.task_id, grammar.as_ref());
        self.pending.push(PendingSpec { task, grammar });
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        // Step-wise driver (rank 0): drop the queued task and clear the active
        // speculation so step() stops verifying rounds for it. The next
        // admission's reset re-syncs the worker downstream.
        self.pending.retain(|p| &p.task.task_id != task_id);
        if self
            .active
            .as_ref()
            .is_some_and(|a| &a.task.task_id == task_id)
        {
            self.active = None;
        }
    }

    /// Issue #76: replace the dead downstream stream on the live driver and return to a clean
    /// between-requests state without reloading weights. The driver has no upstream, so only a
    /// `downstream` replacement is valid; pipeline-only, so any EP link in `links` is rejected by
    /// `check_reattach_streams`.
    fn reattach_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        // Validate before touching anything (PeerRejected => engine untouched; the runner does not
        // fence on it). Head: no upstream, one downstream.
        cascadia_engine::check_reattach_streams(
            cascadia_engine::LinkShape::pipeline(false, true),
            &links,
        )?;
        let cascadia_engine::StreamLinks { downstream, .. } = links;
        // Unreachable after the check above; still pre-swap, so PeerRejected is truthful.
        let downstream = downstream.ok_or_else(|| {
            EngineError::PeerRejected("reattach: the driver needs a downstream stream".into())
        })?;

        // Swap the stream inside the Arc the engine already holds (`DistributedMaskedReq` and any
        // orphan `feed_send_async` task share this clone). Locking waits out an orphan that is
        // mid-round-trip; an orphan that had not started yet is cancelled by
        // `TargetSendHandle`'s drop and never writes on the fresh stream. Use the stored runtime
        // handle, the one every other transport call in this engine goes through: `run_async`
        // picks `block_in_place` or a bare `block_on` from the calling thread, and
        // `Handle::current()` would panic if an embedder drove this from a non-runtime thread.
        let handle = self.target.runtime_handle.clone();
        let ds = self.target.downstream.clone();
        run_async(&handle, cascadia_transport::attach_client(&ds, downstream));

        // Clean between-requests state: drop any active speculation, then reset stage-0 KV +
        // host cursors and broadcast RESET on the freshly attached stream. Any failure here is
        // post-swap, so reset() returns Backend (never PeerRejected) and the runner fences until a
        // retry with fresh streams; the next cold admission (`start_task`) re-sends RESET as a
        // backstop.
        self.active = None;
        self.target.reset()?;
        Ok(())
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        // ---- Activate next pending task (one-time prompt feed + first sample).
        if self.active.is_none() {
            if self.pending.is_empty() {
                return Ok(Vec::new());
            }
            let PendingSpec { task, grammar } = self.pending.remove(0);
            let enc = match self.tokenizer.encode(task.prompt.clone(), false) {
                Ok(e) => e,
                Err(e) => {
                    warn!(error = %e, "tokenize failed");
                    let task_id = task.task_id.clone();
                    let c = Chunk::error(task.task_id, format!("tokenize failed: {e}"));
                    return Ok(vec![(task_id, c)]);
                }
            };
            let mut prompt_ids: Vec<i64> = enc.get_ids().iter().map(|&u| u as i64).collect();
            // Option B forced-prefix resume: append the already-emitted assistant
            // tokens after the rendered prompt (concat, not replace) — flows into
            // BOTH the draft and target prefill via start_task's shared feed_ids.
            // No-op when not resuming (`resume_ids()` normalizes `Some([])` too).
            let resume = task.resume_ids().map(<[i32]>::to_vec);
            if let Some(r) = resume.as_deref() {
                // Peer-supplied indices reach native OV prefill — bound them first.
                let vocab = crate::resume_vocab_bound(&self.tokenizer);
                if let Err(e) = cascadia_types::validate_resume_ids(r, Some(vocab)) {
                    let task_id = task.task_id.clone();
                    let c = Chunk::error(task.task_id, format!("invalid resume prefix: {e}"));
                    return Ok(vec![(task_id, c)]);
                }
                // Exhausted budget (prefix >= max_tokens): finish Length with ZERO
                // new tokens BEFORE start_task — start_task unconditionally samples
                // and pushes the first token, which would overshoot the budget.
                if r.len() >= task.max_tokens.max(1) as usize {
                    let mut c = Chunk::final_marker(task.task_id.clone(), "");
                    c.n_tokens = Some(0);
                    c.finish_reason = Some(cascadia_types::FinishReason::Length);
                    return Ok(vec![(task.task_id.clone(), c)]);
                }
            }
            cascadia_types::append_resume_ids(&mut prompt_ids, resume.as_deref());
            info!(
                task = %task.task_id,
                prompt_tokens = prompt_ids.len(),
                k = self.k,
                "ov-dist-spec task active"
            );

            let task_id = task.task_id.clone();
            match self.start_task(task, grammar, &prompt_ids) {
                Ok(active) => self.active = Some(active),
                Err(e) => {
                    warn!(task = %task_id, error = %e, "ov-dist-spec start failed");
                    let c = Chunk::error(task_id.clone(), format!("start failed: {e}"));
                    return Ok(vec![(task_id, c)]);
                }
            }
        }

        // ---- Drive one spec round (or emit the first-token chunk).
        let active = self.active.as_mut().expect("just-set above");
        let task_id = active.task.task_id.clone();
        let max_tokens = active.task.max_tokens.max(1) as usize;

        // First step after init: emit a chunk for the first sampled token.
        let chunks = if !active.initialized {
            active.initialized = true;
            // If the first token already hits max_tokens or EOS, finalize now.
            // Decided before decoding: it is what makes this the terminal read,
            // which tells decode_delta whether it may hold anything back.
            // Option B: resume seeds a prefix ahead of the freshly sampled token,
            // so the newly sampled token is `out.last()`, not `out[0]` — checking
            // `out[0]` would test a RESUMED token for EOS and finalize instantly.
            // `out` is seeded + first-sample-pushed before this runs; an
            // empty vec is a broken invariant, and silently reading token 0
            // here would test a fabricated id for EOS.
            let first_new = *active.out.last().expect("out seeded before init step");
            let hit_eos = self.eos_token_ids.contains(&(first_new as u32));
            // A grammar task also ends on a clean grammar finish, and says why.
            let grammar_end = active.grammar.as_ref().and(
                active
                    .first_end
                    .or((active.out.len() >= max_tokens).then_some(MaskedEnd::Budget)),
            );
            let finished = active.out.len() >= max_tokens || hit_eos || grammar_end.is_some();
            let new_text = decode_delta(
                &self.tokenizer,
                &active.out,
                &mut active.emitted,
                !finished,
                &self.tool_markers,
            );
            if finished {
                self.draft.rewind(FIRST_TOKEN_FINISH_DRAFT_REWIND);
                let reason = grammar_end.map(MaskedEnd::finish_reason);
                self.finish_task(task_id.clone(), new_text, 1, reason)
            } else {
                vec![(task_id, first_token_chunk(first_new, new_text, active))]
            }
        } else {
            // Subsequent steps: do one full spec round.
            match self.do_one_round(max_tokens) {
                Err(e) => {
                    warn!(task = %task_id, error = %e, "ov-dist-spec round failed");
                    // Surface, don't `finish_task`: finishing turns a dead-peer transport
                    // error into a clean `[DONE]`, so the client gets a truncated answer
                    // presented as complete and issue-34's splicer — which only triggers on
                    // a surfaced error — never fires. Clearing `active` first (as runtime.rs
                    // does) keeps a stale task from wedging the next `submit()`.
                    // `for_task` is load-bearing: an unattributed Err from step() makes the
                    // runner fail whichever queued stream happened to poll, while THIS
                    // task's stream hangs with nothing further (review finding).
                    self.active = None;
                    return Err(e.for_task(task_id));
                }
                Ok(RoundResult {
                    delta,
                    finished,
                    n_tokens,
                    token_ids,
                    finish_reason,
                }) => {
                    if finished {
                        self.finish_task(task_id, delta, n_tokens, finish_reason)
                    } else {
                        let active_ref = self.active.as_ref().unwrap();
                        let last_id = *active_ref.out.last().unwrap_or(&0);
                        vec![(
                            task_id.clone(),
                            Chunk {
                                task_id,
                                token_id: last_id,
                                text: delta,
                                is_final: false,
                                logprobs: None,
                                n_tokens: Some(n_tokens),
                                prompt_tokens: None,
                                completion_tokens: None,
                                error: None,
                                invalid_request: false,
                                token_ids,
                                decision_logits: None,
                                warm_prefix: None,
                                grammar_dropped: false,
                                finish_reason: None,
                            },
                        )]
                    }
                }
            }
        };
        Ok(chunks)
    }

    #[cfg(feature = "kv_coord")]
    fn kv_coordination(&mut self) -> Option<&mut dyn cascadia_engine::KvCoordination> {
        Some(self)
    }

    #[cfg(feature = "kv_coord")]
    fn kv_holder(&self) -> Option<std::sync::Arc<dyn cascadia_engine::KvSnapshotHolder>> {
        Some(std::sync::Arc::new(crate::kv_coordination::OvKvHolder {
            cache: std::sync::Arc::clone(&self.kv_share),
            // Same fp the engine advertises via `model_fingerprint()` (model-level; see kv_fingerprint).
            model_fp: self.kv_fingerprint(),
        }))
    }
}

/// Append one round's accepted drafts and its correction to `out`, stopping at EOS (not
/// appended) or at `max_tokens`. Returns `(hit_eos, hit_max)`. `hit_max` is also set when the
/// round fills `out` to exactly `max_tokens`: otherwise the task would run one more round that
/// emits nothing but still feeds the target, leaving its KV deeper than `prompt ++ out` (and a
/// capture of the turn unusable for warm resume).
fn push_round_tokens(
    out: &mut Vec<i64>,
    accepted_drafts: &[i64],
    correction: i64,
    max_tokens: usize,
    eos_token_ids: &[u32],
) -> (bool, bool) {
    let mut hit_eos = false;
    let mut hit_max = false;
    for &t in accepted_drafts.iter().chain(std::iter::once(&correction)) {
        if out.len() >= max_tokens {
            hit_max = true;
            break;
        }
        if eos_token_ids.contains(&(t as u32)) {
            hit_eos = true;
            break;
        }
        out.push(t);
    }
    if !hit_eos && out.len() >= max_tokens {
        hit_max = true;
    }
    (hit_eos, hit_max)
}

/// One round's result: whether it ends the task, and how both models' KV is rewound.
#[derive(Debug, PartialEq, Eq)]
struct RoundOutcome {
    hit_eos: bool,
    hit_max: bool,
    rewinds: RoundRewinds,
}

/// Settle a round of `n_drafts` drafts whose first `accepted_drafts.len()` the target accepted:
/// append them and the correction to `out` (`push_round_tokens`), then size the rewinds on the
/// accepted drafts that were actually appended. An accepted draft that is EOS stops the append,
/// so the drafts from it on are dropped from both models too: the target then ends at exactly
/// the length of `prompt ++ out`, which a capture of the turn is keyed on.
fn settle_round(
    out: &mut Vec<i64>,
    n_drafts: usize,
    accepted_drafts: &[i64],
    correction: i64,
    max_tokens: usize,
    eos_token_ids: &[u32],
) -> RoundOutcome {
    let before = out.len();
    let (hit_eos, hit_max) =
        push_round_tokens(out, accepted_drafts, correction, max_tokens, eos_token_ids);
    let kept = (out.len() - before).min(accepted_drafts.len());
    RoundOutcome {
        hit_eos,
        hit_max,
        rewinds: round_rewinds(n_drafts, kept),
    }
}

/// The KV rewinds after one spec round (see `do_one_round`).
#[derive(Debug, PartialEq, Eq)]
struct RoundRewinds {
    /// Positions to drop from the target: it was fed `[prev_correction, drafts..]` and keeps
    /// `prev_correction` plus the `kept` drafts.
    target: usize,
    /// Positions to drop from the draft, which fed every draft but the last (that one came from
    /// the previous logits).
    draft: usize,
    /// How many drafts the draft model fed this round (`n_drafts - 1`).
    draft_fed: usize,
    /// All drafts were kept: the last one was never fed to the draft, so a round that continues
    /// feeds it before the correction (and nothing is rewound).
    feed_last_draft: bool,
}

/// Rewinds for a round of `n_drafts` drafts (at least one) of which the first `kept` were
/// accepted AND appended to `out`. `kept` is below the accepted count when an accepted draft is
/// EOS (the EOS and the drafts after it are dropped from both models, so the target ends at the
/// cache key's length). The target ends one short of `prompt ++ out` (the correction is not fed
/// yet) or level with it when the correction was not appended; the draft ends level with the
/// target, or one behind it when every draft was kept.
fn round_rewinds(n_drafts: usize, kept: usize) -> RoundRewinds {
    debug_assert!(n_drafts >= 1 && kept <= n_drafts);
    let draft_fed = n_drafts - 1;
    let (draft, feed_last_draft) = match draft_fed.checked_sub(kept) {
        Some(rewind) => (rewind, false),
        None => (0, true),
    };
    RoundRewinds {
        target: n_drafts - kept,
        draft,
        draft_fed,
        feed_last_draft,
    }
}

/// A task that finishes on its first token (`max_tokens` 1, a resume seed reaching the budget,
/// or a first token that is EOS): `start_task` fed that token to the draft but not to the target,
/// so the draft drops it again to sit level with the target for a capture of the turn.
const FIRST_TOKEN_FINISH_DRAFT_REWIND: usize = 1;

/// What a spec round does to a model. A trait only so that tests can drive
/// `OvDistSpecEngine::run_round` with scripted models.
trait RoundModel {
    fn feed(&mut self, input_ids: &[i64]) -> Result<(Vec<f32>, [usize; 3]), EngineError>;
    fn rewind(&mut self, k: usize);
}

impl RoundModel for MaskedReq {
    fn feed(&mut self, input_ids: &[i64]) -> Result<(Vec<f32>, [usize; 3]), EngineError> {
        MaskedReq::feed(self, input_ids)
    }
    fn rewind(&mut self, k: usize) {
        MaskedReq::rewind(self, k)
    }
}

impl RoundModel for DistributedMaskedReq {
    fn feed(&mut self, input_ids: &[i64]) -> Result<(Vec<f32>, [usize; 3]), EngineError> {
        DistributedMaskedReq::feed(self, input_ids)
    }
    fn rewind(&mut self, k: usize) {
        DistributedMaskedReq::rewind(self, k)
    }
}

struct RoundResult {
    delta: String,
    finished: bool,
    /// How many model tokens this round added to `out`. Used to fill
    /// Chunk::n_tokens so downstream tok/s metrics stay accurate when
    /// each chunk carries multiple tokens (1..=K+1).
    n_tokens: u32,
    /// The token ids added to `out` this round, in order (accepted drafts
    /// plus the correction). Surfaced via `Chunk::token_ids` so a dist-spec
    /// multi-token chunk can serve as a resume source.
    token_ids: Vec<i64>,
    /// Set by grammar tasks only; `None` keeps the final chunk as before.
    finish_reason: Option<FinishReason>,
}

impl OvDistSpecEngine {
    /// Initial setup for a new task: reset target+draft, feed the prompt,
    /// sample the first token (always-accepted), and prime the draft for
    /// the first round.
    fn start_task(
        &mut self,
        mut task: GenerationTask,
        grammar: Option<CompiledGrammar>,
        prompt_ids: &[i64],
    ) -> Result<ActiveSpec, EngineError> {
        // Structured output: the matcher starts after the resume seed (if any),
        // before any model work, so a seed the grammar rejects costs nothing.
        let mut grammar = match grammar.as_ref() {
            Some(g) => Some(start_grammar(
                g,
                &cascadia_types::resume_generated_seed(task.resume_ids()),
            )?),
            None => None,
        };
        // Issue-34: warm-resume a cached strict prefix (restores draft+target+chain, all-or-nothing)
        // and feed only the suffix; else cold-reset + feed the full prompt. 0 on the default build.
        // A re-dialed link means the chain dropped its last peer: start this task cold.
        #[cfg(feature = "kv_coord")]
        let warm_len = if self.target.redial_downstream()? {
            0
        } else {
            self.kv_try_warm_resume(&task.tenant, prompt_ids)
        };
        #[cfg(not(feature = "kv_coord"))]
        let warm_len = 0usize;
        if warm_len == 0 {
            self.target.reset()?;
            self.draft.reset()?;
        }
        self.target.t_alpha_setup = std::time::Duration::ZERO;
        self.target.t_alpha_infer = std::time::Duration::ZERO;
        self.target.t_alpha_output = std::time::Duration::ZERO;
        self.target.t_wire = std::time::Duration::ZERO;

        let feed_ids = &prompt_ids[warm_len..];
        let last_row = target_prefill(&mut self.target, feed_ids)?;
        draft_prefill(&mut self.draft, feed_ids)?;
        // A best-effort grammar that fails here is dropped: the plain argmax.
        let (first, first_end) = structured::pick_or_drop(
            &mut grammar,
            |mask| pick_first_token(&last_row, mask, &self.eos_token_ids),
            |grammar, e| structured::drop_failed_grammar(&mut task, grammar, e),
        )?;

        let (d_logits, d_shape) = self.draft.feed(&[first])?;
        let dv = d_shape[2];
        let d_last_logit = d_logits[d_logits.len() - dv..].to_vec();

        // Option B: pre-seed `out` with the resumed tokens so `out.len()` bounds
        // prefix+new against max_tokens (no separate subtraction needed), and seed
        // `emitted` with the seed's DECODED BYTES so `decode_delta` hands the client
        // only `full[emitted.len()..]` — the forced prefix is never re-emitted.
        // Empty on a normal turn ⇒ identical to today.
        let mut out = cascadia_types::resume_generated_seed(task.resume_ids());
        // Captured BEFORE `out.push(first)`: the kv_coord capture key must count
        // only the resumed prefix, not the freshly sampled token.
        let resume_seed_len = out.len();
        let emitted: Vec<u8> = if out.is_empty() {
            Vec::new()
        } else {
            let seed_u32: Vec<u32> = out.iter().map(|&t| t as u32).collect();
            // Propagate, never `unwrap_or_default()`: an empty seed here would make the
            // first delta re-emit the entire forced prefix to the client. Failing the
            // task is the honest outcome — same call as the qwen36 seed-decode fix.
            decode_keeping(&self.tokenizer, &seed_u32, &self.tool_markers)
                .map_err(|e| EngineError::Backend(format!("resume seed decode failed: {e}")))?
                .into_bytes()
        };
        out.push(first);

        Ok(ActiveSpec {
            task,
            #[cfg(feature = "kv_coord")]
            prompt_ids: prompt_ids.to_vec(),
            prompt_tokens: prompt_ids.len() as u32,
            out,
            emitted,
            resume_seed_len,
            prev_correction: first,
            d_last_logit,
            stats: SpecDecodeStats::default(),
            initialized: false,
            grammar,
            first_end,
        })
    }

    /// Run one spec round: generate K drafts → target verifies → emit
    /// accepted tokens (truncated at EOS) → set up state for next round.
    fn do_one_round(&mut self, max_tokens: usize) -> Result<RoundResult, EngineError> {
        if self.active.as_ref().is_some_and(|a| a.grammar.is_some()) {
            return self.do_one_masked_round(max_tokens);
        }
        let active = self.active.as_mut().expect("active set");
        Self::run_round(
            active,
            &mut self.draft,
            &mut self.target,
            &self.tokenizer,
            &self.tool_markers,
            &self.eos_token_ids,
            self.k,
            max_tokens,
        )
    }

    /// The round of `do_one_round`, on borrowed models so that tests can script them.
    fn run_round(
        active: &mut ActiveSpec,
        draft: &mut impl RoundModel,
        target: &mut impl RoundModel,
        tokenizer: &Tokenizer,
        tool_markers: &[(u32, String)],
        eos_token_ids: &[u32],
        k: usize,
        max_tokens: usize,
    ) -> Result<RoundResult, EngineError> {
        active.stats.n_steps += 1;

        // Generate K drafts greedily off the draft model.
        let mut drafts: Vec<i64> = vec![argmax(&active.d_last_logit) as i64];
        for _ in 1..k {
            if active.out.len() + drafts.len() >= max_tokens {
                break;
            }
            let prev = *drafts.last().unwrap();
            let (l, sh) = draft.feed(&[prev])?;
            let dv = sh[2];
            drafts.push(argmax(&l[l.len() - dv..]) as i64);
        }
        let d_advanced = drafts.len() - 1;
        active.stats.total_drafts += drafts.len() as u32;

        // Target verifies [prev_correction, drafts...].
        let mut verify = Vec::with_capacity(drafts.len() + 1);
        verify.push(active.prev_correction);
        verify.extend_from_slice(&drafts);
        let (t_logits, t_shape) = target.feed(&verify)?;
        check_verify_rows(t_shape, t_logits.len(), verify.len())?;
        let v = t_shape[2];
        let mut t_greedy = Vec::with_capacity(verify.len());
        for i in 0..verify.len() {
            t_greedy.push(argmax(&t_logits[i * v..(i + 1) * v]) as i64);
        }

        // Greedy acceptance: accept consecutive matches.
        let mut accepted = 0usize;
        for i in 0..drafts.len() {
            if t_greedy[i] == drafts[i] {
                accepted += 1;
            } else {
                break;
            }
        }
        active.stats.total_accepted += accepted as u32;

        let correction = if accepted < drafts.len() {
            t_greedy[accepted]
        } else {
            t_greedy[drafts.len()]
        };

        // Append [drafts[..accepted], correction] to out, but truncate at first EOS.
        let out_len_before = active.out.len();
        let RoundOutcome {
            hit_eos,
            hit_max,
            rewinds,
        } = settle_round(
            &mut active.out,
            drafts.len(),
            &drafts[..accepted],
            correction,
            max_tokens,
            eos_token_ids,
        );
        let n_tokens_added = (active.out.len() - out_len_before) as u32;
        // Slice the ids this round actually appended to `out`, in order — the
        // per-round accepted-ids source for `Chunk::token_ids`.
        let token_ids_added: Vec<i64> = active.out[out_len_before..].to_vec();

        debug_assert_eq!(rewinds.draft_fed, d_advanced);

        // Drop the target's rejected drafts and any accepted ones past an EOS.
        target.rewind(rewinds.target);

        // Reconcile the draft's KV cache to match what the target kept, then
        // re-prime with the correction so next round's drafts continue from
        // the right state.
        if !hit_eos && !hit_max {
            draft.rewind(rewinds.draft);
            // All drafts accepted: the last one was never fed to the draft (it came from the
            // previous logits), so feed it ahead of the correction.
            let mut feed = Vec::with_capacity(2);
            if rewinds.feed_last_draft {
                feed.push(*drafts.last().expect("a round has at least one draft"));
            }
            feed.push(correction);
            let (l, sh) = draft.feed(&feed)?;
            let dv = sh[2];
            active.d_last_logit = l[l.len() - dv..].to_vec();
            active.prev_correction = correction;
        } else {
            // The turn ends here. Still drop what the target dropped from the draft's mask so a
            // KV capture of this turn holds the draft level with the target (or one behind it).
            draft.rewind(rewinds.draft);
        }

        let delta = decode_delta(
            tokenizer,
            &active.out,
            &mut active.emitted,
            !(hit_eos || hit_max),
            tool_markers,
        );
        Ok(RoundResult {
            delta,
            finished: hit_eos || hit_max,
            n_tokens: n_tokens_added,
            token_ids: token_ids_added,
            finish_reason: None,
        })
    }

    /// One spec round for a structured-output task: drafts proposed unmasked,
    /// every target verify row masked (see [`masked_accept`]), so the output is
    /// what masked greedy decoding of the target alone would produce.
    fn do_one_masked_round(&mut self, max_tokens: usize) -> Result<RoundResult, EngineError> {
        let active = self.active.as_mut().expect("active set");
        active.stats.n_steps += 1;

        let mut drafts: Vec<i64> = vec![argmax(&active.d_last_logit) as i64];
        for _ in 1..self.k {
            if active.out.len() + drafts.len() >= max_tokens {
                break;
            }
            let prev = *drafts.last().unwrap();
            let (l, sh) = self.draft.feed(&[prev])?;
            let dv = sh[2];
            drafts.push(argmax(&l[l.len() - dv..]) as i64);
        }
        // Drafts the draft model has fed past `prev_correction` (the last one isn't).
        let d_advanced = drafts.len() - 1;
        active.stats.total_drafts += drafts.len() as u32;

        let mut verify = Vec::with_capacity(drafts.len() + 1);
        verify.push(active.prev_correction);
        verify.extend_from_slice(&drafts);
        let (t_logits, t_shape) = self.target.feed(&verify)?;
        let v = t_shape[2];
        if t_logits.len() < verify.len() * v {
            return Err(EngineError::Backend(format!(
                "verify returned {} logits for {} rows of {v}",
                t_logits.len(),
                verify.len()
            )));
        }
        let rows: Vec<&[f32]> = t_logits.chunks_exact(v).take(verify.len()).collect();
        let mask = active.grammar.as_mut().expect("grammar task");
        let remaining = max_tokens.saturating_sub(active.out.len());
        let round = match masked_accept(mask, &rows, &drafts, &self.eos_token_ids, remaining) {
            Ok(round) => round,
            // A best-effort grammar that fails here is dropped, and the round
            // is run again unmasked from where it started.
            Err(e)
                if structured::drop_failed_grammar(&mut active.task, &mut active.grammar, &e) =>
            {
                let undo = dropped_round_kv(drafts.len(), d_advanced);
                self.target.rewind(undo.target_rewind);
                self.draft.rewind(undo.draft_rewind);
                // The rerun counts this round again; take it back here.
                active.stats.n_steps -= 1;
                active.stats.total_drafts -= drafts.len() as u32;
                return self.do_one_round(max_tokens);
            }
            Err(e) => return Err(e),
        };
        active.stats.total_accepted += round.kept as u32;

        let out_len_before = active.out.len();
        active.out.extend_from_slice(&round.tokens);

        // Only the drafts emitted as-is stay in the target's KV; the round's
        // last token (a correction or the bonus) is fed next round.
        let plan = round_kv(drafts.len(), d_advanced, round.kept, round.end.is_some());
        self.target.rewind(plan.target_rewind);
        self.draft.rewind(plan.draft_rewind);
        if plan.draft_feed != DraftFeed::Nothing {
            let correction = *round.tokens.last().expect("an open round emits a token");
            let (l, sh) = if plan.draft_feed == DraftFeed::LastDraftThenCorrection {
                self.draft.feed(&[drafts[d_advanced], correction])?
            } else {
                self.draft.feed(&[correction])?
            };
            let dv = sh[2];
            active.d_last_logit = l[l.len() - dv..].to_vec();
            active.prev_correction = correction;
        }

        let finished = round.end.is_some();
        let delta = decode_delta(
            &self.tokenizer,
            &active.out,
            &mut active.emitted,
            !finished,
            &self.tool_markers,
        );
        Ok(RoundResult {
            delta,
            finished,
            n_tokens: (active.out.len() - out_len_before) as u32,
            token_ids: round.tokens,
            finish_reason: round.end.map(MaskedEnd::finish_reason),
        })
    }

    /// Drop the active task, log the spec-decode summary, and return a
    /// final-marker chunk carrying the last text delta + token count.
    fn finish_task(
        &mut self,
        task_id: TaskId,
        last_delta: String,
        n_tokens: u32,
        finish_reason: Option<FinishReason>,
    ) -> Vec<(TaskId, Chunk)> {
        let Some(active) = self.active.take() else {
            let mut c = Chunk::final_marker(task_id.clone(), last_delta);
            c.finish_reason = finish_reason;
            return vec![(task_id, c)];
        };
        // Issue-34: capture draft+target KV under (prompt ++ accepted) before the next start_task
        // resets. Best-effort + gated.
        #[cfg(feature = "kv_coord")]
        {
            // `prompt_ids` already carries the resume ids (Option B appends them
            // before start_task); `out` is seeded with the same ids so the fed
            // sequence lines up round-to-round. Skip the seed here so the capture
            // key matches the real fed depth instead of double-counting it.
            let tokens: Vec<i32> = active
                .prompt_ids
                .iter()
                .chain(active.out.iter().skip(active.resume_seed_len))
                .map(|&t| t as i32)
                .collect();
            // H.1b R2: this turn's namespace, read off THIS task's own state — never off a
            // plane-asserted value, which describes a pulled entry, not this turn.
            self.kv_capture(&active.task.tenant, tokens);
        }
        info!(
            task = %active.task.task_id,
            tokens = active.out.len(),
            steps = active.stats.n_steps,
            accept = active.stats.accept_rate(),
            "ov-dist-spec done"
        );
        // Surface every id this round appended, in order — including a
        // single-token final: `token_id == 0` with an empty `token_ids` reads
        // as id-less, and token 0 is a legal sample. A ZERO-token final keeps
        // it empty (this round appended nothing; `token_id` there is a prior
        // round's last token, not this chunk's).
        let token_ids = if n_tokens > 0 {
            let start = active.out.len().saturating_sub(n_tokens as usize);
            active.out[start..].to_vec()
        } else {
            Vec::new()
        };
        vec![(
            task_id.clone(),
            Chunk {
                task_id,
                token_id: *active.out.last().unwrap_or(&0),
                text: last_delta,
                is_final: true,
                logprobs: None,
                n_tokens: if n_tokens > 0 { Some(n_tokens) } else { None },
                prompt_tokens: Some(active.prompt_tokens),
                completion_tokens: None,
                error: None,
                invalid_request: false,
                token_ids,
                decision_logits: None,
                warm_prefix: None,
                grammar_dropped: false,
                // A grammar task says why it ended; any other task decides
                // from its last token and the limit.
                finish_reason: Some(finish_reason.unwrap_or_else(|| {
                    spec_finish_reason(
                        active.out.last().copied(),
                        &self.eos_token_ids,
                        active.out.len(),
                        active.task.max_tokens.max(1) as usize,
                    )
                })),
            },
        )]
    }
}

/// Why a finished answer ended. The first-token path pushes an EOS into
/// `out`, so a last token that is EOS means `stop`; the round path stops on
/// EOS without pushing it, while `out` is still below `max_tokens`, which
/// also reads as `stop`. Reaching `max_tokens` (counted on `out`, as both
/// loops count it) without a final EOS means `length`.
fn spec_finish_reason(
    last: Option<i64>,
    eos: &[u32],
    out_len: usize,
    max_tokens: usize,
) -> cascadia_types::FinishReason {
    let ended_on_eos = last.is_some_and(|t| u32::try_from(t).is_ok_and(|t| eos.contains(&t)));
    if !ended_on_eos && out_len >= max_tokens {
        cascadia_types::FinishReason::Length
    } else {
        cascadia_types::FinishReason::Stop
    }
}

/// Detokenize `tokens` and return only the text added since the last call.
/// `emitted` holds the bytes already handed out; `running` is false on the
/// terminal read, which flushes anything held back. The ids in `keep` are
/// decoded as their literal text (see `decode_keep`).
///
/// Delegates to the shim's `advance_emitted` rather than remembering a byte
/// LENGTH and slicing at it. That offset is not safe: a detokenizer can rewrite
/// earlier bytes, so a 3-byte U+FFFD run resolving into a wider glyph leaves
/// the offset inside that glyph, and slicing a `str` off a char boundary
/// panics. Guarding only on "the decode got shorter" missed that case.
fn decode_delta(
    tokenizer: &Tokenizer,
    tokens: &[i64],
    emitted: &mut Vec<u8>,
    running: bool,
    keep: &[(u32, String)],
) -> String {
    let ids: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
    let full = decode_keeping(tokenizer, &ids, keep).unwrap_or_default();
    let (delta, diverged) = advance_emitted(emitted, full.as_bytes(), running);
    if diverged {
        warn!("spec-decode detokenizer decode diverged; re-anchored");
    }
    delta
}

pub struct OvDistSpecBuilder {
    pub pipeline_dir: PathBuf,
    pub draft_model_path: String,
    pub device: String,
    /// Device for the draft model. Defaults to `device` if unset.
    /// Setting CPU here lets the draft run concurrent with target stage_0
    /// on the GPU — frees the GPU during draft compute.
    pub draft_device: String,
    pub k: u32,
    pub cache_dir: Option<String>,
    pub kv_cache_precision: Option<String>,
    pub dyn_quant_group: Option<String>,
    /// Extra `(key, value)` OV plugin properties plumbed verbatim from the CLI.
    pub ov_properties: Vec<(String, String)>,
    stage0: Option<OvRuntime>,
    draft: Option<OvRuntime>,
    tokenizer: Option<Arc<Tokenizer>>,
    eos_token_ids: Vec<u32>,
    downstream: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
}

impl OvDistSpecBuilder {
    pub fn new(
        pipeline_dir: impl Into<PathBuf>,
        draft_model_path: impl Into<String>,
        device: impl Into<String>,
        k: u32,
    ) -> Self {
        let device_s: String = device.into();
        Self {
            pipeline_dir: pipeline_dir.into(),
            draft_model_path: draft_model_path.into(),
            device: device_s.clone(),
            draft_device: device_s,
            k,
            cache_dir: None,
            kv_cache_precision: None,
            dyn_quant_group: None,
            ov_properties: Vec::new(),
            stage0: None,
            draft: None,
            tokenizer: None,
            eos_token_ids: Vec::new(),
            downstream: None,
        }
    }

    pub fn with_draft_device(mut self, device: impl Into<String>) -> Self {
        self.draft_device = device.into();
        self
    }

    pub fn with_cache_dir(mut self, dir: impl Into<String>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
    pub fn with_kv_cache_precision(mut self, prec: impl Into<String>) -> Self {
        self.kv_cache_precision = Some(prec.into());
        self
    }
    pub fn with_dyn_quant_group(mut self, group: impl Into<String>) -> Self {
        self.dyn_quant_group = Some(group.into());
        self
    }
    /// Append extra `(key, value)` OV plugin properties (CLI perf flags).
    pub fn with_ov_properties(mut self, props: Vec<(String, String)>) -> Self {
        self.ov_properties.extend(props);
        self
    }

    fn plugin(&self) -> PluginConfig {
        let mut p = PluginConfig::new();
        if let Some(d) = &self.cache_dir {
            p = p.with("CACHE_DIR", d);
        }
        if let Some(p2) = &self.kv_cache_precision {
            p = p.with("KV_CACHE_PRECISION", p2);
        }
        if let Some(g) = &self.dyn_quant_group {
            p = p.with("DYNAMIC_QUANTIZATION_GROUP_SIZE", g);
        }
        for (key, val) in &self.ov_properties {
            p = p.with(key, val);
        }
        p
    }
}

#[async_trait]
impl Builder for OvDistSpecBuilder {
    async fn connect(&mut self, peers: PeerLayout) -> EngineResult<()> {
        validate_k(self.k)?;
        if peers.upstream.is_some() {
            return Err(EngineError::PeerRejected(
                "driver should not have an upstream".into(),
            ));
        }
        let downstream = peers
            .downstream
            .ok_or_else(|| EngineError::PeerRejected("driver requires --next host:port".into()))?;
        let mut client = ActivationClient::new(downstream.host, downstream.port);
        client
            .connect_with_timeout(Duration::from_secs(60))
            .await
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        self.downstream = Some(Arc::new(tokio::sync::Mutex::new(client)));
        Ok(())
    }

    /// Issue #76: wire the driver (rank 0) with an already-connected downstream byte stream
    /// instead of dialing TCP. Role is identical to `connect`: no upstream, exactly one
    /// downstream. Pipeline-only, so the stage `LinkShape` has `ep_driver=false`, `ep_workers=0`
    /// and any EP link is rejected by the exact-match `check_connect_streams`. Stored in
    /// `self.downstream`, exactly where `connect` puts its dialed client.
    async fn connect_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        // Driver has no upstream and requires a downstream (see `connect`).
        cascadia_engine::check_connect_streams(
            cascadia_engine::LinkShape::pipeline(false, true),
            &links,
        )?;
        let cascadia_engine::StreamLinks { downstream, .. } = links;
        let downstream = downstream.expect("check_connect_streams guarantees Some downstream");
        let client = ActivationClient::from_stream(downstream);
        self.downstream = Some(Arc::new(tokio::sync::Mutex::new(client)));
        Ok(())
    }

    async fn load(&mut self, _shard: ShardSpec) -> EngineResult<LoadStream> {
        let mut events = Vec::new();
        let pipeline_cfg = read_pipeline_config(&self.pipeline_dir)?;
        let stage_dir = self.pipeline_dir.join("stage_0");
        let stage_cfg = read_stage_config(&stage_dir)?;
        if !stage_cfg.has_embed {
            return Err(EngineError::ShardRejected(
                "driver expects stage 0 with has_embed=true".into(),
            ));
        }
        if pipeline_cfg
            .export_version
            .as_deref()
            .unwrap_or_default()
            .starts_with("v3")
            || stage_cfg
                .export_version
                .as_deref()
                .unwrap_or_default()
                .starts_with("v3")
        {
            return Err(EngineError::ShardRejected(
                "driver requires v5 shards (canonical inputs)".into(),
            ));
        }
        let plugin = self.plugin();

        events.push(LoadProgress::message(
            "compiling target stage 0".to_string(),
        ));
        let stage0_xml = stage_dir.join("openvino_model.xml");
        let stage0 = OvRuntime::compile(
            stage0_xml.to_str().unwrap_or_default(),
            &self.device,
            &plugin,
        )
        .map_err(map_ov_err)?;
        self.stage0 = Some(stage0);

        events.push(LoadProgress::message("loading tokenizer".to_string()));
        let tok_path = self.pipeline_dir.join("tokenizer/tokenizer.json");
        if tok_path.exists() {
            let tok = Tokenizer::from_file(&tok_path)
                .map_err(|e| EngineError::Backend(format!("tokenizer load: {e}")))?;
            self.tokenizer = Some(Arc::new(tok));
            let eos_in_tok = lookup_eos(&self.pipeline_dir.join("tokenizer"));
            self.eos_token_ids = if eos_in_tok.is_empty() {
                lookup_eos(&self.pipeline_dir)
            } else {
                eos_in_tok
            };
        } else {
            return Err(EngineError::Backend(format!(
                "tokenizer.json not found at {tok_path:?}"
            )));
        }

        events.push(LoadProgress::message(format!(
            "compiling draft {}",
            self.draft_model_path
        )));
        let draft_xml = std::path::Path::new(&self.draft_model_path).join("openvino_model.xml");
        let draft = OvRuntime::compile(
            draft_xml.to_str().unwrap_or_default(),
            &self.draft_device,
            &plugin,
        )
        .map_err(map_ov_err)?;
        self.draft = Some(draft);

        events.push(LoadProgress::ready());
        Ok(Box::pin(stream::iter(events)))
    }

    fn build(self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        let stage0 = self.stage0.ok_or(EngineError::NotLoaded)?;
        let draft = self.draft.ok_or(EngineError::NotLoaded)?;
        let tokenizer = self.tokenizer.ok_or(EngineError::NotLoaded)?;
        let downstream = self.downstream.ok_or(EngineError::NotConnected)?;
        let target =
            DistributedMaskedReq::new(stage0, downstream, tokio::runtime::Handle::current())?;
        let masked_draft = MaskedReq::new(draft)?;
        let grammar_factory =
            structured::LazyGrammarFactory::new("ov-dist-spec", self.eos_token_ids.clone());
        Ok(Box::new(OvDistSpecEngine {
            #[cfg(feature = "kv_coord")]
            kv_model_id: self.pipeline_dir.to_string_lossy().into_owned(),
            target,
            draft: masked_draft,
            prompt_window: driver_prompt_window(&self.pipeline_dir),
            tool_markers: tool_marker_ids(&tokenizer),
            tokenizer,
            eos_token_ids: self.eos_token_ids.clone(),
            grammar_factory,
            k: self.k as usize,
            pending: Vec::new(),
            active: None,
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: std::sync::Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
        }))
    }
}

// -------- Worker-side Engine + Builder --------

pub struct OvDistSpecWorkerEngine {
    is_last: bool,
    runtime: OvRuntime,
    inputs: std::collections::HashMap<String, String>,
    upstream: Arc<tokio::sync::Mutex<ActivationServer>>,
    downstream: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
    runtime_handle: tokio::runtime::Handle,
    /// A FORWARD was read and its LOGITS_RESPONSE is not sent yet (see `step`).
    reply_owed: bool,
    /// Issue-34: opaque KV blob cache + a model-level id for the coordination-plane fingerprint.
    /// `kv_coord` only.
    #[cfg(feature = "kv_coord")]
    kv: crate::kv_coordination::OvKvCache,
    /// Lock-free holder mirror of `kv` so a busy worker still answers cross-chain per-rank GETs.
    #[cfg(feature = "kv_coord")]
    kv_share: crate::kv_coordination::SharedKvCache,
    /// Issue-34 plane warm-resume: mailbox the plane's commit parks this rank's pulled slice in.
    /// Drained from the `FrameKind::Restore` handler; its lock is independent of the engine lock, so
    /// the commit path can deposit while this worker is mid-`step()`.
    #[cfg(feature = "kv_coord")]
    kv_handoff: std::sync::Arc<crate::kv_coordination::KvHandoffMailbox>,
    #[cfg(feature = "kv_coord")]
    kv_model_id: String,
    /// A `set_state_blob` has been applied and not yet scrubbed by a rebuild, so the next cold
    /// clear must rebuild the request (see `crate::runtime::clear_ov_state`). Only ever true in
    /// `kv_coord` builds.
    state_restored: bool,
}

impl Engine for OvDistSpecWorkerEngine {
    fn warmup(&mut self) {
        info!("ov-dist-spec worker warmup skipped");
    }

    fn submit(&mut self, _task: GenerationTask) -> EngineResult<()> {
        warn!("ov-dist-spec worker cannot accept tasks directly");
        Err(EngineError::Backend(
            "worker stage does not accept tasks directly".into(),
        ))
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        // RAII guard: marks the current thread as blocking-pool for
        // the duration of this step so run_async takes the cheap
        // bare-block_on path. The guard restores the previous flag
        // value on drop, preventing stale state if the spawn_blocking
        // pool ever migrates this thread to non-blocking work.
        let _guard = BlockingContextGuard::enter();
        // The upstream re-dials after a dropped link. The wait is bounded so an idle worker
        // still releases the engine lock between steps.
        let upstream = self.upstream.clone();
        let accepted = run_async(&self.runtime_handle, async move {
            accept_upstream_within(&upstream, REACCEPT_WAIT).await
        });
        match accepted {
            Ok(true) => {}
            Ok(false) => return Ok(Vec::new()),
            // The listener is gone, or an injected upstream (#76) was dropped (it is never
            // accepted): only a rebuild (TCP) or a re-attach of both links (stream mode) can
            // serve again.
            Err(cascadia_transport::TransportError::NotStarted) => {
                return Err(EngineError::NotConnected)
            }
            Err(e) => {
                warn!(error = %e, "ov-dist-spec worker: re-accept failed");
                std::thread::sleep(REACCEPT_WAIT);
                return Ok(Vec::new());
            }
        }
        let result = self.handle_one_frame();
        let reply_owed = std::mem::take(&mut self.reply_owed);
        if let Err(ref e) = result {
            let upstream = self.upstream.clone();
            let downstream = self.downstream.clone();
            let links_lost = run_async(&self.runtime_handle, async {
                worker_links_lost(&upstream, downstream.as_deref()).await
            });
            if frame_error_drops_links(e.is_connection_fatal(), links_lost, reply_owed) {
                // The in-flight request is lost either way. A middle stage re-dials its
                // downstream on the next RESET. Ok, so the relay loop keeps stepping.
                warn!(error = %e, reply_owed, links_lost, "ov-dist-spec worker: frame failed on the link, dropping links and re-accepting");
                run_async(&self.runtime_handle, async {
                    drop_worker_peers(&upstream, downstream.as_deref()).await
                });
                return Ok(Vec::new());
            }
            // Non-connection-fatal error (bad frame kind, stray
            // LOGITS_RESPONSE, reset/inference failure). recv_raw keeps
            // succeeding on a connected-but-misbehaving peer, so without
            // a cool-off a bad-frame flood hot-spins the worker loop and
            // floods the log. The sleep also caps the warn rate to ~5/s.
            warn!(error = %e, "ov-dist-spec worker step error");
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        result.map(|_| Vec::new())
    }

    #[cfg(feature = "kv_coord")]
    fn kv_coordination(&mut self) -> Option<&mut dyn cascadia_engine::KvCoordination> {
        Some(self)
    }

    /// Issue #76: replace the dead streams on the live worker and reset this rank. A worker
    /// always has an upstream; it has a downstream unless it is the last stage. The fatal path in
    /// `step()` close()s BOTH handles, so `validate_worker_reattach` requires every link the stage
    /// has (a partial re-attach is `PeerRejected`); attach makes them live again. Pipeline-only, so
    /// any EP link in `links` is rejected by `check_reattach_streams`.
    fn reattach_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        // Validate first (PeerRejected => engine untouched). `self.downstream.is_some()` is this
        // stage's role: a last stage has none, so a downstream replacement is rejected for it, and
        // a stage that has one must replace it (the fatal path closed it too).
        validate_worker_reattach(
            cascadia_engine::LinkShape::pipeline(true, self.downstream.is_some()),
            &links,
        )?;
        let cascadia_engine::StreamLinks {
            upstream,
            downstream,
            ..
        } = links;

        // Swap in place inside the Arcs the engine holds. Use the stored runtime handle (see the
        // driver's `reattach_streams`).
        let handle = self.runtime_handle.clone();
        // Resolved before any swap (unreachable after validation): PeerRejected, engine untouched.
        let downstream = match downstream {
            Some(s) => Some((
                self.downstream.clone().ok_or_else(|| {
                    EngineError::PeerRejected("reattach: downstream handle missing".into())
                })?,
                s,
            )),
            None => None,
        };
        if let Some(upstream) = upstream {
            run_async(
                &handle,
                cascadia_transport::attach_server(&self.upstream, upstream),
            );
        }
        if let Some((down, s)) = downstream {
            run_async(&handle, cascadia_transport::attach_client(&down, s));
        }

        // kv_coord: drop any warm-resume slice the dead session parked in the mailbox so it cannot
        // be applied to a later turn (epoch-blind; the mailbox lock is independent of the engine
        // lock). First, because it cannot fail: a failing `reset_state` below must not leave the
        // slice armed. The capture stash (self.kv) is epoch-keyed + capacity-evicted, so it is left
        // as-is.
        #[cfg(feature = "kv_coord")]
        self.kv_handoff.discard_any();

        // Clean between-requests state: reset this rank's KV. The worker is frame-driven and has no
        // `active`/in-flight state to clear (reattach holds the engine lock, so no step() is live;
        // a fresh stream carries no partial frame). close() set no flag beyond dropping the stream,
        // which attach restored. A failure here is post-swap => Backend (never PeerRejected); the
        // head's next-admission RESET re-syncs the chain regardless. Rebuilds instead of resetting
        // when the dead session left a restored state (`clear_ov_state`).
        crate::runtime::clear_ov_state(&mut self.runtime, &mut self.state_restored)?;

        Ok(())
    }

    #[cfg(feature = "kv_coord")]
    fn kv_holder(&self) -> Option<std::sync::Arc<dyn cascadia_engine::KvSnapshotHolder>> {
        Some(std::sync::Arc::new(crate::kv_coordination::OvKvHolder {
            cache: std::sync::Arc::clone(&self.kv_share),
            // Same model-level fp the engine advertises (see kv_fingerprint) so the pull's single
            // asserted fingerprint matches this rank's GET.
            model_fp: self.kv_fingerprint(),
        }))
    }

    #[cfg(feature = "kv_coord")]
    fn kv_handoff(&self) -> Option<std::sync::Arc<dyn cascadia_engine::KvWarmHandoff>> {
        Some(std::sync::Arc::clone(&self.kv_handoff)
            as std::sync::Arc<dyn cascadia_engine::KvWarmHandoff>)
    }
}

impl OvDistSpecWorkerEngine {
    fn handle_one_frame(&mut self) -> Result<(), EngineError> {
        let upstream = self.upstream.clone();
        let downstream = self.downstream.clone();

        // 1. Read kind from upstream.
        let _ts_recv_kind = std::time::Instant::now();
        let kind = run_async(&self.runtime_handle, async {
            let mut g = upstream.lock().await;
            g.recv_raw(4)
                .await
                .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
        })
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        let recv_kind_us = _ts_recv_kind.elapsed().as_micros();
        let kind = FrameKind::from_u32(kind)
            .ok_or_else(|| EngineError::Backend(format!("bad kind {kind}")))?;

        match kind {
            FrameKind::Reset => {
                // The driver's cold-turn reset: after a RESTORE this must rebuild the request.
                // A failed scrub (the rebuild allocates, so it can fail) is reported, but only
                // after the Reset went downstream: the ranks below still start the driver's cold
                // turn, and this rank's flag stays set so its next Reset retries the rebuild.
                let scrubbed =
                    crate::runtime::clear_ov_state(&mut self.runtime, &mut self.state_restored);
                if let Err(e) = &scrubbed {
                    warn!(error = %e, "ov-dist-spec worker: Reset scrub failed; forwarding the Reset anyway");
                }
                if let Some(d) = downstream {
                    run_async(&self.runtime_handle, async move {
                        let mut dg = d.lock().await;
                        send_reset_downstream(&mut dg, REDIAL_TIMEOUT).await
                    })
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                }
                scrubbed
            }
            FrameKind::LogitsResponse => Err(EngineError::Backend(
                "worker received LOGITS_RESPONSE".into(),
            )),
            // Issue-34 §8: snapshot this rank's KV under the head epoch, chain downstream, ack up.
            // V2 additionally carries the turn's tenant, which tags the stash and rides the chain on.
            #[cfg(feature = "kv_coord")]
            kind @ (FrameKind::Capture | FrameKind::CaptureV2) => {
                let up = self.upstream.clone();
                let body = run_async(&self.runtime_handle, async move {
                    let mut g = up.lock().await;
                    let lb = g.recv_raw(4).await?;
                    let n = u32::from_be_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
                    // Chunked + drain-on-reject: recv_raw refuses a single over-cap read BEFORE
                    // consuming a byte, and a rejected-but-unconsumed body stays in the stream
                    // and desyncs every later frame. The body grows with the session
                    // (tokens ++ mask), so it passes 64 KiB at ≈5k tokens. Consume in capped
                    // chunks either way; assemble only an acceptable length.
                    let accept = n <= MAX_CAPTURE_BODY_BYTES;
                    let mut buf = Vec::new();
                    let mut remaining = n;
                    while remaining > 0 {
                        let take = remaining.min(MAX_RAW_BYTES);
                        let chunk = g.recv_raw(take).await?;
                        if chunk.len() != take {
                            return Err(cascadia_transport::TransportError::SocketClosed);
                        }
                        if accept {
                            buf.extend_from_slice(&chunk);
                        }
                        remaining -= take;
                    }
                    if !accept {
                        return Err(cascadia_transport::TransportError::Io(
                            std::io::Error::other(format!(
                                "capture body {n} exceeds MAX_CAPTURE_BODY_BYTES {MAX_CAPTURE_BODY_BYTES}"
                            )),
                        ));
                    }
                    Ok(buf)
                })
                .map_err(|e| EngineError::Backend(e.to_string()))?;
                let (epoch, tokens, valid, tenant) = if kind == FrameKind::CaptureV2 {
                    crate::kv_coordination::parse_capture_body_masked_v2(&body).ok_or_else(
                        || EngineError::Backend("ov-dist-spec: bad CAPTURE_V2 body".into()),
                    )?
                } else {
                    let (e, tk, v) = crate::kv_coordination::parse_capture_body_masked(&body)
                        .ok_or_else(|| {
                            EngineError::Backend("ov-dist-spec: bad CAPTURE body".into())
                        })?;
                    (e, tk, v, crate::kv_coordination::LOCAL_NS.to_string())
                };
                // Compact this rank's KV with the driver's mask (shared across the target chain).
                if let Ok(blob) = self.runtime.get_state_blob() {
                    match crate::kv_coordination::kv_compact_blob(&blob, &valid) {
                        Some(blob) => {
                            // Mirror into the lock-free holder cache so this rank serves its slice unblocked.
                            self.kv_share
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .capture_under_epoch_ns(
                                    &tenant,
                                    epoch,
                                    tokens.clone(),
                                    blob.clone(),
                                );
                            self.kv
                                .capture_under_epoch_ns(&tenant, epoch, tokens.clone(), blob);
                        }
                        None => warn!("ov-dist-spec worker: KV compaction failed; skip capture"),
                    }
                }
                if !self.is_last {
                    let _ = self.kv_chain_capture(epoch, &tokens, &valid, &tenant);
                }
                self.kv_ack_upstream(FrameKind::CaptureAck as u32, &[])
            }
            // RESTORE: set_state this rank's pulled slice; chain; ack the all-or-nothing verdict.
            #[cfg(feature = "kv_coord")]
            FrameKind::Restore => {
                let up = self.upstream.clone();
                // [epoch:8][carried_len:8 LE][carried] — carried is the head's inline cross-chain slice.
                let (eb, carried) = run_async(&self.runtime_handle, async move {
                    let mut g = up.lock().await;
                    let eb = g.recv_raw(8).await?;
                    let lb = g.recv_raw(8).await?;
                    let n =
                        u64::from_le_bytes(lb.as_slice().try_into().unwrap_or([0u8; 8])) as usize;
                    // recv_raw caps each read at MAX_RAW_BYTES; a whole-state KV blob is far larger, so
                    // drain it in capped chunks (matching the send-side write_all) or the stream desyncs.
                    // That includes an OVER-CEILING blob: rejecting without consuming it leaves the
                    // whole payload in the stream — drain, then reject.
                    let accept = n <= MAX_CARRY_BLOB_BYTES;
                    let blob = {
                        let mut buf = Vec::new();
                        let mut remaining = n;
                        while remaining > 0 {
                            let take = remaining.min(MAX_RAW_BYTES);
                            let chunk = g.recv_raw(take).await?;
                            if chunk.len() != take {
                                return Err(cascadia_transport::TransportError::SocketClosed);
                            }
                            if accept {
                                buf.extend_from_slice(&chunk);
                            }
                            remaining -= take;
                        }
                        buf
                    };
                    if !accept {
                        return Err(cascadia_transport::TransportError::Io(
                            std::io::Error::other(format!(
                                "restore carried blob {n} exceeds MAX_CARRY_BLOB_BYTES {MAX_CARRY_BLOB_BYTES}"
                            )),
                        ));
                    }
                    Ok::<_, cascadia_transport::TransportError>((eb, blob))
                })
                .map_err(|e| EngineError::Backend(e.to_string()))?;
                let epoch =
                    u64::from_le_bytes(eb.as_slice().try_into().map_err(|_| {
                        EngineError::Backend("ov-dist-spec: bad RESTORE body".into())
                    })?);
                // A non-empty carried slice IS the cross-chain move — the head pulled and handed this
                // rank its slice, so use it (mirrors the certified ov-runtime tail path). Only when
                // carried is empty (same-chain restore) fall back to this rank's own CAPTURE. Preferring
                // a stale local CAPTURE would shadow the carried path whenever the content epoch already
                // exists locally (e.g. the cert's B-chain warm-up serves the same prompt).
                // Drain FIRST — same reason as ov-runtime's RESTORE arm: in plane mode the head
                // parks this rank's slice AND still carries a blob inline, so a `||` after the
                // carried branch short-circuits the drain away and the rank warms from carried data
                // while the plane slice goes unread. Chain mode parks nothing, so this is a false
                // no-op there and the carried/capture path below is unchanged.
                let local_ok = if self.drain_kv_handoff(epoch) {
                    true
                } else if !carried.is_empty() {
                    match self.runtime.set_state_blob(&carried) {
                        Ok(()) => {
                            self.state_restored = true;
                            info!(
                                epoch,
                                blob_len = carried.len(),
                                "distspec_tail_restore_carried"
                            );
                            true
                        }
                        Err(e) => {
                            warn!(error = %e, epoch, "ov-dist-spec worker: set_state(carried) failed; rank cold");
                            self.kv_worker_scrub();
                            false
                        }
                    }
                } else if let Some((_, blob)) = self.kv.take_capture(epoch) {
                    match self.runtime.set_state_blob(&blob) {
                        Ok(()) => {
                            self.state_restored = true;
                            true
                        }
                        Err(e) => {
                            warn!(error = %e, epoch, "ov-dist-spec worker: set_state(capture) failed; rank cold");
                            self.kv_worker_scrub();
                            false
                        }
                    }
                } else {
                    false
                };
                // Plane mode parks this rank's slice in the mailbox instead of carrying it on the
                // RESTORE, so without this both arms above come up empty and the verdict is
                // structurally false — the head then aborts and falls back to its local KV.

                let down_ok = if self.is_last {
                    true
                } else {
                    self.kv_chain_restore(epoch).unwrap_or(false)
                };
                self.kv_ack_upstream(
                    FrameKind::RestoreAck as u32,
                    &[u8::from(local_ok && down_ok)],
                )
            }
            #[cfg(feature = "kv_coord")]
            FrameKind::CaptureAck | FrameKind::RestoreAck => Err(EngineError::Backend(
                "ov-dist-spec worker: unexpected ack frame from upstream".into(),
            )),
            FrameKind::Forward => {
                // 2. Read FORWARD body (logical_pos, attn, hidden) from upstream.
                //    Keep hidden as raw bytes (f16 wire format) — the IR
                //    expects f16 for the hidden_states port and we want
                //    to avoid the f16→f32→f16 round-trip the previous
                //    impl did per spec round.
                let upstream2 = upstream.clone();
                let _ts_recv_body = std::time::Instant::now();
                let (logical_pos_start, attn, hidden_bytes, hidden_dtype, hidden_shape) =
                    run_async(&self.runtime_handle, async move {
                        let mut g = upstream2.lock().await;
                        let pos_bytes = g.recv_raw(4).await?;
                        let logical_pos_start = u32::from_be_bytes([
                            pos_bytes[0],
                            pos_bytes[1],
                            pos_bytes[2],
                            pos_bytes[3],
                        ]);
                        let (attn_t, _) = g.recv().await?;
                        let attn_i64 = bytes_to_i64(&attn_t.data);
                        let (hidden_t, _) = g.recv().await?;
                        Ok::<_, cascadia_transport::TransportError>((
                            logical_pos_start,
                            attn_i64,
                            hidden_t.data,
                            hidden_t.dtype,
                            [
                                hidden_t.shape[0] as usize,
                                hidden_t.shape[1] as usize,
                                hidden_t.shape[2] as usize,
                            ],
                        ))
                    })
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                let recv_body_us = _ts_recv_body.elapsed().as_micros();
                self.reply_owed = true;

                // 3. Run inference on this stage.
                let new_tokens = hidden_shape[1];
                let pos: Vec<i64> = (logical_pos_start as i64
                    ..(logical_pos_start as i64 + new_tokens as i64))
                    .collect();
                let in_hs =
                    self.inputs.get("hidden_states").cloned().ok_or_else(|| {
                        EngineError::Backend("missing hidden_states input".into())
                    })?;
                let in_attn =
                    self.inputs.get("attention_mask").cloned().ok_or_else(|| {
                        EngineError::Backend("missing attention_mask input".into())
                    })?;
                let in_pos = self
                    .inputs
                    .get("position_ids")
                    .cloned()
                    .ok_or_else(|| EngineError::Backend("missing position_ids input".into()))?;
                let in_beam = self
                    .inputs
                    .get("beam_idx")
                    .cloned()
                    .ok_or_else(|| EngineError::Backend("missing beam_idx input".into()))?;

                // The v5 shard's hidden_states port is f16. Pass the wire
                // bytes through directly to avoid f16→f32→f16 round-trip.
                let shim_dtype = match hidden_dtype {
                    WireDType::F16 => ShimDType::F16,
                    WireDType::F32 => ShimDType::F32,
                    _ => {
                        return Err(EngineError::Backend(format!(
                            "unexpected hidden dtype on wire {hidden_dtype:?}"
                        )))
                    }
                };
                let _ts_setup = std::time::Instant::now();
                self.runtime
                    .set_input(&in_hs, shim_dtype, &hidden_shape, &hidden_bytes)
                    .map_err(map_ov_err)?;
                self.runtime
                    .set_input(
                        &in_attn,
                        ShimDType::I64,
                        &[1, attn.len()],
                        &i64_to_bytes(&attn),
                    )
                    .map_err(map_ov_err)?;
                self.runtime
                    .set_input(
                        &in_pos,
                        ShimDType::I64,
                        &[1, new_tokens],
                        &i64_to_bytes(&pos),
                    )
                    .map_err(map_ov_err)?;
                self.runtime
                    .set_input(&in_beam, ShimDType::I32, &[1], &0i32.to_le_bytes())
                    .map_err(map_ov_err)?;
                let setup_us = _ts_setup.elapsed().as_micros();
                let _ts_infer = std::time::Instant::now();
                self.runtime.infer().map_err(map_ov_err)?;
                let infer_us = _ts_infer.elapsed().as_micros();
                let _ts_out = std::time::Instant::now();
                let (out_dtype, out_shape, out_bytes) =
                    self.runtime.output(0).map_err(map_ov_err)?;
                let output_us = _ts_out.elapsed().as_micros();
                tracing::debug!(
                    n = new_tokens,
                    setup_us,
                    infer_us,
                    output_us,
                    "worker.frame timing"
                );
                let out_f16_bytes = match out_dtype {
                    ShimDType::F16 => out_bytes,
                    ShimDType::F32 => {
                        // Convert to f16 for wire transport
                        let f: Vec<f32> = out_bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        f32_to_f16_bytes(&f)
                    }
                    other => {
                        return Err(EngineError::Backend(format!(
                            "unexpected output dtype {other:?}"
                        )))
                    }
                };
                let mut out_shape_wire = [1u32; MAX_RANK];
                for (i, d) in out_shape.iter().enumerate().take(MAX_RANK) {
                    out_shape_wire[i] = *d as u32;
                }

                if self.is_last {
                    // Send LOGITS_RESPONSE back to upstream
                    let (out_f16_bytes, out_shape_wire) =
                        last_stage_reply(out_f16_bytes, out_shape_wire);
                    let upstream3 = upstream.clone();
                    let _ts_send = std::time::Instant::now();
                    run_async(&self.runtime_handle, async move {
                        let mut g = upstream3.lock().await;
                        g.send_raw(&(FrameKind::LogitsResponse as u32).to_be_bytes())
                            .await?;
                        let t = WireTensor::new(WireDType::F16, out_shape_wire, out_f16_bytes);
                        g.send(&t).await
                    })
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                    let send_us = _ts_send.elapsed().as_micros();
                    tracing::debug!(
                        recv_kind_us,
                        recv_body_us,
                        send_us,
                        "worker.frame wire timing (last stage)"
                    );
                } else {
                    // Forward downstream, then relay LOGITS_RESPONSE upstream
                    let downstream =
                        downstream.ok_or_else(|| EngineError::Backend("no downstream".into()))?;
                    let upstream3 = upstream.clone();
                    run_async(&self.runtime_handle, async move {
                        // Send FORWARD downstream
                        let attn_t = WireTensor::new(
                            WireDType::I64,
                            [1, 1, attn.len() as u32],
                            i64_to_bytes(&attn),
                        );
                        let mut header = [0u8; 8];
                        header[0..4].copy_from_slice(&(FrameKind::Forward as u32).to_be_bytes());
                        header[4..8].copy_from_slice(&logical_pos_start.to_be_bytes());
                        {
                            let mut dg = downstream.lock().await;
                            dg.send_raw(&header).await?;
                            dg.send(&attn_t).await?;
                            let t = WireTensor::new(
                                WireDType::F16,
                                out_shape_wire,
                                out_f16_bytes.clone(),
                            );
                            dg.send_prefill_hidden(&t).await?;
                            let kind_bytes = dg.recv_raw(4).await?;
                            let kv = u32::from_be_bytes([
                                kind_bytes[0],
                                kind_bytes[1],
                                kind_bytes[2],
                                kind_bytes[3],
                            ]);
                            if kv != FrameKind::LogitsResponse as u32 {
                                return Err(cascadia_transport::TransportError::SocketClosed);
                            }
                            let (logits_t, _) = dg.recv().await?;
                            let mut g = upstream3.lock().await;
                            g.send_raw(&(FrameKind::LogitsResponse as u32).to_be_bytes())
                                .await?;
                            g.send(&logits_t).await?;
                        }
                        Ok::<_, cascadia_transport::TransportError>(())
                    })
                    .map_err(|e| EngineError::Backend(e.to_string()))?;
                }
                self.reply_owed = false;
                Ok(())
            }
        }
    }
}

pub struct OvDistSpecWorkerBuilder {
    pub pipeline_dir: PathBuf,
    pub rank: u32,
    pub total: u32,
    pub device: String,
    pub cache_dir: Option<String>,
    pub kv_cache_precision: Option<String>,
    pub dyn_quant_group: Option<String>,
    /// Extra `(key, value)` OV plugin properties plumbed verbatim from the CLI.
    pub ov_properties: Vec<(String, String)>,
    runtime: Option<OvRuntime>,
    inputs: std::collections::HashMap<String, String>,
    upstream: Option<Arc<tokio::sync::Mutex<ActivationServer>>>,
    downstream: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
    listen_host: String,
    listen_port: Option<u16>,
}

impl OvDistSpecWorkerBuilder {
    pub fn new(
        pipeline_dir: impl Into<PathBuf>,
        rank: u32,
        total: u32,
        device: impl Into<String>,
    ) -> Self {
        Self {
            pipeline_dir: pipeline_dir.into(),
            rank,
            total,
            device: device.into(),
            cache_dir: None,
            kv_cache_precision: None,
            dyn_quant_group: None,
            ov_properties: Vec::new(),
            runtime: None,
            inputs: std::collections::HashMap::new(),
            upstream: None,
            downstream: None,
            listen_host: "0.0.0.0".into(),
            listen_port: None,
        }
    }

    pub fn with_cache_dir(mut self, dir: impl Into<String>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
    pub fn with_kv_cache_precision(mut self, prec: impl Into<String>) -> Self {
        self.kv_cache_precision = Some(prec.into());
        self
    }
    pub fn with_dyn_quant_group(mut self, group: impl Into<String>) -> Self {
        self.dyn_quant_group = Some(group.into());
        self
    }
    /// Append extra `(key, value)` OV plugin properties (CLI perf flags).
    pub fn with_ov_properties(mut self, props: Vec<(String, String)>) -> Self {
        self.ov_properties.extend(props);
        self
    }

    fn plugin(&self) -> PluginConfig {
        let mut p = PluginConfig::new();
        if let Some(d) = &self.cache_dir {
            p = p.with("CACHE_DIR", d);
        }
        if let Some(p2) = &self.kv_cache_precision {
            p = p.with("KV_CACHE_PRECISION", p2);
        }
        if let Some(g) = &self.dyn_quant_group {
            p = p.with("DYNAMIC_QUANTIZATION_GROUP_SIZE", g);
        }
        for (key, val) in &self.ov_properties {
            p = p.with(key, val);
        }
        p
    }
}

#[async_trait]
impl Builder for OvDistSpecWorkerBuilder {
    fn configure_listen(&mut self, host: &str, port: u16) {
        self.listen_host = host.to_string();
        self.listen_port = Some(port);
    }

    async fn connect(&mut self, peers: PeerLayout) -> EngineResult<()> {
        let up = peers
            .upstream
            .ok_or_else(|| EngineError::PeerRejected("worker requires upstream".into()))?;
        let port = self
            .listen_port
            .ok_or_else(|| EngineError::PeerRejected("configure_listen() required".into()))?;
        let mut server = ActivationServer::new(self.listen_host.clone(), port);
        // The listener re-accepts after every drop, so take only the configured upstream.
        if let Some(host) =
            cascadia_transport::upstream_identity(&up.host, up.port, &self.listen_host, port)
        {
            info!(upstream = %up, "ov-dist-spec worker accepts only its upstream");
            server.allow_upstream(&host, up.port).await;
        }
        server
            .start()
            .await
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        self.upstream = Some(Arc::new(tokio::sync::Mutex::new(server)));
        if let Some(downstream) = peers.downstream {
            let mut client = ActivationClient::new(downstream.host, downstream.port);
            client
                .connect_with_timeout(Duration::from_secs(60))
                .await
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.downstream = Some(Arc::new(tokio::sync::Mutex::new(client)));
        }
        if let Some(srv) = &self.upstream {
            let srv = srv.clone();
            srv.lock()
                .await
                .accept()
                .await
                .map_err(|e| EngineError::Backend(e.to_string()))?;
        }
        Ok(())
    }

    /// Issue #76: wire a worker (ranks 1..N-1) with already-connected byte streams. A worker
    /// always has an upstream; it has a downstream unless it is the last stage — the same rule
    /// `build` uses for `is_last`. Pipeline-only, so the stage `LinkShape` has
    /// `ep_driver=false`, `ep_workers=0` and any EP link is rejected by the exact-match
    /// `check_connect_streams`. `configure_listen` is ignored on this path (no listener is opened).
    /// Stored in `self.upstream`/`self.downstream`, exactly where `connect` puts its accepted
    /// server and dialed client.
    async fn connect_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        let stage_downstream = self.rank + 1 < self.total;
        cascadia_engine::check_connect_streams(
            cascadia_engine::LinkShape::pipeline(true, stage_downstream),
            &links,
        )?;
        let cascadia_engine::StreamLinks {
            upstream,
            downstream,
            ..
        } = links;
        let upstream = upstream.expect("check_connect_streams guarantees Some upstream");
        self.upstream = Some(Arc::new(tokio::sync::Mutex::new(
            ActivationServer::from_stream(upstream),
        )));
        if let Some(downstream) = downstream {
            self.downstream = Some(Arc::new(tokio::sync::Mutex::new(
                ActivationClient::from_stream(downstream),
            )));
        }
        Ok(())
    }

    async fn load(&mut self, _shard: ShardSpec) -> EngineResult<LoadStream> {
        let mut events = Vec::new();
        let stage_dir = {
            let p = self.pipeline_dir.join(format!("stage_{}", self.rank));
            if p.is_dir() {
                p
            } else {
                self.pipeline_dir.clone()
            }
        };
        let stage_cfg = read_stage_config(&stage_dir)?;
        let is_last = self.rank == self.total - 1;
        if is_last && !stage_cfg.has_head {
            return Err(EngineError::ShardRejected(format!(
                "last stage (rank {}) expected has_head=true",
                self.rank
            )));
        }
        if stage_cfg
            .export_version
            .as_deref()
            .unwrap_or_default()
            .starts_with("v3")
        {
            return Err(EngineError::ShardRejected(
                "worker requires v5 shards".into(),
            ));
        }
        let plugin = self.plugin();
        events.push(LoadProgress::message(format!(
            "compiling stage {}",
            self.rank
        )));
        let xml_path = stage_dir.join("openvino_model.xml");
        let runtime =
            OvRuntime::compile(xml_path.to_str().unwrap_or_default(), &self.device, &plugin)
                .map_err(map_ov_err)?;
        self.inputs = v5_inputs(&runtime)?;
        for k in [
            "hidden_states",
            "attention_mask",
            "position_ids",
            "beam_idx",
        ] {
            if !self.inputs.contains_key(k) {
                return Err(EngineError::Backend(format!(
                    "stage {} IR is missing v5 input: {k}",
                    self.rank
                )));
            }
        }
        self.runtime = Some(runtime);
        events.push(LoadProgress::ready());
        Ok(Box::pin(stream::iter(events)))
    }

    fn build(self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        let runtime = self.runtime.ok_or(EngineError::NotLoaded)?;
        let upstream = self.upstream.ok_or(EngineError::NotConnected)?;
        let is_last = self.rank == self.total - 1;
        Ok(Box::new(OvDistSpecWorkerEngine {
            is_last,
            runtime,
            inputs: self.inputs,
            upstream,
            downstream: self.downstream,
            runtime_handle: tokio::runtime::Handle::current(),
            reply_owed: false,
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: std::sync::Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
            #[cfg(feature = "kv_coord")]
            kv_handoff: std::sync::Arc::new(crate::kv_coordination::KvHandoffMailbox::new()),
            #[cfg(feature = "kv_coord")]
            kv_model_id: self.pipeline_dir.to_string_lossy().into_owned(),
            state_restored: false,
        }))
    }
}

// -------- Issue-34 §8: KvCoordination for the dist-spec head + worker --------

#[cfg(feature = "kv_coord")]
impl OvDistSpecEngine {
    /// head = rank 0 (holds draft + target stage0); workers are ranks 1.. .
    /// MODEL-level fp (the target pipeline dir — identical on every rank of a chain), NOT per-rank: a
    /// cross-chain pull asserts ONE fingerprint (the entry head's) for every rank's GET, so a per-rank
    /// fp would reject rank>0. Mirrors qwen36 (fcd3e4e). Identical sharding across chains guards the
    /// stage span, replacing the dropped per-rank component.
    fn kv_fingerprint(&self) -> u64 {
        crate::kv_coordination::fnv1a64(self.kv_model_id.as_bytes())
    }
    /// Snapshot draft + target stage0 into one bundle keyed by `tokens`, and broadcast CAPTURE down
    /// the target chain so every worker rank stashes its slice. Best-effort.
    fn kv_capture(&mut self, tenant: &str, tokens: Vec<i32>) {
        let (Some(d), Some(s)) = (self.draft.kv_blob(), self.target.stage0_blob()) else {
            return;
        };
        // Compact away spec-decode's proposed-then-rejected positions so the stored blob is dense +
        // self-describing (draft and target each use their own mask). Skip capture if either fails —
        // a padded blob would crash/attend junk on warm-resume (next resume falls back to cold).
        let (Some(d), Some(s)) = (
            crate::kv_coordination::kv_compact_blob(&d, self.draft.valid_prefix()),
            crate::kv_coordination::kv_compact_blob(&s, self.target.valid_prefix()),
        ) else {
            warn!("ov-dist-spec: KV compaction failed; skip capture");
            return;
        };
        let blob = crate::kv_coordination::frame_blobs(&[d, s]);
        let epoch = crate::kv_coordination::synth_epoch(&tokens);
        if let Err(e) = self.target.capture_downstream(epoch, &tokens, tenant) {
            warn!(error = %e, "ov-dist-spec: CAPTURE broadcast failed (best-effort)");
        }
        // Mirror into the lock-free holder cache so a busy driver serves this turn's KV unblocked.
        self.kv_share
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .capture(tenant, tokens.clone(), blob.clone());
        self.kv.capture(tenant, tokens, blob);
    }

    /// Try to warm-resume: restore draft + target-stage0 + the whole target chain (all-or-nothing)
    /// for a cached strict prefix. Returns the warm prefix length (0 ⇒ cold). On partial restore,
    /// resets everything cold (a partial restore would corrupt spec-decode).
    fn kv_try_warm_resume(&mut self, tenant: &str, prompt_ids: &[i64]) -> usize {
        // Spec-decode leaves the KV padded with proposed-then-rejected tokens (rig: draft 148 / target
        // 168 deep for a 98-token accepted prefix). `kv_capture` now compacts every rank's blob with its
        // host valid_mask (shipped down the CAPTURE chain), so stored blobs are dense + self-describing —
        // restorable like any other engine. After compaction the draft sits exactly one token behind the
        // target (the target holds the last bonus token the draft hasn't fed yet); the resume below
        // catches the draft up so both align before `start_task` feeds one shared suffix.
        let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
        let Some((blob, len, plane_pulled)) = self.kv.take_warm(tenant, &prompt_i32) else {
            return 0;
        };
        let Some(parts) = crate::kv_coordination::unframe_blobs(&blob) else {
            return 0;
        };
        if parts.len() != 2 {
            return 0;
        }
        let epoch = crate::kv_coordination::synth_epoch(&prompt_i32[..len]);
        // Cross-chain: hand the pulled downstream slice to the tail inline (stash_downstream_rank stashed
        // it under `epoch`; single-slot fallback for the 2-stage move). Empty ⇒ same-chain (tail restores
        // from its own CAPTURE).
        let carried = self
            .kv
            // Driver is rank 0 (rank>0 runs the worker engine), so this RESTORE addresses rank 1.
            .take_downstream(epoch, 1)
            .or_else(|| self.kv.take_downstream_single(1))
            .unwrap_or_default();
        let ok = self.draft.kv_restore(&parts[0])
            && self.target.stage0_restore(&parts[1])
            && self
                .target
                .restore_downstream(epoch, carried)
                .unwrap_or(false);
        if ok {
            // Each model's cursor = its real KV depth, not the token count (off-by-one — see
            // kv_seq_from_blob). Steady state: draft is 0..=1 behind the target. Align to the target by
            // feeding the draft the gap token(s) (their KV is exactly what the target already holds), so
            // `start_task`'s single shared suffix feed lands at the right position on both. Draft ahead,
            // or a wider gap, can't be reconciled by one suffix ⇒ cold.
            // Neither position may be CLAMPED or GUESSED. The guard below exists to reject a draft that
            // is ahead of the target, and both `.min(len)` and `unwrap_or(len)` erased exactly that
            // signal: a draft deeper than the matched prefix — or one whose depth failed to parse — came
            // back as `d_pos == len == t_pos`, which reads as a legal zero gap. `kv_set_pos` then pointed
            // the draft past what its tensors actually hold and the next shared-suffix feed died inside
            // OpenVINO's eltwise broadcast ("Argument shapes are inconsistent"), taking the turn (and the
            // engine) with it. Rig: warm_prefix=98/d_pos=97 resumed cleanly; warm_prefix=154/d_pos=154
            // faulted. Unknown depth is now cold, not a fabricated position — cold is always recoverable.
            let (Some(d_pos), Some(t_raw)) = (
                crate::kv_coordination::kv_seq_from_blob(&parts[0]),
                crate::kv_coordination::kv_seq_from_blob(&parts[1]),
            ) else {
                warn!("ov-dist-spec: draft/target KV depth unreadable; cold reprefill");
                self.target.kv_scrub();
                self.draft.kv_scrub();
                return 0;
            };
            let t_pos = match warm_depth(d_pos, t_raw, len) {
                WarmDepth::Resume { t_pos } => t_pos,
                WarmDepth::TargetDeeperThanKey => {
                    // The target holds positions the cache key does not name (a round fed past
                    // the turn's last emitted token). Clamping the cursor to `len` would leave it
                    // short of the restored KV, and the next feed's attention mask would no
                    // longer match the KV length (an OpenVINO eltwise shape failure). Cold.
                    warn!(
                        t_raw,
                        len, "ov-dist-spec: restored target KV is deeper than the cache key; cold reprefill"
                    );
                    self.target.kv_scrub();
                    self.draft.kv_scrub();
                    return 0;
                }
                WarmDepth::DraftOutOfRange => {
                    warn!(
                        d_pos,
                        t_raw,
                        len,
                        "ov-dist-spec: draft/target KV depth out of range; cold reprefill"
                    );
                    self.target.kv_scrub();
                    self.draft.kv_scrub();
                    return 0;
                }
            };
            self.target.kv_set_pos(t_pos);
            self.draft.kv_set_pos(d_pos);
            // Catch the draft up to the target (gap is prompt[d_pos..t_pos], the accepted tail).
            if d_pos < t_pos && self.draft.feed(&prompt_ids[d_pos..t_pos]).is_err() {
                self.target.kv_scrub();
                self.draft.kv_scrub();
                return 0;
            }
            info!(
                warm_prefix = t_pos,
                d_pos,
                matched = len,
                plane_pulled,
                "ov-dist-spec pipeline warm-resumed"
            );
            t_pos
        } else {
            // Restore failed (possibly partial) or the chain NAK'd after a full apply — either
            // way donor state may be live; reset_state alone cannot clear it.
            warn!("ov-dist-spec: warm restore abandoned; scrubbing cold");
            self.target.kv_scrub();
            self.draft.kv_scrub();
            0
        }
    }
}

/// The warm-resume decision on restored KV depths (see `kv_try_warm_resume`).
#[cfg(any(feature = "kv_coord", test))]
#[derive(Debug, PartialEq, Eq)]
enum WarmDepth {
    /// Resume: the target's cursor goes to `t_pos` (its real depth); the draft is caught up to it.
    Resume { t_pos: usize },
    /// The restored target KV is deeper than the `len` tokens the cache key names.
    TargetDeeperThanKey,
    /// The draft is ahead of the target, or more than one token behind it.
    DraftOutOfRange,
}

/// Decide a warm resume from the restored draft depth `d_pos`, target depth `t_raw` and the
/// matched cache-key length `len`. Neither depth is clamped: a cursor that differs from what the
/// tensors hold makes the next feed's attention mask disagree with the KV length. The target
/// normally sits at `len - 1` (the turn's last emitted token was never fed) or `len`; deeper is
/// cold. The draft must be level with the target or one token behind (fed the gap on resume).
#[cfg(any(feature = "kv_coord", test))]
fn warm_depth(d_pos: usize, t_raw: usize, len: usize) -> WarmDepth {
    if t_raw > len {
        WarmDepth::TargetDeeperThanKey
    } else if d_pos <= t_raw && t_raw - d_pos <= 1 {
        WarmDepth::Resume { t_pos: t_raw }
    } else {
        WarmDepth::DraftOutOfRange
    }
}

#[cfg(feature = "kv_coord")]
impl cascadia_engine::KvCoordination for OvDistSpecEngine {
    fn model_fingerprint(&self) -> u64 {
        self.kv_fingerprint()
    }
    fn layout_version(&self) -> u16 {
        cascadia_kv_wire::OPAQUE_KV_LAYOUT
    }
    fn engine_rev(&self) -> u64 {
        crate::kv_coordination::KV_ENGINE_REV
    }
    fn tokenize(&self, text: &str) -> Option<Vec<i32>> {
        let enc = self.tokenizer.encode(text, false).ok()?;
        Some(enc.get_ids().iter().map(|&u| u as i32).collect())
    }
    fn lookup(&mut self, partner: &str, token_ids: &[i32]) -> Option<(u64, u32)> {
        self.kv.lookup(partner, token_ids)
    }
    fn export(
        &mut self,
        partner: &str,
        expected_epoch: u64,
        expected_len: u32,
    ) -> Option<(cascadia_kv_wire::Manifest, Vec<(Vec<u8>, Vec<u8>)>)> {
        let fp = self.kv_fingerprint();
        let (prefix, blob) = self.kv.serve(partner, expected_epoch, expected_len)?;
        Some(crate::kv_coordination::blob_to_wire(
            &prefix,
            &blob,
            partner,
            fp,
            expected_epoch,
        ))
    }
    fn insert(
        &mut self,
        partner: &str,
        manifest: &cascadia_kv_wire::Manifest,
        payloads: &[(Vec<u8>, Vec<u8>)],
    ) -> Result<(), ()> {
        let (tokens, blob) = crate::kv_coordination::wire_to_blob(manifest, payloads).ok_or(())?;
        // H.1b hard gate (§12.10.0a): key on the ASSERTED partner, never `manifest.partner`, which
        // the serving holder stamps and nothing validates.
        self.kv.insert_both(partner, tokens, blob);
        Ok(())
    }
    // Issue-34 cross-chain CHAIN path: a downstream rank's pulled blob can't be used locally; stash it
    // under the content epoch so `restore_downstream` ships it inline in the RESTORE frame to that rank.
    // Without this the trait default returns Err ⇒ the head drops every downstream rank's pulled blob,
    // the pull votes cold (no hit), and the tail never receives a carried slice. Mirrors ov-runtime/qwen36.
    fn stash_downstream_rank(
        &mut self,
        rank: u16,
        manifest: &cascadia_kv_wire::Manifest,
        payloads: &[(Vec<u8>, Vec<u8>)],
    ) -> Result<(), ()> {
        let (_tokens, blob) = crate::kv_coordination::wire_to_blob(manifest, payloads).ok_or(())?;
        let epoch = crate::kv_coordination::synth_epoch(&manifest.token_ids);
        self.kv.stash_downstream(epoch, rank, blob);
        Ok(())
    }
}

#[cfg(feature = "kv_coord")]
impl OvDistSpecWorkerEngine {
    /// MODEL-level fp — identical on every rank so a cross-chain pull's single asserted fingerprint
    /// matches rank>0 GETs. See the driver's `kv_fingerprint` for the full rationale (fcd3e4e).
    fn kv_fingerprint(&self) -> u64 {
        crate::kv_coordination::fnv1a64(self.kv_model_id.as_bytes())
    }
    /// Drain the plane hand-off mailbox and apply the parked slice, if any. See
    /// [`crate::kv_coordination::drain_handoff`]; called from `FrameKind::Restore` for the same two
    /// reasons ov-runtime calls it from `OPCODE_RESTORE`: it lands before the turn's forward, and it
    /// is the only site on the same stream as the commit that parks the slice.
    ///
    /// Position 0 because a worker holds no KV cursor of its own — the driver owns the spec-decode
    /// positions — so the depth guard has nothing to compare against.
    fn drain_kv_handoff(&mut self, expected_epoch: u64) -> bool {
        let mailbox = std::sync::Arc::clone(&self.kv_handoff);
        let fp = self.kv_fingerprint();
        let runtime = &mut self.runtime;
        let state_restored = &mut self.state_restored;
        crate::kv_coordination::drain_handoff(&mailbox, fp, 0, expected_epoch, |blob| {
            // Set before the attempt: a failed set_state may be PARTIAL.
            *state_restored = true;
            match runtime.set_state_blob(blob) {
                Ok(()) => true,
                Err(e) => {
                    warn!(error = %e, "ov-dist-spec worker: set_state(handoff) failed; rank cold");
                    // reset_state cannot scrub a partial set; rebuild (flag cleared on success).
                    if let Err(e2) = crate::runtime::clear_ov_state(runtime, state_restored) {
                        error!(error = %e2, "ov-dist-spec worker: recreate_request scrub failed; KV state may be dirty");
                    }
                    false
                }
            }
        })
    }
    /// Scrub the worker request after a failed (possibly partial) `set_state_blob` —
    /// `reset_state` cannot clear post-`set_state` residue, and the head's cold fallback
    /// only sends Reset, which bottoms out in exactly that insufficient scrub.
    fn kv_worker_scrub(&mut self) {
        // A failed rebuild keeps `state_restored` set so the next Reset retries it.
        if let Err(e) =
            crate::runtime::scrub_restore_now(&mut self.runtime, &mut self.state_restored)
        {
            error!(error = %e, "ov-dist-spec worker: recreate_request scrub failed; KV state may be dirty");
        }
    }
    fn kv_ack_upstream(&mut self, ack_kind: u32, payload: &[u8]) -> Result<(), EngineError> {
        let up = self.upstream.clone();
        let payload = payload.to_vec();
        run_async(&self.runtime_handle, async move {
            let mut g = up.lock().await;
            g.send_raw(&ack_kind.to_be_bytes()).await?;
            if !payload.is_empty() {
                g.send_raw(&payload).await?;
            }
            Ok::<_, cascadia_transport::TransportError>(())
        })
        .map_err(|e| EngineError::Backend(e.to_string()))
    }
    /// Relay CAPTURE on. `tenant` is the one the frame carried (empty on a v1 frame) — a worker has
    /// no other source for it, so the relayed frame keeps whatever shape it arrived in.
    fn kv_chain_capture(
        &mut self,
        epoch: u64,
        tokens: &[i32],
        valid: &[i64],
        tenant: &str,
    ) -> Result<(), EngineError> {
        let Some(down) = self.downstream.clone() else {
            return Ok(());
        };
        let (kind, body) = if tenant.is_empty() {
            (
                FrameKind::Capture,
                crate::kv_coordination::capture_body_bytes_masked(epoch, tokens, valid),
            )
        } else {
            (
                FrameKind::CaptureV2,
                crate::kv_coordination::capture_body_bytes_masked_v2(epoch, tokens, valid, tenant),
            )
        };
        run_async(&self.runtime_handle, async move {
            let mut g = down.lock().await;
            g.send_raw(&(kind as u32).to_be_bytes()).await?;
            g.send_raw(&(body.len() as u32).to_be_bytes()).await?;
            g.send_raw(&body).await?;
            // Bounded + close-on-elapse (see KV_ACK_TIMEOUT): a mid-rank wedged on a silent
            // downstream otherwise never acks upstream either, wedging the whole chain.
            match tokio::time::timeout(KV_ACK_TIMEOUT, g.recv_raw(4)).await {
                Ok(kb) => {
                    let kb = kb?;
                    if u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]])
                        != FrameKind::CaptureAck as u32
                    {
                        return Err(cascadia_transport::TransportError::SocketClosed);
                    }
                    Ok(())
                }
                Err(_) => {
                    g.close().await;
                    Err(cascadia_transport::TransportError::Io(
                        std::io::Error::other(
                            "capture relay ack timed out; connection dropped to avoid pairing the \
                         late ack with the next exchange",
                        ),
                    ))
                }
            }
        })
        .map_err(|e| EngineError::Backend(e.to_string()))
    }
    fn kv_chain_restore(&mut self, epoch: u64) -> Result<bool, EngineError> {
        let Some(down) = self.downstream.clone() else {
            return Ok(true);
        };
        run_async(&self.runtime_handle, async move {
            let mut g = down.lock().await;
            g.send_raw(&(FrameKind::Restore as u32).to_be_bytes())
                .await?;
            g.send_raw(&epoch.to_le_bytes()).await?;
            // MUST match the reader's [epoch:8][carried_len:8 LE][carried]. Omitting carried_len made
            // every rank1→rank2 hop malformed: the receiver blocks reading a length that never arrives
            // while this side blocks on the ack (or, if any later bytes land, reads them AS the length).
            // Zero-length is the correct value here — a mid-chain rank only ever receives its OWN
            // carried slice, never the next rank's, so downstream restores from its own CAPTURE. On a
            // cross-chain move a 3rd+ rank has no capture under the donor epoch, so it verdicts 0 and
            // the chain cold-resets: correct-and-cold rather than a desynced stream.
            g.send_raw(&0u64.to_le_bytes()).await?;
            // Bounded + close-on-elapse (see KV_ACK_TIMEOUT).
            match tokio::time::timeout(KV_ACK_TIMEOUT, async {
                let kb = g.recv_raw(4).await?;
                if u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]) != FrameKind::RestoreAck as u32
                {
                    return Err(cascadia_transport::TransportError::SocketClosed);
                }
                let vb = g.recv_raw(1).await?;
                Ok(vb.first() == Some(&1))
            })
            .await
            {
                Ok(r) => r,
                Err(_) => {
                    g.close().await;
                    Err(cascadia_transport::TransportError::Io(
                        std::io::Error::other(
                            "restore relay ack timed out; connection dropped to avoid pairing the \
                         late ack with the next exchange",
                        ),
                    ))
                }
            }
        })
        .map_err(|e| EngineError::Backend(e.to_string()))
    }
}

#[cfg(feature = "kv_coord")]
impl cascadia_engine::KvCoordination for OvDistSpecWorkerEngine {
    fn model_fingerprint(&self) -> u64 {
        self.kv_fingerprint()
    }
    fn layout_version(&self) -> u16 {
        cascadia_kv_wire::OPAQUE_KV_LAYOUT
    }
    fn engine_rev(&self) -> u64 {
        crate::kv_coordination::KV_ENGINE_REV
    }
    fn tokenize(&self, _text: &str) -> Option<Vec<i32>> {
        None // workers have no tokenizer + never NEGOTIATE
    }
    fn lookup(&mut self, _partner: &str, _token_ids: &[i32]) -> Option<(u64, u32)> {
        None
    }
    fn export(
        &mut self,
        partner: &str,
        expected_epoch: u64,
        expected_len: u32,
    ) -> Option<(cascadia_kv_wire::Manifest, Vec<(Vec<u8>, Vec<u8>)>)> {
        let fp = self.kv_fingerprint();
        let (prefix, blob) = self.kv.serve(partner, expected_epoch, expected_len)?;
        Some(crate::kv_coordination::blob_to_wire(
            &prefix,
            &blob,
            partner,
            fp,
            expected_epoch,
        ))
    }
    fn insert(
        &mut self,
        partner: &str,
        manifest: &cascadia_kv_wire::Manifest,
        payloads: &[(Vec<u8>, Vec<u8>)],
    ) -> Result<(), ()> {
        let (tokens, blob) = crate::kv_coordination::wire_to_blob(manifest, payloads).ok_or(())?;
        // H.1b hard gate (§12.10.0a): key on the ASSERTED partner, never `manifest.partner`, which
        // the serving holder stamps and nothing validates.
        self.kv.insert_both(partner, tokens, blob);
        Ok(())
    }
    // Issue-34 cross-chain CHAIN path: a downstream rank's pulled blob can't be used locally; stash it
    // under the content epoch so `restore_downstream` ships it inline in the RESTORE frame to that rank.
    // Without this the trait default returns Err ⇒ the head drops every downstream rank's pulled blob,
    // the pull votes cold (no hit), and the tail never receives a carried slice. Mirrors ov-runtime/qwen36.
    fn stash_downstream_rank(
        &mut self,
        rank: u16,
        manifest: &cascadia_kv_wire::Manifest,
        payloads: &[(Vec<u8>, Vec<u8>)],
    ) -> Result<(), ()> {
        let (_tokens, blob) = crate::kv_coordination::wire_to_blob(manifest, payloads).ok_or(())?;
        let epoch = crate::kv_coordination::synth_epoch(&manifest.token_ids);
        self.kv.stash_downstream(epoch, rank, blob);
        Ok(())
    }
}

// -------- shared eos lookup (re-exported across crate via runtime.rs) --------

#[derive(Debug, Deserialize, Default)]
struct GenerationCfg {
    #[serde(default)]
    eos_token_id: Option<EosId>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EosId {
    One(u32),
    Many(Vec<u32>),
}

/// Return ALL EOS token ids configured for the model. Mirrors the same
/// fix applied to runtime.rs — Llama 3.x lists multiple EOS tokens
/// (`<|end_of_text|>`, `<|eom_id|>`, `<|eot_id|>`) and the chat-end one
/// is usually the LAST entry. spec_decode_greedy itself doesn't check
/// EOS (no parameter), so the caller (OvDistSpecEngine::step) truncates
/// the returned token vector at the first match.
fn lookup_eos(model_dir: &std::path::Path) -> Vec<u32> {
    for fname in ["generation_config.json", "config.json"] {
        let p = model_dir.join(fname);
        if let Ok(bytes) = std::fs::read(&p) {
            if let Ok(g) = serde_json::from_slice::<GenerationCfg>(&bytes) {
                return match g.eos_token_id {
                    Some(EosId::One(id)) => vec![id],
                    Some(EosId::Many(ids)) => ids,
                    None => Vec::new(),
                };
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A spec round's tokens decode with the tool-call markers kept, against
    /// bytes decoded the same way.
    #[test]
    fn decode_delta_streams_the_tool_call_markers() {
        use crate::decode_keep::{tests as dk, tool_marker_ids};
        let tok = dk::marker_tokenizer();
        let keep = tool_marker_ids(&tok);
        let mut emitted: Vec<u8> = Vec::new();
        let mut client = String::new();
        for n in 1..=dk::CALL_IDS.len() {
            let ids: Vec<i64> = dk::CALL_IDS[..n].iter().map(|&t| t as i64).collect();
            client.push_str(&decode_delta(
                &tok,
                &ids,
                &mut emitted,
                n < dk::CALL_IDS.len(),
                &keep,
            ));
        }
        assert_eq!(client, dk::CALL_TEXT);
    }
    use cascadia_transport::{ActivationClient, ActivationServer};

    /// A finished answer says why it ended: its last token is EOS → `stop`;
    /// it reached `max_tokens` → `length` (it used to carry no reason, so
    /// every capped answer read as `stop`).
    #[test]
    fn finished_answer_reports_length_at_the_cap_and_stop_at_eos() {
        use cascadia_types::FinishReason::{Length, Stop};
        let eos = [2u32];
        assert_eq!(spec_finish_reason(Some(7), &eos, 4, 4), Length);
        assert_eq!(spec_finish_reason(Some(2), &eos, 3, 4), Stop);
        assert_eq!(spec_finish_reason(Some(2), &eos, 4, 4), Stop);
        assert_eq!(spec_finish_reason(None, &eos, 0, 4), Stop);
    }

    /// The prompt count rides the first chunk, so an answer cut before its
    /// final chunk still has it.
    #[test]
    fn first_chunk_carries_the_prompt_count() {
        let active = ActiveSpec {
            task: GenerationTask::new("t", "hello"),
            #[cfg(feature = "kv_coord")]
            prompt_ids: vec![1, 2, 3],
            prompt_tokens: 3,
            out: vec![5],
            resume_seed_len: 0,
            emitted: Vec::new(),
            prev_correction: 5,
            d_last_logit: Vec::new(),
            stats: SpecDecodeStats::default(),
            initialized: true,
            grammar: None,
            first_end: None,
        };
        let c = first_token_chunk(5, String::new(), &active);
        assert_eq!(c.prompt_tokens, Some(3));
        assert_eq!(c.token_id, 5);
        assert_eq!(c.token_count(), 1);
        assert!(!c.is_final);
    }

    /// `decode_delta` used to remember a byte LENGTH and slice `full[len..]`.
    /// Its only guard was `full.len() <= last_text_len`, which catches a decode
    /// that got shorter but not one that grew while the boundary moved: a
    /// 3-byte U+FFFD run resolving into a 4-byte glyph leaves the offset inside
    /// that glyph, and slicing a `str` off a char boundary PANICS — taking the
    /// worker down, not just corrupting one response.
    #[test]
    fn delta_survives_a_replacement_run_resolving_into_a_wider_glyph() {
        let decodes = ["abc", "abc\u{FFFD}", "abc\u{1F600}", "abc\u{1F600}!"];
        // The offset the old code would have sliced at, inside the emoji.
        let stale = "abc\u{FFFD}".len();
        assert!(
            !"abc\u{1F600}".is_char_boundary(stale),
            "this sequence is only interesting because the offset lands mid-glyph"
        );

        let mut emitted: Vec<u8> = Vec::new();
        let mut client = String::new();
        for (i, full) in decodes.iter().enumerate() {
            let (delta, _) = advance_emitted(&mut emitted, full.as_bytes(), i + 1 < decodes.len());
            client.push_str(&delta);
        }
        assert_eq!(client, "abc\u{1F600}!");
        assert!(!client.contains('\u{FFFD}'));
    }

    #[test]
    fn frame_kind_roundtrip() {
        for k in [
            FrameKind::Forward,
            FrameKind::Reset,
            FrameKind::LogitsResponse,
        ] {
            let bytes = (k as u32).to_be_bytes();
            let v = u32::from_be_bytes(bytes);
            assert_eq!(FrameKind::from_u32(v), Some(k));
        }
    }

    #[test]
    fn frame_kind_unknown_returns_none() {
        assert_eq!(FrameKind::from_u32(99), None);
        assert_eq!(FrameKind::from_u32(0), None);
        assert_eq!(FrameKind::from_u32(2), None); // gap between 1 and 3
    }

    // ---- structured output: grammar-masked verify ----

    /// EOS of the single-byte test vocab.
    const TEST_EOS: u32 = 261;
    /// A control byte JSON never allows: the raw argmax that the mask must reject.
    const BAD: u8 = 0x01;
    const OK_ENUM: &str = r#"{"type":"string","enum":["ok"]}"#;
    const INTEGER: &str = r#"{"type":"integer"}"#;
    const WEATHER: &str = r#"{"type":"object","properties":{"city":{"type":"string"},"temperature_celsius":{"type":"number"},"conditions":{"type":"string","enum":["sunny","cloudy","rainy"]}},"required":["city","temperature_celsius","conditions"],"additionalProperties":false}"#;
    const WEATHER_DOC: &str =
        r#"{"city": "Paris", "temperature_celsius": 18, "conditions": "sunny"}"#;

    fn test_factory() -> GrammarFactory {
        GrammarFactory::single_byte_for_tests()
    }

    fn json_spec(body: &str) -> cascadia_types::GrammarSpec {
        cascadia_types::GrammarSpec::json_schema(body)
    }

    fn compiled(gf: &GrammarFactory, body: &str) -> CompiledGrammar {
        gf.compile(&json_spec(body)).unwrap()
    }

    fn ids(s: &str) -> Vec<i64> {
        s.bytes().map(i64::from).collect()
    }

    /// A row of `width` zeros with the given `(token, logit)` peaks.
    fn row(width: usize, peaks: &[(u32, f32)]) -> Vec<f32> {
        let mut r = vec![0.0f32; width];
        for &(t, l) in peaks {
            r[t as usize] = l;
        }
        r
    }

    fn peak(width: usize, t: u8) -> Vec<f32> {
        row(width, &[(t as u32, 10.0)])
    }

    fn refs(rows: &[Vec<f32>]) -> Vec<&[f32]> {
        rows.iter().map(Vec::as_slice).collect()
    }

    #[test]
    fn masked_accept_takes_matching_drafts_and_the_masked_bonus() {
        let gf = test_factory();
        let w = gf.mask_width();
        let mut mask = start_grammar(&compiled(&gf, OK_ENUM), &[]).unwrap();
        let rows = vec![peak(w, b'"'), peak(w, b'o'), peak(w, b'k')];
        let r = masked_accept(&mut mask, &refs(&rows), &ids("\"o"), &[TEST_EOS], 16).unwrap();
        assert_eq!(
            r,
            MaskedRound {
                tokens: ids("\"ok"),
                kept: 2,
                end: None
            }
        );
        // The matcher advanced over exactly the emitted tokens: only `"` may follow.
        assert!(mask.allowed(b'"' as u32));
        assert!(!mask.allowed(b'k' as u32));
    }

    #[test]
    fn masked_accept_rejects_a_disallowed_draft_equal_to_the_raw_argmax() {
        let gf = test_factory();
        let w = gf.mask_width();
        let mut mask = start_grammar(&compiled(&gf, OK_ENUM), &[]).unwrap();
        // Raw argmax of row 0 is BAD and so is the draft; the masked argmax is `"`.
        let rows = vec![
            row(w, &[(BAD as u32, 10.0), (b'"' as u32, 5.0)]),
            peak(w, b'o'),
        ];
        let r = masked_accept(&mut mask, &refs(&rows), &[BAD as i64], &[TEST_EOS], 16).unwrap();
        assert_eq!(
            r,
            MaskedRound {
                tokens: ids("\""),
                kept: 0,
                end: None
            }
        );
        assert!(mask.allowed(b'o' as u32));
    }

    #[test]
    fn masked_accept_stops_at_a_grammar_finish_mid_round() {
        let gf = test_factory();
        let w = gf.mask_width();
        let mut mask = start_grammar(&compiled(&gf, OK_ENUM), &ids("\"o")).unwrap();
        let rows = vec![peak(w, b'k'), peak(w, b'"'), peak(w, b'X'), peak(w, b'Y')];
        let r = masked_accept(&mut mask, &refs(&rows), &ids("k\"X"), &[TEST_EOS], 16).unwrap();
        assert_eq!(
            r,
            MaskedRound {
                tokens: ids("k\""),
                kept: 2,
                end: Some(MaskedEnd::Finished)
            }
        );
        assert!(mask.finished());
    }

    #[test]
    fn masked_accept_does_not_emit_eos() {
        let gf = test_factory();
        let w = gf.mask_width();
        let mut mask = start_grammar(&compiled(&gf, INTEGER), &ids("12")).unwrap();
        let rows = vec![peak(w, b'3'), row(w, &[(TEST_EOS, 10.0)]), peak(w, b'5')];
        let r = masked_accept(&mut mask, &refs(&rows), &ids("34"), &[TEST_EOS], 16).unwrap();
        assert_eq!(
            r,
            MaskedRound {
                tokens: ids("3"),
                kept: 1,
                end: Some(MaskedEnd::Eos)
            }
        );
    }

    #[test]
    fn masked_accept_emits_the_token_that_reaches_the_budget_and_nothing_after() {
        let gf = test_factory();
        let w = gf.mask_width();
        let mut mask = start_grammar(&compiled(&gf, OK_ENUM), &[]).unwrap();
        let rows = vec![peak(w, b'"'), peak(w, b'o'), peak(w, b'k')];
        let r = masked_accept(&mut mask, &refs(&rows), &ids("\"o"), &[TEST_EOS], 1).unwrap();
        assert_eq!(
            r,
            MaskedRound {
                tokens: ids("\""),
                kept: 1,
                end: Some(MaskedEnd::Budget)
            }
        );
    }

    #[test]
    fn masked_accept_reports_a_finish_that_lands_on_the_budget_as_finished() {
        let gf = test_factory();
        let w = gf.mask_width();
        let mut mask = start_grammar(&compiled(&gf, OK_ENUM), &ids("\"ok")).unwrap();
        let rows = vec![peak(w, b'"'), peak(w, b'X')];
        let r = masked_accept(&mut mask, &refs(&rows), &ids("\""), &[TEST_EOS], 1).unwrap();
        assert_eq!(r.end, Some(MaskedEnd::Finished));
        assert_eq!(MaskedEnd::Finished.finish_reason(), FinishReason::Stop);
        assert_eq!(MaskedEnd::Eos.finish_reason(), FinishReason::Stop);
        assert_eq!(MaskedEnd::Budget.finish_reason(), FinishReason::Length);
    }

    #[test]
    fn masked_accept_dead_end_is_an_error_not_an_unmasked_pick() {
        let gf = test_factory();
        let mut mask = start_grammar(&compiled(&gf, OK_ENUM), &[]).unwrap();
        // A row narrower than any allowed token: nothing in it is allowed.
        let narrow = vec![10.0f32; 4];
        let rows = vec![narrow.clone(), narrow];
        assert!(masked_accept(&mut mask, &refs(&rows), &[BAD as i64], &[TEST_EOS], 16).is_err());
    }

    fn kv(target_rewind: usize, draft_rewind: usize, draft_feed: DraftFeed) -> RoundKv {
        RoundKv {
            target_rewind,
            draft_rewind,
            draft_feed,
        }
    }

    #[test]
    fn round_kv_open_round() {
        use DraftFeed::*;
        // k = 4: the draft model fed 3 drafts past prev_correction.
        assert_eq!(round_kv(4, 3, 0, false), kv(4, 3, Correction));
        assert_eq!(round_kv(4, 3, 2, false), kv(2, 1, Correction));
        assert_eq!(round_kv(4, 3, 3, false), kv(1, 0, Correction));
        assert_eq!(round_kv(4, 3, 4, false), kv(0, 0, LastDraftThenCorrection));
        // k = 1: one draft, never fed to the draft model.
        assert_eq!(round_kv(1, 0, 0, false), kv(1, 0, Correction));
        assert_eq!(round_kv(1, 0, 1, false), kv(0, 0, LastDraftThenCorrection));
    }

    #[test]
    fn round_kv_ended_round() {
        use DraftFeed::*;
        assert_eq!(round_kv(4, 3, 0, true), kv(4, 3, Nothing));
        assert_eq!(round_kv(4, 3, 2, true), kv(2, 1, Nothing));
        assert_eq!(round_kv(4, 3, 4, true), kv(0, 0, Nothing));
        assert_eq!(round_kv(1, 0, 0, true), kv(1, 0, Nothing));
        assert_eq!(round_kv(1, 0, 1, true), kv(0, 0, Nothing));
    }

    /// Track both caches' depths through one round for every shape a round can
    /// take. An open round must leave the target holding everything up to the
    /// correction and the draft one past it (it has fed the correction); an
    /// ended round must leave the draft at most one behind the target and never
    /// ahead (what a warm resume accepts). No rewind may reach back past what
    /// the round itself added.
    #[test]
    fn round_kv_keeps_draft_and_target_aligned() {
        for k in 1..=5usize {
            for drafts_len in 1..=k {
                let d_advanced = drafts_len - 1;
                for kept in 0..=drafts_len {
                    for ended in [false, true] {
                        let ctx = format!("len={drafts_len} kept={kept} ended={ended}");
                        let r = round_kv(drafts_len, d_advanced, kept, ended);
                        // Before the round: target at depth t0 (prev_correction not
                        // yet in it), draft at t0 + 1 (prev_correction fed).
                        let t0 = 100usize;
                        assert!(r.target_rewind <= drafts_len, "{ctx}");
                        assert!(r.draft_rewind <= d_advanced, "{ctx}");
                        let t = t0 + 1 + drafts_len - r.target_rewind;
                        let fed = match r.draft_feed {
                            DraftFeed::Nothing => 0,
                            DraftFeed::Correction => 1,
                            DraftFeed::LastDraftThenCorrection => 2,
                        };
                        let d = t0 + 1 + d_advanced - r.draft_rewind + fed;
                        assert_eq!(t, t0 + 1 + kept, "{ctx}");
                        if ended {
                            assert_eq!(r.draft_feed, DraftFeed::Nothing, "{ctx}");
                            assert!(d <= t && t - d <= 1, "{ctx}: draft {d} target {t}");
                        } else {
                            assert_eq!(d, t + 1, "{ctx}: draft {d} target {t}");
                        }
                    }
                }
            }
        }
    }

    /// A round whose grammar failed is undone whole: both caches back where
    /// the round started (target before `prev_correction`, draft one past it),
    /// so the unmasked rerun verifies the same `prev_correction` again.
    #[test]
    fn a_round_whose_grammar_failed_is_undone_to_its_start() {
        for drafts_len in 1..=5usize {
            let d_advanced = drafts_len - 1;
            let r = dropped_round_kv(drafts_len, d_advanced);
            let t0 = 100usize;
            // The round fed prev_correction + drafts to the target, d_advanced
            // drafts to the draft model.
            assert_eq!(t0 + 1 + drafts_len - r.target_rewind, t0);
            assert_eq!(t0 + 1 + d_advanced - r.draft_rewind, t0 + 1);
            assert_eq!(r.draft_feed, DraftFeed::Nothing);
        }
    }

    /// A deterministic fake target: logits as a function of the output so far.
    /// The raw argmax is always BAD (never allowed); the doc byte comes next;
    /// `Z` competes and wins every fourth position where the grammar allows it;
    /// at position `eos_at` EOS outranks the doc byte (and ends the output
    /// where the grammar allows it there).
    fn fake_target(
        width: usize,
        doc: &[u8],
        perturb: bool,
        eos_at: Option<usize>,
        prefix: &[i64],
    ) -> Vec<f32> {
        let n = prefix.len();
        let mut peaks = vec![(BAD as u32, 10.0)];
        if let Some(&b) = doc.get(n) {
            peaks.push((b as u32, 5.0));
        }
        if eos_at == Some(n) {
            peaks.push((TEST_EOS, 7.0));
        }
        let z = if perturb && n.is_multiple_of(4) {
            6.0
        } else {
            3.0
        };
        peaks.push((b'Z' as u32, z));
        row(width, &peaks)
    }

    /// A fake draft that is right most of the time, proposes the disallowed raw
    /// argmax sometimes and an allowed-but-wrong byte other times.
    fn fake_draft(doc: &[u8], prefix: &[i64]) -> i64 {
        let n = prefix.len();
        if n % 3 == 1 {
            BAD as i64
        } else if n % 5 == 2 {
            b'Q' as i64
        } else {
            doc.get(n).map_or(TEST_EOS as i64, |&b| b as i64)
        }
    }

    /// Plain masked greedy decoding, one token at a time.
    fn sequential_masked(
        cg: &CompiledGrammar,
        max_tokens: usize,
        target: &dyn Fn(&[i64]) -> Vec<f32>,
    ) -> (Vec<i64>, MaskedEnd) {
        let mut mask = start_grammar(cg, &[]).unwrap();
        let mut out = Vec::new();
        loop {
            if out.len() >= max_tokens {
                return (out, MaskedEnd::Budget);
            }
            let m = masked_pick(&mut mask, &target(&out)).unwrap();
            if m == TEST_EOS as i64 {
                return (out, MaskedEnd::Eos);
            }
            mask.accept(m as u32).unwrap();
            out.push(m);
            if mask.finished() {
                return (out, MaskedEnd::Finished);
            }
        }
    }

    /// The engine's round structure: first token, then draft K, verify, accept.
    fn speculative_masked(
        cg: &CompiledGrammar,
        k: usize,
        max_tokens: usize,
        target: &dyn Fn(&[i64]) -> Vec<f32>,
        draft: &dyn Fn(&[i64]) -> i64,
    ) -> (Vec<i64>, MaskedEnd) {
        let mut mask = start_grammar(cg, &[]).unwrap();
        let (first, end) = pick_first_token(&target(&[]), Some(&mut mask), &[TEST_EOS]).unwrap();
        if end == Some(MaskedEnd::Eos) {
            return (Vec::new(), MaskedEnd::Eos);
        }
        let mut out = vec![first];
        if let Some(e) = end {
            return (out, e);
        }
        if out.len() >= max_tokens {
            return (out, MaskedEnd::Budget);
        }
        loop {
            let mut drafts = vec![draft(&out)];
            for _ in 1..k {
                if out.len() + drafts.len() >= max_tokens {
                    break;
                }
                let p: Vec<i64> = out.iter().chain(&drafts).copied().collect();
                drafts.push(draft(&p));
            }
            let rows: Vec<Vec<f32>> = (0..=drafts.len())
                .map(|i| {
                    let p: Vec<i64> = out.iter().chain(&drafts[..i]).copied().collect();
                    target(&p)
                })
                .collect();
            let r = masked_accept(
                &mut mask,
                &refs(&rows),
                &drafts,
                &[TEST_EOS],
                max_tokens - out.len(),
            )
            .unwrap();
            assert!(r.kept <= drafts.len());
            assert_eq!(&r.tokens[..r.kept], &drafts[..r.kept]);
            out.extend(&r.tokens);
            if let Some(e) = r.end {
                return (out, e);
            }
        }
    }

    #[test]
    fn speculative_masked_output_equals_sequential_masked_greedy() {
        let gf = test_factory();
        let w = gf.mask_width();
        let weather = compiled(&gf, WEATHER);
        let integer = compiled(&gf, INTEGER);
        // EOS peaked mid-object (masked away) and mid-integer (where it ends the output).
        let cases: [(&CompiledGrammar, &[u8], Option<usize>); 3] = [
            (&weather, WEATHER_DOC.as_bytes(), None),
            (&weather, WEATHER_DOC.as_bytes(), Some(5)),
            (&integer, b"12345", Some(3)),
        ];
        for (cg, doc, eos_at) in cases {
            for perturb in [false, true] {
                let target = |p: &[i64]| fake_target(w, doc, perturb, eos_at, p);
                let draft = |p: &[i64]| fake_draft(doc, p);
                for k in 1..=4 {
                    for max_tokens in [1, 2, 3, 7, 20, 200] {
                        let seq = sequential_masked(cg, max_tokens, &target);
                        let spec = speculative_masked(cg, k, max_tokens, &target, &draft);
                        assert_eq!(
                            spec, seq,
                            "k={k} max_tokens={max_tokens} perturb={perturb} eos_at={eos_at:?}"
                        );
                    }
                }
            }
        }
        // Unperturbed, the grammar finishes on the document exactly, an EOS the
        // grammar forbids changes nothing, and an allowed one ends the output.
        for eos_at in [None, Some(5)] {
            let target = |p: &[i64]| fake_target(w, WEATHER_DOC.as_bytes(), false, eos_at, p);
            assert_eq!(
                sequential_masked(&weather, 200, &target),
                (ids(WEATHER_DOC), MaskedEnd::Finished)
            );
        }
        let target = |p: &[i64]| fake_target(w, b"12345", false, Some(3), p);
        assert_eq!(
            sequential_masked(&integer, 200, &target),
            (ids("123"), MaskedEnd::Eos)
        );
    }

    #[test]
    fn first_token_is_plain_argmax_without_a_grammar() {
        let w = test_factory().mask_width();
        let r = row(w, &[(BAD as u32, 10.0), (b'{' as u32, 5.0)]);
        assert_eq!(
            pick_first_token(&r, None, &[TEST_EOS]).unwrap(),
            (argmax(&r) as i64, None)
        );
        assert_eq!(argmax(&r), BAD as usize);
    }

    #[test]
    fn first_token_is_masked_for_a_grammar_task() {
        let gf = test_factory();
        let w = gf.mask_width();
        let mut mask = start_grammar(&compiled(&gf, WEATHER), &[]).unwrap();
        let r = row(w, &[(BAD as u32, 10.0), (b'{' as u32, 1.0)]);
        assert_eq!(
            pick_first_token(&r, Some(&mut mask), &[TEST_EOS]).unwrap(),
            (b'{' as i64, None)
        );
        // Accepted into the matcher: a key's quote may follow, `{` may not.
        assert!(mask.allowed(b'"' as u32));
        assert!(!mask.allowed(b'{' as u32));
    }

    /// An all `-inf` (or NaN) row whose last index is the disallowed EOS:
    /// the first token and every verify row pick the lowest allowed token.
    #[test]
    fn an_all_neg_inf_row_never_picks_a_disallowed_eos() {
        let gf = test_factory();
        let w = gf.mask_width();
        assert_eq!(w - 1, TEST_EOS as usize);
        for fill in [f32::NEG_INFINITY, f32::NAN] {
            let dead = vec![fill; w];
            let mut mask = start_grammar(&compiled(&gf, OK_ENUM), &[]).unwrap();
            assert!(!mask.allowed(TEST_EOS));
            assert_eq!(
                pick_first_token(&dead, Some(&mut mask), &[TEST_EOS]).unwrap(),
                (b'"' as i64, None)
            );
            // Then `o`, `k`, `"`: each row's only allowed token.
            let rows = vec![dead.clone(), dead.clone(), dead.clone()];
            let r = masked_accept(&mut mask, &refs(&rows), &ids("ok"), &[TEST_EOS], 16).unwrap();
            assert_eq!(r.tokens, ids("ok\""));
            assert_eq!(r.end, Some(MaskedEnd::Finished));
        }
    }

    #[test]
    fn first_token_reports_eos_and_finish() {
        let gf = test_factory();
        let w = gf.mask_width();
        let mut mask = start_grammar(&compiled(&gf, INTEGER), &ids("12")).unwrap();
        let r = row(w, &[(TEST_EOS, 10.0)]);
        assert_eq!(
            pick_first_token(&r, Some(&mut mask), &[TEST_EOS]).unwrap(),
            (TEST_EOS as i64, Some(MaskedEnd::Eos))
        );
        let mut mask = start_grammar(&compiled(&gf, OK_ENUM), &ids("\"ok")).unwrap();
        assert_eq!(
            pick_first_token(&peak(w, b'"'), Some(&mut mask), &[TEST_EOS]).unwrap(),
            (b'"' as i64, Some(MaskedEnd::Finished))
        );
    }

    #[test]
    fn argmax_basic() {
        let v = vec![0.1, 0.5, 0.2, 0.05];
        assert_eq!(argmax(&v), 1);
    }

    #[test]
    fn argmax_picks_first_on_ties() {
        let v = vec![0.5, 0.5, 0.5];
        assert_eq!(argmax(&v), 0);
    }

    #[test]
    fn dtype_conversions_roundtrip() {
        let f = vec![1.0f32, -2.5, 3.5, 0.0];
        let bytes16 = f32_to_f16_bytes(&f);
        assert_eq!(bytes16.len(), f.len() * 2);
        let back = f16_bytes_to_f32(&bytes16);
        for (a, b) in f.iter().zip(back.iter()) {
            assert!((a - b).abs() < 0.01, "lost precision: {a} vs {b}");
        }
    }

    #[test]
    fn i64_bytes_roundtrip() {
        let xs = vec![1i64, -2, 3, 4_000_000_000];
        let bytes = i64_to_bytes(&xs);
        assert_eq!(bytes.len(), xs.len() * 8);
        assert_eq!(bytes_to_i64(&bytes), xs);
    }

    /// FORWARD frame round-trip via real TCP + ActivationClient/Server,
    /// mirrors `tests/test_dist_spec_protocol.py::test_forward_roundtrip`.
    #[tokio::test]
    async fn forward_roundtrip() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            let kb = server.recv_raw(4).await.unwrap();
            let kind =
                FrameKind::from_u32(u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]])).unwrap();
            let pos_b = server.recv_raw(4).await.unwrap();
            let pos = u32::from_be_bytes([pos_b[0], pos_b[1], pos_b[2], pos_b[3]]);
            let (attn, _) = server.recv().await.unwrap();
            let (hidden, _) = server.recv().await.unwrap();
            (kind, pos, attn.data, hidden.data)
        });

        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();

        // Send FORWARD frame inline (mirroring DistributedMaskedReq.feed)
        let mut header = [0u8; 8];
        header[0..4].copy_from_slice(&(FrameKind::Forward as u32).to_be_bytes());
        header[4..8].copy_from_slice(&42u32.to_be_bytes());
        client.send_raw(&header).await.unwrap();
        let attn = vec![1i64, 1, 1, 0, 1];
        let attn_t = WireTensor::new(WireDType::I64, [1, 1, 5], i64_to_bytes(&attn));
        client.send(&attn_t).await.unwrap();
        let hidden_data = (0..16u8).collect::<Vec<u8>>();
        let hidden_t = WireTensor::new(WireDType::F16, [1, 2, 4], hidden_data.clone());
        client.send(&hidden_t).await.unwrap();

        let (kind, pos, attn_rx, hidden_rx) = h.await.unwrap();
        assert_eq!(kind, FrameKind::Forward);
        assert_eq!(pos, 42);
        assert_eq!(attn_rx, i64_to_bytes(&attn));
        assert_eq!(hidden_rx, hidden_data);
    }

    #[tokio::test]
    async fn reset_kind_only() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            let kb = server.recv_raw(4).await.unwrap();
            FrameKind::from_u32(u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]])).unwrap()
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        let raw = (FrameKind::Reset as u32).to_be_bytes();
        client.send_raw(&raw).await.unwrap();
        assert_eq!(h.await.unwrap(), FrameKind::Reset);
    }

    /// An injected downstream (#76) is neither probed nor dialed on RESET: a live
    /// one carries the RESET as is, a dropped one fails for a re-attach.
    #[tokio::test]
    async fn reset_never_redials_an_injected_downstream() {
        let (near, far) = tokio::io::duplex(1 << 16);
        let mut client = ActivationClient::from_stream(Box::new(near));
        let mut server = ActivationServer::from_stream(Box::new(far));
        assert!(!send_reset_downstream(&mut client, REDIAL_TIMEOUT)
            .await
            .unwrap());
        let kb = server.recv_raw(4).await.unwrap();
        assert_eq!(
            FrameKind::from_u32(u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]])),
            Some(FrameKind::Reset)
        );
        client.close().await;
        assert!(matches!(
            send_reset_downstream(&mut client, REDIAL_TIMEOUT).await,
            Err(cascadia_transport::TransportError::NotConnected)
        ));
    }

    /// The driver's RESET path after the chain dropped its link: the old
    /// socket is gone, the worker kept listening, and the RESET lands on a
    /// freshly dialed socket.
    #[tokio::test]
    async fn reset_redials_a_dropped_downstream() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let mut client = ActivationClient::new("127.0.0.1", server.port());
        client.connect().await.unwrap();
        server.accept().await.unwrap();

        // Connected: no re-dial, RESET on the same socket.
        assert!(!send_reset_downstream(&mut client, REDIAL_TIMEOUT)
            .await
            .unwrap());
        let kb = server.recv_raw(4).await.unwrap();
        assert_eq!(
            FrameKind::from_u32(u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]])),
            Some(FrameKind::Reset)
        );

        // An oversized reply drops the driver's socket; the worker drops its peer.
        let elems = (cascadia_transport::MAX_TENSOR_BYTES / 2 + 1) as u32;
        let mut header = [0u8; 20];
        header[0..4].copy_from_slice(&(elems * 2).to_be_bytes());
        header[4..8].copy_from_slice(&(WireDType::F16 as u32).to_be_bytes());
        header[8..12].copy_from_slice(&1u32.to_be_bytes());
        header[12..16].copy_from_slice(&1u32.to_be_bytes());
        header[16..20].copy_from_slice(&elems.to_be_bytes());
        server.send_raw(&header).await.unwrap();
        assert!(client.recv().await.is_err());
        assert!(!client.is_connected());
        server.disconnect().await;

        assert!(send_reset_downstream(&mut client, REDIAL_TIMEOUT)
            .await
            .unwrap());
        server.accept().await.unwrap();
        let kb = server.recv_raw(4).await.unwrap();
        assert_eq!(
            FrameKind::from_u32(u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]])),
            Some(FrameKind::Reset)
        );
    }

    /// No listener: the re-dial fails the task instead of hanging it.
    #[tokio::test]
    async fn reset_fails_when_the_downstream_is_gone() {
        let port = {
            let mut server = ActivationServer::new("127.0.0.1", 0);
            server.start().await.unwrap();
            server.port()
        };
        let mut client = ActivationClient::new("127.0.0.1", port);
        assert!(send_reset_downstream(&mut client, REDIAL_TIMEOUT)
            .await
            .is_err());
    }

    fn kind_of(b: &[u8]) -> Option<FrameKind> {
        FrameKind::from_u32(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// A server plus a client dialed into it and accepted.
    async fn linked() -> (ActivationServer, ActivationClient) {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let mut client = ActivationClient::new("127.0.0.1", server.port());
        client.connect().await.unwrap();
        server.accept().await.unwrap();
        (server, client)
    }

    /// The worker dropped its side of an idle link (its idle ceiling, or a lost
    /// downstream): the driver still holds a socket that reads as connected, and
    /// the next task's RESET must re-dial on the first try instead of failing
    /// that task.
    #[tokio::test]
    async fn reset_redials_a_link_the_worker_dropped_while_idle() {
        let (mut server, mut client) = linked().await;
        server.disconnect().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            client.is_connected(),
            "the driver cannot see the drop by state"
        );
        assert!(send_reset_downstream(&mut client, REDIAL_TIMEOUT)
            .await
            .unwrap());
        tokio::time::timeout(Duration::from_secs(5), server.accept())
            .await
            .expect("the RESET went into the dead socket instead of a new one")
            .unwrap();
        assert_eq!(
            kind_of(&server.recv_raw(4).await.unwrap()),
            Some(FrameKind::Reset)
        );
    }

    /// A middle stage on RESET: its downstream dropped its side while idle, so
    /// it re-dials before relaying, and the last stage gets the RESET.
    #[tokio::test]
    async fn middle_stage_redials_its_downstream_on_reset() {
        let (mut middle_up, mut driver) = linked().await;
        let (mut last, mut middle_down) = linked().await;
        last.disconnect().await;
        tokio::time::sleep(Duration::from_millis(50)).await;

        send_reset_downstream(&mut driver, REDIAL_TIMEOUT)
            .await
            .unwrap();
        assert_eq!(
            kind_of(&middle_up.recv_raw(4).await.unwrap()),
            Some(FrameKind::Reset)
        );
        assert!(send_reset_downstream(&mut middle_down, REDIAL_TIMEOUT)
            .await
            .unwrap());
        tokio::time::timeout(Duration::from_secs(5), last.accept())
            .await
            .expect("the middle stage did not re-dial its downstream")
            .unwrap();
        assert_eq!(
            kind_of(&last.recv_raw(4).await.unwrap()),
            Some(FrameKind::Reset)
        );
    }

    /// The worker's re-accept seam: no dialer is a bounded wait, a dialer is
    /// accepted, and a held peer is kept.
    #[tokio::test]
    async fn worker_reaccepts_a_redialed_upstream() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let up = tokio::sync::Mutex::new(server);
        let started = std::time::Instant::now();
        assert!(!accept_upstream_within(&up, Duration::from_millis(100))
            .await
            .unwrap());
        assert!(started.elapsed() < Duration::from_secs(2));
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.try_connect().await.unwrap();
        assert!(accept_upstream_within(&up, Duration::from_millis(100))
            .await
            .unwrap());
        assert!(accept_upstream_within(&up, Duration::ZERO).await.unwrap());
        up.lock().await.close().await;
        up.lock().await.disconnect().await;
        assert!(matches!(
            accept_upstream_within(&up, Duration::from_millis(100)).await,
            Err(cascadia_transport::TransportError::NotStarted)
        ));
    }

    #[test]
    fn frame_error_drops_links_when_any_cause_holds() {
        assert!(!frame_error_drops_links(false, false, false));
        assert!(frame_error_drops_links(true, false, false));
        assert!(frame_error_drops_links(false, true, false));
        assert!(frame_error_drops_links(false, false, true));
    }

    /// A middle stage whose downstream sends an oversized reply: the transport
    /// drops that socket, but the error's text is not connection-fatal, so only
    /// the state check sees it. Dropping the peers then lets the driver read EOF
    /// at once instead of waiting out its idle ceiling.
    #[tokio::test]
    async fn worker_drops_its_peers_when_the_transport_dropped_one() {
        let (middle_up, mut driver) = linked().await;
        let (mut last, middle_down) = linked().await;
        let up = tokio::sync::Mutex::new(middle_up);
        let down = tokio::sync::Mutex::new(middle_down);
        assert!(!worker_links_lost(&up, Some(&down)).await);

        let elems = (cascadia_transport::MAX_TENSOR_BYTES / 2 + 1) as u32;
        let mut header = [0u8; 20];
        header[0..4].copy_from_slice(&(elems * 2).to_be_bytes());
        header[4..8].copy_from_slice(&(WireDType::F16 as u32).to_be_bytes());
        header[8..12].copy_from_slice(&1u32.to_be_bytes());
        header[12..16].copy_from_slice(&1u32.to_be_bytes());
        header[16..20].copy_from_slice(&elems.to_be_bytes());
        last.send_raw(&header).await.unwrap();
        let err = down.lock().await.recv().await.unwrap_err();
        assert!(
            !EngineError::Backend(err.to_string()).is_connection_fatal(),
            "{err}: the text alone would keep the links"
        );
        assert!(worker_links_lost(&up, Some(&down)).await);

        drop_worker_peers(&up, Some(&down)).await;
        assert!(!up.lock().await.is_connected());
        let eof = tokio::time::timeout(Duration::from_secs(5), driver.recv_raw(4))
            .await
            .expect("the driver kept waiting on a dropped worker");
        assert!(matches!(
            eof,
            Err(cascadia_transport::TransportError::SocketClosed)
        ));
    }

    /// The driver closes its link after a failed round and keeps it after a good one.
    #[tokio::test]
    async fn driver_closes_the_link_only_after_a_failed_round() {
        let (_server, client) = linked().await;
        let link = tokio::sync::Mutex::new(client);
        assert!(
            close_link_on_err(&link, Ok::<_, cascadia_transport::TransportError>(1))
                .await
                .is_ok()
        );
        assert!(link.lock().await.is_connected());
        assert!(close_link_on_err::<()>(
            &link,
            Err(cascadia_transport::TransportError::SocketClosed)
        )
        .await
        .is_err());
        assert!(!link.lock().await.is_connected());
    }

    fn f16_rows(rows: u32, vocab: u32) -> Vec<u8> {
        (0..rows * vocab * 2).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn last_stage_reply_trims_only_a_prefill() {
        let vocab = 8u32;
        for (rows, trimmed) in [
            (1u32, false),
            (4, false),
            (16, false),
            (17, true),
            (6181, true),
        ] {
            let bytes = f16_rows(rows, vocab);
            let (out, shape) = last_stage_reply(bytes.clone(), [1, rows, vocab]);
            if trimmed {
                assert_eq!(shape, [1, 1, vocab], "rows={rows}");
                let row = (vocab * 2) as usize;
                assert_eq!(out, bytes[bytes.len() - row..], "rows={rows}");
            } else {
                assert_eq!(shape, [1, rows, vocab], "rows={rows}");
                assert_eq!(out, bytes, "rows={rows}");
            }
        }
    }

    #[test]
    fn prefill_spans_cover_the_prompt_in_order() {
        let spans = |len| prefill_spans(len, PREFILL_SPAN).collect::<Vec<_>>();
        assert!(spans(0).is_empty());
        assert_eq!(spans(1), vec![0..1]);
        assert_eq!(spans(512), vec![0..512]);
        assert_eq!(spans(513), vec![0..512, 512..513]);
        let long = spans(6181);
        assert_eq!(long.len(), 13);
        assert_eq!(long.last(), Some(&(6144..6181)));
        assert!(long.windows(2).all(|w| w[0].end == w[1].start));
    }

    #[test]
    fn a_spanned_prefill_admits_a_prompt_past_one_whole_prompt_reply() {
        // At vocab 128,256 one whole-prompt f16 reply passes MAX_TENSOR_BYTES at 1,047 tokens.
        // The driver prefills in spans, so only the model window bounds the prompt.
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings":131072,"vocab_size":128256}"#,
        )
        .unwrap();
        let window = driver_prompt_window(dir.path());
        assert_eq!(window, Some(131_072));
        let json = r#"{"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[],"normalizer":null,
            "pre_tokenizer":{"type":"Whitespace"},
            "post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"hi":0},"unk_token":"hi"}}"#;
        let tok = tokenizers::Tokenizer::from_bytes(json.as_bytes()).unwrap();
        let prompt = vec!["hi"; 6007].join(" ");
        assert!(crate::refuse_over_model_window(Some(&tok), &prompt, window, 0).is_ok());
    }

    // An older worker's full reply to one prefill span stays well under the frame cap.
    const _: () = assert!(PREFILL_SPAN * 128_256 * 2 < cascadia_transport::MAX_TENSOR_BYTES / 2);

    #[test]
    fn spec_k_is_capped_by_the_verify_rows() {
        for k in [0u32, 1, 4, 15] {
            assert!(validate_k(k).is_ok(), "k={k}");
        }
        for k in [16u32, 100] {
            assert!(
                matches!(validate_k(k), Err(EngineError::InvalidConfig(_))),
                "k={k}"
            );
        }
    }

    #[test]
    fn short_verify_reply_fails_loudly() {
        assert!(check_verify_rows([1, 4, 8], 32, 4).is_ok());
        assert!(check_verify_rows([1, 5, 8], 40, 4).is_ok());
        // A trimmed (prefill-shaped) reply to a verify.
        let err = check_verify_rows([1, 1, 8], 8, 4).unwrap_err();
        assert!(!err.is_connection_fatal(), "{err}");
        assert!(check_verify_rows([1, 4, 8], 24, 4).is_err());
    }

    #[tokio::test]
    async fn logits_response_roundtrip() {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            let kb = server.recv_raw(4).await.unwrap();
            let kind =
                FrameKind::from_u32(u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]])).unwrap();
            let (logits, _) = server.recv().await.unwrap();
            (kind, logits.data)
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        client
            .send_raw(&(FrameKind::LogitsResponse as u32).to_be_bytes())
            .await
            .unwrap();
        let logits = (0..200u8).collect::<Vec<u8>>();
        let t = WireTensor::new(WireDType::F16, [1, 2, 50], logits.clone());
        client.send(&t).await.unwrap();
        let (kind, rx) = h.await.unwrap();
        assert_eq!(kind, FrameKind::LogitsResponse);
        assert_eq!(rx, logits);
    }

    /// Run the worker's `connect()` with `upstream` and dial it once from 127.0.0.1.
    /// Returns whether `connect()` took the dial, and whether the dialer saw the
    /// worker close the link.
    async fn dial_worker_from_loopback(listen_host: &str, upstream: &str) -> (bool, bool) {
        use tokio::io::AsyncReadExt;
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut b = OvDistSpecWorkerBuilder::new("/nonexistent", 1, 2, "CPU");
        b.configure_listen(listen_host, port);
        let peers = PeerLayout::last_of(cascadia_types::PeerEndpoint::new(upstream, 9));
        // Keep the builder alive after `connect()` so an admitted link stays open.
        let task = tokio::spawn(async move {
            let r = b.connect(peers).await;
            (r, b)
        });
        let mut sock = loop {
            match tokio::net::TcpStream::connect(("127.0.0.1", port)).await {
                Ok(s) => break s,
                Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
            }
        };
        let mut buf = [0u8; 1];
        let closed = matches!(
            tokio::time::timeout(Duration::from_secs(2), sock.read(&mut buf)).await,
            Ok(Ok(0)) | Ok(Err(_))
        );
        let accepted = match tokio::time::timeout(Duration::from_secs(2), task).await {
            Ok(joined) => {
                joined.unwrap().0.unwrap();
                true
            }
            Err(_) => false,
        };
        (accepted, closed)
    }

    /// The worker's `connect()` takes a TCP peer only from its configured
    /// upstream host: a dial from any other host is closed and the wait goes on.
    #[tokio::test]
    async fn worker_connect_accepts_only_its_upstream() {
        // TEST-NET-1 never resolves to the dialer's 127.0.0.1.
        assert_eq!(
            dial_worker_from_loopback("127.0.0.1", "192.0.2.1").await,
            (false, true)
        );
        assert_eq!(
            dial_worker_from_loopback("0.0.0.0", "127.0.0.1").await,
            (true, false)
        );
    }

    // ---- injected streams: builder connect_streams (#76) ----

    /// Head/driver (rank 0): no upstream, exactly one downstream. `connect_streams` must wire the
    /// injected downstream into `self.downstream` and reject any other shape.
    #[tokio::test(flavor = "multi_thread")]
    async fn head_builder_connect_streams_wires_injected_downstream() {
        let mut builder = OvDistSpecBuilder::new("/nonexistent", "", "CPU", 4);
        let (near, far) = tokio::io::duplex(1 << 16);
        builder
            .connect_streams(cascadia_engine::StreamLinks::pipeline(
                None,
                Some(Box::new(near)),
            ))
            .await
            .expect("head accepts a downstream-only shape");

        let client = builder.downstream.as_ref().expect("downstream wired");
        assert!(client.lock().await.is_injected());

        // The wired client actually carries a frame to the far end.
        let mut server = ActivationServer::from_stream(Box::new(far));
        client
            .lock()
            .await
            .send_raw(&(FrameKind::Reset as u32).to_be_bytes())
            .await
            .unwrap();
        let kb = server.recv_raw(4).await.unwrap();
        assert_eq!(
            u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]),
            FrameKind::Reset as u32
        );

        // Wrong shape: supplying an upstream, or omitting the downstream, is rejected.
        let mut b_up = OvDistSpecBuilder::new("/nonexistent", "", "CPU", 4);
        let (u, _u_far) = tokio::io::duplex(64);
        assert!(matches!(
            b_up.connect_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(u)),
                None
            ))
            .await,
            Err(EngineError::PeerRejected(_))
        ));
        let mut b_none = OvDistSpecBuilder::new("/nonexistent", "", "CPU", 4);
        assert!(matches!(
            b_none
                .connect_streams(cascadia_engine::StreamLinks::default())
                .await,
            Err(EngineError::PeerRejected(_))
        ));
    }

    /// Worker: always has an upstream; has a downstream unless it is the last stage. Shape is
    /// derived from rank/total exactly as `build` derives `is_last`.
    #[tokio::test(flavor = "multi_thread")]
    async fn worker_builder_connect_streams_wires_upstream_and_downstream() {
        // Middle worker (rank 1 of 3): upstream + downstream.
        let mut mid = OvDistSpecWorkerBuilder::new("/nonexistent", 1, 3, "CPU");
        let (u_near, _u_far) = tokio::io::duplex(1 << 16);
        let (d_near, _d_far) = tokio::io::duplex(1 << 16);
        mid.connect_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(u_near)),
            Some(Box::new(d_near)),
        ))
        .await
        .expect("middle worker accepts both sides");
        assert!(mid.upstream.as_ref().unwrap().lock().await.is_injected());
        assert!(mid.downstream.as_ref().unwrap().lock().await.is_injected());

        // Last worker (rank 2 of 3): upstream only; a downstream stream is a shape error.
        let mut last = OvDistSpecWorkerBuilder::new("/nonexistent", 2, 3, "CPU");
        let (u2, _u2_far) = tokio::io::duplex(64);
        last.connect_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(u2)),
            None,
        ))
        .await
        .expect("last worker accepts an upstream-only shape");
        assert!(last.upstream.as_ref().unwrap().lock().await.is_injected());
        assert!(last.downstream.is_none());

        let mut bad_down = OvDistSpecWorkerBuilder::new("/nonexistent", 2, 3, "CPU");
        let (u3, _u3_far) = tokio::io::duplex(64);
        let (d3, _d3_far) = tokio::io::duplex(64);
        assert!(matches!(
            bad_down
                .connect_streams(cascadia_engine::StreamLinks::pipeline(
                    Some(Box::new(u3)),
                    Some(Box::new(d3)),
                ))
                .await,
            Err(EngineError::PeerRejected(_))
        ));

        // The upstream is mandatory on every worker.
        let mut no_up = OvDistSpecWorkerBuilder::new("/nonexistent", 1, 3, "CPU");
        let (d4, _d4_far) = tokio::io::duplex(64);
        assert!(matches!(
            no_up
                .connect_streams(cascadia_engine::StreamLinks::pipeline(
                    None,
                    Some(Box::new(d4))
                ))
                .await,
            Err(EngineError::PeerRejected(_))
        ));
    }

    /// dist_spec is pipeline-only: an EP link alongside the correct pipeline shape is still a role
    /// error (exact-match `check_connect_streams` against a pipeline `LinkShape`), for both roles.
    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_rejects_ep_links() {
        // Head: a valid downstream + an EP driver.
        let mut head = OvDistSpecBuilder::new("/nonexistent", "", "CPU", 4);
        let (d, _d_far) = tokio::io::duplex(64);
        let (ep, _ep_far) = tokio::io::duplex(64);
        assert!(matches!(
            head.connect_streams({
                let mut l = cascadia_engine::StreamLinks::pipeline(None, Some(Box::new(d)));
                l.ep_driver = Some(Box::new(ep));
                l
            })
            .await,
            Err(EngineError::PeerRejected(_))
        ));
        assert!(head.downstream.is_none(), "a rejected shape stores nothing");

        // Worker: a valid upstream + an EP worker link.
        let mut worker = OvDistSpecWorkerBuilder::new("/nonexistent", 1, 3, "CPU");
        let (u, _u_far) = tokio::io::duplex(64);
        let (ep2, _ep2_far) = tokio::io::duplex(64);
        assert!(matches!(
            worker
                .connect_streams({
                    let mut l = cascadia_engine::StreamLinks::pipeline(Some(Box::new(u)), None);
                    l.ep_workers = vec![Some(Box::new(ep2))];
                    l
                })
                .await,
            Err(EngineError::PeerRejected(_))
        ));
        assert!(worker.upstream.is_none());
    }

    // ---- injected streams: re-attach swap mechanism (#76) ----

    /// Head mechanism: the downstream `Arc` is cloned into `DistributedMaskedReq` (and any orphan
    /// `feed_send_async` task). `reattach_streams` locks that `Arc` and calls `attach`; a clone
    /// taken earlier must then talk over the fresh stream. The engine-level path, reset included,
    /// is `driver_reattach_swaps_then_resets_the_target`.
    #[tokio::test(flavor = "multi_thread")]
    async fn downstream_arc_swap_is_visible_through_the_driver_clone() {
        let (dead_near, dead_far) = tokio::io::duplex(64);
        let arc = Arc::new(tokio::sync::Mutex::new(ActivationClient::from_stream(
            Box::new(dead_near),
        )));
        let driver_clone = arc.clone(); // the clone DistributedMaskedReq keeps
        drop(dead_far); // embedder closes the old far end (contract item 3)
        assert!(driver_clone
            .lock()
            .await
            .send(&sample_wire_tensor())
            .await
            .is_err());

        // Swap in place (exactly what reattach_streams does), never replacing the Arc.
        let (fresh_near, fresh_far) = tokio::io::duplex(1 << 16);
        arc.lock().await.attach(Box::new(fresh_near));

        // The driver's clone now round-trips over the fresh stream.
        let mut server = ActivationServer::from_stream(Box::new(fresh_far));
        driver_clone
            .lock()
            .await
            .send_raw(&(FrameKind::Reset as u32).to_be_bytes())
            .await
            .unwrap();
        let kb = server.recv_raw(4).await.unwrap();
        assert_eq!(
            u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]),
            FrameKind::Reset as u32
        );
    }

    /// Worker mechanism: the fatal path `close()`s the upstream server; `attach` revives it, and
    /// the engine's `Arc` clone sees the live stream. Mirrors `reattach_streams`' upstream swap.
    #[tokio::test(flavor = "multi_thread")]
    async fn upstream_arc_swap_revives_a_closed_worker_server() {
        let (dead_client, _dead_server_far) = tokio::io::duplex(64);
        let arc = Arc::new(tokio::sync::Mutex::new(ActivationServer::from_stream(
            Box::new(dead_client),
        )));
        let engine_clone = arc.clone();
        // Fatal path: close() drops the stream (and listener); no other flag is set.
        arc.lock().await.close().await;
        assert!(engine_clone.lock().await.recv_raw(4).await.is_err());

        // Re-attach a fresh upstream and prove the engine's clone reads from it.
        let (fresh_client, fresh_server) = tokio::io::duplex(1 << 16);
        arc.lock().await.attach(Box::new(fresh_server));
        let mut peer = ActivationClient::from_stream(Box::new(fresh_client));
        peer.send_raw(&(FrameKind::Reset as u32).to_be_bytes())
            .await
            .unwrap();
        let kb = engine_clone.lock().await.recv_raw(4).await.unwrap();
        assert_eq!(
            u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]),
            FrameKind::Reset as u32
        );
    }

    /// dist_spec stages are pipeline-only, so both overrides validate with
    /// `check_reattach_streams` against a pipeline `LinkShape` whose
    /// `ep_driver`/`ep_workers` are empty — any EP link is rejected before the
    /// engine is touched. This pins the exact validation call both overrides make,
    /// for both roles, without building an engine.
    #[test]
    fn reattach_rejects_ep_links_for_dist_spec_shapes() {
        fn dummy() -> cascadia_engine::ByteStream {
            let (a, _b) = tokio::io::duplex(64);
            Box::new(a)
        }
        // Head (no upstream, one downstream): a valid downstream + an EP driver.
        let head = cascadia_engine::LinkShape::pipeline(false, true);
        let head_links = {
            let mut l = cascadia_engine::StreamLinks::pipeline(None, Some(dummy()));
            l.ep_driver = Some(dummy());
            l
        };
        assert!(matches!(
            cascadia_engine::check_reattach_streams(head, &head_links),
            Err(EngineError::PeerRejected(_))
        ));
        // Worker (upstream + downstream): a valid upstream + an EP worker link.
        let worker = cascadia_engine::LinkShape::pipeline(true, true);
        let worker_links = {
            let mut l = cascadia_engine::StreamLinks::pipeline(Some(dummy()), None);
            l.ep_workers = vec![Some(dummy())];
            l
        };
        assert!(matches!(
            cascadia_engine::check_reattach_streams(worker, &worker_links),
            Err(EngineError::PeerRejected(_))
        ));
    }

    /// A dist_spec worker's connection-fatal path `close()`s BOTH hops, so a
    /// re-attach must replace every link the stage has: keeping a (dead)
    /// downstream or upstream is rejected before any swap.
    #[test]
    fn validate_worker_reattach_requires_every_link_the_stage_has() {
        fn dummy() -> cascadia_engine::ByteStream {
            let (a, _b) = tokio::io::duplex(64);
            Box::new(a)
        }
        use cascadia_engine::{LinkShape, StreamLinks};
        // Middle worker (upstream + downstream).
        let mid = LinkShape::pipeline(true, true);
        assert!(matches!(
            validate_worker_reattach(mid, &StreamLinks::pipeline(Some(dummy()), None)),
            Err(EngineError::PeerRejected(_))
        ));
        assert!(matches!(
            validate_worker_reattach(mid, &StreamLinks::pipeline(None, Some(dummy()))),
            Err(EngineError::PeerRejected(_))
        ));
        assert!(validate_worker_reattach(
            mid,
            &StreamLinks::pipeline(Some(dummy()), Some(dummy()))
        )
        .is_ok());
        // Last worker (upstream only): replacing the upstream is the whole set.
        let last = LinkShape::pipeline(true, false);
        assert!(
            validate_worker_reattach(last, &StreamLinks::pipeline(Some(dummy()), None)).is_ok()
        );
        // Base rules still apply: nothing to replace / a link the stage lacks.
        assert!(matches!(
            validate_worker_reattach(mid, &StreamLinks::default()),
            Err(EngineError::PeerRejected(_))
        ));
        assert!(matches!(
            validate_worker_reattach(last, &StreamLinks::pipeline(Some(dummy()), Some(dummy()))),
            Err(EngineError::PeerRejected(_))
        ));
    }

    /// A `TargetSendHandle` dropped before its task reached the downstream lock (the step that
    /// spawned it returned early) must never write. A re-attach holds that lock while it swaps the
    /// stream; an orphan that got the lock only afterwards would put a stale FORWARD at the head of
    /// the FRESH stream and desync the new session's very first exchange.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dropped_target_send_handle_never_writes_on_a_reattached_stream() {
        use tokio::io::AsyncReadExt;
        let (dead_near, _dead_far) = tokio::io::duplex(1 << 16);
        let arc = Arc::new(tokio::sync::Mutex::new(ActivationClient::from_stream(
            Box::new(dead_near),
        )));
        // The re-attach is in progress: it holds the downstream lock for the swap.
        let mut swap = arc.lock().await;
        let orphan = spawn_forward_round_trip(
            &tokio::runtime::Handle::current(),
            arc.clone(),
            0,
            vec![1],
            [1, 1, 4],
            vec![0u8; 8],
        );
        // Let the task start and queue on the lock, then orphan it.
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        drop(orphan);
        let (fresh_near, mut fresh_far) = tokio::io::duplex(1 << 16);
        swap.attach(Box::new(fresh_near));
        drop(swap);

        let mut buf = [0u8; 1];
        let read = tokio::time::timeout(
            std::time::Duration::from_millis(300),
            fresh_far.read(&mut buf),
        )
        .await;
        assert!(
            read.is_err(),
            "the orphaned round-trip wrote {read:?} onto the re-attached stream"
        );
    }

    /// A tokenizer whose only word is "hi" (id 0).
    fn tiny_tokenizer() -> Tokenizer {
        let json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,
            "decoder":null,"model":{"type":"WordLevel","vocab":{"hi":0},"unk_token":"[UNK]"}}"#;
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    /// Build an `OvDistSpecEngine` (driver) without weights. `OvRuntime` is a zero-field struct in a
    /// stub (non-`openvino`) build, so `OvRuntime {}` constructs with no IR or device; every OV call
    /// on it returns an error. Enough to drive the swap and the reset dispatch.
    #[cfg(not(feature = "openvino"))]
    fn stub_driver(downstream: Arc<tokio::sync::Mutex<ActivationClient>>) -> OvDistSpecEngine {
        OvDistSpecEngine {
            target: DistributedMaskedReq {
                stage0: OvRuntime {},
                stage0_inputs: std::collections::HashMap::new(),
                downstream,
                runtime_handle: tokio::runtime::Handle::current(),
                valid_mask: vec![1; 8],
                cache_len: 0,
                logical_pos: 0,
                t_alpha_setup: Duration::ZERO,
                t_alpha_infer: Duration::ZERO,
                t_alpha_output: Duration::ZERO,
                t_wire: Duration::ZERO,
                state_restored: false,
            },
            draft: MaskedReq {
                runtime: OvRuntime {},
                has_beam: false,
                valid_mask: vec![1; 8],
                cache_len: 0,
                logical_pos: 0,
                inputs: std::collections::HashMap::new(),
                state_restored: false,
            },
            tokenizer: Arc::new(tiny_tokenizer()),
            tool_markers: Vec::new(),
            prompt_window: None,
            eos_token_ids: Vec::new(),
            grammar_factory: structured::LazyGrammarFactory::unavailable("no tokenizer"),
            k: 1,
            pending: Vec::new(),
            active: None,
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
            #[cfg(feature = "kv_coord")]
            kv_model_id: String::new(),
        }
    }

    /// The driver re-attach clears the active speculation, swaps the downstream inside the Arc the
    /// target already holds, and then runs `DistributedMaskedReq::reset`. The stub runtime fails
    /// that reset at its first OV call, which is what this observes: the error is post-swap
    /// `Backend` carrying the stub's message (the only OV call on this path is the reset's
    /// `reset_state`), never `PeerRejected`.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn driver_reattach_swaps_then_resets_the_target() {
        let (dead, _dead_far) = tokio::io::duplex(64);
        let ds = Arc::new(tokio::sync::Mutex::new(ActivationClient::from_stream(
            Box::new(dead),
        )));
        let mut e = stub_driver(ds.clone());
        e.active = Some(ActiveSpec {
            task: GenerationTask::new("t0", "hi"),
            #[cfg(feature = "kv_coord")]
            prompt_ids: vec![0],
            prompt_tokens: 1,
            out: vec![0],
            resume_seed_len: 0,
            emitted: Vec::new(),
            prev_correction: 0,
            d_last_logit: Vec::new(),
            stats: SpecDecodeStats::default(),
            initialized: true,
            grammar: None,
            first_end: None,
        });
        let (fresh, fresh_far) = tokio::io::duplex(1 << 16);
        let err = e
            .reattach_streams(cascadia_engine::StreamLinks::pipeline(
                None,
                Some(Box::new(fresh)),
            ))
            .unwrap_err();
        assert!(
            matches!(&err, EngineError::Backend(m) if m.contains("without --features openvino")),
            "got {err:?}"
        );
        assert!(e.active.is_none(), "the active speculation is dropped");
        // The target's own clone talks over the fresh stream.
        let mut server = ActivationServer::from_stream(Box::new(fresh_far));
        ds.lock()
            .await
            .send_raw(&(FrameKind::Reset as u32).to_be_bytes())
            .await
            .unwrap();
        assert_eq!(
            server.recv_raw(4).await.unwrap(),
            (FrameKind::Reset as u32).to_be_bytes()
        );
    }

    /// Worker re-attach: both links swap in place, then `reset_state` runs (observed through the
    /// stub's error, see `driver_reattach_swaps_then_resets_the_target`). With kv_coord the
    /// parked hand-off slice is discarded before the reset, so a failing reset cannot leave it armed.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn worker_reattach_swaps_both_links_then_resets_state() {
        let (up_dead, _uf) = tokio::io::duplex(64);
        let (down_dead, _df) = tokio::io::duplex(64);
        let up = Arc::new(tokio::sync::Mutex::new(ActivationServer::from_stream(
            Box::new(up_dead),
        )));
        let down = Arc::new(tokio::sync::Mutex::new(ActivationClient::from_stream(
            Box::new(down_dead),
        )));
        let mut w = OvDistSpecWorkerEngine {
            is_last: false,
            runtime: OvRuntime {},
            inputs: std::collections::HashMap::new(),
            upstream: up.clone(),
            downstream: Some(down.clone()),
            runtime_handle: tokio::runtime::Handle::current(),
            reply_owed: false,
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
            #[cfg(feature = "kv_coord")]
            kv_handoff: Arc::new(crate::kv_coordination::KvHandoffMailbox::new()),
            #[cfg(feature = "kv_coord")]
            kv_model_id: String::new(),
            state_restored: false,
        };
        #[cfg(feature = "kv_coord")]
        {
            let (m, p) = crate::kv_coordination::blob_to_wire(&[1], &[0xAB], "t", 7, 1);
            w.kv_handoff.put(7, m, p);
        }
        let (up_fresh, up_far) = tokio::io::duplex(1 << 16);
        let (down_fresh, down_far) = tokio::io::duplex(1 << 16);
        let err = w
            .reattach_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(up_fresh)),
                Some(Box::new(down_fresh)),
            ))
            .unwrap_err();
        assert!(
            matches!(&err, EngineError::Backend(m) if m.contains("without --features openvino")),
            "got {err:?}"
        );
        #[cfg(feature = "kv_coord")]
        assert!(
            !w.kv_handoff.discard_any(),
            "the parked slice was already discarded by the re-attach"
        );
        let kind = (FrameKind::Reset as u32).to_be_bytes();
        let mut peer_up = ActivationClient::from_stream(Box::new(up_far));
        peer_up.send_raw(&kind).await.unwrap();
        assert_eq!(up.lock().await.recv_raw(4).await.unwrap(), kind);
        let mut peer_down = ActivationServer::from_stream(Box::new(down_far));
        down.lock().await.send_raw(&kind).await.unwrap();
        assert_eq!(peer_down.recv_raw(4).await.unwrap(), kind);
    }

    /// A worker whose Reset scrub fails (the stub runtime fails every OV call, like a failing
    /// rebuild after a RESTORE) still forwards the Reset downstream before returning the error, so
    /// the ranks below it stay in sync with the driver's cold turn.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn worker_reset_is_forwarded_even_when_its_scrub_fails() {
        let (up_near, up_far) = tokio::io::duplex(1 << 16);
        let (down_near, down_far) = tokio::io::duplex(1 << 16);
        let mut w = OvDistSpecWorkerEngine {
            is_last: false,
            runtime: OvRuntime {},
            inputs: std::collections::HashMap::new(),
            upstream: Arc::new(tokio::sync::Mutex::new(ActivationServer::from_stream(
                Box::new(up_near),
            ))),
            downstream: Some(Arc::new(tokio::sync::Mutex::new(
                ActivationClient::from_stream(Box::new(down_near)),
            ))),
            runtime_handle: tokio::runtime::Handle::current(),
            reply_owed: false,
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
            #[cfg(feature = "kv_coord")]
            kv_handoff: Arc::new(crate::kv_coordination::KvHandoffMailbox::new()),
            #[cfg(feature = "kv_coord")]
            kv_model_id: String::new(),
            state_restored: true,
        };
        let kind = (FrameKind::Reset as u32).to_be_bytes();
        let mut driver = ActivationClient::from_stream(Box::new(up_far));
        driver.send_raw(&kind).await.unwrap();
        let (w, res) = tokio::task::spawn_blocking(move || {
            let res = w.handle_one_frame();
            (w, res)
        })
        .await
        .unwrap();
        assert!(res.is_err(), "the failed scrub is still reported");
        assert!(
            w.state_restored,
            "the failed rebuild is retried at the next Reset"
        );
        let mut next = ActivationServer::from_stream(Box::new(down_far));
        let got = tokio::time::timeout(std::time::Duration::from_secs(5), next.recv_raw(4))
            .await
            .expect("Reset must reach the next rank")
            .unwrap();
        assert_eq!(got, kind);
    }

    /// Build a middle-stage `OvDistSpecWorkerEngine` on injected links without weights (see
    /// `stub_driver`).
    #[cfg(not(feature = "openvino"))]
    fn stub_worker(
        upstream: tokio::io::DuplexStream,
        downstream: tokio::io::DuplexStream,
    ) -> OvDistSpecWorkerEngine {
        OvDistSpecWorkerEngine {
            is_last: false,
            runtime: OvRuntime {},
            inputs: std::collections::HashMap::new(),
            upstream: Arc::new(tokio::sync::Mutex::new(ActivationServer::from_stream(
                Box::new(upstream),
            ))),
            downstream: Some(Arc::new(tokio::sync::Mutex::new(
                ActivationClient::from_stream(Box::new(downstream)),
            ))),
            runtime_handle: tokio::runtime::Handle::current(),
            reply_owed: false,
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
            #[cfg(feature = "kv_coord")]
            kv_handoff: Arc::new(crate::kv_coordination::KvHandoffMailbox::new()),
            #[cfg(feature = "kv_coord")]
            kv_model_id: String::new(),
            state_restored: false,
        }
    }

    /// A worker whose injected upstream died drops both links, and every later step reports a
    /// connection-fatal error: an injected link is never accepted again, so only that error makes
    /// the relay loop park for a re-attach.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_worker_with_a_dead_injected_upstream_reports_a_fatal_error() {
        use tokio::io::AsyncReadExt;
        let (up_near, up_far) = tokio::io::duplex(1 << 16);
        let (down_near, mut down_far) = tokio::io::duplex(1 << 16);
        let mut w = stub_worker(up_near, down_near);
        drop(up_far);
        // `_w` stays alive, so the EOF below comes from the dropped link and not from the drop of
        // the engine.
        let (_w, steps) = tokio::task::spawn_blocking(move || {
            let steps = [w.step(), w.step(), w.step()];
            (w, steps)
        })
        .await
        .unwrap();
        let [first, later @ ..] = steps;
        assert!(
            matches!(&first, Ok(chunks) if chunks.is_empty()),
            "the step that finds the dead link drops the links: {first:?}"
        );
        for res in later {
            let err = res.expect_err("a later step must not look idle");
            assert!(matches!(err, EngineError::NotConnected), "got {err:?}");
            assert!(err.is_connection_fatal());
        }
        let mut buf = [0u8; 1];
        let n = tokio::time::timeout(Duration::from_secs(5), down_far.read(&mut buf))
            .await
            .expect("the downstream link must be closed")
            .unwrap();
        assert_eq!(n, 0, "the next rank reads EOF");
    }

    /// The driver's cold-turn reset goes through `clear_ov_state`, so a restored state is rebuilt,
    /// not reset, on both models. With the stub runtime every OV call fails, which leaves the flag
    /// set: the next cold reset retries the rebuild. A state that was never restored keeps the
    /// cheap reset.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_restored_driver_keeps_the_flag_until_a_rebuild_succeeds() {
        use crate::runtime::stub_clear_was_rebuild;
        let (dead, _far) = tokio::io::duplex(64);
        let ds = Arc::new(tokio::sync::Mutex::new(ActivationClient::from_stream(
            Box::new(dead),
        )));
        let mut e = stub_driver(ds);
        for restored in [true, false] {
            e.target.state_restored = restored;
            e.draft.state_restored = restored;
            let target = e.target.reset().unwrap_err();
            let draft = e.draft.reset().unwrap_err();
            assert_eq!(stub_clear_was_rebuild(&target), restored, "target");
            assert_eq!(stub_clear_was_rebuild(&draft), restored, "draft");
            assert_eq!(e.target.state_restored, restored);
            assert_eq!(e.draft.state_restored, restored);
        }
    }

    /// The same for the worker's two clears: the driver's Reset frame and a re-attach.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_worker_rebuilds_only_a_restored_state() {
        use crate::runtime::stub_clear_was_rebuild;
        for restored in [true, false] {
            let (up_near, up_far) = tokio::io::duplex(1 << 16);
            let (down_near, _down_far) = tokio::io::duplex(1 << 16);
            let mut w = stub_worker(up_near, down_near);
            w.state_restored = restored;
            let mut driver = ActivationClient::from_stream(Box::new(up_far));
            driver
                .send_raw(&(FrameKind::Reset as u32).to_be_bytes())
                .await
                .unwrap();
            let (mut w, res) = tokio::task::spawn_blocking(move || {
                let res = w.handle_one_frame();
                (w, res)
            })
            .await
            .unwrap();
            assert_eq!(
                stub_clear_was_rebuild(&res.unwrap_err()),
                restored,
                "Reset frame"
            );

            let (up, _up_far) = tokio::io::duplex(64);
            let (down, _down_far) = tokio::io::duplex(64);
            let err = w
                .reattach_streams(cascadia_engine::StreamLinks::pipeline(
                    Some(Box::new(up)),
                    Some(Box::new(down)),
                ))
                .unwrap_err();
            assert_eq!(stub_clear_was_rebuild(&err), restored, "re-attach");
            assert_eq!(w.state_restored, restored);
        }
    }

    fn sample_wire_tensor() -> WireTensor {
        WireTensor::new(WireDType::I64, [1, 1, 2], i64_to_bytes(&[1, 2]))
    }

    // ---- what a round does to the two models ----

    #[derive(Debug, PartialEq, Eq)]
    enum ModelCall {
        Feed(Vec<i64>),
        Rewind(usize),
    }
    use ModelCall::{Feed, Rewind};

    /// Records its calls. Each feed is answered with the next scripted reply: the greedy token of
    /// every logits row.
    struct FakeModel {
        replies: std::collections::VecDeque<Vec<i64>>,
        calls: Vec<ModelCall>,
    }

    impl FakeModel {
        fn new(replies: &[&[i64]]) -> Self {
            Self {
                replies: replies.iter().map(|r| r.to_vec()).collect(),
                calls: Vec::new(),
            }
        }
    }

    impl RoundModel for FakeModel {
        fn feed(&mut self, input_ids: &[i64]) -> Result<(Vec<f32>, [usize; 3]), EngineError> {
            self.calls.push(Feed(input_ids.to_vec()));
            let greedy = self.replies.pop_front().expect("an unscripted feed");
            assert_eq!(greedy.len(), input_ids.len(), "one logits row per token");
            let logits: Vec<f32> = greedy.iter().flat_map(|&t| one_hot(t)).collect();
            Ok((logits, [1, greedy.len(), FAKE_VOCAB]))
        }
        fn rewind(&mut self, k: usize) {
            self.calls.push(Rewind(k));
        }
    }

    const FAKE_VOCAB: usize = 8;

    fn one_hot(token: i64) -> Vec<f32> {
        let mut row = vec![0.0; FAKE_VOCAB];
        row[token as usize] = 1.0;
        row
    }

    /// A task whose first sampled token is 0 and whose draft proposes 1 next.
    fn active_after_first_token(max_tokens: u32) -> ActiveSpec {
        let mut task = GenerationTask::new("t0", "hi");
        task.max_tokens = max_tokens;
        ActiveSpec {
            task,
            #[cfg(feature = "kv_coord")]
            prompt_ids: vec![0, 0],
            prompt_tokens: 2,
            out: vec![0],
            emitted: Vec::new(),
            resume_seed_len: 0,
            prev_correction: 0,
            d_last_logit: one_hot(1),
            stats: SpecDecodeStats::default(),
            initialized: false,
            grammar: None,
            first_end: None,
        }
    }

    /// One round with the drafts [1, 2, 3]. The target answers `[0, 1, 2, 3]` with `t_greedy`; the
    /// draft answers its re-prime feed, if the round makes one, with `reprime`.
    fn round_of_three_drafts(
        t_greedy: &[i64],
        reprime: &[i64],
        eos: &[u32],
    ) -> (ActiveSpec, RoundResult, FakeModel, FakeModel) {
        let mut active = active_after_first_token(16);
        let mut draft = FakeModel::new(&[&[2], &[3], reprime]);
        let mut target = FakeModel::new(&[t_greedy]);
        let round = OvDistSpecEngine::run_round(
            &mut active,
            &mut draft,
            &mut target,
            &tiny_tokenizer(),
            &[],
            eos,
            3,
            16,
        )
        .unwrap();
        assert_eq!(target.calls[0], Feed(vec![0, 1, 2, 3]));
        assert_eq!(draft.calls[..2], [Feed(vec![1]), Feed(vec![2])]);
        (active, round, draft, target)
    }

    /// The last draft came from the previous logits, so the draft never fed it. When the target
    /// accepts every draft, the draft must feed it ahead of the correction.
    #[test]
    fn a_round_that_accepts_every_draft_feeds_the_last_one_to_the_draft() {
        let (active, round, draft, target) = round_of_three_drafts(&[1, 2, 3, 4], &[6, 5], &[]);
        assert!(!round.finished);
        assert_eq!(round.token_ids, [1, 2, 3, 4]);
        assert_eq!(target.calls[1..], [Rewind(0)]);
        assert_eq!(draft.calls[2..], [Rewind(0), Feed(vec![3, 4])]);
        assert_eq!(active.prev_correction, 4);
        assert_eq!(active.d_last_logit, one_hot(5));
    }

    /// An accepted draft that is EOS ends the answer. The target drops it and the drafts after it,
    /// although it accepted all of them, and the draft drops what it fed of them.
    #[test]
    fn a_round_that_accepts_an_eos_rewinds_both_models_to_the_kept_drafts() {
        let (_, round, draft, target) = round_of_three_drafts(&[1, 2, 3, 4], &[], &[2]);
        assert!(round.finished);
        assert_eq!(round.token_ids, [1]);
        assert_eq!(target.calls[1..], [Rewind(2)]);
        assert_eq!(draft.calls[2..], [Rewind(1)]);
    }

    /// A rejected draft is dropped from the target. The draft fed every draft but the last, so it
    /// drops one fewer, and feeds only the correction.
    #[test]
    fn a_round_that_rejects_a_draft_rewinds_and_feeds_only_the_correction() {
        // The last draft is rejected.
        let (_, round, draft, target) = round_of_three_drafts(&[1, 2, 7, 4], &[5], &[]);
        assert!(!round.finished);
        assert_eq!(round.token_ids, [1, 2, 7]);
        assert_eq!(target.calls[1..], [Rewind(1)]);
        assert_eq!(draft.calls[2..], [Rewind(0), Feed(vec![7])]);
        // The second draft is rejected, so the third goes too.
        let (_, round, draft, target) = round_of_three_drafts(&[1, 7, 3, 4], &[5], &[]);
        assert_eq!(round.token_ids, [1, 7]);
        assert_eq!(target.calls[1..], [Rewind(2)]);
        assert_eq!(draft.calls[2..], [Rewind(1), Feed(vec![7])]);
    }

    /// A task that ends on its first token: only the draft fed that token, so it drops it again
    /// and sits level with the target.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_first_token_finish_rewinds_the_draft_by_that_token() {
        let (near, _far) = tokio::io::duplex(64);
        let mut e = stub_driver(Arc::new(tokio::sync::Mutex::new(
            ActivationClient::from_stream(Box::new(near)),
        )));
        e.draft.cache_len = 3;
        e.draft.logical_pos = 3;
        e.active = Some(active_after_first_token(1));
        let (e, chunks) = tokio::task::spawn_blocking(move || {
            let chunks = e.step();
            (e, chunks)
        })
        .await
        .unwrap();
        let chunks = chunks.unwrap();
        assert!(chunks.len() == 1 && chunks[0].1.is_final, "{chunks:?}");
        assert_eq!(e.draft.logical_pos, 2);
        assert_eq!(e.draft.valid_mask[..3], [1, 1, 0]);
    }

    // ---- warm resume on restored depths, round finish, draft reconcile ----

    /// A target restored deeper than the cache key goes cold. The old code clamped the target
    /// cursor to `len` and resumed: with the box's depths (draft 28, target 29, key 28) the cursor
    /// sat one short of the KV and the next feed's attention mask failed OpenVINO's shape check.
    #[test]
    fn a_target_deeper_than_the_cache_key_goes_cold() {
        assert_eq!(warm_depth(28, 29, 28), WarmDepth::TargetDeeperThanKey);
        assert_eq!(warm_depth(28, 30, 28), WarmDepth::TargetDeeperThanKey);
    }

    #[test]
    fn a_target_within_the_key_resumes_at_its_real_depth() {
        // Normal turn end: target one short of the key, draft level or one behind.
        assert_eq!(warm_depth(27, 27, 28), WarmDepth::Resume { t_pos: 27 });
        assert_eq!(warm_depth(26, 27, 28), WarmDepth::Resume { t_pos: 27 });
        // A round that ended at max_tokens with every draft accepted: target at the key.
        assert_eq!(warm_depth(27, 28, 28), WarmDepth::Resume { t_pos: 28 });
    }

    #[test]
    fn a_draft_ahead_of_or_far_behind_the_target_goes_cold() {
        assert_eq!(warm_depth(28, 27, 28), WarmDepth::DraftOutOfRange);
        assert_eq!(warm_depth(25, 27, 28), WarmDepth::DraftOutOfRange);
    }

    /// A round that fills `out` to exactly `max_tokens` finishes the task. Before, it reported
    /// not-finished, so one more round ran: it emitted nothing but fed the target, leaving the
    /// target's KV one or two positions past `prompt ++ out`.
    #[test]
    fn a_round_that_fills_max_tokens_exactly_finishes_the_task() {
        let mut out = vec![1; 14];
        let got = push_round_tokens(&mut out, &[7], 8, 16, &[]);
        assert_eq!(got, (false, true));
        assert_eq!(out.len(), 16);
        assert_eq!(&out[14..], &[7, 8]);
    }

    #[test]
    fn a_round_stops_at_max_tokens_and_at_eos() {
        // Budget runs out mid-round.
        let mut out = vec![1; 15];
        assert_eq!(
            push_round_tokens(&mut out, &[7, 9], 8, 16, &[]),
            (false, true)
        );
        assert_eq!(&out[15..], &[7]);
        // EOS among the accepted drafts: not appended, not max.
        let mut out = vec![1; 10];
        assert_eq!(
            push_round_tokens(&mut out, &[7, 2, 9], 8, 16, &[2]),
            (true, false)
        );
        assert_eq!(&out[10..], &[7]);
        // A round under the budget keeps going.
        let mut out = vec![1; 10];
        assert_eq!(
            push_round_tokens(&mut out, &[7], 8, 16, &[]),
            (false, false)
        );
        assert_eq!(out.len(), 12);
    }

    /// Every draft kept: the draft fed one fewer token than were kept, so the old
    /// `d_advanced - accepted` underflowed (a panic in debug builds; in release it wrapped and the
    /// rewind wiped the draft's whole mask). Nothing is rewound; the last draft is fed instead.
    #[test]
    fn all_drafts_kept_feeds_the_last_draft_instead_of_rewinding() {
        let r = round_rewinds(5, 5);
        assert_eq!((r.target, r.draft, r.feed_last_draft), (0, 0, true));
        let r = round_rewinds(1, 1);
        assert_eq!((r.target, r.draft, r.feed_last_draft), (0, 0, true));
    }

    #[test]
    fn rejected_drafts_are_rewound_from_both_models() {
        let r = round_rewinds(5, 2);
        assert_eq!((r.target, r.draft, r.draft_fed), (3, 2, 4));
        assert!(!r.feed_last_draft);
        let r = round_rewinds(5, 4);
        assert_eq!((r.target, r.draft), (1, 0));
        let r = round_rewinds(1, 0);
        assert_eq!((r.target, r.draft), (1, 0));
    }

    /// An accepted draft that is EOS: the drafts from it on are dropped from both models, not
    /// only the rejected ones. Before, the target kept every accepted draft and ended past the
    /// cache key, so the next turn could not resume.
    #[test]
    fn an_eos_among_the_accepted_drafts_rewinds_both_models_past_it() {
        // drafts [7, EOS, 9, 9]; the target accepts 7 and EOS, rejects the first 9.
        let mut out = vec![1; 5];
        let got = settle_round(&mut out, 4, &[7, 2], 8, 16, &[2]);
        assert_eq!(out, vec![1, 1, 1, 1, 1, 7]);
        assert!(got.hit_eos && !got.hit_max);
        assert_eq!((got.rewinds.target, got.rewinds.draft), (3, 2));
    }

    /// Depths of a finishing round's capture, from the engine's own bookkeeping. Before the
    /// round (prompt `p`, `o` tokens out) the target holds `p + o - 1` positions (the last token
    /// out is the correction it has not been fed) and the draft `p + o`. The round feeds the
    /// target `[prev_correction, drafts..]` and the draft every draft but the last; a finishing
    /// round feeds nothing more.
    struct Capture {
        draft: usize,
        target: usize,
        key: usize,
        finished: bool,
    }

    fn finish_round(
        p: usize,
        o: usize,
        drafts: &[i64],
        accepted: usize,
        correction: i64,
        max: usize,
    ) -> Capture {
        let mut out = vec![1; o];
        let r = settle_round(
            &mut out,
            drafts.len(),
            &drafts[..accepted],
            correction,
            max,
            &[2],
        );
        let target = (p + o - 1) + 1 + drafts.len() - r.rewinds.target;
        let draft = (p + o) + r.rewinds.draft_fed - r.rewinds.draft;
        Capture {
            draft,
            target,
            key: p + out.len(),
            finished: r.hit_eos || r.hit_max,
        }
    }

    /// Every way a turn can finish leaves a capture `warm_depth` resumes (EOS id 2, max 16).
    #[test]
    fn every_finishing_path_leaves_a_warm_resumable_capture() {
        let p = 10;
        let cases: [(&str, Capture); 5] = [
            // Fills max_tokens exactly, one draft rejected.
            ("exact max fill", finish_round(p, 13, &[7, 9, 9], 2, 8, 16)),
            // Fills max_tokens exactly, every draft accepted.
            (
                "exact max fill, all accepted",
                finish_round(p, 12, &[7, 7, 7], 3, 8, 16),
            ),
            // Every draft accepted and the budget ends before the correction.
            (
                "max with dropped correction",
                finish_round(p, 13, &[7, 7, 7], 3, 8, 16),
            ),
            // The correction is EOS.
            (
                "EOS as the correction",
                finish_round(p, 5, &[7, 8, 9], 1, 2, 16),
            ),
            // An accepted draft is EOS.
            (
                "EOS among the accepted drafts",
                finish_round(p, 5, &[7, 2, 9, 9], 2, 8, 16),
            ),
        ];
        for (
            name,
            Capture {
                draft,
                target,
                key,
                finished,
            },
        ) in cases
        {
            assert!(finished, "{name}: the round must finish the task");
            assert!(
                matches!(warm_depth(draft, target, key), WarmDepth::Resume { .. }),
                "{name}: draft {draft}, target {target}, key {key} is not warm-resumable: {:?}",
                warm_depth(draft, target, key)
            );
        }
    }

    /// A turn that finishes on its first token: `start_task` fed the prompt to both models and
    /// the first token only to the draft. Without the draft's rewind on that finish the capture
    /// has the draft ahead of the target, which `warm_depth` refuses.
    #[test]
    fn a_first_token_finish_leaves_a_warm_resumable_capture() {
        let p = 10;
        let (target, key) = (p, p + 1);
        let draft = p + 1 - FIRST_TOKEN_FINISH_DRAFT_REWIND;
        assert_eq!(
            warm_depth(draft, target, key),
            WarmDepth::Resume { t_pos: p }
        );
    }
}
