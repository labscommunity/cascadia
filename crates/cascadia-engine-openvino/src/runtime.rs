//! Multi-stage OpenVINO Runtime engine.
//!
//! Rust port of `cascadia/worker/engines/openvino/ov_runtime.py`. Loads
//! pre-exported per-stage stateful OV IRs (v3+ shard format), runs them
//! across the existing TCP transport, with stateful KV cache internal to
//! the IR and `reset_state()` between independent generation tasks.
//!
//! Pipeline-dir layout (as produced by `cascadia shard`):
//! ```text
//! <pipeline-dir>/
//!     pipeline_config.json
//!     tokenizer/                 # HF tokenizer.json + special tokens
//!     stage_0/openvino_model.{xml,bin}, stage_config.json
//!     stage_N/...
//! ```
//!
//! Wire format between stages (non-packed path): each activation is TWO frames,
//! `[lead] [hidden_states f16]`. The lead is an I64 tensor carrying the per-hop
//! sequence number, which the downstream neighbour echoes back on its token so
//! a late orphan token can be discarded rather than read by the next request
//! (see `encode_wire_lead`). The token reply is I32 `[1,1,2]` = `[token, seq]`.
//!
//! Stateful shards send lead `[1,1,1]` = `[seq]`: each stage tracks its own
//! absolute-position counter (computing cos/sin locally, no position on the
//! wire), and that counter resets when an activation with seq_len > 1 arrives
//! (a prefill signal for relay/last stages).
//!
//! Stateless static-shape (NPU) shards (`stage_config.stateful == false`)
//! instead drive a host-side bounded KV ring per stage (see `StaticKv`).
//! Because static shards are seq=1, the seq>1 prefill signal is unavailable,
//! so they send lead `[1,1,2]` = `[seq, position]` carrying the absolute
//! position; downstream stages reset their ring at position 0 and derive the
//! visible-past count from it, keeping every stage's ring in lockstep. This
//! path works single- or multi-stage (pipeline-parallel NPU).
//!
//! The lead frame's shape is what distinguishes the two paths on the wire, and
//! a stage rejects a lead that does not match its own staticness.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::decode_keep::{decode_keeping, tool_marker_ids};
use crate::structured::{self, start_grammar};
use async_trait::async_trait;
use cascadia_engine::{Builder, Engine, EngineError, EngineResult, LoadStream};
#[cfg(test)]
use cascadia_grammar::GrammarFactory;
use cascadia_grammar::{CompiledGrammar, GrammarMask};
use cascadia_grammar::{
    MaskMiss, MaskRecvCache, MaskSendCache, WireMask, MASK_MISS_MESSAGE, MASK_MISS_TOKEN,
    MASK_PROBE, MASK_PROBE_OK_TOKEN, MASK_PROBE_REPROBE_AFTER, MASK_PROBE_TIMEOUT, REPEAT,
    STAGE_STEP_FAILED_MESSAGE, STAGE_STILL_ANSWERING_MESSAGE,
};
use cascadia_ov_genai_shim::{
    advance_emitted, DType as ShimDType, Error as OvError, PluginConfig, Runtime as OvRuntime,
};
use cascadia_transport::{
    ActivationClient, ActivationServer, DType as WireDType, Tensor as WireTensor, MAX_RANK,
};
use cascadia_types::{Chunk, GenerationTask, LoadProgress, PeerLayout, ShardSpec, TaskId};
use futures::stream;
use serde::Deserialize;
use tokenizers::Tokenizer;
use tracing::{debug, error, info, warn};

use crate::rotary::{load_model_config, Rotary};
use crate::warn_limit::{StepWarn, StepWarnLimiter};

// -------- pipeline / stage config --------

#[derive(Debug, Deserialize)]
struct PipelineConfig {
    model_id: String,
    num_stages: u32,
    #[serde(default)]
    num_layers: u32,
    #[serde(default)]
    hidden_size: u32,
    #[serde(default)]
    export_version: Option<String>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize, Default)]
struct StageConfig {
    #[serde(default)]
    layer_start: u32,
    #[serde(default)]
    layer_end: u32,
    #[serde(default)]
    has_embed: bool,
    #[serde(default)]
    has_head: bool,
    #[serde(default)]
    export_version: Option<String>,
    /// NPU (`--target npu`) export: KV is stateless (explicit past_kv-in /
    /// present-out) and all shapes are static. Old/standard shards omit the
    /// field and are stateful (default true). When false, the engine drives
    /// the static-KV path (host-side bounded ring) instead of OV state.
    #[serde(default = "default_true")]
    stateful: bool,
    #[serde(default)]
    static_seq: Option<u32>,
    #[serde(default)]
    static_context: Option<u32>,
    /// Packed multi-slot IR variant (openvino_packed_model.xml): how many
    /// independent requests share one inference via the sequence dimension.
    #[serde(default)]
    packed_slots: Option<u32>,
    #[serde(default)]
    packed_seq: Option<u32>,
    #[serde(default)]
    packed_context: Option<u32>,
    /// Chunked-prefill IR variant (openvino_prefill_model.xml) query-window
    /// width, exported via `--static-prefill-seq`. Absent/None on decode-only
    /// static exports and on all stateful exports.
    #[serde(default)]
    static_prefill_seq: Option<u32>,
    /// Total context of the prefill variant; its past-KV length
    /// (`static_prefill_context - static_prefill_seq`) must equal the decode
    /// variant's (`static_context - 1`) so both share one host KV ring.
    #[serde(default)]
    static_prefill_context: Option<u32>,
    #[serde(default)]
    num_kv_heads: Option<u32>,
    #[serde(default)]
    head_dim: Option<u32>,
}

fn read_pipeline_config(p: &Path) -> Result<PipelineConfig, EngineError> {
    let bytes = std::fs::read(p.join("pipeline_config.json"))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| EngineError::InvalidConfig(format!("pipeline_config.json: {e}")))
}

fn read_stage_config(p: &Path) -> Result<StageConfig, EngineError> {
    let bytes = std::fs::read(p.join("stage_config.json"))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| EngineError::InvalidConfig(format!("stage_config.json: {e}")))
}

// -------- generation_config.json (eos_token_id lookup) --------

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

/// Return ALL EOS token ids configured for the model. Many recent
/// instruct models (Llama 3.x, Qwen3, Gemma 2) list multiple EOS:
/// `[<|end_of_text|>, <|eom_id|>, <|eot_id|>]` for Llama 3.3, for
/// example. The chat-end token is usually the LAST entry, not the
/// first — keeping only `ids.first()` made the model run past
/// `<|eot_id|>` and start hallucinating fake "assistant\n\n…" turns.
/// Caller stops generation if the next token matches any of these.
fn lookup_eos(model_dir: &Path) -> Vec<u32> {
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

// -------- helpers: bytes <-> typed slices --------

fn i64_to_bytes(v: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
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

pub(crate) fn f32_to_f16_bytes(v: &[f32]) -> Vec<u8> {
    use half::f16;
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        let h = f16::from_f32(*x);
        out.extend_from_slice(&h.to_bits().to_le_bytes());
    }
    out
}

fn argmax_last_row(logits: &[f32], vocab: usize) -> i32 {
    let row = &logits[logits.len() - vocab..];
    // NaN-aware (see crate::dist_spec::argmax for rationale).
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut saw_finite = false;
    for (i, v) in row.iter().enumerate() {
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
            "argmax_last_row: all logits non-finite; returning token 0 — \
             likely indicates a numerically broken forward pass"
        );
    }
    best_i as i32
}

pub(crate) fn map_ov_err(err: OvError) -> EngineError {
    match err {
        OvError::Stub => {
            EngineError::Backend("openvino shim built without --features openvino".into())
        }
        OvError::Utf8(s) => EngineError::InvalidConfig(s),
        OvError::Native(s) => EngineError::Backend(s),
    }
}

/// The two ways to clear an OV stateful request's KV between independent turns.
/// A trait only so the choice made by [`clear_ov_state`] can be observed with a
/// fake in tests; the production implementation is [`OvRuntime`] itself.
pub(crate) trait OvStateClear {
    /// The cheap reset: `VariableState::reset()` on every state.
    fn reset_state(&mut self) -> Result<(), OvError>;
    /// Drop the InferRequest and build a fresh one off the compiled model.
    fn recreate_request(&mut self) -> Result<(), OvError>;
}

impl OvStateClear for OvRuntime {
    fn reset_state(&mut self) -> Result<(), OvError> {
        OvRuntime::reset_state(self)
    }
    fn recreate_request(&mut self) -> Result<(), OvError> {
        OvRuntime::recreate_request(self)
    }
}

/// Clear a stateful request before a cold turn. After a `set_state_blob` has
/// been applied (`state_restored`), the cheap `reset_state` does not scrub
/// the restored state (see the shim's `recreate_request` doc, and
/// `scrub_after_set_state`), so a cold turn would run on warm-restore residue;
/// rebuild the request instead. The flag is cleared only once a rebuild
/// succeeds, so a failed one is retried on the next clear rather than silently
/// downgraded to the reset that cannot scrub it. A turn that never restored
/// keeps the cheap reset, so default (non-`kv_coord`) builds are unchanged.
pub(crate) fn clear_ov_state(
    rt: &mut impl OvStateClear,
    state_restored: &mut bool,
) -> EngineResult<()> {
    if *state_restored {
        rt.recreate_request().map_err(map_ov_err)?;
        *state_restored = false;
        Ok(())
    } else {
        rt.reset_state().map_err(map_ov_err)
    }
}

/// Which clear [`clear_ov_state`] chose, read from its error on the stub runtime: true for the
/// rebuild, false for the cheap reset.
#[cfg(all(test, not(feature = "openvino")))]
pub(crate) fn stub_clear_was_rebuild(err: &EngineError) -> bool {
    match err {
        EngineError::Backend(m) if m.contains("without --features openvino") => {
            m.starts_with("recreate_request")
        }
        _ => panic!("not an error of a stub clear: {err:?}"),
    }
}

/// Undo a restore right now (a failed `set_state_blob`, a rejected warm verdict):
/// rebuild the request, because `reset_state` cannot scrub restore residue.
/// Rebuilds at most once per restore: a successful rebuild clears
/// `state_restored`, so the next cold clear is the cheap reset again; a failed
/// one leaves it set so that clear retries the rebuild. Only `kv_coord`
/// builds restore state, so only they (and the unit tests) call it.
#[cfg(any(feature = "kv_coord", test))]
pub(crate) fn scrub_restore_now(
    rt: &mut impl OvStateClear,
    state_restored: &mut bool,
) -> EngineResult<()> {
    *state_restored = true;
    clear_ov_state(rt, state_restored)
}

/// Decode a float output port's raw bytes to f32, by its reported dtype.
/// Shared by every output-reading path (run_first / run_relay / static).
fn bytes_to_f32(dtype: ShimDType, bytes: &[u8]) -> EngineResult<Vec<f32>> {
    match dtype {
        ShimDType::F32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        ShimDType::F16 => Ok(f16_bytes_to_f32(bytes)),
        other => Err(EngineError::Backend(format!(
            "unexpected float output dtype {other:?}"
        ))),
    }
}

/// Pick the next token from a logits output's LAST row — the seq-agnostic
/// case of `argmax_logits_row`, kept as the common entry point. Shares its
/// shape guards so degenerate-logits handling cannot diverge.
fn argmax_logits(logits: &[f32], shape: &[usize]) -> EngineResult<i32> {
    argmax_logits_row(logits, shape, logits_row_count(logits, shape)? - 1)
}

/// Number of whole `vocab`-wide rows in a logits output (at least one), with
/// the shape guards `argmax_logits` relies on.
fn logits_row_count(logits: &[f32], shape: &[usize]) -> EngineResult<usize> {
    let vocab = match shape.last() {
        Some(&v) if v > 0 => v,
        _ => {
            return Err(EngineError::Backend(format!(
                "logits output has empty/zero last dim: shape={shape:?}"
            )))
        }
    };
    let rows = logits.len() / vocab;
    if rows == 0 {
        return Err(EngineError::Backend(format!(
            "logits len {} < vocab {vocab} (shape={shape:?})",
            logits.len()
        )));
    }
    // A length that isn't a whole number of rows means the producer handed
    // us a truncated/corrupted buffer — fail loud instead of confidently
    // argmaxing a start-aligned window and silently dropping the tail.
    if logits.len() % vocab != 0 {
        return Err(EngineError::Backend(format!(
            "logits len {} is not a multiple of vocab {vocab} (shape={shape:?})",
            logits.len()
        )));
    }
    Ok(rows)
}

/// Argmax over row `row` of a `[.., seq, vocab]` logits output. The chunked
/// prefill path needs the LAST REAL row (`real - 1`), not the last row —
/// rows `real..seq` of a padded chunk are garbage pad-query outputs.
fn argmax_logits_row(logits: &[f32], shape: &[usize], row: usize) -> EngineResult<i32> {
    let vocab = match shape.last() {
        Some(&v) if v > 0 => v,
        _ => {
            return Err(EngineError::Backend(format!(
                "logits output has empty/zero last dim: shape={shape:?}"
            )))
        }
    };
    let end = (row + 1)
        .checked_mul(vocab)
        .filter(|&e| e <= logits.len())
        .ok_or_else(|| {
            EngineError::Backend(format!(
                "logits row {row} out of range: len {} vocab {vocab} (shape={shape:?})",
                logits.len()
            ))
        })?;
    Ok(argmax_last_row(&logits[..end], vocab))
}

// -------- structured output (grammar-masked picks) --------

/// Whether the row at absolute position `row_position` picks the next
/// generated token: the last prompt row (position `prompt_len - 1`) or any
/// decode row after it. Earlier prompt rows only fill the KV; whatever is
/// picked from them is discarded, so they are never masked.
fn row_picks_next_token(row_position: i64, prompt_len: usize) -> bool {
    row_position + 1 >= prompt_len as i64
}

/// Row `row` of a `[.., seq, vocab]` logits output, with the same shape
/// guards as [`argmax_logits_row`].
fn logits_row<'a>(logits: &'a [f32], shape: &[usize], row: usize) -> EngineResult<&'a [f32]> {
    let vocab = match shape.last() {
        Some(&v) if v > 0 => v,
        _ => {
            return Err(EngineError::Backend(format!(
                "logits output has empty/zero last dim: shape={shape:?}"
            )))
        }
    };
    let start = row * vocab;
    logits.get(start..start + vocab).ok_or_else(|| {
        EngineError::Backend(format!(
            "logits row {row} out of range: len {} vocab {vocab} (shape={shape:?})",
            logits.len()
        ))
    })
}

/// Greedy pick among the tokens the grammar allows, the lowest allowed one
/// when every allowed logit is `-inf`/NaN. `Err` when nothing in the row is
/// allowed: never an unmasked token.
fn masked_argmax(row: &[f32], mask: &mut GrammarMask) -> EngineResult<i32> {
    mask.pick_greedy(row).map(|t| t as i32)
}

/// The one pick helper of the single-task first stage. Picks from row `row`
/// (absolute position `row_position`) of `logits`; a grammar task's mask
/// applies only when that row picks the next generated token
/// ([`row_picks_next_token`]), whichever prefill or decode path produced it.
/// The matcher is not advanced here: the caller commits the token.
fn pick_next_token(
    logits: &[f32],
    shape: &[usize],
    row: usize,
    row_position: i64,
    prompt_len: usize,
    grammar: Option<&mut GrammarMask>,
) -> EngineResult<i32> {
    match grammar.filter(|_| row_picks_next_token(row_position, prompt_len)) {
        Some(mask) => masked_argmax(logits_row(logits, shape, row)?, mask),
        None => argmax_logits_row(logits, shape, row),
    }
}

/// [`pick_next_token`] for a static prefill chunk of `take` real rows that
/// starts at `chunk_start`: the last real row, never a pad row.
fn pick_chunk_token(
    out: &[f32],
    shape: &[usize],
    take: usize,
    chunk_start: i64,
    prompt_len: usize,
    grammar: Option<&mut GrammarMask>,
) -> EngineResult<i32> {
    let last = take
        .checked_sub(1)
        .ok_or_else(|| EngineError::Backend("prefill chunk with no real rows".into()))?;
    pick_next_token(
        out,
        shape,
        last,
        chunk_start + last as i64,
        prompt_len,
        grammar,
    )
}

/// Packed decode: one pick per sampled `(row, slot)`. A row-shape error is the
/// whole batch's (outer `Err`); a grammar slot's dead end is that slot's only
/// (its inner `Err`), so the other slots keep their tokens. Plain slots keep
/// the unmasked argmax.
fn pick_packed_rows(
    logits: &[f32],
    shape: &[usize],
    sampled: &[(usize, usize)],
    slots: &mut [Option<crate::packed_exec::PackedSlot>],
) -> EngineResult<Vec<(usize, EngineResult<i32>)>> {
    let mut picks = Vec::with_capacity(sampled.len());
    for &(row, slot) in sampled {
        let pick = match slots.get_mut(slot).and_then(|s| s.as_mut()) {
            Some(s) if s.grammar.is_some() => {
                let r = logits_row(logits, shape, row)?;
                // A best-effort grammar that fails here is dropped: the plain argmax.
                let task = &mut s.task;
                structured::pick_or_drop(
                    &mut s.grammar,
                    |mask| match mask {
                        Some(mask) => masked_argmax(r, mask),
                        None => argmax_logits_row(logits, shape, row),
                    },
                    |grammar, e| structured::drop_failed_grammar(task, grammar, e),
                )
            }
            _ => Ok(argmax_logits_row(logits, shape, row)?),
        };
        picks.push((slot, pick));
    }
    Ok(picks)
}

/// Decode `generated` (tool-call markers in `keep` kept as text) and hand
/// back only what `emitted` doesn't hold yet, via the shim's
/// `advance_emitted`; `running` is false on the terminal read, which flushes
/// anything held back. The bool is true when the decode diverged from
/// `emitted` and was re-anchored.
fn emitted_delta(
    tok: &Tokenizer,
    generated: &[i32],
    emitted: &mut Vec<u8>,
    running: bool,
    keep: &[(u32, String)],
) -> tokenizers::Result<(String, bool)> {
    let ids: Vec<u32> = generated.iter().map(|&t| t as u32).collect();
    let full_text = decode_keeping(tok, &ids, keep)?;
    Ok(advance_emitted(emitted, full_text.as_bytes(), running))
}

/// After a token is committed: advance a grammar task's matcher. `Ok(true)`
/// when the JSON is complete (the task ends with `stop`); `Err` when the
/// grammar rejects the token. Always `Ok(false)` without a grammar.
fn commit_grammar_token(grammar: Option<&mut GrammarMask>, token: i32) -> EngineResult<bool> {
    let Some(mask) = grammar else {
        return Ok(false);
    };
    mask.accept(token as u32)?;
    Ok(mask.finished())
}

/// [`commit_grammar_token`] for a running task: a best-effort grammar that
/// fails on the token is dropped ([`structured::drop_failed_grammar`]) and
/// the token commits unconstrained; a strict one's error is returned.
fn commit_task_token(
    task: &mut GenerationTask,
    grammar: &mut Option<GrammarMask>,
    token: i32,
) -> EngineResult<bool> {
    match commit_grammar_token(grammar.as_mut(), token) {
        Err(e) if structured::drop_failed_grammar(task, grammar, &e) => Ok(false),
        other => other,
    }
}

/// Whether the task ends on the token just committed, and why. A grammar
/// finish is a stop even when it lands on the last allowed token.
fn token_finish(
    generated: usize,
    max_tokens: usize,
    is_eos: bool,
    grammar_finished: bool,
) -> Option<cascadia_types::FinishReason> {
    if grammar_finished || is_eos {
        Some(cascadia_types::FinishReason::Stop)
    } else if generated >= max_tokens {
        Some(cascadia_types::FinishReason::Length)
    } else {
        None
    }
}

/// Commits `token` to a packed slot: advances its matcher, appends the token
/// and decides whether the slot ends. `Err` when the grammar rejects the
/// token, which fails that slot alone.
fn commit_packed_token(
    t: &mut crate::packed_exec::PackedSlot,
    token: i32,
    eos: &[u32],
) -> EngineResult<Option<cascadia_types::FinishReason>> {
    let grammar_finished = commit_task_token(&mut t.task, &mut t.grammar, token)?;
    t.last_token = token;
    t.generated.push(token);
    let max_tokens = t.task.max_tokens.max(1) as usize;
    let is_eos = eos.contains(&(token as u32));
    Ok(token_finish(
        t.generated.len(),
        max_tokens,
        is_eos,
        grammar_finished,
    ))
}

/// The error chunk that ends one packed slot's request.
fn packed_slot_error_chunk(ps: crate::packed_exec::PackedSlot, e: &EngineError) -> (TaskId, Chunk) {
    (
        ps.task.task_id.clone(),
        Chunk::error(ps.task.task_id, e.to_string()),
    )
}

/// Normalize an output shape to a 3D `[batch, seq, hidden]` for the wire.
fn to_shape3(shape: &[usize]) -> [usize; 3] {
    match shape.len() {
        3 => [shape[0], shape[1], shape[2]],
        2 => [1, shape[0], shape[1]],
        _ => [1, 1, shape.last().copied().unwrap_or(0)],
    }
}

/// Refuse a packed variant whose query window is narrower than its slot count.
///
/// A decode step lays down one row per ready slot, but the plan is only
/// `packed_seq` rows wide — so with `packed_seq < slots` the slots past the
/// window never get a row, and sampling then asks for a logits row the output
/// does not contain. `packed_seq > slots` is fine and useful: the extra rows
/// widen a prefill chunk. Only the narrow case is broken.
fn packed_geometry_error(slots: u32, packed_seq: u32) -> Option<String> {
    (packed_seq < slots).then(|| {
        format!(
            "packed variant has packed_seq={packed_seq} but packed_slots={slots}: the query \
             window cannot be narrower than the slot count, or slots beyond it can never \
             decode. Rebuild with `python tools/packed_variant.py <stage_dir> --slots {slots}` \
             (packed_seq defaults to the slot count)"
        )
    })
}

/// Refuse a prompt that cannot fit one packed slot's KV region.
///
/// A slot's region is a bounded window: once it fills, the oldest entries slide
/// out. Serving an over-region prompt would answer from a silently truncated
/// prompt — a request that looks successful and is wrong — so admission rejects
/// it instead. Both remedies are the operator's, so name both.
fn packed_prompt_too_long(prompt_tokens: usize, region: usize) -> Option<String> {
    (prompt_tokens > region).then(|| {
        format!(
            "prompt is {prompt_tokens} tokens but this worker's per-slot KV region holds \
             {region}; raise --static-context or lower --packed-slots (per-slot context is \
             (static_context - 1 - packed_prefix) / packed_slots)"
        )
    })
}

/// `Some(reason)` when a prompt is longer than the unpacked static (NPU) KV ring
/// (`past_len = static_context - 1`); prefill would otherwise evict the prompt's
/// head and answer through a sliding window.
fn static_prompt_too_long(prompt_tokens: usize, past_len: usize) -> Option<String> {
    (prompt_tokens > past_len).then(|| {
        format!(
            "prompt is {prompt_tokens} tokens but this pipeline's static KV window holds \
             {past_len}; re-export with a larger --static-context"
        )
    })
}

/// Encode a packed step's per-row assignment as one framed I64 `[1, 3, S]`
/// tensor: row 0 slot ids (`-1` = idle row), row 1 absolute positions, row 2
/// the shared-prefix reuse length. The packed analogue of
/// `encode_wire_position` — downstream stages need per-ROW routing, not one
/// scalar, to rebuild the mask and scatter each row into the right slot's ring.
///
/// The reuse length must travel: only the driver stage holds the prompt ids to
/// match against the prefix cache, but EVERY stage has to open the same shared
/// columns or its attention would disagree with stage 0's.
fn encode_wire_plan(rows: &[Option<(usize, i64, usize)>]) -> WireTensor {
    let s = rows.len();
    let mut data = Vec::with_capacity(s * 3 * 8);
    for r in rows {
        let slot: i64 = r.map(|(sl, _, _)| sl as i64).unwrap_or(-1);
        data.extend_from_slice(&slot.to_le_bytes());
    }
    for r in rows {
        let pos: i64 = r.map(|(_, p, _)| p).unwrap_or(0);
        data.extend_from_slice(&pos.to_le_bytes());
    }
    for r in rows {
        let sh: i64 = r.map(|(_, _, sh)| sh as i64).unwrap_or(0);
        data.extend_from_slice(&sh.to_le_bytes());
    }
    WireTensor::new(WireDType::I64, [1, 3, s as u32], data)
}

/// Decode + validate a packed plan frame. Rejects a wrong dtype/rank, a
/// length/shape disagreement, out-of-range slot ids, and negative positions —
/// each of which would otherwise index or wrap somewhere downstream.
fn decode_wire_plan(
    t: &WireTensor,
    slots: usize,
) -> EngineResult<Vec<Option<(usize, i64, usize)>>> {
    let s = t.shape[2] as usize;
    if t.dtype != WireDType::I64 || t.shape[0] != 1 || t.shape[1] != 3 || s == 0 {
        return Err(EngineError::Backend(format!(
            "expected an I64 [1,3,S] packed plan frame, got dtype={:?} shape={:?} — likely a \
             packed/non-packed pipeline mismatch or a desynced activation stream",
            t.dtype, t.shape
        )));
    }
    if t.data.len() != s * 3 * 8 {
        return Err(EngineError::Backend(format!(
            "packed plan frame payload {} bytes does not match shape {:?}",
            t.data.len(),
            t.shape
        )));
    }
    let rd = |i: usize| -> i64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&t.data[i * 8..i * 8 + 8]);
        i64::from_le_bytes(b)
    };
    let mut out = Vec::with_capacity(s);
    for r in 0..s {
        let slot = rd(r);
        let pos = rd(s + r);
        let shared = rd(2 * s + r);
        if slot < 0 {
            out.push(None);
            continue;
        }
        if shared < 0 || shared > pos {
            return Err(EngineError::Backend(format!(
                "packed plan row {r} has shared_use={shared} inconsistent with position {pos}"
            )));
        }
        if slot as usize >= slots {
            return Err(EngineError::Backend(format!(
                "packed plan row {r} names slot {slot} but this stage has {slots} slots"
            )));
        }
        if pos < 0 {
            return Err(EngineError::Backend(format!(
                "packed plan row {r} has negative position {pos}"
            )));
        }
        out.push(Some((slot as usize, pos, shared as usize)));
    }
    Ok(out)
}

/// True when a packed plan carries a prefill chunk: some slot owns more than
/// one row (decode frames have at most one row per slot). Picks the token
/// reply's deadline budget — a prefill reply waits on multi-token compute
/// across every remaining stage. A single-row prefill chunk is
/// indistinguishable from a decode row here and gets the strict decode
/// deadline, which a one-row tail inference fits comfortably.
fn plan_has_prefill_rows(rows: &[Option<(usize, i64, usize)>]) -> bool {
    let mut seen = std::collections::HashSet::new();
    rows.iter()
        .flatten()
        .any(|(slot, _, _)| !seen.insert(*slot))
}

/// Encode the head stage's per-row sampled tokens as I64 `[1, 1, S]`. The
/// non-packed path returns one token; packed returns one per active row, in
/// row order, with 0 for idle rows (never read).
fn encode_wire_tokens(tokens: &[i32]) -> WireTensor {
    let mut data = Vec::with_capacity(tokens.len() * 8);
    for &t in tokens {
        data.extend_from_slice(&(t as i64).to_le_bytes());
    }
    WireTensor::new(WireDType::I64, [1, 1, tokens.len() as u32], data)
}

fn decode_wire_tokens(t: &WireTensor) -> EngineResult<Vec<i32>> {
    if t.dtype != WireDType::I64 || t.data.len() % 8 != 0 || t.data.is_empty() {
        return Err(EngineError::Backend(format!(
            "expected an I64 packed token frame, got dtype={:?} len={}",
            t.dtype,
            t.data.len()
        )));
    }
    Ok(t.data
        .chunks_exact(8)
        .map(|c| {
            let mut b = [0u8; 8];
            b.copy_from_slice(c);
            i64::from_le_bytes(b) as i32
        })
        .collect())
}

/// The NACK a stage sends instead of a token reply: an EMPTY token frame,
/// `[1, 1, 0]` I64 with no payload.
///
/// A stage that has consumed a (plan, hidden) pair OWES its upstream a reply,
/// so a failed step must still answer — and this is the answer that means
/// "the batch is lost, the link is not". Emptiness is what carries that: the
/// frame is wire-valid (shape and payload agree, so the stream stays aligned)
/// while a real reply always carries one token per row and can never be
/// empty. Paired with [`is_packed_nack`] deliberately — the sender and the
/// recogniser have to agree on one shape, so they are defined together and
/// tested together.
fn packed_nack_frame() -> WireTensor {
    encode_wire_tokens(&[])
}

/// Is this reply the downstream's NACK rather than a token frame?
///
/// The test is "carries no tokens" — a zero element count, exactly what
/// [`packed_nack_frame`] sends and exactly what a real reply (one token per
/// row, rows >= 1) can never be.
///
/// Deliberately NOT an equality check against the whole frame: a zero-element
/// frame holds no tokens whatever its dtype byte claims, so reading it as a
/// lost batch is right either way, and a stricter test would instead hand it
/// to [`decode_wire_tokens`] to be reported as wire corruption.
///
/// Call this BEFORE `decode_wire_tokens`, which rejects an empty payload as
/// malformed and would otherwise turn every NACK into a bogus frame error.
fn is_packed_nack(reply: &WireTensor) -> bool {
    reply.elements() == Some(0)
}

/// Type the error that retires an in-flight packed batch.
///
/// A lost batch is not a lost link, and [`EngineError::BatchAborted`] says so
/// structurally instead of leaving the answer to whichever substrings the
/// message happens to carry — abort messages quote their cause, and that
/// cause is routinely a transport failure on some *other* rank's socket.
///
/// A cause that is itself connection-fatal (this stage's own poisoned or dead
/// socket) is passed through untouched: that link really is gone, and
/// anything downstream of here that classifies the error — the relay loop
/// today, a dead-wire latch later — must still see it as fatal.
fn packed_abort_error(e: EngineError) -> EngineError {
    match e {
        // Already a lost batch (a downstream NACK relayed up to this stage):
        // reuse it rather than wrapping the same words twice.
        already @ EngineError::BatchAborted(_) => already,
        fatal if fatal.is_connection_fatal() => fatal,
        other => EngineError::BatchAborted(format!("the packed step failed: {other}")),
    }
}

/// The client-facing text every task retired by one aborted packed batch
/// receives. A [`EngineError::BatchAborted`] already reads "batch aborted: …"
/// in its Display, and a cause left connection-fatal keeps its own wording, so
/// name the abort here rather than prefixing it twice.
fn packed_abort_message(aborted: &EngineError) -> String {
    match aborted {
        EngineError::BatchAborted(_) => aborted.to_string(),
        fatal => format!("packed batch aborted: {fatal}"),
    }
}

/// Why a packed batch was lost to a downstream NACK: the plain words, with no
/// structured-output decline in front.
const PACKED_NACK_WHY: &str = "downstream stage failed its packed step and NACKed this batch \
                               (empty token frame); the pipeline link stays aligned";

/// What one retired slot of an aborted packed batch is told. A
/// structured-output decline (a later stage failed the masked step, or one
/// still answering an earlier step) concerns the batch's grammar slots: a
/// plain slot in the same mixed batch lost its step to that failure, but is
/// told so without structured-output words — the plain packed-NACK text.
fn packed_slot_abort_message(msg: &str, grammar_slot: bool) -> String {
    let decline = [STAGE_STEP_FAILED_MESSAGE, STAGE_STILL_ANSWERING_MESSAGE]
        .iter()
        .any(|m| msg.contains(m));
    if decline && !grammar_slot {
        EngineError::BatchAborted(PACKED_NACK_WHY.into()).to_string()
    } else {
        msg.to_string()
    }
}

/// One-way latch: this stage's packed downstream link is dead for the rest of
/// the process.
///
/// A reply-deadline miss POISONS the downstream socket (the transport drops
/// it, so every later use answers `NotConnected`), and nothing reconnects:
/// [`ActivationClient`] dials once, at startup. On a relay rank that is
/// survivable — the step error is connection-fatal, the relay loop exits, and
/// the supervisor rebuilds the stage. Rank 0 has no relay loop: it is driven
/// by stream polls, so it would otherwise admit every new request, run the
/// local prefill, fail the exchange on a socket that can never come back, and
/// abort the batch — 100% failures, forever, behind one uniform per-batch WARN
/// while the rebuilt relay ranks sit in `accept()`.
///
/// The latch turns that into fail-fast-and-loud: the first fatal cause is
/// recorded once (with an `error!` naming the restart as the remedy) and every
/// later request is refused immediately, before any local inference is burned.
/// It is deliberately NOT a recovery mechanism — see [`Self::fail_fast_error`].
#[derive(Default)]
struct WireDeadLatch {
    /// Display text of the FIRST connection-fatal cause observed. `Some` means
    /// latched; the value is kept for attribution, never re-classified.
    cause: Option<String>,
}

impl WireDeadLatch {
    /// Feed the typed cause that just retired a packed batch.
    ///
    /// Classification is structural — [`EngineError::is_connection_fatal`] on
    /// the typed value, exactly as `packed_abort_error` left it. The message is
    /// only ever stored, never re-parsed: a batch abort whose text happens to
    /// quote some other rank's transport failure must not arm this latch, and
    /// [`EngineError::BatchAborted`] answers `false` before any substring is
    /// examined.
    ///
    /// Returns `true` on the latching transition ONLY — the caller logs there,
    /// so the operator-facing error is emitted once per process rather than
    /// once per aborted batch. Later fatal causes are redundant (the first one
    /// killed the link) and leave the stored cause untouched.
    fn observe(&mut self, aborted: &EngineError) -> bool {
        if self.cause.is_some() || !aborted.is_connection_fatal() {
            return false;
        }
        self.cause = Some(aborted.to_string());
        true
    }

    /// The first fatal cause, once latched.
    fn cause(&self) -> Option<&str> {
        self.cause.as_deref()
    }

    /// The error every request gets while latched, or `None` when the wire is
    /// still believed good.
    ///
    /// Two properties are load-bearing:
    ///
    /// * It is `Backend` carrying the literal "not connected", so
    ///   [`EngineError::is_connection_fatal`] answers `true` — fatality stays
    ///   observable to any supervisor plumbing added later. It must never be
    ///   [`EngineError::BatchAborted`], which is structurally non-fatal. The
    ///   phrase is written here rather than inherited from `cause`, because the
    ///   stored text need not match the classifier at all (a latch armed by the
    ///   structural [`EngineError::NotConnected`] displays as "peer link
    ///   unavailable", which no substring rule catches).
    /// * It quotes the original cause, so the operator and the SSE client both
    ///   learn what actually killed the link, not just that it is gone.
    fn fail_fast_error(&self) -> Option<EngineError> {
        self.cause.as_deref().map(|cause| {
            EngineError::Backend(format!(
                "packed downstream link is not connected: this stage latched a dead wire and \
                 fails every request until the process is restarted (first cause: {cause})"
            ))
        })
    }

    /// Issue #76: disarm the latch on re-attach. The dead packed downstream has
    /// been replaced with a fresh stream, so the recorded cause no longer
    /// applies and requests must be served again. The only caller is
    /// `reset_for_reattach`; a latch is otherwise one-way for the process life.
    fn clear(&mut self) {
        self.cause = None;
    }
}

/// Issue #76: a re-attach that keeps this stage's downstream must find it
/// live (`is_connected`: held, not dropped by the transport, not closed by
/// its peer as far as this stage has read). A dead one would park the stage
/// again on its first frame, so keeping it is refused with
/// [`cascadia_engine::kept_link_dead`] before anything is swapped. Upstreams
/// are always replaced (relay rule), so only the downstream can be kept.
/// Shared by ov-runtime, gemma4 and qwen36.
pub(crate) async fn check_kept_downstream_live(
    downstream: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
    kept: bool,
) -> EngineResult<()> {
    match downstream {
        Some(d) if kept && !d.lock().await.is_connected() => {
            Err(cascadia_engine::kept_link_dead("downstream"))
        }
        _ => Ok(()),
    }
}

/// Issue #76: validate a `reattach_streams` request for an ov-runtime stage
/// BEFORE any stream is swapped. Pure (no engine state) so the rule is
/// unit-testable without model weights.
///
/// `stateful` is `OvRuntimeEngine::is_stateful`. `stage` is this stage's
/// `LinkShape` (ov-runtime is pipeline-only, so
/// `LinkShape::pipeline(has_upstream, has_downstream)`). `links` is the
/// re-attach request; a `None` field means "keep the current stream".
///
/// `check_reattach_streams` covers the base rules (at least one link
/// replaced, only sides the stage has, no EP links) and the relay rule (a
/// stage with an upstream must replace it), so every re-attach already
/// cascades UP to the head. What is left here is the downward direction for a
/// stateful stage, which must also replace its downstream.
fn validate_reattach(
    stateful: bool,
    stage: cascadia_engine::LinkShape,
    links: &cascadia_engine::StreamLinks,
) -> EngineResult<()> {
    cascadia_engine::check_reattach_streams(stage, links)?;
    // A stateful relay resets its OV KV only when a multi-token frame arrives,
    // and the stateful wire carries no position (see `relay_middle_body`). In a
    // chain A->B->C where only the A<->B hop died, B keeping its live
    // downstream would leave C on the previous session's KV, and a 1-token
    // first request would skip C's reset: silent wrong output. Replacing B->C
    // makes C's upstream die (the embedder closes it first), so C is
    // re-attached and reset in turn, cascading to the tail.
    if stateful && stage.downstream && links.downstream.is_none() {
        return Err(EngineError::PeerRejected(
            "ov-runtime stateful stage with a downstream must replace it on re-attach \
             (downstream: None is rejected so the reset cascades down the chain)"
                .into(),
        ));
    }
    Ok(())
}

/// The stateful (non-static, non-packed) wire carries no position and no
/// request boundary: a relay resets its OV KV only when a multi-token hidden
/// frame arrives (`relay_middle_body`/`relay_last_body`). A cold 1-token prompt
/// is sent as a `[1, 1, H]` frame, byte-for-byte a decode step, so every relay
/// would run it on the previous request's KV and return a wrong token. The
/// head therefore refuses it (`Some(message)`) instead of sending it, at
/// `submit` (`OvRuntimeEngine::refuse_one_token_cold_prompt`, a client error)
/// with a step-time backstop in `step_first`.
///
/// Only a COLD 1-token prompt can reach this: a warm resume needs a cached
/// strict, non-empty prefix (`OvKvCache::take_warm`), so a 1-token prompt is
/// always cold. A warm turn whose SUFFIX is 1 token is safe and allowed: every
/// relay was RESTOREd to the prefix first (the head admits warm only on an
/// all-ranks verdict) and runs the suffix at the restored position.
///
/// `stateful` is `static_kv.is_none()` (packed heads never reach this path);
/// `is_last_stage` is true for a standalone (total == 1) stage, which has no
/// relays to mislead. Static chains carry the position on the wire and reset
/// at position 0, so they are not affected.
fn one_token_stateful_chain_refusal(
    prompt_tokens: usize,
    stateful: bool,
    is_last_stage: bool,
) -> Option<String> {
    (prompt_tokens == 1 && stateful && !is_last_stage).then(|| {
        "1-token prompts are not supported on a stateful multi-stage chain: relays cannot \
         tell a new request from a decode step; use a static/packed layout or a longer prompt"
            .to_string()
    })
}

/// The relay failed to answer its upstream. When the step it was answering
/// for ALSO failed, the send error on its own hides why the batch died — and
/// those two failures are correlated, not independent: a dead upstream is
/// precisely the case where the NACK cannot be delivered either. So carry
/// both in one error.
///
/// The send error stays outermost: it is the transport failure, and its text
/// is what [`EngineError::is_connection_fatal`] inspects to decide whether the
/// relay loop exits for a supervisor rebuild. Embedding the body error's text
/// after it keeps the root cause visible without hiding the link failure.
fn nack_send_error(send_err: EngineError, body_err: Option<&EngineError>) -> EngineError {
    match body_err {
        Some(body) => EngineError::Backend(format!("{send_err} (NACK sent because: {body})")),
        None => send_err,
    }
}

// -------- per-hop sequence echo (token desync guard) --------

/// Encode the LEAD activation frame: the per-hop sequence number, plus the
/// absolute position when the sending stage is static (NPU).
///
/// Each stage stamps a monotonic seq on the hidden it sends downstream; the
/// downstream neighbor echoes it back on the token so a LATE orphaned token
/// (from a slow/recovering peer) can be detected and discarded instead of
/// silently read by the next request. Paired with `decode_wire_lead`.
///
/// The SHAPE is the discriminator: `[1,1,1]` = `[seq]` on the stateful path,
/// `[1,1,2]` = `[seq, position]` on the static path. Carrying the position in
/// this frame rather than a separate one is what makes the wire unambiguous —
/// a standalone seq frame and a standalone position frame were both I64
/// `[1,1,1]` with 8 bytes, i.e. byte-identical, so a static peer predating the
/// seq wire had its position silently bound as a sequence number and the
/// failure surfaced one frame later as a bogus complaint about the hidden
/// frame. It also drops one frame per token per hop, which matters because
/// `set_nodelay` is on: that was a third small TCP segment on every decode step.
fn encode_wire_lead(seq: u32, position: Option<i64>) -> WireTensor {
    let mut bytes = Vec::with_capacity(16);
    bytes.extend_from_slice(&(seq as i64).to_le_bytes());
    if let Some(p) = position {
        bytes.extend_from_slice(&p.to_le_bytes());
    }
    let lanes = if position.is_some() { 2 } else { 1 };
    WireTensor::new(WireDType::I64, [1, 1, lanes], bytes)
}

/// Decode + strictly validate the lead frame. Symmetric with
/// `encode_wire_lead`; the seq lane's i64 carries a u32, so the cast
/// round-trips (wrap-around values included).
///
/// `want_pos` is the RECEIVING stage's own staticness. The frame must carry
/// exactly the lanes this stage expects, so a stateful/static pipeline
/// mismatch, a desynced stream, or a peer predating the seq wire is a hard
/// error here instead of a silent mis-bind. The sign check on the position
/// lane matters for the same reason it did standalone: ring math casts to
/// usize and a negative value would wrap rather than error.
fn decode_wire_lead(t: &WireTensor, want_pos: bool) -> EngineResult<(u32, Option<i64>)> {
    let lanes: u32 = if want_pos { 2 } else { 1 };
    let want_len = lanes as usize * 8;
    if t.dtype != WireDType::I64 || t.shape != [1, 1, lanes] || t.data.len() != want_len {
        return Err(EngineError::Backend(format!(
            "expected an I64 [1,1,{lanes}] {want_len}-byte lead frame ([seq{}]), got \
             dtype={:?} shape={:?} len={} — likely a stateful/static pipeline mismatch, a \
             desynced activation stream, or a peer that predates the seq-tagged wire",
            if want_pos { ", position" } else { "" },
            t.dtype,
            t.shape,
            t.data.len()
        )));
    }
    let seq = i64::from_le_bytes(t.data[0..8].try_into().unwrap()) as u32;
    let position = if want_pos {
        let p = i64::from_le_bytes(t.data[8..16].try_into().unwrap());
        if p < 0 {
            return Err(EngineError::Backend(format!(
                "negative wire position {p} — corrupted or desynced activation stream"
            )));
        }
        Some(p)
    } else {
        None
    };
    Ok((seq, position))
}

/// Encode a token + the echoed per-hop seq as I32 `[1,1,2]` = `[token, seq]`
/// (8 bytes): the token is element 0, the seq element 1 — i.e. the seq occupies
/// bytes 4..8, the HIGH half if the payload is read as one little-endian i64.
/// `decode_token_with_seq` reverses it.
fn encode_token_with_seq(token: i32, seq: u32) -> WireTensor {
    let mut bytes = Vec::with_capacity(8);
    bytes.extend_from_slice(&token.to_le_bytes());
    bytes.extend_from_slice(&(seq as i32).to_le_bytes());
    WireTensor::new(WireDType::I32, [1, 1, 2], bytes)
}

/// Decode an I32 `[1,1,2]` token frame into `(token, echo_seq)`. The seq cast
/// round-trips the bit pattern (i32 -> u32), so wrap-around values survive.
///
/// Validation is STRICT — dtype, shape and length, matching `decode_wire_lead`
/// and `decode_wire_tokens` rather than checking length alone. A length-only
/// check accepted any 8-byte frame, and the packed path's reply is exactly
/// that: `encode_wire_tokens` for one row is I64 `[1,1,1]`, 8 bytes. It decoded
/// as `token` = the low word and `echo_seq` = 0, and since the first stamped
/// seq was also 0 the FIRST exchange of a non-packed head wired to a packed
/// neighbour matched and emitted a token from a structurally mismatched
/// pipeline; every later step then discarded every reply and stalled the full
/// deadline. A legacy 4-byte I32 `[1,1,1]` token from a pre-seq peer is caught
/// here too, with the remedy named.
fn decode_token_with_seq(t: &WireTensor) -> EngineResult<(i32, u32)> {
    if t.dtype != WireDType::I32 || t.shape != [1, 1, 2] || t.data.len() != 8 {
        return Err(EngineError::Backend(format!(
            "expected an I32 [1,1,2] 8-byte token frame ([token, seq]), got dtype={:?} \
             shape={:?} len={} — a 4-byte I32 [1,1,1] frame means the downstream runs a build \
             predating the seq-tagged token wire (upgrade both stages); an I64 frame means a \
             packed stage is wired to a non-packed one",
            t.dtype,
            t.shape,
            t.data.len()
        )));
    }
    let token = i32::from_le_bytes([t.data[0], t.data[1], t.data[2], t.data[3]]);
    let echo_seq = i32::from_le_bytes([t.data[4], t.data[5], t.data[6], t.data[7]]) as u32;
    Ok((token, echo_seq))
}

/// The token value a relay stage sends when its step FAILED after it had
/// already consumed the upstream's activation group.
///
/// A stage that consumed a group OWES its upstream a reply, so a failed step
/// must still answer — this is the answer that means "the batch is lost, the
/// link is not", the same contract the packed path states at
/// `step_relay_packed`. Real tokens are vocab indices produced by
/// `argmax_last_row`, which starts at `0usize` and only ever returns an index,
/// so a negative value can never be a legitimate token.
///
/// It rides the ORDINARY seq-tagged token frame rather than a distinctly-shaped
/// one, and that is load-bearing in two directions. The upstream's own token
/// wait is bounded by the same budget this stage's was, so by the time a
/// timeout-driven NACK is sent the upstream has usually already given up: the
/// NACK lands in the socket as a stale frame and is read by the NEXT request. A
/// shape-distinguished NACK carries no seq, so nothing could reject it and it
/// would abort the next, healthy generation. Carrying the seq means the
/// existing stale-discard loop throws it away for free. Second, a
/// distinctly-shaped NACK would collide with the two foreign 8-byte frames
/// `decode_token_with_seq` exists to reject — a legacy `[1,1,1]` token and a
/// packed I64 reply.
const NACK_TOKEN: i32 = -1;

// -------- structured output on the stage wire --------
//
// The head (the stage with the tokenizer and the task) runs a structured-output
// task's grammar; the tail picks the token. On a MASKED step — the row that
// picks a grammar task's next token: the final prompt row, or a decode row —
// the head sends the step's token mask with the activation, and the tail
// applies it before its argmax. Every other step's frames are unchanged.
//
// Non-packed: the mask rides INSIDE the I64 lead frame, after the lanes it
// always carries: `[seq, (position,) W, mask lanes…]`, shape
// `[1, 1, L + 1 + ceil(W/2)]` (L = 1 stateful, 2 static). W is the number of
// u32 mask words (bit t of word t/32 = token t allowed; the high half of W's
// lane is a tag, see `mask_count_lane`), and each mask lane packs two words,
// low word first. A stage that predates this reads
// the lead and the hidden, then rejects the lead's shape: the stream stays
// aligned, and it never answers.
//
// Packed: the plan frame grows rows under its three, I64 `[1, 4 + R, S]`:
// a column-index row (per masked column, ascending, `col | L << 32` with L =
// ceil(W/2) lanes per column; -1 after the last), then the masked columns'
// L lanes each, one column after the other, zero-padded to R whole rows of
// S. A stage that predates it NACKs the batch before writing any slot's KV.
//
// The reply to a masked step carries an acknowledgement only stages with this
// support send: `[token, seq, MASK_ACK]` (I32 `[1,1,3]`, NACK token -1 when
// the step failed); packed, I64 `[1, 2, S]` (tokens, then MASK_ACK lanes) or
// the acknowledged NACK I64 `[1, 2, 0]`. A masked step answered without it — a
// plain NACK, an unacknowledged token, or silence — means some later stage
// can't mask: the head fails that task and latches (see `MaskLink`).
//
// Repeated masks: a non-packed masked step whose mask equals the last one
// sent on the link goes as the lead `[seq, (position,) W]` with `W` =
// `REPEAT` and no mask lanes; the receiver uses the last mask it decoded
// (`MaskSendCache` / `MaskRecvCache`). A receiver with no mask to repeat runs
// nothing and answers the acknowledged `[MASK_MISS_TOKEN, seq, MASK_ACK]`;
// middles pass that up unchanged and the head fails the task with
// `MASK_MISS_MESSAGE`, without latching. Packed plans always carry full masks.
//
// Mask-support probe (non-packed only): before a structured-output task's
// first masked step on a link with no evidence that every later stage masks,
// the head sends the lead `[seq, (0,) W]` with `W` = `MASK_PROBE` and no mask
// lanes, then a one-row F32 hidden of zeros. A stage that predates masks
// reads both frames and rejects the lead, as for any masked step, so it stays
// aligned and silent; the head stops waiting after `MASK_PROBE_TIMEOUT` and
// latches. A newer middle forwards its own probe and passes the answer up; the
// tail answers `[MASK_PROBE_OK_TOKEN, seq, MASK_ACK]` at once. No stage runs
// a layer or touches its KV, position, warm resume or mask caches for it.

/// The acknowledgement lane of a reply to a masked step.
const MASK_ACK: i32 = 0x4d41_534b;

/// High half of a masked lead's `W` lane, ORed with the lane count before it
/// (1 stateful, 2 static). It keeps a static lead from reading as a
/// stateful one (or the reverse): with a bare `W` the two layouts can agree
/// on the frame length by coincidence.
const MASK_LEAD_TAG: u32 = 0x4d53_4b00;

/// The `W` lane of a masked lead after `base` plain lanes: `W` in the low
/// half, `MASK_LEAD_TAG | base` in the high half.
fn mask_count_lane(base: usize, words: usize) -> i64 {
    (((MASK_LEAD_TAG | base as u32) as u64) << 32 | words as u64) as i64
}

/// The error a structured-output task gets when a later stage can't mask.
const MASK_UPGRADE_ERROR: &str = cascadia_grammar::STAGE_UPGRADE_MESSAGE;

/// How long a latched link refuses structured-output tasks before the next
/// one probes it again.
const MASK_REPROBE_AFTER: Duration = Duration::from_secs(600);

/// Appends `words` as i64 lanes, two u32 words per lane, low word first
/// (little-endian: exactly the words' own bytes, padded to a whole lane).
fn push_mask_lanes(bytes: &mut Vec<u8>, words: &[u32]) {
    for pair in words.chunks(2) {
        let lane = pair[0] as u64 | (pair.get(1).copied().unwrap_or(0) as u64) << 32;
        bytes.extend_from_slice(&lane.to_le_bytes());
    }
}

/// The first `words` u32 words of i64 mask lanes.
fn read_mask_words(lanes: &[u8], words: usize) -> Vec<u32> {
    lanes
        .chunks_exact(4)
        .take(words)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The token mask of a grammar task's next pick, as u32 words over `width`
/// tokens (the tokenizer vocab). `Err` on a grammar dead end: the head fails
/// the task rather than send a mask that allows nothing.
fn grammar_mask_words(mask: &mut GrammarMask, width: usize) -> EngineResult<Vec<u32>> {
    crate::structured::mask_words_over(mask, width)
}

/// Greedy pick among the tokens a wire mask allows (indices past the mask are
/// disallowed), the lowest allowed one when every allowed logit is
/// `-inf`/NaN. `Err` when nothing in the row is allowed: never an unmasked
/// token.
fn wire_masked_argmax(row: &[f32], words: &[u32]) -> EngineResult<i32> {
    cascadia_grammar::argmax_allowed(row, words)
        .map(|t| t as i32)
        .ok_or_else(|| {
            EngineError::Backend(
                "structured output: the step's token mask allows nothing in the logits row".into(),
            )
        })
}

/// The tail's pick from the last row of its logits: masked on a masked step,
/// the plain argmax otherwise (today's path).
fn tail_pick(logits: &[f32], shape: &[usize], mask: Option<&[u32]>) -> EngineResult<i32> {
    match mask {
        None => argmax_logits(logits, shape),
        Some(words) => {
            let last = logits_row_count(logits, shape)?
                .checked_sub(1)
                .ok_or_else(|| EngineError::Backend("logits output has no rows".into()))?;
            wire_masked_argmax(logits_row(logits, shape, last)?, words)
        }
    }
}

/// The lead of a masked step: [`encode_wire_lead`]'s lanes, then `W` and the
/// mask lanes.
fn encode_wire_lead_masked(seq: u32, position: Option<i64>, words: &[u32]) -> WireTensor {
    let mut t = encode_wire_lead(seq, position);
    let base = t.data.len() / 8;
    t.data
        .extend_from_slice(&mask_count_lane(base, words.len()).to_le_bytes());
    push_mask_lanes(&mut t.data, words);
    t.shape[2] = (t.data.len() / 8) as u32;
    t
}

/// The lead of a masked step that repeats the link's last mask: today's
/// lanes, then the tagged `W` lane with `W` = [`REPEAT`] and no mask lanes.
fn encode_wire_lead_repeat(seq: u32, position: Option<i64>) -> WireTensor {
    let mut t = encode_wire_lead(seq, position);
    let base = t.data.len() / 8;
    t.data
        .extend_from_slice(&mask_count_lane(base, REPEAT as usize).to_le_bytes());
    t.shape[2] = (t.data.len() / 8) as u32;
    t
}

/// The lead of a mask-support probe: today's lanes, then the tagged `W` lane
/// with `W` = [`MASK_PROBE`] and no mask lanes (see the stage-wire notes
/// above `MASK_ACK`).
fn encode_wire_lead_probe(seq: u32, position: Option<i64>) -> WireTensor {
    let mut t = encode_wire_lead(seq, position);
    let base = t.data.len() / 8;
    t.data
        .extend_from_slice(&mask_count_lane(base, MASK_PROBE as usize).to_le_bytes());
    t.shape[2] = (t.data.len() / 8) as u32;
    t
}

/// The hidden of a mask-support probe: one F32 row of `width` zeros (at
/// least one), a frame any stage's hidden decoder accepts.
fn probe_hidden(width: usize) -> WireTensor {
    let width = width.max(1);
    WireTensor::new(WireDType::F32, [1, 1, width as u32], vec![0u8; width * 4])
}

/// Send a mask-support probe downstream: [`encode_wire_lead_probe`] then
/// [`probe_hidden`], in wire order and under one lock. The link's send cache
/// is not touched.
async fn send_probe_frames(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    seq: u32,
    position: Option<i64>,
    width: usize,
) -> Result<(), cascadia_transport::TransportError> {
    let lead = encode_wire_lead_probe(seq, position);
    let hid = probe_hidden(width);
    let mut guard = downstream.lock().await;
    guard.send(&lead).await?;
    guard.send(&hid).await?;
    Ok(())
}

/// What a lead beyond today's lanes carries: a mask (its words or the repeat
/// marker), or a mask-support probe.
#[derive(Debug)]
enum LeadMask {
    Wire(WireMask),
    Probe,
}

/// [`decode_wire_lead_masks`] for a receiver with no mask to repeat.
#[cfg(test)]
fn decode_wire_lead_any(
    t: &WireTensor,
    want_pos: bool,
) -> EngineResult<(u32, Option<i64>, Option<Vec<u32>>)> {
    let (seq, pos, lead) = decode_wire_lead_masks(t, want_pos)?;
    let wire = match lead {
        Some(LeadMask::Probe) => {
            return Err(EngineError::Backend("a mask-support probe lead".into()))
        }
        Some(LeadMask::Wire(w)) => Some(w),
        None => None,
    };
    let mask = wire
        .map(|w| MaskRecvCache::default().resolve(w))
        .transpose()
        .map_err(|miss| EngineError::Backend(miss.to_string()))?;
    Ok((seq, pos, mask))
}

/// Decode a lead that may carry a mask: `(seq, position, mask)`. A lead with
/// exactly the lanes this stage expects is [`decode_wire_lead`]'s; one with
/// more must carry a consistent `W` and either its mask lanes or, with `W` =
/// [`MASK_PROBE`] or [`REPEAT`], none.
fn decode_wire_lead_masks(
    t: &WireTensor,
    want_pos: bool,
) -> EngineResult<(u32, Option<i64>, Option<LeadMask>)> {
    let base = if want_pos { 2usize } else { 1 };
    let lanes = t.shape[2] as usize;
    if t.dtype != WireDType::I64 || t.shape[..2] != [1, 1] || lanes <= base {
        let (seq, pos) = decode_wire_lead(t, want_pos)?;
        return Ok((seq, pos, None));
    }
    let lane = |i: usize| -> Option<i64> {
        t.data
            .get(i * 8..i * 8 + 8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
    };
    let count = lane(base).unwrap_or(0) as u64;
    if (count >> 32) as u32 != MASK_LEAD_TAG | base as u32 {
        // Not a masked lead: today's decoder names the mismatch.
        let (seq, pos) = decode_wire_lead(t, want_pos)?;
        return Ok((seq, pos, None));
    }
    let words = (count & 0xffff_ffff) as usize;
    // The probe, then the marker, are checked first: their `W` is no word
    // count.
    let probe = words == MASK_PROBE as usize;
    let repeat = words == REPEAT as usize;
    let consistent = t.data.len() == lanes * 8
        && if probe || repeat {
            lanes == base + 1
        } else {
            words > 0 && lanes == base + 1 + words.div_ceil(2)
        };
    if !consistent {
        return Err(EngineError::Backend(format!(
            "malformed structured-output lead frame: shape={:?} len={} mask words={words} \
             (expected [1,1,{base}+1+ceil(W/2)] with a tagged W lane) — a stateful/static \
             pipeline mismatch or a desynced activation stream",
            t.shape,
            t.data.len()
        )));
    }
    let plain = WireTensor::new(
        WireDType::I64,
        [1, 1, base as u32],
        t.data[..base * 8].to_vec(),
    );
    let (seq, pos) = decode_wire_lead(&plain, want_pos)?;
    if probe {
        return Ok((seq, pos, Some(LeadMask::Probe)));
    }
    if repeat {
        return Ok((seq, pos, Some(LeadMask::Wire(WireMask::Repeat))));
    }
    let mask = read_mask_words(&t.data[(base + 1) * 8..], words);
    Ok((seq, pos, Some(LeadMask::Wire(WireMask::Full(mask)))))
}

/// One decoded upstream activation: the seq to echo, the static position,
/// the hidden rows and their shape, and on a masked step its mask — or
/// [`MaskMiss`] for a repeat marker this link has no mask for. `probe`: a
/// mask-support probe, which carries no mask and runs nothing.
#[derive(Debug)]
struct UpstreamStep {
    seq: u32,
    position: Option<i64>,
    hidden: Vec<f32>,
    shape: [usize; 3],
    mask: Option<Result<Vec<u32>, MaskMiss>>,
    probe: bool,
}

/// Decode an upstream `[lead] [hidden]` pair against the link's receive
/// cache. A repeat marker resolves to the last mask decoded on the link; the
/// mask is committed only once the hidden decoded too. Any decode error
/// clears the cache, so a marker after it misses instead of applying a mask
/// the sender didn't mean. A probe leaves the cache as it was.
fn decode_upstream_step(
    lead: &WireTensor,
    hidden: &WireTensor,
    want_pos: bool,
    cache: &mut MaskRecvCache,
) -> EngineResult<UpstreamStep> {
    let decoded = decode_wire_lead_masks(lead, want_pos).and_then(|(seq, position, wire)| {
        let floats = decode_hidden_floats(hidden)?;
        Ok((seq, position, wire, floats))
    });
    let (seq, position, lead, floats) = decoded.inspect_err(|_| cache.clear())?;
    let (wire, probe) = match lead {
        Some(LeadMask::Probe) => (None, true),
        Some(LeadMask::Wire(w)) => (Some(w), false),
        None => (None, false),
    };
    let mask = wire.map(|w| cache.resolve(w));
    if let Some(Ok(words)) = &mask {
        cache.commit(words);
    }
    Ok(UpstreamStep {
        seq,
        position,
        hidden: floats,
        shape: [
            hidden.shape[0] as usize,
            hidden.shape[1] as usize,
            hidden.shape[2] as usize,
        ],
        mask,
        probe,
    })
}

/// The hidden rows of an upstream activation frame (F32 or F16).
fn decode_hidden_floats(tensor: &WireTensor) -> EngineResult<Vec<f32>> {
    match tensor.dtype {
        WireDType::F32 => Ok(tensor
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        WireDType::F16 => Ok(f16_bytes_to_f32(&tensor.data)),
        other => Err(EngineError::Backend(format!(
            "unexpected upstream dtype {other:?}"
        ))),
    }
}

/// A token reply: [`encode_token_with_seq`]'s `[token, seq]`, or on a masked
/// step the acknowledged `[token, seq, MASK_ACK]` (I32 `[1,1,3]`).
fn encode_token_reply(token: i32, seq: u32, acked: bool) -> WireTensor {
    let mut t = encode_token_with_seq(token, seq);
    if acked {
        t.data.extend_from_slice(&MASK_ACK.to_le_bytes());
        t.shape = [1, 1, 3];
    }
    t
}

/// Decode either token reply into `(token, echo_seq, acked)`. The seq sits in
/// the same lane in both shapes, so the caller checks it first and a late
/// acknowledged reply goes down the same stale-discard path as any other.
fn decode_token_reply(t: &WireTensor) -> EngineResult<(i32, u32, bool)> {
    if t.dtype == WireDType::I32 && t.shape == [1, 1, 3] && t.data.len() == 12 {
        let lane = |i: usize| i32::from_le_bytes(t.data[i * 4..i * 4 + 4].try_into().unwrap());
        if lane(2) != MASK_ACK {
            return Err(EngineError::Backend(format!(
                "token reply [1,1,3] carries {:#x} where the structured-output acknowledgement \
                 belongs — a desynced or foreign frame",
                lane(2)
            )));
        }
        return Ok((lane(0), lane(1) as u32, true));
    }
    let (token, seq) = decode_token_with_seq(t)?;
    Ok((token, seq, false))
}

/// The reply a relay stage sends upstream for one step: its token, or
/// [`NACK_TOKEN`] when the step failed, acknowledged only when `acked`.
fn relay_reply_frame(step: &EngineResult<i32>, seq: u32, acked: bool) -> WireTensor {
    let token = match step {
        Ok(t) => *t,
        Err(_) => NACK_TOKEN,
    };
    encode_token_reply(token, seq, acked)
}

/// What a relay stage answers after its downstream's reply to a masked step:
/// the outcome to pass up, and whether to acknowledge it. An acknowledged
/// downstream reply (token or NACK) is acknowledged; a plain NACK or an
/// unacknowledged token goes up as a plain NACK, so the head learns that
/// some stage below can't mask. Silence or a dead or desynced link below is
/// acknowledged only when `below_proven` (the chain below has acknowledged a
/// mask on this link, [`MaskLink::acked`]): a stall or a drop, which the head
/// fails without latching, as it would its own; otherwise it goes up plain,
/// since an older stage below is silent too. A middle's failure before the
/// downstream exchange ran is [`own_failure_answer`]'s.
fn masked_relay_answer<T>(
    downstream: Result<T, TokenWaitFailure>,
    below_proven: bool,
) -> (EngineResult<T>, bool) {
    match downstream {
        Ok(t) => (Ok(t), true),
        // An acknowledged NACK: the stage below is new and refused the step itself.
        Err(TokenWaitFailure::AckedNack(e)) => (Err(e), true),
        // A stage below lost its mask state: acknowledged (see
        // [`relay_token_answer`], which passes it up as the mask-miss token).
        Err(TokenWaitFailure::MaskMiss(e)) => (Err(e), true),
        Err(TokenWaitFailure::TimedOut(e) | TokenWaitFailure::Other(e)) if below_proven => {
            warn!(error = %e, "structured output: the chain below acknowledged masks, then \
                  failed a masked step; answering an acknowledged NACK");
            (Err(e), true)
        }
        // Anything else from below — no acknowledgement, or silence or a dead
        // or desynced link below a chain that never acknowledged a mask —
        // proves nothing about the stages below, so it goes up unacknowledged.
        Err(
            TokenWaitFailure::NoAck(e) | TokenWaitFailure::TimedOut(e) | TokenWaitFailure::Other(e),
        ) => (Err(e), false),
    }
}

/// Whether a downstream reply to a masked step or probe proves the stages
/// below mask: an acknowledged token or NACK. (A mask miss proves nothing
/// for the link, as at the head.)
fn proves_masking<T>(reply: &Result<T, TokenWaitFailure>) -> bool {
    matches!(reply, Ok(_) | Err(TokenWaitFailure::AckedNack(_)))
}

/// A relay stage's answer when the step failed on this stage, before any
/// downstream exchange. `vouch` is whether this stage can say the chain below
/// masks without this step's exchange: the tail always can (it applies the
/// mask itself); a middle only once its downstream has acknowledged a masked
/// step, otherwise its own transient failure would read as an older stage
/// below. The acknowledgement flag is unused on a plain step.
fn own_failure_answer<T>(e: EngineError, vouch: bool) -> (EngineResult<T>, bool) {
    (Err(e), vouch)
}

/// A relay stage's answer from its downstream's reply: a plain step passes the
/// outcome up as today (the acknowledgement flag is unused); a masked step
/// goes through [`masked_relay_answer`].
fn relay_downstream_answer<T>(
    reply: Result<T, TokenWaitFailure>,
    masked: bool,
    below_proven: bool,
) -> (EngineResult<T>, bool) {
    if masked {
        masked_relay_answer(reply, below_proven)
    } else {
        (reply.map_err(TokenWaitFailure::into_error), true)
    }
}

/// [`relay_downstream_answer`] for a non-packed step: a mask miss below goes
/// up as the acknowledged mask-miss token, unchanged, so the head can tell it
/// from a failed step (which goes up as [`NACK_TOKEN`]).
fn relay_token_answer(
    reply: Result<i32, TokenWaitFailure>,
    masked: bool,
    below_proven: bool,
) -> (EngineResult<i32>, bool) {
    match reply {
        Err(TokenWaitFailure::MaskMiss(_)) if masked => (Ok(MASK_MISS_TOKEN), true),
        reply => relay_downstream_answer(reply, masked, below_proven),
    }
}

/// What a non-packed relay step needs from its stage. The step's logic over
/// it ([`relay_last_step`], [`relay_middle_step`]) is the same code for the
/// engine and for its loopback tests.
trait RelayStage {
    /// The tail: run this stage's layers on the upstream's rows and pick the
    /// token, under `mask` on a masked step.
    fn run_last(
        &mut self,
        hidden: Vec<f32>,
        shape: [usize; 3],
        pos: Option<i64>,
        mask: Option<&[u32]>,
    ) -> EngineResult<i32>;
    /// A middle: run this stage's layers and send the rows downstream with
    /// `mask`. `Ok(prefill)`: the reply gets the prefill budget. `Err`: this
    /// stage failed before its downstream exchange.
    fn run_and_forward(
        &mut self,
        hidden: Vec<f32>,
        shape: [usize; 3],
        pos: Option<i64>,
        mask: Option<&[u32]>,
    ) -> EngineResult<bool>;
    /// A middle: the downstream's reply to the step just forwarded.
    fn wait_downstream(&mut self, prefill: bool, masked: bool) -> Result<i32, TokenWaitFailure>;
    /// Answer the upstream for the consumed step (`masked`: it carried a
    /// mask; `vouch`: see [`masked_relay_answer`]). The step's error, if any,
    /// comes back after the answer is sent.
    fn reply_upstream(
        &mut self,
        step: EngineResult<i32>,
        masked: bool,
        vouch: bool,
    ) -> EngineResult<()>;
    /// The chain below this stage has acknowledged a masked step.
    fn link_acked(&self) -> bool;
    /// A middle: the chain below just acknowledged a masked step or probe
    /// (see [`proves_masking`]); [`Self::link_acked`] from now on.
    fn note_acked_below(&mut self);
    /// A middle: whether a stalled masked step's reply from below is still
    /// owed ([`MaskLink::reply_owed`]), after reading, without waiting, any
    /// reply already in the socket.
    fn still_answering_below(&mut self) -> bool;
    /// Drop a warm resume armed for a step that won't run.
    fn drop_warm_resume(&mut self);
    /// A middle: send its own mask-support probe downstream (a fresh seq,
    /// nothing run). `Err`: the send failed.
    fn forward_probe(&mut self) -> EngineResult<()>;
    /// A middle: the downstream's answer to the probe just forwarded, on the
    /// probe's short budget.
    fn wait_probe(&mut self) -> Result<i32, TokenWaitFailure>;
}

/// A relay stage's step once its upstream pair is read and decoded: a
/// mask-support probe ([`relay_probe_step`]), else the tail's or a middle's
/// step.
fn relay_upstream_step<S: RelayStage>(
    stage: &mut S,
    step: UpstreamStep,
    tail: bool,
) -> EngineResult<()> {
    if step.probe {
        return relay_probe_step(stage, tail);
    }
    if tail {
        relay_last_step(stage, step.hidden, step.shape, step.position, step.mask)
    } else {
        relay_middle_step(stage, step.hidden, step.shape, step.position, step.mask)
    }
}

/// Answer a mask-support probe. The tail answers [`MASK_PROBE_OK_TOKEN`],
/// acknowledged, at once; a middle forwards its own probe and passes the
/// answer up (`-3` acknowledged when the stage below acknowledged it, else a
/// plain NACK, as for a masked step). Nothing runs and no state changes: no
/// layer, KV, position, warm resume or mask cache.
fn relay_probe_step<S: RelayStage>(stage: &mut S, tail: bool) -> EngineResult<()> {
    if tail {
        return stage.reply_upstream(Ok(MASK_PROBE_OK_TOKEN), true, true);
    }
    let (step, vouch) = match stage.forward_probe() {
        Err(e) => own_failure_answer(e, stage.link_acked()),
        Ok(()) => {
            let reply = stage.wait_probe();
            if proves_masking(&reply) {
                stage.note_acked_below();
            }
            masked_relay_answer(reply, stage.link_acked())
        }
    };
    stage.reply_upstream(step, true, vouch)
}

/// The tail's step once its upstream pair is read and decoded.
fn relay_last_step<S: RelayStage>(
    stage: &mut S,
    hidden: Vec<f32>,
    shape: [usize; 3],
    pos: Option<i64>,
    mask: Option<Result<Vec<u32>, MaskMiss>>,
) -> EngineResult<()> {
    let mask = match mask {
        Some(Err(MaskMiss)) => return answer_mask_miss(stage, true),
        Some(Ok(words)) => Some(words),
        None => None,
    };
    let step = stage.run_last(hidden, shape, pos, mask.as_deref());
    // A masked step is always acknowledged by the tail: the mask was
    // applied, or the step failed here.
    stage.reply_upstream(step, mask.is_some(), true)
}

/// A middle's step once its upstream pair is read and decoded: run and
/// forward with the mask, then pass the downstream's answer up (a mask miss
/// below goes up unchanged, see [`relay_token_answer`]). A failure before the
/// downstream exchange is [`own_failure_answer`]'s.
fn relay_middle_step<S: RelayStage>(
    stage: &mut S,
    hidden: Vec<f32>,
    shape: [usize; 3],
    pos: Option<i64>,
    mask: Option<Result<Vec<u32>, MaskMiss>>,
) -> EngineResult<()> {
    let mask = match mask {
        Some(Err(MaskMiss)) => return answer_mask_miss(stage, false),
        Some(Ok(words)) => Some(words),
        None => None,
    };
    let masked = mask.is_some();
    // The stage below stalled on an earlier masked step whose reply is still
    // owed: refuse this one at once, acknowledged (the chain masks), with
    // nothing run or forwarded, as for this stage's own failure.
    if masked && stage.still_answering_below() {
        warn!(
            "structured output: the stage below still owes an earlier masked step's reply; \
              refusing this one"
        );
        stage.drop_warm_resume();
        let (step, vouch) = own_failure_answer(
            EngineError::Backend(STAGE_STILL_ANSWERING_MESSAGE.into()),
            true,
        );
        return stage.reply_upstream(step, masked, vouch);
    }
    let (step, vouch) = match stage.run_and_forward(hidden, shape, pos, mask.as_deref()) {
        Err(e) => own_failure_answer(e, stage.link_acked()),
        Ok(prefill) => {
            let reply = stage.wait_downstream(prefill, masked);
            if masked && proves_masking(&reply) {
                stage.note_acked_below();
            }
            relay_token_answer(reply, masked, stage.link_acked())
        }
    };
    stage.reply_upstream(step, masked, vouch)
}

/// Answer a repeat marker this stage has no mask for: the mask-miss token,
/// with no layer run and nothing forwarded; a warm resume armed for the step
/// is dropped, so the next prefill starts cold. Acknowledged by the tail
/// (it applies masks itself), by a middle only once its chain below has
/// acknowledged a masked step, as for its own failures.
fn answer_mask_miss<S: RelayStage>(stage: &mut S, tail: bool) -> EngineResult<()> {
    warn!("structured output: a repeat token mask arrived with no mask to repeat; answering a mask miss");
    stage.drop_warm_resume();
    let vouch = tail || stage.link_acked();
    stage.reply_upstream(Ok(MASK_MISS_TOKEN), true, vouch)
}

/// The frames a relay stage sends upstream for one step: the reply
/// ([`relay_reply_frame`], acknowledged on a masked step it vouches for),
/// preceded — on a middle that once answered a masked step unacknowledged and
/// has since seen an acknowledged reply from below — by an acknowledged NACK
/// for that old step's seq. The upstream discards that one as stale, which
/// clears its latch (see [`MaskLink::on_acked`]).
fn upstream_reply_frames(
    link: &mut MaskLink,
    step: &EngineResult<i32>,
    seq: u32,
    masked: bool,
    vouch: bool,
) -> Vec<WireTensor> {
    let mut frames = Vec::with_capacity(2);
    if let Some(old) = link.take_late_ack_evidence() {
        frames.push(encode_token_reply(NACK_TOKEN, old, true));
    }
    let acked = masked && vouch;
    if masked && !acked {
        link.owe_late_ack(seq);
    }
    frames.push(relay_reply_frame(step, seq, acked));
    frames
}

/// Per plan row: the token mask of that row's pick, `None` for an unmasked
/// row (a plain slot, an idle row, a prefill row before the last).
type PlanMasks = Vec<Option<Vec<u32>>>;

/// A decoded packed plan: per row `(slot, position, shared prefix)`, `None`
/// for an idle row.
type PlanRows = Vec<Option<(usize, i64, usize)>>;

/// A packed step's plan frame: today's [`encode_wire_plan`] when no row is
/// masked, else with a column-index row and the masked columns' mask lanes
/// under its three rows (see the stage-wire notes above `MASK_ACK`).
fn encode_packed_plan(
    rows: &[Option<(usize, i64, usize)>],
    masks: Option<&[Option<Vec<u32>>]>,
) -> WireTensor {
    let Some(masks) = masks else {
        return encode_wire_plan(rows);
    };
    let s = rows.len();
    let masked: Vec<(usize, &Vec<u32>)> = masks
        .iter()
        .enumerate()
        .take(s)
        .filter_map(|(col, m)| m.as_ref().map(|w| (col, w)))
        .collect();
    let words = masked.iter().map(|(_, w)| w.len()).max().unwrap_or(0);
    let lanes = words.div_ceil(2).max(1);
    let mut t = encode_wire_plan(rows);
    // Column-index row: one entry per masked column, the lane count in the
    // high half; -1 after the last.
    for i in 0..s {
        let entry = masked
            .get(i)
            .map_or(-1i64, |&(col, _)| ((lanes as i64) << 32) | col as i64);
        t.data.extend_from_slice(&entry.to_le_bytes());
    }
    // The masked columns' lanes, one column after the other, zero-padded to
    // whole rows of S.
    let flat = masked.len() * lanes;
    let rows_needed = flat.div_ceil(s);
    for (_, w) in &masked {
        let mut padded = (*w).clone();
        padded.resize(2 * lanes, 0);
        push_mask_lanes(&mut t.data, &padded);
    }
    t.data
        .resize(t.data.len() + (rows_needed * s - flat) * 8, 0);
    t.shape[1] = (4 + rows_needed) as u32;
    t
}

/// Decode a plan frame that may carry masks: today's frame decodes through
/// [`decode_wire_plan`] (no masks); a taller one must carry a well-formed
/// column-index row (masked columns ascending, one lane count) and exactly
/// the rows its lanes fill, zero-padded.
fn decode_packed_plan(t: &WireTensor, slots: usize) -> EngineResult<(PlanRows, Option<PlanMasks>)> {
    if t.dtype != WireDType::I64 || t.shape[0] != 1 || t.shape[1] <= 3 {
        return decode_wire_plan(t, slots).map(|rows| (rows, None));
    }
    let bad = |why: &str| {
        EngineError::Backend(format!(
            "structured-output packed plan frame (shape {:?}): {why}",
            t.shape
        ))
    };
    let s = t.shape[2] as usize;
    let height = t.shape[1] as usize;
    if s == 0 || height < 4 || t.data.len() != height * s * 8 {
        return Err(bad("payload does not match the shape"));
    }
    let lane = |i: usize| -> i64 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&t.data[i * 8..i * 8 + 8]);
        i64::from_le_bytes(b)
    };
    let plain = WireTensor::new(
        WireDType::I64,
        [1, 3, s as u32],
        t.data[..3 * s * 8].to_vec(),
    );
    let rows = decode_wire_plan(&plain, slots)?;
    let index: Vec<i64> = (0..s).map(|i| lane(3 * s + i)).collect();
    let m = index.iter().take_while(|&&e| e >= 0).count();
    if m == 0 || index[m..].iter().any(|&e| e != -1) {
        return Err(bad("the column-index row lists no masked column"));
    }
    let lanes = (index[0] >> 32) as usize;
    let mut cols = Vec::with_capacity(m);
    for &e in &index[..m] {
        let col = (e & 0xffff_ffff) as usize;
        if (e >> 32) as usize != lanes || lanes == 0 {
            return Err(bad("the column-index row's lane counts disagree"));
        }
        if col >= s || cols.last().is_some_and(|&last| col <= last) {
            return Err(bad(
                "the column-index row's columns are out of order or range",
            ));
        }
        cols.push(col);
    }
    let flat = m * lanes;
    if height - 4 != flat.div_ceil(s) {
        return Err(bad("the mask rows don't match the lane count"));
    }
    let base = 4 * s;
    if (base + flat..height * s).any(|i| lane(i) != 0) {
        return Err(bad("non-zero padding after the mask lanes"));
    }
    let mut masks: PlanMasks = vec![None; s];
    for (j, &col) in cols.iter().enumerate() {
        let at = (base + j * lanes) * 8;
        masks[col] = Some(read_mask_words(&t.data[at..at + lanes * 8], 2 * lanes));
    }
    Ok((rows, Some(masks)))
}

/// Whether a plan frame carries masks (decides the reply's acknowledgement,
/// even when the frame then fails to decode).
fn plan_frame_is_masked(t: &WireTensor) -> bool {
    t.dtype == WireDType::I64 && t.shape[0] == 1 && t.shape[1] > 3
}

/// The tail's reply to a masked packed step: I64 `[1, 2, S]`, the tokens in
/// row 0 and [`MASK_ACK`] in every lane of row 1.
fn encode_wire_tokens_acked(tokens: &[i32]) -> WireTensor {
    let mut t = encode_wire_tokens(tokens);
    for _ in tokens {
        t.data.extend_from_slice(&(MASK_ACK as i64).to_le_bytes());
    }
    t.shape[1] = 2;
    t
}

/// The acknowledged NACK of a masked packed step: I64 `[1, 2, 0]`. Empty, so
/// [`is_packed_nack`] still reads it as a NACK; the row count carries the
/// acknowledgement.
fn packed_acked_nack_frame() -> WireTensor {
    WireTensor::new(WireDType::I64, [1, 2, 0], Vec::new())
}

/// The reply a packed stage sends upstream: the tokens or a NACK,
/// acknowledged when `acked`.
fn packed_reply_frame(step: &EngineResult<Vec<i32>>, acked: bool) -> WireTensor {
    match (step, acked) {
        (Ok(tokens), false) => encode_wire_tokens(tokens),
        (Ok(tokens), true) => encode_wire_tokens_acked(tokens),
        (Err(_), false) => packed_nack_frame(),
        (Err(_), true) => packed_acked_nack_frame(),
    }
}

/// Classify a packed downstream reply like a token wait: the tokens, or why
/// the step failed. `masked`: the plan carried masks, so only an acknowledged
/// reply answers it.
fn packed_reply_outcome(reply: &WireTensor, masked: bool) -> Result<Vec<i32>, TokenWaitFailure> {
    let acked = reply.dtype == WireDType::I64 && reply.shape[0] == 1 && reply.shape[1] == 2;
    if masked && !acked {
        let what = if is_packed_nack(reply) {
            "NACK"
        } else {
            "token frame"
        };
        return Err(TokenWaitFailure::NoAck(EngineError::Backend(format!(
            "the downstream answered a masked packed step with a {what} without the \
             structured-output acknowledgement"
        ))));
    }
    if !masked && acked {
        return Err(TokenWaitFailure::Other(EngineError::Backend(
            "the downstream acknowledged a packed step that carried no token mask — a desynced \
             activation stream"
                .into(),
        )));
    }
    // An EMPTY token frame is the downstream's NACK (see `step_relay_packed`):
    // its step failed AFTER it consumed our pair, so the batch is lost but the
    // link is still frame-aligned. `BatchAborted`, not `Backend`: this error
    // travels up a middle rank's relay loop, which must back off and keep
    // driving rather than exit for a supervisor rebuild.
    if is_packed_nack(reply) {
        let why = PACKED_NACK_WHY;
        // A masked plan's NACK is acknowledged: a retryable decline.
        return Err(if masked {
            TokenWaitFailure::AckedNack(EngineError::BatchAborted(format!(
                "{STAGE_STEP_FAILED_MESSAGE} ({why})"
            )))
        } else {
            TokenWaitFailure::Other(EngineError::BatchAborted(why.into()))
        });
    }
    if !masked {
        return decode_wire_tokens(reply).map_err(TokenWaitFailure::Other);
    }
    let s = reply.shape[2] as usize;
    let lanes: Vec<i64> = reply
        .data
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if lanes.len() != 2 * s || lanes[s..].iter().any(|&a| a != MASK_ACK as i64) {
        return Err(TokenWaitFailure::Other(EngineError::Backend(format!(
            "malformed acknowledged packed token frame: shape={:?} len={}",
            reply.shape,
            reply.data.len()
        ))));
    }
    Ok(lanes[..s].iter().map(|&t| t as i32).collect())
}

/// The tail's per-row picks of a packed step: masked where the plan carries
/// a mask, the plain argmax elsewhere, 0 for idle rows (never read).
fn pick_plan_rows(
    logits: &[f32],
    shape: &[usize],
    rows: &[Option<(usize, i64, usize)>],
    masks: Option<&[Option<Vec<u32>>]>,
) -> EngineResult<Vec<i32>> {
    let mut tokens = Vec::with_capacity(rows.len());
    for (r, row) in rows.iter().enumerate() {
        let mask = masks.and_then(|m| m.get(r)).and_then(Option::as_deref);
        tokens.push(match (row, mask) {
            (None, _) => 0,
            (Some(_), Some(words)) => wire_masked_argmax(logits_row(logits, shape, r)?, words)?,
            (Some(_), None) => argmax_logits_row(logits, shape, r)?,
        });
    }
    Ok(tokens)
}

/// Whether this head's downstream link can carry structured-output tasks.
///
/// Latched after a masked step that came back without an acknowledgement (or
/// not at all): structured-output tasks then fail at once with
/// [`MASK_UPGRADE_ERROR`] instead of each stalling a full token deadline. A
/// re-attach that replaces the downstream forgets it with the rest of what
/// the old peer taught ([`MaskLink::forget_peer_below`]); an acknowledged reply —
/// even a late one discarded as stale, i.e. a slow but capable tail — clears
/// it, and after [`MASK_REPROBE_AFTER`] (or [`MASK_PROBE_REPROBE_AFTER`] for
/// a latch set by an unanswered mask-support probe) the next
/// structured-output task probes the link again.
#[derive(Debug, Default)]
struct MaskLink {
    /// A masked step or a mask-support probe on this link has been
    /// acknowledged since the last failure. Until then, a structured-output
    /// task probes the link first and skips the warm-resume path.
    acked: bool,
    /// When the link last failed a masked step or a probe.
    latched_at: Option<std::time::Instant>,
    /// How long the latch set at `latched_at` refuses structured-output tasks.
    reprobe_after: Duration,
    /// Middles: the upstream seq of the last masked step this stage answered
    /// unacknowledged. Once a stage below acknowledges anything after it, the
    /// upstream is told (see [`upstream_reply_frames`]).
    owed_late_ack: Option<u32>,
    /// An acknowledged reply from below arrived since `owed_late_ack` was set.
    acked_since_owed: bool,
    /// A masked step on this link timed out after the chain below had
    /// acknowledged a mask (a stall): its reply is still owed. Until any
    /// reply is read from the link (replies come in order, so the owed one
    /// has come or never will), structured-output tasks are refused at once
    /// with [`STAGE_STILL_ANSWERING_MESSAGE`] instead of each waiting out a
    /// hung stage's masked budget; a middle answers them with an
    /// acknowledged NACK and sends nothing down. Nothing is latched.
    reply_owed: bool,
    /// The last mask sent downstream on this link, so a repeat goes as the
    /// short marker. Cleared on every failed step, an ABORT and a latch.
    send: MaskSendCache,
}

impl MaskLink {
    /// Middles: this stage just answered the masked step `seq` without an
    /// acknowledgement.
    fn owe_late_ack(&mut self, seq: u32) {
        self.owed_late_ack = Some(seq);
        self.acked_since_owed = false;
    }

    /// The old seq to acknowledge upstream, once a stage below has proved it
    /// masks after this stage answered a masked step unacknowledged.
    fn take_late_ack_evidence(&mut self) -> Option<u32> {
        if !self.acked_since_owed {
            return None;
        }
        self.acked_since_owed = false;
        self.owed_late_ack.take()
    }

    /// The error a structured-output task gets now: while a stalled step's
    /// reply is owed, or while latched.
    fn refusal(&self, now: std::time::Instant) -> Option<EngineError> {
        if self.reply_owed {
            return Some(EngineError::Backend(STAGE_STILL_ANSWERING_MESSAGE.into()));
        }
        self.latched_at
            .filter(|at| now.saturating_duration_since(*at) < self.reprobe_after)
            .map(|_| EngineError::Backend(MASK_UPGRADE_ERROR.into()))
    }

    /// An acknowledged reply arrived: the chain masks.
    fn on_acked(&mut self) {
        if self.latched_at.take().is_some() {
            info!("structured output: a later stage acknowledged a masked step; link unlatched");
        }
        self.acked = true;
        self.acked_since_owed = true;
    }

    /// A masked step got no acknowledged reply. Latches the link and returns
    /// the task's error, which names the upgrade and the cause.
    fn on_unacked(&mut self, now: std::time::Instant, cause: &EngineError) -> EngineError {
        if self.latched_at.is_none() {
            warn!(cause = %cause, "structured output: a masked step got no acknowledged reply; \
                  refusing structured-output tasks on this pipeline (likely a later stage on \
                  an older build)");
        }
        self.latch(now, MASK_REPROBE_AFTER);
        EngineError::Backend(format!(
            "{MASK_UPGRADE_ERROR} (a masked step got no acknowledged reply: {cause})"
        ))
    }

    /// A mask-support probe got no acknowledged answer in time. Latches like
    /// [`Self::on_unacked`], for [`MASK_PROBE_REPROBE_AFTER`]: an acknowledged
    /// late answer clears it sooner. The error says a stage still loading its
    /// model is as silent (a middle relays its silence below as an
    /// unacknowledged answer).
    fn on_probe_unanswered(&mut self, now: std::time::Instant, cause: &EngineError) -> EngineError {
        if self.latched_at.is_none() {
            warn!(cause = %cause, "structured output: the mask-support probe got no acknowledged \
                  answer; refusing structured-output tasks on this pipeline (likely a later \
                  stage on an older build)");
        }
        self.latch(now, MASK_PROBE_REPROBE_AFTER);
        EngineError::Backend(format!(
            "{MASK_UPGRADE_ERROR} (the mask-support probe got no acknowledged answer: {cause}; \
             {})",
            cascadia_grammar::STAGE_LOADING_NOTE
        ))
    }

    /// The downstream stream was replaced (a re-attach): forget everything
    /// learned from the old peer below. Only the late ack owed upstream stays.
    fn forget_peer_below(&mut self) {
        *self = MaskLink {
            owed_late_ack: self.owed_late_ack.take(),
            ..MaskLink::default()
        };
    }

    fn latch(&mut self, now: std::time::Instant, reprobe_after: Duration) {
        self.acked = false;
        self.latched_at = Some(now);
        self.reprobe_after = reprobe_after;
        self.send.clear();
    }

    /// The head's verdict on its downstream's answer to a mask-support probe:
    /// an acknowledged answer is the evidence that every later stage masks;
    /// silence or an unacknowledged answer latches; anything else (a dead or
    /// desynced link) fails the task without latching.
    fn probe_verdict(
        &mut self,
        now: std::time::Instant,
        reply: Result<i32, TokenWaitFailure>,
    ) -> EngineResult<()> {
        match reply {
            Ok(_) => {
                self.on_acked();
                Ok(())
            }
            Err(TokenWaitFailure::NoAck(e) | TokenWaitFailure::TimedOut(e)) => {
                Err(self.on_probe_unanswered(now, &e))
            }
            // A stage that masks failed the probe: the chain masks, the task
            // fails as a lost step, nothing is latched.
            Err(TokenWaitFailure::AckedNack(e)) => {
                self.on_acked();
                Err(e)
            }
            Err(TokenWaitFailure::Other(e) | TokenWaitFailure::MaskMiss(e)) => Err(e),
        }
    }

    /// The head's verdict on its downstream's reply to a masked step.
    fn verdict<T>(
        &mut self,
        now: std::time::Instant,
        reply: Result<T, TokenWaitFailure>,
    ) -> EngineResult<T> {
        match reply {
            Ok(token) => {
                self.on_acked();
                Ok(token)
            }
            Err(TokenWaitFailure::AckedNack(e)) => {
                self.on_acked();
                Err(e)
            }
            // A stage below lost its mask state: fail the task, but neither
            // latch nor count the link as acknowledged.
            Err(TokenWaitFailure::Other(e) | TokenWaitFailure::MaskMiss(e)) => Err(e),
            // Silence on a link whose chain acknowledged a mask: a stall (a
            // hung stage), not an older build. The step fails with the
            // timeout; nothing is latched and the evidence stays (the socket
            // is kept, and a late answer is skipped as stale).
            Err(TokenWaitFailure::TimedOut(e)) if self.acked => {
                warn!(error = %e, "structured output: a masked step timed out on a link that \
                      acknowledged masks; failing the step without latching");
                Err(e)
            }
            Err(TokenWaitFailure::NoAck(e) | TokenWaitFailure::TimedOut(e)) => {
                Err(self.on_unacked(now, &e))
            }
        }
    }
}

/// Whether a task may warm-resume from a cached KV blob. A structured-output
/// task on a pipeline whose link hasn't acknowledged a masked step takes the
/// cold path: a tail that can't mask would drop the step after RESTORE armed
/// it warm, and the next plain request would prefill on that stale KV.
#[cfg_attr(not(feature = "kv_coord"), allow(dead_code))]
fn warm_resume_allowed(has_grammar: bool, multi_stage: bool, link_acked: bool) -> bool {
    !(has_grammar && multi_stage) || link_acked
}

/// Whether a structured-output task admitted now must probe the link first:
/// it runs on more than one stage and the link has no evidence that every
/// later stage masks (never acknowledged, or latched and past its re-probe
/// time).
fn needs_mask_probe(has_grammar: bool, multi_stage: bool, link: &MaskLink) -> bool {
    has_grammar && multi_stage && !link.acked
}

/// Send the downstream activation frames in wire order: `[lead] [hidden]`,
/// where `lead` is `[seq]` or `[seq, position]` (see `encode_wire_lead`).
///
/// Takes the VALUES, not pre-encoded frames, and encodes here: the lead and the
/// hidden are both `WireTensor`, so a pre-encoded signature let the two be
/// transposed at the call site and still compile — on a wire whose frames were
/// already hard to tell apart. Shared by `send_hidden_downstream` and its
/// loopback tests so the order is defined in exactly one place.
#[cfg(test)]
async fn send_hidden_frames(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    seq: u32,
    position: Option<i64>,
    mask: Option<&[u32]>,
    hid: WireTensor,
) -> Result<(), cascadia_transport::TransportError> {
    let mut fresh = MaskSendCache::default();
    send_hidden_frames_cached(downstream, seq, position, mask, &mut fresh, hid).await
}

/// [`send_hidden_frames`] with the link's send cache: a mask equal to the
/// last one sent on the link goes as the repeat marker. The cache is checked
/// and updated under the same lock as the write; a write error clears it.
async fn send_hidden_frames_cached(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    seq: u32,
    position: Option<i64>,
    mask: Option<&[u32]>,
    cache: &mut MaskSendCache,
    hid: WireTensor,
) -> Result<(), cascadia_transport::TransportError> {
    // The links of this engine never re-dial, so one connection generation;
    // a re-attach clears the cache instead (`MaskLink::forget_peer_below`).
    const GENERATION: u64 = 0;
    let mut guard = downstream.lock().await;
    // A masked step's mask rides inside the lead; every other step's lead is
    // today's frame.
    let lead = match mask {
        Some(words) if cache.repeats(GENERATION, words) => encode_wire_lead_repeat(seq, position),
        Some(words) => encode_wire_lead_masked(seq, position, words),
        None => encode_wire_lead(seq, position),
    };
    let sent = async {
        guard.send(&lead).await?;
        guard.send_prefill_hidden(&hid).await?;
        Ok(())
    }
    .await;
    match (&sent, mask) {
        (Err(_), _) => cache.clear(),
        (Ok(()), Some(words)) => cache.record(GENERATION, words),
        (Ok(()), None) => {}
    }
    sent
}

/// Receive the upstream activation frames in wire order: `[lead] [hidden]` —
/// the inverse of `send_hidden_frames`. Returns the raw frames so decoding
/// happens outside the transport closure, where a bad frame yields a clear
/// `EngineError` instead of a desync.
///
/// The LEAD frame is the IDLE "next request" wait (bounded only by the
/// transport frame-idle ceiling — "no next request yet" is fine). The hidden
/// frame is a mid-group reply the peer owes promptly once the group has
/// started, so it is deadlined (`recv_reply`): a half-sent pair must not wedge
/// the stage for the whole idle ceiling (#75 mid-pair protection, carried over
/// to the seq-prefixed wire). Note this deadlines the hidden on the STATEFUL
/// path too, which the pre-seq wire left lenient.
///
/// A stateful (non-static) stage may instead be handed a bare I8 KV control
/// frame (CAPTURE/RESTORE) between turns. That frame stands ALONE — no hidden
/// follows it — so it returns as `(frame, None)` and the caller handles it and
/// waits again. Peeking here rather than in the caller is what keeps this the
/// literal body of `recv_hidden_from_upstream`, and so keeps the loopback tests
/// below covering it: a peek inlined at the call site would be untested.
async fn recv_hidden_frames(
    upstream: &Arc<tokio::sync::Mutex<ActivationServer>>,
    want_pos: bool,
) -> Result<(WireTensor, Option<WireTensor>), cascadia_transport::TransportError> {
    let mut guard = upstream.lock().await;
    let lead = guard.recv().await?.0;
    // A static shard never receives control frames, and its lead is I64 either
    // way — so the check costs nothing there and cannot shadow an activation.
    #[cfg(feature = "kv_coord")]
    if !want_pos && lead.dtype == WireDType::I8 {
        return Ok((lead, None));
    }
    let _ = want_pos;
    let hid = guard.recv_reply().await?.0;
    Ok((lead, Some(hid)))
}

/// What a control-ack wait ([`recv_control_ack`]) saw on the link that
/// [`MaskLink`] learns from.
#[cfg(feature = "kv_coord")]
#[derive(Clone, Copy, Debug, Default)]
struct AckWaitSeen {
    /// A late token reply skipped on the way was acknowledged: evidence the
    /// chain masks.
    stale_ack: bool,
    /// The wait read a control frame. Acks come in order after replies, so an
    /// owed reply ([`MaskLink::reply_owed`]) was skipped on the way or will
    /// never come.
    ack_read: bool,
}

/// What a [`recv_control_ack`] read tells the link: an acknowledged reply
/// skipped on the way is evidence the chain masks, and an ack read settles
/// an owed reply ([`MaskLink::reply_owed`]): acks come in order after
/// replies, so the owed one was skipped on the way or will never come.
#[cfg(feature = "kv_coord")]
fn settle_control_ack(link: &mut MaskLink, seen: AckWaitSeen) {
    if seen.stale_ack {
        link.on_acked();
    }
    if seen.ack_read {
        link.reply_owed = false;
    }
}

/// Hard ceiling on the active token-response wait, independent of the body
/// `recv_timeout()`. `recv_timeout` is operator-tunable for slow stages, and
/// letting it govern the token wait would re-couple the engine-lock hold to it —
/// a high `recv_timeout` would re-grow the self-heal latency the bounded recv
/// exists to cap (internal tracker, issue #40). A token *response* of an ACTIVE
/// generation has a tight real deadline regardless, so cap it here.
const TOKEN_RECV_DEADLINE_CEILING: std::time::Duration = std::time::Duration::from_secs(120);
// Issue-34 warm-resume: bound the downstream CAPTURE/RESTORE/ABORT ack. A lost or raced ack must
// degrade to cold reprefill (the caller aborts + reprefills on Err), never hang the serve at the
// client deadline. Warm-resume is an optimization, not a correctness gate. This is the whole bound
// for CAPTURE and ABORT (small frames) and the FLOOR of the RESTORE bound, which grows with the
// size of the KV slice the RESTORE frame carries (see `restore_ack_budget`).
#[cfg(feature = "kv_coord")]
const RESTORE_ACK_TIMEOUT: Duration = Duration::from_secs(15);

/// Overall budget for one token wait.
///
/// A DECODE reply is one token of compute per remaining stage, so it gets the
/// base `recv_timeout` capped at [`TOKEN_RECV_DEADLINE_CEILING`]. A PREFILL
/// reply waits on whole-prompt (or whole-chunk) compute across every remaining
/// stage, so it scales with tokens-per-frame x pipeline depth — the same
/// reasoning, and the same factor, as the transport's
/// [`cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR`]. Both the budget and
/// the ceiling widen, so the cap keeps its meaning ("an operator-raised
/// recv_timeout cannot grow the engine-lock hold without bound") on a path
/// where the wait legitimately scales.
///
/// The ceiling is not absolute for prefill on purpose: a tuned-up `recv_timeout`
/// exists precisely because some stages are slow, and prefill is the case that
/// legitimately needs it. At the default 60s this yields 60s / 600s; at the
/// rig's 120s, 120s / 1200s — the same prefill budget `recv_reply_prefill` gave
/// before, and strictly tighter than it at pathological settings.
///
/// Pure, for testing.
fn token_recv_deadline(recv_timeout: std::time::Duration, prefill: bool) -> std::time::Duration {
    let factor = if prefill {
        cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR
    } else {
        1
    };
    // saturating_mul: an absurdly large configured base must clamp, not panic
    // the engine thread (Duration's Mul panics on overflow).
    recv_timeout
        .saturating_mul(factor)
        .min(TOKEN_RECV_DEADLINE_CEILING.saturating_mul(factor))
}

/// The link rate the RESTORE ack budget assumes: a slow 1 MiB/s (the rig measured ~2.8 MB/s).
#[cfg(feature = "kv_coord")]
const RESTORE_FLOOR_LINK_BYTES_PER_SEC: u64 = 1 << 20;

/// Budget for one RESTORE exchange, counted from before the frame is sent. `restore_exchange`
/// extends it when the send leaves less than `floor` of it for the ack wait.
///
/// A cross-chain RESTORE carries the tail's KV slice inline (~97 MB for a ~1,500-token Llama-8B
/// prompt). Once that frame is on the wire the tail cannot read anything else until it has the
/// whole frame, so giving up early never makes the turn faster: the cold prefill queues behind the
/// same bytes. So the budget is `floor` ([`RESTORE_ACK_TIMEOUT`] in production) plus the frame's
/// transfer time at a slow 1 MiB/s link (+1 s per MiB), capped at what a cold prefill reply may
/// take (`token_recv_deadline(recv_timeout, true)`, 600 s at the default 60 s), and never below
/// `floor`.
///
/// Pure, for testing.
#[cfg(feature = "kv_coord")]
fn restore_ack_budget(frame_bytes: usize, floor: Duration, recv_timeout: Duration) -> Duration {
    let transfer_ms = (frame_bytes as u64).saturating_mul(1000) / RESTORE_FLOOR_LINK_BYTES_PER_SEC;
    floor
        .saturating_add(Duration::from_millis(transfer_ms))
        .min(token_recv_deadline(recv_timeout, true))
        .max(floor)
}

// -------- warm-or-cold choice for a carried RESTORE --------
//
// A cross-chain warm resume ships the downstream rank's KV slice inline in the RESTORE frame. On a
// fast link that wins easily; on a slow relayed link the transfer can take longer than simply
// re-prefilling the prefix cold (measured: a ~97 MB slice took ~35 s at ~2.8 MB/s, while the whole
// cold prefill took ~5.5 s). So the head measures both sides and skips the warm resume when the
// transfer is estimated to cost more than re-prefilling the matched prefix.

/// Weight of the newest sample in the head's smoothed link rate and cold prefill cost: an EWMA with
/// α = 0.5, so the estimate follows a changed link within a few turns but one outlier only moves it
/// halfway.
#[cfg(feature = "kv_coord")]
const WARM_COST_EWMA_ALPHA: f64 = 0.5;

/// RESTORE frames smaller than this are latency-dominated, so their bytes ÷ time says little about
/// the link's throughput: they are not recorded.
#[cfg(feature = "kv_coord")]
const LINK_RATE_MIN_FRAME_BYTES: usize = 1 << 20;

/// Cold prefills of fewer prompt tokens are dominated by fixed per-turn overhead, so their
/// ms-per-token over-states the marginal cost: they are not recorded.
#[cfg(feature = "kv_coord")]
const COLD_COST_MIN_PROMPT_TOKENS: usize = 64;

/// The driver is rank 0 by construction (rank > 0 runs the worker engine), so the RESTORE it sends,
/// and the downstream slice it carries, always address rank 1.
#[cfg(feature = "kv_coord")]
const HEAD_DOWN_RANK: u16 = 1;

/// A link-rate reading older than this counts as unmeasured, so the next carried RESTORE goes warm
/// (`warm_unmeasured`) and measures the link again. Without it a reading that chose cold would be
/// permanent: a cold turn sends no carried RESTORE, so nothing would ever re-measure the link. One
/// bad reading (a timed-out ack wait, see `timed_restore_exchange`) or a link that has since got
/// faster then costs at most one slow warm move per 10 minutes per chain.
#[cfg(feature = "kv_coord")]
const LINK_RATE_MAX_AGE: Duration = Duration::from_secs(600);

/// An exponentially weighted moving average (α = [`WARM_COST_EWMA_ALPHA`]). Empty until the first
/// sample, which sets the value outright; each later sample moves it halfway towards itself.
#[cfg(feature = "kv_coord")]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Ewma(Option<f64>);

#[cfg(feature = "kv_coord")]
impl Ewma {
    /// Blend in `sample`. A non-finite or non-positive sample is ignored: neither a rate nor a
    /// per-token cost can be zero, and one bad sample must not poison the estimate.
    /// Returns whether the sample was taken.
    fn update(&mut self, sample: f64) -> bool {
        if !sample.is_finite() || sample <= 0.0 {
            return false;
        }
        self.0 = Some(match self.0 {
            None => sample,
            Some(v) => v + WARM_COST_EWMA_ALPHA * (sample - v),
        });
        true
    }

    fn value(&self) -> Option<f64> {
        self.0
    }
}

/// The head's smoothed downstream link rate in bytes/s and when it was last updated. A reading
/// older than [`LINK_RATE_MAX_AGE`] counts as unmeasured, and the next sample after that starts a
/// new average rather than blending with the stale one.
#[cfg(feature = "kv_coord")]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct LinkReading {
    rate: Ewma,
    updated_at: Option<std::time::Instant>,
}

#[cfg(feature = "kv_coord")]
impl LinkReading {
    fn record(&mut self, sample: f64, now: std::time::Instant) {
        if self.fresh(now).is_none() {
            self.rate = Ewma::default();
        }
        if self.rate.update(sample) {
            self.updated_at = Some(now);
        }
    }

    /// The rate, unless it is unmeasured or older than [`LINK_RATE_MAX_AGE`] at `now`.
    fn fresh(&self, now: std::time::Instant) -> Option<f64> {
        let at = self.updated_at?;
        if now.saturating_duration_since(at) > LINK_RATE_MAX_AGE {
            return None;
        }
        self.rate.value()
    }
}

/// The head's [`LinkReading`], written by [`timed_restore_exchange`]. A std mutex (never held
/// across an await) because the exchange runs inside `block_on(&self)`.
#[cfg(feature = "kv_coord")]
type LinkRate = std::sync::Mutex<LinkReading>;

/// The head's smoothed cold prefill cost (ms per prompt token) and the smoothed prompt length of
/// the samples behind it. Per-token cost is not flat in prompt length, so the estimate is only
/// applied to a prefix of comparable length: within [half, double] the averaged prompt length.
/// Both are EWMAs with the same α, updated together in `record`, so the length stays paired with
/// the cost it describes. Averaging the length (rather than keeping the latest one) stops a single
/// short cold turn from another conversation from switching the estimate off for long prefixes;
/// it takes a run of them. Outside the window the head stays warm, as before this choice existed.
#[cfg(feature = "kv_coord")]
#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct ColdCost {
    ms_per_token: Ewma,
    prompt_tokens: Ewma,
}

#[cfg(feature = "kv_coord")]
impl ColdCost {
    fn record(&mut self, ms_per_token: f64, prompt_tokens: usize) {
        // A zero length is never recorded (`cold_cost_sample` needs a long prompt); checked here
        // too so the cost is never blended without its length.
        if prompt_tokens > 0 && self.ms_per_token.update(ms_per_token) {
            self.prompt_tokens.update(prompt_tokens as f64);
        }
    }

    /// The per-token cost, if the averaged prompt length is within
    /// [`prefix_tokens`/2, 2·`prefix_tokens`].
    fn for_prefix(&self, prefix_tokens: usize) -> Option<f64> {
        let n = self.prompt_tokens.value()?;
        let len = prefix_tokens as f64;
        (2.0 * n >= len && n <= 2.0 * len)
            .then_some(())
            .and(self.ms_per_token.value())
    }
}

/// One link-rate sample (bytes/s) from a RESTORE frame of `frame_bytes` whose ack came back (or
/// whose ack wait ran out) `elapsed` after the send began. `None` for a frame under
/// [`LINK_RATE_MIN_FRAME_BYTES`] or a zero `elapsed`.
///
/// Pure, for testing.
#[cfg(feature = "kv_coord")]
fn link_rate_sample(frame_bytes: usize, elapsed: Duration) -> Option<f64> {
    let secs = elapsed.as_secs_f64();
    (frame_bytes >= LINK_RATE_MIN_FRAME_BYTES && secs > 0.0).then(|| frame_bytes as f64 / secs)
}

/// One cold-prefill cost sample (ms per prompt token) from a finished turn. `None` unless the turn
/// was fully cold (`warm_prefix == 0`) with at least [`COLD_COST_MIN_PROMPT_TOKENS`] prompt tokens,
/// and started with no control ack still owed: a late ack means the downstream was still working
/// through an earlier frame (e.g. a big RESTORE), which inflates this turn's prefill time.
///
/// Pure, for testing.
#[cfg(feature = "kv_coord")]
fn cold_cost_sample(
    warm_prefix: usize,
    prompt_tokens: usize,
    prefill: Duration,
    acks_owed_at_start: bool,
) -> Option<f64> {
    (warm_prefix == 0 && prompt_tokens >= COLD_COST_MIN_PROMPT_TOKENS && !acks_owed_at_start)
        .then(|| prefill.as_secs_f64() * 1000.0 / prompt_tokens as f64)
}

/// What the head does with a turn whose RESTORE would carry a downstream slice.
#[cfg(feature = "kv_coord")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WarmChoice {
    /// Both sides measured and the transfer is estimated no slower than a cold reprefill.
    Warm,
    /// Both sides measured and the transfer is estimated slower: skip the warm resume.
    Cold,
    /// The link rate or the cold cost is not measured (or stale, or from a prompt of another
    /// length): warm, as before this choice existed.
    WarmUnmeasured,
    /// Plane mode is in effect for the turn: no choice is made, warm as before (logged only).
    WarmPlane,
}

#[cfg(feature = "kv_coord")]
impl WarmChoice {
    fn as_str(self) -> &'static str {
        match self {
            Self::Warm => "warm",
            Self::Cold => "cold",
            Self::WarmUnmeasured => "warm_unmeasured",
            Self::WarmPlane => "warm_plane",
        }
    }
}

/// The head's estimate for one carried RESTORE; the `_ms` fields are 0 when unmeasured.
#[cfg(feature = "kv_coord")]
#[derive(Debug, Clone, Copy, PartialEq)]
struct WarmEstimate {
    choice: WarmChoice,
    transfer_est_ms: u64,
    cold_est_ms: u64,
}

/// Choose warm or cold for a RESTORE carrying `carried_bytes` to warm `prefix_tokens` tokens.
/// Cold only when both measurements exist and shipping the bytes at `link_bytes_per_s` is estimated
/// to take longer than re-prefilling the prefix at `cold_ms_per_token`.
///
/// Pure, for testing.
#[cfg(feature = "kv_coord")]
fn choose_warm_or_cold(
    carried_bytes: usize,
    link_bytes_per_s: Option<f64>,
    cold_ms_per_token: Option<f64>,
    prefix_tokens: usize,
) -> WarmEstimate {
    let transfer_ms = link_bytes_per_s
        .filter(|r| r.is_finite() && *r > 0.0)
        .map(|r| carried_bytes as f64 * 1000.0 / r);
    let cold_ms = cold_ms_per_token
        .filter(|c| c.is_finite() && *c > 0.0)
        .map(|c| c * prefix_tokens as f64);
    let choice = match (transfer_ms, cold_ms) {
        (Some(t), Some(c)) if t > c => WarmChoice::Cold,
        (Some(_), Some(_)) => WarmChoice::Warm,
        _ => WarmChoice::WarmUnmeasured,
    };
    WarmEstimate {
        choice,
        transfer_est_ms: transfer_ms.unwrap_or(0.0).round() as u64,
        cold_est_ms: cold_ms.unwrap_or(0.0).round() as u64,
    }
}

/// The head's warm-or-cold step for one turn, before any state is applied: peek the downstream
/// slice this turn's RESTORE would carry, choose (see [`choose_warm_or_cold`]) and log
/// `ov_warm_choice`. On a cold choice the turn's stashed slice(s) are dropped, so no orphan is left
/// to satisfy a later RESTORE's single-slot fallback. `None` (and no log) when no slice would be
/// carried: the same-chain path sends a bare RESTORE, with no big transfer to weigh. In plane mode
/// (`plane_turn`) nothing is decided: the choice is logged as `warm_plane` and nothing is dropped.
#[cfg(feature = "kv_coord")]
fn decide_carried_restore(
    kv: &mut crate::kv_coordination::OvKvCache,
    epoch: u64,
    prefix_tokens: usize,
    plane_turn: bool,
    link: &LinkReading,
    cold: &ColdCost,
    now: std::time::Instant,
) -> Option<WarmEstimate> {
    let carried_bytes = kv.peek_downstream_len(epoch, HEAD_DOWN_RANK)?;
    let link_bytes_per_s = link.fresh(now);
    let mut est = choose_warm_or_cold(
        carried_bytes,
        link_bytes_per_s,
        cold.for_prefix(prefix_tokens),
        prefix_tokens,
    );
    if plane_turn {
        est.choice = WarmChoice::WarmPlane;
    }
    info!(
        carried_bytes,
        link_bytes_per_s = link_bytes_per_s.unwrap_or(0.0).round() as u64,
        transfer_est_ms = est.transfer_est_ms,
        cold_est_ms = est.cold_est_ms,
        prefix_tokens,
        choice = est.choice.as_str(),
        "ov_warm_choice"
    );
    if est.choice == WarmChoice::Cold {
        kv.discard_downstream_for_restore(epoch, HEAD_DOWN_RANK);
    }
    Some(est)
}

/// Whether `t` is a CAPTURE/RESTORE/ABORT ack: I8 (no token or hidden frame is) with an ack opcode.
#[cfg(feature = "kv_coord")]
fn is_control_ack(t: &WireTensor) -> bool {
    t.dtype == WireDType::I8
        && matches!(
            t.data.first(),
            Some(&(OPCODE_CAPTURE_ACK | OPCODE_RESTORE_ACK | OPCODE_ABORT_ACK))
        )
}

/// Without `kv_coord` the head sends no control frames, so no ack is ever owed.
#[cfg(not(feature = "kv_coord"))]
fn is_control_ack(_: &WireTensor) -> bool {
    false
}

/// Control acks the downstream link still owes, by ack opcode, oldest first.
///
/// Each CAPTURE/RESTORE/ABORT ack wait that times out (or reads a frame that is not its ack)
/// pushes the opcode of the ack it was waiting for. The downstream answers in order, so owed acks
/// arrive in the order their waits gave up. Tracking the opcode, not just a count, matters because
/// a tail can fail a control frame WITHOUT acking it (a bad body, or an older build meeting
/// CAPTURE_V2): a bare count would then make the next exchange skip its own real ack as "late".
/// A std mutex, never held across an await.
type OwedAcks = std::sync::Mutex<std::collections::VecDeque<u8>>;

/// At most this many owed acks are remembered. On a full queue the NEW ack is not tracked (and is
/// warned about): the front is the ack that arrives first, so dropping it would make that ack
/// abandon the rest. The untracked ack then arrives as a stray: a token read fails on it with its
/// loud decode error, an exchange waiting for a different ack reports it through
/// `owe_unanswered_ack`, and an exchange waiting for the same ack takes it as its own reply.
#[cfg(feature = "kv_coord")]
const OWED_ACKS_CAP: usize = 8;

fn lock_owed(owed: &OwedAcks) -> std::sync::MutexGuard<'_, std::collections::VecDeque<u8>> {
    owed.lock().unwrap_or_else(|e| e.into_inner())
}

/// Record that the ack `opcode` is still on its way (its wait gave up before it arrived).
#[cfg(feature = "kv_coord")]
fn owe_control_ack(owed: &OwedAcks, opcode: u8) {
    let mut q = lock_owed(owed);
    if q.len() >= OWED_ACKS_CAP {
        warn!(
            event = "ov_owed_ctrl_ack_overflow",
            opcode,
            cap = OWED_ACKS_CAP,
            "too many owed control acks; this one is not tracked"
        );
        return;
    }
    q.push_back(opcode);
}

/// Nothing can still be owed once the downstream has answered a later request (it answers in
/// order), so the queue is cleared.
fn clear_owed_acks(owed: &OwedAcks) {
    lock_owed(owed).clear();
}

/// Skip a control ack the link still owes when it arrives on a later read.
///
/// For a control-ack frame with opcode `op`, the owed queue is walked from the front: an `op`
/// equal to the front is that late ack (popped, frame skipped); a different front is an ack that
/// will never come (the tail failed that frame without acking), so it is popped as abandoned and
/// `op` is tested against the next one. With nothing (left) owed the frame is NOT skipped: an ack
/// wait returns it as its own reply, and a token read hits the decode error, so it stays loud.
fn skip_late_control_ack(t: &WireTensor, owed: &OwedAcks, reader: &str) -> bool {
    if !is_control_ack(t) {
        return false;
    }
    let op = t.data[0];
    let mut q = lock_owed(owed);
    while let Some(front) = q.pop_front() {
        if front == op {
            info!(
                event = "ov_late_ctrl_ack_skipped",
                opcode = op,
                owed = q.len(),
                reader,
                "skipped a late control ack whose wait had timed out"
            );
            return true;
        }
        warn!(
            event = "ov_owed_ctrl_ack_abandoned",
            opcode = front,
            got = op,
            reader,
            "an owed control ack never came (the downstream failed that frame without acking)"
        );
    }
    false
}

/// A middle stage's wait on a masked step, out of the `budget` its upstream
/// waits: `budget · (total + below + 1) / (2·total + 1)` with `below =
/// total_layers - layer_end` layers still below it. Strictly less than the
/// upstream's budget and falling with every stage down the chain, so when the
/// tail never answers (a build that can't mask) the deepest middle times out
/// first and its plain NACK reaches the head inside the head's own deadline,
/// instead of being left on the link as a late reply. Never below about half
/// the budget, so a fully upgraded pipeline's tail (lm_head, a long prefill)
/// keeps most of its time. Without layer geometry the stage's first layer
/// orders the chain instead: `budget · 64 / (64 + layer_start)`.
fn masked_relay_budget(
    budget: std::time::Duration,
    layer_start: u32,
    layer_end: u32,
    total_layers: u32,
) -> std::time::Duration {
    if total_layers > 0 && (1..=total_layers).contains(&layer_end) {
        let total = total_layers as f64;
        let below = (total_layers - layer_end) as f64;
        return budget.mul_f64((total + below + 1.0) / (2.0 * total + 1.0));
    }
    budget.mul_f64(64.0 / (64.0 + layer_start.max(1) as f64))
}

/// The budget of one downstream token wait: [`token_recv_deadline`], or a
/// middle stage's share of it on a masked step ([`masked_relay_budget`]).
fn token_wait_budget(
    recv_timeout: std::time::Duration,
    prefill: bool,
    masked: bool,
    spec: &ShardSpec,
) -> std::time::Duration {
    let budget = token_recv_deadline(recv_timeout, prefill);
    if masked && !spec.is_first_stage {
        masked_relay_budget(budget, spec.layer_start, spec.layer_end, spec.total_layers)
    } else {
        budget
    }
}

/// One downstream token wait with its bookkeeping: an acknowledged reply
/// discarded as stale proves the chain below masks ([`MaskLink::on_acked`]),
/// and only a plain step's silence moves the escalation `streak` (see
/// [`next_timeout_streak`]). A masked step's timeout doesn't count: below an
/// older stage that can't mask, every masked step times out while plain
/// traffic flows, and a middle that exits over that strands its head (which
/// never re-dials).
async fn wait_token_reply(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    awaiting: u32,
    budget: std::time::Duration,
    masked: bool,
    owed: &OwedAcks,
    streak: &mut u32,
    link: &mut MaskLink,
) -> Result<i32, TokenWaitFailure> {
    let mut stale_ack = false;
    let outcome =
        recv_token_reply(downstream, awaiting, budget, masked, owed, &mut stale_ack).await;
    if stale_ack {
        link.on_acked();
    }
    note_owed_reply(link, masked, &outcome);
    // Any failed step on the link may have left the receiver without the
    // last mask: the next masked step goes full.
    if outcome.is_err() {
        link.send.clear();
    }
    let timed_out = matches!(outcome, Err(TokenWaitFailure::TimedOut(_)));
    // A masked step's timeout leaves the streak as it was (below an older
    // stage every masked step times out); any other masked outcome proves the
    // downstream answers, so it resets the streak like a plain reply does.
    if !(masked && timed_out) {
        *streak = next_timeout_streak(*streak, timed_out);
    }
    outcome
}

/// What a wait's outcome says about a stalled step's owed reply
/// ([`MaskLink::reply_owed`]): a masked step that timed out on a link that
/// acknowledged masks owes one; a reply read for this wait settles it (the
/// owed one came first, skipped as stale, or will never come). A dead link
/// settles nothing: the stage exits for a rebuild.
fn note_owed_reply<T>(link: &mut MaskLink, masked: bool, outcome: &Result<T, TokenWaitFailure>) {
    match outcome {
        Err(TokenWaitFailure::TimedOut(_)) => {
            if masked && link.acked && !link.reply_owed {
                warn!(
                    "structured output: a masked step timed out on a link that acknowledged \
                      masks; refusing structured-output tasks until its reply arrives"
                );
                link.reply_owed = true;
            }
        }
        Err(TokenWaitFailure::Other(_)) => {}
        _ => link.reply_owed = false,
    }
}

/// Head: one masked step — the activation with its mask, the bounded wait
/// for the acknowledged reply, and the latch's verdict on it.
#[allow(clippy::too_many_arguments)]
async fn masked_exchange(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    seq: u32,
    position: Option<i64>,
    words: &[u32],
    hid: WireTensor,
    budget: std::time::Duration,
    owed: &OwedAcks,
    streak: &mut u32,
    link: &mut MaskLink,
) -> EngineResult<i32> {
    send_hidden_frames_cached(downstream, seq, position, Some(words), &mut link.send, hid)
        .await
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    let reply = wait_token_reply(downstream, seq, budget, true, owed, streak, link).await;
    link.verdict(std::time::Instant::now(), reply)
}

/// The wait for a mask-support probe's answer: [`MASK_PROBE_TIMEOUT`] (or the
/// configured `probe_timeout`) at the head, a middle's shorter share of it
/// below ([`masked_relay_budget`]), so a middle above a silent stage answers
/// inside its upstream's wait.
fn probe_wait_budget(probe_timeout: std::time::Duration, spec: &ShardSpec) -> std::time::Duration {
    if spec.is_first_stage {
        probe_timeout
    } else {
        masked_relay_budget(
            probe_timeout,
            spec.layer_start,
            spec.layer_end,
            spec.total_layers,
        )
    }
}

/// One wait for a probe's answer on the socket-keeping path. An
/// acknowledged late reply skipped on the way is evidence that the chain
/// masks ([`MaskLink::on_acked`]). Neither the send cache nor the escalation
/// streak changes: a probe is no step.
async fn probe_wait_reply(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    awaiting: u32,
    budget: std::time::Duration,
    owed: &OwedAcks,
    link: &mut MaskLink,
) -> Result<i32, TokenWaitFailure> {
    let mut stale_ack = false;
    let outcome = recv_reply_of(
        downstream,
        awaiting,
        budget,
        ReplyWait::Probe,
        owed,
        &mut stale_ack,
    )
    .await;
    if stale_ack {
        link.on_acked();
    }
    if !matches!(
        outcome,
        Err(TokenWaitFailure::TimedOut(_) | TokenWaitFailure::Other(_))
    ) {
        link.reply_owed = false;
    }
    outcome
}

/// Head: probe the link for mask support (see the stage-wire notes above
/// `MASK_ACK`) and judge the answer ([`MaskLink::probe_verdict`]). `Ok`: every
/// later stage masks. `Err`: the task's error, the upgrade message when the
/// probe went unanswered (the link is then latched).
async fn probe_exchange(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    seq: u32,
    position: Option<i64>,
    width: usize,
    budget: std::time::Duration,
    owed: &OwedAcks,
    link: &mut MaskLink,
) -> EngineResult<()> {
    send_probe_frames(downstream, seq, position, width)
        .await
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    let reply = probe_wait_reply(downstream, seq, budget, owed, link).await;
    link.probe_verdict(std::time::Instant::now(), reply)
}

/// Read, without waiting, every reply already in the socket and skip each as
/// stale (no step is awaited). An acknowledged one (a slow but new tail's
/// late answer) clears the latch; a late mask miss proves nothing. Any one
/// settles an owed reply ([`MaskLink::reply_owed`]). Stops at the first
/// frame that isn't a token reply or a control ack.
///
/// `owed`: the control acks the link still owes. A late one drained here is
/// taken off the queue, so the next exchange's own ack isn't skipped in its
/// place; an ack nobody owes is skipped quietly (the drain fails nothing). A
/// drained token reply clears the queue: the downstream answers in order.
async fn drain_late_replies(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    owed: &OwedAcks,
    link: &mut MaskLink,
) {
    let mut guard = downstream.lock().await;
    loop {
        // A zero frame-start budget still reads a frame already buffered.
        let Ok((frame, _)) = guard.recv_token(Duration::ZERO).await else {
            return;
        };
        if frame.dtype == WireDType::I8 {
            let _ = skip_late_control_ack(&frame, owed, "drain");
            continue;
        }
        match decode_token_reply(&frame) {
            Ok((token, seq, acked)) => {
                debug!(seq, acked, token, "late token reply drained");
                clear_owed_acks(owed);
                link.reply_owed = false;
                if acked && token != MASK_MISS_TOKEN {
                    link.on_acked();
                }
            }
            Err(e) => {
                warn!(error = %e, "an unexpected frame was drained from the downstream link");
                return;
            }
        }
    }
}

/// Head, before a structured-output task's latch check (see
/// [`latched_link_check`]): a latched link is read first (see
/// [`drain_late_replies`]): a slow but new tail's acknowledged late answer,
/// already on the socket, clears the latch, and the task is admitted.
/// Called at submit, which answers the HTTP request, and again at admission;
/// between steps nothing is owed on the link but late replies.
fn read_latched_link(
    handle: &tokio::runtime::Handle,
    downstream: Option<&Arc<tokio::sync::Mutex<ActivationClient>>>,
    owed: &OwedAcks,
    link: &mut MaskLink,
) {
    if link.latched_at.is_some() || link.reply_owed {
        if let Some(downstream) = downstream {
            crate::dist_spec::run_async_pub(handle, drain_late_replies(downstream, owed, link));
        }
    }
}

/// Head: drops a best-effort grammar while the link's latch refuses (see
/// [`structured::drop_on_latched_link`]). An expired latch drops nothing:
/// the task re-probes like a strict one. `true` when dropped.
fn drop_while_refused(task: &mut GenerationTask, link: &MaskLink, now: std::time::Instant) -> bool {
    structured::drop_on_latched_link(task, link.refusal(now).is_some())
}

/// Head, at submit and at admission of a structured-output task on a
/// multi-stage pipeline, after [`read_latched_link`], while the link's latch
/// refuses: a best-effort grammar is dropped (see [`drop_while_refused`]); a
/// strict one gets the refusal.
fn latched_link_check(
    task: &mut GenerationTask,
    link: &MaskLink,
    now: std::time::Instant,
) -> EngineResult<()> {
    if drop_while_refused(task, link, now) {
        return Ok(());
    }
    match link.refusal(now) {
        Some(refused) => Err(refused),
        None => Ok(()),
    }
}

/// Head: the token mask to send with a step whose last row is at
/// `last_row_position`, or `None` when the step isn't masked (no grammar, or
/// a prompt row before the last). Fails a structured-output task at once
/// while the link is latched, and on a grammar dead end.
fn step_mask_words(
    active: Option<&mut ActiveTask>,
    factory: &structured::LazyGrammarFactory,
    link: &MaskLink,
    last_row_position: i64,
    now: std::time::Instant,
) -> EngineResult<Option<Vec<u32>>> {
    let Some(active) = active else {
        return Ok(None);
    };
    let prompt_len = active.prompt_ids.len();
    let Some(grammar) = active.grammar.as_mut() else {
        return Ok(None);
    };
    if !row_picks_next_token(last_row_position, prompt_len) {
        return Ok(None);
    }
    if let Some(refused) = link.refusal(now) {
        return Err(refused);
    }
    let width = factory.mask_width().map_err(|reason| {
        EngineError::Backend(format!(
            "structured output is not available for this model: {reason}"
        ))
    })?;
    match grammar_mask_words(grammar, width) {
        // A best-effort grammar that fails here is dropped: the step goes
        // unmasked, and so does every later one.
        Err(e) if structured::drop_failed_grammar(&mut active.task, &mut active.grammar, &e) => {
            Ok(None)
        }
        other => other.map(Some),
    }
}

/// Whether the step just finished on a warm-resumed chain must ABORT it: the
/// task's first masked step after RESTORE failed. Either outcome settles the
/// task's warm state, so this answers `true` at most once per task.
fn warm_abort_needed(active: Option<&mut ActiveTask>, ok: bool) -> bool {
    active.is_some_and(|a| std::mem::take(&mut a.warm_unconfirmed)) && !ok
}

/// The token masks of one packed pipeline step over `slots`: one per sampled
/// row of a grammar slot, `None` when no row is masked (today's plan frame).
/// A grammar slot that can't be masked — the link is latched (`refused`), or
/// its grammar hit a dead end — comes back with its error, for the caller to
/// fail alone; on a latched link a best-effort slot drops its grammar and
/// its row goes unmasked instead.
fn packed_step_masks(
    slots: &mut [Option<crate::packed_exec::PackedSlot>],
    sampled: &[(usize, usize)],
    rows: usize,
    width: &Result<usize, String>,
    refused: bool,
) -> (Option<PlanMasks>, Vec<(usize, EngineError)>) {
    let mut masks: PlanMasks = vec![None; rows];
    let mut failed = Vec::new();
    for &(row, slot) in sampled {
        let Some(packed) = slots.get_mut(slot).and_then(|s| s.as_mut()) else {
            continue;
        };
        // A best-effort slot admitted before the latch tripped (its probe
        // or a sibling's went unanswered) runs unmasked from here, as one
        // admitted after it would; only a strict one fails.
        if refused
            && packed.grammar.is_some()
            && structured::drop_best_effort_grammar(
                &mut packed.task,
                cascadia_metrics::UnenforcedReason::StageUnsupported,
            )
        {
            packed.grammar = None;
            continue;
        }
        let Some(grammar) = packed.grammar.as_mut() else {
            continue;
        };
        let words = match width {
            _ if refused => Err(EngineError::Backend(MASK_UPGRADE_ERROR.into())),
            Err(reason) => Err(EngineError::Backend(format!(
                "structured output is not available for this model: {reason}"
            ))),
            Ok(width) => match grammar_mask_words(grammar, *width) {
                // A best-effort grammar that fails here is dropped: its row
                // goes unmasked.
                Err(e)
                    if structured::drop_failed_grammar(
                        &mut packed.task,
                        &mut packed.grammar,
                        &e,
                    ) =>
                {
                    continue;
                }
                other => other,
            },
        };
        match words {
            Ok(w) if row < rows => masks[row] = Some(w),
            Ok(_) => failed.push((
                slot,
                EngineError::Backend(format!("packed row {row} is outside the plan")),
            )),
            Err(e) => failed.push((slot, e)),
        }
    }
    (masks.iter().any(Option::is_some).then_some(masks), failed)
}

/// How one packed pipeline step goes downstream.
#[derive(Debug, PartialEq)]
enum PackedExchange {
    /// No row is masked: today's plan frame.
    Plain,
    /// One masked plan. `grammar_only`: every active row belongs to a grammar
    /// slot, so a failed answer loses only those slots.
    Masked {
        masks: PlanMasks,
        grammar_only: bool,
    },
    /// The link hasn't acknowledged a masked step yet, and plain slots share
    /// the step: the grammar slots' rows go first in a masked plan of their
    /// own (the probe), then the plain slots' rows in a plain plan. An older
    /// stage refuses the probe before writing any KV and reads the plain plan
    /// as today, so plain slots never lose a step to it.
    Probe {
        grammar_rows: PlanRows,
        plain_rows: PlanRows,
        masks: PlanMasks,
    },
}

/// Chooses how a packed step with `rows` and `masks` goes downstream.
/// `link_acked`: this link has acknowledged a masked step (positive
/// evidence that every later stage masks).
fn plan_packed_exchange(
    rows: &PlanRows,
    masks: Option<PlanMasks>,
    link_acked: bool,
) -> PackedExchange {
    let Some(masks) = masks else {
        return PackedExchange::Plain;
    };
    let grammar_slots: Vec<usize> = rows
        .iter()
        .zip(&masks)
        .filter_map(|(row, m)| m.as_ref().and(row.map(|(slot, _, _)| slot)))
        .collect();
    let is_grammar = |row: &Option<(usize, i64, usize)>| {
        row.is_some_and(|(slot, _, _)| grammar_slots.contains(&slot))
    };
    let grammar_only = rows.iter().all(|r| r.is_none() || is_grammar(r));
    if grammar_only || link_acked {
        return PackedExchange::Masked {
            masks,
            grammar_only,
        };
    }
    let (grammar_rows, plain_rows) = rows
        .iter()
        .map(|r| {
            if is_grammar(r) {
                (*r, None)
            } else {
                (None, *r)
            }
        })
        .unzip();
    PackedExchange::Probe {
        grammar_rows,
        plain_rows,
        masks,
    }
}

/// One token per plan row from a probe's two replies: the probe's tokens on
/// its grammar rows (when it succeeded), the plain plan's elsewhere.
fn merge_probe_tokens(grammar_rows: &PlanRows, probe: Option<&[i32]>, plain: &[i32]) -> Vec<i32> {
    let mut tokens = plain.to_vec();
    if let Some(probe) = probe {
        for (row, r) in grammar_rows.iter().enumerate() {
            if let (Some(_), Some(&t), Some(slot)) = (r, probe.get(row), tokens.get_mut(row)) {
                *slot = t;
            }
        }
    }
    tokens
}

/// Consecutive token-wait timeouts after which a RELAY rank gives up on its
/// downstream and exits for a supervisor rebuild (see
/// `escalate_if_downstream_is_gone`). Each timeout already burns a full token
/// budget, so a small count is minutes of grace, not seconds.
const RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT: u32 = 3;

/// Fold one token-wait outcome into the consecutive-timeout streak.
///
/// ANY answer resets it — a token, a downstream NACK, even a malformed frame.
/// All three prove bytes are still crossing the link, so the link is not the
/// suspect; only silence is. `saturating_add` because the streak is only ever
/// compared against a small threshold and must not wrap on a stage that has
/// been shouting into the void for a very long time.
///
/// Pure, for testing: the streak's reset semantics decide whether a healthy
/// relay rank gets torn down, and that is not reachable from a unit test
/// through `OvRuntimeEngine`, which needs a compiled IR to exist at all.
fn next_timeout_streak(current: u32, timed_out: bool) -> u32 {
    if timed_out {
        current.saturating_add(1)
    } else {
        0
    }
}

/// Whether a relay rank should stop retrying and exit for a supervisor rebuild.
///
/// Both conditions are required. The streak alone is not enough: a step that
/// SUCCEEDED after an earlier timeout must not trip the exit, and the streak is
/// only cleared by `next_timeout_streak` on the recv path — a step can fail for
/// reasons that never touch the token wait at all.
///
/// Pure, for testing. See [`RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT`].
fn should_escalate(streak: u32, step_failed: bool) -> bool {
    step_failed && streak >= RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT
}

/// Why a bounded token wait ended without a token.
///
/// The distinction exists so relay escalation can key on "the downstream never
/// answered" WITHOUT re-reading error text — the fragility
/// `EngineError::BatchAborted` was introduced to end. A typed two-way split is
/// cheaper than a substring rule and cannot be broken by rewording a message.
#[derive(Debug)]
enum TokenWaitFailure {
    /// The budget elapsed with no answer: a frame-start timeout, or the overall
    /// deadline running out between discards. The only failure that says
    /// anything about the LINK, and so the only one that counts toward
    /// escalating a relay rank.
    TimedOut(EngineError),
    /// Anything else — a downstream NACK, a malformed frame, a dead socket.
    /// Bytes arrived or the verdict is already decided elsewhere, so the link
    /// is not the suspect and the escalation counter resets.
    Other(EngineError),
    /// Masked steps only: the downstream acknowledged the step and NACKed it
    /// (a stage failure on a chain that masks).
    AckedNack(EngineError),
    /// Masked steps only: the reply for this step came without the
    /// acknowledgement (a plain NACK or a plain token), so some later stage
    /// can't mask.
    NoAck(EngineError),
    /// Masked steps only: a stage below got a repeat marker with no mask to
    /// repeat and answered the acknowledged mask-miss token.
    MaskMiss(EngineError),
}

impl TokenWaitFailure {
    fn into_error(self) -> EngineError {
        match self {
            TokenWaitFailure::TimedOut(e)
            | TokenWaitFailure::Other(e)
            | TokenWaitFailure::AckedNack(e)
            | TokenWaitFailure::NoAck(e)
            | TokenWaitFailure::MaskMiss(e) => e,
        }
    }
}

/// The terminal error for a token wait that ran out of budget.
///
/// Both exits — the overall deadline elapsing between discards, and a
/// frame-start timeout inside one recv — come through here, so the diagnosis
/// does not depend on which one happened to fire. Naming the discard count and
/// the last echoed seq is the point: without them a persistent seq mismatch
/// reads as a slow or wedged stage, and the operator investigates the network
/// instead of a mismatched build. The wording deliberately avoids the
/// substrings `EngineError::is_connection_fatal` treats as fatal — a token wait
/// timing out must stay retryable so the head keeps its un-redialable socket.
fn token_wait_timeout_error(
    budget: std::time::Duration,
    awaiting_seq: u32,
    discarded: u64,
    last_echo: Option<u32>,
    cause: &str,
) -> EngineError {
    let detail = match (discarded, last_echo) {
        (0, _) => "no token frame arrived".to_string(),
        (n, Some(got)) => format!(
            "{n} stale token frame(s) arrived and were discarded, last echoing seq {got} — a \
             non-zero count with no match means the downstream is answering a different request, \
             or runs a build without the seq-echo wire (restart both stages on the same build)"
        ),
        (n, None) => format!("{n} frame(s) discarded"),
    };
    EngineError::Backend(format!(
        "timed out after {budget:?} waiting for the downstream token (expected seq \
         {awaiting_seq}): {detail} [{cause}]"
    ))
}

/// [`recv_token_reply`] for a plain (unmasked) step.
///
/// `owed` holds the control acks (CAPTURE/RESTORE/ABORT) whose wait gave up on this link. The
/// downstream answers in order, so such an ack arrives ahead of this token and is skipped (it is
/// not a stale token, so it does not count as a discard; see `skip_late_control_ack`). Once the
/// matching token arrives nothing more can be owed, so `owed` is cleared.
#[cfg(test)]
async fn recv_token_seq_checked(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    awaiting_seq: u32,
    prefill: bool,
    owed: &OwedAcks,
) -> Result<i32, TokenWaitFailure> {
    let budget = token_recv_deadline(cascadia_transport::recv_timeout(), prefill);
    recv_token_reply(downstream, awaiting_seq, budget, false, owed, &mut false).await
}

/// Read a seq-tagged token reply from `downstream`, discarding any STALE
/// orphan (echoed seq != `awaiting_seq`) and continuing to read. The whole
/// wait is bounded by ONE overall deadline = `min(recv_timeout(),
/// TOKEN_RECV_DEADLINE_CEILING)`: each `recv_token` gets the REMAINING budget,
/// and the deadline elapsing (or a bounded frame-start timeout) returns the
/// Err so the engine lock releases for a retry (#40 self-heal). Returns the
/// token whose echoed seq matches `awaiting_seq`. `masked`: the step carried a
/// token mask, so only an acknowledged reply answers it (see
/// [`MASK_ACK`]); a matching reply without the acknowledgement is
/// [`TokenWaitFailure::NoAck`]. Either kind of reply is discarded by seq when
/// stale; `stale_ack` is set when a discarded one was acknowledged (a slow tail
/// that masks). `owed`: the control acks still owed on this link, skipped when
/// they arrive here and cleared by the matching reply (see
/// [`recv_token_seq_checked`]).
async fn recv_token_reply(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    awaiting_seq: u32,
    budget: std::time::Duration,
    masked: bool,
    owed: &OwedAcks,
    stale_ack: &mut bool,
) -> Result<i32, TokenWaitFailure> {
    let kind = if masked {
        ReplyWait::Masked
    } else {
        ReplyWait::Plain
    };
    recv_reply_of(downstream, awaiting_seq, budget, kind, owed, stale_ack).await
}

/// What a token wait is waiting for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReplyWait {
    /// A plain step's token.
    Plain,
    /// A masked step's acknowledged reply.
    Masked,
    /// A mask-support probe's acknowledged [`MASK_PROBE_OK_TOKEN`].
    Probe,
}

/// [`recv_token_reply`] for any [`ReplyWait`]. A probe is answered only by
/// the acknowledged [`MASK_PROBE_OK_TOKEN`] for its seq; an unacknowledged
/// reply for its seq is [`TokenWaitFailure::NoAck`], and an acknowledged one
/// that isn't the probe's answer is skipped like a stale reply. A late probe
/// answer (an older seq) read by any wait is stale, and acknowledged.
async fn recv_reply_of(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    awaiting_seq: u32,
    budget: std::time::Duration,
    kind: ReplyWait,
    owed: &OwedAcks,
    stale_ack: &mut bool,
) -> Result<i32, TokenWaitFailure> {
    let masked = kind != ReplyWait::Plain;
    let deadline_at = std::time::Instant::now() + budget;
    // Discards are summarised into the terminal error rather than logged per
    // frame. A peer echoing the wrong seq every time — a version skew, or a
    // downstream answering a different request — can stream thousands of frames
    // inside one budget, and a per-frame WARN floods exactly the log an operator
    // has to read the diagnosis out of.
    let mut discarded = 0u64;
    let mut last_echo: Option<u32> = None;
    loop {
        let remaining = deadline_at.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Err(TokenWaitFailure::TimedOut(token_wait_timeout_error(
                budget,
                awaiting_seq,
                discarded,
                last_echo,
                "the overall deadline elapsed",
            )));
        }
        let recv = {
            let mut guard = downstream.lock().await;
            guard.recv_token(remaining).await
        };
        let (tensor, _) = recv.map_err(|e| {
            // Classify on the TYPED transport error, before flattening: a
            // frame-start timeout means the downstream never answered, which is
            // the only thing relay escalation may count.
            match e {
                cascadia_transport::TransportError::FrameStartTimeout(_) => {
                    // Report through the same formatter as the overall-deadline
                    // exit. Whether the budget runs out inside one recv or
                    // between two discards is a race, and the operator needs the
                    // discard context either way — returning the bare transport
                    // message here would drop it in the common case.
                    TokenWaitFailure::TimedOut(token_wait_timeout_error(
                        budget,
                        awaiting_seq,
                        discarded,
                        last_echo,
                        &e.to_string(),
                    ))
                }
                other => TokenWaitFailure::Other(EngineError::Backend(other.to_string())),
            }
        })?;
        if skip_late_control_ack(&tensor, owed, "token_wait") {
            continue;
        }
        let (token, echo_seq, acked) =
            decode_token_reply(&tensor).map_err(TokenWaitFailure::Other)?;
        if echo_seq != awaiting_seq {
            // A late mask miss proves nothing about the chain.
            *stale_ack |= acked && token != MASK_MISS_TOKEN;
            // First discard only: one line says the guard fired and names the
            // seqs, which is what the rig validation looks for. Any further
            // discards in the same wait are counted, not logged, and reported
            // together in the terminal error.
            if discarded == 0 {
                warn!(
                    event = "stale_token_discarded",
                    expected = awaiting_seq,
                    got = echo_seq,
                    "discarding a stale orphan token from downstream (chain re-formed mid-wait); \
                     further discards in this wait are counted, not logged"
                );
            }
            discarded += 1;
            last_echo = Some(echo_seq);
            continue;
        }
        if discarded > 0 {
            debug!(
                discarded,
                expected = awaiting_seq,
                "downstream token arrived after discarding stale orphans"
            );
        }
        // An ack still owed behind this reply never comes: the downstream answers in order.
        clear_owed_acks(owed);
        // A NACK for THIS generation: the downstream consumed our activation
        // group and then failed. The batch is lost, the link is not — so this
        // is `BatchAborted`, which `is_connection_fatal` answers false to
        // structurally, exactly as the packed path does for its empty-frame
        // NACK. A relay rank must back off and keep driving on one of these,
        // not exit for a supervisor rebuild.
        //
        // A NACK for a generation we already abandoned is a stale orphan and
        // was discarded above, by seq, before reaching here.
        if masked && !acked {
            return Err(TokenWaitFailure::NoAck(EngineError::Backend(format!(
                "the downstream answered a {} with a {} without the structured-output \
                 acknowledgement",
                if kind == ReplyWait::Probe {
                    "mask-support probe"
                } else {
                    "masked step"
                },
                if token < 0 { "NACK" } else { "token" }
            ))));
        }
        if kind == ReplyWait::Probe {
            if token == MASK_PROBE_OK_TOKEN {
                return Ok(token);
            }
            // An acknowledged NACK for the probe's own seq: a stage that
            // masks failed it (a middle whose link below is proven lost its
            // downstream). A failed step, not an older stage.
            if token < 0 {
                return Err(TokenWaitFailure::AckedNack(EngineError::BatchAborted(
                    format!(
                        "{STAGE_STEP_FAILED_MESSAGE} (a later stage that masks failed the \
                     mask-support probe and NACKed it; the pipeline link stays aligned)"
                    ),
                )));
            }
            // Acknowledged, but no answer to a probe: skipped, as stale.
            *stale_ack |= token != MASK_MISS_TOKEN;
            discarded += 1;
            last_echo = Some(echo_seq);
            continue;
        }
        if token == MASK_PROBE_OK_TOKEN {
            // A probe answer never answers a step: skipped, as stale.
            *stale_ack |= acked;
            discarded += 1;
            last_echo = Some(echo_seq);
            continue;
        }
        if !masked && acked {
            return Err(TokenWaitFailure::Other(EngineError::Backend(
                "the downstream acknowledged a step that carried no token mask — a desynced \
                 activation stream"
                    .into(),
            )));
        }
        if token == MASK_MISS_TOKEN && masked {
            return Err(TokenWaitFailure::MaskMiss(EngineError::Backend(
                MASK_MISS_MESSAGE.into(),
            )));
        }
        if token < 0 && masked {
            // The chain masks, but this step failed below (a stage's own
            // failure, a broken link below a middle, or a middle refusing
            // while the stage below it still owes a reply): a retryable
            // decline. `BatchAborted` keeps a middle's relay loop driving.
            return Err(TokenWaitFailure::AckedNack(EngineError::BatchAborted(
                format!(
                    "{STAGE_STEP_FAILED_MESSAGE} (downstream stage NACKed this generation; the \
                 pipeline link stays aligned)"
                ),
            )));
        }
        if token < 0 {
            return Err(TokenWaitFailure::Other(EngineError::BatchAborted(
                "downstream stage failed its step and NACKed this generation; the pipeline \
                 link stays aligned"
                    .into(),
            )));
        }
        return Ok(token);
    }
}

// -------- static-KV (NPU) state --------

/// Per-layer port wiring for a stateless static-shape (NPU) shard.
struct StaticKvLayer {
    key_in: String,
    val_in: String,
    key_out: usize,
    val_out: usize,
}

/// Host-side bounded KV ring for the stateless static-shape (NPU) path.
/// The exported IR takes explicit `past_key_values.*` (length `past_len`) +
/// `attention_mask` (length `context = past_len + 1`) + `position_ids`, and
/// returns its primary output (logits for the head stage, hidden_states
/// otherwise) at output index 0, plus `present.*` (length `context`). We hold
/// the KV for the most recent `valid` real tokens left-aligned in
/// `past_len`-slot buffers, feed them each step, and absorb the new token's KV
/// from `present[past_len]`. One ring per stage; in a multi-stage pipeline
/// every stage runs its own ring over its own layers, kept in lockstep by the
/// absolute `position` the first stage carries with each activation.
struct StaticKv {
    past_len: usize,
    /// Leading ring columns the slide never evicts (see
    /// [`crate::packed::KV_SINK`]). Capped at half the window so pinning can
    /// never crowd out the sliding portion.
    sink: usize,
    context: usize,
    kv_heads: usize,
    head_dim: usize,
    elem_bytes: usize,
    kv_dtype: ShimDType,
    /// Resolved primary input port names (cached at build so the per-token
    /// decode loop does no HashMap lookups / string allocs). `ids_in` is set
    /// for the embed stage, `hidden_in` for relay/head stages.
    ids_in: Option<String>,
    hidden_in: Option<String>,
    attn_in: String,
    pos_in: String,
    layers: Vec<StaticKvLayer>,
    key_buf: Vec<Vec<u8>>, // [layer] = kv_heads * past_len * head_dim * elem_bytes
    val_buf: Vec<Vec<u8>>,
    valid: usize, // number of real past tokens currently in the ring
    /// Reusable attention_mask byte buffer (i64 LE, length context*8), rewritten
    /// in place each token to avoid a per-token allocation.
    mask_bytes: Vec<u8>,
}

impl StaticKv {
    fn reset(&mut self) {
        for b in self.key_buf.iter_mut().chain(self.val_buf.iter_mut()) {
            b.iter_mut().for_each(|x| *x = 0);
        }
        self.valid = 0;
    }

    /// Expected byte length of one layer's `present.*` output:
    /// `kv_heads * context * head_dim * elem_bytes`. Used to validate the IR's
    /// output shape/dtype before `absorb_layer` slices it.
    fn present_layer_bytes(&self) -> usize {
        self.kv_heads * self.context * self.head_dim * self.elem_bytes
    }

    /// Set how many real past tokens are visible for a token at absolute
    /// `position`, resetting the ring at the start of a new sequence
    /// (`position == 0`). The window is bounded by `past_len`.
    fn begin_token(&mut self, position: usize) {
        if position == 0 {
            self.reset();
        }
        self.valid = position.min(self.past_len);
    }

    /// Rewrite `mask_bytes` (i64 LE) for the current `valid`: 1 for the `valid`
    /// real past slots (left-aligned) + the current token (slot `past_len`), 0
    /// for the padding past slots in between. Reuses the buffer's capacity.
    /// Exactly `fill_static_mask` with `real == 1` — the decode mask is the
    /// one-token special case of the chunk mask (unit-tested equivalence).
    fn write_mask_bytes(&mut self) {
        let (ctx, past_len, valid) = (self.context, self.past_len, self.valid);
        fill_static_mask(&mut self.mask_bytes, ctx, past_len, valid, 1);
    }

    /// Copy the new token's K/V (slot `past_len` of `present`) into the
    /// layer's ring buffer, appending at `valid` or sliding the window when
    /// full. Selects `key_buf[li]` or `val_buf[li]` internally so callers can
    /// hold `&mut self` without aliasing the buffer field.
    fn absorb_layer(&mut self, li: usize, is_value: bool, present: &[u8]) {
        let (present_ctx, past_len, valid) = (self.context, self.past_len, self.valid);
        self.absorb_one(li, is_value, present, present_ctx, past_len, valid);
    }

    /// Core single-token absorb, parameterized so the seq=1 decode variant
    /// (`present` rows are `context` slots, new token at slot `past_len`) and
    /// the chunked-prefill variant (rows are `present_ctx` slots, token t of
    /// the chunk at slot `past_len + t`) share one slide/append
    /// implementation. `valid_now` is the number of real past tokens visible
    /// to the absorbed token (drives append-at vs slide-drop-oldest).
    fn absorb_one(
        &mut self,
        li: usize,
        is_value: bool,
        present: &[u8],
        present_ctx: usize,
        src_slot: usize,
        valid_now: usize,
    ) {
        // Read scalar fields into locals before borrowing the buffer field,
        // so the mutable buffer borrow stays disjoint from these reads.
        let slot = self.head_dim * self.elem_bytes;
        let present_row = present_ctx * slot; // per-head stride in present
        let buf_row = self.past_len * slot; // per-head stride in the ring
        let full = valid_now >= self.past_len;
        let kv_heads = self.kv_heads;
        let past_len = self.past_len;
        let sink = self.sink;
        let buf: &mut [u8] = if is_value {
            &mut self.val_buf[li]
        } else {
            &mut self.key_buf[li]
        };
        for h in 0..kv_heads {
            let src = h * present_row + src_slot * slot;
            let new = &present[src..src + slot];
            let base = h * buf_row;
            if full {
                // Drop the oldest EVICTABLE entry: the leading `sink` columns
                // are pinned, so the shift starts past them. Without that the
                // slide drops token 0 and attention collapses (see KV_SINK).
                buf.copy_within(base + (sink + 1) * slot..base + buf_row, base + sink * slot);
                let dst = base + (past_len - 1) * slot;
                buf[dst..dst + slot].copy_from_slice(new);
            } else {
                let dst = base + valid_now * slot;
                buf[dst..dst + slot].copy_from_slice(new);
            }
        }
    }

    /// Absorb `real` new tokens' K/V from a chunked-prefill `present` output
    /// (per-head rows of `present_ctx` slots; chunk token t sits at slot
    /// `past_len + t`). SLOT PLACEMENT is byte-for-byte what `real`
    /// sequential seq=1 `absorb_layer` calls at positions
    /// `first_position..+real` would do (unit-tested with identical `present`
    /// bytes), including the slide-drop-oldest once the window fills. Note
    /// this says nothing about the KV *values*: those come from the wide
    /// forward, whose attention only matches per-token stepping while every
    /// row's position stays <= past_len (see `chunk_take`).
    /// Does not mutate `valid` — like `absorb_layer`, callers realign via
    /// `begin_token` before the next inference.
    fn absorb_layer_multi(
        &mut self,
        li: usize,
        is_value: bool,
        present: &[u8],
        present_ctx: usize,
        first_position: usize,
        real: usize,
    ) {
        for t in 0..real {
            let valid_t = (first_position + t).min(self.past_len);
            self.absorb_one(
                li,
                is_value,
                present,
                present_ctx,
                self.past_len + t,
                valid_t,
            );
        }
    }

    /// Write a chunked-prefill attention mask into `buf` (i64 LE,
    /// `prefill_ctx` slots) for the current `valid`. See `fill_static_mask`.
    fn write_prefill_mask(&self, buf: &mut Vec<u8>, prefill_ctx: usize, real: usize) {
        fill_static_mask(buf, prefill_ctx, self.past_len, self.valid, real);
    }
}

/// The one static-path attention-mask writer (i64 LE, `ctx` slots): 1 for the
/// `valid` left-aligned real past slots, 1 for the first `real` slots of the
/// query window (slots `past_len..past_len+real`), 0 elsewhere (past padding
/// + chunk-tail padding). Pad queries' outputs are garbage by construction;
/// they are never absorbed or forwarded, and the causal triangle inside the
/// IR keeps real queries from attending to them. The seq=1 decode mask is the
/// `real == 1, ctx == past_len + 1` case; sharing one writer means a mask
/// semantics change cannot silently diverge the two paths.
///
/// NOTE this exposes ALL `valid` past slots to every query row, so a chunk is
/// only equivalent to per-token seq=1 stepping while every row's absolute
/// position stays <= past_len (past eviction happens between seq=1 steps but
/// cannot happen inside a chunk). Callers enforce that cap (`chunk_take`).
fn fill_static_mask(buf: &mut Vec<u8>, ctx: usize, past_len: usize, valid: usize, real: usize) {
    buf.clear();
    buf.resize(ctx * 8, 0);
    for i in 0..ctx {
        let in_past = i < valid;
        let in_window = i >= past_len && i < past_len + real;
        let v: i64 = if in_past || in_window { 1 } else { 0 };
        buf[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
    }
}

/// Width of the next prefill chunk starting at absolute `position`: bounded
/// by the model's chunk window `c`, the `remaining` prompt tokens, and — the
/// parity cap — the number of rows that keep every query's absolute position
/// <= `past_len`. Beyond that boundary a single chunk-wide mask would let
/// later rows attend to tokens the seq=1 sliding window evicts between steps
/// (see `fill_static_mask`), so callers step the overflow tail one token at a
/// time. Returns 0 when no chunk row fits (position already past the window).
fn chunk_take(c: usize, remaining: usize, position: usize, past_len: usize) -> usize {
    let window = (past_len + 1).saturating_sub(position);
    c.min(remaining).min(window)
}

/// One inference of the static chunked prefill: `take` prompt tokens fed from
/// absolute position `start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefillStep {
    start: i64,
    take: usize,
}

impl PrefillStep {
    /// Two or more rows run through the chunked-prefill model; a single row
    /// steps through the seq=1 decode model.
    fn chunked(self) -> bool {
        self.take >= 2
    }
}

/// The inferences that consume `n_tokens` prompt tokens from absolute
/// position `start` on the static path: chunks of up to `c` rows capped at the
/// KV window ([`chunk_take`]), and a seq=1 step wherever fewer than two rows
/// fit (a one-token remainder, or every row past the window).
fn chunked_prefill_steps(
    c: usize,
    n_tokens: usize,
    start: i64,
    past_len: usize,
) -> Vec<PrefillStep> {
    let mut steps = Vec::new();
    let mut position = start;
    let mut fed = 0usize;
    while fed < n_tokens {
        let take = chunk_take(c, n_tokens - fed, position as usize, past_len);
        let take = if take >= 2 { take } else { 1 };
        steps.push(PrefillStep {
            start: position,
            take,
        });
        position += take as i64;
        fed += take;
    }
    steps
}

/// Primary input of one prefill chunk: prompt ids on the embed stage, hidden
/// rows (`hid` floats per token, row-major) on relay/head stages. Conversion
/// into the IR's dtype happens directly inside the reusable `primary_buf`.
#[derive(Clone, Copy)]
enum ChunkInput<'a> {
    Ids(&'a [i64]),
    Hidden(&'a [f32], usize),
}

/// Byte width of a float output element, for prefix-slicing converted rows.
fn float_elem_bytes(dtype: ShimDType) -> EngineResult<usize> {
    match dtype {
        ShimDType::F16 => Ok(2),
        ShimDType::F32 => Ok(4),
        other => Err(EngineError::Backend(format!(
            "unexpected float output dtype {other:?}"
        ))),
    }
}

/// Chunked-prefill sibling of a stateless static-shape shard: the same stage
/// graph reshaped to a fixed seq=`seq` query window (exported via
/// `--static-prefill-seq`), compiled separately — possibly on a different
/// device (`--prefill-device`, e.g. NPU while `--device CPU` decodes). Both
/// variants take identical `[1, kv_heads, past_len, head_dim]` past tensors
/// (the exporter pins `prefill context = past_len + seq`), so this runtime
/// reads and feeds the SAME host `StaticKv` ring as the decode model: the
/// prefill→decode handoff is zero-cost by construction, and the two devices
/// never hold KV — only weights — so DRAM keeps a single KV copy.
struct StaticPrefill {
    /// The compiled prefill model. `None` while PARKED (`--park-prefill`):
    /// dropping the CompiledModel releases its resident weight copy — the
    /// structural memory cost of the two-model split — between prefills;
    /// `ensure_prefill_loaded` re-creates it from `PrefillReload` on demand.
    /// Wiring, window dims, and buffers persist across park/reload.
    runtime: Option<OvRuntime>,
    /// Fixed query-window width C of the prefill IR.
    seq: usize,
    /// Fixed total context of the prefill IR (= ring past_len + seq).
    context: usize,
    ids_in: Option<String>,
    hidden_in: Option<String>,
    attn_in: String,
    pos_in: String,
    layers: Vec<StaticKvLayer>,
    /// Reusable buffers (mask: i64 LE context*8; primary: padded chunk input;
    /// pos: i64 LE seq*8) so the chunk loop does no per-chunk allocation.
    mask_bytes: Vec<u8>,
    primary_buf: Vec<u8>,
    pos_buf: Vec<u8>,
}

/// Everything needed to re-create a parked prefill compilation: the variant's
/// IR path, its device, and the plugin properties the original compile used
/// (CACHE_DIR etc., so a reload hits the OV blob/UMD cache instead of a cold
/// compile). `blob` short-circuits the reload to an AOT blob import.
struct PrefillReload {
    xml: String,
    device: String,
    plugin_entries: Vec<(String, String)>,
    blob: Option<String>,
}

/// Path of a precompiled AOT blob to IMPORT instead of compiling, when the
/// target device is the NPU and a `.blob` sibling of the IR exists (same
/// basename: `openvino_model.xml` → `openvino_model.blob`). Blobs come from
/// `ov::CompiledModel::export_model` — typically cross-compiled on a big-RAM
/// host with `NPU_PLATFORM` set — and importing skips the NPU compiler's
/// ~6–9×-INT4-bytes host-RAM transient entirely (measured ~7 s / no visible
/// RAM movement for an 8B variant, vs a >23 GB on-box compile). NPU only:
/// blobs are device- and driver-specific, and CPU/GPU compiles are cheap.
fn npu_aot_blob(xml_path: &std::path::Path, device: &str) -> Option<std::path::PathBuf> {
    if !device.trim().to_ascii_uppercase().starts_with("NPU") {
        return None;
    }
    let blob = xml_path.with_extension("blob");
    if !blob.exists() {
        return None;
    }
    // Refuse a blob older than its IR: silently serving a stale compile's
    // weights is the worst failure mode. The fallthrough recompiles (slow,
    // and on small-RAM boxes possibly OOM) — but loudly and correctly.
    match (
        blob.metadata().and_then(|m| m.modified()),
        xml_path.metadata().and_then(|m| m.modified()),
    ) {
        (Ok(bm), Ok(xm)) if bm < xm => {
            tracing::error!(
                blob = %blob.display(),
                "AOT blob is OLDER than its IR — ignoring it (re-export or delete \
                 the stale blob); falling back to on-box compile"
            );
            return None;
        }
        (Ok(_), Ok(_)) => {}
        // Could not read both mtimes (unsupported FS, a TOCTOU delete after the
        // exists() check, permissions): the freshness guard cannot run. Import
        // the blob rather than force a needless recompile, but do NOT do it
        // silently — an unverified stale blob imports and infers wrong tokens
        // at a clean 200 OK, exactly the failure mode the guard exists to catch.
        _ => tracing::warn!(
            blob = %blob.display(),
            "AOT blob freshness could not be verified (IR/blob mtime unavailable); \
             importing it unchecked — validate the blob with a real inference at deploy"
        ),
    }
    Some(blob)
}

/// Plugin config for a blob import: the compile-time properties minus
/// CACHE_DIR (an import never writes the compile cache, and core-level cache
/// properties on `import_model` risk an unsupported-property error).
fn import_plugin(plugin: &PluginConfig) -> PluginConfig {
    let mut p = plugin.clone();
    p.entries.retain(|(k, _)| k != "CACHE_DIR");
    p
}

// -------- Engine --------

struct ActiveTask {
    task: GenerationTask,
    prompt_ids: Vec<i64>,
    generated: Vec<i32>,
    /// Bytes already handed to the client. Not the decoded text: the delta is
    /// computed by `advance_emitted`, which holds back an unresolved
    /// replacement-char run and re-anchors if the decode diverges.
    emitted: Vec<u8>,
    prefilled: bool,
    last_token: i32,
    /// Issue-34: number of leading prompt tokens already warm in the OV state (restored from a
    /// pulled/cached KV blob). The prefill feeds only `prompt_ids[warm_prefix..]`. 0 ⇒ cold (full
    /// prefill), so the default path is unchanged.
    warm_prefix: usize,
    /// Option B: how many leading entries of `generated` are the resume seed.
    /// The kv_coord capture key must SKIP them — `prompt_ids` already carries
    /// the resume ids (appended before prefill), so counting the seed again
    /// would key the blob at an inflated depth that never matches the real
    /// fed sequence (dist_spec fixed the same defect; this mirrors it).
    resume_seed_len: usize,
    /// Wall-clock when the task became active. Used to compute the
    /// final tok/s the engine prints in its `task done` log line.
    started: std::time::Instant,
    /// Cumulative time inside `run_first` (stage_0 compute + read).
    t_alpha_compute: std::time::Duration,
    /// Cumulative time inside `send_hidden_downstream` +
    /// `recv_token_from_downstream` — i.e. wire send + downstream wait + recv.
    t_wire: std::time::Duration,
    /// Wall-clock spent in the prefill phase (whole-prompt consumption up to
    /// and including the first generated token). TTFT proxy for the task-done
    /// log; also splits decode tok/s out of the blended rate.
    t_prefill: std::time::Duration,
    /// Whether a control ack was still owed on the downstream link when this task became active:
    /// the downstream was then still busy with an earlier frame, so this turn's prefill time is
    /// not a clean cold-cost sample.
    #[cfg(feature = "kv_coord")]
    acks_owed_at_start: bool,
    /// The grammar matcher of a structured-output task, advanced over every
    /// token in `generated`. `None` for every other task (unmasked path).
    grammar: Option<GrammarMask>,
    /// The task warm-resumed a multi-stage chain (RESTORE) and no masked step
    /// has confirmed the chain consumed that warm state yet. A failed masked
    /// step then ABORTs the chain (see `settle_warm_resume`).
    warm_unconfirmed: bool,
}

/// A queued task with its grammar compiled at submit.
struct PendingTask {
    task: GenerationTask,
    grammar: Option<CompiledGrammar>,
}

pub struct OvRuntimeEngine {
    spec: ShardSpec,
    runtime: OvRuntime,
    rotary: Rotary,
    hidden_size: usize,
    tokenizer: Option<Arc<Tokenizer>>,
    /// The model's window, which `submit` refuses a longer prompt against on a stateful export.
    prompt_window: Option<u32>,
    /// Tool-call marker tokens decoded as text (Gemma 4); empty for other
    /// vocabularies or without a tokenizer. See `decode_keep`.
    tool_markers: Vec<(u32, String)>,
    /// All EOS token ids configured for the model. Generation stops on
    /// the first token that matches ANY of these. See `lookup_eos`.
    eos_token_ids: Vec<u32>,
    /// Builds structured-output grammars for this tokenizer (first stage);
    /// `Err` holds why it couldn't be built (structured-output tasks are then
    /// refused).
    grammar_factory: structured::LazyGrammarFactory,
    upstream: Option<Arc<tokio::sync::Mutex<ActivationServer>>>,
    downstream: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
    runtime_handle: tokio::runtime::Handle,
    position: i64,
    input_names: Vec<String>,
    /// Map of canonical name (e.g. "input_ids", "attention_mask") to the
    /// IR's primary port name. Resolved at engine build time via the
    /// alias lookup (the IR's primary name is sometimes an internal
    /// node id, not the canonical name). Empty for v3 IRs.
    canonical_inputs: std::collections::HashMap<String, String>,
    pending: Vec<PendingTask>,
    active: Option<ActiveTask>,
    /// `--packed-slots`: multi-slot packed decode state (own compiled variant,
    /// per-slot KV regions, slot table). Mutually exclusive with `static_kv`
    /// single-task decode; when set, `step_first` dispatches to the packed path.
    packed: Option<crate::packed_exec::PackedState>,
    /// Set for stateless static-shape (NPU) shards; drives the host-side
    /// bounded-KV decode path instead of OV internal state.
    static_kv: Option<StaticKv>,
    /// Chunked-prefill variant (static path only): a second compiled model —
    /// possibly on a different device — that consumes the prompt `seq` tokens
    /// per inference, sharing `static_kv`'s ring with the decode model.
    prefill: Option<StaticPrefill>,
    /// `--park-prefill`: drop the prefill CompiledModel after each task's
    /// prefill phase (freeing its resident weight copy) and re-create it on
    /// the next prefill. Trades a per-task reload for ~1× steady-state
    /// weight residency between requests.
    park_prefill: bool,
    /// Reload source for a parked prefill model.
    prefill_reload: Option<PrefillReload>,
    step_warn: StepWarnLimiter,
    /// Packed path only: armed the first time a packed batch dies of this
    /// stage's own dead downstream socket. Once armed, `submit` and
    /// `step_first_packed` refuse work immediately instead of serving
    /// guaranteed failures for the life of the process. See [`WireDeadLatch`].
    wire_dead: WireDeadLatch,
    /// Per-hop sequence echo (token desync guard). Token frames carry no task
    /// id, so a LATE orphaned token from a slow/recovering downstream would be
    /// read by the next request → silent off-by-one token desync. Each stage
    /// stamps a monotonic seq on the hidden it sends downstream and the
    /// neighbor echoes it on the token; a mismatched echo is discarded.
    ///
    /// `awaiting_token_seq`: seq stamped on the LAST hidden sent downstream —
    /// PRE-incremented per send, so it doubles as the next seq to stamp. The
    /// token echo must equal it or the token is a stale orphan. Monotonic for
    /// the engine's lifetime (never reset on cancel/reset_state) so a re-formed
    /// generation cannot collide with an orphan of the old one.
    ///
    /// Pre-incrementing also means the first stamped seq is 1, never 0, so a
    /// zero echo — the value a foreign or zero-filled frame decodes to — cannot
    /// match the virgin state of a link that has not sent anything yet.
    awaiting_token_seq: u32,
    /// Seq read from the upstream hidden, echoed back on the token this stage
    /// sends upstream. `None` until a hidden has actually been received:
    /// "you may only echo a seq you were given" is then enforced by the type
    /// rather than by a zero that is indistinguishable from a real seq 0.
    inbound_seq: Option<u32>,
    /// Relay ranks only: consecutive token-wait TIMEOUTS on the downstream
    /// link. Reset by any answer at all (a token, a NACK, even a malformed
    /// frame). Drives `escalate_if_downstream_is_gone`.
    consecutive_token_timeouts: u32,
    /// Control acks the downstream link still owes: each CAPTURE/RESTORE/ABORT ack wait that
    /// timed out leaves one ack in flight, and the next read on the link skips it when it arrives
    /// late. See `skip_late_control_ack`.
    control_acks_owed: OwedAcks,
    /// Head only: whether the downstream chain acknowledges masked
    /// (structured-output) steps, and the latch that refuses them when it
    /// doesn't. See [`MaskLink`].
    mask_link: MaskLink,
    /// Relay ranks: the last token mask decoded from the upstream, which a
    /// repeat marker stands for. Cleared when a re-attach replaces the
    /// upstream (a new connection).
    mask_recv: MaskRecvCache,
    /// How long the head waits for the answer to a mask-support probe;
    /// middles wait their share of it ([`probe_wait_budget`]).
    mask_probe_timeout: Duration,
    /// Issue-34 Option C: opaque KV blob cache + NEGOTIATE/GET offers for the coordination plane.
    #[cfg(feature = "kv_coord")]
    kv: crate::kv_coordination::OvKvCache,
    /// Issue-34 Option C: lock-free holder mirror of `kv` — the capture sites write both, and
    /// `kv_holder()` hands this out so a busy engine answers pulls without contending the engine lock.
    #[cfg(feature = "kv_coord")]
    kv_share: crate::kv_coordination::SharedKvCache,
    /// Issue-34 plane warm-resume: mailbox the plane's commit parks a pulled slice in. Drained from the
    /// `OPCODE_RESTORE` arm — its lock is independent of the engine lock, which is what lets the commit
    /// path deposit while this engine is mid-`step()`.
    #[cfg(feature = "kv_coord")]
    kv_handoff: std::sync::Arc<crate::kv_coordination::KvHandoffMailbox>,
    /// Issue-34 consume: set by a `RESTORE` control frame; suppresses the next prefill's implicit
    /// `reset_state` (this worker's KV is already warm). Cleared by that prefill or by `ABORT`.
    #[cfg(feature = "kv_coord")]
    kv_warm_pending: bool,
    /// Issue-34 plane-restore MODE, read once from `CASCADIA_KV_PLANE_RESTORE` at build. Since the
    /// plane arm moved in-band (`drain_kv_handoff` under `OPCODE_RESTORE`) the chain verdict is binding
    /// in both modes, so this only labels the mode in the warm-resume logs the cert greps.
    #[cfg(feature = "kv_coord")]
    plane_restore: bool,
    /// Head: smoothed downstream link rate (bytes/s), measured by RESTORE frames that carried a
    /// slice of at least `LINK_RATE_MIN_FRAME_BYTES`. One side of the warm-or-cold choice.
    #[cfg(feature = "kv_coord")]
    restore_link_rate: LinkRate,
    /// Head: smoothed cold prefill cost (ms per prompt token), measured by fully cold turns of at
    /// least `COLD_COST_MIN_PROMPT_TOKENS` tokens. The other side of the warm-or-cold choice.
    #[cfg(feature = "kv_coord")]
    cold_prefill_cost: ColdCost,
    /// A `set_state_blob` has been applied to `runtime` and not yet scrubbed by a
    /// rebuild. Makes the next cold clear (`clear_ov_state`) rebuild the request
    /// instead of the cheap reset that cannot clear restored state. Set by every
    /// warm-restore site (head admission, the RESTORE arm, the plane apply);
    /// only ever true in `kv_coord` builds.
    state_restored: bool,
}

impl OvRuntimeEngine {
    /// True if the loaded IR uses v5+ canonical inputs (attention_mask +
    /// position_ids) instead of legacy v3 (cos + sin). Determined from
    /// the alias-resolved canonical_inputs map populated at build time.
    fn is_v5_layout(&self) -> bool {
        self.canonical_inputs.contains_key("attention_mask")
            && self.canonical_inputs.contains_key("position_ids")
    }

    /// Resolve a canonical input name to the IR's primary port name.
    fn input_named(&self, canonical: &str) -> Option<&str> {
        self.canonical_inputs.get(canonical).map(|s| s.as_str())
    }

    fn build_feed_first(&mut self, input_ids: &[i64], position: i64) -> EngineResult<()> {
        if self.is_v5_layout() {
            return self.build_feed_first_v5(input_ids, position);
        }
        let seq_len = input_ids.len();
        let (cos, sin) = self.rotary.compute(position, seq_len);
        // v3 inputs are positional: (input_ids|hs, cos, sin).
        let names = &self.input_names;
        if names.len() < 3 {
            return Err(EngineError::Backend(format!(
                "shard expected >=3 inputs, got {}: {:?}",
                names.len(),
                names
            )));
        }
        // input_ids (i64, [1, seq_len])
        let bytes = i64_to_bytes(input_ids);
        self.runtime
            .set_input(&names[0], ShimDType::I64, &[1, seq_len], &bytes)
            .map_err(map_ov_err)?;
        // cos (f16, [1, seq_len, head_dim]) — v3 shards exported with
        // default_dtype=fp16 so the cos/sin graph inputs are f16. The
        // OV GPU plugin won't auto-cast f32 inputs to an f16 port.
        let cos_bytes = f32_to_f16_bytes(&cos);
        self.runtime
            .set_input(
                &names[1],
                ShimDType::F16,
                &[1, seq_len, self.rotary.head_dim()],
                &cos_bytes,
            )
            .map_err(map_ov_err)?;
        // sin (f16, [1, seq_len, head_dim])
        let sin_bytes = f32_to_f16_bytes(&sin);
        self.runtime
            .set_input(
                &names[2],
                ShimDType::F16,
                &[1, seq_len, self.rotary.head_dim()],
                &sin_bytes,
            )
            .map_err(map_ov_err)?;
        Ok(())
    }

    fn build_feed_first_v5(&mut self, input_ids: &[i64], position: i64) -> EngineResult<()> {
        let seq_len = input_ids.len();
        let total = position as usize + seq_len;
        let attn = vec![1i64; total];
        let pos: Vec<i64> = (position..position + seq_len as i64).collect();

        let in_ids = self
            .input_named("input_ids")
            .ok_or_else(|| EngineError::Backend("v5 IR missing input_ids".into()))?
            .to_string();
        let in_attn = self
            .input_named("attention_mask")
            .ok_or_else(|| EngineError::Backend("v5 IR missing attention_mask".into()))?
            .to_string();
        let in_pos = self
            .input_named("position_ids")
            .ok_or_else(|| EngineError::Backend("v5 IR missing position_ids".into()))?
            .to_string();
        let in_beam = self.input_named("beam_idx").map(|s| s.to_string());

        self.runtime
            .set_input(
                &in_ids,
                ShimDType::I64,
                &[1, seq_len],
                &i64_to_bytes(input_ids),
            )
            .map_err(map_ov_err)?;
        self.runtime
            .set_input(&in_attn, ShimDType::I64, &[1, total], &i64_to_bytes(&attn))
            .map_err(map_ov_err)?;
        self.runtime
            .set_input(&in_pos, ShimDType::I64, &[1, seq_len], &i64_to_bytes(&pos))
            .map_err(map_ov_err)?;
        if let Some(beam) = in_beam {
            self.runtime
                .set_input(&beam, ShimDType::I32, &[1], &0i32.to_le_bytes())
                .map_err(map_ov_err)?;
        }
        Ok(())
    }

    fn build_feed_relay(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
    ) -> EngineResult<()> {
        if self.is_v5_layout() {
            return self.build_feed_relay_v5(hidden, shape, position);
        }
        let seq_len = shape[1];
        let (cos, sin) = self.rotary.compute(position, seq_len);
        let names = &self.input_names;
        if names.len() < 3 {
            return Err(EngineError::Backend(format!(
                "shard expected >=3 inputs, got {}: {:?}",
                names.len(),
                names
            )));
        }
        // hidden_states (f16) — same reason as cos/sin above
        let hs_bytes = f32_to_f16_bytes(hidden);
        self.runtime
            .set_input(&names[0], ShimDType::F16, &shape, &hs_bytes)
            .map_err(map_ov_err)?;
        let cos_bytes = f32_to_f16_bytes(&cos);
        self.runtime
            .set_input(
                &names[1],
                ShimDType::F16,
                &[1, seq_len, self.rotary.head_dim()],
                &cos_bytes,
            )
            .map_err(map_ov_err)?;
        let sin_bytes = f32_to_f16_bytes(&sin);
        self.runtime
            .set_input(
                &names[2],
                ShimDType::F16,
                &[1, seq_len, self.rotary.head_dim()],
                &sin_bytes,
            )
            .map_err(map_ov_err)?;
        Ok(())
    }

    fn build_feed_relay_v5(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
    ) -> EngineResult<()> {
        let seq_len = shape[1];
        let total = position as usize + seq_len;
        let attn = vec![1i64; total];
        let pos: Vec<i64> = (position..position + seq_len as i64).collect();

        let in_hs = self
            .input_named("hidden_states")
            .ok_or_else(|| EngineError::Backend("v5 IR missing hidden_states".into()))?
            .to_string();
        let in_attn = self
            .input_named("attention_mask")
            .ok_or_else(|| EngineError::Backend("v5 IR missing attention_mask".into()))?
            .to_string();
        let in_pos = self
            .input_named("position_ids")
            .ok_or_else(|| EngineError::Backend("v5 IR missing position_ids".into()))?
            .to_string();
        let in_beam = self.input_named("beam_idx").map(|s| s.to_string());

        let hs_bytes = f32_to_f16_bytes(hidden);
        self.runtime
            .set_input(&in_hs, ShimDType::F16, &shape, &hs_bytes)
            .map_err(map_ov_err)?;
        self.runtime
            .set_input(&in_attn, ShimDType::I64, &[1, total], &i64_to_bytes(&attn))
            .map_err(map_ov_err)?;
        self.runtime
            .set_input(&in_pos, ShimDType::I64, &[1, seq_len], &i64_to_bytes(&pos))
            .map_err(map_ov_err)?;
        if let Some(beam) = in_beam {
            self.runtime
                .set_input(&beam, ShimDType::I32, &[1], &0i32.to_le_bytes())
                .map_err(map_ov_err)?;
        }
        Ok(())
    }

    fn run_first(
        &mut self,
        input_ids: &[i64],
        position: i64,
    ) -> EngineResult<(Vec<f32>, Vec<usize>)> {
        // Stateless static (NPU): feed one token id + the host-side KV ring.
        // The caller loops one token at a time (static_seq == 1).
        if self.static_kv.is_some() {
            if input_ids.len() != 1 {
                return Err(EngineError::Backend(format!(
                    "static shard processes one token per step, got {}",
                    input_ids.len()
                )));
            }
            let (dtype, shape, bytes) = self.static_infer(
                false,
                ShimDType::I64,
                &[1, 1],
                &i64_to_bytes(input_ids),
                position,
            )?;
            return Ok((bytes_to_f32(dtype, &bytes)?, shape));
        }
        self.build_feed_first(input_ids, position)?;
        self.runtime.infer().map_err(map_ov_err)?;
        let (dtype, shape, bytes) = self.runtime.output(0).map_err(map_ov_err)?;
        Ok((bytes_to_f32(dtype, &bytes)?, shape))
    }

    fn run_relay(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
    ) -> EngineResult<(Vec<f32>, Vec<usize>)> {
        // Stateless static (NPU): feed the upstream hidden state + the
        // host-side KV ring for this stage's layers. A multi-token frame is a
        // prefill chunk from a chunk-capable upstream stage.
        if self.static_kv.is_some() {
            if shape[1] > 1 {
                return self.run_relay_chunk(hidden, shape, position);
            }
            let hs_bytes = f32_to_f16_bytes(hidden);
            let (dtype, out_shape, bytes) =
                self.static_infer(true, ShimDType::F16, &shape, &hs_bytes, position)?;
            return Ok((bytes_to_f32(dtype, &bytes)?, out_shape));
        }
        self.build_feed_relay(hidden, shape, position)?;
        self.runtime.infer().map_err(map_ov_err)?;
        let (dtype, out_shape, bytes) = self.runtime.output(0).map_err(map_ov_err)?;
        Ok((bytes_to_f32(dtype, &bytes)?, out_shape))
    }

    /// Relay/head handling of a multi-token prefill chunk `[1, r, hidden]` on
    /// the static path. With a chunked-prefill variant compiled, wide
    /// inferences cover the chunk (weights stream once per window) — an
    /// oversized incoming frame (an upstream stage exported with a wider
    /// `--static-prefill-seq`) is consumed in sub-chunks of this stage's own
    /// window rather than erroring. Without a variant, or when any row would
    /// sit past the KV window (`chunk_take` parity cap — only an uncapped /
    /// older sender produces such a frame), fall back to r sequential seq=1
    /// inferences: same math and ring state, just unamortized. A middle stage
    /// returns exactly the r real rows (`[1, r, X]`; pad-query garbage never
    /// leaves the stage); the head stage returns only the LAST real row
    /// (`[1, 1, X]`) since its caller argmaxes that row alone — skipping the
    /// conversion of r-1 unused vocab-wide rows. Either way the ring has
    /// absorbed r tokens and the 1-frame-in / 1-reply-out flow holds.
    fn run_relay_chunk(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
    ) -> EngineResult<(Vec<f32>, Vec<usize>)> {
        let r = shape[1];
        let h = shape[2];
        if h == 0 || hidden.len() != shape[0] * r * h {
            return Err(EngineError::Backend(format!(
                "chunk hidden len {} does not match shape {shape:?}",
                hidden.len()
            )));
        }
        let is_head = self.spec.is_last_stage;
        let past_len = self.static_kv.as_ref().map(|sk| sk.past_len).unwrap_or(0);
        let in_window = (position as usize).saturating_add(r) <= past_len + 1;
        let pf_seq = self.prefill.as_ref().map(|p| p.seq);

        if let (Some(pf_seq), true) = (pf_seq, in_window) {
            self.ensure_prefill_loaded()?;
            let mut rows: Vec<f32> = Vec::new();
            let mut x_out = 0usize;
            let mut off = 0usize;
            while off < r {
                let take = pf_seq.min(r - off);
                let final_sub = off + take == r;
                // Head stage: only the final sub-chunk's last row is ever
                // read — skip the whole-[1,C,vocab] output copy otherwise.
                let want = !is_head || final_sub;
                let (dt, oshape, bytes) = self.static_infer_chunk(
                    ChunkInput::Hidden(&hidden[off * h..(off + take) * h], h),
                    take,
                    position + off as i64,
                    want,
                )?;
                if want {
                    let x = *oshape.last().unwrap_or(&0);
                    let sz = float_elem_bytes(dt)?;
                    if x == 0 || bytes.len() < take * x * sz {
                        return Err(EngineError::Backend(format!(
                            "prefill chunk output too small: len {} shape {oshape:?} take {take}",
                            bytes.len()
                        )));
                    }
                    if is_head {
                        rows = bytes_to_f32(dt, &bytes[(take - 1) * x * sz..take * x * sz])?;
                    } else {
                        // Convert only the real rows — pads never leave.
                        rows.extend(bytes_to_f32(dt, &bytes[..take * x * sz])?);
                    }
                    x_out = x;
                }
                off += take;
            }
            let out_shape = if is_head {
                vec![1, 1, x_out]
            } else {
                vec![1, r, x_out]
            };
            return Ok((rows, out_shape));
        }

        // Fallback: no prefill variant on this stage, or an over-window frame
        // — consume the chunk one token at a time through the seq=1 decode
        // model (exact sliding-window semantics).
        let mut rows: Vec<f32> = Vec::new();
        let mut x = 0usize;
        for t in 0..r {
            let row = f32_to_f16_bytes(&hidden[t * h..(t + 1) * h]);
            let (dt, os, by) =
                self.static_infer(true, ShimDType::F16, &[1, 1, h], &row, position + t as i64)?;
            x = *os.last().unwrap_or(&0);
            if x == 0 || by.len() < x * float_elem_bytes(dt)? {
                return Err(EngineError::Backend(format!(
                    "static output too small: len {} shape {os:?}",
                    by.len()
                )));
            }
            let o = bytes_to_f32(dt, &by)?;
            if is_head {
                // Only the final token's row is read by step_last's argmax.
                if t == r - 1 {
                    rows = o[o.len() - x..].to_vec();
                }
            } else {
                if rows.is_empty() {
                    rows.reserve_exact(r * x);
                }
                rows.extend_from_slice(&o[o.len() - x..]);
            }
        }
        let out_shape = if is_head {
            vec![1, 1, x]
        } else {
            vec![1, r, x]
        };
        Ok((rows, out_shape))
    }

    /// Chunked-prefill first-stage inference: `chunk` prompt ids in one wide
    /// forward on the prefill runtime. With `want_output`, returns ONLY the
    /// real rows (`[1, take, X]` — pads are dropped before conversion); a
    /// single-stage engine passes `want_output = false` for non-final chunks,
    /// whose logits nothing reads.
    fn run_first_chunk(
        &mut self,
        chunk: &[i64],
        position: i64,
        want_output: bool,
    ) -> EngineResult<(Vec<f32>, Vec<usize>)> {
        let take = chunk.len();
        debug!(take, position, "first-stage chunk: infer start");
        let (dtype, shape, bytes) =
            self.static_infer_chunk(ChunkInput::Ids(chunk), take, position, want_output)?;
        debug!(take, position, "first-stage chunk: infer+absorb done");
        if !want_output {
            return Ok((Vec::new(), Vec::new()));
        }
        let x = *shape.last().unwrap_or(&0);
        let sz = float_elem_bytes(dtype)?;
        if x == 0 || bytes.len() < take * x * sz {
            return Err(EngineError::Backend(format!(
                "prefill chunk output too small: len {} shape {shape:?} take {take}",
                bytes.len()
            )));
        }
        Ok((
            bytes_to_f32(dtype, &bytes[..take * x * sz])?,
            vec![1, take, x],
        ))
    }

    fn block_on<F: std::future::Future>(&self, f: F) -> F::Output {
        // The runner's ChunkStream::poll_next is itself an async fn —
        // calling block_on inside an async context panics with "Cannot
        // start a runtime from within a runtime". Use the same
        // dispatch the dist_spec engine uses (block_in_place when on
        // the async worker thread, naked block_on when on a
        // spawn_blocking thread or off-runtime).
        crate::dist_spec::run_async_pub(&self.runtime_handle, f)
    }

    fn send_hidden_downstream(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
        mask: Option<&[u32]>,
    ) -> EngineResult<()> {
        debug!(?shape, position, "downstream send: start");
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        let (seq, pos, hid) = self.stamp_hidden(hidden, shape, position);
        let handle = self.runtime_handle.clone();
        crate::dist_spec::run_async_pub(
            &handle,
            send_hidden_frames_cached(&downstream, seq, pos, mask, &mut self.mask_link.send, hid),
        )
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        debug!(position, "downstream send: done");
        Ok(())
    }

    /// Send a mask-support probe downstream with the next seq: position 0
    /// on a static link, a one-row hidden of zeros. Nothing runs.
    fn send_probe_downstream(&mut self) -> EngineResult<()> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        self.awaiting_token_seq = self.awaiting_token_seq.wrapping_add(1);
        let seq = self.awaiting_token_seq;
        let pos = self.static_kv.is_some().then_some(0);
        let handle = self.runtime_handle.clone();
        crate::dist_spec::run_async_pub(
            &handle,
            send_probe_frames(&downstream, seq, pos, self.hidden_size),
        )
        .map_err(|e| EngineError::Backend(e.to_string()))
    }

    /// Head: probe the link for mask support before a structured-output
    /// task's first masked step on a link without evidence (see
    /// [`probe_exchange`]). `Err` is the task's error.
    fn probe_downstream(&mut self) -> EngineResult<()> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        self.awaiting_token_seq = self.awaiting_token_seq.wrapping_add(1);
        let seq = self.awaiting_token_seq;
        let pos = self.static_kv.is_some().then_some(0);
        let budget = probe_wait_budget(self.mask_probe_timeout, &self.spec);
        let t0 = std::time::Instant::now();
        let handle = self.runtime_handle.clone();
        let verdict = crate::dist_spec::run_async_pub(
            &handle,
            probe_exchange(
                &downstream,
                seq,
                pos,
                self.hidden_size,
                budget,
                &self.control_acks_owed,
                &mut self.mask_link,
            ),
        );
        info!(
            ok = verdict.is_ok(),
            took_ms = t0.elapsed().as_millis() as u64,
            "structured output: mask-support probe answered"
        );
        verdict
    }

    /// The next activation's seq, static position and hidden frame.
    fn stamp_hidden(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
    ) -> (u32, Option<i64>, WireTensor) {
        // Stamp the monotonic per-link seq this stage expects the downstream
        // neighbor to echo back on the token (so a late orphan is detectable).
        self.awaiting_token_seq = self.awaiting_token_seq.wrapping_add(1);
        let seq = self.awaiting_token_seq;
        let mut wire_shape = [1u32; MAX_RANK];
        for (i, d) in shape.iter().enumerate().take(MAX_RANK) {
            wire_shape[i] = *d as u32;
        }
        let hid = WireTensor::new(WireDType::F16, wire_shape, f32_to_f16_bytes(hidden));
        // Static (NPU) shards need the absolute position downstream so each
        // stage can reset its ring at position 0 and align the visible-past
        // count. The wire shape has only MAX_RANK=3 dims (all used by
        // [1,1,hidden]) and the transport requires payload_len == shape*dtype,
        // so it cannot ride in the hidden tensor — it travels in the lead frame
        // alongside the seq. Wire order: [lead] [hidden], where lead is
        // [seq] (stateful) or [seq, position] (static);
        // recv_hidden_from_upstream mirrors it.
        let pos = self.static_kv.is_some().then_some(position);
        (seq, pos, hid)
    }

    /// `prefill` widens the wait: the reply is owed only after every remaining
    /// stage has run multi-token inference, so the budget scales with the
    /// frame's token count and the pipeline depth (see `token_recv_deadline`).
    fn recv_token_from_downstream(&mut self, prefill: bool) -> EngineResult<i32> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        // #40. This wait was ALREADY deadlined before the bounded recv landed —
        // it used `recv_reply`/`recv_reply_prefill`, whose frame-start runs
        // under `recv_timeout`. What it was not is SURVIVABLE: a reply timeout
        // surfaced as "recv_exact timed out", which both
        // `recv_error_is_connection_fatal` and `EngineError::is_connection_fatal`
        // read as fatal, so the transport dropped the socket — and
        // `ActivationClient` dials once, at startup, with nothing to re-dial it.
        // A head that timed out on an orphaned token wait (its chain re-formed
        // under it after a rank restart) therefore lost its downstream for the
        // life of the process and answered every later request `NotConnected`.
        //
        // So the fix here is the CLASSIFICATION, not the bound: elapsing at the
        // frame start consumes zero bytes (cancel-safe read), leaves the socket
        // aligned, and returns a retryable error, so the caller releases the
        // engine lock and the next request serves on the re-formed chain.
        //
        // Keeping the socket is what admits a late orphan token, which the
        // per-hop seq echo then discards — without it that token would be read
        // as the NEXT request's and silently desync the stream.
        //
        // Unlike the idle-between-requests wait in `recv_hidden_from_upstream`,
        // this one has a real deadline: an active generation owes a token.
        self.wait_token(&downstream, prefill, false)
            .map_err(TokenWaitFailure::into_error)
    }

    /// The bounded, socket-keeping token wait behind every downstream reply;
    /// `masked` when the step carried a token mask. A late acknowledged reply
    /// discarded as stale proves the chain masks, so it clears the latch.
    fn wait_token(
        &mut self,
        downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
        prefill: bool,
        masked: bool,
    ) -> Result<i32, TokenWaitFailure> {
        let awaiting = self.awaiting_token_seq;
        let budget = token_wait_budget(
            cascadia_transport::recv_timeout(),
            prefill,
            masked,
            &self.spec,
        );
        let handle = self.runtime_handle.clone();
        crate::dist_spec::run_async_pub(
            &handle,
            wait_token_reply(
                downstream,
                awaiting,
                budget,
                masked,
                &self.control_acks_owed,
                &mut self.consecutive_token_timeouts,
                &mut self.mask_link,
            ),
        )
    }

    /// Head, multi-stage: send one step's hidden rows downstream and take back
    /// the tail's token. A structured-output task's masked step carries its
    /// token mask and needs an acknowledged reply (see [`MaskLink::verdict`]);
    /// every other step is today's exchange, frame for frame.
    fn exchange_downstream(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
        last_row_position: i64,
        prefill: bool,
    ) -> EngineResult<i32> {
        let words = step_mask_words(
            self.active.as_mut(),
            &self.grammar_factory,
            &self.mask_link,
            last_row_position,
            std::time::Instant::now(),
        )?;
        let Some(words) = words else {
            self.send_hidden_downstream(hidden, shape, position, None)?;
            return self.recv_token_from_downstream(prefill);
        };
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        let (seq, pos, hid) = self.stamp_hidden(hidden, shape, position);
        let budget = token_wait_budget(
            cascadia_transport::recv_timeout(),
            prefill,
            true,
            &self.spec,
        );
        let handle = self.runtime_handle.clone();
        let reply = crate::dist_spec::run_async_pub(
            &handle,
            masked_exchange(
                &downstream,
                seq,
                pos,
                &words,
                hid,
                budget,
                &self.control_acks_owed,
                &mut self.consecutive_token_timeouts,
                &mut self.mask_link,
            ),
        );
        self.settle_warm_resume(reply.is_ok());
        reply
    }

    /// After a task's first masked step on a warm-resumed (RESTOREd) chain:
    /// success confirms the chain consumed its warm state; a failure ABORTs the
    /// chain, because a stage that rejected the masked frame (an older build)
    /// is still armed warm and would prefill the next request on stale KV.
    fn settle_warm_resume(&mut self, ok: bool) {
        let abort = warm_abort_needed(self.active.as_mut(), ok);
        #[cfg(feature = "kv_coord")]
        if abort {
            warn!("ov-runtime: masked step failed on a warm-resumed chain; ABORTing downstream");
            if let Err(e) = self.send_abort_downstream() {
                error!(
                    error = %e,
                    "ov-runtime: ABORT after a failed masked step failed; downstream ranks may \
                     stay armed warm"
                );
            }
        }
        #[cfg(not(feature = "kv_coord"))]
        let _ = abort;
    }

    /// The upstream's next activation, decoded: hidden rows, their shape,
    /// the static position, and the token mask of a masked step
    /// ([`MaskMiss`] for a repeat marker this stage has no mask for), or a
    /// mask-support probe.
    fn recv_hidden_from_upstream(&mut self) -> EngineResult<UpstreamStep> {
        // Wire order is [lead] [hidden] (see send_hidden_frames), where lead is
        // [seq] or [seq, position]. The LEAD frame's wait is lenient
        // (idle-between-requests); the hidden that must follow it is deadlined,
        // and the bounded token deadline lives on the active wait downstream.
        //
        // `recv_hidden_frames` yields no hidden for a bare I8 KV control frame:
        // handle it and wait again, since the upstream still owes an activation.
        let want_pos = self.static_kv.is_some();
        // Re-iterates only on the kv_coord control-frame path; without kv_coord that
        // branch is compiled out and the body runs exactly once.
        #[cfg_attr(not(feature = "kv_coord"), allow(clippy::never_loop))]
        loop {
            let upstream = self
                .upstream
                .clone()
                .ok_or_else(|| EngineError::Backend("no upstream".into()))?;
            debug!(want_pos, "upstream recv: waiting");
            let (lead, hidden) = self
                .block_on(recv_hidden_frames(&upstream, want_pos))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            info!(dtype = ?lead.dtype, len = lead.data.len(), want_pos, "ov_tail_upstream_frame_recv");
            let tensor = match hidden {
                Some(t) => t,
                #[cfg(feature = "kv_coord")]
                None => {
                    self.handle_inbound_control(&lead)?;
                    continue;
                }
                // Unreachable without kv_coord: the peek that yields `None` is compiled out.
                #[cfg(not(feature = "kv_coord"))]
                None => {
                    return Err(EngineError::Backend(
                        "upstream sent a bare KV control frame, but kv_coord is not built".into(),
                    ))
                }
            };
            debug!("upstream recv: frames arrived");
            // Record the seq this stage must echo back on the token it sends
            // upstream; decode/validate outside the transport closure so a bad
            // frame yields a clear EngineError, not a desync. A repeat marker
            // resolves here, before any layer runs.
            let step = decode_upstream_step(&lead, &tensor, want_pos, &mut self.mask_recv)?;
            self.inbound_seq = Some(step.seq);
            return Ok(step);
        }
    }

    /// Answer the upstream's last activation with `step`'s token (or a
    /// NACK), acknowledged when `acked` (masked steps only).
    fn send_token_to_upstream(
        &mut self,
        step: &EngineResult<i32>,
        masked: bool,
        vouch: bool,
    ) -> EngineResult<()> {
        let upstream = self
            .upstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no upstream".into()))?;
        // Echo the seq the upstream stamped on the hidden it sent us, so it can
        // detect a stale orphan if this token arrives after its wait moved on.
        // There is no seq to echo before a hidden has been received, and every
        // call site is preceded by one in the same step — so this is a bug
        // guard, not a runtime condition.
        let inbound = self.inbound_seq.ok_or_else(|| {
            EngineError::Backend(
                "no upstream seq recorded: a token was sent before any hidden was received".into(),
            )
        })?;
        let frames = upstream_reply_frames(&mut self.mask_link, step, inbound, masked, vouch);
        self.block_on(async move {
            let mut guard = upstream.lock().await;
            for f in &frames {
                guard.send(f).await?;
            }
            Ok::<_, cascadia_transport::TransportError>(())
        })
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(())
    }

    /// [`one_token_stateful_chain_refusal`] at `submit`, as a client error
    /// ([`EngineError::InvalidConfig`]: the API answers 400 and does not mark
    /// the node unhealthy, where an error chunk from `step` is a 5xx that
    /// does). Counts the prompt exactly as `step_first` does (tokens plus
    /// resume ids) and skips the cases `step_first` answers before its own
    /// check (no tokenizer, an invalid resume id, a budget the resume prefix
    /// already exhausts), so it refuses precisely what `step_first` would.
    ///
    /// The extra tokenization (under the engine lock) happens only on a
    /// stateful multi-stage head: every other stage returns before encoding,
    /// and so does a task whose resume ids alone are already 2+ tokens.
    fn refuse_one_token_cold_prompt(&self, task: &GenerationTask) -> EngineResult<()> {
        if self.packed.is_some()
            || self.static_kv.is_some()
            || !self.spec.is_first_stage
            || self.spec.is_last_stage
        {
            return Ok(());
        }
        let Some(tok) = self.tokenizer.as_ref() else {
            return Ok(());
        };
        let resume = task.resume_ids();
        if let Some(r) = resume {
            if cascadia_types::validate_resume_ids(r, Some(crate::resume_vocab_bound(tok))).is_err()
                || r.len() >= task.max_tokens.max(1) as usize
                || r.len() > 1
            {
                return Ok(());
            }
        }
        let prompt_tokens = tok
            .encode(task.prompt.clone(), false)
            .map_err(|e| EngineError::Backend(format!("tokenizer encode: {e}")))?
            .get_ids()
            .len()
            + resume.map_or(0, <[i32]>::len);
        match one_token_stateful_chain_refusal(prompt_tokens, true, false) {
            Some(msg) => {
                warn!(task = %task.task_id, "refusing a 1-token prompt on a stateful multi-stage chain");
                Err(EngineError::InvalidConfig(msg))
            }
            None => Ok(()),
        }
    }

    fn step_first(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.packed.is_some() {
            return self.step_first_packed();
        }
        if self.active.is_none() && !self.pending.is_empty() {
            let PendingTask { mut task, grammar } = self.pending.remove(0);
            info!(prompt_len = task.prompt.len(), "ov_prefill_begin");
            let tok = self
                .tokenizer
                .clone()
                .ok_or_else(|| EngineError::Backend("first stage requires tokenizer".into()))?;
            let enc = tok
                .encode(task.prompt.clone(), false)
                .map_err(|e| EngineError::Backend(format!("tokenizer encode: {e}")))?;
            let mut prompt_ids: Vec<i64> = enc.get_ids().iter().map(|&u| u as i64).collect();
            // Option B forced-prefix resume: append the already-emitted assistant
            // tokens after the rendered prompt (concat, not replace) so the cold
            // prefill below carries them as context. No-op when not resuming.
            // `resume_ids()` normalizes a wire-legal `Some([])` to "not resuming".
            let resume = task.resume_ids().map(<[i32]>::to_vec);
            if let Some(r) = resume.as_deref() {
                // Peer-supplied indices go straight into native prefill; an
                // out-of-range id is an OV embedding gather crash, not a typed
                // error — bound them here.
                let vocab = crate::resume_vocab_bound(&tok);
                if let Err(e) = cascadia_types::validate_resume_ids(r, Some(vocab)) {
                    let id = task.task_id.clone();
                    return Ok(vec![(
                        id.clone(),
                        Chunk::error(id, format!("invalid resume prefix: {e}")),
                    )]);
                }
                // Budget already exhausted by the prefix (total = prefix + new
                // must equal max_tokens): finish Length with ZERO new tokens.
                // The old flow sampled the first token before its length check
                // and overshot the budget by one on peer-supplied input.
                if r.len() >= task.max_tokens.max(1) as usize {
                    let mut c = Chunk::final_marker(task.task_id.clone(), "");
                    c.n_tokens = Some(0);
                    c.finish_reason = Some(cascadia_types::FinishReason::Length);
                    return Ok(vec![(task.task_id.clone(), c)]);
                }
            }
            // Structured output: the matcher starts after the resume seed (if
            // any), before any model work, so a seed the grammar rejects costs
            // nothing and fails only this task.
            let mut grammar = match grammar.as_ref() {
                Some(g) => {
                    let seed = cascadia_types::resume_generated_seed(resume.as_deref());
                    match start_grammar(g, &seed) {
                        Ok(m) => Some(m),
                        Err(e) => {
                            let id = task.task_id.clone();
                            return Ok(vec![(id.clone(), Chunk::error(id, e.to_string()))]);
                        }
                    }
                }
                None => None,
            };
            // A later stage that can't mask latched this pipeline: refuse the
            // structured-output task now, before any warm-resume exchange or
            // model work.
            let multi_stage = self.downstream.is_some() && !self.spec.is_last_stage;
            if grammar.is_some() && multi_stage {
                // A slow but new tail's late acknowledged answer, already in
                // the socket, clears the latch before it refuses.
                read_latched_link(
                    &self.runtime_handle,
                    self.downstream.as_ref(),
                    &self.control_acks_owed,
                    &mut self.mask_link,
                );
                if let Err(refused) =
                    latched_link_check(&mut task, &self.mask_link, std::time::Instant::now())
                {
                    let id = task.task_id.clone();
                    return Ok(vec![(id.clone(), Chunk::error(id, refused.to_string()))]);
                }
                if task.grammar.is_none() {
                    grammar = None;
                }
            }
            // No evidence yet that every later stage masks: probe the link
            // now, before any warm-resume exchange or prefill, so an older
            // stage costs this task a short probe wait, not a token deadline.
            if needs_mask_probe(grammar.is_some(), multi_stage, &self.mask_link) {
                if let Err(e) = self.probe_downstream() {
                    // An unanswered probe latched the link: a best-effort
                    // task runs unmasked instead of failing (a link failure,
                    // or an acknowledged NACK, still fails it).
                    if drop_while_refused(&mut task, &self.mask_link, std::time::Instant::now()) {
                        grammar = None;
                    } else {
                        let id = task.task_id.clone();
                        return Ok(vec![(id.clone(), Chunk::error(id, e.to_string()))]);
                    }
                }
            }
            cascadia_types::append_resume_ids(&mut prompt_ids, resume.as_deref());
            if let Some(msg) = one_token_stateful_chain_refusal(
                prompt_ids.len(),
                self.static_kv.is_none(),
                self.spec.is_last_stage,
            ) {
                // Backstop only: `submit` already refuses these (`refuse_one_token_cold_prompt`).
                // Refused before anything is restored, reset or sent: relay state is untouched and
                // the task never becomes active, so the next request is served normally.
                warn!(task = %task.task_id, "refusing a 1-token prompt on a stateful multi-stage chain");
                let id = task.task_id.clone();
                return Ok(vec![(id.clone(), Chunk::error(id, msg))]);
            }
            // Issue-34 warm-resume: if a pulled/cached KV blob covers a strict prefix of this
            // prompt, restore it and prefill only the suffix. Gated + best-effort — off-rig
            // set_state_blob returns Stub, so this stays cold. Only the stateful (non-static) path.
            #[cfg_attr(not(feature = "kv_coord"), allow(unused_mut))]
            let mut warm_prefix = 0usize;
            // A structured-output task skips it until this link has acknowledged
            // a masked step (see `warm_resume_allowed`).
            #[cfg(feature = "kv_coord")]
            if self.static_kv.is_none()
                && warm_resume_allowed(
                    grammar.is_some(),
                    self.downstream.is_some() && !self.spec.is_last_stage,
                    self.mask_link.acked,
                )
            {
                let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
                if let Some((blob, len, plane_pulled)) =
                    self.kv.take_warm(&task.tenant, &prompt_i32)
                {
                    // Multi-stage: RESTORE the whole downstream chain too (all-or-nothing).
                    // Any rank short ⇒ ABORT everyone + cold (never a partial/corrupt warm).
                    // Dropping the frame skipped the SAME-CHAIN restore too (where no plane pull
                    // ever armed the downstream ranks), leaving head-warm/tail-cold with no
                    // verdict and no fallback; it also starved the downstream `peer_epoch`.
                    let multi = self.downstream.is_some() && !self.spec.is_last_stage;
                    // Effective mode for THIS turn, not the process — what a cert should read.
                    let plane_turn = self.plane_restore && plane_pulled;
                    // A RESTORE carrying the downstream slice may cost more on a slow link than a
                    // cold reprefill of the prefix: then skip the warm resume before touching state.
                    let epoch = crate::kv_coordination::synth_epoch(&prompt_i32[..len]);
                    let skip_warm = multi && self.skip_carried_warm_restore(epoch, len, plane_turn);
                    if !skip_warm {
                        match self.runtime.set_state_blob(&blob) {
                            Ok(()) => {
                                // Applied: the next cold admission must rebuild, not reset.
                                self.state_restored = true;
                                // Raw bit alongside: the AND is identically false in chain mode, which
                                // hides whether this blob was pulled cross-chain or captured locally.
                                info!(
                                    plane_restore = plane_turn,
                                    plane_pulled, "ov_step_first_warm_mode"
                                );
                                let chain_ok = !multi || {
                                    // Binding in BOTH modes: a plane rank now arms in-band, inside its own
                                    // `OPCODE_RESTORE` handler, so a `false` here means it really is cold.
                                    // The old `chain_verdict` override existed for the out-of-band arm and
                                    // would now mask exactly that.
                                    let ok =
                                        matches!(self.send_restore_downstream(epoch), Ok(true));
                                    if !ok {
                                        if let Err(e) = self.send_abort_downstream() {
                                            error!(error = %e,
                                            "ov-runtime: ABORT after failed chain restore failed; \
                                             downstream ranks may stay armed warm");
                                        }
                                    }
                                    ok
                                };
                                if chain_ok {
                                    // Real KV depth, not the token count (off-by-one — see kv_seq_from_blob).
                                    warm_prefix = crate::kv_coordination::kv_seq_from_blob(&blob)
                                        .map(|s| s.min(len))
                                        .unwrap_or(len);
                                    // Probe A on the HEAD. Every probe so far looked only at the tail; in
                                    // plane mode the head self-pulls (possibly from a different store than
                                    // chain mode negotiates against), so if the head's digest differs
                                    // between modes the defect is one rank up from where we have been
                                    // looking.
                                    info!(
                                        warm_prefix,
                                        matched = len,
                                        blob_digest = crate::kv_coordination::byte_digest(&blob),
                                        blob_len = blob.len(),
                                        plane = plane_turn,
                                        plane_pulled,
                                        "ov-runtime warm-resumed from KV blob"
                                    );
                                } else {
                                    // The blob WAS applied — reset_state cannot un-apply it.
                                    self.scrub_after_set_state("head chain-restore incomplete");
                                    warn!(
                                        "ov-runtime: pipeline restore incomplete; cold reprefill"
                                    );
                                }
                            }
                            Err(e) => {
                                warn!(error = %e, "set_state_blob failed; cold reprefill");
                                self.scrub_after_set_state("head set_state failed");
                            }
                        }
                    }
                }
            }
            if warm_prefix == 0 && self.static_kv.is_none() {
                clear_ov_state(&mut self.runtime, &mut self.state_restored)?;
            }
            self.position = warm_prefix as i64;
            info!(
                task = %task.task_id,
                prompt_tokens = prompt_ids.len(),
                warm_prefix,
                "task active (ov-runtime)"
            );
            // Option B: pre-seed `generated` + `emitted` with the resumed tokens
            // so the budget check bounds prefix+new (not just new) and the first
            // NEW tail token decodes WITH the prefix as context. Seeding `emitted`
            // with the DECODED PREFIX BYTES is what keeps the client stream a
            // single continuous completion: `advance_emitted` only hands over
            // `full[emitted.len()..]`, so the forced prefix is never re-emitted.
            // A prefix that is not a byte-prefix of the re-decode (SentencePiece
            // merge at the seam) hits that fn's re-anchor arm and degrades to a
            // resync instead of corrupting. Empty seed on a normal turn ⇒
            // identical to today.
            let resume_seed: Vec<i32> = cascadia_types::resume_generated_seed(resume.as_deref())
                .into_iter()
                .map(|t| t as i32)
                .collect();
            let resume_seed_len = resume_seed.len();
            let resume_last_text = if resume_seed.is_empty() {
                String::new()
            } else {
                let seed_u32: Vec<u32> = resume_seed.iter().map(|&t| t as u32).collect();
                match decode_keeping(&tok, &seed_u32, &self.tool_markers) {
                    Ok(t) => t,
                    Err(e) => {
                        // Attributed like the validation branch above: the task is
                        // already popped from pending, so a bare Err from step()
                        // fails whichever queued stream happens to poll while THIS
                        // task's stream hangs with nothing further.
                        let id = task.task_id.clone();
                        return Ok(vec![(
                            id.clone(),
                            Chunk::error(id, format!("resume seed decode failed: {e}")),
                        )]);
                    }
                }
            };
            self.active = Some(ActiveTask {
                task,
                prompt_ids,
                generated: resume_seed,
                emitted: resume_last_text.into_bytes(),
                prefilled: false,
                last_token: 0,
                warm_prefix,
                resume_seed_len,
                started: std::time::Instant::now(),
                t_alpha_compute: std::time::Duration::ZERO,
                t_wire: std::time::Duration::ZERO,
                t_prefill: std::time::Duration::ZERO,
                #[cfg(feature = "kv_coord")]
                acks_owed_at_start: !lock_owed(&self.control_acks_owed).is_empty(),
                warm_unconfirmed: grammar.is_some()
                    && warm_prefix > 0
                    && self.downstream.is_some()
                    && !self.spec.is_last_stage,
                grammar,
            });
        }

        // Run the actual step in an inner method so we can catch any
        // error and clear engine state. Without this, a single
        // transport / OV-runtime failure leaves `self.active = Some(...)`
        // and `self.position` stale; the next submit() pushes to pending
        // but step_first's "if active.is_none()" gate is false, so the
        // new task is never picked up — runner.poll_next sees empty
        // steps and the API returns `data: [DONE]` with zero chunks.
        let mut res = self.step_first_body();
        if let Err(e) = res {
            // DEBUG, not WARN: the outer step() emits the rate-limited
            // WARN for the same error (StepWarnLimiter); a second
            // unconditional WARN here would bypass the limiter and
            // double-log every first-stage failure.
            tracing::debug!(
                error = %e,
                "step_first failed; clearing active + reset_state so next \
                 task starts fresh (downstream socket may still be dead)"
            );
            // Attribute to the failed task (if one was active) before we
            // null it, so the runner routes the failure to that task's
            // stream instead of ending whichever stream observes the Err.
            let failed = self.active.as_ref().map(|a| a.task.task_id.clone());
            self.active = None;
            let _ = self.runtime.reset_state();
            if let Some(sk) = self.static_kv.as_mut() {
                sk.reset();
            }
            self.position = 0;
            // Failure recovery is also a going-idle transition: release the
            // prefill weight copy (no-op unless --park-prefill).
            self.park_prefill_model();
            res = Err(match failed {
                Some(id) => e.for_task(id),
                None => e,
            });
        }
        res
    }

    /// Upper bound on inferences one packed `step()` may run before returning.
    /// Sized for the worst case: a full-region prompt consumed `packed_seq`
    /// tokens at a time, plus slack. Purely a runaway guard.
    const PACKED_MAX_INFERS_PER_STEP: usize = 4096;

    /// Packed multi-slot step: admit what fits, run ONE inference (a prefill
    /// chunk for one slot, or a decode row for every ready slot), then sample
    /// and emit per slot. Unlike the single-task path this returns chunks for
    /// several tasks at once — which is exactly what the runner's per-task
    /// chunk buffers were built to demultiplex.
    fn step_first_packed(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        // ---- dead-wire latch ----
        // The downstream socket is poisoned for the life of this process, so
        // every exchange below can only fail — after tokenizing, admitting and
        // running a shared local inference first. Short-circuit ahead of all of
        // it. Whatever the engine still holds is retired through the SAME abort
        // machinery a live failure uses, so per-task attribution and slot
        // release happen exactly once; queued-but-unadmitted tasks are folded
        // into the same answer instead of sitting in the queue until the runner
        // gives up on their streams.
        if let Some(fatal) = self.wire_dead.fail_fast_error() {
            if self.pending.is_empty() && self.packed.as_ref().unwrap().occupied() == 0 {
                return Ok(Vec::new());
            }
            let msg = packed_abort_message(&fatal);
            let out = self
                .pending
                .drain(..)
                .map(|p| {
                    (
                        p.task.task_id.clone(),
                        Chunk::error(p.task.task_id, msg.clone()),
                    )
                })
                .collect();
            return self.abort_packed_batch(fatal, out);
        }

        let mut out = Vec::new();
        // ---- admission ----
        while !self.pending.is_empty() {
            let Some(slot) = self.packed.as_ref().unwrap().free_slot() else {
                break;
            };
            let PendingTask {
                mut task,
                mut grammar,
            } = self.pending.remove(0);
            // Option B: the packed path has no forced-prefix support — it neither
            // appends `resume_token_ids` to the prompt nor seeds `generated`/`emitted`.
            // Admitting a resume task here would regenerate the turn FROM SCRATCH and
            // report success, i.e. silently hand the client a different completion than
            // the prefix it already received. Refuse loudly so the scheduler can surface
            // or re-route it, rather than being told the resume succeeded.
            // (Unreachable at the `packed_slots = 0` default; guards enabling it.)
            if task.resume_ids().is_some() {
                // Declined as THIS task's error chunk, sentinel-prefixed: the
                // scheduler matches `resume_unsupported:` with starts_with on
                // the chunk reason to re-route instead of surfacing a fault,
                // and an engine-level Err would fail the other packed streams.
                out.push((
                    task.task_id.clone(),
                    Chunk::error(
                        task.task_id,
                        "resume_unsupported: packed slots have no forced-prefix path".to_string(),
                    ),
                ));
                continue;
            }
            let tok = self
                .tokenizer
                .clone()
                .ok_or_else(|| EngineError::Backend("first stage requires tokenizer".into()))?;
            // Admission failures are attributed to the failed task so the
            // runner routes them to its stream — a bare Err here would kill
            // whichever concurrent stream happened to be polling.
            let enc = tok.encode(task.prompt.clone(), false).map_err(|e| {
                EngineError::Backend(format!("tokenizer encode: {e}"))
                    .for_task(task.task_id.clone())
            })?;
            let prompt_ids: Vec<i64> = enc.get_ids().iter().map(|&u| u as i64).collect();
            if prompt_ids.is_empty() {
                return Err(
                    EngineError::Backend("empty prompt: no tokens to prefill".into())
                        .for_task(task.task_id),
                );
            }
            // A best-effort task admitted while the link's latch refuses runs
            // unmasked (a strict one fails at its first masked step).
            if grammar.is_some()
                && !self.spec.is_last_stage
                && drop_while_refused(&mut task, &self.mask_link, std::time::Instant::now())
            {
                grammar = None;
            }
            // Structured output: a fresh matcher (no resume seed on this path).
            // A failure is this task's error chunk only.
            let grammar = match grammar.as_ref().map(|g| start_grammar(g, &[])).transpose() {
                Ok(g) => g,
                Err(e) => {
                    out.push((
                        task.task_id.clone(),
                        Chunk::error(task.task_id, e.to_string()),
                    ));
                    continue;
                }
            };
            info!(
                task = %task.task_id,
                slot,
                prompt_tokens = prompt_ids.len(),
                "task admitted to packed slot"
            );
            self.packed
                .as_mut()
                .unwrap()
                .admit(slot, task, prompt_ids, grammar);
        }

        // Keep inferring until this call produces at least one chunk. A prompt
        // wider than `packed_seq` takes several prefill inferences that emit
        // nothing, and the runner closes a stream that makes no progress for
        // three consecutive steps — so prefill must complete inside one step(),
        // exactly as the single-task static path already does.
        let single_stage = self.spec.is_first_stage && self.spec.is_last_stage;
        for _ in 0..Self::PACKED_MAX_INFERS_PER_STEP {
            // Any failure past admission loses the whole in-flight packed
            // batch (a shared inference, or a shared downstream exchange) —
            // route it through `abort_packed_batch` so every affected stream
            // gets its own attributed error and every slot is retired. A
            // bare `?` would kill whichever stream happened to be polling
            // and leave the other slots wedged-active forever.
            let stepped = match self.packed.as_mut().unwrap().step() {
                Ok(s) => s,
                Err(e) => return self.abort_packed_batch(e, out),
            };
            let Some((odt, oshape, obytes, kind)) = stepped else {
                break;
            };
            let emitted = if single_stage {
                self.emit_packed_rows(odt, &oshape, &obytes, kind, &mut out)
            } else {
                self.pipeline_packed_step(odt, &oshape, &obytes, kind, &mut out)
            };
            if let Err(e) = emitted {
                return self.abort_packed_batch(e, out);
            }
            if !out.is_empty() {
                break;
            }
        }
        Ok(out)
    }

    /// A packed step failed in a way that loses the in-flight batch: retire
    /// every active slot (freeing its KV region) and hand each task its own
    /// final error chunk. The single-task recovery in `step_first` (the
    /// wrapper around `step_first_body`, which the packed path returns before
    /// ever reaching) cannot express a multi-task failure. Slot state
    /// downstream is stale but harmless — the next admission resets its slot
    /// in-band (a row whose position equals its reuse length starts that slot
    /// fresh).
    fn abort_packed_batch(
        &mut self,
        e: EngineError,
        mut out: Vec<(TaskId, Chunk)>,
    ) -> EngineResult<Vec<(TaskId, Chunk)>> {
        warn!(error = %e, "packed step failed; aborting the in-flight packed batch");
        let aborted = packed_abort_error(e);
        // The cause is typed, and `packed_abort_error` has already decided
        // whether it is this stage's own dead socket or merely a lost batch —
        // hand the VALUE to the latch, which asks `is_connection_fatal()`
        // rather than re-reading these words. `observe` answers true exactly
        // once, so this is a transition log, not per-batch noise.
        if self.wire_dead.observe(&aborted) {
            error!(
                cause = %aborted,
                "packed downstream link is dead and cannot be reconnected in-process; this \
                 stage now fails every request immediately — restart the process to rebuild \
                 the pipeline connection"
            );
        }
        let msg = packed_abort_message(&aborted);
        let packed = self.packed.as_mut().unwrap();
        for slot in 0..packed.slots.len() {
            if let Some(ps) = packed.retire(slot) {
                let msg = packed_slot_abort_message(&msg, ps.grammar.is_some());
                out.push((ps.task.task_id.clone(), Chunk::error(ps.task.task_id, msg)));
            }
        }
        Ok(out)
    }

    /// Pipeline head: this stage produced hidden rows. Ship the plan (so every
    /// downstream stage can rebuild the same mask and route rows to the same
    /// slots, plus the token masks of grammar slots' sampled rows) and the
    /// hidden block, then take back one sampled token per row from the tail.
    fn pipeline_packed_step(
        &mut self,
        odt: ShimDType,
        oshape: &[usize],
        obytes: &[u8],
        kind: crate::packed_exec::PackedStepKind,
        out: &mut Vec<(TaskId, Chunk)>,
    ) -> EngineResult<()> {
        let hidden = bytes_to_f32(odt, obytes)?;
        let plan_rows = self.packed.as_ref().unwrap().last_plan_rows();
        let masks = self.packed_step_masks(&kind, plan_rows.len(), out);
        let tokens = match plan_packed_exchange(&plan_rows, masks, self.mask_link.acked) {
            PackedExchange::Plain => self
                .exchange_packed_downstream(&hidden, oshape, &plan_rows, None)
                .map_err(TokenWaitFailure::into_error)?,
            // A mixed masked plan answered without acknowledgement loses this
            // batch (its plain slots too) and latches the link. It is sent only
            // after the link acknowledged a masked step.
            PackedExchange::Masked {
                masks,
                grammar_only: false,
            } => {
                let reply =
                    self.exchange_packed_downstream(&hidden, oshape, &plan_rows, Some(&masks));
                self.mask_link.verdict(std::time::Instant::now(), reply)?
            }
            PackedExchange::Masked {
                masks,
                grammar_only: true,
            } => {
                let reply =
                    self.exchange_packed_downstream(&hidden, oshape, &plan_rows, Some(&masks));
                match self.grammar_rows_verdict(&plan_rows, reply, out)? {
                    Some(tokens) => tokens,
                    None => return Ok(()),
                }
            }
            PackedExchange::Probe {
                grammar_rows,
                plain_rows,
                masks,
            } => {
                let reply =
                    self.exchange_packed_downstream(&hidden, oshape, &grammar_rows, Some(&masks));
                let probe = self.grammar_rows_verdict(&grammar_rows, reply, out)?;
                let plain = self
                    .exchange_packed_downstream(&hidden, oshape, &plain_rows, None)
                    .map_err(TokenWaitFailure::into_error)?;
                merge_probe_tokens(&grammar_rows, probe.as_deref(), &plain)
            }
        };
        self.emit_packed_tokens(&tokens, kind, out)
    }

    /// The answer to a masked plan of grammar slots' rows only: the tokens,
    /// or `None` after failing just those slots (an older stage, an
    /// acknowledged NACK). A dead link still fails the whole batch.
    fn grammar_rows_verdict(
        &mut self,
        rows: &PlanRows,
        reply: Result<Vec<i32>, TokenWaitFailure>,
        out: &mut Vec<(TaskId, Chunk)>,
    ) -> EngineResult<Option<Vec<i32>>> {
        if let Err(TokenWaitFailure::Other(_)) = &reply {
            return reply.map(Some).map_err(TokenWaitFailure::into_error);
        }
        match self.mask_link.verdict(std::time::Instant::now(), reply) {
            Ok(tokens) => Ok(Some(tokens)),
            Err(e) => {
                let mut slots: Vec<usize> = rows.iter().flatten().map(|&(s, _, _)| s).collect();
                slots.sort_unstable();
                slots.dedup();
                let msg = e.to_string();
                for slot in slots {
                    out.extend(self.fail_packed_slot(slot, EngineError::Backend(msg.clone())));
                }
                Ok(None)
            }
        }
    }

    /// The token masks of one packed pipeline step: one per sampled row of a
    /// grammar slot, `None` when no row is masked (today's plan frame). A
    /// grammar slot that can't be masked — the link is latched, or its grammar
    /// hit a dead end — fails alone here, with its own error chunk.
    fn packed_step_masks(
        &mut self,
        kind: &crate::packed_exec::PackedStepKind,
        rows: usize,
        out: &mut Vec<(TaskId, Chunk)>,
    ) -> Option<PlanMasks> {
        let width = self.grammar_factory.mask_width();
        let refused = self.mask_link.refusal(std::time::Instant::now()).is_some();
        let (masks, failed) = packed_step_masks(
            &mut self.packed.as_mut().unwrap().slots,
            &kind.sampled_rows(),
            rows,
            &width,
            refused,
        );
        for (slot, e) in failed {
            out.extend(self.fail_packed_slot(slot, e));
        }
        masks
    }

    /// Send `[1, S, hidden]` + the packed plan downstream and wait for the tail
    /// stage's per-row tokens. `masks`: the plan's token masks, when any row
    /// is masked; the reply must then be acknowledged.
    fn exchange_packed_downstream(
        &mut self,
        hidden: &[f32],
        shape: &[usize],
        plan_rows: &[Option<(usize, i64, usize)>],
        masks: Option<&[Option<Vec<u32>>]>,
    ) -> Result<Vec<i32>, TokenWaitFailure> {
        let down = self.downstream.clone().ok_or_else(|| {
            TokenWaitFailure::Other(EngineError::Backend(
                "packed pipeline stage has no downstream".into(),
            ))
        })?;
        let s3 = to_shape3(shape);
        let plan_frame = encode_packed_plan(plan_rows, masks);
        // f16 on the wire, matching the non-packed path: the receiving stage
        // converts to f16 before feeding the IR regardless, so f32 doubled the
        // bytes per stage hop and bought nothing.
        let hidden_frame = WireTensor::new(
            WireDType::F16,
            [s3[0] as u32, s3[1] as u32, s3[2] as u32],
            f32_to_f16_bytes(hidden),
        );
        // A prefill reply waits on multi-token compute across every remaining
        // stage — widen its deadline like the non-packed path does.
        let prefill = plan_has_prefill_rows(plan_rows);
        self.block_on(async {
            let mut guard = down.lock().await;
            guard
                .send(&plan_frame)
                .await
                .map_err(|e| EngineError::Backend(format!("packed plan send: {e}")))?;
            guard
                .send(&hidden_frame)
                .await
                .map_err(|e| EngineError::Backend(format!("packed hidden send: {e}")))?;
            // Having just sent both frames this stage is OWED a token frame.
            // `recv_reply*`, NOT plain `recv` under an external
            // `tokio::time::timeout` (#122): the deadline lives inside the
            // transport, so a miss surfaces as an error instead of a dropped
            // future (which silently discarded any partially-read bytes and
            // left the stream misaligned), and a failed reply POISONS the
            // connection — the socket is dropped so a late token frame can
            // never be read into the next exchange as fresh data. The
            // poisoned-socket errors ("recv_exact timed out" / "not
            // connected") are connection-fatal, so a middle rank's relay
            // loop exits for a supervisor rebuild rather than grinding on a
            // desynced stream. Those keep their `Backend` type on purpose:
            // the link really is dead, and that classification must survive.
            //
            // A masked plan's timeout takes the same path (the socket is
            // dropped; there is no shorter masked budget or socket-keeping
            // wait here, unlike the non-packed masked step). Mixed versions
            // never get here on a masked plan: a stage that predates masks
            // can't decode the taller plan and NACKs the batch at once.
            let (reply, _) = if prefill {
                guard.recv_reply_prefill().await
            } else {
                guard.recv_reply().await
            }
            .map_err(|e| EngineError::Backend(format!("packed token recv: {e}")))?;
            Ok::<_, EngineError>(reply)
        })
        .map_err(TokenWaitFailure::Other)
        .and_then(|reply| packed_reply_outcome(&reply, masks.is_some()))
    }

    /// Emit chunks from a pipeline tail's per-row tokens.
    fn emit_packed_tokens(
        &mut self,
        tokens: &[i32],
        kind: crate::packed_exec::PackedStepKind,
        out: &mut Vec<(TaskId, Chunk)>,
    ) -> EngineResult<()> {
        for (row, slot) in kind.sampled_rows() {
            let token = tokens.get(row).copied().ok_or_else(|| {
                EngineError::Backend(format!(
                    "packed tail returned {} tokens, need row {row}",
                    tokens.len()
                ))
            })?;
            if let Some(chunk) = self.emit_packed_token(slot, token)? {
                out.push(chunk);
            }
        }
        Ok(())
    }

    /// Relay/head stage: consume one packed (plan, hidden) pair. The head
    /// samples every active row and replies with the token vector; a middle
    /// stage forwards both frames on and passes the reply back up.
    fn step_relay_packed(&mut self) -> EngineResult<()> {
        let up = self
            .upstream
            .clone()
            .ok_or_else(|| EngineError::Backend("packed relay stage has no upstream".into()))?;
        let slots = self.packed.as_ref().unwrap().kv.slots;
        let (masked, plan_res, hidden, hshape) = self.block_on(async {
            let mut guard = up.lock().await;
            // The plan frame is this stage's idle wait for the next unit of
            // work — idle-tolerant `recv`. Once it arrives the upstream owes
            // the hidden frame promptly, so the SECOND frame of the pair is
            // a deadlined `recv_reply` (same rule as the non-packed
            // `recv_hidden_from_upstream`): a half-sent pair must fail fast
            // and poison the socket, not park this stage for the whole
            // frame-idle ceiling. The plan is decoded only AFTER the hidden
            // frame is consumed — bailing between the two frames would
            // leave the hidden frame in the socket and permanently desync
            // every later frame (#122).
            let (pf, _) = guard
                .recv()
                .await
                .map_err(|e| EngineError::Backend(format!("packed plan recv: {e}")))?;
            let (hf, _) = guard
                .recv_reply()
                .await
                .map_err(|e| EngineError::Backend(format!("packed hidden recv: {e}")))?;
            let masked = plan_frame_is_masked(&pf);
            let plan_res = decode_packed_plan(&pf, slots);
            let hidden: Vec<f32> = match hf.dtype {
                WireDType::F16 => f16_bytes_to_f32(&hf.data),
                _ => hf
                    .data
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            };
            Ok::<_, EngineError>((masked, plan_res, hidden, hf.shape))
        })?;

        // The pair is consumed. From here on, any failure MUST still answer
        // the upstream — otherwise it blocks awaiting a token frame that
        // never comes while this loop swallows the error and moves on: the
        // silent-deadlock half of issue #122. The NACK is an EMPTY token
        // frame ([1,1,0]): wire-aligned, unambiguous (a real reply always
        // has one token per row), and it tells the upstream "batch lost,
        // link healthy".
        //
        // A masked plan's reply is acknowledged by the tail, and by a middle
        // only when its downstream exchange ran and was acknowledged (see
        // `masked_relay_answer`, `own_failure_answer`).
        let (step, vouch) = self.relay_packed_body(plan_res, hidden, hshape);
        if let Err(e) = &step {
            // Log the root cause HERE, before the NACK goes out: a dead
            // upstream is exactly when the send fails too, and then the send
            // error is the only thing that would ever reach the operator. This
            // rank is where the batch actually died, so this is where the
            // reason has to be recorded.
            warn!(error = %e, masked, "packed relay step failed; NACKing the upstream");
        }
        let frame = packed_reply_frame(&step, masked && vouch);
        let sent = self.block_on(async {
            let mut guard = up.lock().await;
            guard
                .send(&frame)
                .await
                .map_err(|e| EngineError::Backend(format!("packed token send: {e}")))
        });
        if let Err(send_err) = sent {
            return Err(nack_send_error(send_err, step.as_ref().err()));
        }
        step.map(|_| ())
    }

    /// Everything `step_relay_packed` does between consuming the (plan,
    /// hidden) pair and answering the upstream. Split out so the caller can
    /// turn any failure into an on-wire NACK instead of a swallowed error.
    ///
    /// The second value: whether this stage may acknowledge a masked plan (see
    /// `relay_middle_body`).
    fn relay_packed_body(
        &mut self,
        plan_res: EngineResult<(PlanRows, Option<PlanMasks>)>,
        hidden: Vec<f32>,
        hshape: [u32; MAX_RANK],
    ) -> (EngineResult<Vec<i32>>, bool) {
        let tail = self.spec.is_last_stage;
        let (plan_rows, masks) = match plan_res {
            Ok(p) => p,
            Err(e) => return own_failure_answer(e, tail || self.mask_link.acked),
        };
        let (odt, oshape, obytes) = match self.relay_packed_run(&plan_rows, hidden, hshape) {
            Ok(o) => o,
            Err(e) => return own_failure_answer(e, tail || self.mask_link.acked),
        };
        if tail {
            let picks = bytes_to_f32(odt, &obytes)
                .and_then(|logits| pick_plan_rows(&logits, &oshape, &plan_rows, masks.as_deref()));
            return (picks, true);
        }
        let hidden_out = match bytes_to_f32(odt, &obytes) {
            Ok(h) => h,
            Err(e) => return own_failure_answer(e, self.mask_link.acked),
        };
        // A downstream failure (including its NACK) propagates as Err — the
        // caller NACKs our own upstream in turn, so the abort reaches rank 0
        // no matter how deep the pipeline is.
        let reply =
            self.exchange_packed_downstream(&hidden_out, &oshape, &plan_rows, masks.as_deref());
        if masks.is_some() && proves_masking(&reply) {
            self.mask_link.on_acked();
        }
        relay_downstream_answer(reply, masks.is_some(), self.mask_link.acked)
    }

    /// This stage's own inference for one relayed packed plan.
    fn relay_packed_run(
        &mut self,
        plan_rows: &[Option<(usize, i64, usize)>],
        hidden: Vec<f32>,
        hshape: [u32; MAX_RANK],
    ) -> EngineResult<(ShimDType, Vec<usize>, Vec<u8>)> {
        let hidden_size = hshape[2] as usize;
        let plan = crate::packed::PackedPlan {
            rows: plan_rows
                .iter()
                .map(|r| r.map(|(slot, _, _)| crate::packed::PackedRow { slot, order: 0 }))
                .collect(),
        };
        // Same-slot rows in one frame are a prefill chunk: restore their causal
        // order so this stage masks them exactly as the sender did.
        let mut plan = plan;
        let mut seen: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
        for row in plan.rows.iter_mut().flatten() {
            let n = seen.entry(row.slot).or_insert(0);
            row.order = *n;
            *n += 1;
        }
        let positions: Vec<i64> = plan_rows
            .iter()
            .map(|r| r.map(|(_, p, _)| p).unwrap_or(0))
            .collect();
        let reuse: Vec<usize> = plan_rows
            .iter()
            .map(|r| r.map(|(_, _, sh)| sh).unwrap_or(0))
            .collect();
        self.packed.as_mut().unwrap().run_plan(
            &plan,
            crate::packed_exec::PackedPrimary::Hidden(&hidden, hidden_size),
            &positions,
            &reuse,
        )
    }

    /// Sample the rows one packed inference produced and append their chunks.
    fn emit_packed_rows(
        &mut self,
        odt: ShimDType,
        oshape: &[usize],
        obytes: &[u8],
        kind: crate::packed_exec::PackedStepKind,
        out: &mut Vec<(TaskId, Chunk)>,
    ) -> EngineResult<()> {
        // Only the chunk that consumed the final prompt token yields a real
        // token; earlier chunks just fill the slot's KV.
        let sampled = kind.sampled_rows();
        if sampled.is_empty() {
            return Ok(());
        }
        let logits = bytes_to_f32(odt, obytes)?;
        // Grammar slots are masked per row; a dead end fails that slot only.
        let picks = pick_packed_rows(
            &logits,
            oshape,
            &sampled,
            &mut self.packed.as_mut().unwrap().slots,
        )?;
        for (slot, pick) in picks {
            let chunk = match pick {
                Ok(token) => self.emit_packed_token(slot, token)?,
                Err(e) => self.fail_packed_slot(slot, e),
            };
            if let Some(chunk) = chunk {
                out.push(chunk);
            }
        }
        Ok(())
    }

    /// Ends one packed slot's request with its own error chunk and frees the
    /// slot; the other slots of the batch carry on. Used for a structured-output
    /// failure (a grammar dead end, a token the grammar rejects), which is that
    /// request's alone.
    fn fail_packed_slot(&mut self, slot: usize, e: EngineError) -> Option<(TaskId, Chunk)> {
        let packed = self.packed.as_mut().unwrap();
        let ps = packed.retire(slot)?;
        warn!(task = %ps.task.task_id, slot, error = %e, "packed slot failed");
        Some(packed_slot_error_chunk(ps, &e))
    }

    /// Append `token` to `slot`'s sequence, decode its text delta, and build the
    /// chunk. Returns None if the slot vanished (cancelled mid-step). Retires
    /// the slot — freeing its KV region for the next admission — on the final
    /// chunk, which is what makes this continuous rather than batch-synchronous.
    fn emit_packed_token(
        &mut self,
        slot: usize,
        token: i32,
    ) -> EngineResult<Option<(TaskId, Chunk)>> {
        let tok = self
            .tokenizer
            .clone()
            .ok_or_else(|| EngineError::Backend("first stage requires tokenizer".into()))?;
        let eos = self.eos_token_ids.clone();
        let packed = self.packed.as_mut().unwrap();
        let Some(t) = packed.slots[slot].as_mut() else {
            return Ok(None);
        };
        // Stop conditions first: they decide `running`, which tells
        // `advance_emitted` whether it may hold back an unresolved
        // replacement-char run or must flush it. Structured output: a token
        // the grammar rejects fails this slot only.
        let finish = match commit_packed_token(t, token, &eos) {
            Ok(f) => f,
            Err(e) => return Ok(self.fail_packed_slot(slot, e)),
        };
        let is_final = finish.is_some();
        let task_id = t.task.task_id.clone();

        let (delta, resynced) = emitted_delta(
            &tok,
            &t.generated,
            &mut t.emitted,
            !is_final,
            &self.tool_markers,
        )
        .map_err(|e| EngineError::Backend(format!("tokenizer decode: {e}")))?;
        if resynced {
            warn!(task = %task_id, slot, "detokenizer decode diverged; re-anchored");
        }

        if !is_final {
            let chunk = packed_token_chunk(task_id.clone(), token, delta, t);
            return Ok(Some((task_id, chunk)));
        }
        let n_tokens = t.generated.len() as u32;
        let prompt_tokens = t.prompt_ids.len() as u32;
        let elapsed = t.started.elapsed();
        // n_tokens is THIS chunk's increment, not the running total. The API
        // sums per-chunk counts (falling back to 1 per non-empty chunk), so a
        // cumulative value here double-counts every interim token — measured as
        // completion_tokens = 2N-1. This chunk carries exactly one token, and
        // it is set explicitly so an empty final delta (EOS decoding to "")
        // still counts.
        let chunk = Chunk::final_marker(task_id.clone(), delta)
            .with_n_tokens(1)
            .with_prompt_tokens(prompt_tokens)
            .with_finish_reason(finish.unwrap_or(cascadia_types::FinishReason::Length));
        packed.retire(slot);
        info!(
            task = %task_id,
            slot,
            tokens = n_tokens,
            elapsed_s = elapsed.as_secs_f64(),
            tok_s = n_tokens as f64 / elapsed.as_secs_f64().max(1e-9),
            in_flight = packed.occupied(),
            "packed task done"
        );
        Ok(Some((task_id, chunk)))
    }

    fn step_first_body(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.active.is_none() {
            return Ok(Vec::new());
        }
        let (prefill, tokens) = {
            let a = self.active.as_mut().unwrap();
            if !a.prefilled {
                a.prefilled = true;
                // warm_prefix is 0 on the cold/default path ⇒ full prompt (unchanged behaviour).
                (true, a.prompt_ids[a.warm_prefix..].to_vec())
            } else {
                (false, vec![a.last_token as i64])
            }
        };
        let single_stage = self.spec.is_first_stage && self.spec.is_last_stage;

        // A generation request must carry at least one prompt token; an empty
        // prompt would otherwise emit a fabricated token with no inference (and
        // on the static path skip the position-0 ring reset).
        if prefill && tokens.is_empty() {
            return Err(EngineError::Backend(
                "empty prompt: no tokens to prefill".into(),
            ));
        }

        let next_token = if self.static_kv.is_some() {
            // Static (NPU): one token per inference (static_seq == 1). Prefill
            // round-trips the whole pipeline once per prompt token so every
            // stage's KV ring advances in lockstep; the token produced from
            // the final prompt token is the first generated token.
            if prefill {
                self.position = 0;
                if let Some(sk) = self.static_kv.as_ref() {
                    if tokens.len() > sk.past_len {
                        warn!(
                            prompt_tokens = tokens.len(),
                            past_len = sk.past_len,
                            "prompt exceeds the static KV window (static_context-1); earliest \
                             tokens will be evicted — attention degrades to a sliding window"
                        );
                    }
                }
            }
            let nt = if prefill && self.prefill.is_some() {
                // Chunked prefill: up to C prompt tokens per inference
                // instead of one — stage weights stream from DRAM once per
                // chunk (a ~C× cut in prefill weight traffic), and the wide
                // compute-bound matmuls run on the prefill device
                // (`--prefill-device`, e.g. the NPU) while `--device` keeps
                // the bandwidth-lean seq=1 decode loop. Chunks are CAPPED at
                // the KV window (`chunk_take`): any prompt tail whose rows
                // would sit past `past_len` steps one token at a time through
                // the decode model, so the cap itself introduces no divergence
                // from the seq=1 path in any regime, including over-window
                // prompts (the KV ring state matches; greedy tokens can still
                // fork at an argmax near-tie — see `assert_parity`). The token
                // from the final real row is the first generated token, exactly
                // as in the seq=1 path.
                let c = self.prefill.as_ref().map(|p| p.seq).unwrap_or(1);
                let past_len = self.static_kv.as_ref().map(|sk| sk.past_len).unwrap_or(0);
                let mut nt = 0i32;
                let mut idx = 0usize;
                for step in chunked_prefill_steps(c, tokens.len(), self.position, past_len) {
                    let chunk_start = step.start;
                    let take = step.take;
                    let ts = std::time::Instant::now();
                    let (token, wire) = if step.chunked() {
                        // Lazy so a prompt that never chunks (1-token, or
                        // fully over-window) skips a parked model's reload.
                        self.ensure_prefill_loaded()?;
                        let is_final_chunk = idx + take == tokens.len();
                        // Single-stage: nothing reads a non-final chunk's
                        // logits — skip the [1,C,vocab] copy + convert.
                        let want_output = !single_stage || is_final_chunk;
                        let (out, shape) = self.run_first_chunk(
                            &tokens[idx..idx + take],
                            chunk_start,
                            want_output,
                        )?;
                        let alpha = ts.elapsed();
                        self.position += take as i64;
                        idx += take;
                        if let Some(a) = self.active.as_mut() {
                            a.t_alpha_compute += alpha;
                        }
                        if single_stage && !is_final_chunk {
                            (nt, std::time::Duration::ZERO)
                        } else {
                            self.resolve_next_token_chunk(
                                &out,
                                &shape,
                                take,
                                single_stage,
                                chunk_start,
                            )?
                        }
                    } else {
                        // Window cap (or a 1-token remainder): one seq=1 step
                        // through the decode model — the exact sliding-window
                        // semantics for over-window rows.
                        let (out, shape) = self.run_first(&[tokens[idx]], chunk_start)?;
                        let alpha = ts.elapsed();
                        self.position += 1;
                        idx += 1;
                        if let Some(a) = self.active.as_mut() {
                            a.t_alpha_compute += alpha;
                        }
                        self.resolve_next_token(
                            &out,
                            &shape,
                            single_stage,
                            chunk_start,
                            chunk_start,
                            false,
                        )?
                    };
                    nt = token;
                    if let Some(a) = self.active.as_mut() {
                        a.t_wire += wire;
                    }
                }
                nt
            } else {
                let mut nt = 0i32;
                for &t in &tokens {
                    let position = self.position;
                    let ts = std::time::Instant::now();
                    let (out, shape) = self.run_first(&[t], position)?;
                    let alpha = ts.elapsed();
                    self.position += 1;
                    // Static prefill round-trips per prompt token — each reply
                    // covers one token's relay compute, so it is never a
                    // prefill-budget wait.
                    let (token, wire) = self.resolve_next_token(
                        &out,
                        &shape,
                        single_stage,
                        position,
                        position,
                        false,
                    )?;
                    nt = token;
                    if let Some(a) = self.active.as_mut() {
                        a.t_alpha_compute += alpha;
                        a.t_wire += wire;
                    }
                }
                nt
            };
            if prefill {
                if let Some(a) = self.active.as_mut() {
                    a.t_prefill = a.started.elapsed();
                }
                // Prefill phase over: with --park-prefill, release the
                // prefill model's resident weights until the next task.
                self.park_prefill_model();
            }
            nt
        } else {
            // Stateful: KV is internal, all dims dynamic. Cold feeds the whole prompt at position 0;
            // warm-resume feeds the suffix at position = real KV depth, where mask_len = kv_depth +
            // input_len holds, so one batched forward works. (The per-token feed it replaces was a
            // workaround for the now-fixed off-by-one and stalled the suffix past the gateway deadline.)
            let position = self.position;
            let ts = std::time::Instant::now();
            let (out, shape) = self.run_first(&tokens, position)?;
            let alpha = ts.elapsed();
            self.position += tokens.len() as i64;
            // 1-token prompt prefill costs the same downstream as a decode
            // step — keep the strict deadline (mirrors step_middle's
            // shape[1] > 1) so wedge eviction stays fast.
            let (nt, wire) = self.resolve_next_token(
                &out,
                &shape,
                single_stage,
                position,
                position + tokens.len() as i64 - 1,
                prefill && tokens.len() > 1,
            )?;
            if let Some(a) = self.active.as_mut() {
                a.t_alpha_compute += alpha;
                a.t_wire += wire;
                if prefill {
                    a.t_prefill = a.started.elapsed();
                }
            }
            nt
        };

        self.emit_token(next_token)
    }

    /// Chunk analog of `resolve_next_token`. `out` carries exactly the real
    /// rows `[1, take, X]` (run_first_chunk drops pads before conversion):
    /// argmax the last row locally when single-stage, otherwise forward the
    /// rows downstream — preceded by the chunk-start position frame — and
    /// await the token. A chunk reply waits on whole-chunk compute across
    /// every remaining stage, so it gets the widened prefill budget when
    /// take > 1.
    fn resolve_next_token_chunk(
        &mut self,
        out: &[f32],
        shape: &[usize],
        take: usize,
        single_stage: bool,
        chunk_start: i64,
    ) -> EngineResult<(i32, std::time::Duration)> {
        if single_stage {
            let Some(active) = self.active.as_mut() else {
                return Ok((
                    pick_chunk_token(out, shape, take, chunk_start, 0, None)?,
                    std::time::Duration::ZERO,
                ));
            };
            let prompt_len = active.prompt_ids.len();
            let task = &mut active.task;
            let token = structured::pick_or_drop(
                &mut active.grammar,
                |grammar| pick_chunk_token(out, shape, take, chunk_start, prompt_len, grammar),
                |grammar, e| structured::drop_failed_grammar(task, grammar, e),
            )?;
            return Ok((token, std::time::Duration::ZERO));
        }
        let x = *shape.last().unwrap_or(&0);
        if x == 0 || out.len() != take * x {
            return Err(EngineError::Backend(format!(
                "chunk output size mismatch: len {} shape {shape:?} take {take}",
                out.len()
            )));
        }
        let ts = std::time::Instant::now();
        // The tail picks from the chunk's last real row.
        let last_row_position = chunk_start + take as i64 - 1;
        let token =
            self.exchange_downstream(out, [1, take, x], chunk_start, last_row_position, take > 1)?;
        Ok((token, ts.elapsed()))
    }

    /// From a first-stage output, produce the next token: argmax locally when
    /// this is the only stage, otherwise forward the hidden state downstream
    /// and await the token from the pipeline tail. Returns the token + the
    /// wire round-trip time (zero for single-stage). `last_row_position` is
    /// the absolute position of the last row fed, which decides whether a
    /// grammar task's mask applies (see [`pick_next_token`]).
    fn resolve_next_token(
        &mut self,
        out: &[f32],
        shape: &[usize],
        single_stage: bool,
        position: i64,
        last_row_position: i64,
        prefill: bool,
    ) -> EngineResult<(i32, std::time::Duration)> {
        if single_stage {
            let Some(active) = self.active.as_mut().filter(|a| a.grammar.is_some()) else {
                return Ok((argmax_logits(out, shape)?, std::time::Duration::ZERO));
            };
            let row = logits_row_count(out, shape)? - 1;
            let prompt_len = active.prompt_ids.len();
            let task = &mut active.task;
            let token = structured::pick_or_drop(
                &mut active.grammar,
                |grammar| pick_next_token(out, shape, row, last_row_position, prompt_len, grammar),
                |grammar, e| structured::drop_failed_grammar(task, grammar, e),
            )?;
            Ok((token, std::time::Duration::ZERO))
        } else {
            let s3 = to_shape3(shape);
            let ts = std::time::Instant::now();
            let token = self.exchange_downstream(out, s3, position, last_row_position, prefill)?;
            Ok((token, ts.elapsed()))
        }
    }

    /// Decode the delta text for `next_token`, append it to the active task,
    /// check stop conditions, and build the streamed chunk. Shared by the
    /// static and stateful first-stage paths.
    fn emit_token(&mut self, next_token: i32) -> EngineResult<Vec<(TaskId, Chunk)>> {
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| EngineError::Backend("emit_token with no active task".into()))?;
        // Structured output: the matcher advances past the committed token; a
        // token it rejects fails the task (the caller attributes the error).
        let grammar_finished =
            commit_task_token(&mut active.task, &mut active.grammar, next_token)?;
        active.last_token = next_token;
        active.generated.push(next_token);

        // Stop conditions first: they decide `running`, which tells
        // `advance_emitted` whether it may hold back an unresolved
        // replacement-char run or must flush it.
        let max_tokens = active.task.max_tokens.max(1) as usize;
        let is_eos = self.eos_token_ids.contains(&(next_token as u32));
        let finish = token_finish(active.generated.len(), max_tokens, is_eos, grammar_finished);
        let is_final = finish.is_some();
        let task_id = active.task.task_id.clone();

        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| EngineError::Backend("first stage requires tokenizer".into()))?;
        let (delta, resynced) = emitted_delta(
            tok,
            &active.generated,
            &mut active.emitted,
            !is_final,
            &self.tool_markers,
        )
        .map_err(|e| EngineError::Backend(format!("tokenizer decode: {e}")))?;
        if resynced {
            warn!(task = %task_id, "detokenizer decode diverged; re-anchored");
        }
        // The prompt as sent (the resume seed is appended to `prompt_ids`
        // and counted in `generated`). Reported on the first new token and
        // on the final chunk.
        let prompt_tokens = active
            .prompt_ids
            .len()
            .saturating_sub(active.resume_seed_len) as u32;
        let first_new = active.generated.len() == active.resume_seed_len + 1;
        let chunk = single_task_token_chunk(
            task_id.clone(),
            next_token,
            delta,
            is_final,
            first_new,
            prompt_tokens,
            // A grammar finish is a stop too, as EOS is.
            is_eos || grammar_finished,
        );

        if is_final {
            let elapsed = active.started.elapsed();
            let tok_s = active.generated.len() as f64 / elapsed.as_secs_f64();
            let alpha_ms = active.t_alpha_compute.as_millis() as u64;
            let wire_ms = active.t_wire.as_millis() as u64;
            let total_ms = elapsed.as_millis() as u64;
            let other_ms = total_ms.saturating_sub(alpha_ms).saturating_sub(wire_ms);
            // prefill_ms ~ TTFT (prompt consumption through the first
            // generated token); decode_tok_s excludes it so the two phases —
            // which may run on different devices — are visible separately.
            let prefill_ms = active.t_prefill.as_millis() as u64;
            let decode_s = elapsed.saturating_sub(active.t_prefill).as_secs_f64();
            let decode_tok_s = if active.generated.len() > 1 && decode_s > 0.0 {
                (active.generated.len() - 1) as f64 / decode_s
            } else {
                tok_s
            };
            info!(
                task = %task_id,
                tokens = active.generated.len(),
                elapsed_s = elapsed.as_secs_f64(),
                tok_s,
                prefill_ms,
                decode_tok_s,
                alpha_ms,
                wire_ms,
                other_ms,
                "ov-runtime task done"
            );
            // One side of the warm-or-cold choice: what a cold prefill costs per prompt token here.
            #[cfg(feature = "kv_coord")]
            if let Some(sample) = cold_cost_sample(
                active.warm_prefix,
                active.prompt_ids.len(),
                active.t_prefill,
                active.acks_owed_at_start,
            ) {
                self.cold_prefill_cost
                    .record(sample, active.prompt_ids.len());
            }
            if std::env::var("CASCADIA_PERF_DUMP").is_ok_and(|v| v == "1") {
                dump_decode_profile(&self.runtime);
            }
            // Issue-34: capture the full post-turn KV under (prompt + generated) for warm-pull.
            // Best-effort + gated — off-rig get_state_blob returns Stub, so nothing is cached.
            #[cfg(feature = "kv_coord")]
            {
                let mut full: Vec<i32> = active.prompt_ids.iter().map(|&t| t as i32).collect();
                // Skip the resume seed: `prompt_ids` already carries those ids.
                full.extend_from_slice(
                    &active.generated[active.resume_seed_len.min(active.generated.len())..],
                );
                // H.1b R2: the namespace this turn belongs to, read off THIS task's own state —
                // never off a plane-asserted value, which describes a pulled entry, not this turn.
                let tenant = active.task.tenant.clone();
                match self.runtime.get_state_blob() {
                    Ok(blob) => {
                        // Multi-stage head: broadcast CAPTURE so every downstream rank snapshots its
                        // slice under this turn's content epoch. Best-effort. Single-stage (no
                        // downstream) skips straight to the local stash.
                        if self.kv_stateful()
                            && self.downstream.is_some()
                            && !self.spec.is_last_stage
                        {
                            let epoch = crate::kv_coordination::synth_epoch(&full);
                            if let Err(e) = self.send_capture_downstream(epoch, &full, &tenant) {
                                warn!(error = %e, "ov-runtime: CAPTURE broadcast failed (best-effort)");
                            }
                        }
                        // Mirror into the lock-free holder cache so a busy node can serve this turn's
                        // KV to a moved peer without the engine lock.
                        self.kv_share
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .capture(&tenant, full.clone(), blob.clone());
                        self.kv.capture(&tenant, full, blob);
                    }
                    Err(e) => tracing::debug!(error = %e, "get_state_blob skipped (no KV capture)"),
                }
            }
            self.active = None;
        }

        Ok(vec![(task_id, chunk)])
    }

    /// One static-KV (NPU) inference for the token at absolute `position`.
    /// Feeds `primary_in` ("input_ids" on the first stage, "hidden_states" on
    /// a relay stage) + attention_mask + position_ids + this stage's KV ring,
    /// runs, absorbs the new token's K/V from `present`, and returns output 0
    /// (logits on the head stage, hidden_states otherwise). The ring resets at
    /// `position == 0`, so this is correct for any stage in a pipeline.
    fn static_infer(
        &mut self,
        use_hidden: bool,
        in_dtype: ShimDType,
        in_shape: &[usize],
        in_bytes: &[u8],
        position: i64,
    ) -> EngineResult<(ShimDType, Vec<usize>, Vec<u8>)> {
        // Align the ring to this absolute position (resets at position 0) and
        // refresh the reusable mask buffer.
        {
            let sk = self.static_kv.as_mut().unwrap();
            sk.begin_token(position as usize);
            sk.write_mask_bytes();
        }
        let pos_bytes = position.to_le_bytes();

        // Feed primary input + mask + position + the per-layer past-KV ring.
        // self.runtime (mut) and self.static_kv (shared) are disjoint fields,
        // so we borrow cached names + ring buffers directly — no per-token
        // string or buffer allocation.
        {
            let sk = self.static_kv.as_ref().unwrap();
            let in_main = if use_hidden {
                sk.hidden_in.as_deref()
            } else {
                sk.ids_in.as_deref()
            }
            .ok_or_else(|| EngineError::Backend("static IR missing primary input".into()))?;
            self.runtime
                .set_input(in_main, in_dtype, in_shape, in_bytes)
                .map_err(map_ov_err)?;
            self.runtime
                .set_input(
                    &sk.attn_in,
                    ShimDType::I64,
                    &[1, sk.context],
                    &sk.mask_bytes,
                )
                .map_err(map_ov_err)?;
            self.runtime
                .set_input(&sk.pos_in, ShimDType::I64, &[1, 1], &pos_bytes)
                .map_err(map_ov_err)?;
            let shape = [1, sk.kv_heads, sk.past_len, sk.head_dim];
            for (li, layer) in sk.layers.iter().enumerate() {
                self.runtime
                    .set_input(&layer.key_in, sk.kv_dtype, &shape, &sk.key_buf[li])
                    .map_err(map_ov_err)?;
                self.runtime
                    .set_input(&layer.val_in, sk.kv_dtype, &shape, &sk.val_buf[li])
                    .map_err(map_ov_err)?;
            }
        }
        self.runtime.infer().map_err(map_ov_err)?;

        // Primary output (index 0): logits on the head stage, hidden_states
        // otherwise — the static export emits it before the present.* outputs.
        let (odt, oshape, obytes) = self.runtime.output(0).map_err(map_ov_err)?;

        // Absorb the new token's K/V. Validate each present.* output's byte
        // length AND shape against [1, kv_heads, context, head_dim] so a
        // dtype/factorization mismatch is a clear error, not silent corruption.
        let (n, expect, kvh, ctx, hd) = {
            let sk = self.static_kv.as_ref().unwrap();
            (
                sk.layers.len(),
                sk.present_layer_bytes(),
                sk.kv_heads,
                sk.context,
                sk.head_dim,
            )
        };
        let want_shape = [1usize, kvh, ctx, hd];
        for li in 0..n {
            let (ko, vo) = {
                let l = &self.static_kv.as_ref().unwrap().layers[li];
                (l.key_out, l.val_out)
            };
            let (_, kshape, kpres) = self.runtime.output(ko).map_err(map_ov_err)?;
            let (_, vshape, vpres) = self.runtime.output(vo).map_err(map_ov_err)?;
            if kpres.len() != expect
                || vpres.len() != expect
                || kshape != want_shape
                || vshape != want_shape
            {
                return Err(EngineError::Backend(format!(
                    "static present.{li} mismatch: key shape={kshape:?} len={} val shape={vshape:?} \
                     len={}; expected shape {want_shape:?} ({expect} bytes f16). Check \
                     num_kv_heads/head_dim/KV dtype in stage_config.",
                    kpres.len(),
                    vpres.len(),
                )));
            }
            let sk = self.static_kv.as_mut().unwrap();
            sk.absorb_layer(li, false, &kpres);
            sk.absorb_layer(li, true, &vpres);
        }
        Ok((odt, oshape, obytes))
    }

    /// Re-create a parked prefill compilation (no-op while loaded or without
    /// a variant). Reload cost is logged; with a CACHE_DIR-backed compile the
    /// reload comes from the OV blob/UMD cache rather than a cold compile.
    fn ensure_prefill_loaded(&mut self) -> EngineResult<()> {
        let parked = self.prefill.as_ref().is_some_and(|p| p.runtime.is_none());
        if !parked {
            return Ok(());
        }
        let src = self.prefill_reload.as_ref().ok_or_else(|| {
            EngineError::Backend("parked prefill model without a reload source".into())
        })?;
        let ts = std::time::Instant::now();
        let plugin = PluginConfig {
            entries: src.plugin_entries.clone(),
        };
        let prt = if let Some(blob) = &src.blob {
            OvRuntime::import_blob(blob, &src.device, &import_plugin(&plugin))
                .map_err(map_ov_err)
                .map_err(|e| {
                    EngineError::Backend(format!("prefill blob re-import on {}: {e}", src.device))
                })?
        } else {
            OvRuntime::compile(&src.xml, &src.device, &plugin)
                .map_err(map_ov_err)
                .map_err(|e| {
                    EngineError::Backend(format!("prefill reload on {}: {e}", src.device))
                })?
        };
        if let Some(pf) = self.prefill.as_mut() {
            pf.runtime = Some(prt);
        }
        info!(
            reload_ms = ts.elapsed().as_millis() as u64,
            device = %src.device,
            "prefill model reloaded (was parked)"
        );
        Ok(())
    }

    /// `--park-prefill`: drop the prefill CompiledModel, releasing its
    /// resident weight copy until the next prefill. Wiring and buffers stay.
    /// Cheap no-op when disabled, already parked, or no variant exists.
    fn park_prefill_model(&mut self) {
        if !self.park_prefill {
            return;
        }
        if let Some(pf) = self.prefill.as_mut() {
            if pf.runtime.take().is_some() {
                info!("prefill model parked (resident weights freed until next prefill)");
            }
        }
    }

    /// True when this stage keeps its KV in OV internal state (neither the
    /// static host-side ring nor the packed multi-slot variant). Only such a
    /// stage depends on `reset_state`, and only its relays reset on the
    /// multi-token-frame heuristic in `relay_middle_body`/`relay_last_body`.
    fn is_stateful(&self) -> bool {
        self.static_kv.is_none() && self.packed.is_none()
    }

    /// Issue #76: return the engine to a clean between-requests state after a
    /// re-attach. UNCONDITIONAL — unlike `cancel`, it does not gate on
    /// `self.active`, because relay ranks never set `active` (assigned only at
    /// the head's admission), yet they are exactly the ranks that must reset
    /// their KV so the next request starts at position 0.
    /// Any failure here is `Backend` (never `PeerRejected`): it happens after
    /// the swap, so the runner fences the engine on it.
    fn reset_for_reattach(&mut self) -> EngineResult<()> {
        // Clear OV internal KV. Only the stateful path depends on it, so only
        // there is a failure fatal (Backend). Static/packed stages never gate on
        // OV state, so call it best-effort there, like `cancel` does.
        if self.is_stateful() {
            // The dead session may have applied a `set_state_blob` (a RESTORE
            // that landed before the link died, or a warm turn), whose residue
            // the cheap reset cannot clear: `clear_ov_state` rebuilds then.
            clear_ov_state(&mut self.runtime, &mut self.state_restored)?;
        } else {
            let _ = self.runtime.reset_state();
        }
        // Host-side static ring (static path); no-op allocation otherwise.
        if let Some(sk) = self.static_kv.as_mut() {
            sk.reset();
        }
        self.position = 0;
        // Packed path: retire every occupied slot so its KV region returns to
        // the free pool. Iterate by index; `retire` clears the slot's KV.
        if let Some(packed) = self.packed.as_mut() {
            for slot in 0..packed.slots.len() {
                if packed.slots[slot].is_some() {
                    packed.retire(slot);
                }
            }
        }
        self.active = None;
        self.consecutive_token_timeouts = 0;
        // Fresh stream => no orphan token can echo a stale inbound seq. Match a
        // freshly built engine's between-requests state (`build()` sets None);
        // it is set again on the next upstream recv before it is ever echoed.
        // `awaiting_token_seq` is NOT reset: it is monotonic for the engine's
        // lifetime so a re-formed generation cannot collide with an orphan of
        // the old one.
        self.inbound_seq = None;
        // Re-admit requests on the (now replaced) packed downstream wire.
        self.wire_dead.clear();
        // --park-prefill contract: a re-attach is a "task over, going idle"
        // transition, exactly like `cancel`. Free the prefill model's resident
        // weight copy now so it is not stranded until the next prefill. No-op
        // when parking is off.
        self.park_prefill_model();
        // KV-coordination warm-resume state (Issue-34 Option C). A parked slice
        // or a pending warm flag from the dead session must not apply later.
        #[cfg(feature = "kv_coord")]
        {
            self.kv_warm_pending = false;
            if self.kv_handoff.discard_any() {
                info!(target: "cascadia::kv", event = "kv_handoff_discarded_on_reattach");
            }
        }
        Ok(())
    }

    /// Run one chunked-prefill inference for `real` (<= C) tokens starting at
    /// absolute `position`, absorbing their K/V into the shared ring. Returns
    /// the primary output `[1, C, X]` bytes when `want_output`, else empty —
    /// a head stage's non-final chunks skip the whole-`[1,C,vocab]` shim copy
    /// since nothing reads it. The absorb (present.* reads) always happens.
    fn static_infer_chunk(
        &mut self,
        input: ChunkInput<'_>,
        real: usize,
        position: i64,
        want_output: bool,
    ) -> EngineResult<(ShimDType, Vec<usize>, Vec<u8>)> {
        // Split-borrow the ring and the prefill model: disjoint fields of
        // self, so ring buffers feed the prefill runtime with no staging copy
        // (beyond the shim's own per-input memcpy, common to every path).
        let (sk, pf) = match (self.static_kv.as_mut(), self.prefill.as_mut()) {
            (Some(sk), Some(pf)) => (sk, pf),
            _ => {
                return Err(EngineError::Backend(
                    "static_infer_chunk requires the static ring + a prefill variant".into(),
                ))
            }
        };
        if real == 0 || real > pf.seq {
            return Err(EngineError::Backend(format!(
                "chunk of {real} real tokens does not fit the prefill window (seq={})",
                pf.seq
            )));
        }
        if position < 0 {
            return Err(EngineError::Backend(format!(
                "negative chunk position {position}"
            )));
        }
        // Parked check FIRST: begin_token/write_prefill_mask mutate ring
        // state — advancing the cursor for a token whose K/V is never
        // absorbed would desync the ring if this error ever fires.
        let prt = pf.runtime.as_mut().ok_or_else(|| {
            EngineError::Backend(
                "prefill model is parked — callers must ensure_prefill_loaded first".into(),
            )
        })?;
        sk.begin_token(position as usize);
        sk.write_prefill_mask(&mut pf.mask_bytes, pf.context, real);

        // Primary input, converted/padded straight into the reusable
        // `primary_buf` (zero pads: masked out of attention, outputs unused,
        // KV never absorbed) — no intermediate per-chunk allocation.
        pf.primary_buf.clear();
        let in_main = match input {
            ChunkInput::Ids(ids) => {
                if ids.len() != real {
                    return Err(EngineError::Backend(format!(
                        "chunk ids len {} != real {real}",
                        ids.len()
                    )));
                }
                for t in ids {
                    pf.primary_buf.extend_from_slice(&t.to_le_bytes());
                }
                pf.primary_buf.resize(pf.seq * 8, 0);
                pf.ids_in.as_deref()
            }
            ChunkInput::Hidden(rows, hid) => {
                if hid == 0 || rows.len() != real * hid {
                    return Err(EngineError::Backend(format!(
                        "chunk hidden len {} != {real} rows of {hid}",
                        rows.len()
                    )));
                }
                for v in rows {
                    let h = half::f16::from_f32(*v);
                    pf.primary_buf.extend_from_slice(&h.to_bits().to_le_bytes());
                }
                pf.primary_buf.resize(pf.seq * hid * 2, 0);
                pf.hidden_in.as_deref()
            }
        }
        .ok_or_else(|| EngineError::Backend("prefill IR missing primary input".into()))?;

        // position_ids [1, C] = position..position+C; the pad tail continues
        // past the real tokens (masked + never absorbed, value irrelevant).
        pf.pos_buf.clear();
        for p in position..position + pf.seq as i64 {
            pf.pos_buf.extend_from_slice(&p.to_le_bytes());
        }

        match input {
            ChunkInput::Ids(_) => prt
                .set_input(in_main, ShimDType::I64, &[1, pf.seq], &pf.primary_buf)
                .map_err(map_ov_err)?,
            ChunkInput::Hidden(_, hid) => prt
                .set_input(in_main, ShimDType::F16, &[1, pf.seq, hid], &pf.primary_buf)
                .map_err(map_ov_err)?,
        }
        prt.set_input(
            &pf.attn_in,
            ShimDType::I64,
            &[1, pf.context],
            &pf.mask_bytes,
        )
        .map_err(map_ov_err)?;
        prt.set_input(&pf.pos_in, ShimDType::I64, &[1, pf.seq], &pf.pos_buf)
            .map_err(map_ov_err)?;
        let kv_shape = [1, sk.kv_heads, sk.past_len, sk.head_dim];
        for (li, layer) in pf.layers.iter().enumerate() {
            prt.set_input(&layer.key_in, sk.kv_dtype, &kv_shape, &sk.key_buf[li])
                .map_err(map_ov_err)?;
            prt.set_input(&layer.val_in, sk.kv_dtype, &kv_shape, &sk.val_buf[li])
                .map_err(map_ov_err)?;
        }
        prt.infer().map_err(map_ov_err)?;

        let primary = if want_output {
            prt.output(0).map_err(map_ov_err)?
        } else {
            (ShimDType::F16, Vec::new(), Vec::new())
        };

        // Absorb the `real` new tokens' K/V from each present.* (rows of
        // pf.context slots; chunk token t at slot past_len + t). Validate
        // length AND shape first, as the seq=1 path does.
        let expect = sk.kv_heads * pf.context * sk.head_dim * sk.elem_bytes;
        let want_shape = [1usize, sk.kv_heads, pf.context, sk.head_dim];
        for li in 0..pf.layers.len() {
            let (ko, vo) = (pf.layers[li].key_out, pf.layers[li].val_out);
            let (_, kshape, kpres) = prt.output(ko).map_err(map_ov_err)?;
            let (_, vshape, vpres) = prt.output(vo).map_err(map_ov_err)?;
            if kpres.len() != expect
                || vpres.len() != expect
                || kshape != want_shape
                || vshape != want_shape
            {
                return Err(EngineError::Backend(format!(
                    "prefill present.{li} mismatch: key shape={kshape:?} len={} val shape={vshape:?} \
                     len={}; expected shape {want_shape:?} ({expect} bytes f16). Check \
                     static_prefill_seq/static_prefill_context in stage_config.",
                    kpres.len(),
                    vpres.len(),
                )));
            }
            sk.absorb_layer_multi(li, false, &kpres, pf.context, position as usize, real);
            sk.absorb_layer_multi(li, true, &vpres, pf.context, position as usize, real);
        }
        Ok(primary)
    }

    /// Answer the upstream for an activation group this stage has ALREADY
    /// consumed: the sampled token, or [`NACK_TOKEN`] if the step failed.
    ///
    /// Once the group is off the wire the upstream is owed a reply. Returning
    /// the step's error without answering leaves it waiting out its whole token
    /// budget for a frame that will never come — a wasted deadline per failure,
    /// and on a relay rank the error is then swallowed by the loop and retried,
    /// so the upstream pays it again. The packed path states the same rule at
    /// `step_relay_packed`; this is the non-packed half of it.
    ///
    /// The body's error is what propagates, so the caller still sees why the
    /// step died. A send failure subsumes it via `nack_send_error`, which keeps
    /// the transport error outermost (it is what decides whether the relay loop
    /// exits) while carrying the root cause in its text — a dead upstream is
    /// exactly when the NACK cannot be delivered either.
    ///
    /// `acked`: the step was masked and this stage vouches for the chain below
    /// it (see [`masked_relay_answer`]), so the reply carries the
    /// acknowledgement.
    fn answer_upstream(
        &mut self,
        step: EngineResult<i32>,
        masked: bool,
        vouch: bool,
    ) -> EngineResult<()> {
        if let Err(e) = &step {
            warn!(error = %e, masked, vouch, "relay step failed; NACKing the upstream");
        }
        match self.send_token_to_upstream(&step, masked, vouch) {
            Ok(()) => step.map(|_| ()),
            Err(send_err) => Err(nack_send_error(send_err, step.as_ref().err())),
        }
    }

    /// Issue-34: consume the one-shot warm-resume flag. `true` ⇒ this prefill continues a RESTOREd
    /// state, so the worker must NOT reset. Always `false` in the default build (no-op).
    fn kv_consume_warm_pending(&mut self) -> bool {
        #[cfg(feature = "kv_coord")]
        {
            std::mem::take(&mut self.kv_warm_pending)
        }
        #[cfg(not(feature = "kv_coord"))]
        {
            false
        }
    }

    fn step_last(&mut self) -> EngineResult<()> {
        if self.packed.is_some() {
            return self.step_relay_packed();
        }
        // Before this point nothing is owed: a failed recv either got no group
        // at all, or lost frame alignment, in which case the socket is gone and
        // there is nothing to answer on. After it, `inbound_seq` is set and
        // every failure must answer.
        let step = self.recv_hidden_from_upstream()?;
        relay_upstream_step(self, step, true)
    }

    /// Everything `step_last` does between consuming the activation group and
    /// answering the upstream. Split out so the caller can turn any failure
    /// into an on-wire NACK instead of a silent one.
    fn relay_last_body(
        &mut self,
        hidden: Vec<f32>,
        shape: [usize; 3],
        pos_opt: Option<i64>,
        mask: Option<&[u32]>,
    ) -> EngineResult<i32> {
        // A seq=1 static frame means this task's prefill chunks are done —
        // with --park-prefill, release the prefill model's weights now.
        if pos_opt.is_some() && shape[1] == 1 {
            self.park_prefill_model();
        }
        let (out, out_shape) = match pos_opt {
            // Static (NPU): the carried absolute position drives the ring
            // (reset at 0); seq is always 1.
            Some(pos) => self.run_relay(&hidden, shape, pos)?,
            None => {
                // Reset on a fresh prefill UNLESS a RESTORE warm-resumed this rank (keep that state +
                // its position). The flag is consumed every prefill so it never leaks across turns.
                let warm = self.kv_consume_warm_pending();
                if shape[1] > 1 && !warm {
                    clear_ov_state(&mut self.runtime, &mut self.state_restored)?;
                    self.position = 0;
                }
                let r = self.run_relay(&hidden, shape, self.position)?;
                self.position += shape[1] as i64;
                r
            }
        };
        tail_pick(&out, &out_shape, mask)
    }

    fn step_middle(&mut self) -> EngineResult<()> {
        let res = if self.packed.is_some() {
            self.step_relay_packed()
        } else {
            // See `step_last`: nothing is owed until the group is consumed.
            match self.recv_hidden_from_upstream() {
                Ok(step) => {
                    let answered = relay_upstream_step(self, step, false);
                    self.escalate_if_downstream_is_gone(answered)
                }
                Err(e) => Err(e),
            }
        };
        self.close_injected_links_if_downstream_is_gone(res)
    }

    /// Issue #76: on injected streams a connection-fatal step parks the relay
    /// with its links still open (over TCP/UDS the process exit closes them).
    /// When the downstream is the dead link, nothing reads the upstream any
    /// more, so the previous stage would wait its whole token budget on every
    /// request. Close each injected link this stage holds, so that both
    /// neighbours see EOF at once. Called after the NACK for the request in
    /// flight went out. A downstream that is still open but used up its
    /// token-wait timeouts (`escalate_if_downstream_is_gone`) counts as dead.
    ///
    /// A fatal step whose downstream is still good (only the upstream died)
    /// closes nothing: a static stage may keep that downstream on re-attach.
    /// No-op on TCP/UDS links. Returns `res` unchanged.
    fn close_injected_links_if_downstream_is_gone(
        &self,
        res: EngineResult<()>,
    ) -> EngineResult<()> {
        if !matches!(&res, Err(e) if e.is_connection_fatal()) {
            return res;
        }
        let Some(down) = self.downstream.clone() else {
            return res;
        };
        let stalled = self.consecutive_token_timeouts >= RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT;
        let mut closed = 0;
        let downstream_gone = self.block_on(async {
            let mut d = down.lock().await;
            let gone = stalled || !d.is_connected();
            if gone && d.is_injected() && d.holds_stream() {
                d.close().await;
                closed += 1;
            }
            gone
        });
        if !downstream_gone {
            return res;
        }
        if let Some(up) = self.upstream.clone() {
            self.block_on(async {
                let mut u = up.lock().await;
                if u.is_injected() && u.holds_stream() {
                    u.close().await;
                    closed += 1;
                }
            });
        }
        // A repeated step finds nothing left to close and stays quiet.
        if closed > 0 {
            warn!(
                closed,
                "relay lost its downstream; closed its injected links so peers see EOF \
                 (re-attach all of them)"
            );
        }
        res
    }

    /// A middle rank whose downstream has stopped answering must eventually
    /// exit so the supervisor rebuilds the stage (on injected streams: park
    /// with its links closed, see `close_injected_links_if_downstream_is_gone`).
    ///
    /// Bounding the token wait made its failure NON-fatal, which is right for
    /// the head — it has no relay loop, it is driven by stream polls, and it
    /// dialed its downstream once and cannot re-dial, so tearing it down on a
    /// transient miss strands it permanently. A middle rank is the opposite
    /// case: it has a supervisor, and before the bounded recv its timeout
    /// classified fatal and produced exactly that rebuild. Without this, a
    /// permanently wedged (as opposed to closed) downstream leaves the relay
    /// loop backing off and retrying forever, with no self-heal and no
    /// operator-visible terminal state.
    ///
    /// Only CONSECUTIVE token-wait timeouts of plain steps count (a masked
    /// step's timeout proves only that a stage below can't mask; see
    /// `wait_token_reply`), and only timeouts: a NACK or
    /// a malformed frame proves bytes are still flowing, and
    /// `recv_token_from_downstream` resets the counter on both. Each timeout
    /// already costs a full token budget, so the threshold is a small count
    /// rather than a wall-clock window — no extra clock plumbing for the same
    /// answer.
    ///
    /// The escalation error is `Io(TimedOut)`, which `is_connection_fatal`
    /// answers structurally. It must not be a `Backend` string chosen to
    /// contain a fatal substring: that is the fragility the typed
    /// `BatchAborted` variant was introduced to end.
    fn escalate_if_downstream_is_gone(&mut self, res: EngineResult<()>) -> EngineResult<()> {
        if should_escalate(self.consecutive_token_timeouts, res.is_err()) {
            error!(
                timeouts = self.consecutive_token_timeouts,
                "downstream has not answered a token in {} consecutive attempts; this stage \
                 cannot re-dial it in-process, so it gives up on the link (over TCP/UDS it exits \
                 for the supervisor to rebuild the pipeline connection; on injected streams it \
                 waits for a re-attach)",
                self.consecutive_token_timeouts
            );
            return Err(EngineError::Io(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                format!(
                    "downstream stage stopped answering ({} consecutive token-wait timeouts); \
                     giving up on the link",
                    self.consecutive_token_timeouts
                ),
            )));
        }
        res
    }

    /// A middle stage's own part of a step: run its layers on the upstream's
    /// hidden rows. Returns the rows to forward, their shape, the position to
    /// stamp, and whether the downstream's reply gets the prefill budget.
    fn relay_middle_forward(
        &mut self,
        hidden: Vec<f32>,
        shape: [usize; 3],
        pos_opt: Option<i64>,
    ) -> EngineResult<(Vec<f32>, [usize; 3], i64, bool)> {
        // Multi-token hidden = prefill work downstream: a stateful
        // whole-prompt frame, or (static path) a prefill CHUNK — either way
        // the token reply waits on multi-token compute across every remaining
        // stage, so it gets the widened prefill budget. Seq=1 frames (decode
        // steps, tokenwise prefill) keep the strict decode deadline.
        let prefill_reply = shape[1] > 1;
        // A seq=1 static frame means this task's prefill chunks are done —
        // with --park-prefill, release the prefill model's weights now.
        if pos_opt.is_some() && shape[1] == 1 {
            self.park_prefill_model();
        }
        let (out, out_shape, fwd_pos) = match pos_opt {
            Some(pos) => {
                let (o, s) = self.run_relay(&hidden, shape, pos)?;
                (o, s, pos)
            }
            None => {
                let warm = self.kv_consume_warm_pending();
                if shape[1] > 1 && !warm {
                    clear_ov_state(&mut self.runtime, &mut self.state_restored)?;
                    self.position = 0;
                }
                let (o, s) = self.run_relay(&hidden, shape, self.position)?;
                self.position += shape[1] as i64;
                (o, s, 0)
            }
        };
        Ok((out, to_shape3(&out_shape), fwd_pos, prefill_reply))
    }
}

/// The engine's side of a non-packed relay step (see [`RelayStage`]).
impl RelayStage for OvRuntimeEngine {
    fn run_last(
        &mut self,
        hidden: Vec<f32>,
        shape: [usize; 3],
        pos: Option<i64>,
        mask: Option<&[u32]>,
    ) -> EngineResult<i32> {
        self.relay_last_body(hidden, shape, pos, mask)
    }

    /// Everything a middle does between consuming the activation group and
    /// its downstream reply: run its layers, forward with the mask. The
    /// downstream hop is part of the step, so a downstream failure (its NACK
    /// included) comes back as an Err and this stage NACKs its own upstream in
    /// turn, carrying an abort to the head however deep the pipeline is.
    fn run_and_forward(
        &mut self,
        hidden: Vec<f32>,
        shape: [usize; 3],
        pos: Option<i64>,
        mask: Option<&[u32]>,
    ) -> EngineResult<bool> {
        let (out, s3, fwd_pos, prefill_reply) = self.relay_middle_forward(hidden, shape, pos)?;
        self.send_hidden_downstream(&out, s3, fwd_pos, mask)?;
        Ok(prefill_reply)
    }

    fn wait_downstream(&mut self, prefill: bool, masked: bool) -> Result<i32, TokenWaitFailure> {
        let Some(downstream) = self.downstream.clone() else {
            return Err(TokenWaitFailure::Other(EngineError::Backend(
                "no downstream".into(),
            )));
        };
        self.wait_token(&downstream, prefill, masked)
    }

    fn reply_upstream(
        &mut self,
        step: EngineResult<i32>,
        masked: bool,
        vouch: bool,
    ) -> EngineResult<()> {
        self.answer_upstream(step, masked, vouch)
    }

    fn link_acked(&self) -> bool {
        self.mask_link.acked
    }

    fn note_acked_below(&mut self) {
        self.mask_link.on_acked();
    }

    fn still_answering_below(&mut self) -> bool {
        if !self.mask_link.reply_owed {
            return false;
        }
        if let Some(down) = self.downstream.clone() {
            crate::dist_spec::run_async_pub(
                &self.runtime_handle,
                drain_late_replies(&down, &self.control_acks_owed, &mut self.mask_link),
            );
        }
        self.mask_link.reply_owed
    }

    fn drop_warm_resume(&mut self) {
        let _ = self.kv_consume_warm_pending();
    }

    fn forward_probe(&mut self) -> EngineResult<()> {
        self.send_probe_downstream()
    }

    fn wait_probe(&mut self) -> Result<i32, TokenWaitFailure> {
        let Some(downstream) = self.downstream.clone() else {
            return Err(TokenWaitFailure::Other(EngineError::Backend(
                "no downstream".into(),
            )));
        };
        let awaiting = self.awaiting_token_seq;
        let budget = probe_wait_budget(self.mask_probe_timeout, &self.spec);
        let handle = self.runtime_handle.clone();
        crate::dist_spec::run_async_pub(
            &handle,
            probe_wait_reply(
                &downstream,
                awaiting,
                budget,
                &self.control_acks_owed,
                &mut self.mask_link,
            ),
        )
    }
}

impl Engine for OvRuntimeEngine {
    fn warmup(&mut self) {
        if !(self.spec.is_first_stage) {
            // Static relay/head stages: warm both compiled models with a
            // zeroed hidden row so one-time device init (graph JIT/upload —
            // seconds on a cold NPU) doesn't land on the first request's
            // prefill. The garbage KV is discarded by the position-0 ring
            // reset; nothing crosses the wire (run_relay* is stage-local).
            if self.static_kv.is_some() && self.hidden_size > 0 {
                let zero = vec![0f32; self.hidden_size];
                let hs = self.hidden_size;
                if let Err(e) = self.run_relay(&zero, [1, 1, hs], 0) {
                    warn!(error = %e, "ov-runtime relay warmup (decode model) failed");
                }
                if self.prefill.is_some() {
                    if let Err(e) = self.run_relay_chunk(&zero, [1, 1, hs], 0) {
                        warn!(error = %e, "ov-runtime relay warmup (prefill model) failed");
                    }
                }
                if let Some(sk) = self.static_kv.as_mut() {
                    sk.reset();
                }
                self.position = 0;
                info!("ov-runtime warmup ok (static relay)");
            } else {
                info!("ov-runtime warmup skipped on non-first stage");
            }
            return;
        }
        let tok = match self.tokenizer.clone() {
            Some(t) => t,
            None => {
                warn!("ov-runtime warmup skipped: no tokenizer");
                return;
            }
        };
        let enc = match tok.encode("Hi", false) {
            Ok(e) => e,
            Err(e) => {
                warn!(error = %e, "ov-runtime warmup tokenize failed");
                return;
            }
        };
        let ids: Vec<i64> = enc.get_ids().iter().map(|&u| u as i64).collect();
        // run_first processes one token per call on the static path, so warm
        // with a single token (enough to JIT the OV graph) regardless of path.
        let warm = &ids[..ids.len().min(1)];
        match self.run_first(warm, 0) {
            Ok(_) => {
                // Warm the chunked-prefill model too (a 1-token padded
                // chunk): its one-time first-inference cost otherwise
                // inflates the first real request's TTFT — the very metric
                // the phase split exists to improve.
                if self.prefill.is_some() && !warm.is_empty() {
                    // Ensure covers a future re-warm with --park-prefill:
                    // today warmup precedes any park, but that ordering is
                    // an invariant nothing else enforces.
                    if let Err(e) = self
                        .ensure_prefill_loaded()
                        .and_then(|_| self.run_first_chunk(warm, 0, true).map(|_| ()))
                    {
                        warn!(error = %e, "ov-runtime warmup (prefill model) failed");
                    }
                }
                if let Some(sk) = self.static_kv.as_mut() {
                    sk.reset();
                } else {
                    let _ = self.runtime.reset_state();
                }
                self.position = 0;
                info!("ov-runtime warmup ok");
            }
            Err(e) => warn!(error = %e, "ov-runtime warmup failed"),
        }
    }

    fn submit(&mut self, mut task: GenerationTask) -> EngineResult<()> {
        if !self.spec.is_first_stage {
            warn!("ov-runtime submit() ignored on non-first stage");
            return Err(EngineError::Backend(
                "non-first stage does not accept tasks directly".into(),
            ));
        }
        // Dead-wire latch: refuse before the request costs anything. This is
        // synchronous with the HTTP request, so the non-streaming path answers
        // 5xx (and the API's readiness tracker sees a failure) rather than
        // committing a 200 and delivering the same error inside a stream, and a
        // streaming client gets an attributed error immediately instead of
        // after a full local prefill. Connection-fatal by construction — see
        // `WireDeadLatch::fail_fast_error`.
        // DEBUG, not WARN: the latching `error!` is the operator signal, and it
        // is emitted once on purpose — a per-request WARN would flood exactly
        // the log the operator has to read it out of, at the request rate. Each
        // refusal is already visible to the caller as an attributed 5xx.
        if let Some(fatal) = self.wire_dead.fail_fast_error() {
            debug!(task = %task.task_id, cause = self.wire_dead.cause().unwrap_or_default(),
                   "refusing task: packed downstream link is dead");
            return Err(fatal);
        }
        if self.pending.iter().any(|p| p.task.task_id == task.task_id)
            || self
                .active
                .as_ref()
                .is_some_and(|a| a.task.task_id == task.task_id)
        {
            return Ok(());
        }
        if self.pending.len() >= crate::dist_spec::MAX_PENDING_TASKS {
            warn!(
                queued = self.pending.len(),
                cap = crate::dist_spec::MAX_PENDING_TASKS,
                "ov-runtime: pending queue at cap; rejecting task"
            );
            return Err(EngineError::QueueFull {
                queued: self.pending.len(),
                cap: crate::dist_spec::MAX_PENDING_TASKS,
            });
        }
        // Packed slots divide the KV window, so a prompt can be too long for a
        // slot while the model itself could hold it. Reject here rather than at
        // admission: submit() is synchronous with the HTTP request, so the
        // caller gets a 413 before any stream is opened — a streaming client
        // rejected mid-stream would already have had its 200 committed and
        // would receive a non-standard error frame instead.
        //
        // The unpacked static (NPU) ring is refused the same way. Only the prompt
        // counts: a resume carries tokens the original node already generated
        // past the ring through its sliding window, and continues the same way.
        let window = match (self.packed.as_ref(), self.static_kv.as_ref()) {
            (Some(packed), _) => Some((packed.kv.region, true)),
            (None, Some(sk)) => Some((sk.past_len, false)),
            (None, None) => None,
        };
        if let (Some((window, packed)), Some(tok)) = (window, self.tokenizer.as_ref()) {
            let n = tok
                .encode(task.prompt.clone(), false)
                .map_err(|e| EngineError::Backend(format!("tokenizer encode: {e}")))?
                .get_ids()
                .len();
            let refusal = if packed {
                packed_prompt_too_long(n, window)
            } else {
                static_prompt_too_long(n, window)
            };
            if let Some(msg) = refusal {
                warn!(task = %task.task_id, prompt_tokens = n, window, packed,
                      "refusing over-window prompt");
                return Err(EngineError::PromptTooLong(msg));
            }
        }
        if window.is_none() {
            crate::refuse_over_model_window(
                self.tokenizer.as_deref(),
                &task.prompt,
                self.prompt_window,
                task.resume_ids().map_or(0, <[i32]>::len),
            )?;
        }
        self.refuse_one_token_cold_prompt(&task)?;
        // A later stage that can't mask latched this pipeline: structured-output
        // tasks fail at once (5xx) instead of each stalling a token deadline;
        // a best-effort one runs unmasked instead.
        if task.grammar.is_some() && !self.spec.is_last_stage {
            read_latched_link(
                &self.runtime_handle,
                self.downstream.as_ref(),
                &self.control_acks_owed,
                &mut self.mask_link,
            );
            latched_link_check(&mut task, &self.mask_link, std::time::Instant::now())?;
        }
        let grammar = self
            .grammar_factory
            .admit(self.tokenizer.as_deref(), &mut task)?;
        structured::log_grammar_warnings("ov-runtime", &task.task_id, grammar.as_ref());
        self.pending.push(PendingTask { task, grammar });
        Ok(())
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        let result: EngineResult<Vec<(TaskId, Chunk)>> = if self.spec.is_first_stage {
            self.step_first()
        } else if self.spec.is_last_stage {
            self.step_last().map(|_| Vec::new())
        } else {
            self.step_middle().map(|_| Vec::new())
        };
        // Keep main's rate-limited WARN (a persistently-failing step() must
        // not flood logs), but surface the Err to the caller — step_first
        // already cleared active + reset_state, so callers can now tell
        // "engine failed" from "still prefilling" (both were empty vecs).
        match &result {
            Ok(v) => {
                // First-stage idle steps return Ok(empty) even mid-failure
                // (a failed step clears `active`; the next poll no-ops), so
                // only a step that did real work closes a failing streak.
                // Relay-stage Ok is always a completed relay round.
                if !v.is_empty() || !self.spec.is_first_stage {
                    if let Some(suppressed) = self.step_warn.on_success() {
                        info!(suppressed, "ov-runtime step recovered");
                    }
                }
            }
            Err(e) => match self.step_warn.on_failure(std::time::Instant::now()) {
                Some(StepWarn::First) => warn!(error = %e, "ov-runtime step failed"),
                Some(StepWarn::StillFailing { suppressed }) => {
                    warn!(error = %e, suppressed, "ov-runtime step still failing")
                }
                None => {}
            },
        }
        result
    }

    fn cancel(&mut self, task_id: &TaskId) {
        self.pending.retain(|p| p.task.task_id != *task_id);
        // Packed path: drop just this request's slot. Its KV region is cleared
        // and returned to the free pool immediately, so a disconnecting client
        // frees capacity for the next admission without disturbing the other
        // in-flight slots sharing the inference.
        if let Some(packed) = self.packed.as_mut() {
            if let Some(slot) = packed
                .slots
                .iter()
                .position(|s| s.as_ref().is_some_and(|t| t.task.task_id == *task_id))
            {
                packed.retire(slot);
                info!(task = %task_id, slot, in_flight = packed.occupied(),
                      "packed cancel: slot released");
            }
            return;
        }
        // Abandoning the active task mirrors the step-failure recovery:
        // clear it and reset generation state so the next pending task
        // activates immediately instead of waiting for this one to
        // drain max_tokens worth of inference on the device.
        if self
            .active
            .as_ref()
            .is_some_and(|a| a.task.task_id == *task_id)
        {
            info!(task = %task_id, "ov-runtime cancel: abandoning active task");
            self.active = None;
            let _ = self.runtime.reset_state();
            if let Some(sk) = self.static_kv.as_mut() {
                sk.reset();
            }
            self.position = 0;
            // Cancel is a "task over, going idle" transition — exactly what
            // --park-prefill exists for. Without this, a cancelled task
            // leaves the second weight copy resident until the NEXT task's
            // prefill completes.
            self.park_prefill_model();
        }
    }

    /// Issue #76: replace one or both pipeline streams in place and reset to a
    /// clean between-requests state, without reloading weights. A `None` field in
    /// `links` keeps that side. Called with the runner's engine lock held, so no
    /// `step()` is in flight. Order: validate (`validate_reattach`) -> swap each
    /// `Some` side inside its existing `Arc<Mutex<..>>` -> unconditional reset.
    fn reattach_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        // Validate BEFORE touching anything: a PeerRejected here means the
        // engine is untouched, which the runner relies on not to fence.
        validate_reattach(
            self.is_stateful(),
            cascadia_engine::LinkShape::pipeline(
                self.upstream.is_some(),
                self.downstream.is_some(),
            ),
            &links,
        )?;
        self.block_on(check_kept_downstream_live(
            self.downstream.clone(),
            links.downstream.is_none(),
        ))?;
        let cascadia_engine::StreamLinks {
            upstream,
            downstream,
            ..
        } = links;
        // `validate_reattach` only accepts sides this stage has, so the handle
        // lookups cannot miss. They are still resolved before any swap, so if
        // that ever broke the error is PeerRejected (engine untouched) rather
        // than Backend, which fences; an Err past the swaps is post-swap =>
        // Backend. `block_on` (never `blocking_lock()`) because this may run
        // on a runtime worker thread.
        let missing = |side: &str| {
            EngineError::PeerRejected(format!(
                "reattach: validated {side} has no handle on this stage"
            ))
        };
        let up = match upstream {
            Some(s) => Some((self.upstream.clone().ok_or_else(|| missing("upstream"))?, s)),
            None => None,
        };
        let down = match downstream {
            Some(s) => Some((
                self.downstream
                    .clone()
                    .ok_or_else(|| missing("downstream"))?,
                s,
            )),
            None => None,
        };
        if let Some((handle, s)) = up {
            self.block_on(cascadia_transport::attach_server(&handle, s));
            // A new connection: the fresh upstream's next repeat marker can't
            // stand for a mask the old one sent, and a late ack owed to the
            // old upstream means nothing to the fresh one.
            self.mask_recv.clear();
            self.mask_link.owed_late_ack = None;
        }
        if let Some((handle, s)) = down {
            self.block_on(cascadia_transport::attach_client(&handle, s));
            // Acks the old stream owed never arrive on the fresh one.
            clear_owed_acks(&self.control_acks_owed);
            // Neither does a masked reply, and what the link learned about
            // masks (evidence, latch, last mask sent) is the old peer's: the
            // fresh one may be an older or an upgraded build.
            self.mask_link.forget_peer_below();
            // The measured rate is the old link's. Kept, a slow or timed-out
            // reading would hold warm turns cold on a fast fresh link.
            #[cfg(feature = "kv_coord")]
            {
                self.restore_link_rate = LinkRate::default();
            }
        }
        self.reset_for_reattach()
    }

    #[cfg(feature = "kv_coord")]
    fn kv_coordination(&mut self) -> Option<&mut dyn cascadia_engine::KvCoordination> {
        Some(self)
    }

    #[cfg(feature = "kv_coord")]
    fn kv_holder(&self) -> Option<std::sync::Arc<dyn cascadia_engine::KvSnapshotHolder>> {
        Some(std::sync::Arc::new(crate::kv_coordination::OvKvHolder {
            cache: std::sync::Arc::clone(&self.kv_share),
            model_fp: self.kv_model_fingerprint(),
        }))
    }

    #[cfg(feature = "kv_coord")]
    fn kv_handoff(&self) -> Option<std::sync::Arc<dyn cascadia_engine::KvWarmHandoff>> {
        Some(std::sync::Arc::clone(&self.kv_handoff)
            as std::sync::Arc<dyn cascadia_engine::KvWarmHandoff>)
    }
}

#[cfg(feature = "kv_coord")]
impl OvRuntimeEngine {
    pub(crate) fn shard_spec(&self) -> &ShardSpec {
        &self.spec
    }
    pub(crate) fn tokenizer_ref(&self) -> Option<&Tokenizer> {
        self.tokenizer.as_deref()
    }
    pub(crate) fn kv_cache_mut(&mut self) -> &mut crate::kv_coordination::OvKvCache {
        &mut self.kv
    }
    /// Scrub the request after any `set_state_blob` — failed OR successfully applied then
    /// abandoned. `reset_state` only calls `VariableState::reset()`, which provably cannot clear
    /// post-`set_state` residue (see the shim's `recreate_request` doc); on `Err` the request may
    /// already be PARTIALLY restored, so the "cold" fallback would otherwise reprefill over half
    /// the donor's KV and emit wrong tokens with every guard green. Loud on failure — a failed
    /// scrub leaves donor state live, and every later turn on this request serves garbage.
    #[cfg(feature = "kv_coord")]
    fn scrub_after_set_state(&mut self, context: &str) {
        if let Err(e) = scrub_restore_now(&mut self.runtime, &mut self.state_restored) {
            error!(error = %e, context,
                "ov-runtime: recreate_request scrub failed; KV state may be dirty");
        }
    }
    /// Undo a plane arm: the local-state half of the chain `OPCODE_ABORT` rollback. The mailbox
    /// retraction that handler also does is `clear(epoch)` on this path. Idempotent.
    #[cfg(feature = "kv_coord")]
    pub(crate) fn abort_warm_resume_local(&mut self) {
        // The abort exists to undo a restore, and reset_state cannot scrub post-set_state
        // residue — rebuild the request (rare path; loud on failure via the helper).
        self.scrub_after_set_state("abort_warm_resume");
        self.kv_warm_pending = false;
        self.position = 0;
    }
    /// Drain the plane hand-off mailbox and apply the parked slice, if any. `true` ⇒ this rank is now
    /// armed warm, which is what makes the `RESTORE` verdict truthful in plane mode.
    ///
    /// Called from the `OPCODE_RESTORE` arm, not from the node's relay loop: the relay only iterates
    /// once `step()` has returned, by which point this rank has already cold-prefilled the whole turn
    /// and zeroed `position`, so a `set_state` there snaps the state backwards mid-turn and the output
    /// diverges. RESTORE lands before the turn's forward, so `kv_consume_warm_pending()` sees the arm
    /// and the prefill skips its implicit `reset_state`.
    ///
    /// It is also the only call site on the SAME stream as the commit that parks the slice. Driving it
    /// off the activation stream instead left the two unordered: at a short warm prefix the drain
    /// routinely ran first and the slice sat parked forever — rank cold under a warm head.
    #[cfg(feature = "kv_coord")]
    pub(crate) fn drain_kv_handoff(&mut self, expected_epoch: u64) -> bool {
        use crate::kv_coordination::HandoffReject;
        let Some(slot) = self.kv_handoff.take(expected_epoch) else {
            return false;
        };
        let fp = self.kv_model_fingerprint();
        let blob = match crate::kv_coordination::handoff_decision(&slot, fp, self.position) {
            Ok(blob) => blob,
            Err(HandoffReject::Validate) => {
                warn!(target: "cascadia::kv", event = "kv_handoff_validate_failed",
                    epoch = slot.epoch, rev = crate::kv_coordination::KV_ENGINE_REV, fp);
                return false;
            }
            Err(HandoffReject::Decode) => {
                warn!(target: "cascadia::kv", event = "kv_handoff_decode_failed", epoch = slot.epoch);
                return false;
            }
            Err(HandoffReject::TooLate(depth)) => {
                warn!(target: "cascadia::kv", event = "kv_handoff_too_late",
                    epoch = slot.epoch, position = self.position, depth);
                return false;
            }
        };
        if self.apply_warm_resume_blob(&blob) {
            info!(target: "cascadia::kv", event = "kv_handoff_applied_inline",
                epoch = slot.epoch, position = self.position,
                blob_digest = crate::kv_coordination::byte_digest(&blob));
            true
        } else {
            // set_state failed ⇒ this rank stays cold on a turn the commit path armed as warm, and
            // nothing on this side can undo that. The arm exists to make the failure greppable.
            warn!(target: "cascadia::kv", event = "kv_handoff_apply_failed",
                epoch = slot.epoch, position = self.position);
            false
        }
    }

    /// Plane warm-resume (§0(B)): set_state a pulled rank blob directly + arm warm, off the inference
    /// chain. Mirrors the carried-blob RESTORE path; the holder loop drives it via `apply_warm_resume`.
    #[cfg(feature = "kv_coord")]
    pub(crate) fn apply_warm_resume_blob(&mut self, blob: &[u8]) -> bool {
        // Captured BEFORE set_state so the ledger can show whether the engine had already advanced past
        // the resume depth when this landed — the timing candidate's signature.
        let pos_before = self.position;
        // Gate A attributes ~21.7 s of the warm turn to this call, but that figure is a DELTA between
        // two whole runs on different builds. Time it directly: our Rust-side marshalling measures
        // 147 ms on a 114.6 MB payload (`apply_path_cost_split`), so whatever lands here is
        // `ov::VariableState::set_state` and nothing else.
        let t_set_state = std::time::Instant::now();
        let set_state = self.runtime.set_state_blob(blob);
        let set_state_ms = t_set_state.elapsed().as_millis() as u64;
        match set_state {
            Ok(()) => {
                self.state_restored = true;
                self.position = crate::kv_coordination::kv_seq_from_blob(blob).unwrap_or(0) as i64;
                // Probe A+B (PLANE apply site). `position` settled the depth question (head 97 == tail
                // 97, mismatch refuted). What remains is whether the BYTES differ from the chain path's
                // and WHEN this lands relative to the turn — hence the digest plus the pre-apply
                // position. Compare `blob_digest` here against `ov_tail_restore_carried`'s for the same
                // prompt: equal ⇒ blob-content refuted and the timing ledger decides; unequal ⇒ the two
                // modes are applying different state and the keying/store path is the defect.
                info!(
                    position = self.position,
                    position_before = pos_before,
                    blob_digest = crate::kv_coordination::byte_digest(blob),
                    blob_len = blob.len(),
                    set_state_ms,
                    mode = "plane",
                    "ov-runtime: apply_warm_resume set position"
                );
                crate::kv_coordination::log_blob_tensors("apply_plane", 0, blob);
                self.kv_warm_pending = true;
                true
            }
            Err(e) => {
                warn!(error = %e, "ov-runtime: apply_warm_resume set_state failed; cold");
                self.scrub_after_set_state("plane apply_warm_resume failed");
                false
            }
        }
    }
}

/// CASCADIA_PERF_DUMP=1 (spike diagnostics): after a task finishes, print an
/// aggregated per-node profile of the decode model's LAST inference — one
/// representative decode token. Needs the model compiled with PERF_COUNT=YES
/// (pass it via the plugin properties). Times inflate under profiling; use
/// for ATTRIBUTION between node kinds, not absolute tok/s math.
fn dump_decode_profile(runtime: &OvRuntime) {
    let raw = match runtime.profiling() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("perf-dump unavailable: {e} (compile with PERF_COUNT=YES)");
            return;
        }
    };
    let mut by_type: std::collections::HashMap<String, (u64, u64, u32)> =
        std::collections::HashMap::new();
    let mut nodes: Vec<(String, String, u64)> = Vec::new();
    let mut total_us = 0u64;
    for line in raw.lines() {
        let mut it = line.split('\t');
        let (name, ntype, etype, real) = (
            it.next().unwrap_or(""),
            it.next().unwrap_or(""),
            it.next().unwrap_or(""),
            it.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0),
        );
        let cpu = it.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        total_us += real;
        let e = by_type.entry(ntype.to_string()).or_default();
        e.0 += real;
        e.1 += cpu;
        e.2 += 1;
        if real > 0 {
            nodes.push((name.to_string(), format!("{ntype}/{etype}"), real));
        }
    }
    let mut rows: Vec<_> = by_type.into_iter().collect();
    rows.sort_by_key(|(_, (real, _, _))| std::cmp::Reverse(*real));
    eprintln!("perf-dump: decode-infer total {total_us} us by node type:");
    for (ntype, (real, cpu, count)) in rows.iter().take(14) {
        eprintln!("  {ntype:<28} real {real:>8} us  cpu {cpu:>8} us  x{count}");
    }
    nodes.sort_by_key(|(_, _, real)| std::cmp::Reverse(*real));
    eprintln!("perf-dump: top nodes:");
    for (name, kind, real) in nodes.iter().take(10) {
        let short: String = name
            .chars()
            .rev()
            .take(48)
            .collect::<Vec<_>>()
            .iter()
            .rev()
            .collect();
        eprintln!("  {real:>8} us  {kind:<28} ...{short}");
    }
}

/// Resolve canonical input-port names ("input_ids", "attention_mask", ...)
/// of a compiled runtime via its alias lists. v5 IRs export ports under
/// conventional names but the IR's primary name is sometimes an internal node
/// id; the alias list carries the canonical name. Shared by the decode and
/// chunked-prefill compilations (same stage graph → same port names) and by
/// dist_spec's v5 loader — one resolver, so a port rename lands everywhere.
pub(crate) fn resolve_canonical_inputs(
    runtime: &OvRuntime,
) -> EngineResult<std::collections::HashMap<String, String>> {
    let mut canonical_inputs = std::collections::HashMap::new();
    let n_inputs = runtime.input_count();
    for canonical in [
        "input_ids",
        "hidden_states",
        "attention_mask",
        "position_ids",
        "beam_idx",
    ] {
        for idx in 0..n_inputs {
            let aliases = runtime.input_aliases(idx).map_err(map_ov_err)?;
            let primary = runtime.input_name(idx).map_err(map_ov_err)?;
            if aliases
                .iter()
                .any(|a| a == canonical || a.contains(canonical))
            {
                canonical_inputs.insert(canonical.to_string(), primary);
                break;
            }
        }
    }
    Ok(canonical_inputs)
}

/// Resolve a stateless static compilation's explicit `past_key_values.*`
/// input ports + `present.*` output indices, discovered contiguously from
/// layer 0, with a cross-check so a gap / renamed / folded port is a hard
/// error instead of silently building fewer layers. `what` labels errors
/// ("static shard" / "chunked-prefill variant").
fn resolve_static_layers(runtime: &OvRuntime, what: &str) -> EngineResult<Vec<StaticKvLayer>> {
    let n_inputs = runtime.input_count();
    let n_out = runtime.output_count();
    let mut layers: Vec<StaticKvLayer> = Vec::new();
    loop {
        let l = layers.len();
        let kin_s = format!("past_key_values.{l}.key");
        let vin_s = format!("past_key_values.{l}.value");
        let kout_s = format!("present.{l}.key");
        let vout_s = format!("present.{l}.value");
        let (mut key_in, mut val_in) = (None, None);
        for idx in 0..n_inputs {
            let al = runtime.input_aliases(idx).map_err(map_ov_err)?;
            if al.iter().any(|a| a.contains(&kin_s)) {
                key_in = Some(runtime.input_name(idx).map_err(map_ov_err)?);
            } else if al.iter().any(|a| a.contains(&vin_s)) {
                val_in = Some(runtime.input_name(idx).map_err(map_ov_err)?);
            }
        }
        let (key_in, val_in) = match (key_in, val_in) {
            (Some(k), Some(v)) => (k, v),
            _ => break,
        };
        let (mut key_out, mut val_out) = (None, None);
        for idx in 0..n_out {
            let al = runtime.output_aliases(idx).map_err(map_ov_err)?;
            if al.iter().any(|a| a.contains(&kout_s)) {
                key_out = Some(idx);
            } else if al.iter().any(|a| a.contains(&vout_s)) {
                val_out = Some(idx);
            }
        }
        let key_out =
            key_out.ok_or_else(|| EngineError::Backend(format!("{what} missing {kout_s}")))?;
        let val_out =
            val_out.ok_or_else(|| EngineError::Backend(format!("{what} missing {vout_s}")))?;
        layers.push(StaticKvLayer {
            key_in,
            val_in,
            key_out,
            val_out,
        });
    }
    if layers.is_empty() {
        return Err(EngineError::Backend(format!(
            "{what}: no past_key_values.* inputs found"
        )));
    }
    // Cross-check: the contiguous-from-0 discovery above stops at the
    // first missing index. Compare against the total number of
    // past_key_values.* input ports so a gap / renamed / folded port is
    // a hard error instead of silently building fewer layers.
    let mut kv_input_ports = 0usize;
    for idx in 0..n_inputs {
        let al = runtime.input_aliases(idx).map_err(map_ov_err)?;
        if al.iter().any(|a| a.contains("past_key_values.")) {
            kv_input_ports += 1;
        }
    }
    if kv_input_ports != layers.len() * 2 {
        return Err(EngineError::Backend(format!(
            "{what}: resolved {} contiguous KV layers ({} ports) but the IR has \
             {kv_input_ports} past_key_values.* input ports — a layer port is missing or \
             misnamed (gap in the past_key_values.N sequence)",
            layers.len(),
            layers.len() * 2,
        )));
    }
    Ok(layers)
}

// -------- Issue-34 §8 multi-stage CAPTURE over ov-runtime's frameless transport --------
//
// ov-runtime's wire has no frame-kind header — it's a bare positional WireTensor exchange (F16
// hidden, I64 position, I32 token). A control frame is an **I8** tensor (a dtype no real frame
// uses ⇒ collision-free): `[opcode | capture_body_bytes]`. Stateful shards only (static/NPU shards
// drive a host-side KV ring, not OV state, so they don't participate). All `kv_coord`-gated.
#[cfg(feature = "kv_coord")]
const OPCODE_CAPTURE: u8 = 1;
#[cfg(feature = "kv_coord")]
const OPCODE_CAPTURE_ACK: u8 = 2;
/// Consume: `RESTORE(epoch)` set_states a rank's pulled slice; the ACK's data[1] is an all-or-nothing
/// verdict. On a fail verdict the head `ABORT`s — every rank resets cold (a partial restore corrupts
/// output). `ABORT` also clears a stray `kv_warm_pending` so a cold turn re-prefills clean.
#[cfg(feature = "kv_coord")]
const OPCODE_RESTORE: u8 = 3;
#[cfg(feature = "kv_coord")]
const OPCODE_RESTORE_ACK: u8 = 4;
#[cfg(feature = "kv_coord")]
const OPCODE_ABORT: u8 = 5;
#[cfg(feature = "kv_coord")]
const OPCODE_ABORT_ACK: u8 = 6;
/// H.1b (R2): CAPTURE whose body also carries the TENANT the turn belongs to
/// (`capture_body_bytes_v2`). A separate opcode, not a wider `OPCODE_CAPTURE` body: the v1 codec
/// enforces an exact length and hard-errors `"bad CAPTURE body"` mid-chain on a mismatch, so
/// widening it in place would break any chain whose ranks run different builds. Emitted only for a
/// non-empty tenant, so a chain that never names one stays byte-for-byte on the v1 frame.
#[cfg(feature = "kv_coord")]
const OPCODE_CAPTURE_V2: u8 = 7;

/// Await a downstream control ack until `deadline_at` (`budget` is that deadline's length, for the
/// error text). Shared by the CAPTURE, RESTORE and ABORT exchanges.
///
/// Reads with the transport's frame-start deadline (`recv_token`), which times out only before a
/// frame starts, so a timeout never cuts a frame in half and the link stays aligned. A timed-out
/// wait pushes `own_ack` (the opcode of the ack it waited for) onto `owed`; the next read on the
/// link skips it when it arrives late. While reading, it also skips:
/// - a control ack owed by an EARLIER timed-out exchange (the link is in order, so it comes first);
/// - a seq-tagged token reply (NACK included) left by an earlier timed-out token wait: no control
///   exchange is ever answered with one.
///
/// Anything else is returned, and the caller checks its opcode. An ack that was never owed is
/// returned as is, so a wrong one stays a loud error.
///
/// Token replies are read in either shape (plain or structured-output acknowledged, see
/// [`decode_token_reply`]); `seen.stale_ack` is set when a skipped one was acknowledged (a tail
/// that masks, see [`MaskLink`]), and `seen.ack_read` when a control frame is returned.
#[cfg(feature = "kv_coord")]
#[allow(clippy::too_many_arguments)]
async fn recv_control_ack(
    g: &mut ActivationClient,
    deadline_at: std::time::Instant,
    budget: Duration,
    owed: &OwedAcks,
    own_ack: u8,
    what: &str,
    on_timeout: &str,
    seen: &mut AckWaitSeen,
) -> EngineResult<WireTensor> {
    let timed_out = || {
        owe_control_ack(owed, own_ack);
        EngineError::Backend(format!(
            "ov-runtime: {what} ack timed out after {budget:?} (the late ack is skipped when it \
             arrives); {on_timeout}"
        ))
    };
    let mut orphans_skipped = 0u32;
    loop {
        let remaining = deadline_at.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            return Err(timed_out());
        }
        let (t, _) = match g.recv_token(remaining).await {
            Ok(frame) => frame,
            Err(cascadia_transport::TransportError::FrameStartTimeout(_)) => {
                return Err(timed_out())
            }
            Err(e) => {
                // A non-fatal error leaves the link open, so this exchange's ack may still
                // arrive: owe it. A dropped socket will never deliver it, so owe nothing.
                if g.is_connected() {
                    owe_control_ack(owed, own_ack);
                }
                return Err(EngineError::Backend(e.to_string()));
            }
        };
        if skip_late_control_ack(&t, owed, what) {
            continue;
        }
        if let Ok((token, echo_seq, acked)) = decode_token_reply(&t) {
            // A late mask miss proves nothing about the chain.
            seen.stale_ack |= acked && token != MASK_MISS_TOKEN;
            if orphans_skipped == 0 {
                info!(
                    event = "ov_orphan_token_skipped_in_ack_wait",
                    token,
                    echo_seq,
                    what,
                    "skipped an orphan token reply of an earlier timed-out token wait; further \
                     ones in this wait are not logged"
                );
            }
            orphans_skipped += 1;
            continue;
        }
        seen.ack_read = true;
        return Ok(t);
    }
}

/// An exchange read a frame that is not its own ack: that ack is still on its way, so it is owed.
#[cfg(feature = "kv_coord")]
fn owe_unanswered_ack(owed: &OwedAcks, own_ack: u8, what: &str, got: &WireTensor) {
    warn!(
        event = "ov_ctrl_ack_mismatch",
        what,
        got_dtype = ?got.dtype,
        got_opcode = ?got.data.first().copied(),
        "read a frame that is not this exchange's ack; its ack is now owed"
    );
    owe_control_ack(owed, own_ack);
}

/// The wire body of `send_capture_downstream`: send the CAPTURE frame and await its ack within
/// `budget` (counted from before the send). A free function over the downstream link so the
/// loopback tests can drive it; `OvRuntimeEngine` needs a compiled IR to exist at all.
#[cfg(feature = "kv_coord")]
async fn capture_exchange(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    frame: &WireTensor,
    budget: Duration,
    owed: &OwedAcks,
    seen: &mut AckWaitSeen,
) -> EngineResult<()> {
    let deadline_at = std::time::Instant::now() + budget;
    let ack = {
        let mut g = downstream.lock().await;
        g.send(frame)
            .await
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        // Bounded like the RESTORE ack: a peer that errors on the frame (e.g. an old build meeting
        // CAPTURE_V2) never ACKs, and an unbounded wait wedges the head while it holds the
        // downstream lock. Timing out degrades exactly as a failed capture already does — the
        // caller warns and the turn simply isn't cached.
        recv_control_ack(
            &mut g,
            deadline_at,
            budget,
            owed,
            OPCODE_CAPTURE_ACK,
            "CAPTURE",
            "turn not cached",
            seen,
        )
        .await?
    };
    if ack.dtype == WireDType::I8 && ack.data.first() == Some(&OPCODE_CAPTURE_ACK) {
        Ok(())
    } else {
        owe_unanswered_ack(owed, OPCODE_CAPTURE_ACK, "CAPTURE", &ack);
        Err(EngineError::Backend("ov-runtime: bad CAPTURE ack".into()))
    }
}

/// The wire body of `send_restore_downstream`: send the RESTORE frame, await the ack within
/// `budget` (counted from before the send, see `restore_ack_budget`), and read the chain verdict.
/// The send can use up the whole budget on a slow link, so the wait after it never gets less than
/// `floor`. A free function over the downstream link so the loopback tests can drive it.
#[cfg(feature = "kv_coord")]
async fn restore_exchange(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    frame: &WireTensor,
    budget: Duration,
    floor: Duration,
    owed: &OwedAcks,
    seen: &mut AckWaitSeen,
) -> EngineResult<bool> {
    let started = std::time::Instant::now();
    let ack = {
        let mut g = downstream.lock().await;
        g.send(frame)
            .await
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        let budget = budget.max(started.elapsed() + floor);
        info!(
            frame_bytes = frame.data.len(),
            budget_s = budget.as_secs_f64(),
            send_ms = started.elapsed().as_millis() as u64,
            "ov_restore_sent"
        );
        recv_control_ack(
            &mut g,
            started + budget,
            budget,
            owed,
            OPCODE_RESTORE_ACK,
            "RESTORE",
            "cold reprefill",
            seen,
        )
        .await?
    };
    if ack.dtype == WireDType::I8 && ack.data.first() == Some(&OPCODE_RESTORE_ACK) {
        Ok(ack.data.get(1) == Some(&1))
    } else {
        owe_unanswered_ack(owed, OPCODE_RESTORE_ACK, "RESTORE", &ack);
        Err(EngineError::Backend("ov-runtime: bad RESTORE ack".into()))
    }
}

/// [`restore_exchange`] with the frame's [`restore_ack_budget`], timed: a frame of at least
/// [`LINK_RATE_MIN_FRAME_BYTES`] records a link-rate sample (frame bytes ÷ time from before the
/// send to the ack) into `link_rate`. The time covers the downstream's read and apply as well as
/// the wire, which is what a warm move costs.
///
/// A timed-out ack wait records bytes ÷ elapsed too, so that a very slow link learns to go cold.
/// While the budget is under its cap, that sample is below 1 MiB/s whatever the link's speed
/// (elapsed ≥ the budget, which allows 1 s per MiB on top of a fixed floor), so a single stall
/// on a fast link with a slow tail can also push the reading towards cold. [`LINK_RATE_MAX_AGE`]
/// bounds that: the reading expires and the next carried move re-measures. Any other failure
/// (send error, broken link, a frame that is not the ack) records nothing, since its time says
/// nothing about throughput.
#[cfg(feature = "kv_coord")]
async fn timed_restore_exchange(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    frame: &WireTensor,
    floor: Duration,
    recv_timeout: Duration,
    owed: &OwedAcks,
    link_rate: &LinkRate,
    seen: &mut AckWaitSeen,
) -> EngineResult<bool> {
    let budget = restore_ack_budget(frame.data.len(), floor, recv_timeout);
    let started = std::time::Instant::now();
    let res = restore_exchange(downstream, frame, budget, floor, owed, seen).await;
    let elapsed = started.elapsed();
    let timed_out = matches!(&res, Err(e) if e.to_string().contains("RESTORE ack timed out"));
    if res.is_ok() || timed_out {
        if let Some(sample) = link_rate_sample(frame.data.len(), elapsed) {
            let now = std::time::Instant::now();
            let mut g = link_rate.lock().unwrap_or_else(|e| e.into_inner());
            g.record(sample, now);
            info!(
                frame_bytes = frame.data.len(),
                elapsed_ms = elapsed.as_millis() as u64,
                timed_out,
                sample_bytes_per_s = sample.round() as u64,
                link_bytes_per_s = g.fresh(now).unwrap_or(0.0).round() as u64,
                "ov_restore_link_rate"
            );
        }
    }
    res
}

/// The wire body of `send_abort_downstream`: send ABORT, await the ack best-effort within `budget`
/// (counted from before the send). A timed-out ack, or a frame that is not the ABORT ack, still
/// leaves the ABORT ack owed.
#[cfg(feature = "kv_coord")]
async fn abort_exchange(
    downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    budget: Duration,
    owed: &OwedAcks,
    seen: &mut AckWaitSeen,
) -> EngineResult<()> {
    let deadline_at = std::time::Instant::now() + budget;
    let t = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_ABORT]);
    let mut g = downstream.lock().await;
    g.send(&t)
        .await
        .map_err(|e| EngineError::Backend(e.to_string()))?;
    // Best-effort ack, bounded: a silent downstream must not wedge the abort path.
    if let Ok(ack) = recv_control_ack(
        &mut g,
        deadline_at,
        budget,
        owed,
        OPCODE_ABORT_ACK,
        "ABORT",
        "best-effort",
        seen,
    )
    .await
    {
        if !(ack.dtype == WireDType::I8 && ack.data.first() == Some(&OPCODE_ABORT_ACK)) {
            owe_unanswered_ack(owed, OPCODE_ABORT_ACK, "ABORT", &ack);
        }
    }
    Ok(())
}

#[cfg(feature = "kv_coord")]
impl OvRuntimeEngine {
    /// True once this rank holds OV state worth coordinating (stateful, post-load).
    fn kv_stateful(&self) -> bool {
        self.static_kv.is_none()
    }

    /// Head/middle → downstream: send `CAPTURE(epoch, tokens)` as an I8 control tensor, await the ACK.
    /// A non-empty `tenant` upgrades the frame to `OPCODE_CAPTURE_V2` so the downstream rank — which
    /// never sees the `GenerationTask` — can tag its own capture with the same namespace.
    fn send_capture_downstream(
        &mut self,
        epoch: u64,
        tokens: &[i32],
        tenant: &str,
    ) -> EngineResult<()> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        let mut data = if tenant.is_empty() {
            vec![OPCODE_CAPTURE]
        } else {
            vec![OPCODE_CAPTURE_V2]
        };
        if tenant.is_empty() {
            data.extend_from_slice(&crate::kv_coordination::capture_body_bytes(epoch, tokens));
        } else {
            data.extend_from_slice(&crate::kv_coordination::capture_body_bytes_v2(
                epoch, tokens, tenant,
            ));
        }
        let t = WireTensor::new(WireDType::I8, [1, 1, data.len() as u32], data);
        let mut seen = AckWaitSeen::default();
        let r = self.block_on(capture_exchange(
            &downstream,
            &t,
            RESTORE_ACK_TIMEOUT,
            &self.control_acks_owed,
            &mut seen,
        ));
        self.control_ack_seen(seen);
        r
    }

    /// Worker → upstream: ACK a control frame (`payload` carries e.g. the RESTORE verdict).
    fn send_control_ack_upstream(&mut self, ack_opcode: u8, payload: &[u8]) -> EngineResult<()> {
        let upstream = self
            .upstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no upstream".into()))?;
        let mut data = vec![ack_opcode];
        data.extend_from_slice(payload);
        let t = WireTensor::new(WireDType::I8, [1, 1, data.len() as u32], data);
        self.block_on(async move {
            let mut g = upstream.lock().await;
            g.send(&t).await
        })
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        info!(ack_opcode, "ov_tail_ctrl_ack_sent");
        Ok(())
    }

    /// Head/middle → downstream: `RESTORE(epoch)`; returns the chain's all-or-nothing verdict
    /// (ACK data[1] == 1 ⇒ every downstream rank restored). `Ok(false)` ⇒ caller must `ABORT` + cold.
    fn send_restore_downstream(&mut self, epoch: u64) -> EngineResult<bool> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        let mut data = vec![OPCODE_RESTORE];
        data.extend_from_slice(&epoch.to_le_bytes());
        // Issue-34 multi-stage cross-chain: ship the downstream rank's pulled blob inline so it can
        // `set_state` (it has no local capture for a foreign chain's epoch). Absent ⇒ bare RESTORE
        // (same-chain path, where the rank restores from its own CAPTURE stash).
        // Prefer the epoch-keyed slot; on a miss fall back to the single stashed blob (2-stage move
        // stashes exactly one downstream slice per turn — see take_downstream_single). The miss is a
        // stash/restore epoch-key drift: the head keys the stash by the pulled rank's manifest tokens
        // while restore keys by its own warm prefix; log both so the residual drift is diagnosable
        // (3+-stage needs per-(epoch,rank) keying — follow-up).
        // This engine is the DRIVER, which is rank 0 by construction (rank>0 runs the worker engine),
        // so the RESTORE it sends always addresses rank 1.
        let down_rank = HEAD_DOWN_RANK;
        let carried = self.kv.take_downstream(epoch, down_rank).or_else(|| {
            let n = self.kv.downstream_len();
            let single = self.kv.take_downstream_single(down_rank);
            warn!(
                epoch,
                stashed = n,
                recovered = single.is_some(),
                "ov_restore_carry_epoch_miss; single-slot fallback"
            );
            single
        });
        if let Some(blob) = carried {
            info!(epoch, blob_len = blob.len(), "ov_restore_carry_downstream");
            data.extend_from_slice(&blob);
        }
        let t = WireTensor::new(WireDType::I8, [1, 1, data.len() as u32], data);
        let mut seen = AckWaitSeen::default();
        let r = self.block_on(timed_restore_exchange(
            &downstream,
            &t,
            RESTORE_ACK_TIMEOUT,
            cascadia_transport::recv_timeout(),
            &self.control_acks_owed,
            &self.restore_link_rate,
            &mut seen,
        ));
        self.control_ack_seen(seen);
        r
    }

    /// Head, multi-stage: whether to skip this turn's warm resume because its RESTORE would carry a
    /// downstream slice that is estimated to take longer to ship than re-prefilling the
    /// `prefix_tokens` matched prefix cold (see [`decide_carried_restore`], which also drops the
    /// slice on a skip). Never skips in plane mode or without a carried slice.
    ///
    /// The skip sends no RESTORE and no ABORT: a downstream rank arms warm only inside its
    /// `OPCODE_RESTORE` handler, so with no RESTORE this turn nothing below is armed by it.
    fn skip_carried_warm_restore(
        &mut self,
        epoch: u64,
        prefix_tokens: usize,
        plane_turn: bool,
    ) -> bool {
        let link = *self
            .restore_link_rate
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        decide_carried_restore(
            &mut self.kv,
            epoch,
            prefix_tokens,
            plane_turn,
            &link,
            &self.cold_prefill_cost,
            std::time::Instant::now(),
        )
        .is_some_and(|est| est.choice == WarmChoice::Cold)
    }

    /// Head/middle → downstream: `ABORT` (reset cold + clear warm); await ACK. Best-effort.
    fn send_abort_downstream(&mut self) -> EngineResult<()> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        // The chain resets: the next masked step goes full.
        self.mask_link.send.clear();
        let mut seen = AckWaitSeen::default();
        let r = self.block_on(abort_exchange(
            &downstream,
            RESTORE_ACK_TIMEOUT,
            &self.control_acks_owed,
            &mut seen,
        ));
        self.control_ack_seen(seen);
        r
    }

    /// After a control exchange: see [`settle_control_ack`].
    fn control_ack_seen(&mut self, seen: AckWaitSeen) {
        settle_control_ack(&mut self.mask_link, seen);
    }

    /// Handle an inbound I8 control tensor on a worker (called transparently inside the recv loop).
    fn handle_inbound_control(&mut self, t: &WireTensor) -> EngineResult<()> {
        info!(opcode = ?t.data.first().copied(), is_last = self.spec.is_last_stage, "ov_tail_ctrl_recv");
        match t.data.first().copied() {
            // CAPTURE: snapshot this rank's KV under the head's epoch, chain downstream, ack up.
            // V2 additionally carries the turn's tenant, which tags the stash and rides the chain on.
            Some(op @ (OPCODE_CAPTURE | OPCODE_CAPTURE_V2)) => {
                let (epoch, tokens, tenant) = if op == OPCODE_CAPTURE_V2 {
                    crate::kv_coordination::parse_capture_body_v2(&t.data[1..]).ok_or_else(
                        || EngineError::Backend("ov-runtime: bad CAPTURE_V2 body".into()),
                    )?
                } else {
                    let (e, tk) = crate::kv_coordination::parse_capture_body(&t.data[1..])
                        .ok_or_else(|| {
                            EngineError::Backend("ov-runtime: bad CAPTURE body".into())
                        })?;
                    (e, tk, crate::kv_coordination::LOCAL_NS.to_string())
                };
                if let Ok(blob) = self.runtime.get_state_blob() {
                    // Mirror into the lock-free holder cache (worker rank serves rank-N GET from here).
                    self.kv_share
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .capture_under_epoch_ns(&tenant, epoch, tokens.clone(), blob.clone());
                    self.kv
                        .capture_under_epoch_ns(&tenant, epoch, tokens.clone(), blob);
                }
                if !self.spec.is_last_stage {
                    if let Err(e) = self.send_capture_downstream(epoch, &tokens, &tenant) {
                        warn!(error = %e, "ov-runtime: CAPTURE chain downstream failed (best-effort)");
                    }
                }
                self.send_control_ack_upstream(OPCODE_CAPTURE_ACK, &[])
            }
            // RESTORE: set_state this rank's pulled slice + arm warm_pending; chain downstream; ack
            // the all-or-nothing verdict. A miss anywhere ⇒ verdict 0 ⇒ head ABORTs the chain.
            Some(OPCODE_RESTORE) => {
                let epoch = t
                    .data
                    .get(1..9)
                    .and_then(|b| b.try_into().ok())
                    .map(u64::from_le_bytes)
                    .ok_or_else(|| EngineError::Backend("ov-runtime: bad RESTORE body".into()))?;
                // Issue-34 multi-stage cross-chain: the head ships THIS rank's pulled blob inline
                // (bytes past the 8-byte epoch). Use it directly; else restore from a local CAPTURE
                // stash (the same-chain path, where the rank captured its own slice).
                let carried = t.data.get(9..).filter(|b| !b.is_empty());
                // Drain FIRST. In plane mode the head parks this rank's slice in the mailbox AND
                // still carries a blob inline, so a `||` placed after the carried/capture branch
                // short-circuits the drain away: the rank warms from the carried blob while the
                // plane slice is never read, `kv_handoff_applied_inline` never fires, and the
                // verdict is true so nothing aborts — a hollow warm. The parked slice is the
                // authoritative cross-chain data, so it wins; chain mode parks nothing, so this is
                // a false no-op there and the carried/capture path is unchanged.
                let local_ok = if self.drain_kv_handoff(epoch) {
                    true
                } else if let Some(blob) = carried {
                    let pos_before = self.position;
                    match self.runtime.set_state_blob(blob) {
                        Ok(()) => {
                            self.state_restored = true;
                            self.position =
                                crate::kv_coordination::kv_seq_from_blob(blob).unwrap_or(0) as i64;
                            self.kv_warm_pending = true;
                            // Probe A REFERENCE point: this is the certified byte-identical path, so
                            // its digest is the known-good value the plane apply must match.
                            info!(
                                epoch,
                                blob_len = blob.len(),
                                blob_digest = crate::kv_coordination::byte_digest(blob),
                                position = self.position,
                                position_before = pos_before,
                                mode = "chain",
                                "ov_tail_restore_carried"
                            );
                            crate::kv_coordination::log_blob_tensors("restore_chain", epoch, blob);
                            true
                        }
                        Err(e) => {
                            warn!(error = %e, "ov-runtime: set_state(carried) failed; rank cold");
                            self.scrub_after_set_state("worker set_state(carried) failed");
                            false
                        }
                    }
                } else {
                    match self.kv.take_capture(epoch) {
                        Some((tokens, blob)) => match self.runtime.set_state_blob(&blob) {
                            Ok(()) => {
                                self.state_restored = true;
                                // Real KV depth, not the token count (off-by-one, see kv_seq_from_blob).
                                self.position = crate::kv_coordination::kv_seq_from_blob(&blob)
                                    .map(|s| s.min(tokens.len()))
                                    .unwrap_or(tokens.len())
                                    as i64;
                                self.kv_warm_pending = true;
                                true
                            }
                            Err(e) => {
                                warn!(error = %e, "ov-runtime: set_state failed; rank cold");
                                self.scrub_after_set_state("worker set_state(capture) failed");
                                false
                            }
                        },
                        None => false,
                    }
                };
                let down_ok = if self.spec.is_last_stage {
                    true
                } else {
                    self.send_restore_downstream(epoch).unwrap_or(false)
                };
                self.send_control_ack_upstream(OPCODE_RESTORE_ACK, &[u8::from(local_ok && down_ok)])
            }
            // ABORT: reset cold + clear warm_pending; chain downstream; ack.
            Some(OPCODE_ABORT) => {
                // The rollback must be effective and LOUD: this rank may have already applied a
                // restore, reset_state cannot scrub that (the very state the abort exists to
                // undo), and ABORT_ACK carries no verdict byte — a swallowed failure acks clean
                // while the rank stays warm under a cold head, and the next prefill runs over
                // pre-seeded KV: wrong tokens, not a degraded mode.
                self.scrub_after_set_state("chain OPCODE_ABORT");
                self.kv_warm_pending = false;
                self.position = 0;
                // Zeroing `position` disarms the drain's depth guard, so a still-parked slice would
                // apply on a later turn — warm rank under a cold head. This frame carries no epoch,
                // hence the epoch-blind discard.
                if self.kv_handoff.discard_any() {
                    info!(target: "cascadia::kv", event = "kv_handoff_discarded_on_abort");
                }
                if !self.spec.is_last_stage {
                    if let Err(e) = self.send_abort_downstream() {
                        error!(error = %e,
                            "ov-runtime: ABORT relay downstream failed; ranks below may stay armed warm");
                    }
                }
                self.send_control_ack_upstream(OPCODE_ABORT_ACK, &[])
            }
            other => Err(EngineError::Backend(format!(
                "ov-runtime: unknown control opcode {other:?}"
            ))),
        }
    }
}

// -------- Builder --------

#[derive(Default)]
pub struct OvRuntimeBuilder {
    pub pipeline_dir: PathBuf,
    pub rank: u32,
    pub total: u32,
    pub device: String,
    /// Device for the chunked-prefill IR variant (static shards only): the
    /// phase split — e.g. `NPU` here with `--device CPU` runs the wide
    /// compute-bound prefill on the NPU and the bandwidth-bound seq=1 decode
    /// on the CPU, sharing one host KV ring. Default (None) compiles the
    /// prefill variant (when the export has one) on `device`, which still
    /// buys the ~C× prefill weight-stream amortization on a single device.
    pub prefill_device: Option<String>,
    /// Ignore the export's chunked-prefill variant and prefill one token per
    /// step (the pre-variant behavior); conflicts with `prefill_device`.
    pub disable_chunked_prefill: bool,
    /// `--packed-slots N`: serve N concurrent requests per inference through
    /// the packed multi-slot variant (continuous batching on a device that
    /// rejects batch > 1). 0 = off.
    pub packed_slots: u32,
    /// `--packed-prefix N`: reserve N KV slots as a read-only SHARED prefix
    /// that every packed slot may attend to — prefix caching without paging.
    /// Taken out of the same window, so it costs per-slot context. 0 = off.
    pub packed_prefix: u32,
    /// `--park-prefill`: drop the prefill CompiledModel after each task's
    /// prefill (freeing its resident weight copy — the structural cost of
    /// the two-model split) and re-create it on the next prefill from the
    /// blob cache. For memory-tight stages; costs a per-task reload.
    pub park_prefill: bool,
    /// `--gemv-offload` (SPIKE): compile the decode model with the
    /// CascadiaInt4Gemv extension pass — sym-INT4 weight matmuls execute
    /// straight from the mmapped .bin through a custom op instead of a
    /// plugin-repacked resident copy (~1x steady-state decode weights).
    /// Stateless static exports on a CPU device only.
    pub gemv_offload: bool,
    pub cache_dir: Option<String>,
    pub kv_cache_precision: Option<String>,
    pub dyn_quant_group: Option<String>,
    /// Extra `(key, value)` OV plugin properties plumbed verbatim from the CLI.
    pub ov_properties: Vec<(String, String)>,
    runtime: Option<OvRuntime>,
    prefill_runtime: Option<OvRuntime>,
    prefill_reload: Option<PrefillReload>,
    spec: Option<ShardSpec>,
    rotary: Option<Rotary>,
    hidden_size: usize,
    tokenizer: Option<Arc<Tokenizer>>,
    eos_token_ids: Vec<u32>,
    input_names: Vec<String>,
    upstream: Option<Arc<tokio::sync::Mutex<ActivationServer>>>,
    downstream: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
    listen_host: String,
    listen_port: Option<u16>,
    /// (context, kv_heads, head_dim) for a stateless static-shape (NPU) shard;
    /// None for the stateful path. static_seq is validated == 1 at load and not
    /// stored (the ring math assumes one token per step).
    static_params: Option<(u32, u32, u32)>,
    /// (seq, context) of the chunked-prefill IR variant, when the stage
    /// exports one (stage_config.static_prefill_*) and it isn't disabled.
    static_prefill_params: Option<(u32, u32)>,
    /// Resolved packed geometry: (slots, packed_seq, packed_context).
    packed_params: Option<(u32, u32, u32)>,
}

impl OvRuntimeBuilder {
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
            listen_host: "0.0.0.0".into(),
            ..Self::default()
        }
    }

    /// Compile the chunked-prefill variant on a different device than
    /// `device` — the NPU+CPU (or GPU+CPU) phase split.
    pub fn with_prefill_device(mut self, device: impl Into<String>) -> Self {
        self.prefill_device = Some(device.into());
        self
    }
    /// Park the prefill model between prefills (see `park_prefill`).
    pub fn with_prefill_parking(mut self, park: bool) -> Self {
        self.park_prefill = park;
        self
    }
    /// Decode-side INT4 GEMV offload (see `gemv_offload`).
    pub fn with_gemv_offload(mut self, offload: bool) -> Self {
        self.gemv_offload = offload;
        self
    }
    /// Skip the export's chunked-prefill variant (prefill one token per step).
    pub fn with_chunked_prefill_disabled(mut self, disabled: bool) -> Self {
        self.disable_chunked_prefill = disabled;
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
impl Builder for OvRuntimeBuilder {
    fn configure_listen(&mut self, host: &str, port: u16) {
        self.listen_host = host.to_string();
        self.listen_port = Some(port);
    }

    async fn connect(&mut self, peers: PeerLayout) -> EngineResult<()> {
        // First, bind upstream listener (so downstream can connect to us
        // before we connect downstream). Mirrors the Python order.
        if peers.upstream.is_some() {
            let port = self
                .listen_port
                .ok_or_else(|| EngineError::PeerRejected("configure_listen() required".into()))?;
            let mut server = ActivationServer::new(self.listen_host.clone(), port);
            server
                .start()
                .await
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.upstream = Some(Arc::new(tokio::sync::Mutex::new(server)));
        }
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

    /// Issue #76: wire this stage up with already-connected streams instead of
    /// binding a listener and dialing. The caller supplies a stream for each
    /// side this stage has a peer on; shape is validated against the stage role
    /// derived from `rank`/`total` (rank 0 has no upstream, the last rank has no
    /// downstream - same mapping `connect`'s `PeerLayout` encodes). ov-runtime is
    /// pipeline-only, so the stage `LinkShape` has `ep_driver=false`,
    /// `ep_workers=0`; `check_connect_streams` is an exact match, so any EP link
    /// in `links` is rejected with `PeerRejected`. Injected handles are stored in
    /// the same `Arc<Mutex<..>>` slots `connect` uses, so every downstream path is
    /// identical from here on. `configure_listen` is ignored on this path (no
    /// listener is bound). No liveness check is done; a dead stream fails at first
    /// use (contract on `cascadia_transport::InjectedStream`).
    async fn connect_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        let stage_upstream = self.rank > 0;
        let stage_downstream = self.rank + 1 < self.total;
        cascadia_engine::check_connect_streams(
            cascadia_engine::LinkShape::pipeline(stage_upstream, stage_downstream),
            &links,
        )?;
        let cascadia_engine::StreamLinks {
            upstream,
            downstream,
            ..
        } = links;
        if let Some(stream) = upstream {
            let server = ActivationServer::from_stream(stream);
            self.upstream = Some(Arc::new(tokio::sync::Mutex::new(server)));
        }
        if let Some(stream) = downstream {
            let client = ActivationClient::from_stream(stream);
            self.downstream = Some(Arc::new(tokio::sync::Mutex::new(client)));
        }
        Ok(())
    }

    async fn load(&mut self, _shard: ShardSpec) -> EngineResult<LoadStream> {
        let mut events = Vec::new();
        events.push(LoadProgress::message(format!(
            "reading {}",
            self.pipeline_dir.display()
        )));

        let pipeline_cfg = read_pipeline_config(&self.pipeline_dir)?;
        if pipeline_cfg.num_stages != self.total {
            return Err(EngineError::ShardRejected(format!(
                "--total ({}) does not match pipeline_config num_stages ({})",
                self.total, pipeline_cfg.num_stages
            )));
        }
        let stage_dir = self.pipeline_dir.join(format!("stage_{}", self.rank));
        let stage_cfg = read_stage_config(&stage_dir)?;

        self.static_params = if !stage_cfg.stateful {
            let ctx = stage_cfg.static_context.unwrap_or(0);
            let s = stage_cfg.static_seq.unwrap_or(1);
            let kvh = stage_cfg.num_kv_heads.unwrap_or(0);
            let hd = stage_cfg.head_dim.unwrap_or(0);
            // static_seq must be 1 (the runtime decodes one token per step) and
            // static_context must exceed it so past_len = context - 1 >= 1.
            if kvh == 0 || hd == 0 || s != 1 || ctx <= s {
                return Err(EngineError::InvalidConfig(format!(
                    "stateless (NPU) shard needs static_seq=1, static_context>static_seq, \
                     and num_kv_heads/head_dim in stage_config; got seq={s} ctx={ctx} \
                     kvh={kvh} hd={hd}"
                )));
            }
            events.push(LoadProgress::message(format!(
                "stateless static-KV shard: context={ctx} kv_heads={kvh} head_dim={hd}"
            )));
            // static_seq is validated == 1 above and never stored (the ring math
            // assumes one token per step); carry only (ctx, kv_heads, head_dim).
            Some((ctx, kvh, hd))
        } else {
            None
        };

        // Chunked-prefill variant: validate coherence at load, not first
        // inference. The variant is usable only when its past-KV length
        // equals the decode variant's (context - 1) — that identity is what
        // lets both compiled models share one host KV ring.
        let prefill_xml = stage_dir.join("openvino_prefill_model.xml");
        self.static_prefill_params = match (self.static_params, stage_cfg.static_prefill_seq) {
            (Some((ctx, _, _)), Some(pseq)) if !self.disable_chunked_prefill => {
                let pctx = stage_cfg.static_prefill_context.unwrap_or(0);
                if pseq < 2 || pctx != ctx - 1 + pseq {
                    return Err(EngineError::InvalidConfig(format!(
                        "static_prefill_seq={pseq} / static_prefill_context={pctx} inconsistent: \
                         need seq >= 2 and context = (static_context - 1) + seq = {} so the \
                         prefill and decode variants share one past-KV shape — re-export with \
                         --static-prefill-seq",
                        ctx - 1 + pseq
                    )));
                }
                if !prefill_xml.exists() {
                    return Err(EngineError::InvalidConfig(format!(
                        "stage_config advertises a chunked-prefill variant \
                         (static_prefill_seq={pseq}) but {} is missing — re-export the stage",
                        prefill_xml.display()
                    )));
                }
                events.push(LoadProgress::message(format!(
                    "chunked-prefill variant: seq={pseq} context={pctx}"
                )));
                Some((pseq, pctx))
            }
            _ => None,
        };
        // Packed multi-slot variant (`--packed-slots`). Like the prefill
        // variant it must share the decode variant's past-KV shape, so its
        // context is past_len + packed_seq.
        self.packed_params = match (self.static_params, self.packed_slots) {
            (_, 0) => None,
            (None, _) => {
                return Err(EngineError::InvalidConfig(
                    "--packed-slots requires a stateless static (--target npu) export; the \
                     stateful path keeps KV inside OV state, which cannot be partitioned \
                     per request"
                        .into(),
                ));
            }
            (Some((ctx, _, _)), want) => {
                let slots = stage_cfg.packed_slots.unwrap_or(0);
                let pseq = stage_cfg.packed_seq.unwrap_or(slots);
                let pctx = stage_cfg.packed_context.unwrap_or(0);
                let packed_xml = stage_dir.join("openvino_packed_model.xml");
                if slots == 0 || !packed_xml.exists() {
                    return Err(EngineError::InvalidConfig(format!(
                        "--packed-slots {want} needs a packed variant beside the decode IR; {} \
                         is missing. Build it with `python tools/packed_variant.py <stage_dir> \
                         --slots {want}` or re-export with --packed-slots {want}",
                        packed_xml.display()
                    )));
                }
                if want != slots {
                    return Err(EngineError::InvalidConfig(format!(
                        "--packed-slots {want} disagrees with the exported variant \
                         (packed_slots={slots}); the slot count is baked into the IR shape"
                    )));
                }
                if let Some(msg) = packed_geometry_error(slots, pseq) {
                    return Err(EngineError::InvalidConfig(msg));
                }
                let past_len = ctx - 1;
                if pctx != past_len + pseq {
                    return Err(EngineError::InvalidConfig(format!(
                        "packed_context={pctx} inconsistent: need past_len + packed_seq = {} so \
                         the packed and decode variants share one past-KV shape",
                        past_len + pseq
                    )));
                }
                if past_len / slots == 0 {
                    return Err(EngineError::InvalidConfig(format!(
                        "packed_slots={slots} exceeds the KV window ({past_len})"
                    )));
                }
                events.push(LoadProgress::message(format!(
                    "packed multi-slot variant: slots={slots} seq={pseq} context={pctx} \
                     per-request context={}",
                    past_len / slots
                )));
                Some((slots, pseq, pctx))
            }
        };

        // The packed variant does its own chunked prefill (a plan whose rows all
        // belong to one slot IS a causal chunk), so the separate prefill model
        // would never be used — skip compiling it and keep its weights off the
        // device. On NPU that is a whole compile (~100 s) and a second resident
        // weight copy saved.
        if self.packed_params.is_some() && self.static_prefill_params.take().is_some() {
            events.push(LoadProgress::message(String::from(
                "packed slots: skipping the chunked-prefill variant (packed inference covers \
                 prefill natively)",
            )));
        }

        // --gemv-offload (spike): the offloaded matmuls run on the CPU
        // plugin's evaluate() fallback, and the rewrite targets the stateless
        // static IR's sym-INT4 pattern — gate both up front.
        if self.gemv_offload {
            if stage_cfg.stateful {
                return Err(EngineError::ShardRejected(
                    "--gemv-offload requires a stateless static export \
                     (tools/export_shards.py --target npu)"
                        .into(),
                ));
            }
            if !self.device.trim().to_ascii_uppercase().starts_with("CPU") {
                return Err(EngineError::ShardRejected(format!(
                    "--gemv-offload executes offloaded matmuls on the CPU evaluate() \
                     fallback — --device must be CPU (got {})",
                    self.device
                )));
            }
        }

        if (self.prefill_device.is_some() || self.park_prefill)
            && self.static_prefill_params.is_none()
        {
            let flag = if self.prefill_device.is_some() {
                "--prefill-device"
            } else {
                "--park-prefill"
            };
            return Err(EngineError::ShardRejected(if stage_cfg.stateful {
                format!(
                    "{flag} requires a stateless static export: re-export with \
                     tools/export_shards.py --target npu --static-prefill-seq N (the stateful \
                     path keeps KV inside OV state, which two devices cannot share)"
                )
            } else if self.disable_chunked_prefill {
                format!("{flag} conflicts with --no-chunked-prefill")
            } else {
                format!(
                    "{flag} requires a chunked-prefill IR variant: re-export this \
                     pipeline with --static-prefill-seq N"
                )
            }));
        }

        // A pipeline must be homogeneous: the static path carries a wire
        // position frame the stateful path does not, so a mixed pipeline would
        // desync. Fail fast when sibling stage configs are present locally
        // (single-host multi-process); for distributed deploys each node has
        // only its own stage dir, so the strict wire-frame validation in
        // recv_hidden_from_upstream is the backstop at the first activation.
        for r in 0..pipeline_cfg.num_stages {
            if r == self.rank {
                continue;
            }
            if let Ok(cfg) = read_stage_config(&self.pipeline_dir.join(format!("stage_{r}"))) {
                if cfg.stateful != stage_cfg.stateful {
                    return Err(EngineError::ShardRejected(format!(
                        "pipeline is not homogeneous: stage_{} stateful={} but stage_{r} \
                         stateful={} — all stages must share one KV mode (re-export the whole \
                         pipeline with a single --target)",
                        self.rank, stage_cfg.stateful, cfg.stateful
                    )));
                }
                // The chunk path also couples stages GEOMETRICALLY: each
                // stage derives its KV window (past_len) and the in-window /
                // tokenwise-fallback decision from its OWN static_context. A
                // pipeline stitched from different exports would silently
                // apply different sliding windows per stage — corrupted
                // output, no error. Fail fast instead. (Differing
                // static_prefill_seq alone is fine — relays sub-chunk.)
                if cfg.static_context != stage_cfg.static_context {
                    return Err(EngineError::ShardRejected(format!(
                        "pipeline is not homogeneous: stage_{} static_context={:?} but \
                         stage_{r} static_context={:?} — stages from different exports \
                         apply different KV windows (re-export the whole pipeline)",
                        self.rank, stage_cfg.static_context, cfg.static_context
                    )));
                }
            }
        }

        let is_first = stage_cfg.has_embed;
        let is_last = stage_cfg.has_head;
        let spec = ShardSpec {
            model_id: pipeline_cfg.model_id.clone(),
            layer_start: stage_cfg.layer_start,
            layer_end: stage_cfg.layer_end,
            total_layers: pipeline_cfg.num_layers,
            device: self.device.clone(),
            is_first_stage: is_first,
            is_last_stage: is_last,
            tp_size: 1,
            tp_rank: 0,
        };
        self.hidden_size = pipeline_cfg.hidden_size as usize;
        self.spec = Some(spec);

        events.push(LoadProgress::message(format!(
            "compiling stage {} on {}",
            self.rank, self.device
        )));
        let plugin = self.plugin();
        let xml_path = stage_dir.join("openvino_model.xml");
        let runtime = if self.gemv_offload {
            // The custom op's member tensors don't survive blob
            // serialization — strip CACHE_DIR for THIS compile only (the
            // prefill compile below still caches; CPU compiles are fast).
            let mut p = self.plugin();
            let had_cache = p.entries.iter().any(|(k, _)| k == "CACHE_DIR");
            if had_cache {
                p.entries.retain(|(k, _)| k != "CACHE_DIR");
                warn!(
                    "--gemv-offload: decode compile skips CACHE_DIR (custom-op weights \
                     don't survive blob serialization); the prefill compile still caches"
                );
            }
            let (rt, offloaded) = OvRuntime::compile_gemv_offload(
                xml_path.to_str().unwrap_or_default(),
                &self.device,
                &p,
            )
            .map_err(map_ov_err)?;
            events.push(LoadProgress::message(format!(
                "gemv-offload: {offloaded} sym-INT4 matmuls execute from the .bin mmap \
                 (no plugin-resident weight copy)"
            )));
            if offloaded == 0 {
                warn!(
                    "--gemv-offload matched 0 matmuls — the IR does not carry the \
                     expected NNCF sym-INT4 pattern; decode runs fully stock"
                );
            }
            rt
        } else if let Some(blob) = npu_aot_blob(&xml_path, &self.device) {
            events.push(LoadProgress::message(format!(
                "importing precompiled NPU blob (AOT, no on-box compile): {}",
                blob.display()
            )));
            OvRuntime::import_blob(
                blob.to_str().unwrap_or_default(),
                &self.device,
                &import_plugin(&plugin),
            )
            .map_err(map_ov_err)?
        } else {
            OvRuntime::compile(xml_path.to_str().unwrap_or_default(), &self.device, &plugin)
                .map_err(map_ov_err)?
        };
        self.input_names = runtime.input_names().map_err(map_ov_err)?;
        self.runtime = Some(runtime);

        // Second compilation for the chunked-prefill variant — on
        // --prefill-device when given (the NPU+CPU phase split), else on
        // --device (single-device chunked prefill). Note this holds a second
        // copy of the stage weights resident (a compiled model owns its own
        // weight allocation per device) — the price of the split; KV is NOT
        // duplicated (the host ring is shared).
        if let Some((pseq, pctx)) = self.static_prefill_params {
            let pdev = self
                .prefill_device
                .clone()
                .unwrap_or_else(|| self.device.clone());
            events.push(LoadProgress::message(format!(
                "compiling chunked-prefill variant (seq={pseq}, context={pctx}) on {pdev}"
            )));
            // Same-device chunked prefill shares the full decode plugin
            // config. When the phase split targets a DIFFERENT device, only
            // CACHE_DIR carries over: every other entry (KV_CACHE_PRECISION,
            // DYNAMIC_QUANTIZATION_GROUP_SIZE, --ov-property keys) is decode-
            // device tuning — a foreign plugin either rejects the key at
            // compile_model (failing the whole load) or silently mis-tunes
            // the prefill graph.
            let pplugin = if pdev == self.device {
                plugin.clone()
            } else {
                PluginConfig {
                    entries: plugin
                        .entries
                        .iter()
                        .filter(|(k, _)| k == "CACHE_DIR")
                        .cloned()
                        .collect(),
                }
            };
            let pxml = prefill_xml.to_str().unwrap_or_default().to_string();
            let pblob = npu_aot_blob(&prefill_xml, &pdev);
            let prt = if let Some(blob) = &pblob {
                events.push(LoadProgress::message(format!(
                    "importing precompiled NPU prefill blob (AOT): {}",
                    blob.display()
                )));
                OvRuntime::import_blob(
                    blob.to_str().unwrap_or_default(),
                    &pdev,
                    &import_plugin(&pplugin),
                )
                .map_err(map_ov_err)
                .map_err(|e| EngineError::Backend(format!("prefill blob import on {pdev}: {e}")))?
            } else {
                OvRuntime::compile(&pxml, &pdev, &pplugin)
                    .map_err(map_ov_err)
                    .map_err(|e| {
                        EngineError::Backend(format!("chunked-prefill variant on {pdev}: {e}"))
                    })?
            };
            self.prefill_runtime = Some(prt);
            if self.park_prefill && self.cache_dir.is_none() {
                warn!(
                    "--park-prefill without --ov-cache-dir: every reload is a full \
                     cold compile (measured ~minutes on NPU) instead of a blob-cache \
                     import — set --ov-cache-dir"
                );
            }
            // Everything a parked model needs to come back (--park-prefill);
            // the PREFILL device's plugin entries so a reload both hits the
            // compile cache and never re-introduces decode-device tuning.
            self.prefill_reload = Some(PrefillReload {
                xml: pxml,
                device: pdev,
                plugin_entries: pplugin.entries.clone(),
                blob: pblob.map(|b| b.to_string_lossy().into_owned()),
            });
        }

        events.push(LoadProgress::message(
            "loading rotary + tokenizer".to_string(),
        ));

        // Rotary from the model's HF config.json. Look in the pipeline
        // tokenizer dir first (the sharder writes config.json there);
        // fall back to the HF cache via env, else error.
        let tokenizer_dir = self.pipeline_dir.join("tokenizer");
        let cfg = match load_model_config(&tokenizer_dir) {
            Ok(c) => c,
            Err(e1) => {
                let alt = self.pipeline_dir.clone();
                load_model_config(&alt).map_err(|e2| {
                    EngineError::InvalidConfig(format!(
                        "config.json not in {tokenizer_dir:?} ({e1}) or {alt:?} ({e2})"
                    ))
                })?
            }
        };
        let rotary = Rotary::from_config(&cfg)
            .map_err(|e| EngineError::InvalidConfig(format!("rotary: {e}")))?;
        self.rotary = Some(rotary);

        if is_first {
            let tok_path = tokenizer_dir.join("tokenizer.json");
            if tok_path.exists() {
                let tok = Tokenizer::from_file(&tok_path)
                    .map_err(|e| EngineError::Backend(format!("tokenizer load: {e}")))?;
                self.tokenizer = Some(Arc::new(tok));
                let eos_in_tok = lookup_eos(&tokenizer_dir);
                self.eos_token_ids = if eos_in_tok.is_empty() {
                    lookup_eos(&self.pipeline_dir)
                } else {
                    eos_in_tok
                };
                events.push(LoadProgress::message(format!(
                    "tokenizer loaded; eos_token_ids={:?}",
                    self.eos_token_ids
                )));
            } else {
                events.push(LoadProgress::message(format!(
                    "warning: no tokenizer.json at {tok_path:?}; first-stage tokenization will fail"
                )));
            }
        }

        events.push(LoadProgress::ready());
        Ok(Box::pin(stream::iter(events)))
    }

    fn build(self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        // Resolved before any field of `self` is moved out below.
        let packed_plugin = self.plugin();
        let packed_xml = self
            .pipeline_dir
            .join(format!("stage_{}", self.rank))
            .join("openvino_packed_model.xml");
        let runtime = self.runtime.ok_or(EngineError::NotLoaded)?;
        let spec = self.spec.ok_or(EngineError::NotLoaded)?;
        let rotary = self.rotary.ok_or(EngineError::NotLoaded)?;

        // Resolve canonical port names via the alias list. v5 IRs export
        // input ports under conventional names ("input_ids", "attention_mask",
        // ...) but the IR's "primary" name is sometimes an internal node id;
        // the alias list is what carries the canonical name.
        let canonical_inputs = resolve_canonical_inputs(&runtime)?;

        // Stateless static-shape (NPU) shards: resolve the explicit
        // past_key_values.* inputs + present.* outputs and allocate the
        // host-side KV ring. The primary output (logits on the head stage,
        // hidden_states otherwise) is output index 0 — no alias guess needed.
        let static_kv = if let Some((ctx, kvh, hd)) = self.static_params {
            let layers = resolve_static_layers(&runtime, "static shard")?;
            let (kvh, hd) = (kvh as usize, hd as usize);
            let past_len = (ctx - 1) as usize;
            // KV activations are f16 in the static export; derive elem_bytes
            // from the dtype so the two can never drift.
            let kv_dtype = ShimDType::F16;
            let elem_bytes = match kv_dtype {
                ShimDType::F16 | ShimDType::Bf16 => 2,
                ShimDType::F32 | ShimDType::I32 => 4,
                ShimDType::I64 => 8,
                ShimDType::I8 => 1,
            };
            let layer_bytes = kvh * past_len * hd * elem_bytes;
            let n = layers.len();
            // Cache the resolved primary/aux input port names so the per-token
            // decode loop does no HashMap lookups or string allocs. A static
            // shard always has attention_mask + position_ids; embed stages have
            // input_ids, relay/head stages have hidden_states.
            let attn_in = canonical_inputs
                .get("attention_mask")
                .cloned()
                .ok_or_else(|| {
                    EngineError::Backend("static IR missing attention_mask input".into())
                })?;
            let pos_in = canonical_inputs
                .get("position_ids")
                .cloned()
                .ok_or_else(|| {
                    EngineError::Backend("static IR missing position_ids input".into())
                })?;
            let ids_in = canonical_inputs.get("input_ids").cloned();
            let hidden_in = canonical_inputs.get("hidden_states").cloned();
            if ids_in.is_none() && hidden_in.is_none() {
                return Err(EngineError::Backend(
                    "static IR has neither input_ids nor hidden_states input".into(),
                ));
            }
            Some(StaticKv {
                past_len,
                sink: crate::packed::KV_SINK.min(past_len / 2),
                context: ctx as usize,
                kv_heads: kvh,
                head_dim: hd,
                elem_bytes,
                kv_dtype,
                ids_in,
                hidden_in,
                attn_in,
                pos_in,
                layers,
                key_buf: vec![vec![0u8; layer_bytes]; n],
                val_buf: vec![vec![0u8; layer_bytes]; n],
                valid: 0,
                mask_bytes: vec![0u8; ctx as usize * 8],
            })
        } else {
            None
        };

        // Chunked-prefill variant: a second compiled model (possibly on a
        // different device) with its own port wiring, sharing the ring above.
        // Wiring is re-resolved against the prefill compilation rather than
        // assumed identical, so a divergent variant fails loud at build —
        // including the primary-input KIND (an embed-stage prefill IR built
        // around hidden_states, or vice versa, is not a sibling of one
        // export and would otherwise only fail at the first chunk).
        let prefill = match self.prefill_runtime {
            None => None,
            Some(prt) => {
                let (pseq, pctx) = self.static_prefill_params.ok_or_else(|| {
                    EngineError::Backend(
                        "inconsistent builder state: prefill runtime without prefill params".into(),
                    )
                })?;
                let sk = static_kv.as_ref().ok_or_else(|| {
                    EngineError::Backend(
                        "inconsistent builder state: prefill runtime without static ring".into(),
                    )
                })?;
                let pcanon = resolve_canonical_inputs(&prt)?;
                let players = resolve_static_layers(&prt, "chunked-prefill variant")?;
                if players.len() != sk.layers.len() {
                    return Err(EngineError::Backend(format!(
                        "chunked-prefill variant has {} KV layers but the decode variant has \
                         {} — the two IRs are not siblings of one export",
                        players.len(),
                        sk.layers.len()
                    )));
                }
                let attn_in = pcanon.get("attention_mask").cloned().ok_or_else(|| {
                    EngineError::Backend("prefill IR missing attention_mask input".into())
                })?;
                let pos_in = pcanon.get("position_ids").cloned().ok_or_else(|| {
                    EngineError::Backend("prefill IR missing position_ids input".into())
                })?;
                let ids_in = pcanon.get("input_ids").cloned();
                let hidden_in = pcanon.get("hidden_states").cloned();
                if ids_in.is_none() && hidden_in.is_none() {
                    return Err(EngineError::Backend(
                        "prefill IR has neither input_ids nor hidden_states input".into(),
                    ));
                }
                if ids_in.is_some() != sk.ids_in.is_some()
                    || hidden_in.is_some() != sk.hidden_in.is_some()
                {
                    return Err(EngineError::Backend(format!(
                        "prefill/decode variants disagree on the primary input kind \
                         (decode: {}, prefill: {}) — the two IRs are not siblings of one export",
                        if sk.ids_in.is_some() {
                            "input_ids"
                        } else {
                            "hidden_states"
                        },
                        if ids_in.is_some() {
                            "input_ids"
                        } else {
                            "hidden_states"
                        },
                    )));
                }
                Some(StaticPrefill {
                    runtime: Some(prt),
                    seq: pseq as usize,
                    context: pctx as usize,
                    ids_in,
                    hidden_in,
                    attn_in,
                    pos_in,
                    layers: players,
                    mask_bytes: vec![0u8; pctx as usize * 8],
                    primary_buf: Vec::new(),
                    pos_buf: Vec::with_capacity(pseq as usize * 8),
                })
            }
        };

        // Packed multi-slot state: its own compiled variant + per-slot KV.
        let packed = match self.packed_params {
            None => None,
            Some((slots, pseq, _pctx)) => {
                let (ctx, kvh, hd) = self.static_params.expect("checked in load");
                let past_len = (ctx - 1) as usize;
                let prt = OvRuntime::compile(
                    packed_xml.to_string_lossy().as_ref(),
                    &self.device,
                    &packed_plugin,
                )
                .map_err(map_ov_err)?;
                let players = resolve_static_layers(&prt, "packed variant")?
                    .into_iter()
                    .map(|l| crate::packed_exec::PackedLayer {
                        key_in: l.key_in,
                        val_in: l.val_in,
                        key_out: l.key_out,
                        val_out: l.val_out,
                    })
                    .collect::<Vec<_>>();
                let pcanon = resolve_canonical_inputs(&prt)?;
                let ids_in = pcanon.get("input_ids").cloned().unwrap_or_default();
                let hidden_in = pcanon.get("hidden_states").cloned().unwrap_or_default();
                if ids_in.is_empty() && hidden_in.is_empty() {
                    return Err(EngineError::Backend(
                        "packed variant has neither input_ids nor hidden_states".into(),
                    ));
                }
                let pos_in = pcanon.get("position_ids").cloned().ok_or_else(|| {
                    EngineError::Backend("packed variant missing position_ids".into())
                })?;
                // The packed variant replaces the 2D attention_mask with a 4D
                // per-row mask parameter; find it by name and take its dtype
                // from the IR so f16/f32 exports both work.
                let mut mask_in = None;
                let mut mask_dtype = ShimDType::F16;
                for idx in 0..prt.input_count() {
                    let aliases = prt.input_aliases(idx).map_err(map_ov_err)?;
                    if aliases.iter().any(|a| a.contains("attn_mask_4d")) {
                        mask_in = Some(prt.input_name(idx).map_err(map_ov_err)?);
                        mask_dtype = prt.input_dtype(idx).map_err(map_ov_err)?;
                    }
                }
                let mask_in = mask_in.ok_or_else(|| {
                    EngineError::Backend(
                        "packed variant missing the attn_mask_4d input — rebuild it with \
                         tools/packed_variant.py"
                            .into(),
                    )
                })?;
                let kv = crate::packed::PackedKv::new(
                    slots as usize,
                    past_len,
                    pseq as usize,
                    players.len(),
                    kvh as usize,
                    hd as usize,
                    ShimDType::F16,
                    self.packed_prefix as usize,
                );
                info!(
                    slots,
                    packed_seq = pseq,
                    region = kv.region,
                    shared_prefix = kv.prefix_capacity,
                    "packed multi-slot decode active"
                );
                Some(crate::packed_exec::PackedState::new(
                    prt, kv, players, ids_in, hidden_in, mask_in, pos_in, mask_dtype,
                ))
            }
        };

        // Structured output: built on the first json task, on the stage that
        // holds the tokenizer and takes tasks, from every EOS id generation
        // stops on.
        let grammar_factory = if spec.is_first_stage {
            structured::LazyGrammarFactory::new("ov-runtime", self.eos_token_ids.clone())
        } else {
            structured::LazyGrammarFactory::unavailable("not the first pipeline stage")
        };

        Ok(Box::new(OvRuntimeEngine {
            prompt_window: {
                let window = crate::pipeline_model_window(&self.pipeline_dir);
                if self.downstream.is_some() {
                    // The hidden frame is f16 per token.
                    crate::forwarded_prompt_window(window, self.hidden_size * 2)
                } else {
                    window
                }
            },
            packed,
            spec,
            runtime,
            rotary,
            hidden_size: self.hidden_size,
            tool_markers: self
                .tokenizer
                .as_deref()
                .map(tool_marker_ids)
                .unwrap_or_default(),
            tokenizer: self.tokenizer,
            eos_token_ids: self.eos_token_ids.clone(),
            grammar_factory,
            upstream: self.upstream,
            downstream: self.downstream,
            runtime_handle: tokio::runtime::Handle::current(),
            position: 0,
            input_names: self.input_names,
            canonical_inputs,
            pending: Vec::new(),
            active: None,
            static_kv,
            prefill,
            park_prefill: self.park_prefill,
            prefill_reload: self.prefill_reload,
            step_warn: StepWarnLimiter::default(),
            wire_dead: WireDeadLatch::default(),
            awaiting_token_seq: 0,
            inbound_seq: None,
            consecutive_token_timeouts: 0,
            control_acks_owed: Default::default(),
            mask_link: MaskLink::default(),
            mask_recv: MaskRecvCache::default(),
            mask_probe_timeout: MASK_PROBE_TIMEOUT,
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: std::sync::Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
            #[cfg(feature = "kv_coord")]
            kv_handoff: std::sync::Arc::new(crate::kv_coordination::KvHandoffMailbox::new()),
            #[cfg(feature = "kv_coord")]
            kv_warm_pending: false,
            #[cfg(feature = "kv_coord")]
            plane_restore: std::env::var("CASCADIA_KV_PLANE_RESTORE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
            #[cfg(feature = "kv_coord")]
            restore_link_rate: LinkRate::default(),
            #[cfg(feature = "kv_coord")]
            cold_prefill_cost: ColdCost::default(),
            state_restored: false,
        }))
    }
}

/// The non-final chunk the packed path streams for decoded token `token` of
/// slot `t` (already pushed onto `generated`).
fn packed_token_chunk(
    task_id: TaskId,
    token: i32,
    delta: String,
    t: &crate::packed_exec::PackedSlot,
) -> Chunk {
    // Explicit count for the same reason as on the final chunk: a token whose
    // text lands in the next chunk (BPE splitting a glyph) would otherwise
    // count 0.
    let chunk = Chunk::token(task_id, token as i64, delta)
        .with_n_tokens(1)
        .with_token_ids(vec![token as i64]);
    // The prompt count rides the first token too, so a consumer that
    // stops early still has it; the final chunk repeats it.
    if t.generated.len() == 1 {
        chunk.with_prompt_tokens(t.prompt_ids.len() as u32)
    } else {
        chunk
    }
}

/// The chunk the single-task path streams for one decoded token: final at
/// the stop conditions, carrying the prompt count on the first new token and
/// on the final one. `n_tokens` is this chunk's one token, set explicitly so
/// a token whose text is held back (an incomplete UTF-8 glyph) or an empty
/// final delta (EOS) still counts, as the packed path does.
fn single_task_token_chunk(
    task_id: TaskId,
    token: i32,
    delta: String,
    is_final: bool,
    first_new: bool,
    prompt_tokens: u32,
    is_eos: bool,
) -> Chunk {
    if is_final {
        Chunk {
            task_id,
            token_id: token as i64,
            text: delta,
            is_final: true,
            logprobs: None,
            n_tokens: Some(1),
            prompt_tokens: Some(prompt_tokens),
            completion_tokens: None,
            error: None,
            invalid_request: false,
            grammar_dropped: false,
            token_ids: Vec::new(),
            decision_logits: None,
            warm_prefix: None,
            // EOS ended it, else `max_tokens` did.
            finish_reason: Some(if is_eos {
                cascadia_types::FinishReason::Stop
            } else {
                cascadia_types::FinishReason::Length
            }),
        }
    } else {
        let chunk = Chunk::token(task_id, token as i64, delta)
            .with_n_tokens(1)
            .with_token_ids(vec![token as i64]);
        if first_new {
            chunk.with_prompt_tokens(prompt_tokens)
        } else {
            chunk
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Streaming a Gemma 4 call token by token hands the client the markers,
    /// and the bytes it diffs against are decoded the same way.
    #[test]
    fn emitted_delta_streams_the_tool_call_markers() {
        use crate::decode_keep::{tests as dk, tool_marker_ids};
        let tok = dk::marker_tokenizer();
        let keep = tool_marker_ids(&tok);
        let mut emitted: Vec<u8> = Vec::new();
        let mut client = String::new();
        for n in 1..=dk::CALL_IDS.len() {
            let ids: Vec<i32> = dk::CALL_IDS[..n].iter().map(|&t| t as i32).collect();
            let running = n < dk::CALL_IDS.len();
            let (delta, resynced) =
                emitted_delta(&tok, &ids, &mut emitted, running, &keep).unwrap();
            assert!(!resynced, "prefix {n} resynced");
            client.push_str(&delta);
        }
        assert_eq!(client, dk::CALL_TEXT);
    }
    use cascadia_types::PeerLayout;

    /// Each decoded token counts once, also when its text is held back (an
    /// incomplete UTF-8 glyph decodes to "") or the final delta is empty
    /// (EOS), so usage and the API's context-window count match the tokens
    /// generated.
    #[test]
    fn single_task_chunks_count_every_decoded_token() {
        let chunks = [
            single_task_token_chunk("t".into(), 1, String::new(), false, true, 7, false),
            single_task_token_chunk("t".into(), 2, "é".into(), false, false, 7, false),
            single_task_token_chunk("t".into(), 3, String::new(), true, false, 7, true),
        ];
        for c in &chunks {
            assert_eq!(c.token_count(), 1, "{c:?}");
        }
        let mut total = 0;
        chunks.iter().for_each(|c| c.accumulate_tokens(&mut total));
        assert_eq!(total, 3);
        assert_eq!(chunks[0].prompt_tokens, Some(7));
        assert_eq!(chunks[1].prompt_tokens, None);
        assert_eq!(chunks[2].prompt_tokens, Some(7));
        assert!(chunks[2].is_final);
    }

    /// The prompt count rides a packed slot's first token, and only that one,
    /// so an answer cut before its final chunk still has it.
    #[test]
    fn packed_first_token_carries_the_prompt_count() {
        let mut t = crate::packed_exec::PackedSlot {
            task: GenerationTask::new("t", "hello"),
            prompt_ids: vec![1, 2, 3],
            prompt_fed: 3,
            generated: vec![5],
            emitted: Vec::new(),
            last_token: 5,
            started: std::time::Instant::now(),
            t_prefill: std::time::Duration::ZERO,
            grammar: None,
        };
        let c = packed_token_chunk("t".into(), 5, String::new(), &t);
        assert_eq!(c.prompt_tokens, Some(3));
        assert_eq!(c.token_ids, vec![5]);
        assert_eq!(c.token_count(), 1);
        assert!(!c.is_final);
        t.generated.push(6);
        let c = packed_token_chunk("t".into(), 6, "y".into(), &t);
        assert_eq!(c.prompt_tokens, None);
    }

    /// The final chunk says why the answer ended: EOS is `stop`, reaching
    /// `max_tokens` is `length` (it used to carry no reason, so the API
    /// reported every capped answer as `stop`).
    #[test]
    fn single_task_final_chunk_reports_length_at_the_cap_and_stop_at_eos() {
        let capped = single_task_token_chunk("t".into(), 5, "x".into(), true, false, 7, false);
        let eos = single_task_token_chunk("t".into(), 2, String::new(), true, false, 7, true);
        let mid = single_task_token_chunk("t".into(), 5, "x".into(), false, false, 7, false);
        assert_eq!(
            capped.finish_reason,
            Some(cascadia_types::FinishReason::Length)
        );
        assert_eq!(eos.finish_reason, Some(cascadia_types::FinishReason::Stop));
        assert_eq!(mid.finish_reason, None);
    }

    #[tokio::test]
    async fn rejects_missing_pipeline_config() {
        let mut b = OvRuntimeBuilder::new("/non/existent", 0, 1, "CPU");
        let res = b.load(ShardSpec::single_stage("m", "CPU")).await;
        assert!(res.is_err());
    }

    /// Byte-level detokenizers emit one U+FFFD per byte they cannot yet decode,
    /// so a multi-byte glyph arriving across reads appears as a run that later
    /// RESOLVES — the decode is not prefix-stable, and can even get shorter.
    /// The old delta (`full.strip_prefix(last).unwrap_or(full)`) re-emitted the
    /// WHOLE text at that point, so the client saw the prefix twice.
    #[test]
    fn delta_does_not_duplicate_when_a_replacement_char_resolves() {
        // Successive full decodes as tokens arrive: "caf", an undecodable byte,
        // then the completed glyph, then more text.
        let decodes = ["caf", "caf\u{FFFD}", "café", "café au lait"];

        let mut emitted: Vec<u8> = Vec::new();
        let mut client = String::new();
        for (i, full) in decodes.iter().enumerate() {
            let running = i + 1 < decodes.len();
            let (delta, _) = advance_emitted(&mut emitted, full.as_bytes(), running);
            client.push_str(&delta);
        }
        assert_eq!(
            client, "café au lait",
            "the client stream must reconstruct the final decode exactly"
        );
        assert!(
            !client.contains('\u{FFFD}'),
            "an unresolved replacement char must never be handed out: {client:?}"
        );

        // The regression this replaces, computed the old way for contrast.
        let mut old = String::new();
        let mut last = String::new();
        for full in decodes {
            old.push_str(full.strip_prefix(last.as_str()).unwrap_or(full));
            last = full.to_string();
        }
        assert!(
            old.matches("caf").count() > 1,
            "old logic duplicated the prefix, which is the bug: {old:?}"
        );
    }

    /// A packed variant narrower than its own slot count can never decode every
    /// slot: `PackedPlan::decode` only lays down `packed_seq` rows, so slots
    /// beyond that get no row, and the step then samples a logits row the
    /// output does not have. That surfaces as an untyped step error which the
    /// runner charges to whichever stream happened to poll. Refuse the geometry
    /// at load instead.
    #[test]
    fn packed_variant_narrower_than_its_slot_count_is_refused() {
        assert!(
            packed_geometry_error(8, 8).is_none(),
            "seq == slots is the norm"
        );
        assert!(
            packed_geometry_error(8, 16).is_none(),
            "a wider query window than slots is legitimate (fatter prefill chunks)"
        );
        let msg = packed_geometry_error(8, 4).expect("seq < slots must be refused");
        assert!(msg.contains('8') && msg.contains('4'), "{msg}");
        assert!(msg.contains("packed_seq"), "{msg}");
    }

    /// A prompt longer than its slot's KV region cannot be served honestly: the
    /// packed ring would evict its head and answer from a truncated prompt, so
    /// admission must refuse it. The boundary is strict — a prompt that exactly
    /// fills the region still fits.
    #[test]
    fn over_region_prompt_is_refused_at_admission() {
        assert!(
            packed_prompt_too_long(255, 255).is_none(),
            "a prompt that exactly fills the region is servable"
        );
        assert!(packed_prompt_too_long(1, 255).is_none());
        let msg = packed_prompt_too_long(256, 255).expect("over-region must be refused");
        assert!(msg.contains("256") && msg.contains("255"), "{msg}");
        assert!(
            msg.contains("--static-context") && msg.contains("--packed-slots"),
            "the message must name both remedies: {msg}"
        );
    }

    /// The unpacked static (NPU) ring holds `static_context - 1` tokens. A longer
    /// prompt would evict its own head and be answered through a sliding window,
    /// so submit refuses it. A prompt that exactly fills the ring still fits.
    #[test]
    fn over_window_prompt_is_refused_on_the_static_ring() {
        assert!(
            static_prompt_too_long(1023, 1023).is_none(),
            "an exact fill is servable"
        );
        assert!(static_prompt_too_long(1, 1023).is_none());
        let msg = static_prompt_too_long(1024, 1023).expect("over-window must be refused");
        assert!(msg.contains("1024") && msg.contains("1023"), "{msg}");
        assert!(
            msg.contains("--static-context"),
            "the message must name the remedy: {msg}"
        );
    }

    #[tokio::test]
    async fn build_before_load_errors() {
        let b = Box::new(OvRuntimeBuilder::new("/x", 0, 1, "CPU"));
        assert!(matches!(b.build(), Err(EngineError::NotLoaded)));
    }

    #[tokio::test]
    async fn connect_no_peers_is_noop_for_single_stage() {
        let mut b = OvRuntimeBuilder::new("/x", 0, 1, "CPU");
        b.connect(PeerLayout::single_stage()).await.unwrap();
    }

    // ---- chunked-prefill ring math ----

    fn test_ring(past_len: usize, kv_heads: usize, head_dim: usize, layers: usize) -> StaticKv {
        let elem = 2usize;
        let layer_bytes = kv_heads * past_len * head_dim * elem;
        StaticKv {
            past_len,
            sink: crate::packed::KV_SINK.min(past_len / 2),
            context: past_len + 1,
            kv_heads,
            head_dim,
            elem_bytes: elem,
            kv_dtype: ShimDType::F16,
            ids_in: Some("input_ids".into()),
            hidden_in: None,
            attn_in: "attention_mask".into(),
            pos_in: "position_ids".into(),
            layers: (0..layers)
                .map(|_| StaticKvLayer {
                    key_in: "k".into(),
                    val_in: "v".into(),
                    key_out: 1,
                    val_out: 2,
                })
                .collect(),
            key_buf: vec![vec![0u8; layer_bytes]; layers],
            val_buf: vec![vec![0u8; layer_bytes]; layers],
            valid: 0,
            mask_bytes: vec![0u8; (past_len + 1) * 8],
        }
    }

    /// Deterministic per-byte KV pattern for token `tok` (distinct per head
    /// byte offset and per k/v so a wrong-slot or crossed read shows up).
    fn tok_byte(tok: usize, h: usize, b: usize, is_value: bool) -> u8 {
        ((tok * 31 + h * 7 + b * 3 + if is_value { 131 } else { 0 }) % 251) as u8
    }

    /// A seq=1 `present` buffer: the `c=1, real=1` case of `present_chunk`,
    /// aliased so there is exactly one definition of the poisoned layout.
    fn present_seq1(ring: &StaticKv, tok: usize, is_value: bool) -> Vec<u8> {
        present_chunk(ring, 1, tok, 1, is_value)
    }

    /// A chunk `present` buffer (rows of `past_len+c` slots): chunk tokens
    /// `start..start+real` at slots `past_len..past_len+real`, poison
    /// elsewhere (including the pad-token slots `real..c`).
    fn present_chunk(
        ring: &StaticKv,
        c: usize,
        start: usize,
        real: usize,
        is_value: bool,
    ) -> Vec<u8> {
        let slot = ring.head_dim * ring.elem_bytes;
        let ctx = ring.past_len + c;
        let mut p = vec![0xEEu8; ring.kv_heads * ctx * slot];
        for h in 0..ring.kv_heads {
            for t in 0..real {
                let base = h * ctx * slot + (ring.past_len + t) * slot;
                for b in 0..slot {
                    p[base + b] = tok_byte(start + t, h, b, is_value);
                }
            }
        }
        p
    }

    /// The load-bearing equivalence: absorbing a prompt through
    /// `absorb_layer_multi` in chunks of C must leave the ring byte-identical
    /// to absorbing it one token at a time through `absorb_layer`, including
    /// after the window fills and slides. This is what makes the chunked
    /// (possibly other-device) prefill hand exactly the same KV state to the
    /// seq=1 decode loop as the legacy path.
    #[test]
    fn packed_plan_frame_round_trips() {
        let rows = vec![
            Some((0usize, 7i64, 0usize)),
            None,
            Some((3, 12, 12)),
            Some((1, 129, 40)),
        ];
        let frame = encode_wire_plan(&rows);
        assert_eq!(frame.shape, [1, 3, 4]);
        let back = decode_wire_plan(&frame, 4).expect("round trip");
        assert_eq!(back, rows);
    }

    #[test]
    fn packed_plan_frame_rejects_bad_frames() {
        // wrong rank/shape (a non-packed peer's lead frame)
        let lead = encode_wire_lead(5, None);
        assert!(decode_wire_plan(&lead, 4).is_err());
        // slot id beyond this stage's slot count
        let frame = encode_wire_plan(&[Some((9usize, 0i64, 0usize))]);
        let err = decode_wire_plan(&frame, 4).unwrap_err().to_string();
        assert!(err.contains("slot 9"), "{err}");
        // negative position would wrap in the ring math
        let mut bad = encode_wire_plan(&[Some((0usize, 1i64, 0usize))]);
        bad.data[8..16].copy_from_slice(&(-3i64).to_le_bytes());
        assert!(decode_wire_plan(&bad, 4).is_err());
    }

    #[test]
    fn packed_token_frame_round_trips() {
        let toks = vec![5i32, 0, 128009, 42];
        let back = decode_wire_tokens(&encode_wire_tokens(&toks)).expect("round trip");
        assert_eq!(back, toks);
        // a hidden (F32) frame where tokens were expected is a hard error
        let wrong = WireTensor::new(WireDType::F32, [1, 1, 2], vec![0u8; 8]);
        assert!(decode_wire_tokens(&wrong).is_err());
    }

    /// The relay's NACK is an EMPTY token frame — it must be wire-valid
    /// (shape/payload consistent so the transport delivers it), detectable
    /// BEFORE `decode_wire_tokens` (which rejects empties as malformed), and
    /// impossible to confuse with a real reply (a real reply always carries
    /// one token per row, S >= 1).
    ///
    /// Pinned to the NAMED pair, [`packed_nack_frame`] + [`is_packed_nack`],
    /// rather than to an open-coded `elements() == 0`: the sender and the
    /// recogniser only work if they agree, and an anonymous predicate at the
    /// consumer could drift from the producer without anything failing here.
    #[test]
    fn packed_nack_frame_is_empty_and_detectable() {
        let nack = packed_nack_frame();
        // The frame the relay puts on the wire is exactly "no tokens".
        assert_eq!(nack, encode_wire_tokens(&[]));
        assert_eq!(nack.shape, [1, 1, 0]);
        assert!(nack.data.is_empty());
        assert_eq!(nack.elements(), Some(0));
        // Same dtype as a real token reply: only the emptiness distinguishes
        // it, so a peer reading the header cannot mistake it for a hidden
        // state or a plan frame.
        assert_eq!(nack.dtype, WireDType::I64);
        // Payload length and shape agree, or the transport would reject the
        // frame outright and the NACK would never arrive.
        assert_eq!(
            nack.data.len() as u64,
            nack.elements().unwrap() * nack.dtype.bytes_per_element() as u64
        );
        assert!(is_packed_nack(&nack));
        assert!(decode_wire_tokens(&nack).is_err()); // NACK check must come first

        // No real reply is ever mistaken for one, at any row count — and
        // each of them still decodes to exactly its tokens.
        for rows in 1..=8usize {
            let toks: Vec<i32> = (0..rows as i32).collect();
            let real = encode_wire_tokens(&toks);
            assert!(!is_packed_nack(&real), "{rows}-row reply read as a NACK");
            assert_ne!(real.elements(), Some(0));
            assert_eq!(decode_wire_tokens(&real).expect("real reply"), toks);
        }
    }

    /// A mixed packed batch (plain and structured-output slots) whose masked
    /// plan a later stage answered with an acknowledged NACK: only the
    /// structured-output slots are told the retryable structured-output
    /// decline; a plain slot gets the plain packed-NACK text, with no
    /// structured-output wording.
    #[test]
    fn a_packed_acked_nack_names_the_decline_only_to_grammar_slots() {
        let mut link = MaskLink::default();
        link.on_acked();
        let reply: Result<Vec<i32>, _> = packed_reply_outcome(&packed_acked_nack_frame(), true);
        let e = link.verdict(std::time::Instant::now(), reply).unwrap_err();
        assert!(e.to_string().contains(STAGE_STEP_FAILED_MESSAGE), "{e}");
        let msg = packed_abort_message(&packed_abort_error(e));
        let json = packed_slot_abort_message(&msg, true);
        assert!(json.contains(STAGE_STEP_FAILED_MESSAGE), "{json}");
        let plain = packed_slot_abort_message(&msg, false);
        for structured in [
            STAGE_STEP_FAILED_MESSAGE,
            STAGE_STILL_ANSWERING_MESSAGE,
            MASK_UPGRADE_ERROR,
            MASK_MISS_MESSAGE,
            "structured output",
        ] {
            assert!(!plain.contains(structured), "{plain}");
        }
        assert!(plain.contains("NACKed this batch"), "{plain}");
    }

    /// A probe a later stage answered with an acknowledged NACK (a middle
    /// whose link below failed, or that refused while still owed a reply):
    /// the retryable step-failed decline, and nothing latched.
    #[tokio::test]
    async fn a_probe_nack_is_the_step_failed_decline() {
        let (client, mut server) = loopback().await;
        server
            .send(&encode_token_reply(NACK_TOKEN, 5, true))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut link = MaskLink::default();
        let reply = probe_wait_reply(
            &downstream,
            5,
            decode_budget(),
            &OwedAcks::default(),
            &mut link,
        )
        .await;
        let now = std::time::Instant::now();
        let err = link.probe_verdict(now, reply).unwrap_err();
        assert!(err.to_string().contains(STAGE_STEP_FAILED_MESSAGE), "{err}");
        assert!(link.refusal(now).is_none(), "nothing latched");
    }

    /// Aborting a packed batch types its cause, so classification never rides
    /// on the message text. A downstream NACK or a plain step failure lost the
    /// batch, not the link, and must not push a relay rank into a rebuild — but
    /// this stage's own dead socket has to stay connection-fatal.
    #[test]
    fn packed_abort_error_types_the_cause() {
        // A downstream NACK arrives already typed — no double wrapping.
        let nack = EngineError::BatchAborted("downstream NACKed this batch".into());
        let out = packed_abort_error(nack);
        assert_eq!(
            out.to_string(),
            "batch aborted: downstream NACKed this batch"
        );
        assert!(!out.is_connection_fatal());

        // A local step failure becomes an abort, keeping its cause readable.
        let out = packed_abort_error(EngineError::Backend("bad logits shape [1, 0]".into()));
        assert!(matches!(out, EngineError::BatchAborted(_)), "{out:?}");
        assert!(out.to_string().contains("bad logits shape [1, 0]"), "{out}");
        assert!(!out.is_connection_fatal());

        // This stage's own poisoned socket keeps its type AND its fatality.
        let dead = EngineError::Backend("packed token recv: recv_exact timed out after 60s".into());
        let out = packed_abort_error(dead);
        assert!(matches!(out, EngineError::Backend(_)), "{out:?}");
        assert!(out.is_connection_fatal(), "{out}");
    }

    /// A dead upstream fails the step AND the NACK that reports it, so the two
    /// arrive together. Returning only the send error would drop the reason
    /// the batch died — the operator would see "packed token send: …" and
    /// never learn it was a plan decode error, a failed inference, or a
    /// downstream NACK. Both texts must survive, and the send error must stay
    /// classifiable so the relay loop still exits for a supervisor rebuild.
    #[test]
    fn nack_send_failure_carries_the_step_error_too() {
        let send = EngineError::Backend("packed token send: broken pipe".into());
        let body = EngineError::Backend("packed plan decode: slot 9 beyond 4 slots".into());
        let combined = nack_send_error(send, Some(&body));
        let msg = combined.to_string();
        assert!(msg.contains("packed token send: broken pipe"), "{msg}");
        assert!(msg.contains("slot 9 beyond 4 slots"), "{msg}");
        // The transport failure still classifies: a dead link must not be
        // downgraded to a retryable error just because it now carries context.
        assert!(combined.is_connection_fatal(), "{msg}");

        // A successful step that merely failed to send back keeps the send
        // error untouched — there is no root cause to attach.
        let send = EngineError::Backend("packed token send: broken pipe".into());
        let alone = nack_send_error(send, None);
        assert_eq!(
            alone.to_string(),
            "backend error: packed token send: broken pipe"
        );
    }

    /// The dead-wire latch arms on this stage's own dead socket and on
    /// nothing else. A lost batch (a downstream NACK, a bad plan, a failed
    /// inference) leaves a working link and MUST leave the engine serving —
    /// arming there would take a healthy rank 0 permanently offline on one
    /// unlucky batch.
    #[test]
    fn wire_dead_latch_arms_only_on_a_connection_fatal_cause() {
        let mut latch = WireDeadLatch::default();
        assert!(latch.cause().is_none());
        assert!(latch.fail_fast_error().is_none());

        // A downstream NACK: structurally non-fatal, whatever it says.
        assert!(!latch.observe(&EngineError::BatchAborted(
            "downstream stage failed its packed step and NACKed this batch".into()
        )));
        // Even one quoting words the substring classifier hunts for — the
        // dead socket in that text belongs to some OTHER rank.
        assert!(!latch.observe(&EngineError::BatchAborted(
            "the packed step failed: backend error: packed token recv: broken pipe".into()
        )));
        // A plain local step failure.
        assert!(!latch.observe(&EngineError::Backend(
            "packed plan decode: slot 9 beyond 4 slots".into()
        )));
        assert!(latch.cause().is_none(), "{:?}", latch.cause());
        assert!(latch.fail_fast_error().is_none());

        // This stage's own poisoned socket, as `packed_abort_error` passes it
        // through: fatal, and it arms the latch.
        let dead = packed_abort_error(EngineError::Backend(
            "packed token recv: recv_exact timed out after 60s".into(),
        ));
        assert!(latch.observe(&dead));
        let cause = latch.cause().expect("latched");
        assert!(cause.contains("recv_exact timed out after 60s"), "{cause}");
    }

    /// Once latched, every request is refused with an error that is (a)
    /// connection-fatal, so the failure stays visible to the API's readiness
    /// tracker and to any supervisor plumbing added later, (b) never
    /// `BatchAborted`, which is fatality-false by construction, and (c)
    /// carrying the original cause so the operator learns what killed the wire.
    #[test]
    fn latched_wire_fails_fast_with_a_connection_fatal_error() {
        let mut latch = WireDeadLatch::default();
        latch.observe(&EngineError::Backend(
            "packed token recv: recv_exact timed out after 60s".into(),
        ));
        let err = latch.fail_fast_error().expect("latched");
        assert!(matches!(err, EngineError::Backend(_)), "{err:?}");
        assert!(err.is_connection_fatal(), "{err}");
        let msg = err.to_string();
        assert!(msg.contains("recv_exact timed out after 60s"), "{msg}");
        assert!(msg.contains("restart"), "{msg}");

        // Fatality must not depend on the stored cause's wording. `NotConnected`
        // is fatal STRUCTURALLY and displays as "peer link unavailable", which
        // no substring rule matches — a fail-fast error that merely echoed the
        // cause would silently become non-fatal here.
        let mut latch = WireDeadLatch::default();
        assert!(EngineError::NotConnected.is_connection_fatal());
        assert!(!EngineError::NotConnected.to_string().contains(
            // the classifier's substring, absent from this Display
            "not connected"
        ));
        latch.observe(&EngineError::NotConnected);
        let err = latch.fail_fast_error().expect("latched");
        assert!(err.is_connection_fatal(), "{err}");
        // And the chunk text a retired task receives names the abort once.
        let chunk_msg = packed_abort_message(&err);
        assert!(
            chunk_msg.starts_with("packed batch aborted: "),
            "{chunk_msg}"
        );
        assert!(
            !chunk_msg.contains("batch aborted: batch aborted"),
            "{chunk_msg}"
        );
    }

    /// The operator-facing `error!` fires on the LATCHING TRANSITION only —
    /// `observe` returns true exactly once, so a stage that keeps aborting
    /// batches does not re-log the same dead link per batch. The first cause
    /// is also the one kept: it is the failure that actually killed the wire,
    /// every later one is a consequence.
    #[test]
    fn wire_dead_latch_transition_reports_once_and_keeps_the_first_cause() {
        let mut latch = WireDeadLatch::default();
        assert!(latch.observe(&EngineError::Backend(
            "packed token recv: recv_exact timed out after 60s".into()
        )));
        // Every later fatal cause: no transition, no overwrite.
        for _ in 0..3 {
            assert!(!latch.observe(&EngineError::NotConnected));
            assert!(!latch.observe(&EngineError::Backend(
                "packed plan send: not connected".into()
            )));
        }
        let cause = latch.cause().expect("latched");
        assert!(cause.contains("recv_exact timed out after 60s"), "{cause}");
        assert!(!cause.contains("packed plan send"), "{cause}");
        // A benign cause after latching cannot disarm it either.
        assert!(!latch.observe(&EngineError::BatchAborted("lost batch".into())));
        assert!(latch.fail_fast_error().is_some());
    }

    /// Prefill chunks (several rows for one slot) get the widened reply
    /// budget; decode frames (at most one row per slot) keep the strict
    /// deadline. Idle rows never count.
    #[test]
    fn plan_prefill_detection_by_duplicate_slot() {
        // decode: three distinct slots + an idle row
        assert!(!plan_has_prefill_rows(&[
            Some((0, 5, 0)),
            Some((1, 9, 0)),
            None,
            Some((3, 2, 0)),
        ]));
        // prefill chunk: slot 2 owns several rows
        assert!(plan_has_prefill_rows(&[
            Some((2, 0, 0)),
            Some((2, 1, 0)),
            Some((2, 2, 0)),
            None,
        ]));
        // single-row prefill is indistinguishable from decode — strict
        // deadline by design
        assert!(!plan_has_prefill_rows(&[Some((0, 0, 0))]));
        assert!(!plan_has_prefill_rows(&[]));
    }

    /// Which token sits in each ring slot, recovered by matching the
    /// deterministic per-token byte pattern back.
    fn ring_tokens(ring: &StaticKv, n: usize) -> Vec<Option<usize>> {
        let slot = ring.head_dim * ring.elem_bytes;
        (0..ring.past_len)
            .map(|i| {
                (0..n).find(|&t| {
                    (0..slot).all(|b| ring.key_buf[0][i * slot + b] == tok_byte(t, 0, b, false))
                })
            })
            .collect()
    }

    /// The single-task ring drops its OLDEST entry once full, which evicts
    /// token 0 — the attention sink. Same defect the packed ring had, at the
    /// full window instead of a per-slot region, so it needs a conversation
    /// past `past_len` rather than past `region` to show. Measured on CPU: a
    /// run crossing 1023 total tokens degenerated into "ttettettett...".
    #[test]
    fn single_task_slide_preserves_the_attention_sink() {
        let mut ring = test_ring(10, 1, 1, 1); // sink = min(4, 10/2) = 4
        assert_eq!(ring.sink, 4);
        for t in 0..16 {
            ring.begin_token(t);
            let k = present_seq1(&ring, t, false);
            ring.absorb_layer(0, false, &k);
        }
        assert_eq!(
            ring_tokens(&ring, 16),
            vec![0, 1, 2, 3, 10, 11, 12, 13, 14, 15]
                .into_iter()
                .map(Some)
                .collect::<Vec<_>>(),
            "tokens 0-3 are the sinks and must survive; only the tail slides"
        );
    }

    #[test]
    fn chunked_absorb_matches_sequential() {
        // past_len=4 forces sliding early; prompt=11 with C=3 exercises a
        // full chunk before the slide, chunks straddling the slide boundary,
        // and a partial tail chunk (11 = 3+3+3+2).
        for (past_len, c, n) in [(4usize, 3usize, 11usize), (8, 4, 6), (5, 2, 5), (6, 6, 13)] {
            let layers = 2;
            let mut seq = test_ring(past_len, 2, 3, layers);
            for t in 0..n {
                seq.begin_token(t);
                for li in 0..layers {
                    let k = present_seq1(&seq, t, false);
                    let v = present_seq1(&seq, t, true);
                    seq.absorb_layer(li, false, &k);
                    seq.absorb_layer(li, true, &v);
                }
            }

            let mut chk = test_ring(past_len, 2, 3, layers);
            let mut pos = 0usize;
            while pos < n {
                let take = c.min(n - pos);
                chk.begin_token(pos);
                for li in 0..layers {
                    let k = present_chunk(&chk, c, pos, take, false);
                    let v = present_chunk(&chk, c, pos, take, true);
                    chk.absorb_layer_multi(li, false, &k, past_len + c, pos, take);
                    chk.absorb_layer_multi(li, true, &v, past_len + c, pos, take);
                }
                pos += take;
            }

            assert_eq!(
                seq.key_buf, chk.key_buf,
                "key ring diverged (past_len={past_len} c={c} n={n})"
            );
            assert_eq!(
                seq.val_buf, chk.val_buf,
                "value ring diverged (past_len={past_len} c={c} n={n})"
            );
        }
    }

    #[test]
    fn prefill_mask_layout() {
        let mut ring = test_ring(6, 1, 2, 1);
        let c = 4;
        let pctx = ring.past_len + c;
        let mut buf = Vec::new();

        let read = |buf: &[u8]| -> Vec<i64> {
            buf.chunks_exact(8)
                .map(|ch| i64::from_le_bytes(ch.try_into().unwrap()))
                .collect()
        };

        // Empty ring, 2 real tokens of a 4-wide chunk: only chunk slots 0..2.
        ring.begin_token(0);
        ring.write_prefill_mask(&mut buf, pctx, 2);
        assert_eq!(read(&buf), [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]);

        // 3 past tokens visible, full chunk: past 0..3 + all 4 chunk slots.
        ring.begin_token(3);
        ring.write_prefill_mask(&mut buf, pctx, 4);
        assert_eq!(read(&buf), [1, 1, 1, 0, 0, 0, 1, 1, 1, 1]);

        // Overflowed position clamps to past_len (window full).
        ring.begin_token(9);
        ring.write_prefill_mask(&mut buf, pctx, 1);
        assert_eq!(read(&buf), [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]);
    }

    /// The decode mask must be exactly the chunk mask at real=1 with
    /// ctx=past_len+1 — the property that lets both paths share
    /// `fill_static_mask` without silent divergence.
    #[test]
    fn decode_mask_is_chunk_mask_real_one() {
        let mut ring = test_ring(5, 1, 2, 1);
        for pos in [0usize, 2, 5, 9] {
            ring.begin_token(pos);
            ring.write_mask_bytes();
            let decode = ring.mask_bytes.clone();
            let mut chunk = Vec::new();
            ring.write_prefill_mask(&mut chunk, ring.past_len + 1, 1);
            assert_eq!(decode, chunk, "mask writers diverged at position {pos}");
        }
    }

    /// The parity cap: every chunk row's absolute position must stay
    /// <= past_len, because a single chunk-wide mask cannot express the
    /// per-token eviction the seq=1 sliding window performs. Rows past the
    /// boundary step tokenwise.
    #[test]
    fn chunk_take_caps_at_the_kv_window() {
        let past_len = 8;
        // Plenty of window: bounded by C and remaining.
        assert_eq!(chunk_take(4, 100, 0, past_len), 4);
        assert_eq!(chunk_take(4, 3, 0, past_len), 3);
        // Approaching the boundary: rows 6,7,8 are the last in-window ones.
        assert_eq!(chunk_take(4, 100, 6, past_len), 3);
        // Exactly at the boundary row: one row still fits (position ==
        // past_len sees full history in both paths; eviction happens in
        // absorb, after the forward).
        assert_eq!(chunk_take(4, 100, 8, past_len), 1);
        // Past the boundary: no chunk rows — caller steps tokenwise.
        assert_eq!(chunk_take(4, 100, 9, past_len), 0);
        assert_eq!(chunk_take(4, 100, 1000, past_len), 0);
    }

    /// AOT blob import triggers ONLY for the NPU device and only when a
    /// `.blob` sibling of the IR exists — CPU/GPU always compile (blobs are
    /// device-specific), and an absent blob falls back to the compiler.
    #[test]
    fn npu_aot_blob_selects_only_npu_with_blob_present() {
        let dir = std::env::temp_dir().join(format!("aot-blob-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let xml = dir.join("openvino_model.xml");
        std::fs::write(&xml, "x").unwrap();

        // No blob on disk: never selected.
        assert_eq!(npu_aot_blob(&xml, "NPU"), None);

        let blob = dir.join("openvino_model.blob");
        std::fs::write(&blob, "b").unwrap();
        // Blob present: NPU (any casing/config suffix) imports it.
        assert_eq!(npu_aot_blob(&xml, "NPU"), Some(blob.clone()));
        assert_eq!(npu_aot_blob(&xml, " npu "), Some(blob.clone()));
        // Non-NPU devices always compile.
        assert_eq!(npu_aot_blob(&xml, "CPU"), None);
        assert_eq!(npu_aot_blob(&xml, "GPU"), None);

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A blob older than its IR is refused (fall back to a fresh compile):
    /// serving a stale compile's weights is the "worst failure mode" the guard
    /// exists to prevent. The happy-path test above never makes the blob older,
    /// so this pins the `bm < xm` branch specifically.
    #[test]
    fn npu_aot_blob_rejects_blob_older_than_ir() {
        use std::time::{Duration, SystemTime};
        let dir = std::env::temp_dir().join(format!("aot-blob-stale-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let xml = dir.join("openvino_model.xml");
        let blob = dir.join("openvino_model.blob");
        std::fs::write(&xml, "x").unwrap();
        std::fs::write(&blob, "b").unwrap();
        // Backdate the blob 60 s behind the IR it claims to be a compile of.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&blob)
            .unwrap()
            .set_modified(SystemTime::now() - Duration::from_secs(60))
            .unwrap();
        assert_eq!(npu_aot_blob(&xml, "NPU"), None);

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A blob import must drop CACHE_DIR (an import never writes the compile
    /// cache, and a core-level cache property on `import_model` risks an
    /// unsupported-property error that breaks AOT blob import outright) while
    /// leaving every other plugin property intact.
    #[test]
    fn import_plugin_strips_cache_dir_keeps_rest() {
        let p = PluginConfig::new()
            .with("CACHE_DIR", "/tmp/x")
            .with("PERFORMANCE_HINT", "LATENCY")
            .with("NPU_USE_NPUW", "YES");
        let out = import_plugin(&p);
        assert!(!out.entries.iter().any(|(k, _)| k == "CACHE_DIR"));
        assert!(out
            .entries
            .iter()
            .any(|(k, v)| k == "PERFORMANCE_HINT" && v == "LATENCY"));
        assert!(out
            .entries
            .iter()
            .any(|(k, v)| k == "NPU_USE_NPUW" && v == "YES"));
        assert_eq!(out.entries.len(), 2);
    }

    #[test]
    fn argmax_row_selects_requested_row() {
        // 3 rows of vocab 4; best of row 1 is index 2; row 2 (pad garbage)
        // would pick index 3 — the chunk path must not read it.
        let logits = [
            0.0, 9.0, 0.0, 0.0, // row 0
            0.0, 0.0, 7.0, 0.0, // row 1
            0.0, 0.0, 0.0, 8.0, // row 2
        ];
        let shape = [1usize, 3, 4];
        assert_eq!(argmax_logits_row(&logits, &shape, 0).unwrap(), 1);
        assert_eq!(argmax_logits_row(&logits, &shape, 1).unwrap(), 2);
        assert_eq!(argmax_logits_row(&logits, &shape, 2).unwrap(), 3);
        assert!(argmax_logits_row(&logits, &shape, 3).is_err());
    }

    // ---- load-time validation of the prefill variant ----

    fn write_stage_dir(tag: &str, stage_cfg: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "cascadia-prefill-test-{}-{tag}",
            std::process::id()
        ));
        let stage = dir.join("stage_0");
        std::fs::create_dir_all(&stage).unwrap();
        std::fs::write(
            dir.join("pipeline_config.json"),
            r#"{"model_id":"m","num_stages":1,"num_layers":2,"hidden_size":8}"#,
        )
        .unwrap();
        std::fs::write(stage.join("stage_config.json"), stage_cfg).unwrap();
        dir
    }

    #[tokio::test]
    async fn prefill_device_on_stateful_shard_rejected() {
        let dir = write_stage_dir(
            "stateful",
            r#"{"layer_start":0,"layer_end":2,"has_embed":true,"has_head":true,"stateful":true}"#,
        );
        let mut b = OvRuntimeBuilder::new(&dir, 0, 1, "CPU").with_prefill_device("NPU");
        let err = b
            .load(ShardSpec::single_stage("m", "CPU"))
            .await
            .err()
            .expect("stateful + --prefill-device must be rejected");
        let msg = err.to_string();
        assert!(msg.contains("--prefill-device"), "got: {msg}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn inconsistent_prefill_context_rejected() {
        // static_context=8 → decode past_len=7; seq=4 needs context 11, not 12.
        let dir = write_stage_dir(
            "badctx",
            r#"{"layer_start":0,"layer_end":2,"has_embed":true,"has_head":true,
                "stateful":false,"static_seq":1,"static_context":8,
                "static_prefill_seq":4,"static_prefill_context":12,
                "num_kv_heads":2,"head_dim":4}"#,
        );
        let mut b = OvRuntimeBuilder::new(&dir, 0, 1, "CPU");
        let err = b
            .load(ShardSpec::single_stage("m", "CPU"))
            .await
            .err()
            .expect("mismatched prefill context must be rejected");
        assert!(err.to_string().contains("static_prefill"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn advertised_prefill_variant_missing_file_rejected() {
        let dir = write_stage_dir(
            "nofile",
            r#"{"layer_start":0,"layer_end":2,"has_embed":true,"has_head":true,
                "stateful":false,"static_seq":1,"static_context":8,
                "static_prefill_seq":4,"static_prefill_context":11,
                "num_kv_heads":2,"head_dim":4}"#,
        );
        let mut b = OvRuntimeBuilder::new(&dir, 0, 1, "CPU");
        let err = b
            .load(ShardSpec::single_stage("m", "CPU"))
            .await
            .err()
            .expect("advertised variant without the IR file must be rejected");
        assert!(err.to_string().contains("missing"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn gemv_offload_on_stateful_shard_rejected() {
        let dir = write_stage_dir(
            "gemv-stateful",
            r#"{"layer_start":0,"layer_end":2,"has_embed":true,"has_head":true,"stateful":true}"#,
        );
        let mut b = OvRuntimeBuilder::new(&dir, 0, 1, "CPU").with_gemv_offload(true);
        let err = b
            .load(ShardSpec::single_stage("m", "CPU"))
            .await
            .err()
            .expect("stateful + --gemv-offload must be rejected");
        assert!(err.to_string().contains("--gemv-offload"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn gemv_offload_on_non_cpu_device_rejected() {
        let dir = write_stage_dir(
            "gemv-npu",
            r#"{"layer_start":0,"layer_end":2,"has_embed":true,"has_head":true,
                "stateful":false,"static_seq":1,"static_context":8,
                "num_kv_heads":2,"head_dim":4}"#,
        );
        let mut b = OvRuntimeBuilder::new(&dir, 0, 1, "NPU").with_gemv_offload(true);
        let err = b
            .load(ShardSpec::single_stage("m", "NPU"))
            .await
            .err()
            .expect("non-CPU device + --gemv-offload must be rejected");
        assert!(err.to_string().contains("CPU"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn park_prefill_on_stateful_shard_rejected() {
        let dir = write_stage_dir(
            "park-stateful",
            r#"{"layer_start":0,"layer_end":2,"has_embed":true,"has_head":true,"stateful":true}"#,
        );
        let mut b = OvRuntimeBuilder::new(&dir, 0, 1, "CPU").with_prefill_parking(true);
        let err = b
            .load(ShardSpec::single_stage("m", "CPU"))
            .await
            .err()
            .expect("stateful + --park-prefill must be rejected");
        assert!(err.to_string().contains("--park-prefill"), "got: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[tokio::test]
    async fn disable_chunked_prefill_skips_variant() {
        // Same config as above (variant advertised, file missing) but with
        // chunked prefill disabled: validation must not fire; the load then
        // proceeds to the decode-model compile, which errs (stub / no IR) —
        // proving the prefill variant was skipped, not rejected.
        let dir = write_stage_dir(
            "disabled",
            r#"{"layer_start":0,"layer_end":2,"has_embed":true,"has_head":true,
                "stateful":false,"static_seq":1,"static_context":8,
                "static_prefill_seq":4,"static_prefill_context":11,
                "num_kv_heads":2,"head_dim":4}"#,
        );
        let mut b = OvRuntimeBuilder::new(&dir, 0, 1, "CPU").with_chunked_prefill_disabled(true);
        let err = b
            .load(ShardSpec::single_stage("m", "CPU"))
            .await
            .err()
            .expect("load still fails later (no real IR/OV in stub tests)");
        let msg = err.to_string();
        assert!(
            !msg.contains("static_prefill") && !msg.contains("missing —"),
            "prefill validation should be skipped when disabled; got: {msg}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    // -------- per-hop sequence echo (token desync guard) --------
    //
    // `OvRuntimeEngine` can't be constructed without a compiled OpenVINO IR
    // (stub mode errors), so these exercise the extracted wire helpers over real
    // ActivationServer/ActivationClient loopback pairs, mirroring the transport
    // crate's roundtrip tests.
    //
    // send_hidden_frames / recv_hidden_frames / recv_token_seq_checked ARE the
    // bodies of send_hidden_downstream / recv_hidden_from_upstream /
    // recv_token_from_downstream, so those three are covered here.
    // send_token_to_upstream is NOT: its body inlines the encode, the lock and
    // the send, so what these tests cover of it is the encoder alone.
    //
    // Still untested for want of a constructible engine: the field wiring
    // itself — the stamp/echo assignments and the escalation counter — and the
    // engine-lock release that motivates the bounded wait. Those need either a
    // seam that does not exist yet or hardware.

    /// Stand up a connected (client, server) loopback pair. `client` is the
    /// engine's `downstream` (an ActivationClient); `server` plays the
    /// downstream/upstream peer.
    async fn loopback() -> (ActivationClient, ActivationServer) {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let port = server.port();
        let h = tokio::spawn(async move {
            server.accept().await.unwrap();
            server
        });
        let mut client = ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        let server = h.await.unwrap();
        (client, server)
    }

    /// [`recv_control_ack`] on a link that owes nothing: the ack (or why none
    /// came) and what the wait saw on the way.
    #[cfg(feature = "kv_coord")]
    async fn read_control_ack(
        g: &mut ActivationClient,
        budget: Duration,
        what: &str,
    ) -> (EngineResult<WireTensor>, AckWaitSeen) {
        let mut seen = AckWaitSeen::default();
        let deadline_at = std::time::Instant::now() + budget;
        let owed = OwedAcks::default();
        let ack = recv_control_ack(g, deadline_at, budget, &owed, 0, what, "test", &mut seen).await;
        (ack, seen)
    }

    /// Send `ABORT` downstream and read its ack through [`read_control_ack`].
    #[cfg(feature = "kv_coord")]
    async fn send_abort_frame(
        downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
        budget: Duration,
    ) -> Result<(EngineResult<WireTensor>, AckWaitSeen), cascadia_transport::TransportError> {
        let t = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_ABORT]);
        let mut g = downstream.lock().await;
        g.send(&t).await?;
        Ok(read_control_ack(&mut g, budget, "ABORT").await)
    }

    #[tokio::test]
    async fn recv_token_discards_stale_then_returns_correct() {
        let (client, mut server) = loopback().await;
        let awaiting = 5u32;
        // A stale orphan (wrong echoed seq) precedes the correct token.
        server.send(&encode_token_with_seq(99, 4)).await.unwrap();
        server
            .send(&encode_token_with_seq(42, awaiting))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let tok = recv_token_seq_checked(&downstream, awaiting, false, &OwedAcks::default())
            .await
            .unwrap();
        assert_eq!(tok, 42, "stale token must be skipped, correct one returned");
    }

    // -------- late RESTORE/ABORT acks (warm restore of a large KV blob) --------
    //
    // A cross-chain warm restore ships the tail's KV slice inline in the RESTORE frame (~97 MB
    // for a ~1,500-token Llama-8B prompt). On a slow link the tail is still reading it when the
    // head's ack wait runs out, so the head gives up, sends ABORT and reprefills cold — and the
    // tail's acks then arrive late, ahead of the cold prefill's token. These drive the exact head
    // wire sequence (`restore_exchange` → `abort_exchange` → `send_hidden_frames` →
    // `recv_token_seq_checked`) against a fake tail on a loopback pair.

    /// The fake tail: answer RESTORE only after `release` fires (the head's wait has run out),
    /// then ABORT, then the cold prefill's `[lead][hidden]` with a token echoing its seq.
    #[cfg(feature = "kv_coord")]
    fn spawn_late_ack_tail(
        mut tail: ActivationServer,
        release: tokio::sync::oneshot::Receiver<()>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let (restore, _) = tail.recv().await.unwrap();
            assert_eq!(restore.data.first(), Some(&OPCODE_RESTORE));
            release.await.unwrap();
            let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
            tail.send(&ack).await.unwrap();
            let (abort, _) = tail.recv().await.unwrap();
            assert_eq!(abort.data.first(), Some(&OPCODE_ABORT));
            let ack = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_ABORT_ACK]);
            tail.send(&ack).await.unwrap();
            let (lead, _) = tail.recv().await.unwrap();
            let (seq, _) = decode_wire_lead(&lead, false).unwrap();
            let _hidden = tail.recv().await.unwrap();
            tail.send(&encode_token_with_seq(42, seq)).await.unwrap();
        })
    }

    #[cfg(feature = "kv_coord")]
    fn restore_frame(epoch: u64) -> WireTensor {
        let mut data = vec![OPCODE_RESTORE];
        data.extend_from_slice(&epoch.to_le_bytes());
        WireTensor::new(WireDType::I8, [1, 1, data.len() as u32], data)
    }

    #[cfg(feature = "kv_coord")]
    fn owed_now(owed: &OwedAcks) -> Vec<u8> {
        lock_owed(owed).iter().copied().collect()
    }

    /// The rig failure: the RESTORE ack misses the head's deadline, the ABORT wait then reads
    /// that late RESTORE ack, and the ABORT ack is left in the stream ahead of the cold prefill's
    /// token. The cold reprefill must still get its token.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_late_restore_ack_does_not_desync_the_cold_reprefill() {
        let (client, tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let (release, released) = tokio::sync::oneshot::channel();
        let tail = spawn_late_ack_tail(tail, released);

        let err = restore_exchange(
            &downstream,
            &restore_frame(7),
            Duration::from_millis(50),
            Duration::from_millis(50),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("RESTORE ack timed out"), "{err}");
        assert_eq!(
            owed_now(&owed),
            [OPCODE_RESTORE_ACK],
            "the timed-out RESTORE ack is owed"
        );
        release.send(()).unwrap();
        abort_exchange(
            &downstream,
            Duration::from_secs(5),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert!(
            owed_now(&owed).is_empty(),
            "the ABORT wait skipped the late RESTORE ack"
        );

        let hid = WireTensor::new(WireDType::F16, [1, 1, 2], vec![1, 2, 3, 4]);
        send_hidden_frames(&downstream, 3, None, None, hid)
            .await
            .unwrap();
        let tok = recv_token_seq_checked(&downstream, 3, true, &owed)
            .await
            .map_err(TokenWaitFailure::into_error)
            .unwrap();
        assert_eq!(tok, 42);
        assert!(owed_now(&owed).is_empty());
        tail.await.unwrap();
    }

    /// Both acks late: the RESTORE and the ABORT waits both run out, so both acks sit ahead of
    /// the cold prefill's token. The cold reprefill must still get its token.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn late_restore_and_abort_acks_do_not_desync_the_cold_reprefill() {
        let (client, tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let (release, released) = tokio::sync::oneshot::channel();
        let tail = spawn_late_ack_tail(tail, released);

        assert!(restore_exchange(
            &downstream,
            &restore_frame(7),
            Duration::from_millis(50),
            Duration::from_millis(50),
            &owed,
            &mut AckWaitSeen::default()
        )
        .await
        .is_err());
        abort_exchange(
            &downstream,
            Duration::from_millis(50),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert_eq!(
            owed_now(&owed),
            [OPCODE_RESTORE_ACK, OPCODE_ABORT_ACK],
            "both timed-out acks are owed, in order"
        );
        release.send(()).unwrap();

        let hid = WireTensor::new(WireDType::F16, [1, 1, 2], vec![1, 2, 3, 4]);
        send_hidden_frames(&downstream, 3, None, None, hid)
            .await
            .unwrap();
        let tok = recv_token_seq_checked(&downstream, 3, true, &owed)
            .await
            .map_err(TokenWaitFailure::into_error)
            .unwrap();
        assert_eq!(tok, 42);
        assert!(owed_now(&owed).is_empty());
        tail.await.unwrap();
    }

    /// A control ack that was never owed is not skipped: ahead of a token it still fails the
    /// token read loudly, exactly as before owed-ack counting.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn an_unowed_control_ack_still_fails_the_token_read() {
        let (client, mut server) = loopback().await;
        let ack = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_ABORT_ACK]);
        server.send(&ack).await.unwrap();
        server.send(&encode_token_with_seq(42, 5)).await.unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let err = recv_token_seq_checked(&downstream, 5, false, &owed)
            .await
            .map_err(TokenWaitFailure::into_error)
            .unwrap_err();
        assert!(err.to_string().contains("expected an I32"), "{err}");
        assert!(owed_now(&owed).is_empty());
    }

    /// A late CAPTURE ack: its wait times out (owed 1), and the next RESTORE's ack wait skips the
    /// late CAPTURE ack and reads its own verdict.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_late_capture_ack_is_skipped_by_the_next_restore() {
        let (client, mut tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let (release, released) = tokio::sync::oneshot::channel::<()>();
        let tail = tokio::spawn(async move {
            let (capture, _) = tail.recv().await.unwrap();
            assert_eq!(capture.data.first(), Some(&OPCODE_CAPTURE));
            released.await.unwrap();
            let ack = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_CAPTURE_ACK]);
            tail.send(&ack).await.unwrap();
            let (restore, _) = tail.recv().await.unwrap();
            assert_eq!(restore.data.first(), Some(&OPCODE_RESTORE));
            let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
            tail.send(&ack).await.unwrap();
        });

        let capture = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_CAPTURE]);
        let err = capture_exchange(
            &downstream,
            &capture,
            Duration::from_millis(50),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("CAPTURE ack timed out"), "{err}");
        assert_eq!(owed_now(&owed), [OPCODE_CAPTURE_ACK]);
        release.send(()).unwrap();

        let ok = restore_exchange(
            &downstream,
            &restore_frame(9),
            Duration::from_secs(5),
            Duration::from_secs(5),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert!(
            ok,
            "the RESTORE verdict must be read past the late CAPTURE ack"
        );
        assert!(owed_now(&owed).is_empty());
        tail.await.unwrap();
    }

    /// An orphan token reply (left by an earlier timed-out token wait) ahead of a RESTORE ack is
    /// skipped, not read as a "bad RESTORE ack".
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn an_orphan_token_ahead_of_a_restore_ack_is_skipped() {
        let (client, mut tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let tail = tokio::spawn(async move {
            let (restore, _) = tail.recv().await.unwrap();
            assert_eq!(restore.data.first(), Some(&OPCODE_RESTORE));
            tail.send(&encode_token_with_seq(17, 2)).await.unwrap();
            let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
            tail.send(&ack).await.unwrap();
        });

        let ok = restore_exchange(
            &downstream,
            &restore_frame(9),
            Duration::from_secs(5),
            Duration::from_secs(5),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert!(ok);
        assert!(owed_now(&owed).is_empty());
        tail.await.unwrap();
    }

    /// A CAPTURE the tail fails WITHOUT acking (a bad body, or an older build meeting CAPTURE_V2):
    /// the owed CAPTURE ack never comes, so the next RESTORE must read its own ack at once rather
    /// than skip it as "late" and burn its whole budget.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_capture_ack_that_never_comes_does_not_eat_the_next_restore_ack() {
        let (client, mut tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let (release, released) = tokio::sync::oneshot::channel::<()>();
        let tail = tokio::spawn(async move {
            let (capture, _) = tail.recv().await.unwrap();
            assert_eq!(capture.data.first(), Some(&OPCODE_CAPTURE));
            // The tail rejects the frame and sends nothing back.
            released.await.unwrap();
            let (restore, _) = tail.recv().await.unwrap();
            assert_eq!(restore.data.first(), Some(&OPCODE_RESTORE));
            let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
            tail.send(&ack).await.unwrap();
        });

        let capture = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_CAPTURE]);
        capture_exchange(
            &downstream,
            &capture,
            Duration::from_millis(50),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(owed_now(&owed), [OPCODE_CAPTURE_ACK]);
        release.send(()).unwrap();

        let budget = Duration::from_secs(5);
        let started = std::time::Instant::now();
        let ok = restore_exchange(
            &downstream,
            &restore_frame(9),
            budget,
            budget,
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert!(ok, "the RESTORE must read its own verdict");
        assert!(
            started.elapsed() < budget / 2,
            "the RESTORE ack was read at once, not after the budget ran out"
        );
        assert!(
            owed_now(&owed).is_empty(),
            "the never-sent CAPTURE ack is abandoned"
        );
        tail.await.unwrap();
    }

    /// A CAPTURE ack that never comes, then a matching token: the token clears the owed queue, so the
    /// next CAPTUREs read their own acks rather than skip them as "late".
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_matching_token_clears_the_owed_acks_for_the_next_captures() {
        let (client, mut tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let (done, finished) = tokio::sync::oneshot::channel::<()>();
        let tail = tokio::spawn(async move {
            // The tail rejects the first CAPTURE and sends nothing back.
            let (capture, _) = tail.recv().await.unwrap();
            assert_eq!(capture.data.first(), Some(&OPCODE_CAPTURE));
            for _ in 0..2 {
                let (lead, _) = tail.recv().await.unwrap();
                let (seq, _) = decode_wire_lead(&lead, false).unwrap();
                let _hidden = tail.recv().await.unwrap();
                tail.send(&encode_token_with_seq(42, seq)).await.unwrap();
                let (capture, _) = tail.recv().await.unwrap();
                assert_eq!(capture.data.first(), Some(&OPCODE_CAPTURE));
                let ack = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_CAPTURE_ACK]);
                tail.send(&ack).await.unwrap();
            }
            // Keep the link open, so a skipped ack shows as a timeout.
            let _ = finished.await;
        });

        let capture = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_CAPTURE]);
        capture_exchange(
            &downstream,
            &capture,
            Duration::from_millis(50),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(owed_now(&owed), [OPCODE_CAPTURE_ACK]);

        for seq in 1..=2 {
            let hid = WireTensor::new(WireDType::F16, [1, 1, 2], vec![1, 2, 3, 4]);
            send_hidden_frames(&downstream, seq, None, None, hid)
                .await
                .unwrap();
            let tok = recv_token_seq_checked(&downstream, seq, false, &owed)
                .await
                .map_err(TokenWaitFailure::into_error)
                .unwrap();
            assert_eq!(tok, 42);
            capture_exchange(
                &downstream,
                &capture,
                Duration::from_secs(2),
                &owed,
                &mut AckWaitSeen::default(),
            )
            .await
            .expect("the CAPTURE must read its own ack");
            assert!(owed_now(&owed).is_empty());
        }
        let _ = done.send(());
        tail.await.unwrap();
    }

    /// A left-over RESTORE ack and ABORT ack (owed [4, 6]) ahead of a new RESTORE's ack: both are
    /// skipped in order and the new RESTORE reads its own verdict.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn owed_restore_and_abort_acks_are_skipped_before_a_new_restore_verdict() {
        let (client, mut tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        owe_control_ack(&owed, OPCODE_RESTORE_ACK);
        owe_control_ack(&owed, OPCODE_ABORT_ACK);
        let tail = tokio::spawn(async move {
            let (restore, _) = tail.recv().await.unwrap();
            assert_eq!(restore.data.first(), Some(&OPCODE_RESTORE));
            let old = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
            tail.send(&old).await.unwrap();
            let abort = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_ABORT_ACK]);
            tail.send(&abort).await.unwrap();
            let new = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 0]);
            tail.send(&new).await.unwrap();
        });

        let ok = restore_exchange(
            &downstream,
            &restore_frame(9),
            Duration::from_secs(5),
            Duration::from_secs(5),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert!(
            !ok,
            "the new RESTORE's own verdict (0) must be read, not the old one (1)"
        );
        assert!(owed_now(&owed).is_empty());
        tail.await.unwrap();
    }

    /// The ABORT wait reads a frame that is not its ack (an unowed CAPTURE ack): ABORT stays
    /// best-effort (Ok), and its own ack becomes owed so the token read skips it when it arrives.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn an_abort_wait_that_reads_a_foreign_frame_owes_its_ack() {
        let (client, mut tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let tail = tokio::spawn(async move {
            let (abort, _) = tail.recv().await.unwrap();
            assert_eq!(abort.data.first(), Some(&OPCODE_ABORT));
            let stray = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_CAPTURE_ACK]);
            tail.send(&stray).await.unwrap();
            let ack = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_ABORT_ACK]);
            tail.send(&ack).await.unwrap();
            let (lead, _) = tail.recv().await.unwrap();
            let (seq, _) = decode_wire_lead(&lead, false).unwrap();
            let _hidden = tail.recv().await.unwrap();
            tail.send(&encode_token_with_seq(42, seq)).await.unwrap();
        });

        abort_exchange(
            &downstream,
            Duration::from_secs(5),
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert_eq!(owed_now(&owed), [OPCODE_ABORT_ACK]);

        let hid = WireTensor::new(WireDType::F16, [1, 1, 2], vec![1, 2, 3, 4]);
        send_hidden_frames(&downstream, 3, None, None, hid)
            .await
            .unwrap();
        let tok = recv_token_seq_checked(&downstream, 3, true, &owed)
            .await
            .map_err(TokenWaitFailure::into_error)
            .unwrap();
        assert_eq!(tok, 42);
        assert!(owed_now(&owed).is_empty());
        tail.await.unwrap();
    }

    /// A full owed queue keeps its front (the ack that arrives first) and does not track the new
    /// ack, so the acks already owed still match in order.
    #[cfg(feature = "kv_coord")]
    #[test]
    fn a_full_owed_queue_keeps_its_front_and_drops_the_new_ack() {
        let owed = OwedAcks::default();
        for _ in 0..OWED_ACKS_CAP {
            owe_control_ack(&owed, OPCODE_RESTORE_ACK);
        }
        owe_control_ack(&owed, OPCODE_ABORT_ACK);
        assert_eq!(owed_now(&owed), vec![OPCODE_RESTORE_ACK; OWED_ACKS_CAP]);
        let late = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
        assert!(skip_late_control_ack(&late, &owed, "test"));
        assert_eq!(owed_now(&owed).len(), OWED_ACKS_CAP - 1);
    }

    #[cfg(feature = "kv_coord")]
    #[test]
    fn restore_ack_budget_grows_with_the_frame_and_is_capped() {
        let base = Duration::from_secs(60);
        let floor = RESTORE_ACK_TIMEOUT;
        // An empty frame gets today's fixed bound.
        assert_eq!(restore_ack_budget(0, floor, base), RESTORE_ACK_TIMEOUT);
        // The rig's ~97 MB slice: 15 s + 97,061,017 B at 1 MiB/s (92.564 s).
        assert_eq!(
            restore_ack_budget(97_061_017, floor, base),
            Duration::from_millis(15_000 + 92_564)
        );
        // A huge frame is capped at the cold prefill reply budget (600 s at the default 60 s).
        assert_eq!(
            restore_ack_budget(usize::MAX, floor, base),
            token_recv_deadline(base, true)
        );
        assert_eq!(token_recv_deadline(base, true), Duration::from_secs(600));
        // A tiny recv_timeout (cap 10 s) never drops the bound below the 15 s floor.
        let tiny = Duration::from_secs(1);
        assert_eq!(token_recv_deadline(tiny, true), Duration::from_secs(10));
        assert_eq!(restore_ack_budget(0, floor, tiny), RESTORE_ACK_TIMEOUT);
        assert_eq!(
            restore_ack_budget(97_061_017, floor, tiny),
            RESTORE_ACK_TIMEOUT
        );
    }

    /// A matching echo returns that token. (Named for what it asserts — the
    /// value — not for timing, which nothing here measures.)
    #[tokio::test]
    async fn recv_token_seq_match_returns_the_token() {
        let (client, mut server) = loopback().await;
        let awaiting = 7u32;
        server
            .send(&encode_token_with_seq(123, awaiting))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let tok = recv_token_seq_checked(&downstream, awaiting, false, &OwedAcks::default())
            .await
            .unwrap();
        assert_eq!(tok, 123);
    }

    #[test]
    fn token_frame_carries_token_and_seq() {
        // send_token_to_upstream emits I32[1,1,2] = [token, inbound_seq].
        let t = encode_token_with_seq(42, 9);
        assert_eq!(t.dtype, WireDType::I32);
        assert_eq!(t.shape, [1, 1, 2]);
        assert_eq!(t.data.len(), 8);
        assert_eq!(&t.data[0..4], &42i32.to_le_bytes());
        assert_eq!(&t.data[4..8], &9i32.to_le_bytes());
        assert_eq!(decode_token_with_seq(&t).unwrap(), (42, 9));
    }

    /// The token frame must be validated by dtype AND shape, not length alone.
    /// Both rejections below are 8-byte frames that a length-only check waved
    /// through — the packed one silently produced a token on the first exchange
    /// of a mismatched pipeline, because `echo_seq` decoded as 0 and the first
    /// stamped seq was 0 too.
    /// A NACK for the generation we are waiting on aborts it — and does so as
    /// `BatchAborted`, which is structurally non-fatal, so a relay rank backs
    /// off and keeps driving instead of exiting for a supervisor rebuild.
    #[tokio::test]
    async fn matching_seq_nack_aborts_the_generation_without_killing_the_link() {
        let (client, mut server) = loopback().await;
        let awaiting = 5u32;
        server
            .send(&encode_token_with_seq(NACK_TOKEN, awaiting))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let err = recv_token_seq_checked(&downstream, awaiting, false, &OwedAcks::default())
            .await
            .unwrap_err();
        // `Other`, not `TimedOut`: a NACK proves the link delivered bytes, so
        // it must not count toward relay escalation.
        assert!(matches!(err, TokenWaitFailure::Other(_)), "{err:?}");
        let err = err.into_error();
        assert!(matches!(err, EngineError::BatchAborted(_)), "{err:?}");
        assert!(
            !err.is_connection_fatal(),
            "a NACKed generation must not tear the stage down: {err}"
        );
    }

    /// The reason the NACK rides the ordinary seq-tagged frame instead of a
    /// distinctly-shaped one.
    ///
    /// Upstream and downstream run the same token budget, so a timeout-driven
    /// NACK is typically sent AFTER the upstream already gave up: it sits in
    /// the socket and is read by the NEXT request. Carrying the seq means the
    /// existing stale-discard loop throws it away. A shapewise NACK would carry
    /// no seq, so nothing could reject it and it would abort the next, healthy
    /// generation instead.
    #[tokio::test]
    async fn a_stale_nack_cannot_poison_the_next_generation() {
        let (client, mut server) = loopback().await;
        // The abandoned generation's NACK, still in the socket...
        server
            .send(&encode_token_with_seq(NACK_TOKEN, 4))
            .await
            .unwrap();
        // ...then the current generation's real token.
        server.send(&encode_token_with_seq(42, 5)).await.unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let tok = recv_token_seq_checked(&downstream, 5, false, &OwedAcks::default())
            .await
            .unwrap();
        assert_eq!(tok, 42, "a stale NACK must be discarded, not honoured");
    }

    /// A wait that only ever sees WRONG-seq frames must report why it gave up.
    /// Without the discard count and the last echoed seq, a version skew or a
    /// downstream answering a different request is indistinguishable from a
    /// slow stage, and the operator goes looking at the network.
    #[tokio::test]
    async fn a_wait_that_only_discards_reports_the_discards() {
        let (client, mut server) = loopback().await;
        let _knob = crate::timeout_knob_lock();
        cascadia_transport::set_activation_timeout_secs(1);
        // Three frames, none of them echoing the seq we are waiting on.
        for s in [11u32, 12, 13] {
            server.send(&encode_token_with_seq(5, s)).await.unwrap();
        }
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let err = recv_token_seq_checked(&downstream, 99, false, &OwedAcks::default())
            .await
            .unwrap_err();
        cascadia_transport::set_activation_timeout_secs(0);

        assert!(matches!(err, TokenWaitFailure::TimedOut(_)), "{err:?}");
        let msg = err.into_error().to_string();
        assert!(msg.contains("expected seq 99"), "{msg}");
        assert!(msg.contains("3 stale token frame(s)"), "{msg}");
        assert!(msg.contains("last echoing seq 13"), "{msg}");
        assert!(msg.contains("same build"), "no remedy named: {msg}");
    }

    /// A wait that saw nothing at all says so, rather than implying frames were
    /// discarded — the two point at completely different causes.
    #[tokio::test]
    async fn a_silent_wait_says_no_frame_arrived() {
        let (client, _server) = loopback().await;
        let _knob = crate::timeout_knob_lock();
        cascadia_transport::set_activation_timeout_secs(1);
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let err = recv_token_seq_checked(&downstream, 7, false, &OwedAcks::default())
            .await
            .unwrap_err();
        cascadia_transport::set_activation_timeout_secs(0);
        let msg = err.into_error().to_string();
        assert!(msg.contains("no token frame arrived"), "{msg}");
        // The transport's own wording is carried as the cause, not replaced.
        assert!(msg.contains("frame-start wait timed out"), "{msg}");
    }

    /// #40: a bounded frame-start timeout must classify NON-fatal at the ENGINE
    /// layer too, where the verdict is a substring rule over the flattened
    /// message.
    ///
    /// This assertion lives here, in the crate that depends on BOTH
    /// `cascadia-transport` and `cascadia-engine`, and builds the string from
    /// the real `TransportError` Display. The equivalent test in
    /// `cascadia-engine` hardcoded its own copy of the text — and that crate
    /// does not depend on the transport at all, so rewording the `#[error]`
    /// attribute left the test green while production flipped to fatal and
    /// started dropping a socket the engine cannot re-dial. A pin that cannot
    /// observe what it pins is not a pin.
    #[test]
    fn transport_frame_start_timeout_is_non_fatal_at_the_engine_layer() {
        let display = cascadia_transport::TransportError::FrameStartTimeout(
            std::time::Duration::from_secs(120),
        )
        .to_string();
        assert!(
            !EngineError::Backend(display.clone()).is_connection_fatal(),
            "a retryable frame-start timeout must not read as fatal: {display}"
        );
        // The sibling ceiling stays fatal — the classifier is narrowed, not
        // blunted, and these two differ only in which recv asked.
        let ceiling = cascadia_transport::TransportError::FrameIdleCeiling(
            std::time::Duration::from_secs(900),
        )
        .to_string();
        assert!(
            EngineError::Backend(ceiling.clone()).is_connection_fatal(),
            "the idle ceiling must stay fatal: {ceiling}"
        );
    }

    /// Whichever exit fires, the wait must stay RETRYABLE. The head cannot
    /// re-dial its downstream, so a token timeout classifying fatal would drop
    /// the socket permanently — the #40 brick this bounded recv exists to avoid.
    #[test]
    fn a_token_wait_timeout_is_never_connection_fatal() {
        for (discarded, last) in [(0u64, None), (7, Some(3u32))] {
            let e = token_wait_timeout_error(
                std::time::Duration::from_secs(120),
                42,
                discarded,
                last,
                &cascadia_transport::TransportError::FrameStartTimeout(
                    std::time::Duration::from_secs(120),
                )
                .to_string(),
            );
            assert!(!e.is_connection_fatal(), "{e}");
        }
    }

    /// The token budget: decode gets the base `recv_timeout`, prefill gets the
    /// widened one, and BOTH are capped so an operator-raised `recv_timeout`
    /// cannot grow the engine-lock hold without bound (#40).
    ///
    /// This was untestable while the `min()` lived inline in an async fn that
    /// needed a live socket — flipping it to `max()` passed the whole suite.
    #[test]
    fn token_recv_deadline_widens_for_prefill_and_clamps_both() {
        use std::time::Duration;
        let f = cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR;
        // Below the ceiling: the configured value governs, x factor for prefill.
        assert_eq!(
            token_recv_deadline(Duration::from_secs(60), false),
            Duration::from_secs(60)
        );
        assert_eq!(
            token_recv_deadline(Duration::from_secs(60), true),
            Duration::from_secs(60) * f
        );
        // At the rig's config: decode sits exactly on the ceiling, and prefill
        // gets the same 1200s `recv_reply_prefill` used to give it.
        assert_eq!(
            token_recv_deadline(Duration::from_secs(120), false),
            TOKEN_RECV_DEADLINE_CEILING
        );
        assert_eq!(
            token_recv_deadline(Duration::from_secs(120), true),
            TOKEN_RECV_DEADLINE_CEILING * f
        );
        // Above it, the cap binds on both paths — this is the assertion a
        // `max()` typo fails.
        assert_eq!(
            token_recv_deadline(Duration::from_secs(600), false),
            TOKEN_RECV_DEADLINE_CEILING
        );
        assert_eq!(
            token_recv_deadline(Duration::from_secs(600), true),
            TOKEN_RECV_DEADLINE_CEILING * f
        );
        // An absurd configured base clamps rather than panicking on overflow.
        assert_eq!(
            token_recv_deadline(Duration::MAX, true),
            TOKEN_RECV_DEADLINE_CEILING * f
        );
    }

    /// A frame-start timeout is the ONLY token-wait failure that says anything
    /// about the link, so it is the only one that may count toward escalating a
    /// relay rank. Pinned on the TYPED split rather than on message text —
    /// keying escalation off a substring is the fragility `BatchAborted` exists
    /// to end.
    #[tokio::test]
    async fn only_a_timeout_counts_toward_relay_escalation() {
        // Silent peer → the bounded frame-start elapses → TimedOut.
        let (client, _server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let _knob = crate::timeout_knob_lock();
        cascadia_transport::set_activation_timeout_secs(1);
        let err = recv_token_seq_checked(&downstream, 0, false, &OwedAcks::default())
            .await
            .unwrap_err();
        cascadia_transport::set_activation_timeout_secs(0);
        assert!(matches!(err, TokenWaitFailure::TimedOut(_)), "{err:?}");

        // A malformed frame is an answer, not a silence: bytes arrived, so the
        // link is not the suspect and the counter must reset.
        let (client, mut server) = loopback().await;
        server.send(&encode_wire_tokens(&[7])).await.unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let err = recv_token_seq_checked(&downstream, 0, false, &OwedAcks::default())
            .await
            .unwrap_err();
        assert!(matches!(err, TokenWaitFailure::Other(_)), "{err:?}");
    }

    /// The streak counts CONSECUTIVE silences and is cleared by any answer.
    ///
    /// The reset is the load-bearing half: without it, three timeouts spread
    /// across an otherwise healthy day would eventually tear down a working
    /// relay rank. Note a rebuilt middle also costs the head a restart (it
    /// cannot re-dial), so a false positive takes down two ranks, not one.
    #[test]
    fn timeout_streak_counts_silence_and_resets_on_any_answer() {
        assert_eq!(next_timeout_streak(0, true), 1);
        assert_eq!(next_timeout_streak(1, true), 2);
        assert_eq!(next_timeout_streak(2, true), 3);
        // A token, a NACK, or a malformed frame all land here.
        assert_eq!(next_timeout_streak(2, false), 0);
        assert_eq!(next_timeout_streak(0, false), 0);
        // A stage shouting into the void for a very long time must not wrap
        // back under the threshold.
        assert_eq!(next_timeout_streak(u32::MAX, true), u32::MAX);
    }

    /// Escalation needs BOTH a failed step and a full streak.
    #[test]
    fn relay_escalates_only_on_a_full_streak_of_failures() {
        let n = RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT;
        // Short of the threshold: keep serving.
        for s in 0..n {
            assert!(!should_escalate(s, true), "escalated early at streak {s}");
        }
        assert!(should_escalate(n, true));
        assert!(should_escalate(n + 1, true));
        // A step that SUCCEEDED must never trip the exit, whatever the streak —
        // the streak is only cleared on the recv path, and a success here means
        // the pipeline just delivered.
        for s in [0, n, n + 5, u32::MAX] {
            assert!(!should_escalate(s, false), "escalated on success at {s}");
        }
    }

    /// The sequence that distinguishes "dead link" from "unlucky day": an answer
    /// in the middle of a run of timeouts must prevent the exit entirely.
    #[test]
    fn an_answer_between_timeouts_prevents_escalation() {
        let n = RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT;

        // Uninterrupted silence -> escalates exactly at the threshold.
        let mut streak = 0;
        let mut fired_at = None;
        for attempt in 1..=(n + 2) {
            streak = next_timeout_streak(streak, true);
            if should_escalate(streak, true) && fired_at.is_none() {
                fired_at = Some(attempt);
            }
        }
        assert_eq!(fired_at, Some(n), "should exit on the Nth consecutive miss");

        // Same number of timeouts, one answer partway through -> never exits.
        let mut streak = 0;
        for timed_out in [true, true, false, true, true, true] {
            streak = next_timeout_streak(streak, timed_out);
            if timed_out && should_escalate(streak, true) {
                // Only legitimate once the post-reset run reaches the threshold.
                assert!(streak >= n, "escalated on a broken streak: {streak}");
            }
        }
        // Two timeouts, an answer, then three: the trailing run is what counts.
        assert_eq!(streak, 3);
    }

    /// A middle whose tail is an older build that can't mask times out on
    /// every masked step, while plain traffic flows. Those timeouts must not
    /// tear the middle down (the head can't re-dial it); a plain step's
    /// silence still counts.
    #[tokio::test]
    async fn masked_timeouts_never_escalate_a_middle() {
        let (client, _server) = loopback().await;
        let down = Arc::new(tokio::sync::Mutex::new(client));
        let budget = std::time::Duration::from_millis(50);
        let n = RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT;
        let mut link = MaskLink::default();

        let mut streak = 0;
        for _ in 0..n + 2 {
            let reply = wait_token_reply(
                &down,
                1,
                budget,
                true,
                &OwedAcks::default(),
                &mut streak,
                &mut link,
            )
            .await;
            assert!(
                matches!(reply, Err(TokenWaitFailure::TimedOut(_))),
                "{reply:?}"
            );
            assert!(
                !should_escalate(streak, true),
                "masked timeouts escalated at {streak}"
            );
        }

        // Masked steps between plain timeouts neither count nor reset the streak.
        let mut streak = 0;
        for _ in 0..n {
            let _ = wait_token_reply(
                &down,
                1,
                budget,
                true,
                &OwedAcks::default(),
                &mut streak,
                &mut link,
            )
            .await;
            let reply = wait_token_reply(
                &down,
                1,
                budget,
                false,
                &OwedAcks::default(),
                &mut streak,
                &mut link,
            )
            .await;
            assert!(
                matches!(reply, Err(TokenWaitFailure::TimedOut(_))),
                "{reply:?}"
            );
        }
        assert!(
            should_escalate(streak, true),
            "plain timeouts still escalate"
        );
    }

    /// Any answer to a masked step proves the downstream is alive, so it
    /// resets the escalation streak like a plain reply: N-1 plain timeouts
    /// followed by an acknowledged token, an acknowledged NACK or an
    /// unacknowledged reply leave the streak at 0. Only a masked step's
    /// timeout leaves it where it was.
    #[tokio::test]
    async fn a_masked_reply_resets_the_streak_and_a_masked_timeout_keeps_it() {
        let (client, mut server) = loopback().await;
        let down = Arc::new(tokio::sync::Mutex::new(client));
        let budget = std::time::Duration::from_millis(50);
        let n = RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT;
        let mut link = MaskLink::default();
        let mut seq = 0;

        let replies = [
            (encode_token_reply(3, 0, true), "an acknowledged token"),
            (
                encode_token_reply(NACK_TOKEN, 0, true),
                "an acknowledged NACK",
            ),
            (encode_token_reply(3, 0, false), "an unacknowledged token"),
        ];
        for (template, what) in replies {
            let mut streak = 0;
            for _ in 0..n - 1 {
                seq += 1;
                let reply = wait_token_reply(
                    &down,
                    seq,
                    budget,
                    false,
                    &OwedAcks::default(),
                    &mut streak,
                    &mut link,
                )
                .await;
                assert!(
                    matches!(reply, Err(TokenWaitFailure::TimedOut(_))),
                    "{reply:?}"
                );
            }
            assert_eq!(streak, n - 1);
            seq += 1;
            let (token, _, acked) = decode_token_reply(&template).unwrap();
            server
                .send(&encode_token_reply(token, seq, acked))
                .await
                .unwrap();
            let reply = wait_token_reply(
                &down,
                seq,
                budget,
                true,
                &OwedAcks::default(),
                &mut streak,
                &mut link,
            )
            .await;
            assert!(
                !matches!(reply, Err(TokenWaitFailure::TimedOut(_))),
                "{what}: {reply:?}"
            );
            assert_eq!(streak, 0, "{what} resets the streak");
        }

        let mut streak = 0;
        for _ in 0..n - 1 {
            seq += 1;
            let _ = wait_token_reply(
                &down,
                seq,
                budget,
                false,
                &OwedAcks::default(),
                &mut streak,
                &mut link,
            )
            .await;
        }
        seq += 1;
        let reply = wait_token_reply(
            &down,
            seq,
            budget,
            true,
            &OwedAcks::default(),
            &mut streak,
            &mut link,
        )
        .await;
        assert!(
            matches!(reply, Err(TokenWaitFailure::TimedOut(_))),
            "{reply:?}"
        );
        assert_eq!(streak, n - 1, "a masked timeout neither counts nor resets");
    }

    /// The escalation error must be classifiable by TYPE. `Io(TimedOut)` is
    /// what makes the relay loop exit for a supervisor rebuild; a `Backend`
    /// string that merely happens to contain a fatal substring would be one
    /// rewording away from silently ceasing to escalate.
    #[test]
    fn relay_escalation_error_is_structurally_connection_fatal() {
        let e = EngineError::Io(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            "downstream stage stopped answering (3 consecutive token-wait timeouts)",
        ));
        assert!(e.is_connection_fatal());
        // And a NACK, which shares the "downstream failed" wording space, does
        // NOT escalate however it is phrased.
        assert!(!EngineError::BatchAborted(
            "downstream stage failed its step and NACKed this generation".into()
        )
        .is_connection_fatal());
    }

    /// The sentinel must be unreachable as a real token: sampling returns a
    /// vocab INDEX from `argmax_last_row`, which starts at `0usize`.
    #[test]
    fn nack_sentinel_can_never_be_a_sampled_token() {
        assert!(NACK_TOKEN < 0);
        let logits = [0.1f32, 0.9, 0.3];
        assert!(argmax_last_row(&logits, 3) >= 0);
        // And it survives the wire as itself.
        assert_eq!(
            decode_token_with_seq(&encode_token_with_seq(NACK_TOKEN, 7)).unwrap(),
            (NACK_TOKEN, 7)
        );
    }

    #[test]
    fn token_frame_rejects_foreign_8_byte_frames() {
        // A packed stage's single-row reply: I64 [1,1,1], 8 bytes.
        let packed_reply = encode_wire_tokens(&[7]);
        assert_eq!(packed_reply.data.len(), 8, "the collision needs 8 bytes");
        let err = decode_token_with_seq(&packed_reply)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("packed stage is wired to a non-packed"),
            "{err}"
        );

        // A pre-seq peer's legacy token: I32 [1,1,1], 4 bytes.
        let legacy = WireTensor::new(WireDType::I32, [1, 1, 1], 42i32.to_le_bytes().to_vec());
        let err = decode_token_with_seq(&legacy).unwrap_err().to_string();
        assert!(err.contains("predating the seq-tagged token wire"), "{err}");

        // A non-packed lead frame that desynced into the token slot.
        assert!(decode_token_with_seq(&encode_wire_lead(3, None)).is_err());

        // The real thing still decodes.
        assert_eq!(
            decode_token_with_seq(&encode_token_with_seq(42, 9)).unwrap(),
            (42, 9)
        );
    }

    #[test]
    fn lead_frame_roundtrips_on_both_paths() {
        // Stateful: one lane, seq only.
        let f = encode_wire_lead(12345, None);
        assert_eq!(f.dtype, WireDType::I64);
        assert_eq!(f.shape, [1, 1, 1]);
        assert_eq!(decode_wire_lead(&f, false).unwrap(), (12345, None));
        // Static: two lanes, seq THEN position (lane order, not just presence).
        let f = encode_wire_lead(7, Some(11));
        assert_eq!(f.shape, [1, 1, 2]);
        assert_eq!(&f.data[0..8], &7i64.to_le_bytes());
        assert_eq!(&f.data[8..16], &11i64.to_le_bytes());
        assert_eq!(decode_wire_lead(&f, true).unwrap(), (7, Some(11)));
    }

    /// The lead frame's SHAPE is what separates the stateful and static wires.
    /// A stage must reject a lead that doesn't match its own staticness — this
    /// is the check that turns a pre-seq peer, or a mismatched pipeline, into a
    /// hard error instead of a silent mis-bind. Before the position moved into
    /// this frame, a standalone seq frame and a standalone position frame were
    /// byte-identical (I64 `[1,1,1]`, 8 bytes) and nothing could tell them apart.
    #[test]
    fn lead_frame_shape_mismatch_is_rejected_both_ways() {
        // A static peer's lead read by a stateful stage.
        let err = decode_wire_lead(&encode_wire_lead(1, Some(2)), false).unwrap_err();
        assert!(err.to_string().contains("[1,1,1]"), "{err}");
        // A stateful peer's lead — and equally a PRE-SEQ static peer's bare
        // position frame, which has exactly this shape — read by a static stage.
        let err = decode_wire_lead(&encode_wire_lead(1, None), true).unwrap_err();
        assert!(err.to_string().contains("[1,1,2]"), "{err}");
        assert!(err.to_string().contains("predates"), "{err}");
        // Wrong dtype (an F16 hidden where the lead belongs).
        let hid = WireTensor::new(WireDType::F16, [1, 1, 1], vec![0, 0]);
        assert!(decode_wire_lead(&hid, false).is_err());
        // A negative position would wrap the ring math.
        let mut bad = encode_wire_lead(1, Some(0));
        bad.data[8..16].copy_from_slice(&(-3i64).to_le_bytes());
        let err = decode_wire_lead(&bad, true).unwrap_err();
        assert!(err.to_string().contains("negative wire position"), "{err}");
    }

    #[tokio::test]
    async fn hidden_to_token_roundtrip_preserves_seq() {
        // HEAD sends [lead][hidden] downstream; TAIL recvs them, echoes the
        // seq on the token; HEAD reads it back and matches on the same seq.
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));

        let stamped = 7u32;
        let hid = WireTensor::new(WireDType::F16, [1, 1, 2], vec![1, 2, 3, 4]);
        send_hidden_frames(&downstream, stamped, None, None, hid.clone())
            .await
            .unwrap();

        let (lead, hid_t) = recv_hidden_frames(&upstream, false).await.unwrap();
        let hid_t = hid_t.expect("an activation lead is always followed by its hidden");
        let (inbound, pos) = decode_wire_lead(&lead, false).unwrap();
        assert!(pos.is_none());
        assert_eq!(inbound, stamped, "seq must survive the hidden hop");
        assert_eq!(hid_t.dtype, WireDType::F16);
        assert_eq!(hid_t.data, hid.data);

        // TAIL echoes the inbound seq on its token.
        upstream
            .lock()
            .await
            .send(&encode_token_with_seq(55, inbound))
            .await
            .unwrap();
        let tok = recv_token_seq_checked(&downstream, stamped, false, &OwedAcks::default())
            .await
            .unwrap();
        assert_eq!(tok, 55);
    }

    /// A bare I8 KV control frame arrives BETWEEN turns and stands alone. It must
    /// come back with no hidden (nothing to wait for — waiting would wedge the
    /// stage for the frame-idle ceiling), and the activation sent after it must
    /// still read back intact: the peek must not consume a frame it did not own.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn bare_control_frame_yields_no_hidden_and_does_not_desync_the_next_activation() {
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));

        let ctrl = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_CAPTURE]);
        downstream.lock().await.send(&ctrl).await.unwrap();

        let (frame, hidden) = recv_hidden_frames(&upstream, false).await.unwrap();
        assert_eq!(frame.dtype, WireDType::I8, "control frame comes back as-is");
        assert!(
            hidden.is_none(),
            "a control frame promises no hidden — waiting for one would wedge the stage"
        );

        // The very next activation must be unaffected.
        let hid = WireTensor::new(WireDType::F16, [1, 1, 2], vec![4, 3, 2, 1]);
        send_hidden_frames(&downstream, 9, None, None, hid.clone())
            .await
            .unwrap();
        let (lead, hid_t) = recv_hidden_frames(&upstream, false).await.unwrap();
        let hid_t = hid_t.expect("an activation lead is always followed by its hidden");
        assert_eq!(decode_wire_lead(&lead, false).unwrap(), (9, None));
        assert_eq!(
            hid_t.data, hid.data,
            "stream stayed aligned across the control frame"
        );
    }

    #[tokio::test]
    async fn static_shard_wire_is_lead_then_hidden() {
        // Static path: lead carries [seq, position], hidden follows. Distinct
        // values catch a lane swap or a frame transposition.
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));

        let hid = WireTensor::new(WireDType::F16, [1, 1, 2], vec![9, 8, 7, 6]);
        send_hidden_frames(&downstream, 3, Some(11), None, hid.clone())
            .await
            .unwrap();

        let (lead, hid_t) = recv_hidden_frames(&upstream, true).await.unwrap();
        let hid_t = hid_t.expect("an activation lead is always followed by its hidden");
        assert_eq!(
            decode_wire_lead(&lead, true).unwrap(),
            (3, Some(11)),
            "lead carries seq then position"
        );
        assert_eq!(hid_t.data, hid.data, "hidden is the second frame");
    }

    /// The seq is carried as an i64 lane on the lead wire and an i32 lane on
    /// the token wire, so the extreme value has to survive both casts and still
    /// compare equal in the stale check. (This covers the ENCODING, not the
    /// `wrapping_add` at the stamp site — that lives on the engine struct and
    /// is not reachable without a compiled IR.)
    #[tokio::test]
    async fn seq_at_u32_max_survives_both_wires() {
        // A seq at u32::MAX must survive the i32 round-trip on both wires and
        // still match in the stale check (u32::MAX as i32 == -1, back to MAX).
        assert_eq!(
            decode_wire_lead(&encode_wire_lead(u32::MAX, None), false).unwrap(),
            (u32::MAX, None)
        );
        let (client, mut server) = loopback().await;
        server
            .send(&encode_token_with_seq(8, u32::MAX))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let tok = recv_token_seq_checked(&downstream, u32::MAX, false, &OwedAcks::default())
            .await
            .unwrap();
        assert_eq!(tok, 8);
    }

    // -------- warm-or-cold choice for a carried RESTORE --------

    #[cfg(feature = "kv_coord")]
    #[test]
    fn warm_choice_compares_transfer_against_cold_reprefill() {
        // Measured over a slow relayed link: a 97,061,017-byte slice at ~2.8 MB/s (~34.7 s) against
        // ~3.7 ms/token x 1,481 tokens (~5.5 s) of cold prefill: cold.
        let est = choose_warm_or_cold(97_061_017, Some(2.8e6), Some(3.7), 1_481);
        assert_eq!(est.choice, WarmChoice::Cold);
        assert_eq!(est.transfer_est_ms, 34_665);
        assert_eq!(est.cold_est_ms, 5_480);
        // The same slice on a fast LAN (~100 MB/s, ~0.97 s): warm.
        let est = choose_warm_or_cold(97_061_017, Some(100e6), Some(3.7), 1_481);
        assert_eq!(est.choice, WarmChoice::Warm);
        // Equal estimates keep warm (cold only when the transfer is strictly slower).
        let est = choose_warm_or_cold(1_000_000, Some(1e6), Some(1.0), 1_000);
        assert_eq!((est.transfer_est_ms, est.cold_est_ms), (1_000, 1_000));
        assert_eq!(est.choice, WarmChoice::Warm);
        // Either measurement missing: warm as before, with the missing estimate reported as 0.
        let est = choose_warm_or_cold(97_061_017, None, Some(3.7), 1_481);
        assert_eq!(est.choice, WarmChoice::WarmUnmeasured);
        assert_eq!((est.transfer_est_ms, est.cold_est_ms), (0, 5_480));
        let est = choose_warm_or_cold(97_061_017, Some(2.8e6), None, 1_481);
        assert_eq!(est.choice, WarmChoice::WarmUnmeasured);
        assert_eq!(est.cold_est_ms, 0);
        assert_eq!(
            choose_warm_or_cold(1, None, None, 1).choice,
            WarmChoice::WarmUnmeasured
        );
        assert_eq!(WarmChoice::Warm.as_str(), "warm");
        assert_eq!(WarmChoice::Cold.as_str(), "cold");
        assert_eq!(WarmChoice::WarmUnmeasured.as_str(), "warm_unmeasured");
    }

    #[cfg(feature = "kv_coord")]
    #[test]
    fn ewma_first_sample_sets_then_blends_by_half() {
        let mut e = Ewma::default();
        assert_eq!(e.value(), None);
        e.update(100.0);
        assert_eq!(e.value(), Some(100.0));
        e.update(200.0);
        assert_eq!(e.value(), Some(150.0));
        e.update(50.0);
        assert_eq!(e.value(), Some(100.0));
        // Bad samples are ignored.
        e.update(0.0);
        e.update(-5.0);
        e.update(f64::NAN);
        e.update(f64::INFINITY);
        assert_eq!(e.value(), Some(100.0));
    }

    #[cfg(feature = "kv_coord")]
    #[test]
    fn link_rate_sample_ignores_small_frames() {
        let one_s = Duration::from_secs(1);
        assert_eq!(link_rate_sample(LINK_RATE_MIN_FRAME_BYTES - 1, one_s), None);
        assert_eq!(link_rate_sample(0, one_s), None);
        assert_eq!(
            link_rate_sample(LINK_RATE_MIN_FRAME_BYTES, Duration::ZERO),
            None
        );
        assert_eq!(
            link_rate_sample(97_061_017, Duration::from_millis(34_800)).map(f64::round),
            Some(2_789_110.0)
        );
    }

    #[cfg(feature = "kv_coord")]
    #[test]
    fn cold_cost_sample_ignores_warm_turns_short_prompts_and_owed_acks() {
        let prefill = Duration::from_millis(5_480);
        assert_eq!(
            cold_cost_sample(0, 1_481, prefill, false),
            Some(5_480.0 / 1_481.0)
        );
        assert_eq!(
            cold_cost_sample(1, 1_481, prefill, false),
            None,
            "warm turn"
        );
        assert_eq!(
            cold_cost_sample(0, COLD_COST_MIN_PROMPT_TOKENS - 1, prefill, false),
            None,
            "short prompt"
        );
        assert!(cold_cost_sample(0, COLD_COST_MIN_PROMPT_TOKENS, prefill, false).is_some());
        assert_eq!(
            cold_cost_sample(0, 1_481, prefill, true),
            None,
            "a turn that started with a control ack owed"
        );
    }

    /// The link-rate reading expires after `LINK_RATE_MAX_AGE`; a sample after that starts anew.
    #[cfg(feature = "kv_coord")]
    #[test]
    fn link_reading_expires_after_max_age() {
        let t0 = std::time::Instant::now();
        let mut r = LinkReading::default();
        assert_eq!(r.fresh(t0), None);
        r.record(1e6, t0);
        assert_eq!(r.fresh(t0), Some(1e6));
        assert_eq!(
            r.fresh(t0 + LINK_RATE_MAX_AGE),
            Some(1e6),
            "fresh at the limit"
        );
        let stale = t0 + LINK_RATE_MAX_AGE + Duration::from_secs(1);
        assert_eq!(r.fresh(stale), None, "stale past the limit");
        // A bad sample neither refreshes nor changes it.
        r.record(0.0, t0 + Duration::from_secs(1));
        assert_eq!(r.fresh(stale), None);
        // A sample after expiry starts a new average, not a blend with the stale one.
        r.record(8e6, stale);
        assert_eq!(r.fresh(stale), Some(8e6));
        // A sample within the age blends.
        r.record(4e6, stale + Duration::from_secs(1));
        assert_eq!(r.fresh(stale + Duration::from_secs(1)), Some(6e6));
    }

    /// The cold estimate is used only for a prefix within [half, double] the sample's prompt length.
    #[cfg(feature = "kv_coord")]
    #[test]
    fn cold_cost_applies_only_to_a_comparable_prefix() {
        let mut c = ColdCost::default();
        assert_eq!(c.for_prefix(1_000), None);
        c.record(3.7, 1_000);
        assert_eq!(c.for_prefix(1_000), Some(3.7));
        assert_eq!(c.for_prefix(500), Some(3.7), "sample at double the prefix");
        assert_eq!(c.for_prefix(2_000), Some(3.7), "sample at half the prefix");
        assert_eq!(
            c.for_prefix(499),
            None,
            "sample more than double the prefix"
        );
        assert_eq!(
            c.for_prefix(2_001),
            None,
            "sample less than half the prefix"
        );
        // The averaged length is the reference: (1,000 + 4,000) / 2 = 2,500, cost 4.35.
        c.record(5.0, 4_000);
        assert_eq!(c.for_prefix(1_249), None, "2,500 > 2 x 1,249");
        assert!((c.for_prefix(1_250).unwrap() - 4.35).abs() < 1e-9);
        assert!(c.for_prefix(5_000).is_some(), "2 x 2,500 >= 5,000");
        assert_eq!(c.for_prefix(5_001), None);
    }

    /// One short cold turn does not switch the estimate off for long prefixes; a run of them does.
    #[cfg(feature = "kv_coord")]
    #[test]
    fn one_short_cold_turn_keeps_the_estimate_for_long_prefixes() {
        let mut c = ColdCost::default();
        c.record(3.7, 1_480);
        // One 70-token turn: length 1,480 + 0.5 x (70 - 1,480) = 775; 2 x 775 = 1,550 >= 1,481.
        c.record(3.7, 70);
        assert_eq!(c.for_prefix(1_481), Some(3.7));
        // A second: 775 + 0.5 x (70 - 775) = 422.5; 2 x 422.5 = 845 < 1,481.
        c.record(3.7, 70);
        assert_eq!(c.for_prefix(1_481), None);
        // A zero length is never recorded.
        let mut z = ColdCost::default();
        z.record(3.7, 0);
        assert_eq!(z, ColdCost::default());
    }

    /// A cache with one downstream slice of `bytes` stashed for `epoch` (rank 1).
    #[cfg(feature = "kv_coord")]
    fn cache_with_slice(epoch: u64, bytes: usize) -> crate::kv_coordination::OvKvCache {
        let mut kv = crate::kv_coordination::OvKvCache::default();
        kv.stash_downstream(epoch, HEAD_DOWN_RANK, vec![0u8; bytes]);
        kv
    }

    /// The head's per-turn step: a cold choice drops the stash; warm, warm_unmeasured and
    /// warm_plane leave it; no carried slice decides nothing.
    #[cfg(feature = "kv_coord")]
    #[test]
    fn decide_carried_restore_drops_the_slice_only_on_a_cold_choice() {
        let now = std::time::Instant::now();
        let mut slow = LinkReading::default();
        slow.record(2.8e6, now);
        let mut fast = LinkReading::default();
        fast.record(100e6, now);
        let mut cold = ColdCost::default();
        cold.record(3.7, 1_481);
        let bytes = 8 << 20; // 8 MiB

        // Cold: 8 MiB at 2.8 MB/s (~3.0 s) vs 3.7 ms x 750 tokens (~2.8 s).
        let mut kv = cache_with_slice(7, bytes);
        let est = decide_carried_restore(&mut kv, 7, 750, false, &slow, &cold, now).unwrap();
        assert_eq!(est.choice, WarmChoice::Cold);
        assert_eq!(kv.downstream_len(), 0, "a cold choice drops the slice");

        // Warm: the same slice on a fast link (~84 ms).
        let mut kv = cache_with_slice(7, bytes);
        let est = decide_carried_restore(&mut kv, 7, 750, false, &fast, &cold, now).unwrap();
        assert_eq!(est.choice, WarmChoice::Warm);
        assert_eq!(kv.peek_downstream_len(7, HEAD_DOWN_RANK), Some(bytes));

        // Unmeasured link.
        let mut kv = cache_with_slice(7, bytes);
        let est =
            decide_carried_restore(&mut kv, 7, 750, false, &LinkReading::default(), &cold, now)
                .unwrap();
        assert_eq!(est.choice, WarmChoice::WarmUnmeasured);
        assert_eq!(kv.downstream_len(), 1);

        // Expired link reading: unmeasured, so warm and the move re-measures.
        let later = now + LINK_RATE_MAX_AGE + Duration::from_secs(1);
        let mut kv = cache_with_slice(7, bytes);
        let est = decide_carried_restore(&mut kv, 7, 750, false, &slow, &cold, later).unwrap();
        assert_eq!(est.choice, WarmChoice::WarmUnmeasured);
        assert_eq!(est.transfer_est_ms, 0);
        assert_eq!(kv.downstream_len(), 1);

        // Cold sample from a prompt outside [prefix/2, 2 x prefix]: unmeasured.
        let mut kv = cache_with_slice(7, bytes);
        let est = decide_carried_restore(&mut kv, 7, 100, false, &slow, &cold, now).unwrap();
        assert_eq!(est.choice, WarmChoice::WarmUnmeasured);
        assert_eq!(est.cold_est_ms, 0);
        assert_eq!(kv.downstream_len(), 1);

        // Plane mode: no choice, nothing dropped, even where chain mode would go cold.
        let mut kv = cache_with_slice(7, bytes);
        let est = decide_carried_restore(&mut kv, 7, 750, true, &slow, &cold, now).unwrap();
        assert_eq!(est.choice, WarmChoice::WarmPlane);
        assert_eq!(est.choice.as_str(), "warm_plane");
        assert_eq!(kv.downstream_len(), 1);

        // No carried slice (same-chain bare RESTORE): nothing decided, nothing touched.
        let mut kv = cache_with_slice(8, bytes);
        kv.stash_downstream(9, HEAD_DOWN_RANK, vec![0u8; bytes]);
        assert_eq!(
            decide_carried_restore(&mut kv, 7, 750, false, &slow, &cold, now),
            None
        );
        assert_eq!(kv.downstream_len(), 2);
    }

    /// A RESTORE frame carrying `blob_bytes` past the opcode and epoch.
    #[cfg(feature = "kv_coord")]
    fn carried_restore_frame(epoch: u64, blob_bytes: usize) -> WireTensor {
        let mut data = vec![OPCODE_RESTORE];
        data.extend_from_slice(&epoch.to_le_bytes());
        data.resize(data.len() + blob_bytes, 0xAB);
        WireTensor::new(WireDType::I8, [1, 1, data.len() as u32], data)
    }

    /// The head's link-rate seam: a completed carried RESTORE round records a rate, a small
    /// (bare) RESTORE does not, and a timed-out ack wait records bytes / elapsed.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_carried_restore_round_records_the_link_rate() {
        let (client, mut tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let rate = LinkRate::default();
        let (hold, held) = tokio::sync::oneshot::channel::<()>();
        let tail = tokio::spawn(async move {
            // 1: a bare RESTORE, acked; 2: a carried one, acked; 3: a carried one never acked.
            for _ in 0..2 {
                let (f, _) = tail.recv().await.unwrap();
                assert_eq!(f.data.first(), Some(&OPCODE_RESTORE));
                let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
                tail.send(&ack).await.unwrap();
            }
            let (f, _) = tail.recv().await.unwrap();
            assert_eq!(f.data.first(), Some(&OPCODE_RESTORE));
            let _ = held.await;
        });
        let budget = Duration::from_secs(5);

        let ok = timed_restore_exchange(
            &downstream,
            &restore_frame(7),
            budget,
            budget,
            &owed,
            &rate,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert!(ok);
        assert_eq!(
            lock_link_rate(&rate),
            None,
            "a bare RESTORE records nothing"
        );

        let frame = carried_restore_frame(7, LINK_RATE_MIN_FRAME_BYTES);
        let ok = timed_restore_exchange(
            &downstream,
            &frame,
            budget,
            budget,
            &owed,
            &rate,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert!(ok);
        assert!(lock_link_rate(&rate).expect("a carried RESTORE records a rate") > 0.0);

        // Timed out: the sample is bytes / elapsed, where budget <= elapsed <= the call's time.
        // The tiny recv_timeout caps the budget at 50 ms.
        let timeout_rate = LinkRate::default();
        let short = Duration::from_millis(50);
        let t0 = std::time::Instant::now();
        let err = timed_restore_exchange(
            &downstream,
            &frame,
            short,
            short / 10,
            &owed,
            &timeout_rate,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap_err();
        let outer = t0.elapsed();
        assert!(err.to_string().contains("RESTORE ack timed out"), "{err}");
        assert!(
            outer < RESTORE_ACK_TIMEOUT,
            "the wait ignored the 50 ms budget: {outer:?}"
        );
        let got = lock_link_rate(&timeout_rate).expect("a timed-out carried RESTORE records");
        let bytes = frame.data.len() as f64;
        let (lo, hi) = (bytes / outer.as_secs_f64(), bytes / short.as_secs_f64());
        assert!(
            got >= lo * 0.999 && got <= hi * 1.001,
            "sample {got} not bytes / elapsed in [{lo}, {hi}]"
        );
        let _ = hold.send(());
        tail.await.unwrap();
    }

    /// The ack wait grows with the frame: the ack of a 4 MiB frame comes long after the floor, but
    /// within the +1 s per MiB, so the exchange must still read the verdict.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_carried_restore_waits_longer_than_the_floor_for_its_ack() {
        let (client, mut tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let rate = LinkRate::default();
        let floor = Duration::from_millis(50);
        let tail = tokio::spawn(async move {
            let (restore, _) = tail.recv().await.unwrap();
            assert_eq!(restore.data.first(), Some(&OPCODE_RESTORE));
            tokio::time::sleep(floor * 10).await;
            let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
            tail.send(&ack).await.unwrap();
        });

        let frame = carried_restore_frame(7, 4 << 20);
        let base = Duration::from_secs(60);
        let ok = timed_restore_exchange(
            &downstream,
            &frame,
            floor,
            base,
            &owed,
            &rate,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert!(ok);
        assert!(owed_now(&owed).is_empty());
        tail.await.unwrap();
    }

    /// A slow link: the send alone takes longer than the budget, and the ack comes shortly after the
    /// send. The ack wait must still get its floor and read the verdict.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_restore_send_longer_than_the_budget_still_gets_its_ack() {
        let (client, mut tail) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        let budget = Duration::from_millis(100);
        let tail = tokio::spawn(async move {
            // The frame does not fit in the socket buffers, so the send blocks until this read.
            tokio::time::sleep(budget * 3).await;
            let (restore, _) = tail.recv().await.unwrap();
            assert_eq!(restore.data.first(), Some(&OPCODE_RESTORE));
            tokio::time::sleep(budget).await;
            let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
            tail.send(&ack).await.unwrap();
        });

        let frame = carried_restore_frame(7, 32 << 20);
        let floor = Duration::from_secs(5);
        let ok = restore_exchange(
            &downstream,
            &frame,
            budget,
            floor,
            &owed,
            &mut AckWaitSeen::default(),
        )
        .await
        .unwrap();
        assert!(ok);
        assert!(owed_now(&owed).is_empty());
        tail.await.unwrap();
    }

    #[cfg(feature = "kv_coord")]
    fn lock_link_rate(rate: &LinkRate) -> Option<f64> {
        rate.lock().unwrap().fresh(std::time::Instant::now())
    }

    // ---- injected streams: connect_streams (#76) ----

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_head_stores_injected_downstream() {
        // rank 0 of 2 is the head: downstream only, no upstream.
        let mut b = OvRuntimeBuilder::new("/non/existent", 0, 2, "CPU");
        let (down, _peer) = tokio::io::duplex(64);
        b.connect_streams(cascadia_engine::StreamLinks::pipeline(
            None,
            Some(Box::new(down)),
        ))
        .await
        .expect("head accepts a downstream-only shape");
        assert!(b.upstream.clone().is_none(), "head has no upstream");
        let h = b.downstream.clone().expect("downstream stored");
        assert!(
            h.lock().await.is_injected(),
            "stored handle must be injected"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_middle_stores_both_injected() {
        // rank 1 of 3 is a middle stage: both sides required.
        let mut b = OvRuntimeBuilder::new("/non/existent", 1, 3, "CPU");
        let (up, _pu) = tokio::io::duplex(64);
        let (down, _pd) = tokio::io::duplex(64);
        b.connect_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up)),
            Some(Box::new(down)),
        ))
        .await
        .expect("middle accepts both sides");
        assert!(b.upstream.clone().unwrap().lock().await.is_injected());
        assert!(b.downstream.clone().unwrap().lock().await.is_injected());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_standalone_accepts_none_none() {
        // rank 0 of 1 is standalone: neither side.
        let mut b = OvRuntimeBuilder::new("/non/existent", 0, 1, "CPU");
        b.connect_streams(cascadia_engine::StreamLinks::default())
            .await
            .expect("standalone accepts an empty StreamLinks");
        assert!(b.upstream.clone().is_none() && b.downstream.clone().is_none());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_rejects_shape_mismatch_and_stores_nothing() {
        // Head (rank 0 of 2) has no upstream: an upstream stream is a shape error,
        // and the check runs before anything is stored.
        let mut b = OvRuntimeBuilder::new("/non/existent", 0, 2, "CPU");
        let (up, _pu) = tokio::io::duplex(64);
        let (down, _pd) = tokio::io::duplex(64);
        let err = b
            .connect_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(up)),
                Some(Box::new(down)),
            ))
            .await
            .unwrap_err();
        assert!(matches!(err, EngineError::PeerRejected(_)), "got {err:?}");
        assert!(
            b.upstream.clone().is_none() && b.downstream.clone().is_none(),
            "a rejected shape stores nothing"
        );

        // Tail (rank 1 of 2) has no downstream: a downstream stream is a shape error.
        let mut b = OvRuntimeBuilder::new("/non/existent", 1, 2, "CPU");
        let (down, _pd) = tokio::io::duplex(64);
        assert!(matches!(
            b.connect_streams(cascadia_engine::StreamLinks::pipeline(
                None,
                Some(Box::new(down))
            ))
            .await,
            Err(EngineError::PeerRejected(_))
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_rejects_ep_links() {
        // ov-runtime is pipeline-only. An EP link alongside the correct pipeline
        // shape is still a role error: exact-match `check_connect_streams` against
        // a pipeline `LinkShape` (ep_driver=false, ep_workers=0) rejects it, and
        // nothing is stored.
        let mut b = OvRuntimeBuilder::new("/non/existent", 0, 2, "CPU"); // head: downstream only
        let (down, _pd) = tokio::io::duplex(64);
        let (ep, _pe) = tokio::io::duplex(64);
        let err = b
            .connect_streams({
                let mut l = cascadia_engine::StreamLinks::pipeline(None, Some(Box::new(down)));
                l.ep_driver = Some(Box::new(ep));
                l
            })
            .await
            .unwrap_err();
        assert!(matches!(err, EngineError::PeerRejected(_)), "got {err:?}");
        assert!(b.upstream.clone().is_none() && b.downstream.clone().is_none());
    }

    // ---- injected streams: reattach (#76) ----

    /// A throwaway injected `ByteStream` for the pure `validate_reattach` tests. They
    /// only read `StreamLinks` shape (`is_some`/`is_none`), never drive I/O, so a
    /// duplex half whose far end is dropped is enough. `tokio::io::duplex` only
    /// allocates a buffer — no runtime needed — so these stay plain `#[test]`.
    fn dummy_stream() -> cascadia_engine::ByteStream {
        let (a, _b) = tokio::io::duplex(64);
        Box::new(a)
    }

    #[test]
    fn wire_dead_latch_clear_resets_cause() {
        let mut latch = WireDeadLatch::default();
        assert!(latch.cause().is_none());
        // `NotConnected` is connection-fatal, so it arms the latch.
        assert!(
            latch.observe(&EngineError::NotConnected),
            "fatal cause must latch"
        );
        assert!(latch.cause().is_some());
        // Re-attach disarms it.
        latch.clear();
        assert!(latch.cause().is_none(), "clear() must drop the cause");
        // A fresh wire can die again and re-arm.
        assert!(latch.observe(&EngineError::NotConnected));
        assert!(latch.cause().is_some());
    }

    #[test]
    fn validate_reattach_stateful_stage_must_replace_a_live_downstream() {
        // Middle stateful stage (has upstream + downstream). Keeping the
        // downstream is rejected so the reset cascades to the next stage;
        // replacing it is fine.
        let stage = cascadia_engine::LinkShape::pipeline(true, true);
        assert!(matches!(
            validate_reattach(
                true,
                stage,
                &cascadia_engine::StreamLinks::pipeline(Some(dummy_stream()), None)
            ),
            Err(EngineError::PeerRejected(_))
        ));
        // replace downstream only: rejected by the generic relay rule (a stage
        // with an upstream must replace it), so a stateful middle stage must
        // replace both links
        assert!(matches!(
            validate_reattach(
                true,
                stage,
                &cascadia_engine::StreamLinks::pipeline(None, Some(dummy_stream()))
            ),
            Err(EngineError::PeerRejected(_))
        ));
        // replace both
        assert!(validate_reattach(
            true,
            stage,
            &cascadia_engine::StreamLinks::pipeline(Some(dummy_stream()), Some(dummy_stream()))
        )
        .is_ok());
    }

    #[test]
    fn validate_reattach_static_stage_may_keep_its_downstream() {
        // Static stage (static_kv Some -> stateful=false): keeping the downstream
        // is allowed; it re-synchronises at wire position 0. Args are
        // (stateful, stage: LinkShape, links: &StreamLinks); a `None` link = keep.
        let stage = cascadia_engine::LinkShape::pipeline(true, true);
        // replace up, KEEP down
        assert!(validate_reattach(
            false,
            stage,
            &cascadia_engine::StreamLinks::pipeline(Some(dummy_stream()), None)
        )
        .is_ok());
        // KEEP up, replace down: rejected by the generic relay rule, stateful
        // or not
        assert!(matches!(
            validate_reattach(
                false,
                stage,
                &cascadia_engine::StreamLinks::pipeline(None, Some(dummy_stream()))
            ),
            Err(EngineError::PeerRejected(_))
        ));
        // a static head (no upstream) replaces its downstream
        assert!(validate_reattach(
            false,
            cascadia_engine::LinkShape::pipeline(false, true),
            &cascadia_engine::StreamLinks::pipeline(None, Some(dummy_stream()))
        )
        .is_ok());
    }

    #[test]
    fn validate_reattach_rejects_role_and_empty_shapes() {
        // A head (no upstream) rejects an upstream stream (role error).
        assert!(matches!(
            validate_reattach(
                true,
                cascadia_engine::LinkShape::pipeline(false, true),
                &cascadia_engine::StreamLinks::pipeline(Some(dummy_stream()), None)
            ),
            Err(EngineError::PeerRejected(_))
        ));
        // Nothing to replace is rejected.
        assert!(matches!(
            validate_reattach(
                false,
                cascadia_engine::LinkShape::pipeline(true, true),
                &cascadia_engine::StreamLinks::default()
            ),
            Err(EngineError::PeerRejected(_))
        ));
        // A head (static) replacing its only side (downstream) is fine.
        assert!(validate_reattach(
            false,
            cascadia_engine::LinkShape::pipeline(false, true),
            &cascadia_engine::StreamLinks::pipeline(None, Some(dummy_stream()))
        )
        .is_ok());
    }

    #[test]
    fn validate_reattach_rejects_ep_links_on_a_pipeline_stage() {
        // ov-runtime is pipeline-only; an EP link is a role error even alongside a
        // valid downstream replacement. `check_reattach_streams` (called inside
        // validate_reattach) rejects it because the stage LinkShape carries
        // ep_driver=false, ep_workers=0.
        let stage = cascadia_engine::LinkShape::pipeline(false, true); // head
        let links = {
            let mut l = cascadia_engine::StreamLinks::pipeline(None, Some(dummy_stream()));
            l.ep_driver = Some(dummy_stream());
            l
        };
        assert!(matches!(
            validate_reattach(true, stage, &links),
            Err(EngineError::PeerRejected(_))
        ));
    }

    // ---- injected streams: reattach_streams on a live engine (#76) ----

    /// Build an `OvRuntimeEngine` without weights. `OvRuntime` is a zero-field
    /// struct in a stub (non-`openvino`) build, so `OvRuntime {}` constructs
    /// with no IR or device; every OV call on it returns an error. Enough to
    /// drive the stream swap and the host-side half of `reset_for_reattach`.
    /// Each side the stage has gets an injected handle over a duplex half whose
    /// far end is dropped, i.e. a dead link waiting to be re-attached.
    #[cfg(not(feature = "openvino"))]
    fn stub_engine(is_first: bool, is_last: bool, static_ring: bool) -> OvRuntimeEngine {
        let mut spec = ShardSpec::single_stage("m", "CPU");
        spec.is_first_stage = is_first;
        spec.is_last_stage = is_last;
        let upstream = (!is_first).then(|| {
            let (near, _far) = tokio::io::duplex(64);
            Arc::new(tokio::sync::Mutex::new(ActivationServer::from_stream(
                Box::new(near),
            )))
        });
        let downstream = (!is_last).then(|| {
            let (near, _far) = tokio::io::duplex(64);
            Arc::new(tokio::sync::Mutex::new(ActivationClient::from_stream(
                Box::new(near),
            )))
        });
        let rotary = Rotary::from_config(&crate::rotary::ModelTextConfig {
            head_dim: Some(4),
            ..Default::default()
        })
        .expect("head_dim 4 is a valid rotary config");
        OvRuntimeEngine {
            spec,
            runtime: OvRuntime {},
            rotary,
            hidden_size: 4,
            tokenizer: None,
            tool_markers: Vec::new(),
            prompt_window: None,
            eos_token_ids: Vec::new(),
            grammar_factory: structured::LazyGrammarFactory::unavailable("no tokenizer"),
            upstream,
            downstream,
            runtime_handle: tokio::runtime::Handle::current(),
            position: 0,
            input_names: Vec::new(),
            canonical_inputs: std::collections::HashMap::new(),
            pending: Vec::new(),
            active: None,
            packed: None,
            static_kv: static_ring.then(|| test_ring(8, 1, 2, 1)),
            prefill: None,
            park_prefill: false,
            prefill_reload: None,
            step_warn: StepWarnLimiter::default(),
            wire_dead: WireDeadLatch::default(),
            awaiting_token_seq: 0,
            inbound_seq: None,
            consecutive_token_timeouts: 0,
            control_acks_owed: Default::default(),
            mask_link: MaskLink::default(),
            mask_recv: MaskRecvCache::default(),
            mask_probe_timeout: MASK_PROBE_TIMEOUT,
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: std::sync::Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
            #[cfg(feature = "kv_coord")]
            kv_handoff: std::sync::Arc::new(crate::kv_coordination::KvHandoffMailbox::new()),
            #[cfg(feature = "kv_coord")]
            kv_warm_pending: false,
            #[cfg(feature = "kv_coord")]
            plane_restore: false,
            #[cfg(feature = "kv_coord")]
            restore_link_rate: LinkRate::default(),
            #[cfg(feature = "kv_coord")]
            cold_prefill_cost: ColdCost::default(),
            state_restored: false,
        }
    }

    /// Send one frame through `client` and read it back on `server`: proves the
    /// two are the ends of one live stream.
    #[cfg(not(feature = "openvino"))]
    async fn frame_crosses(
        client: &Arc<tokio::sync::Mutex<ActivationClient>>,
        server: &mut ActivationServer,
    ) -> bool {
        let t = encode_wire_lead(7, None);
        if client.lock().await.send(&t).await.is_err() {
            return false;
        }
        matches!(server.recv().await, Ok((got, _)) if got.data == t.data)
    }

    #[cfg(not(feature = "openvino"))]
    #[test]
    fn is_stateful_is_neither_static_nor_packed() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let _g = rt.enter();
        assert!(stub_engine(false, true, false).is_stateful());
        assert!(!stub_engine(false, true, true).is_stateful());
    }

    /// A relay never sets `active` (only the head's admission does), so the
    /// re-attach reset must not gate on it: a static middle stage with
    /// `active == None` still gets its ring, position, seq echo, timeout
    /// streak and dead-wire latch cleared, and both swaps land inside the
    /// SAME `Arc`s the engine's clones hold.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_resets_an_idle_static_relay_and_swaps_in_place() {
        let mut e = stub_engine(false, false, true);
        assert!(e.active.is_none(), "a relay never has an active task");
        let up_clone = e.upstream.clone().unwrap();
        let down_clone = e.downstream.clone().unwrap();
        // Dirty every piece of between-requests state the dead session left.
        e.position = 7;
        e.static_kv.as_mut().unwrap().valid = 5;
        e.inbound_seq = Some(9);
        e.consecutive_token_timeouts = 2;
        e.awaiting_token_seq = 41;
        lock_owed(&e.control_acks_owed).push_back(4);
        assert!(e.wire_dead.observe(&EngineError::NotConnected));

        let (up_near, up_far) = tokio::io::duplex(1 << 16);
        let (down_near, down_far) = tokio::io::duplex(1 << 16);
        e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up_near)),
            Some(Box::new(down_near)),
        ))
        .expect("a static relay replacing both links re-attaches");

        assert_eq!(e.position, 0);
        assert_eq!(e.static_kv.as_ref().unwrap().valid, 0, "ring reset");
        assert!(e.inbound_seq.is_none(), "no seq to echo on a fresh stream");
        assert_eq!(e.consecutive_token_timeouts, 0);
        assert_eq!(e.awaiting_token_seq, 41, "the outbound seq stays monotonic");
        assert!(e.wire_dead.cause().is_none(), "dead-wire latch disarmed");
        assert!(
            lock_owed(&e.control_acks_owed).is_empty(),
            "the fresh downstream owes no ack"
        );
        assert!(e.active.is_none());

        // The engine's own clones now talk over the fresh streams.
        let mut down_peer = ActivationServer::from_stream(Box::new(down_far));
        assert!(frame_crosses(&down_clone, &mut down_peer).await);
        let up_peer = Arc::new(tokio::sync::Mutex::new(ActivationClient::from_stream(
            Box::new(up_far),
        )));
        let t = encode_wire_lead(3, None);
        up_peer.lock().await.send(&t).await.unwrap();
        let (got, _) = up_clone.lock().await.recv().await.unwrap();
        assert_eq!(got.data, t.data);
    }

    /// The measured RESTORE link rate belongs to one downstream stream: a
    /// re-attach that replaces the downstream forgets it, one that keeps the
    /// downstream keeps it. The cold prefill cost is the stage's own and stays.
    #[cfg(all(feature = "kv_coord", not(feature = "openvino")))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_forgets_the_link_rate_of_a_replaced_downstream() {
        let (mut e, _up_far, _down_far) = middle_with_far_ends();
        e.restore_link_rate
            .lock()
            .unwrap()
            .record(1000.0, std::time::Instant::now());
        e.cold_prefill_cost.record(2.0, 1000);
        let cost = e.cold_prefill_cost;

        let (up_near, _up_far) = tokio::io::duplex(64);
        e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up_near)),
            None,
        ))
        .expect("a static relay may keep its live downstream");
        assert_eq!(lock_link_rate(&e.restore_link_rate), Some(1000.0));

        let (up_near, _up_far) = tokio::io::duplex(64);
        let (down_near, _down_far) = tokio::io::duplex(64);
        e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up_near)),
            Some(Box::new(down_near)),
        ))
        .expect("a static relay replacing both links re-attaches");
        assert_eq!(
            *e.restore_link_rate.lock().unwrap(),
            LinkReading::default(),
            "nothing is measured on the fresh downstream yet"
        );
        assert_eq!(e.cold_prefill_cost, cost);
    }

    /// What the structured-output link state learned belongs to one stream:
    /// a re-attach may bring a different peer (an older build, or an upgraded
    /// one). Replacing the upstream forgets the last mask decoded from it and
    /// the late ack owed to it; replacing the downstream forgets the mask
    /// evidence, the latch, the owed masked reply and the last mask sent. A
    /// kept downstream keeps all of it.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_forgets_the_mask_state_of_a_replaced_link() {
        let (mut e, _up_far, _down_far) = middle_with_far_ends();
        let dirty = |e: &mut OvRuntimeEngine| {
            e.mask_recv.commit(&[1, 2]);
            e.mask_link.owe_late_ack(5);
            e.mask_link.on_acked();
            e.mask_link.reply_owed = true;
            e.mask_link.send.record(0, &[3, 4]);
        };
        dirty(&mut e);

        let (up_near, _up_far) = tokio::io::duplex(64);
        e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up_near)),
            None,
        ))
        .expect("a static relay may keep its live downstream");
        assert!(
            e.mask_recv.last().is_none(),
            "no mask decoded on the fresh upstream"
        );
        assert_eq!(
            e.mask_link.owed_late_ack, None,
            "nothing owed to the fresh upstream"
        );
        assert!(e.mask_link.acked, "the kept downstream keeps its evidence");
        assert!(
            e.mask_link.reply_owed,
            "the kept downstream still owes its reply"
        );
        assert!(
            !e.mask_link.send.is_empty(),
            "the kept downstream's peer keeps its mask"
        );

        dirty(&mut e);
        let (up_near, _up_far) = tokio::io::duplex(64);
        let (down_near, _down_far) = tokio::io::duplex(64);
        e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up_near)),
            Some(Box::new(down_near)),
        ))
        .expect("a static relay replacing both links re-attaches");
        assert!(
            !e.mask_link.acked,
            "the fresh downstream has proved nothing"
        );
        assert!(
            !e.mask_link.reply_owed,
            "the fresh downstream owes no reply"
        );
        assert!(
            e.mask_link.send.is_empty(),
            "the fresh peer has no mask to repeat"
        );
        assert!(!e.mask_link.acked_since_owed);

        // A latch set against the old peer refuses nothing on the fresh one.
        let now = std::time::Instant::now();
        let _ = e
            .mask_link
            .on_unacked(now, &EngineError::Backend("old build".into()));
        assert!(e.mask_link.refusal(now).is_some());
        let (up_near, _up_far) = tokio::io::duplex(64);
        let (down_near, _down_far) = tokio::io::duplex(64);
        e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up_near)),
            Some(Box::new(down_near)),
        ))
        .expect("a static relay replacing both links re-attaches");
        assert!(
            e.mask_link.refusal(now).is_none(),
            "the old peer's latch is gone"
        );
    }

    /// A stateful stage's reset is fatal on failure (it is the only thing that
    /// clears OV KV). The stub runtime fails every OV call, which exercises the
    /// post-swap path: the result is `Backend`, never `PeerRejected`, because
    /// the streams were already swapped and the runner must fence.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_reset_failure_on_a_stateful_stage_is_post_swap_backend() {
        let mut e = stub_engine(false, true, false); // stateful tail
        let up_clone = e.upstream.clone().unwrap();
        e.position = 7;
        let (up_near, up_far) = tokio::io::duplex(1 << 16);
        let err = e
            .reattach_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(up_near)),
                None,
            ))
            .unwrap_err();
        assert!(matches!(err, EngineError::Backend(_)), "got {err:?}");
        // Swapped before the reset ran.
        let peer = ActivationClient::from_stream(Box::new(up_far));
        let peer = Arc::new(tokio::sync::Mutex::new(peer));
        let t = encode_wire_lead(3, None);
        peer.lock().await.send(&t).await.unwrap();
        assert_eq!(up_clone.lock().await.recv().await.unwrap().0.data, t.data);
    }

    /// A rejected re-attach touches nothing: a stateful middle stage that keeps
    /// its downstream is refused, and the old (dead) streams are still the ones
    /// in place.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn rejected_reattach_leaves_the_engine_untouched() {
        let mut e = stub_engine(false, false, false); // stateful middle
        let down_clone = e.downstream.clone().unwrap();
        e.position = 7;
        let (up_near, _up_far) = tokio::io::duplex(1 << 16);
        assert!(matches!(
            e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(up_near)),
                None,
            )),
            Err(EngineError::PeerRejected(_))
        ));
        assert_eq!(e.position, 7, "no reset on a rejected re-attach");
        // The downstream is still the dead original (its far end was dropped).
        assert!(down_clone
            .lock()
            .await
            .send(&encode_wire_lead(1, None))
            .await
            .is_err());
    }

    /// A middle stage (static ring) on two fresh injected links, plus the far
    /// ends: (engine, upstream far end, downstream far end).
    #[cfg(not(feature = "openvino"))]
    fn middle_with_far_ends() -> (
        OvRuntimeEngine,
        tokio::io::DuplexStream,
        tokio::io::DuplexStream,
    ) {
        let mut e = stub_engine(false, false, true);
        let (up_near, up_far) = tokio::io::duplex(1 << 16);
        let (down_near, down_far) = tokio::io::duplex(1 << 16);
        e.upstream = Some(Arc::new(tokio::sync::Mutex::new(
            ActivationServer::from_stream(Box::new(up_near)),
        )));
        e.downstream = Some(Arc::new(tokio::sync::Mutex::new(
            ActivationClient::from_stream(Box::new(down_near)),
        )));
        (e, up_far, down_far)
    }

    /// Whether the far end of a link reads EOF (false: still open and silent).
    #[cfg(not(feature = "openvino"))]
    async fn reads_eof(far: &mut tokio::io::DuplexStream) -> bool {
        use tokio::io::AsyncReadExt;
        let mut buf = [0u8; 1];
        match tokio::time::timeout(Duration::from_millis(200), far.read(&mut buf)).await {
            Ok(n) => {
                assert_eq!(n.unwrap(), 0, "no frame expected");
                true
            }
            Err(_) => false,
        }
    }

    #[cfg(not(feature = "openvino"))]
    fn broken_pipe() -> EngineError {
        EngineError::Io(std::io::ErrorKind::BrokenPipe.into())
    }

    /// A middle stage whose injected downstream died parks with nothing
    /// reading its upstream, so the previous stage must see EOF at once.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dead_injected_downstream_closes_the_upstream_too() {
        let (e, mut up_far, down_far) = middle_with_far_ends();
        drop(down_far);
        let down = e.downstream.clone().unwrap();
        assert!(down.lock().await.recv().await.is_err());
        assert!(!down.lock().await.is_connected());

        let res = e.close_injected_links_if_downstream_is_gone(Err(broken_pipe()));
        assert!(
            matches!(&res, Err(EngineError::Io(io)) if io.kind() == std::io::ErrorKind::BrokenPipe),
            "the step error is returned unchanged, got {res:?}"
        );
        assert!(reads_eof(&mut up_far).await, "the previous stage sees EOF");
        assert!(!down.lock().await.holds_stream());
    }

    /// The same through `step_middle`. The stub runtime fails before the
    /// downstream hop, so the fatal error comes from an upstream whose peer
    /// closed only its write half and can still see this stage's EOF.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn step_middle_closes_the_upstream_when_the_downstream_is_dead() {
        use tokio::io::AsyncWriteExt;
        let (mut e, mut up_far, _down_far) = middle_with_far_ends();
        let down = e.downstream.clone().unwrap();
        down.lock().await.close().await;
        up_far.shutdown().await.unwrap();

        let err = e.step_middle().unwrap_err();
        assert!(err.is_connection_fatal(), "got {err:?}");
        assert!(reads_eof(&mut up_far).await, "the previous stage sees EOF");
    }

    /// A downstream that stopped answering but kept its stream open: at the
    /// timeout limit the stage gives up on it, and both neighbours see EOF.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_stalled_injected_downstream_closes_both_links_at_the_limit() {
        let (mut e, mut up_far, mut down_far) = middle_with_far_ends();
        let timed_out = || Err(EngineError::Io(std::io::ErrorKind::TimedOut.into()));
        e.consecutive_token_timeouts = RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT - 1;
        assert!(e
            .close_injected_links_if_downstream_is_gone(timed_out())
            .is_err());
        assert!(!reads_eof(&mut up_far).await, "below the limit");
        assert!(!reads_eof(&mut down_far).await, "below the limit");

        e.consecutive_token_timeouts = RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT;
        assert!(e
            .close_injected_links_if_downstream_is_gone(timed_out())
            .is_err());
        assert!(reads_eof(&mut up_far).await, "the previous stage sees EOF");
        assert!(reads_eof(&mut down_far).await, "the next stage sees EOF");
    }

    /// The same through `step_middle`, with the streak already at the limit
    /// (the stub runtime fails before the token wait that would count it): the
    /// request in flight still gets its NACK, and only then do the links close.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn step_middle_nacks_then_closes_the_links_of_a_stalled_downstream() {
        let (mut e, up_far, mut down_far) = middle_with_far_ends();
        e.consecutive_token_timeouts = RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT;
        let prev = Arc::new(tokio::sync::Mutex::new(ActivationClient::from_stream(
            Box::new(up_far),
        )));
        let hidden = WireTensor::new(WireDType::F16, [1, 1, 4], vec![0; 8]);
        send_hidden_frames(&prev, 7, Some(0), None, hidden)
            .await
            .unwrap();

        let err = e.step_middle().unwrap_err();
        assert!(
            matches!(&err, EngineError::Io(io) if io.kind() == std::io::ErrorKind::TimedOut),
            "got {err:?}"
        );
        let mut prev = prev.lock().await;
        let (nack, _) = prev.recv().await.expect("the NACK comes first");
        assert_eq!(nack.data, encode_token_with_seq(NACK_TOKEN, 7).data);
        assert!(tokio::time::timeout(Duration::from_secs(5), prev.recv())
            .await
            .expect("the previous stage sees EOF")
            .is_err());
        assert!(reads_eof(&mut down_far).await, "the next stage sees EOF");
    }

    /// A dead upstream must not cost a healthy downstream (a static stage may
    /// keep it on re-attach), and a batch abort closes nothing.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn injected_links_stay_open_unless_the_downstream_is_gone() {
        let (mut e, up_far, mut down_far) = middle_with_far_ends();
        drop(up_far);
        let err = e.step_middle().unwrap_err();
        assert!(err.is_connection_fatal(), "got {err:?}");
        assert!(!reads_eof(&mut down_far).await, "the downstream is kept");
        assert!(e.downstream.clone().unwrap().lock().await.is_connected());

        let (e, mut up_far, mut down_far) = middle_with_far_ends();
        let aborted = Err(EngineError::BatchAborted("downstream NACK".into()));
        assert!(matches!(
            e.close_injected_links_if_downstream_is_gone(aborted),
            Err(EngineError::BatchAborted(_))
        ));
        assert!(!reads_eof(&mut up_far).await);
        assert!(!reads_eof(&mut down_far).await);
    }

    /// TCP links are left to the process exit, as before.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dead_or_stalled_downstream_leaves_tcp_links_open() {
        let (mut e, _up_far, _down_far) = middle_with_far_ends();
        let (_up_peer, up) = loopback().await;
        let up = Arc::new(tokio::sync::Mutex::new(up));
        e.upstream = Some(Arc::clone(&up));
        let (down, _down_peer) = loopback().await;
        let down = Arc::new(tokio::sync::Mutex::new(down));
        e.downstream = Some(Arc::clone(&down));

        e.consecutive_token_timeouts = RELAY_TOKEN_TIMEOUTS_BEFORE_EXIT;
        let res = e.close_injected_links_if_downstream_is_gone(Err(broken_pipe()));
        assert!(res.is_err());
        assert!(up.lock().await.is_connected());
        assert!(down.lock().await.is_connected());

        e.consecutive_token_timeouts = 0;
        down.lock().await.close().await;
        let res = e.close_injected_links_if_downstream_is_gone(Err(broken_pipe()));
        assert!(res.is_err());
        assert!(up.lock().await.is_connected());
    }

    /// Issue #76 R4 item 3 (late control acks): RESTORE/ABORT/CAPTURE acks
    /// carry no epoch, so a late ack that is not in the owed queue can be read by
    /// a later control wait. What keeps that from ever reaching the client is
    /// that the token wait REJECTS an I8 control frame that is not owed: the
    /// turn's own control ack always precedes its token in the stream, so a turn
    /// that consumed a stale verdict fails before it emits anything. Pin it.
    #[tokio::test(flavor = "multi_thread")]
    async fn token_wait_rejects_a_control_ack_ahead_of_the_token() {
        let (near, far) = tokio::io::duplex(1 << 16);
        let client = Arc::new(tokio::sync::Mutex::new(ActivationClient::from_stream(
            Box::new(near),
        )));
        let mut peer = ActivationServer::from_stream(Box::new(far));
        // A late RESTORE_ACK (opcode 4, verdict 1), then the real token.
        let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![4, 1]);
        peer.send(&ack).await.unwrap();
        peer.send(&encode_token_with_seq(5, 3)).await.unwrap();
        match recv_token_seq_checked(&client, 3, false, &OwedAcks::default()).await {
            Err(TokenWaitFailure::Other(_)) => {}
            Err(TokenWaitFailure::TimedOut(e)) => panic!("expected a hard reject, got timeout {e}"),
            Err(
                TokenWaitFailure::AckedNack(e)
                | TokenWaitFailure::NoAck(e)
                | TokenWaitFailure::MaskMiss(e),
            ) => panic!("an unmasked wait failed as a masked step: {e}"),
            Ok(tok) => panic!("a control ack was skipped and token {tok} accepted"),
        }
    }

    // ---- warm-restore residue: cold clears rebuild after a restore ----

    /// Records which clear `clear_ov_state` chose; `fail_recreate` makes the rebuild fail.
    #[derive(Default)]
    struct FakeClear {
        resets: u32,
        recreates: u32,
        fail_recreate: bool,
    }

    impl OvStateClear for FakeClear {
        fn reset_state(&mut self) -> Result<(), OvError> {
            self.resets += 1;
            Ok(())
        }
        fn recreate_request(&mut self) -> Result<(), OvError> {
            self.recreates += 1;
            if self.fail_recreate {
                Err(OvError::Native("recreate failed".into()))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn undoing_a_restore_rebuilds_once_then_the_next_clear_is_cheap() {
        let mut rt = FakeClear::default();
        let mut restored = true;
        scrub_restore_now(&mut rt, &mut restored).unwrap();
        assert_eq!((rt.resets, rt.recreates), (0, 1));
        assert!(!restored, "a successful rebuild has nothing left to scrub");
        clear_ov_state(&mut rt, &mut restored).unwrap();
        assert_eq!(
            (rt.resets, rt.recreates),
            (1, 1),
            "the next cold clear must not rebuild a second time"
        );
        // Flag clear on entry (abort before any flag was set): still rebuilds.
        let mut restored = false;
        scrub_restore_now(&mut rt, &mut restored).unwrap();
        assert_eq!(rt.recreates, 2);
        assert!(!restored);
    }

    #[test]
    fn a_failed_undo_keeps_the_rebuild_for_the_next_clear() {
        let mut rt = FakeClear {
            fail_recreate: true,
            ..Default::default()
        };
        let mut restored = false;
        assert!(scrub_restore_now(&mut rt, &mut restored).is_err());
        assert!(
            restored,
            "a failed rebuild must be retried by the next clear"
        );
        rt.fail_recreate = false;
        clear_ov_state(&mut rt, &mut restored).unwrap();
        assert_eq!((rt.resets, rt.recreates), (0, 2));
        assert!(!restored);
    }

    #[test]
    fn a_cold_clear_without_a_restore_keeps_the_cheap_reset() {
        let mut rt = FakeClear::default();
        let mut restored = false;
        clear_ov_state(&mut rt, &mut restored).unwrap();
        assert_eq!((rt.resets, rt.recreates), (1, 0));
        assert!(!restored);
    }

    #[test]
    fn a_cold_clear_after_a_restore_rebuilds_the_request_once() {
        let mut rt = FakeClear::default();
        let mut restored = true;
        clear_ov_state(&mut rt, &mut restored).unwrap();
        assert_eq!(
            (rt.resets, rt.recreates),
            (0, 1),
            "reset_state cannot scrub a restore"
        );
        assert!(!restored, "a successful rebuild clears the residue");
        // The NEXT cold clear has nothing restored to scrub: back to the cheap reset.
        clear_ov_state(&mut rt, &mut restored).unwrap();
        assert_eq!((rt.resets, rt.recreates), (1, 1));
    }

    #[test]
    fn a_failed_rebuild_is_retried_not_downgraded() {
        let mut rt = FakeClear {
            fail_recreate: true,
            ..Default::default()
        };
        let mut restored = true;
        assert!(matches!(
            clear_ov_state(&mut rt, &mut restored),
            Err(EngineError::Backend(_))
        ));
        assert!(restored, "still dirty: the next clear must rebuild again");
        assert_eq!(
            rt.resets, 0,
            "never falls back to the reset that cannot scrub it"
        );
        rt.fail_recreate = false;
        clear_ov_state(&mut rt, &mut restored).unwrap();
        assert_eq!((rt.resets, rt.recreates), (0, 2));
        assert!(!restored);
    }

    /// Re-attach of a stateful stage goes through the same clear: with a restored state it
    /// rebuilds, and a failed rebuild (the stub fails every OV call) is post-swap `Backend` that
    /// keeps the flag, so the retry re-attach rebuilds again instead of resetting. Without one it
    /// keeps the cheap reset.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_keeps_the_restore_flag_until_a_rebuild_succeeds() {
        let mut e = stub_engine(false, true, false); // stateful tail
        for restored in [true, false] {
            e.state_restored = restored;
            let (up, _far) = tokio::io::duplex(64);
            let err = e
                .reattach_streams(cascadia_engine::StreamLinks::pipeline(
                    Some(Box::new(up)),
                    None,
                ))
                .unwrap_err();
            assert_eq!(stub_clear_was_rebuild(&err), restored);
            assert_eq!(e.state_restored, restored);
        }
    }

    /// The head's cold admission rebuilds a restored request and only resets one that was never
    /// restored.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_cold_admission_rebuilds_only_a_restored_state() {
        let mut e = stub_engine(true, true, false);
        e.tokenizer = Some(Arc::new(tiny_tokenizer()));
        for restored in [true, false] {
            e.state_restored = restored;
            e.submit(GenerationTask::new("t", "hi hi")).unwrap();
            let err = e.step_first().unwrap_err();
            assert_eq!(stub_clear_was_rebuild(&err), restored);
            assert_eq!(e.state_restored, restored);
        }
    }

    /// The same for a relay's cold prefill frame, on a last and on a middle stage.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_relays_cold_prefill_rebuilds_only_a_restored_state() {
        let mut last = stub_engine(false, true, false);
        let mut middle = stub_engine(false, false, false);
        for restored in [true, false] {
            last.state_restored = restored;
            let err = last
                .relay_last_body(vec![0.0; 8], [1, 2, 4], None, None)
                .unwrap_err();
            assert_eq!(stub_clear_was_rebuild(&err), restored, "last stage");
            middle.state_restored = restored;
            let err = middle
                .relay_middle_forward(vec![0.0; 8], [1, 2, 4], None)
                .unwrap_err();
            assert_eq!(stub_clear_was_rebuild(&err), restored, "middle stage");
        }
    }

    // ---- 1-token prompts on a stateful multi-stage chain ----

    #[test]
    fn one_token_refusal_applies_only_to_a_stateful_multi_stage_head() {
        // (prompt_tokens, stateful, is_last_stage)
        assert!(one_token_stateful_chain_refusal(1, true, false).is_some());
        assert!(
            one_token_stateful_chain_refusal(2, true, false).is_none(),
            "longer prompt"
        );
        assert!(
            one_token_stateful_chain_refusal(1, false, false).is_none(),
            "static chain"
        );
        assert!(
            one_token_stateful_chain_refusal(1, true, true).is_none(),
            "standalone"
        );
    }

    #[cfg(not(feature = "openvino"))]
    fn tiny_tokenizer() -> Tokenizer {
        let json = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,
            "decoder":null,"model":{"type":"WordLevel","vocab":{"hi":0},"unk_token":"[UNK]"}}"#;
        Tokenizer::from_bytes(json.as_bytes()).expect("build tiny tokenizer")
    }

    /// M2: a re-attach may keep a downstream only while it is live.
    #[tokio::test]
    async fn keeping_a_dead_downstream_is_refused() {
        let client = |s: tokio::io::DuplexStream| {
            Some(Arc::new(tokio::sync::Mutex::new(
                ActivationClient::from_stream(Box::new(s)),
            )))
        };
        let (live, _live_far) = tokio::io::duplex(1 << 16);
        let live = client(live);
        assert!(check_kept_downstream_live(live.clone(), true).await.is_ok());
        live.as_ref().unwrap().lock().await.close().await;
        assert!(matches!(
            check_kept_downstream_live(live.clone(), true).await,
            Err(EngineError::PeerRejected(m)) if m.contains("kept downstream link is dead")
        ));
        // Replaced, or no downstream at all: nothing to check.
        assert!(check_kept_downstream_live(live, false).await.is_ok());
        assert!(check_kept_downstream_live(None, true).await.is_ok());
    }

    /// A cold 1-token prompt on a stateful chain's head is refused at `submit` as a client error
    /// (`InvalidConfig`, which the API answers 400 without marking the node unhealthy), before
    /// anything is queued. It counts the prompt exactly as `step_first` would: tokens plus resume
    /// ids, and only when `step_first` would reach its refusal at all.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_cold_one_token_prompt_is_refused_at_submit() {
        let mut e = stub_engine(true, false, false); // stateful head of a 2+ stage chain
        e.tokenizer = Some(Arc::new(tiny_tokenizer()));
        let refused = |r: EngineResult<()>| matches!(r, Err(EngineError::InvalidConfig(m)) if m.contains("1-token prompts are not supported"));
        assert!(refused(e.submit(GenerationTask::new("t1", "hi"))));
        // An empty prompt plus a 1-token resume prefix is 1 token too.
        let mut resumed = GenerationTask::new("t2", "");
        resumed.resume_token_ids = Some(vec![0]);
        assert!(refused(e.submit(resumed)));
        assert!(e.pending.is_empty(), "a refused task is never queued");

        // Not refused here because `step_first` answers them before its refusal: an exhausted
        // budget (Length with zero tokens) and an invalid resume id.
        let mut exhausted = GenerationTask::new("t3", "");
        exhausted.resume_token_ids = Some(vec![0]);
        exhausted.max_tokens = 1;
        e.submit(exhausted).unwrap();
        let mut invalid = GenerationTask::new("t4", "");
        invalid.resume_token_ids = Some(vec![-1]);
        e.submit(invalid).unwrap();
        // Longer prompts pass.
        e.submit(GenerationTask::new("t5", "hi hi")).unwrap();
        assert_eq!(e.pending.len(), 3);

        // A standalone stage and a static chain's head are never refused.
        for (is_last, static_ring) in [(true, false), (false, true)] {
            let mut ok = stub_engine(true, is_last, static_ring);
            ok.tokenizer = Some(Arc::new(tiny_tokenizer()));
            ok.submit(GenerationTask::new("t6", "hi")).unwrap();
        }
    }

    /// The step-time check stays as a backstop (unreachable through `submit`): a cold 1-token
    /// prompt that reaches admission is a per-request error. Nothing is sent downstream (relays
    /// would read it as a decode step on stale KV), no OV state is touched, the task never becomes
    /// active, and the next request is admitted normally.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_cold_one_token_prompt_is_refused_on_a_stateful_chain_head() {
        use tokio::io::AsyncReadExt;
        let mut e = stub_engine(true, false, false); // stateful head of a 2+ stage chain
        let (near, mut far) = tokio::io::duplex(1 << 16);
        e.downstream = Some(Arc::new(tokio::sync::Mutex::new(
            ActivationClient::from_stream(Box::new(near)),
        )));
        e.tokenizer = Some(Arc::new(tiny_tokenizer()));
        // Bypasses `submit`, which refuses it first.
        e.pending.push(PendingTask {
            task: GenerationTask::new("t1", "hi"),
            grammar: None,
        });

        let out = e
            .step()
            .expect("refused as this request's error, not an engine failure");
        assert_eq!(out.len(), 1);
        let msg = out[0].1.error.as_deref().expect("an error chunk");
        assert!(
            msg.contains("1-token prompts are not supported"),
            "got {msg}"
        );
        assert!(e.active.is_none() && e.pending.is_empty());
        let mut buf = [0u8; 1];
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(200), far.read(&mut buf))
                .await
                .is_err(),
            "nothing may reach the relays"
        );

        // Still usable: a 2-token prompt passes the guard (the stub then fails at its first OV
        // call, which is past it).
        e.submit(GenerationTask::new("t2", "hi hi")).unwrap();
        let refused_again = matches!(
            e.step(),
            Ok(v) if v.iter().any(|(_, c)| c.error.as_deref().is_some_and(|m| m.contains("1-token")))
        );
        assert!(!refused_again);
    }

    // ---- structured output: grammar-masked picks ----

    /// EOS of the single-byte test vocab.
    const TEST_EOS: u32 = 261;
    /// A control byte JSON never allows: the raw argmax the mask must reject.
    const BAD: u8 = 0x01;
    const OK_ENUM: &str = r#"{"type":"string","enum":["ok"]}"#;
    const INTEGER: &str = r#"{"type":"integer"}"#;

    fn test_factory() -> GrammarFactory {
        GrammarFactory::single_byte_for_tests()
    }

    fn json_spec(body: &str) -> cascadia_types::GrammarSpec {
        cascadia_types::GrammarSpec::json_schema(body)
    }

    fn test_mask(body: &str, seed: &str) -> GrammarMask {
        let gf = test_factory();
        let seed: Vec<i64> = seed.bytes().map(i64::from).collect();
        start_grammar(&gf.compile(&json_spec(body)).unwrap(), &seed).unwrap()
    }

    /// A row of `width` zeros with the given `(token, logit)` peaks.
    fn peaks(width: usize, peaks: &[(u32, f32)]) -> Vec<f32> {
        let mut r = vec![0.0f32; width];
        for &(t, l) in peaks {
            r[t as usize] = l;
        }
        r
    }

    /// Raw argmax BAD, `ok` the best token the grammar may allow.
    fn bad_then(width: usize, ok: u8) -> Vec<f32> {
        peaks(width, &[(BAD as u32, 10.0), (ok as u32, 5.0)])
    }

    fn rows(rows: &[Vec<f32>]) -> (Vec<f32>, Vec<usize>) {
        let w = rows[0].len();
        (rows.concat(), vec![1, rows.len(), w])
    }

    #[test]
    fn only_the_last_prompt_row_and_decode_rows_pick_the_next_token() {
        assert!(!row_picks_next_token(0, 3));
        assert!(!row_picks_next_token(1, 3));
        assert!(row_picks_next_token(2, 3), "last prompt row");
        assert!(row_picks_next_token(3, 3), "decode row");
        assert!(row_picks_next_token(40, 3), "decode row");
    }

    #[test]
    fn stateful_prefill_masks_the_last_prompt_position_only() {
        let w = test_factory().mask_width();
        let (out, shape) = rows(&[bad_then(w, b'x'), bad_then(w, b'y'), bad_then(w, b'"')]);
        let mut mask = test_mask(OK_ENUM, "");
        // Cold prefill of a 3-token prompt at position 0: last row is position 2.
        let t = pick_next_token(&out, &shape, 2, 2, 3, Some(&mut mask)).unwrap();
        assert_eq!(t, b'"' as i32);
        // Warm resume: the same 3 rows are the suffix of a longer prompt, still
        // its last position, so still masked.
        let t = pick_next_token(&out, &shape, 2, 9, 10, Some(&mut mask)).unwrap();
        assert_eq!(t, b'"' as i32);
        // Not the last prompt row: plain argmax, the matcher is not touched.
        let t = pick_next_token(&out, &shape, 2, 2, 5, Some(&mut mask)).unwrap();
        assert_eq!(t, BAD as i32);
        assert!(mask.allowed(b'"' as u32), "pick never advances the matcher");
    }

    #[test]
    fn static_per_token_prefill_masks_only_the_last_prompt_token() {
        let w = test_factory().mask_width();
        let mut mask = test_mask(OK_ENUM, "");
        let prompt_len = 4usize;
        let mut picks = Vec::new();
        for position in 0..prompt_len as i64 {
            let (out, shape) = rows(&[bad_then(w, b'"')]);
            picks.push(
                pick_next_token(&out, &shape, 0, position, prompt_len, Some(&mut mask)).unwrap(),
            );
        }
        let bad = BAD as i32;
        assert_eq!(picks, vec![bad, bad, bad, b'"' as i32]);
    }

    /// Drives the single-stage chunked static prefill over the same
    /// [`chunked_prefill_steps`] `step_first_body` iterates (non-final chunks
    /// unread, a one-row step through the decode model) and records every pick
    /// it makes as `(row position, token)`.
    fn chunked_prefill_picks(
        c: usize,
        prompt_len: usize,
        past_len: usize,
        mask: &mut GrammarMask,
    ) -> Vec<(i64, i32)> {
        let w = test_factory().mask_width();
        let mut picks = Vec::new();
        let mut fed = 0usize;
        for step in chunked_prefill_steps(c, prompt_len, 0, past_len) {
            let take = step.take;
            fed += take;
            if step.chunked() {
                if fed == prompt_len {
                    let (out, shape) = rows(&vec![bad_then(w, b'"'); take]);
                    let t =
                        pick_chunk_token(&out, &shape, take, step.start, prompt_len, Some(mask))
                            .unwrap();
                    picks.push((step.start + take as i64 - 1, t));
                }
            } else {
                let (out, shape) = rows(&[bad_then(w, b'"')]);
                let t =
                    pick_next_token(&out, &shape, 0, step.start, prompt_len, Some(mask)).unwrap();
                picks.push((step.start, t));
            }
        }
        picks
    }

    #[test]
    fn chunked_prefill_steps_cover_the_prompt_in_window_capped_chunks() {
        let s = |start, take| PrefillStep { start, take };
        // C·n+1: two full chunks, then a one-row step.
        assert_eq!(
            chunked_prefill_steps(4, 9, 0, 64),
            vec![s(0, 4), s(4, 4), s(8, 1)]
        );
        // Window 5 (past_len 5 ⇒ positions 0..=5 fit): 4, then 2, then one row at a time.
        assert_eq!(
            chunked_prefill_steps(4, 9, 0, 5),
            vec![s(0, 4), s(4, 2), s(6, 1), s(7, 1), s(8, 1)]
        );
        // Already past the window: every row steps alone.
        assert_eq!(chunked_prefill_steps(4, 2, 10, 5), vec![s(10, 1), s(11, 1)]);
        assert!(chunked_prefill_steps(4, 0, 0, 64).is_empty());
        assert!(s(4, 2).chunked() && !s(4, 1).chunked());
    }

    #[test]
    fn chunked_prefill_of_c_times_n_plus_one_masks_the_one_token_remainder() {
        let (c, n) = (4usize, 2usize);
        let prompt_len = c * n + 1;
        let mut mask = test_mask(OK_ENUM, "");
        let picks = chunked_prefill_picks(c, prompt_len, 64, &mut mask);
        // Both C-wide chunks are non-final (unread); the last prompt token goes
        // through the `take < 2` path, and that row is the masked one.
        assert_eq!(picks, vec![(prompt_len as i64 - 1, b'"' as i32)]);
    }

    #[test]
    fn chunked_prefill_over_the_window_masks_only_the_last_one_token_step() {
        // past_len 5: chunk 0..4, then a 2-row chunk, then every remaining row
        // steps one token at a time; only the last of those may be masked.
        let mut mask = test_mask(OK_ENUM, "");
        let picks = chunked_prefill_picks(4, 9, 5, &mut mask);
        let bad = BAD as i32;
        assert_eq!(picks, vec![(6, bad), (7, bad), (8, b'"' as i32)]);
    }

    #[test]
    fn chunked_prefill_whose_last_chunk_is_full_masks_its_last_row() {
        let mut mask = test_mask(OK_ENUM, "");
        let picks = chunked_prefill_picks(4, 8, 64, &mut mask);
        assert_eq!(picks, vec![(7, b'"' as i32)]);
    }

    #[test]
    fn padded_last_chunk_masks_the_last_real_row() {
        let w = test_factory().mask_width();
        let (c, take) = (4usize, 3usize);
        let real = vec![
            peaks(w, &[(b'1' as u32, 10.0)]),
            peaks(w, &[(b'2' as u32, 10.0)]),
            bad_then(w, b'7'),
        ];
        // `run_first_chunk` hands back only the real rows...
        let (out, shape) = rows(&real);
        let mut mask = test_mask(INTEGER, "");
        let t = pick_chunk_token(&out, &shape, take, 4, 7, Some(&mut mask)).unwrap();
        assert_eq!(t, b'7' as i32);
        // ...and even a buffer still carrying the pad row picks row take-1.
        let mut padded = real.clone();
        padded.resize(c, peaks(w, &[(b'9' as u32, 20.0)]));
        let (out, shape) = rows(&padded);
        let t = pick_chunk_token(&out, &shape, take, 4, 7, Some(&mut mask)).unwrap();
        assert_eq!(t, b'7' as i32);
    }

    #[test]
    fn decode_rows_are_masked() {
        let w = test_factory().mask_width();
        let mut mask = test_mask(OK_ENUM, "\"o");
        let (out, shape) = rows(&[bad_then(w, b'k')]);
        let t = pick_next_token(&out, &shape, 0, 12, 10, Some(&mut mask)).unwrap();
        assert_eq!(t, b'k' as i32);
    }

    #[test]
    fn a_masked_dead_end_is_an_error_not_an_unmasked_pick() {
        // Finished doc: only EOS (261) may follow, and the row is too narrow to hold it.
        let mut mask = test_mask(OK_ENUM, "\"ok\"");
        let (out, shape) = rows(&[peaks(256, &[(BAD as u32, 10.0)])]);
        assert!(pick_next_token(&out, &shape, 0, 5, 5, Some(&mut mask)).is_err());
    }

    #[test]
    fn requests_without_a_grammar_pick_the_plain_argmax_on_every_row() {
        let w = test_factory().mask_width();
        let (out, shape) = rows(&[bad_then(w, b'"'), bad_then(w, b'"')]);
        for position in 0..4 {
            assert_eq!(
                pick_next_token(&out, &shape, 1, position, 2, None).unwrap(),
                argmax_logits(&out, &shape).unwrap()
            );
        }
        assert_eq!(
            pick_chunk_token(&out, &shape, 2, 0, 2, None).unwrap(),
            argmax_logits_row(&out, &shape, 1).unwrap()
        );
        assert!(!commit_grammar_token(None, BAD as i32).unwrap());
    }

    #[test]
    fn commit_advances_the_matcher_and_reports_a_finish() {
        let mut mask = test_mask(OK_ENUM, "");
        for b in *b"\"ok" {
            assert!(!commit_grammar_token(Some(&mut mask), b as i32).unwrap());
        }
        assert!(commit_grammar_token(Some(&mut mask), b'"' as i32).unwrap());
        // EOS picked from the finished mask is accepted.
        assert!(commit_grammar_token(Some(&mut mask), TEST_EOS as i32).unwrap());

        let mut mask = test_mask(OK_ENUM, "");
        assert!(commit_grammar_token(Some(&mut mask), BAD as i32).is_err());
    }

    #[test]
    fn a_grammar_finish_on_the_last_allowed_token_is_stop() {
        use cascadia_types::FinishReason;
        // Exactly max_tokens and the JSON completes on that token.
        assert_eq!(token_finish(4, 4, false, true), Some(FinishReason::Stop));
        assert_eq!(token_finish(4, 4, false, false), Some(FinishReason::Length));
        assert_eq!(token_finish(2, 4, true, false), Some(FinishReason::Stop));
        assert_eq!(token_finish(2, 4, false, true), Some(FinishReason::Stop));
        assert_eq!(token_finish(2, 4, false, false), None);
    }

    #[test]
    fn grammar_compile_errors_are_invalid_config() {
        let gf: Result<GrammarFactory, String> = Ok(test_factory());
        let bad = GenerationTask::new("t", "p").with_grammar(json_spec(r#"{"type":42}"#));
        assert!(matches!(
            structured::compile_task_grammar(&gf, &bad),
            Err(EngineError::InvalidConfig(_))
        ));
        let none: Result<GrammarFactory, String> = Err("no tokenizer".into());
        let json = GenerationTask::new("t", "p").with_grammar(json_spec(OK_ENUM));
        match structured::compile_task_grammar(&none, &json) {
            Err(EngineError::InvalidConfig(m)) => assert_eq!(
                m,
                "structured output is not available for this model: no tokenizer"
            ),
            Err(other) => panic!("expected InvalidConfig, got {other:?}"),
            Ok(_) => panic!("expected InvalidConfig, got Ok"),
        }
    }

    // ---- structured output on the stage wire ----

    /// The mask a grammar task at the start of `OK_ENUM` sends: only `"`.
    /// The real decode-step token budget at the current timeout setting.
    fn decode_budget() -> std::time::Duration {
        token_recv_deadline(cascadia_transport::recv_timeout(), false)
    }

    fn ok_enum_words() -> Vec<u32> {
        grammar_mask_words(&mut test_mask(OK_ENUM, ""), test_factory().mask_width()).unwrap()
    }

    fn f16_hidden(tag: u8) -> WireTensor {
        WireTensor::new(WireDType::F16, [1, 1, 2], vec![tag, 0, tag, 0])
    }

    /// Requests without a grammar keep today's frames, byte for byte: the
    /// lead on both paths, the token reply, its NACK, and what
    /// `send_hidden_frames` puts on the wire.
    #[tokio::test]
    async fn plain_frames_are_byte_identical_to_the_base_encoding() {
        let i64s = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        assert_eq!(
            encode_wire_lead(5, None),
            WireTensor::new(WireDType::I64, [1, 1, 1], i64s(&[5]))
        );
        assert_eq!(
            encode_wire_lead(5, Some(258)),
            WireTensor::new(WireDType::I64, [1, 1, 2], i64s(&[5, 258]))
        );
        assert_eq!(
            relay_reply_frame(&Ok(42), 9, false),
            WireTensor::new(WireDType::I32, [1, 1, 2], vec![42, 0, 0, 0, 9, 0, 0, 0])
        );
        assert_eq!(
            relay_reply_frame(&Err(EngineError::Backend("x".into())), 9, false),
            WireTensor::new(
                WireDType::I32,
                [1, 1, 2],
                vec![0xff, 0xff, 0xff, 0xff, 9, 0, 0, 0]
            )
        );
        assert_eq!(
            encode_token_reply(42, 9, false),
            encode_token_with_seq(42, 9)
        );

        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        send_hidden_frames(&downstream, 5, None, None, f16_hidden(1))
            .await
            .unwrap();
        send_hidden_frames(&downstream, 6, Some(258), None, f16_hidden(2))
            .await
            .unwrap();
        let (lead, hid) = recv_hidden_frames(&upstream, false).await.unwrap();
        assert_eq!(lead, WireTensor::new(WireDType::I64, [1, 1, 1], i64s(&[5])));
        assert_eq!(hid.unwrap(), f16_hidden(1));
        let (lead, hid) = recv_hidden_frames(&upstream, true).await.unwrap();
        assert_eq!(
            lead,
            WireTensor::new(WireDType::I64, [1, 1, 2], i64s(&[6, 258]))
        );
        assert_eq!(hid.unwrap(), f16_hidden(2));
    }

    #[test]
    fn a_grammar_mask_packs_into_words_and_lanes() {
        let width = test_factory().mask_width();
        let words = ok_enum_words();
        assert_eq!(words.len(), width.div_ceil(32));
        let quote = b'"' as usize;
        for (w, &word) in words.iter().enumerate() {
            let want = if w == quote / 32 {
                1u32 << (quote % 32)
            } else {
                0
            };
            assert_eq!(word, want, "word {w}");
        }
        // Two words per lane, low word first; an odd count pads the last lane.
        let mut lanes = Vec::new();
        push_mask_lanes(&mut lanes, &[1, 2, 3]);
        assert_eq!(lanes.len(), 16);
        assert_eq!(&lanes[..8], &(1u64 | 2 << 32).to_le_bytes());
        assert_eq!(&lanes[8..], &3u64.to_le_bytes());
        assert_eq!(read_mask_words(&lanes, 3), vec![1, 2, 3]);
        // A dead end never becomes a mask that allows nothing.
        let mut done = test_mask(OK_ENUM, "\"ok\"");
        assert!(grammar_mask_words(&mut done, 256).is_err());
    }

    /// A masked step round-trips its mask through the lead, and the tail
    /// picks under it; the same logits without the mask pick the raw argmax.
    #[tokio::test]
    async fn a_masked_step_round_trips_the_mask_and_the_tail_masks() {
        let words = ok_enum_words();
        let lead = encode_wire_lead_masked(7, None, &words);
        assert_eq!(lead.dtype, WireDType::I64);
        assert_eq!(lead.shape, [1, 1, 2 + words.len().div_ceil(2) as u32]);
        assert_eq!(&lead.data[..8], &7i64.to_le_bytes(), "seq stays lane 0");
        assert_eq!(
            &lead.data[8..16],
            &mask_count_lane(1, words.len()).to_le_bytes()
        );
        assert_eq!(&lead.data[8..12], &(words.len() as u32).to_le_bytes());

        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        send_hidden_frames(&downstream, 7, None, Some(&words), f16_hidden(3))
            .await
            .unwrap();
        let (lead, hid) = recv_hidden_frames(&upstream, false).await.unwrap();
        assert_eq!(
            hid.unwrap(),
            f16_hidden(3),
            "the hidden still follows the lead"
        );
        let (seq, pos, mask) = decode_wire_lead_any(&lead, false).unwrap();
        assert_eq!((seq, pos), (7, None));
        assert_eq!(mask.as_deref(), Some(words.as_slice()));

        let w = test_factory().mask_width();
        let (out, shape) = rows(&[bad_then(w, b'x'), bad_then(w, b'"')]);
        assert_eq!(tail_pick(&out, &shape, None).unwrap(), BAD as i32);
        let token = tail_pick(&out, &shape, mask.as_deref()).unwrap();
        assert_eq!(token, b'"' as i32);

        // The tail acknowledges; the head takes the token and the link is good.
        upstream
            .lock()
            .await
            .send(&relay_reply_frame(&Ok(token), seq, true))
            .await
            .unwrap();
        let mut link = MaskLink::default();
        let reply = recv_token_reply(
            &downstream,
            7,
            decode_budget(),
            true,
            &OwedAcks::default(),
            &mut false,
        )
        .await;
        assert_eq!(
            link.verdict(std::time::Instant::now(), reply).unwrap(),
            token
        );
        assert!(link.acked);
    }

    #[test]
    fn the_acknowledged_reply_keeps_token_and_seq_lanes() {
        let t = encode_token_reply(42, 9, true);
        assert_eq!(t.dtype, WireDType::I32);
        assert_eq!(t.shape, [1, 1, 3]);
        assert_eq!(&t.data[..8], &encode_token_with_seq(42, 9).data[..]);
        assert_eq!(&t.data[8..], &MASK_ACK.to_le_bytes());
        assert_eq!(decode_token_reply(&t).unwrap(), (42, 9, true));
        assert_eq!(
            decode_token_reply(&encode_token_with_seq(42, 9)).unwrap(),
            (42, 9, false)
        );
        let mut forged = t.clone();
        forged.data[8..].copy_from_slice(&7i32.to_le_bytes());
        assert!(decode_token_reply(&forged).is_err());
        // The tail's failed masked step is an acknowledged NACK.
        let nack = relay_reply_frame(&Err(EngineError::Backend("dead end".into())), 9, true);
        assert_eq!(decode_token_reply(&nack).unwrap(), (NACK_TOKEN, 9, true));
        // A masked tail with nothing allowed fails instead of picking.
        let (out, shape) = rows(&[peaks(256, &[(BAD as u32, 1.0)])]);
        assert!(tail_pick(&out, &shape, Some(&[0u32; 8])).is_err());
    }

    /// A masked step answered by a plain NACK, a plain token, or nothing at
    /// all fails the task with the upgrade message and latches the link; the
    /// next structured-output task is refused at once, until the re-probe.
    #[tokio::test]
    // The timeout knob is process-global: hold its lock for the whole wait.
    #[allow(clippy::await_holding_lock)]
    async fn a_masked_step_without_acknowledgement_latches_the_upgrade_error() {
        let replies = [
            encode_token_with_seq(NACK_TOKEN, 5),
            encode_token_with_seq(42, 5),
        ];
        for reply in replies {
            let (client, mut server) = loopback().await;
            server.send(&reply).await.unwrap();
            let downstream = Arc::new(tokio::sync::Mutex::new(client));
            let got = recv_token_reply(
                &downstream,
                5,
                decode_budget(),
                true,
                &OwedAcks::default(),
                &mut false,
            )
            .await;
            assert!(matches!(got, Err(TokenWaitFailure::NoAck(_))), "{got:?}");
            let now = std::time::Instant::now();
            let mut link = MaskLink {
                acked: true,
                ..MaskLink::default()
            };
            let err = link.verdict(now, got).unwrap_err();
            assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
            assert!(
                err.to_string().contains("acknowledgement"),
                "cause named: {err}"
            );
            assert!(!err.is_connection_fatal(), "{err}");
            assert!(!link.acked, "warm resume closes again");
            match link.refusal(now) {
                Some(EngineError::Backend(m)) => assert_eq!(m, MASK_UPGRADE_ERROR),
                other => panic!("expected the latched refusal, got {other:?}"),
            }
            assert!(link.refusal(now + MASK_REPROBE_AFTER).is_none(), "re-probe");
        }

        // Silence: the bounded wait times out, which latches the same way.
        let (client, _server) = loopback().await;
        let _knob = crate::timeout_knob_lock();
        cascadia_transport::set_activation_timeout_secs(1);
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let got = recv_token_reply(
            &downstream,
            5,
            decode_budget(),
            true,
            &OwedAcks::default(),
            &mut false,
        )
        .await;
        cascadia_transport::set_activation_timeout_secs(0);
        assert!(matches!(got, Err(TokenWaitFailure::TimedOut(_))), "{got:?}");
        let mut link = MaskLink::default();
        let err = link.verdict(std::time::Instant::now(), got).unwrap_err();
        assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(link.refusal(std::time::Instant::now()).is_some());
    }

    /// The head's latch check at submit and at admission: a best-effort task
    /// on a latched link runs unmasked, counted, and never pays for the
    /// re-probe; a strict one is refused while the latch holds, as before.
    #[test]
    fn a_best_effort_task_runs_unmasked_on_a_latched_link() {
        let reason = cascadia_metrics::UnenforcedReason::StageUnsupported;
        let count = || {
            cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
                .with_label_values(&[reason.as_str()])
                .get()
        };
        let soft = || {
            GenerationTask::new("s", "p").with_grammar(
                cascadia_types::GrammarSpec::best_effort_json_schema(OK_ENUM),
            )
        };
        let strict = || GenerationTask::new("j", "p").with_grammar(json_spec(OK_ENUM));
        let now = std::time::Instant::now();
        let mut link = MaskLink::default();
        let mut t = soft();
        latched_link_check(&mut t, &link, now).unwrap();
        assert!(t.grammar.is_some(), "an unlatched link keeps it");

        let _ = link.on_probe_unanswered(now, &EngineError::Backend("silence".into()));
        let before = count();
        let mut t = soft();
        latched_link_check(&mut t, &link, now).unwrap();
        assert_eq!(t.grammar, None);
        assert!(count() > before);
        let mut t = strict();
        let err = latched_link_check(&mut t, &link, now).unwrap_err();
        assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(t.grammar.is_some());

        // Due a re-probe: both go ahead and probe, the best-effort one too.
        let later = now + MASK_PROBE_REPROBE_AFTER;
        let mut t = strict();
        latched_link_check(&mut t, &link, later).unwrap();
        assert!(t.grammar.is_some());
        let mut t = soft();
        latched_link_check(&mut t, &link, later).unwrap();
        assert!(t.grammar.is_some(), "it re-probes");
        assert!(needs_mask_probe(true, true, &link));
    }

    /// Packed admission on a latched link: a best-effort task drops its
    /// grammar and runs unmasked; a strict one keeps it (it fails at its
    /// first masked step, as before); an expired latch drops nothing.
    #[test]
    fn a_best_effort_packed_task_admitted_on_a_latched_link_runs_unmasked() {
        let now = std::time::Instant::now();
        let mut link = MaskLink::default();
        let soft = || {
            GenerationTask::new("s", "p").with_grammar(
                cascadia_types::GrammarSpec::best_effort_json_schema(OK_ENUM),
            )
        };
        let mut t = soft();
        assert!(!drop_while_refused(&mut t, &link, now));
        let _ = link.on_probe_unanswered(now, &EngineError::Backend("silence".into()));
        let mut t = soft();
        assert!(drop_while_refused(&mut t, &link, now));
        assert_eq!(t.grammar, None);
        let mut strict = GenerationTask::new("j", "p").with_grammar(json_spec(OK_ENUM));
        assert!(!drop_while_refused(&mut strict, &link, now));
        assert!(strict.grammar.is_some());
        let mut t = soft();
        assert!(!drop_while_refused(
            &mut t,
            &link,
            now + MASK_PROBE_REPROBE_AFTER
        ));
        assert!(t.grammar.is_some());
    }

    /// A best-effort task re-probing an expired latch that goes unanswered
    /// again: it runs unmasked instead of failing, and the link latches
    /// again for the next tasks.
    #[test]
    fn a_best_effort_re_probe_that_goes_unanswered_runs_unmasked() {
        let now = std::time::Instant::now();
        let mut link = MaskLink::default();
        let _ = link.on_probe_unanswered(now, &EngineError::Backend("silence".into()));
        let later = now + MASK_PROBE_REPROBE_AFTER;
        let mut t = GenerationTask::new("s", "p").with_grammar(
            cascadia_types::GrammarSpec::best_effort_json_schema(OK_ENUM),
        );
        latched_link_check(&mut t, &link, later).unwrap();
        assert!(t.grammar.is_some());
        let _ = link.on_probe_unanswered(later, &EngineError::Backend("silence".into()));
        assert!(drop_while_refused(&mut t, &link, later));
        assert_eq!(t.grammar, None, "runs unmasked");
        assert!(link.refusal(later).is_some(), "latched again");
        // A strict task is still refused by it.
        let mut strict = GenerationTask::new("j", "p").with_grammar(json_spec(OK_ENUM));
        assert!(latched_link_check(&mut strict, &link, later).is_err());
    }

    /// While a stalled step's reply is still owed (no latch set), a
    /// best-effort grammar is dropped at submit, admission and packed
    /// admission, counted as `stage_unsupported`; a strict task gets the
    /// still-answering refusal.
    #[test]
    fn a_best_effort_task_runs_unmasked_while_a_reply_is_owed() {
        let reason = cascadia_metrics::UnenforcedReason::StageUnsupported;
        let count = || {
            cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
                .with_label_values(&[reason.as_str()])
                .get()
        };
        let soft = || {
            GenerationTask::new("s", "p").with_grammar(
                cascadia_types::GrammarSpec::best_effort_json_schema(OK_ENUM),
            )
        };
        let now = std::time::Instant::now();
        let link = MaskLink {
            reply_owed: true,
            ..MaskLink::default()
        };
        assert!(link.latched_at.is_none());
        let before = count();
        let mut t = soft();
        latched_link_check(&mut t, &link, now).unwrap();
        assert_eq!(t.grammar, None);
        assert!(count() > before);

        let mut t = soft();
        assert!(drop_while_refused(&mut t, &link, now));
        assert_eq!(t.grammar, None);

        let mut strict = GenerationTask::new("j", "p").with_grammar(json_spec(OK_ENUM));
        let err = latched_link_check(&mut strict, &link, now).unwrap_err();
        assert!(
            err.to_string().contains(STAGE_STILL_ANSWERING_MESSAGE),
            "{err}"
        );
        assert!(strict.grammar.is_some());
    }

    /// An acknowledged NACK is a stage failure on a chain that masks: the task
    /// fails as a lost batch, the link is not latched.
    #[tokio::test]
    async fn an_acknowledged_nack_fails_the_task_without_latching() {
        let (client, mut server) = loopback().await;
        server
            .send(&encode_token_reply(NACK_TOKEN, 5, true))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let got = recv_token_reply(
            &downstream,
            5,
            decode_budget(),
            true,
            &OwedAcks::default(),
            &mut false,
        )
        .await;
        assert!(
            matches!(got, Err(TokenWaitFailure::AckedNack(_))),
            "{got:?}"
        );
        let mut link = MaskLink::default();
        let now = std::time::Instant::now();
        let err = link.verdict(now, got).unwrap_err();
        assert!(matches!(err, EngineError::BatchAborted(_)), "{err:?}");
        assert!(link.refusal(now).is_none());
        assert!(link.acked);

        // An acknowledgement on an unmasked step is a desync, not a token.
        let (client, mut server) = loopback().await;
        server.send(&encode_token_reply(3, 6, true)).await.unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let got = recv_token_reply(
            &downstream,
            6,
            decode_budget(),
            false,
            &OwedAcks::default(),
            &mut false,
        )
        .await;
        assert!(matches!(got, Err(TokenWaitFailure::Other(_))), "{got:?}");
    }

    /// What a stage predating the mask does with one: read the lead and the
    /// hidden, reject the lead (today's decoder), and stay aligned so the next
    /// plain activation decodes. It never answers the masked step.
    #[tokio::test]
    async fn an_old_stage_rejects_a_masked_lead_after_reading_both_frames() {
        let words = ok_enum_words();
        for want_pos in [false, true] {
            let pos = want_pos.then_some(4);
            let (client, server) = loopback().await;
            let downstream = Arc::new(tokio::sync::Mutex::new(client));
            let upstream = Arc::new(tokio::sync::Mutex::new(server));
            send_hidden_frames(&downstream, 1, pos, Some(&words), f16_hidden(1))
                .await
                .unwrap();
            send_hidden_frames(&downstream, 2, pos, None, f16_hidden(2))
                .await
                .unwrap();
            let (lead, hid) = recv_hidden_frames(&upstream, want_pos).await.unwrap();
            assert!(hid.is_some(), "both frames of the masked step are consumed");
            assert!(decode_wire_lead(&lead, want_pos).is_err());
            let (lead, hid) = recv_hidden_frames(&upstream, want_pos).await.unwrap();
            assert_eq!(decode_wire_lead(&lead, want_pos).unwrap(), (2, pos));
            assert_eq!(hid.unwrap(), f16_hidden(2), "the stream stayed aligned");
        }
    }

    fn spec(first: bool, last: bool, layers: (u32, u32), total: u32) -> ShardSpec {
        ShardSpec {
            model_id: "m".into(),
            layer_start: layers.0,
            layer_end: layers.1,
            total_layers: total,
            device: "CPU".into(),
            is_first_stage: first,
            is_last_stage: last,
            tp_size: 1,
            tp_rank: 0,
        }
    }

    /// The middle's step exactly as `relay_middle_body` + `answer_upstream`
    /// run it: relay the mask, wait with the middle's own budget
    /// (`token_wait_budget`, as `wait_token` derives it), answer through
    /// `relay_downstream_answer` and `upstream_reply_frames`.
    async fn middle_step(
        mid_up: &Arc<tokio::sync::Mutex<ActivationServer>>,
        mid_down: &Arc<tokio::sync::Mutex<ActivationClient>>,
        seq_down: u32,
        mid_spec: &ShardSpec,
        link: &mut MaskLink,
    ) {
        let (lead, hid) = recv_hidden_frames(mid_up, false).await.unwrap();
        let (seq_up, _, mask) = decode_wire_lead_any(&lead, false).unwrap();
        let masked = mask.is_some();
        send_hidden_frames(mid_down, seq_down, None, mask.as_deref(), hid.unwrap())
            .await
            .unwrap();
        let budget = token_wait_budget(cascadia_transport::recv_timeout(), false, masked, mid_spec);
        let mut streak = 0;
        let reply = wait_token_reply(
            mid_down,
            seq_down,
            budget,
            masked,
            &OwedAcks::default(),
            &mut streak,
            link,
        )
        .await;
        if masked && proves_masking(&reply) {
            link.on_acked();
        }
        let (step, vouch) = relay_downstream_answer(reply, masked, link.acked);
        let frames = upstream_reply_frames(link, &step, seq_up, masked, vouch);
        let mut g = mid_up.lock().await;
        for f in &frames {
            g.send(f).await.unwrap();
        }
    }

    /// Head → middle → tail on loopback, each wait on its real budget. When
    /// the tail can't mask (it reads both frames and goes silent) on the
    /// chain's first masked step, the middle's shorter wait times out first
    /// and, with no evidence that the chain below masks, its plain NACK
    /// reaches the head inside the head's own deadline and latches. When the
    /// slow tail's acknowledged reply turns up later, the middle passes that
    /// evidence up with its next answer and the head's latch clears. Then the
    /// middle relays the mask and passes the tail's acknowledged token up
    /// acknowledged. (A stall once the chain below has acknowledged:
    /// `a_stall_below_a_proven_middle_is_not_an_upgrade`.)
    #[tokio::test]
    // The timeout knob is process-global: hold its lock for the whole wait.
    #[allow(clippy::await_holding_lock)]
    async fn a_middle_relays_the_mask_and_the_acknowledgement() {
        let owed_none = OwedAcks::default();
        let words = ok_enum_words();
        let w = test_factory().mask_width();
        let (head_c, mid_s) = loopback().await;
        let (mid_c, tail_s) = loopback().await;
        let head_down = Arc::new(tokio::sync::Mutex::new(head_c));
        let mid_up = Arc::new(tokio::sync::Mutex::new(mid_s));
        let mid_down = Arc::new(tokio::sync::Mutex::new(mid_c));
        let tail_up = Arc::new(tokio::sync::Mutex::new(tail_s));
        let head_spec = spec(true, false, (0, 8), 32);
        let mid_spec = spec(false, false, (8, 16), 32);
        let mut head_link = MaskLink::default();
        let mut mid_link = MaskLink::default();
        let mut head_streak = 0;

        // 1. A tail that can't answer (reads the step, never replies), on
        // the chain's first masked step: no stage has evidence yet.
        send_hidden_frames(&head_down, 1, None, Some(&words), f16_hidden(1))
            .await
            .unwrap();
        let (reply, tail_seq) = {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(2);
            let head_budget =
                token_wait_budget(cascadia_transport::recv_timeout(), false, true, &head_spec);
            let mid_budget =
                token_wait_budget(cascadia_transport::recv_timeout(), false, true, &mid_spec);
            assert!(mid_budget < head_budget, "{mid_budget:?} {head_budget:?}");
            let slow_tail = async {
                let (lead, hid) = recv_hidden_frames(&tail_up, false).await.unwrap();
                assert!(hid.is_some());
                decode_wire_lead_any(&lead, false).unwrap().0
            };
            let (tail_seq, _, reply) = tokio::join!(
                slow_tail,
                middle_step(&mid_up, &mid_down, 11, &mid_spec, &mut mid_link),
                wait_token_reply(
                    &head_down,
                    1,
                    head_budget,
                    true,
                    &owed_none,
                    &mut head_streak,
                    &mut head_link
                )
            );
            cascadia_transport::set_activation_timeout_secs(0);
            (reply, tail_seq)
        };
        assert!(
            matches!(reply, Err(TokenWaitFailure::NoAck(_))),
            "the middle's NACK, not the head's own timeout: {reply:?}"
        );
        let err = head_link
            .verdict(std::time::Instant::now(), reply)
            .unwrap_err();
        assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(head_link.refusal(std::time::Instant::now()).is_some());

        // 2. The slow tail answers step 1 late (acknowledged), then a plain
        // step flows through; the middle discards the late reply, and its next
        // answer carries the evidence up. The head discards it as stale and
        // unlatches.
        tail_up
            .lock()
            .await
            .send(&relay_reply_frame(&Ok(b'"' as i32), tail_seq, true))
            .await
            .unwrap();
        send_hidden_frames(&head_down, 2, None, None, f16_hidden(2))
            .await
            .unwrap();
        let tail = {
            let tail_up = tail_up.clone();
            tokio::spawn(async move {
                let (lead, _) = recv_hidden_frames(&tail_up, false).await.unwrap();
                let (seq, _, mask) = decode_wire_lead_any(&lead, false).unwrap();
                assert!(mask.is_none());
                let frame = relay_reply_frame(&Ok(42), seq, false);
                tail_up.lock().await.send(&frame).await.unwrap();
            })
        };
        middle_step(&mid_up, &mid_down, 12, &mid_spec, &mut mid_link).await;
        tail.await.unwrap();
        let reply = wait_token_reply(
            &head_down,
            2,
            decode_budget(),
            false,
            &OwedAcks::default(),
            &mut head_streak,
            &mut head_link,
        )
        .await;
        assert_eq!(reply.unwrap(), 42, "the plain step's own token");
        assert!(
            head_link.refusal(std::time::Instant::now()).is_none(),
            "the evidence from below cleared the head's latch"
        );
        assert_eq!(head_streak, 0);
        // 3. A tail that masks: the middle relays the mask and passes the
        // acknowledged token up acknowledged.
        send_hidden_frames(&head_down, 3, None, Some(&words), f16_hidden(3))
            .await
            .unwrap();
        let tail = {
            let tail_up = tail_up.clone();
            tokio::spawn(async move {
                let (lead, _) = recv_hidden_frames(&tail_up, false).await.unwrap();
                let (seq, _, mask) = decode_wire_lead_any(&lead, false).unwrap();
                assert!(mask.is_some(), "the middle forwarded the mask");
                let (out, shape) = rows(&[bad_then(w, b'"')]);
                let step = tail_pick(&out, &shape, mask.as_deref());
                let frame = relay_reply_frame(&step, seq, true);
                tail_up.lock().await.send(&frame).await.unwrap();
            })
        };
        middle_step(&mid_up, &mid_down, 13, &mid_spec, &mut mid_link).await;
        tail.await.unwrap();
        let budget = token_wait_budget(decode_budget(), false, true, &head_spec);
        let reply = wait_token_reply(
            &head_down,
            3,
            budget,
            true,
            &OwedAcks::default(),
            &mut head_streak,
            &mut head_link,
        )
        .await;
        assert_eq!(
            head_link.verdict(std::time::Instant::now(), reply).unwrap(),
            b'"' as i32
        );
    }

    /// A tail that proved it masks, then stalls on a masked step (a hung
    /// device): the head fails the step with its timeout and latches
    /// nothing; once the tail answers again (late, then the next step) the
    /// next masked step is served. A reply without the acknowledgement
    /// still latches, evidence or not. (Silence on a link without evidence
    /// latches: `an_unacknowledged_masked_reply_latches_the_link`'s last
    /// case.)
    #[tokio::test]
    // The timeout knob is process-global: hold its lock for the whole wait.
    #[allow(clippy::await_holding_lock)]
    async fn a_stall_on_a_proven_link_is_the_timeout_not_an_upgrade() {
        let owed_none = OwedAcks::default();
        let words = ok_enum_words();
        let w = test_factory().mask_width();
        let logits = rows(&[bad_then(w, b'"')]);
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        let mut link = MaskLink::default();
        let mut recv = MaskRecvCache::default();
        let mut streak = 0;
        let (head, _) = tokio::join!(
            masked_exchange(
                &downstream,
                1,
                None,
                &words,
                f16_hidden(1),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut link,
            ),
            tail_step(&upstream, &mut recv, &logits)
        );
        assert_eq!(head.unwrap(), b'"' as i32);
        assert!(link.acked);

        let (head, stalled) = {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(1);
            let r = tokio::join!(
                masked_exchange(
                    &downstream,
                    2,
                    None,
                    &words,
                    f16_hidden(2),
                    decode_budget(),
                    &owed_none,
                    &mut streak,
                    &mut link,
                ),
                async {
                    // The tail reads the step (a repeat marker) and stalls.
                    let (lead, hid) = recv_hidden_frames(&upstream, false).await.unwrap();
                    decode_upstream_step(&lead, &hid.unwrap(), false, &mut recv)
                        .unwrap()
                        .seq
                }
            );
            cascadia_transport::set_activation_timeout_secs(0);
            r
        };
        let err = head.unwrap_err();
        assert!(!err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(link.acked, "the evidence stays");
        // Its reply is owed: a JSON request is refused at once (retryable,
        // no upgrade text, no latch) instead of waiting out the masked budget
        // again on a hung stage.
        drain_late_replies(&downstream, &OwedAcks::default(), &mut link).await;
        let now = std::time::Instant::now();
        let refused = link
            .refusal(now)
            .expect("refused fast while the reply is owed");
        assert!(
            !refused.to_string().contains(MASK_UPGRADE_ERROR),
            "{refused}"
        );

        upstream
            .lock()
            .await
            .send(&relay_reply_frame(&Ok(b'"' as i32), stalled, true))
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        drain_late_replies(&downstream, &OwedAcks::default(), &mut link).await;
        assert!(
            link.refusal(std::time::Instant::now()).is_none(),
            "the late reply arrived: admitted again"
        );
        let (head, _) = tokio::join!(
            masked_exchange(
                &downstream,
                3,
                None,
                &words,
                f16_hidden(3),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut link,
            ),
            tail_step(&upstream, &mut recv, &logits)
        );
        assert_eq!(head.unwrap(), b'"' as i32);

        let plain: Result<i32, _> = Err(TokenWaitFailure::NoAck(EngineError::Backend(
            "a plain reply".into(),
        )));
        let err = link.verdict(now, plain).unwrap_err();
        assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(link.refusal(now).is_some());
    }

    /// A stalled masked step's late reply, read by a control-ack wait instead
    /// (an ABORT after a failed warm-resumed step): the stage reading it
    /// skips the reply on the way to the ack. Acks come in order after
    /// replies, so that read settles the owed reply: the next JSON request is
    /// admitted and served, not refused as still answering. `middle`: the
    /// stage above the tail is a middle (it relays the ABORT below); else the
    /// head. `above` is that stage's link to the tail.
    #[cfg(feature = "kv_coord")]
    #[allow(clippy::await_holding_lock)]
    async fn a_control_ack_settles_an_owed_reply(middle: bool) {
        let owed_none = OwedAcks::default();
        let words = ok_enum_words();
        let w = test_factory().mask_width();
        let logits = rows(&[bad_then(w, b'"')]);
        let (head_down, mid_up, mid_down, tail_up) = three_stage_pipe().await;
        let (mut head_link, mut above) = (MaskLink::default(), MaskLink::default());
        let (mut mid_recv, mut tail_recv) = (MaskRecvCache::default(), MaskRecvCache::default());
        let mut streak = 0;

        // 1. Served: the link proves it masks.
        let head = if middle {
            tokio::join!(
                masked_exchange(
                    &head_down,
                    1,
                    None,
                    &words,
                    f16_hidden(1),
                    decode_budget(),
                    &owed_none,
                    &mut streak,
                    &mut head_link,
                ),
                cached_middle_step(&mid_up, &mid_down, 11, &mut mid_recv, &mut above, false),
                tail_step(&tail_up, &mut tail_recv, &logits)
            )
            .0
        } else {
            tokio::join!(
                masked_exchange(
                    &mid_down,
                    1,
                    None,
                    &words,
                    f16_hidden(1),
                    decode_budget(),
                    &owed_none,
                    &mut streak,
                    &mut above,
                ),
                tail_step(&tail_up, &mut tail_recv, &logits)
            )
            .0
        };
        assert_eq!(head.unwrap(), b'"' as i32);

        // 2. The tail reads the next step and stalls.
        let stalled_tail = async {
            let (lead, hid) = recv_hidden_frames(&tail_up, false).await.unwrap();
            decode_upstream_step(&lead, &hid.unwrap(), false, &mut tail_recv)
                .unwrap()
                .seq
        };
        let stalled = {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(1);
            let stalled = if middle {
                tokio::join!(
                    masked_exchange(
                        &head_down,
                        2,
                        None,
                        &words,
                        f16_hidden(2),
                        Duration::from_secs(4),
                        &owed_none,
                        &mut streak,
                        &mut head_link,
                    ),
                    cached_middle_step(&mid_up, &mid_down, 12, &mut mid_recv, &mut above, false),
                    stalled_tail
                )
                .2
            } else {
                tokio::join!(
                    masked_exchange(
                        &mid_down,
                        2,
                        None,
                        &words,
                        f16_hidden(2),
                        decode_budget(),
                        &owed_none,
                        &mut streak,
                        &mut above,
                    ),
                    stalled_tail
                )
                .1
            };
            cascadia_transport::set_activation_timeout_secs(0);
            stalled
        };
        assert!(above.reply_owed, "the stage above the tail owes its reply");
        assert!(above.refusal(std::time::Instant::now()).is_some());

        // 3. The ABORT: the tail answers the late reply, then the ack; the
        // stage above it reads both through its control-ack wait.
        let abort = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_ABORT]);
        mid_down.lock().await.send(&abort).await.unwrap();
        let (lead, hid) = recv_hidden_frames(&tail_up, false).await.unwrap();
        assert!(hid.is_none());
        assert_eq!(lead.data, vec![OPCODE_ABORT]);
        {
            let mut g = tail_up.lock().await;
            g.send(&relay_reply_frame(&Ok(b'"' as i32), stalled, true))
                .await
                .unwrap();
            g.send(&WireTensor::new(
                WireDType::I8,
                [1, 1, 1],
                vec![OPCODE_ABORT_ACK],
            ))
            .await
            .unwrap();
        }
        let (ack, seen) = {
            let mut g = mid_down.lock().await;
            read_control_ack(&mut g, Duration::from_secs(5), "ABORT").await
        };
        settle_control_ack(&mut above, seen);
        let ack = ack.unwrap();
        assert_eq!(ack.data, vec![OPCODE_ABORT_ACK]);
        assert!(
            above.refusal(std::time::Instant::now()).is_none(),
            "the control read consumed the late reply: admitted again"
        );

        // 4. The next JSON request is served.
        let head = if middle {
            tokio::join!(
                masked_exchange(
                    &head_down,
                    3,
                    None,
                    &words,
                    f16_hidden(3),
                    decode_budget(),
                    &owed_none,
                    &mut streak,
                    &mut head_link,
                ),
                cached_middle_step(&mid_up, &mid_down, 13, &mut mid_recv, &mut above, false),
                tail_step(&tail_up, &mut tail_recv, &logits)
            )
            .0
        } else {
            tokio::join!(
                masked_exchange(
                    &mid_down,
                    3,
                    None,
                    &words,
                    f16_hidden(3),
                    decode_budget(),
                    &owed_none,
                    &mut streak,
                    &mut above,
                ),
                tail_step(&tail_up, &mut tail_recv, &logits)
            )
            .0
        };
        assert_eq!(head.unwrap(), b'"' as i32);
    }

    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_control_ack_at_the_head_settles_an_owed_reply() {
        a_control_ack_settles_an_owed_reply(false).await;
    }

    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_control_ack_at_a_middle_settles_an_owed_reply() {
        a_control_ack_settles_an_owed_reply(true).await;
    }

    /// Head → middle → tail, all new: the tail proves it masks, then stalls.
    /// The middle's shorter wait runs out first; with its own evidence that
    /// the chain below masks it answers an acknowledged NACK, so the head
    /// fails the step without latching, and once the tail answers again the
    /// next masked step is served. (A middle without that evidence answers
    /// a plain NACK and the head latches:
    /// `a_middle_relays_the_mask_and_the_acknowledgement`.)
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn a_stall_below_a_proven_middle_is_not_an_upgrade() {
        let owed_none = OwedAcks::default();
        let words = ok_enum_words();
        let w = test_factory().mask_width();
        let logits = rows(&[bad_then(w, b'"')]);
        let (head_down, mid_up, mid_down, tail_up) = three_stage_pipe().await;
        let (mut head_link, mut mid_link) = (MaskLink::default(), MaskLink::default());
        let (mut mid_recv, mut tail_recv) = (MaskRecvCache::default(), MaskRecvCache::default());
        let mut streak = 0;
        let (head, _, _) = tokio::join!(
            masked_exchange(
                &head_down,
                1,
                None,
                &words,
                f16_hidden(1),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut head_link,
            ),
            cached_middle_step(&mid_up, &mid_down, 11, &mut mid_recv, &mut mid_link, false),
            tail_step(&tail_up, &mut tail_recv, &logits)
        );
        assert_eq!(head.unwrap(), b'"' as i32);

        let (head, _, stalled) = {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(1);
            let r = tokio::join!(
                masked_exchange(
                    &head_down,
                    2,
                    None,
                    &words,
                    f16_hidden(2),
                    Duration::from_secs(4),
                    &owed_none,
                    &mut streak,
                    &mut head_link,
                ),
                cached_middle_step(&mid_up, &mid_down, 12, &mut mid_recv, &mut mid_link, false),
                async {
                    // The tail reads the step (a repeat marker) and stalls.
                    let (lead, hid) = recv_hidden_frames(&tail_up, false).await.unwrap();
                    decode_upstream_step(&lead, &hid.unwrap(), false, &mut tail_recv)
                        .unwrap()
                        .seq
                }
            );
            cascadia_transport::set_activation_timeout_secs(0);
            r
        };
        let err = head.unwrap_err();
        assert!(!err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(
            err.to_string().contains(STAGE_STEP_FAILED_MESSAGE),
            "the middle's acknowledged NACK: {err}"
        );
        let now = std::time::Instant::now();
        assert!(head_link.refusal(now).is_none(), "no latch: {err}");

        // The next JSON request comes while the tail's reply is still owed:
        // the middle refuses it at once (acknowledged, so the head doesn't
        // latch) and sends nothing down.
        let (head, _, nothing_down) = {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(1);
            let r = tokio::join!(
                masked_exchange(
                    &head_down,
                    3,
                    None,
                    &words,
                    f16_hidden(3),
                    Duration::from_secs(4),
                    &owed_none,
                    &mut streak,
                    &mut head_link,
                ),
                cached_middle_step(&mid_up, &mid_down, 13, &mut mid_recv, &mut mid_link, false),
                async {
                    tokio::time::timeout(
                        Duration::from_millis(300),
                        recv_hidden_frames(&tail_up, false),
                    )
                    .await
                    .is_err()
                }
            );
            cascadia_transport::set_activation_timeout_secs(0);
            r
        };
        assert!(nothing_down, "no step went down while a reply is owed");
        let err = head.unwrap_err();
        assert!(!err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(
            err.to_string().contains(STAGE_STEP_FAILED_MESSAGE),
            "the middle's acknowledged NACK: {err}"
        );
        assert!(
            head_link.refusal(std::time::Instant::now()).is_none(),
            "no latch: {err}"
        );

        tail_up
            .lock()
            .await
            .send(&relay_reply_frame(&Ok(b'"' as i32), stalled, true))
            .await
            .unwrap();
        let (head, _, _) = tokio::join!(
            masked_exchange(
                &head_down,
                4,
                None,
                &words,
                f16_hidden(4),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut head_link,
            ),
            cached_middle_step(&mid_up, &mid_down, 14, &mut mid_recv, &mut mid_link, false),
            tail_step(&tail_up, &mut tail_recv, &logits)
        );
        assert_eq!(head.unwrap(), b'"' as i32);
        assert!(head_link.refusal(std::time::Instant::now()).is_none());
    }

    /// A masked step's late reply still in the socket when the head sends a
    /// kv-coord control frame (RESTORE here) is skipped by the control-ack
    /// read — never taken as the ack — and the plain step after it gets its
    /// own token, not the previous step's. The skipped acknowledged reply
    /// proves the tail masks.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn a_late_masked_reply_before_a_restore_does_not_shift_the_link() {
        const RESTORE: u8 = 3;
        const RESTORE_ACK: u8 = 4;
        let words = ok_enum_words();
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        let mut link = MaskLink::default();

        // Masked step 1 times out at the head...
        send_hidden_frames(&downstream, 1, None, Some(&words), f16_hidden(1))
            .await
            .unwrap();
        let got = {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(1);
            let got = recv_token_reply(
                &downstream,
                1,
                decode_budget(),
                true,
                &OwedAcks::default(),
                &mut false,
            )
            .await;
            cascadia_transport::set_activation_timeout_secs(0);
            got
        };
        assert!(link.verdict(std::time::Instant::now(), got).is_err());
        // ...and the slow tail answers it late.
        let (lead, _) = recv_hidden_frames(&upstream, false).await.unwrap();
        let (seq, _, _) = decode_wire_lead_any(&lead, false).unwrap();
        upstream
            .lock()
            .await
            .send(&relay_reply_frame(&Ok(b'"' as i32), seq, true))
            .await
            .unwrap();

        // The next request warm-resumes: RESTORE, then its ack.
        let restore = WireTensor::new(WireDType::I8, [1, 1, 9], {
            let mut d = vec![RESTORE];
            d.extend_from_slice(&7u64.to_le_bytes());
            d
        });
        downstream.lock().await.send(&restore).await.unwrap();
        let (ctrl, _) = upstream.lock().await.recv().await.unwrap();
        assert_eq!(ctrl, restore);
        upstream
            .lock()
            .await
            .send(&WireTensor::new(
                WireDType::I8,
                [1, 1, 2],
                vec![RESTORE_ACK, 1],
            ))
            .await
            .unwrap();
        let (ack, seen) = {
            let mut g = downstream.lock().await;
            read_control_ack(&mut g, Duration::from_secs(5), "RESTORE").await
        };
        let ack = ack.unwrap();
        assert_eq!(
            ack.data,
            vec![RESTORE_ACK, 1],
            "the ack, not the late token"
        );
        assert!(seen.stale_ack, "the skipped late reply was acknowledged");
        link.on_acked();
        assert!(link.refusal(std::time::Instant::now()).is_none());

        // The plain step after it gets its own token.
        send_hidden_frames(&downstream, 2, None, None, f16_hidden(2))
            .await
            .unwrap();
        let (lead, _) = recv_hidden_frames(&upstream, false).await.unwrap();
        let (seq, _, mask) = decode_wire_lead_any(&lead, false).unwrap();
        assert!(mask.is_none());
        upstream
            .lock()
            .await
            .send(&relay_reply_frame(&Ok(42), seq, false))
            .await
            .unwrap();
        let tok = recv_token_reply(
            &downstream,
            2,
            decode_budget(),
            false,
            &OwedAcks::default(),
            &mut false,
        )
        .await
        .unwrap();
        assert_eq!(tok, 42);

        // A silent downstream still times the control read out.
        let (ack, _) = {
            let mut g = downstream.lock().await;
            read_control_ack(&mut g, Duration::from_millis(200), "ABORT").await
        };
        assert!(ack.unwrap_err().to_string().contains("ABORT ack timed out"));
    }

    /// The middle's masked wait is never zero, always strictly less than its
    /// upstream's, falls with every stage down the chain, and keeps about
    /// half the budget even with one layer below — at the real budgets.
    #[test]
    fn a_middle_waits_less_than_its_upstream_on_a_masked_step() {
        use std::time::Duration;
        for base in [Duration::from_secs(60), Duration::from_secs(120)] {
            for prefill in [false, true] {
                let head = token_wait_budget(base, prefill, true, &spec(true, false, (0, 8), 32));
                assert_eq!(
                    head,
                    token_recv_deadline(base, prefill),
                    "the head waits in full"
                );
                // Four stages over 32 layers: head 0..8, middles 8..16 and 16..24.
                let m1 = token_wait_budget(base, prefill, true, &spec(false, false, (8, 16), 32));
                let m2 = token_wait_budget(base, prefill, true, &spec(false, false, (16, 24), 32));
                assert!(m2 < m1 && m1 < head, "{head:?} {m1:?} {m2:?}");
                assert!(head - m1 >= Duration::from_secs(10), "{head:?} {m1:?}");
                assert!(m1 - m2 >= Duration::from_secs(5), "{m1:?} {m2:?}");
                // One layer of 40 below, and none below at all.
                for (layers, total) in [((8, 39), 40), ((8, 40), 40)] {
                    let m =
                        token_wait_budget(base, prefill, true, &spec(false, false, layers, total));
                    assert!(m < head && m >= head / 2, "{layers:?}: {m:?} of {head:?}");
                }
                // Plain steps keep the full budget on every stage.
                assert_eq!(
                    token_wait_budget(base, prefill, false, &spec(false, false, (8, 16), 32)),
                    token_recv_deadline(base, prefill)
                );
            }
        }
        // Without layer geometry the first layer still orders the chain.
        let b = Duration::from_secs(60);
        let a = masked_relay_budget(b, 8, 0, 0);
        let c = masked_relay_budget(b, 16, 0, 0);
        assert!(c < a && a < b && !c.is_zero(), "{a:?} {c:?}");
        assert!(masked_relay_budget(b, 0, 0, 0) < b);
    }

    /// `wait_token_reply`, the engine's wait: a discarded acknowledged reply
    /// clears the latch; only a plain step's silence moves the streak; a late control ack that
    /// is owed is skipped instead of failing the step.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn the_engine_wait_learns_from_late_replies_and_skips_late_control_acks() {
        let (client, mut server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        owe_control_ack(&owed, OPCODE_RESTORE_ACK);
        let mut link = MaskLink::default();
        let _ = link.on_unacked(std::time::Instant::now(), &EngineError::Backend("x".into()));
        let mut streak = 2;
        server.send(&encode_token_reply(7, 4, true)).await.unwrap();
        server
            .send(&WireTensor::new(
                WireDType::I8,
                [1, 1, 2],
                vec![OPCODE_RESTORE_ACK, 1],
            ))
            .await
            .unwrap();
        server
            .send(&encode_token_reply(42, 5, false))
            .await
            .unwrap();
        let tok = wait_token_reply(
            &downstream,
            5,
            decode_budget(),
            false,
            &owed,
            &mut streak,
            &mut link,
        )
        .await
        .unwrap();
        assert_eq!(tok, 42);
        assert!(lock_owed(&owed).is_empty(), "the owed ack was read");
        assert!(link.refusal(std::time::Instant::now()).is_none());
        assert_eq!(streak, 0);

        let got = {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(1);
            let got = wait_token_reply(
                &downstream,
                6,
                decode_budget(),
                false,
                &OwedAcks::default(),
                &mut streak,
                &mut link,
            )
            .await;
            cascadia_transport::set_activation_timeout_secs(0);
            got
        };
        assert!(matches!(got, Err(TokenWaitFailure::TimedOut(_))), "{got:?}");
        assert_eq!(streak, 1);
    }

    /// A stage's own failure before it reached its downstream: the tail
    /// vouches for itself (it applies the mask), a middle vouches for nothing,
    /// so its NACK goes up plain and the head never takes it as proof that the
    /// chain below masks. The middle then owes the step a late acknowledgement.
    #[test]
    fn a_middle_failing_before_its_downstream_nacks_plain() {
        let e = || EngineError::Backend("x".into());
        let (step, vouch) = own_failure_answer::<i32>(e(), true);
        assert!(
            step.is_err() && vouch,
            "the tail acknowledges its own failure"
        );
        let (step, vouch) = own_failure_answer::<i32>(e(), false);
        assert!(
            step.is_err() && !vouch,
            "a middle can't vouch for the chain below"
        );

        let mut link = MaskLink::default();
        let frames = upstream_reply_frames(&mut link, &step, 9, true, vouch);
        assert_eq!(frames.len(), 1);
        assert_eq!(
            decode_token_reply(&frames[0]).unwrap(),
            (NACK_TOKEN, 9, false),
            "a plain NACK"
        );
    }

    /// The vouch a relay stage passes to [`own_failure_answer`], as the
    /// middle's and the tail's call sites compute it (`is_last_stage ||
    /// mask_link.acked`): the tail always vouches; a middle vouches only once
    /// its downstream has acknowledged a masked step. Only a vouched masked
    /// failure goes up as an acknowledged NACK.
    #[test]
    fn a_middle_vouches_for_its_own_failure_once_its_chain_has_masked() {
        let e = || EngineError::Backend("x".into());
        let vouch_at = |tail: bool, link: &MaskLink| tail || link.acked;
        let fresh = MaskLink::default();
        let mut masked_below = MaskLink::default();
        masked_below.on_acked();
        assert!(masked_below.acked);

        // (stage is the tail, its link, expected acknowledgement)
        let cases = [
            (true, &fresh, true, "the tail"),
            (
                false,
                &fresh,
                false,
                "a middle whose chain never acknowledged",
            ),
            (
                false,
                &masked_below,
                true,
                "a middle whose chain has acknowledged",
            ),
        ];
        for (tail, link, want, who) in cases {
            let (step, vouch) = own_failure_answer::<i32>(e(), vouch_at(tail, link));
            assert!(step.is_err(), "{who}");
            assert_eq!(vouch, want, "{who}");

            let mut wire = MaskLink::default();
            let frames = upstream_reply_frames(&mut wire, &step, 9, true, vouch);
            assert_eq!(
                frames,
                vec![encode_token_reply(NACK_TOKEN, 9, want)],
                "{who}: the NACK shape"
            );
            assert_eq!(
                decode_token_reply(&frames[0]).unwrap(),
                (NACK_TOKEN, 9, want),
                "{who}"
            );
        }
    }

    /// A relay's answer to a masked step: an acknowledged reply from below
    /// is acknowledged upward; a reply without the acknowledgement never is.
    /// Silence or a dead or desynced downstream is acknowledged only when the
    /// chain below has acknowledged a mask on this link (a stall or a drop);
    /// otherwise it is no proof the stage below masks.
    #[test]
    fn a_relay_acknowledges_only_what_the_stage_below_acknowledged() {
        let e = || EngineError::Backend("x".into());
        // (reply, the chain below acknowledged a mask before, acknowledged)
        let cases: [(Result<i32, TokenWaitFailure>, bool, bool); 10] = [
            (Ok(3), false, true),
            (Err(TokenWaitFailure::AckedNack(e())), false, true),
            (Err(TokenWaitFailure::NoAck(e())), false, false),
            (Err(TokenWaitFailure::TimedOut(e())), false, false),
            (Err(TokenWaitFailure::Other(e())), false, false),
            (Ok(3), true, true),
            (Err(TokenWaitFailure::AckedNack(e())), true, true),
            (Err(TokenWaitFailure::NoAck(e())), true, false),
            (Err(TokenWaitFailure::TimedOut(e())), true, true),
            (Err(TokenWaitFailure::Other(e())), true, true),
        ];
        for (reply, proven, want) in cases {
            let label = format!("{reply:?}/{proven}");
            assert_eq!(
                relay_downstream_answer(reply, true, proven).1,
                want,
                "{label}"
            );
        }
        // Plain steps pass the outcome through untouched.
        let (step, _) =
            relay_downstream_answer(Err::<i32, _>(TokenWaitFailure::Other(e())), false, false);
        assert!(step.is_err());

        // What goes up the wire: acknowledged only on a vouched masked step,
        // and a plain NACK records the debt that later evidence repays.
        let mut link = MaskLink::default();
        let frames = upstream_reply_frames(&mut link, &Err(e()), 9, true, false);
        assert_eq!(frames, vec![encode_token_with_seq(NACK_TOKEN, 9)]);
        assert_eq!(
            upstream_reply_frames(&mut link, &Ok(5), 10, false, true),
            vec![encode_token_with_seq(5, 10)],
            "no evidence yet"
        );
        link.on_acked();
        assert_eq!(
            upstream_reply_frames(&mut link, &Ok(5), 11, false, true),
            vec![
                encode_token_reply(NACK_TOKEN, 9, true),
                encode_token_with_seq(5, 11)
            ]
        );
        assert_eq!(
            upstream_reply_frames(&mut link, &Ok(6), 12, true, true),
            vec![encode_token_reply(6, 12, true)],
            "the debt is paid once"
        );
    }

    fn active_task(prompt_len: usize, grammar: Option<GrammarMask>) -> ActiveTask {
        ActiveTask {
            task: GenerationTask::new("t", "p"),
            prompt_ids: (0..prompt_len as i64).collect(),
            generated: Vec::new(),
            emitted: Vec::new(),
            prefilled: true,
            last_token: 0,
            warm_prefix: 0,
            resume_seed_len: 0,
            started: std::time::Instant::now(),
            t_alpha_compute: std::time::Duration::ZERO,
            t_wire: std::time::Duration::ZERO,
            t_prefill: std::time::Duration::ZERO,
            #[cfg(feature = "kv_coord")]
            acks_owed_at_start: false,
            grammar,
            warm_unconfirmed: false,
        }
    }

    #[test]
    fn a_failed_first_masked_step_after_restore_aborts_the_chain_once() {
        let mut t = active_task(4, Some(test_mask(OK_ENUM, "")));
        t.warm_unconfirmed = true;
        assert!(warm_abort_needed(Some(&mut t), false));
        assert!(!warm_abort_needed(Some(&mut t), false), "once per task");
        t.warm_unconfirmed = true;
        assert!(
            !warm_abort_needed(Some(&mut t), true),
            "a success confirms the warm chain"
        );
        assert!(!t.warm_unconfirmed);
        let mut cold = active_task(4, Some(test_mask(OK_ENUM, "")));
        assert!(!warm_abort_needed(Some(&mut cold), false));
        assert!(!warm_abort_needed(None, false));
    }

    /// The head's mask choice (`step_mask_words`) and its masked exchange
    /// (`masked_exchange`), as `exchange_downstream` runs them.
    #[tokio::test]
    async fn the_head_masks_only_the_picking_row_and_exchanges_it() {
        let gf = structured::LazyGrammarFactory::ready(Ok(test_factory()));
        let now = std::time::Instant::now();
        let link = MaskLink::default();
        let mut plain = active_task(4, None);
        assert_eq!(
            step_mask_words(Some(&mut plain), &gf, &link, 3, now).unwrap(),
            None
        );
        assert_eq!(step_mask_words(None, &gf, &link, 3, now).unwrap(), None);
        let mut json = active_task(4, Some(test_mask(OK_ENUM, "")));
        assert_eq!(
            step_mask_words(Some(&mut json), &gf, &link, 2, now).unwrap(),
            None
        );
        let words = step_mask_words(Some(&mut json), &gf, &link, 3, now)
            .unwrap()
            .expect("the last prompt row is masked");
        assert_eq!(words, ok_enum_words());
        let mut latched = MaskLink::default();
        let _ = latched.on_unacked(now, &EngineError::Backend("x".into()));
        assert!(step_mask_words(Some(&mut json), &gf, &latched, 3, now).is_err());
        let none = structured::LazyGrammarFactory::unavailable("no tokenizer");
        assert!(step_mask_words(Some(&mut json), &none, &link, 3, now).is_err());

        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        let tail = {
            let upstream = upstream.clone();
            tokio::spawn(async move {
                let (lead, _) = recv_hidden_frames(&upstream, false).await.unwrap();
                let (seq, _, mask) = decode_wire_lead_any(&lead, false).unwrap();
                let w = test_factory().mask_width();
                let (out, shape) = rows(&[bad_then(w, b'"')]);
                let step = tail_pick(&out, &shape, mask.as_deref());
                let frame = relay_reply_frame(&step, seq, true);
                upstream.lock().await.send(&frame).await.unwrap();
            })
        };
        let mut link = MaskLink::default();
        let mut streak = 0;
        let tok = masked_exchange(
            &downstream,
            1,
            None,
            &words,
            f16_hidden(1),
            decode_budget(),
            &OwedAcks::default(),
            &mut streak,
            &mut link,
        )
        .await
        .unwrap();
        tail.await.unwrap();
        assert_eq!(tok, b'"' as i32);
        assert!(link.acked);
    }

    /// `packed_step_masks`, as the packed head runs it: a mask for the grammar
    /// slot's sampled row only; a latched link or a dead end hands the slot
    /// back to fail alone (its error chunk via `packed_slot_error_chunk`).
    #[test]
    fn packed_masks_cover_grammar_rows_and_fail_unmaskable_slots_alone() {
        let width: Result<usize, String> = Ok(test_factory().mask_width());
        let mut slots = vec![
            Some(packed_slot(Some(test_mask(OK_ENUM, "")))),
            Some(packed_slot(None)),
        ];
        let (masks, failed) = packed_step_masks(&mut slots, &[(0, 0), (1, 1)], 3, &width, false);
        assert!(failed.is_empty());
        assert_eq!(masks, Some(vec![Some(ok_enum_words()), None, None]));
        // Only plain slots sampled: today's plan.
        let (masks, _) = packed_step_masks(&mut slots, &[(1, 1)], 3, &width, false);
        assert_eq!(masks, None);
        // Latched: the grammar slot fails with the upgrade error, alone.
        let (masks, failed) = packed_step_masks(&mut slots, &[(0, 0), (1, 1)], 3, &width, true);
        assert_eq!(masks, None);
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].0, 0);
        assert_eq!(
            failed[0].1.to_string(),
            EngineError::Backend(MASK_UPGRADE_ERROR.into()).to_string()
        );
        let (id, chunk) = packed_slot_error_chunk(slots[0].take().unwrap(), &failed[0].1);
        assert_eq!(id, chunk.task_id);
        assert!(chunk.error.unwrap().contains(MASK_UPGRADE_ERROR));
        // A dead end fails its slot too.
        let mut slots = vec![Some(packed_slot(Some(test_mask(OK_ENUM, "\"ok\""))))];
        let narrow: Result<usize, String> = Ok(256);
        let (masks, failed) = packed_step_masks(&mut slots, &[(0, 0)], 1, &narrow, false);
        assert!(masks.is_none() && failed.len() == 1);
    }

    /// A best-effort slot admitted before the latch tripped (a second
    /// forced request in the same packed step, whose probe went unanswered)
    /// is not failed by the latch: its grammar is dropped and its row goes
    /// unmasked. A strict slot still fails with the upgrade error.
    #[test]
    fn a_latched_link_drops_a_best_effort_slots_grammar_instead_of_failing_it() {
        let width: Result<usize, String> = Ok(test_factory().mask_width());
        let mut soft = packed_slot(Some(test_mask(OK_ENUM, "")));
        soft.task.grammar = Some(cascadia_types::GrammarSpec::best_effort_json_schema(
            OK_ENUM,
        ));
        let dropped = soft.task.grammar_dropped.clone();
        let mut strict = packed_slot(Some(test_mask(OK_ENUM, "")));
        strict.task.grammar = Some(cascadia_types::GrammarSpec::json_schema(OK_ENUM));
        let mut slots = vec![Some(soft), Some(strict)];
        let (masks, failed) = packed_step_masks(&mut slots, &[(0, 0), (1, 1)], 2, &width, true);
        assert_eq!(masks, None, "no row is masked");
        assert_eq!(failed.len(), 1, "{failed:?}");
        assert_eq!(failed[0].0, 1);
        let soft = slots[0].as_ref().unwrap();
        assert!(soft.grammar.is_none() && soft.task.grammar.is_none());
        assert!(dropped.get());
    }

    /// A matcher in llguidance's error state, as one is after a token commit
    /// or a mask ran past a parser limit (`max_items_in_row`): every later
    /// mask and commit fails.
    fn failed_mask() -> GrammarMask {
        let mut m = test_mask(OK_ENUM, "");
        assert!(m.accept(BAD as u32).is_err());
        assert!(m.mask_words().is_err());
        m
    }

    fn too_complex_count() -> u64 {
        cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
            .with_label_values(&[cascadia_metrics::UnenforcedReason::TooComplex.as_str()])
            .get()
    }

    fn with_spec(task: &mut GenerationTask, best_effort: bool) {
        task.grammar = Some(if best_effort {
            cascadia_types::GrammarSpec::best_effort_json_schema(OK_ENUM)
        } else {
            json_spec(OK_ENUM)
        });
    }

    /// The head's mask for a step whose best-effort grammar fails at run
    /// time: the grammar is dropped (counted as too complex, recorded on the
    /// task) and the step goes downstream unmasked. A strict one fails the
    /// task, as before.
    #[test]
    fn a_best_effort_grammar_whose_mask_fails_mid_task_is_dropped_and_the_step_goes_unmasked() {
        let gf = structured::LazyGrammarFactory::ready(Ok(test_factory()));
        let now = std::time::Instant::now();
        let link = MaskLink::default();
        let before = too_complex_count();
        let mut soft = active_task(4, Some(failed_mask()));
        with_spec(&mut soft.task, true);
        assert_eq!(
            step_mask_words(Some(&mut soft), &gf, &link, 3, now).unwrap(),
            None
        );
        assert!(soft.grammar.is_none() && soft.task.grammar.is_none());
        assert!(soft.task.grammar_dropped.get());
        assert!(too_complex_count() > before);
        let mut strict = active_task(4, Some(failed_mask()));
        with_spec(&mut strict.task, false);
        assert!(step_mask_words(Some(&mut strict), &gf, &link, 3, now).is_err());
        assert!(strict.grammar.is_some() && !strict.task.grammar_dropped.get());
    }

    /// Single-stage and packed picks and commits under a best-effort grammar
    /// that fails at run time: the plain pick, the token committed, the
    /// grammar dropped; the slot runs on. A strict slot fails alone, as
    /// before.
    #[test]
    fn a_best_effort_grammar_that_fails_mid_task_lets_the_task_run_on_unconstrained() {
        let w = test_factory().mask_width();
        let before = too_complex_count();
        // Packed commit: the token is kept, the slot is not failed.
        let mut soft = packed_slot(Some(failed_mask()));
        with_spec(&mut soft.task, true);
        assert_eq!(
            commit_packed_token(&mut soft, b'"' as i32, &[TEST_EOS]).unwrap(),
            None
        );
        assert_eq!(soft.generated, vec![b'"' as i32]);
        assert!(soft.grammar.is_none() && soft.task.grammar_dropped.get());
        let mut strict = packed_slot(Some(failed_mask()));
        with_spec(&mut strict.task, false);
        assert!(commit_packed_token(&mut strict, b'"' as i32, &[TEST_EOS]).is_err());
        // Packed mask: the soft slot's row goes unmasked, the strict one fails.
        let width: Result<usize, String> = Ok(w);
        let mut soft = packed_slot(Some(failed_mask()));
        with_spec(&mut soft.task, true);
        let mut strict = packed_slot(Some(failed_mask()));
        with_spec(&mut strict.task, false);
        let mut slots = vec![Some(soft), Some(strict)];
        let (masks, failed) = packed_step_masks(&mut slots, &[(0, 0), (1, 1)], 2, &width, false);
        assert_eq!(masks, None, "no row is masked");
        assert_eq!(failed.len(), 1, "{failed:?}");
        assert_eq!(failed[0].0, 1);
        assert!(slots[0].as_ref().unwrap().grammar.is_none());
        // Packed pick: the soft slot takes the plain argmax.
        let mut soft = packed_slot(Some(failed_mask()));
        with_spec(&mut soft.task, true);
        let mut strict = packed_slot(Some(failed_mask()));
        with_spec(&mut strict.task, false);
        let mut slots = vec![Some(soft), Some(strict)];
        let (out, shape) = rows(&[bad_then(w, b'"'), bad_then(w, b'"')]);
        let picks = pick_packed_rows(&out, &shape, &[(0, 0), (1, 1)], &mut slots).unwrap();
        assert_eq!(*picks[0].1.as_ref().unwrap(), BAD as i32);
        assert!(picks[1].1.is_err());
        assert!(slots[0].as_ref().unwrap().grammar.is_none());
        assert!(too_complex_count() >= before + 3);
    }

    /// The relay side of a packed masked plan: `relay_downstream_answer`
    /// picks the vouch that `step_relay_packed` turns into its reply frame.
    #[test]
    fn a_packed_middle_vouches_only_for_an_acknowledged_reply() {
        let frame_for = |reply: &WireTensor| {
            let (step, vouch) =
                relay_downstream_answer(packed_reply_outcome(reply, true), true, false);
            packed_reply_frame(&step, vouch)
        };
        assert_eq!(
            frame_for(&encode_wire_tokens_acked(&[4, 5])),
            encode_wire_tokens_acked(&[4, 5])
        );
        assert_eq!(
            frame_for(&packed_acked_nack_frame()),
            packed_acked_nack_frame()
        );
        assert_eq!(frame_for(&packed_nack_frame()), packed_nack_frame());
        assert_eq!(frame_for(&encode_wire_tokens(&[4, 5])), packed_nack_frame());
    }

    /// `send_restore_downstream` with a carried blob past the send cap: the
    /// RESTORE tensor is refused with nothing written, and the head's fallback
    /// (`Ok(false)` ⇒ `send_abort_downstream`) needs the same link, which it
    /// cannot redial. The refusal must leave the link open, so the ABORT goes
    /// out and is acknowledged on it.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn an_oversize_restore_is_refused_and_the_abort_still_goes_out_on_the_link() {
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));

        // Zeroed allocation: only the first page is touched.
        let mut data = vec![0u8; cascadia_transport::MAX_TENSOR_BYTES + 1];
        data[0] = OPCODE_RESTORE;
        let len = data.len() as u32;
        let restore = WireTensor::new(WireDType::I8, [1, 1, len], data);
        let err = downstream.lock().await.send(&restore).await.unwrap_err();
        assert!(
            matches!(err, cascadia_transport::TransportError::PayloadTooLarge(_)),
            "got {err:?}"
        );
        drop(restore);

        let tail = async {
            let (frame, _) = upstream.lock().await.recv().await.unwrap();
            assert_eq!(
                frame.data,
                vec![OPCODE_ABORT],
                "ABORT is the next frame whole"
            );
            let ack = WireTensor::new(WireDType::I8, [1, 1, 1], vec![OPCODE_ABORT_ACK]);
            upstream.lock().await.send(&ack).await.unwrap();
        };
        let ((), sent) = tokio::join!(tail, send_abort_frame(&downstream, Duration::from_secs(5)));
        let (ack, _) = sent.expect("ABORT goes out on the still-open link");
        assert_eq!(ack.unwrap().data, vec![OPCODE_ABORT_ACK]);
    }

    /// An older tail (the stage wire before masks: today's lead decoder and
    /// its RESTORE/ABORT arms) armed warm by RESTORE rejects the masked
    /// suffix-prefill lead without consuming its warm state. The head's
    /// masked step fails, it ABORTs the chain, and the next plain request
    /// prefills cold — the right token, not one from stale KV.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn an_old_tail_armed_by_restore_is_aborted_after_a_rejected_masked_step() {
        /// The old tail's step: control frames as its RESTORE/ABORT arms
        /// handle them, activations through today's `decode_wire_lead`. A
        /// prefill (seq > 1 rows) consumes the warm flag; the token says
        /// whether it ran warm (stale) or cold.
        async fn old_tail_step(up: &Arc<tokio::sync::Mutex<ActivationServer>>, warm: &mut bool) {
            const STALE: i32 = 666;
            const COLD: i32 = 42;
            let (lead, hid) = recv_hidden_frames(up, false).await.unwrap();
            let Some(hid) = hid else {
                let ack = match lead.data[0] {
                    OPCODE_RESTORE => {
                        *warm = true;
                        vec![OPCODE_RESTORE_ACK, 1]
                    }
                    OPCODE_ABORT => {
                        *warm = false;
                        vec![OPCODE_ABORT_ACK]
                    }
                    op => panic!("unexpected control opcode {op}"),
                };
                let ack = WireTensor::new(WireDType::I8, [1, 1, ack.len() as u32], ack);
                up.lock().await.send(&ack).await.unwrap();
                return;
            };
            let Ok((seq, _)) = decode_wire_lead(&lead, false) else {
                return; // rejected before the warm flag is consumed; no answer
            };
            let was_warm = std::mem::take(warm) && hid.shape[1] > 1;
            let token = if was_warm { STALE } else { COLD };
            up.lock()
                .await
                .send(&encode_token_with_seq(token, seq))
                .await
                .unwrap();
        }

        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        let mut warm = false;
        // The link acknowledged a mask: a structured-output task warm-resumes
        // only on such a link (`warm_resume_allowed`).
        let mut link = MaskLink::default();
        link.on_acked();
        assert!(warm_resume_allowed(true, true, link.acked));
        let mut streak = 0;

        // RESTORE arms the old tail warm.
        let restore = {
            let mut d = vec![OPCODE_RESTORE];
            d.extend_from_slice(&7u64.to_le_bytes());
            WireTensor::new(WireDType::I8, [1, 1, 9], d)
        };
        downstream.lock().await.send(&restore).await.unwrap();
        old_tail_step(&upstream, &mut warm).await;
        let (ack, _) = {
            let mut g = downstream.lock().await;
            read_control_ack(&mut g, Duration::from_secs(5), "RESTORE").await
        };
        assert_eq!(ack.unwrap().data, vec![OPCODE_RESTORE_ACK, 1]);
        assert!(warm);

        // The masked suffix prefill: the tail stalls on it (reads it, never
        // answers). On a proven link that is the step's timeout, not an
        // upgrade: no latch, and the reply is owed.
        let hid = WireTensor::new(WireDType::F16, [1, 3, 1], vec![0; 6]);
        let words = ok_enum_words();
        let owed_none = OwedAcks::default();
        let failed = {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(1);
            let (_, r) = tokio::join!(
                old_tail_step(&upstream, &mut warm),
                masked_exchange(
                    &downstream,
                    1,
                    None,
                    &words,
                    hid.clone(),
                    decode_budget(),
                    &owed_none,
                    &mut streak,
                    &mut link,
                )
            );
            cascadia_transport::set_activation_timeout_secs(0);
            r
        };
        let err = failed.unwrap_err();
        assert!(!err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(warm, "the tail is still armed warm");
        let refused = link
            .refusal(std::time::Instant::now())
            .expect("JSON requests refused while the reply is owed");
        assert!(
            !refused.to_string().contains(MASK_UPGRADE_ERROR),
            "{refused}"
        );

        // `settle_warm_resume`: the failed masked step ABORTs the chain.
        let (abort, (ack, _)) = tokio::join!(old_tail_step(&upstream, &mut warm), async {
            send_abort_frame(&downstream, Duration::from_secs(5))
                .await
                .unwrap()
        });
        let () = abort;
        assert_eq!(ack.unwrap().data, vec![OPCODE_ABORT_ACK]);
        assert!(!warm);

        // The next plain request prefills cold and gets the right token.
        send_hidden_frames(&downstream, 2, None, None, hid)
            .await
            .unwrap();
        old_tail_step(&upstream, &mut warm).await;
        let tok = wait_token_reply(
            &downstream,
            2,
            decode_budget(),
            false,
            &OwedAcks::default(),
            &mut streak,
            &mut link,
        )
        .await
        .unwrap();
        assert_eq!(tok, 42, "cold prefill, not the stale warm state");
        assert!(
            link.refusal(std::time::Instant::now()).is_none(),
            "a later reply proved the link answers: JSON requests admitted again"
        );
    }

    /// A masked step that times out keeps the socket: a later plain request
    /// is served on it, the tail's late acknowledged reply is discarded by
    /// seq, and that discard proves the tail masks (it clears the latch).
    #[tokio::test]
    // The timeout knob is process-global: hold its lock for the whole wait.
    #[allow(clippy::await_holding_lock)]
    async fn the_socket_survives_a_masked_step_timeout() {
        let words = ok_enum_words();
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        let mut link = MaskLink::default();

        send_hidden_frames(&downstream, 1, None, Some(&words), f16_hidden(1))
            .await
            .unwrap();
        let got = {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(1);
            let got = recv_token_reply(
                &downstream,
                1,
                decode_budget(),
                true,
                &OwedAcks::default(),
                &mut false,
            )
            .await;
            cascadia_transport::set_activation_timeout_secs(0);
            got
        };
        assert!(matches!(got, Err(TokenWaitFailure::TimedOut(_))), "{got:?}");
        assert!(link.verdict(std::time::Instant::now(), got).is_err());
        assert!(link.refusal(std::time::Instant::now()).is_some());

        // The slow tail answers the masked step late, then the next request.
        let (lead, _) = recv_hidden_frames(&upstream, false).await.unwrap();
        let (seq, _, mask) = decode_wire_lead_any(&lead, false).unwrap();
        assert!(mask.is_some());
        upstream
            .lock()
            .await
            .send(&relay_reply_frame(&Ok(b'"' as i32), seq, true))
            .await
            .unwrap();
        send_hidden_frames(&downstream, 2, None, None, f16_hidden(2))
            .await
            .unwrap();
        let (lead, _) = recv_hidden_frames(&upstream, false).await.unwrap();
        let (seq, _, mask) = decode_wire_lead_any(&lead, false).unwrap();
        assert!(mask.is_none());
        upstream
            .lock()
            .await
            .send(&relay_reply_frame(&Ok(42), seq, false))
            .await
            .unwrap();
        let mut stale_ack = false;
        let tok = recv_token_reply(
            &downstream,
            2,
            decode_budget(),
            false,
            &OwedAcks::default(),
            &mut stale_ack,
        )
        .await
        .unwrap();
        assert_eq!(tok, 42, "the plain request is served on the same socket");
        assert!(
            stale_ack,
            "the late acknowledged reply was discarded as stale"
        );
        link.on_acked();
        assert!(link.refusal(std::time::Instant::now()).is_none());
    }

    /// Warm resume (RESTORE) needs a link that has acknowledged a masked step
    /// when the task is a multi-stage structured-output one; once it has, the
    /// mask rides the suffix prefill, whose last row is the last prompt row.
    #[test]
    fn a_structured_output_task_on_an_unacknowledged_link_takes_the_cold_path() {
        let mut link = MaskLink::default();
        assert!(!warm_resume_allowed(true, true, link.acked));
        assert!(
            warm_resume_allowed(false, true, link.acked),
            "plain tasks unchanged"
        );
        assert!(
            warm_resume_allowed(true, false, link.acked),
            "single stage unchanged"
        );
        link.on_acked();
        assert!(warm_resume_allowed(true, true, link.acked));
        let _ = link.on_unacked(std::time::Instant::now(), &EngineError::Backend("x".into()));
        assert!(!warm_resume_allowed(true, true, link.acked));
        // Suffix prefill after a warm prefix of 6: rows 6..10 of a 10-token
        // prompt; its last row picks the first token, so the step is masked.
        assert!(row_picks_next_token(9, 10));
        assert!(!row_picks_next_token(8, 10));
    }

    /// The static (NPU) lead keeps its position lane ahead of the mask.
    #[tokio::test]
    async fn a_static_lead_carries_seq_position_and_mask() {
        let words = ok_enum_words();
        let lead = encode_wire_lead_masked(3, Some(11), &words);
        assert_eq!(lead.shape, [1, 1, 3 + words.len().div_ceil(2) as u32]);
        assert_eq!(&lead.data[8..16], &11i64.to_le_bytes());
        assert_eq!(
            decode_wire_lead_any(&lead, true).unwrap(),
            (3, Some(11), Some(words.clone()))
        );
        assert!(
            decode_wire_lead_any(&lead, false).is_err(),
            "stateful/static mismatch"
        );
        let err = decode_wire_lead_any(&encode_wire_lead(3, Some(11)), false).unwrap_err();
        assert!(
            err.to_string().contains("[1,1,1]"),
            "today's diagnosis: {err}"
        );
        assert!(decode_wire_lead_any(&encode_wire_lead_masked(3, None, &words), true).is_err());
        assert_eq!(
            decode_wire_lead_any(&encode_wire_lead(3, Some(11)), true).unwrap(),
            (3, Some(11), None)
        );
        let mut bad = lead.clone();
        bad.data[16..24].copy_from_slice(&0i64.to_le_bytes());
        assert!(
            decode_wire_lead_any(&bad, true).is_err(),
            "W must match the lanes"
        );

        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        send_hidden_frames(&downstream, 3, Some(11), Some(&words), f16_hidden(5))
            .await
            .unwrap();
        let (lead, hid) = recv_hidden_frames(&upstream, true).await.unwrap();
        assert_eq!(hid.unwrap(), f16_hidden(5));
        assert_eq!(
            decode_wire_lead_any(&lead, true).unwrap(),
            (3, Some(11), Some(words))
        );
    }

    fn plan_rows_fixture() -> Vec<Option<(usize, i64, usize)>> {
        vec![Some((0, 5, 0)), Some((1, 3, 1)), None]
    }

    #[test]
    fn plain_packed_frames_are_byte_identical_to_the_base_encoding() {
        let i64s = |v: &[i64]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let plan = plan_rows_fixture();
        let base = WireTensor::new(
            WireDType::I64,
            [1, 3, 3],
            i64s(&[0, 1, -1, 5, 3, 0, 0, 1, 0]),
        );
        assert_eq!(encode_wire_plan(&plan), base);
        assert_eq!(encode_packed_plan(&plan, None), base);
        assert_eq!(
            packed_reply_frame(&Ok(vec![7, 8, 0]), false),
            WireTensor::new(WireDType::I64, [1, 1, 3], i64s(&[7, 8, 0]))
        );
        assert_eq!(
            packed_reply_frame(&Err(EngineError::Backend("x".into())), false),
            WireTensor::new(WireDType::I64, [1, 1, 0], Vec::new())
        );
        assert_eq!(
            packed_reply_outcome(&base_reply(), false).unwrap(),
            vec![7, 8, 0]
        );
    }

    fn base_reply() -> WireTensor {
        encode_wire_tokens(&[7, 8, 0])
    }

    /// One masked plan carrying a grammar slot's row and a plain slot's row:
    /// the plan plan are today's, the grammar row's mask round-trips, and the
    /// tail masks that row only.
    #[test]
    fn a_masked_plan_carries_grammar_and_plain_rows() {
        let words = ok_enum_words();
        let plan = plan_rows_fixture();
        let masks: PlanMasks = vec![Some(words.clone()), None, None];
        let t = encode_packed_plan(&plan, Some(&masks));
        let lanes = words.len().div_ceil(2);
        assert_eq!(t.dtype, WireDType::I64);
        // The three plan rows, the column-index row, then the one masked
        // column's lanes packed across the S = 3 columns.
        assert_eq!(t.shape, [1, 4 + lanes.div_ceil(3) as u32, 3]);
        assert_eq!(&t.data[..3 * 3 * 8], &encode_wire_plan(&plan).data[..]);
        assert!(plan_frame_is_masked(&t) && !plan_frame_is_masked(&encode_wire_plan(&plan)));

        let (got_rows, got_masks) = decode_packed_plan(&t, 2).unwrap();
        assert_eq!(got_rows, plan);
        let got_masks = got_masks.expect("masked plan");
        let mut padded = words.clone();
        padded.resize(2 * lanes, 0);
        assert_eq!(got_masks, vec![Some(padded), None, None]);
        assert_eq!(
            decode_packed_plan(&encode_wire_plan(&plan), 2).unwrap(),
            (plan.clone(), None)
        );

        let w = test_factory().mask_width();
        let (out, shape) = rows(&[bad_then(w, b'"'), bad_then(w, b'"'), bad_then(w, b'"')]);
        let picks = pick_plan_rows(&out, &shape, &plan, Some(&got_masks)).unwrap();
        assert_eq!(picks, vec![b'"' as i32, BAD as i32, 0]);
        assert_eq!(
            pick_plan_rows(&out, &shape, &plan, None).unwrap(),
            vec![BAD as i32, BAD as i32, 0]
        );

        // The tail acknowledges; the head takes the tokens.
        let reply = packed_reply_frame(&Ok(picks.clone()), true);
        assert_eq!(reply.shape, [1, 2, 3]);
        assert_eq!(packed_reply_outcome(&reply, true).unwrap(), picks);
        let mut short = t.clone();
        short.data.truncate(short.data.len() - 8);
        assert!(decode_packed_plan(&short, 2).is_err());
    }

    /// Only masked columns carry mask lanes: a plan of 8 rows with one json
    /// row is about an eighth of the all-columns layout. Several masked
    /// columns round-trip, each with its own words.
    #[test]
    fn a_masked_plan_carries_lanes_for_masked_columns_only() {
        let plan: PlanRows = (0..8).map(|r| Some((r % 2, 10 + r as i64, 0))).collect();
        let wide: Vec<u32> = (0..7760u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let lanes = wide.len().div_ceil(2);
        let mut masks: PlanMasks = vec![None; 8];
        masks[5] = Some(wide.clone());
        let t = encode_packed_plan(&plan, Some(&masks));
        assert_eq!(t.shape, [1, 4 + lanes.div_ceil(8) as u32, 8]);
        assert!(
            t.data.len() < (3 + lanes) * 8 * 8 / 7,
            "{} bytes",
            t.data.len()
        );
        let (rows, got) = decode_packed_plan(&t, 2).unwrap();
        assert_eq!(rows, plan);
        let mut want: PlanMasks = vec![None; 8];
        want[5] = Some(wide.clone());
        assert_eq!(got.unwrap(), want);

        // Two masked columns of different widths: both padded to the wider.
        let mut two: PlanMasks = vec![None; 8];
        two[1] = Some(vec![1, 2, 3]);
        two[6] = Some(vec![4, 5, 6, 7, 8]);
        let (_, got) = decode_packed_plan(&encode_packed_plan(&plan, Some(&two)), 2).unwrap();
        let got = got.unwrap();
        assert_eq!(got[1], Some(vec![1, 2, 3, 0, 0, 0]));
        assert_eq!(got[6], Some(vec![4, 5, 6, 7, 8, 0]));
        assert!(got
            .iter()
            .enumerate()
            .all(|(c, m)| m.is_some() == (c == 1 || c == 6)));
        // An older stage still refuses the taller plan.
        assert!(decode_wire_plan(&encode_packed_plan(&plan, Some(&two)), 2).is_err());
    }

    #[test]
    fn a_malformed_column_index_row_is_refused() {
        let plan = plan_rows_fixture();
        let masks: PlanMasks = vec![None, Some(vec![9, 9, 9]), None];
        let good = encode_packed_plan(&plan, Some(&masks));
        assert!(decode_packed_plan(&good, 2).is_ok());
        let index_at = |col: usize| (3 * 3 + col) * 8;
        let set = |col: usize, v: i64| {
            let mut t = good.clone();
            t.data[index_at(col)..index_at(col) + 8].copy_from_slice(&v.to_le_bytes());
            t
        };
        let lanes = 2i64 << 32;
        for bad in [
            set(0, lanes | 3),        // a column past S
            set(0, -1),               // no masked column
            set(1, lanes | 1),        // the same column twice
            set(0, 1),                // zero lanes
            set(0, (5i64 << 32) | 1), // lane count disagrees with the rows
        ] {
            assert!(
                decode_packed_plan(&bad, 2).is_err(),
                "{:?}",
                &bad.data[index_at(0)..]
            );
        }
        let mut padded = good.clone();
        let last = padded.data.len() - 8;
        padded.data[last..].copy_from_slice(&7i64.to_le_bytes());
        assert!(decode_packed_plan(&padded, 2).is_err(), "non-zero padding");
    }

    #[test]
    fn a_masked_packed_step_needs_an_acknowledged_reply() {
        let plain_nack = packed_nack_frame();
        let acked_nack = packed_acked_nack_frame();
        assert!(
            is_packed_nack(&acked_nack),
            "an old reader still sees a NACK"
        );
        let no_ack = |r: &WireTensor| {
            matches!(
                packed_reply_outcome(r, true),
                Err(TokenWaitFailure::NoAck(_))
            )
        };
        assert!(no_ack(&plain_nack), "an old tail's NACK");
        assert!(no_ack(&base_reply()), "tokens without acknowledgement");
        assert!(matches!(
            packed_reply_outcome(&acked_nack, true),
            Err(TokenWaitFailure::AckedNack(EngineError::BatchAborted(_)))
        ));
        assert!(matches!(
            packed_reply_outcome(&plain_nack, false),
            Err(TokenWaitFailure::Other(EngineError::BatchAborted(_)))
        ));
        for acked in [acked_nack, encode_wire_tokens_acked(&[1, 2])] {
            assert!(matches!(
                packed_reply_outcome(&acked, false),
                Err(TokenWaitFailure::Other(EngineError::Backend(_)))
            ));
        }
        let mut forged = encode_wire_tokens_acked(&[1, 2]);
        forged.data[16..24].copy_from_slice(&3i64.to_le_bytes());
        assert!(matches!(
            packed_reply_outcome(&forged, true),
            Err(TokenWaitFailure::Other(_))
        ));

        // The head's verdict on an old tail's NACK: the batch is lost once,
        // with the upgrade message, and the link latches.
        let mut link = MaskLink::default();
        let now = std::time::Instant::now();
        let err = link
            .verdict(now, packed_reply_outcome(&plain_nack, true))
            .unwrap_err();
        assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(link.refusal(now).is_some());
        // A packed middle passes an old tail's NACK up unacknowledged.
        let (step, vouch) = masked_relay_answer(packed_reply_outcome(&plain_nack, true), true);
        assert!(step.is_err() && !vouch);
        assert_eq!(
            packed_reply_frame(&step, vouch),
            packed_nack_frame(),
            "plain NACK upstream"
        );
    }

    /// A stage predating masked plans reads the masked (plan, hidden) pair,
    /// NACKs it from `decode_wire_plan` before any slot's KV is touched, and
    /// the next plain pair on the stream decodes.
    #[tokio::test]
    async fn an_old_packed_stage_rejects_a_masked_plan_after_reading_both_frames() {
        let plan = plan_rows_fixture();
        let masks: PlanMasks = vec![Some(ok_enum_words()), None, None];
        let (mut client, mut server) = loopback().await;
        client
            .send(&encode_packed_plan(&plan, Some(&masks)))
            .await
            .unwrap();
        client.send(&f16_hidden(1)).await.unwrap();
        client.send(&encode_packed_plan(&plan, None)).await.unwrap();
        client.send(&f16_hidden(2)).await.unwrap();
        let (pf, _) = server.recv().await.unwrap();
        let (hf, _) = server.recv_reply().await.unwrap();
        assert_eq!(hf, f16_hidden(1));
        assert!(decode_wire_plan(&pf, 2).is_err());
        let (pf, _) = server.recv().await.unwrap();
        let (hf, _) = server.recv_reply().await.unwrap();
        assert_eq!(decode_wire_plan(&pf, 2).unwrap(), plan);
        assert_eq!(hf, f16_hidden(2), "the stream stayed aligned");
    }

    /// Until this link has acknowledged a masked step, a masked plan carries
    /// only grammar slots' rows: plain slots' rows go in a plain plan of their
    /// own, which an old stage reads as today, so a json slot on an old tail
    /// never costs a plain slot its step.
    #[test]
    fn a_fresh_link_never_gets_plain_rows_in_a_masked_plan() {
        let plan = plan_rows_fixture();
        let masks: PlanMasks = vec![Some(ok_enum_words()), None, None];
        match plan_packed_exchange(&plan, Some(masks.clone()), false) {
            PackedExchange::Probe {
                grammar_rows,
                plain_rows,
                masks: m,
            } => {
                assert_eq!(grammar_rows, vec![Some((0, 5, 0)), None, None]);
                assert_eq!(plain_rows, vec![None, Some((1, 3, 1)), None]);
                assert_eq!(m, masks);
                // The old stage: the plain plan decodes, the masked one is
                // refused before any KV is written.
                assert_eq!(
                    decode_wire_plan(&encode_packed_plan(&plain_rows, None), 2).unwrap(),
                    plain_rows
                );
                assert!(decode_wire_plan(&encode_packed_plan(&grammar_rows, Some(&m)), 2).is_err());
            }
            other => panic!("expected a probe, got {other:?}"),
        }
        // Once acknowledged, one masked plan carries every row.
        assert_eq!(
            plan_packed_exchange(&plan, Some(masks.clone()), true),
            PackedExchange::Masked {
                masks: masks.clone(),
                grammar_only: false
            }
        );
        assert_eq!(
            plan_packed_exchange(&plan, None, false),
            PackedExchange::Plain
        );
    }

    /// A plan of grammar slots' rows only (a json slot's prefill, a batch of
    /// json slots) goes as one masked plan: a failure there loses only those
    /// slots. Unsampled rows of a grammar slot ride with it.
    #[test]
    fn a_plan_of_grammar_rows_only_is_one_masked_plan_failing_only_those_slots() {
        let plan = vec![Some((0, 4, 0)), Some((0, 5, 0)), None];
        let masks: PlanMasks = vec![None, Some(ok_enum_words()), None];
        for acked in [false, true] {
            assert_eq!(
                plan_packed_exchange(&plan, Some(masks.clone()), acked),
                PackedExchange::Masked {
                    masks: masks.clone(),
                    grammar_only: true
                }
            );
        }
    }

    /// The probe's two replies make one token row per plan row.
    #[test]
    fn probe_tokens_merge_by_row() {
        let grammar_rows = vec![Some((0, 5, 0)), None, None];
        assert_eq!(
            merge_probe_tokens(&grammar_rows, Some(&[34, 0, 0]), &[0, 9, 0]),
            vec![34, 9, 0]
        );
        // A failed probe: the grammar rows' slots are failed, their tokens unused.
        assert_eq!(
            merge_probe_tokens(&grammar_rows, None, &[0, 9, 0]),
            vec![0, 9, 0]
        );
    }

    fn packed_slot(grammar: Option<GrammarMask>) -> crate::packed_exec::PackedSlot {
        crate::packed_exec::PackedSlot {
            task: GenerationTask::new("t", "p"),
            prompt_ids: vec![1, 2, 3],
            prompt_fed: 3,
            generated: Vec::new(),
            emitted: Vec::new(),
            last_token: 0,
            started: std::time::Instant::now(),
            t_prefill: std::time::Duration::ZERO,
            grammar,
        }
    }

    #[test]
    fn packed_batch_masks_grammar_slots_only() {
        let w = test_factory().mask_width();
        let mut slots = vec![
            Some(packed_slot(Some(test_mask(OK_ENUM, "")))),
            Some(packed_slot(None)),
        ];
        let (out, shape) = rows(&[bad_then(w, b'"'), bad_then(w, b'"')]);
        let picks = pick_packed_rows(&out, &shape, &[(0, 0), (1, 1)], &mut slots).unwrap();
        assert_eq!(picks.len(), 2);
        assert_eq!(picks[0].0, 0);
        assert_eq!(*picks[0].1.as_ref().unwrap(), b'"' as i32);
        assert_eq!(picks[1].0, 1);
        assert_eq!(*picks[1].1.as_ref().unwrap(), BAD as i32);
    }

    /// An all `-inf` (or NaN) row whose last index is the disallowed EOS:
    /// every masked pick (single task, tail, packed head, packed tail) is the
    /// lowest allowed token, never a disallowed one.
    #[test]
    fn an_all_neg_inf_row_never_picks_a_disallowed_eos() {
        let w = test_factory().mask_width();
        assert_eq!(w - 1, TEST_EOS as usize);
        let words = ok_enum_words();
        for fill in [f32::NEG_INFINITY, f32::NAN] {
            let (out, shape) = rows(&[vec![fill; w]]);
            let mut mask = test_mask(OK_ENUM, "");
            assert!(!mask.allowed(TEST_EOS));
            assert_eq!(
                pick_next_token(&out, &shape, 0, 5, 5, Some(&mut mask)).unwrap(),
                b'"' as i32
            );
            assert_eq!(tail_pick(&out, &shape, Some(&words)).unwrap(), b'"' as i32);
            let mut slots = vec![Some(packed_slot(Some(test_mask(OK_ENUM, ""))))];
            let picks = pick_packed_rows(&out, &shape, &[(0, 0)], &mut slots).unwrap();
            assert_eq!(*picks[0].1.as_ref().unwrap(), b'"' as i32);
            let plan = pick_plan_rows(
                &out,
                &shape,
                &[Some((0, 5, 0))],
                Some(&[Some(words.clone())]),
            )
            .unwrap();
            assert_eq!(plan, vec![b'"' as i32]);
        }
    }

    /// The head's encoders read the allowed set from the matcher, not from
    /// `apply` on a zero row; the words are unchanged.
    #[test]
    fn head_mask_words_equal_the_apply_readback() {
        let w = test_factory().mask_width();
        for (body, done) in [
            (OK_ENUM, ""),
            (OK_ENUM, "\"o"),
            (OK_ENUM, "\"ok\""),
            (INTEGER, "12"),
        ] {
            let mut mask = test_mask(body, done);
            let want = crate::structured::words_via_apply(&mut mask, w).unwrap();
            assert_eq!(
                grammar_mask_words(&mut mask, w).unwrap(),
                want,
                "{body} after {done:?}"
            );
        }
    }

    #[test]
    fn packed_dead_end_fails_only_its_own_slot() {
        let mut slots = vec![
            Some(packed_slot(None)),
            Some(packed_slot(Some(test_mask(OK_ENUM, "\"ok\"")))),
        ];
        // Rows narrower than the EOS id: the finished slot has nothing allowed.
        let (out, shape) = rows(&[
            peaks(256, &[(BAD as u32, 10.0)]),
            peaks(256, &[(BAD as u32, 10.0)]),
        ]);
        let picks = pick_packed_rows(&out, &shape, &[(0, 0), (1, 1)], &mut slots).unwrap();
        assert_eq!(*picks[0].1.as_ref().unwrap(), BAD as i32);
        assert!(picks[1].1.is_err(), "the grammar slot fails on its own");
    }

    #[test]
    fn packed_prefill_row_of_a_grammar_slot_is_masked() {
        let w = test_factory().mask_width();
        let mut slots = vec![Some(packed_slot(Some(test_mask(INTEGER, ""))))];
        let (out, shape) = rows(&[
            peaks(w, &[(b'1' as u32, 10.0)]),
            bad_then(w, b'4'),
            peaks(w, &[(b'9' as u32, 20.0)]),
        ]);
        // A prefill chunk whose last real row is row 1 (row 2 is a pad).
        let picks = pick_packed_rows(&out, &shape, &[(1, 0)], &mut slots).unwrap();
        assert_eq!(*picks[0].1.as_ref().unwrap(), b'4' as i32);
    }

    #[test]
    fn a_packed_token_the_grammar_rejects_fails_the_slot_without_committing_it() {
        let mut slot = packed_slot(Some(test_mask(OK_ENUM, "")));
        assert!(commit_packed_token(&mut slot, BAD as i32, &[TEST_EOS]).is_err());
        assert!(
            slot.generated.is_empty(),
            "a rejected token is never committed"
        );
        // The slot's own error chunk carries the grammar's reason, final.
        let err = commit_packed_token(&mut slot, BAD as i32, &[TEST_EOS]).unwrap_err();
        let (id, chunk) = packed_slot_error_chunk(slot, &err);
        assert_eq!(id, chunk.task_id);
        assert!(chunk.is_final);
        assert_eq!(chunk.error.as_deref(), Some(err.to_string().as_str()));
    }

    #[test]
    fn packed_commits_finish_on_the_grammar_eos_or_budget() {
        use cascadia_types::FinishReason;
        let mut slot = packed_slot(Some(test_mask(OK_ENUM, "")));
        for b in *b"\"ok" {
            assert_eq!(
                commit_packed_token(&mut slot, b as i32, &[TEST_EOS]).unwrap(),
                None
            );
        }
        assert_eq!(
            commit_packed_token(&mut slot, b'"' as i32, &[TEST_EOS]).unwrap(),
            Some(FinishReason::Stop)
        );
        assert_eq!(slot.generated, b"\"ok\"".map(i32::from).to_vec());

        let mut plain = packed_slot(None);
        plain.task.max_tokens = 2;
        assert_eq!(
            commit_packed_token(&mut plain, BAD as i32, &[TEST_EOS]).unwrap(),
            None
        );
        assert_eq!(
            commit_packed_token(&mut plain, BAD as i32, &[TEST_EOS]).unwrap(),
            Some(FinishReason::Length)
        );
        assert_eq!(
            commit_packed_token(&mut packed_slot(None), TEST_EOS as i32, &[TEST_EOS]).unwrap(),
            Some(FinishReason::Stop)
        );
    }

    #[test]
    fn packed_row_out_of_range_is_a_batch_error() {
        let w = test_factory().mask_width();
        let mut slots = vec![Some(packed_slot(Some(test_mask(OK_ENUM, ""))))];
        let (out, shape) = rows(&[bad_then(w, b'"')]);
        assert!(pick_packed_rows(&out, &shape, &[(3, 0)], &mut slots).is_err());
    }

    // ---- repeated masks on the stage wire ----

    /// A different mask of the same width as [`ok_enum_words`].
    fn other_words() -> Vec<u32> {
        vec![u32::MAX; ok_enum_words().len()]
    }

    /// The repeat lead's exact bytes: today's lead lanes, then the tagged `W`
    /// lane with `W` = `REPEAT`, and nothing after it.
    fn repeat_lead_bytes(seq: u32, position: Option<i64>) -> Vec<u8> {
        let mut want = encode_wire_lead(seq, position).data;
        let base = want.len() / 8;
        want.extend_from_slice(&mask_count_lane(base, REPEAT as usize).to_le_bytes());
        want
    }

    /// A relay stage on loopback for [`RelayStage`]: the step logic the
    /// engine runs ([`relay_last_step`], [`relay_middle_step`]) over real
    /// frames, with the model replaced by `logits` (the tail) or an identity
    /// (a middle; `fail_own` fails its own work before it forwards).
    struct LoopStage {
        handle: tokio::runtime::Handle,
        up: Arc<tokio::sync::Mutex<ActivationServer>>,
        down: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
        link: MaskLink,
        seq_up: u32,
        seq_down: u32,
        logits: (Vec<f32>, Vec<usize>),
        fail_own: bool,
        forwarded: bool,
        dropped_warm: bool,
        /// A layer ran: the tail's `run_last` or a middle's `run_and_forward`.
        ran: bool,
        /// A middle's wait for its downstream's answer to a probe.
        probe_budget: Duration,
    }

    impl RelayStage for LoopStage {
        fn run_last(
            &mut self,
            _hidden: Vec<f32>,
            _shape: [usize; 3],
            _pos: Option<i64>,
            mask: Option<&[u32]>,
        ) -> EngineResult<i32> {
            self.ran = true;
            tail_pick(&self.logits.0, &self.logits.1, mask)
        }
        fn run_and_forward(
            &mut self,
            _hidden: Vec<f32>,
            _shape: [usize; 3],
            _pos: Option<i64>,
            mask: Option<&[u32]>,
        ) -> EngineResult<bool> {
            self.ran = true;
            if self.fail_own {
                return Err(EngineError::Backend("own".into()));
            }
            let down = self.down.clone().expect("a middle has a downstream");
            self.handle
                .block_on(send_hidden_frames_cached(
                    &down,
                    self.seq_down,
                    None,
                    mask,
                    &mut self.link.send,
                    f16_hidden(1),
                ))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.forwarded = true;
            Ok(false)
        }
        fn wait_downstream(
            &mut self,
            _prefill: bool,
            masked: bool,
        ) -> Result<i32, TokenWaitFailure> {
            let down = self.down.clone().expect("a middle has a downstream");
            let mut streak = 0;
            self.handle.block_on(wait_token_reply(
                &down,
                self.seq_down,
                decode_budget(),
                masked,
                &OwedAcks::default(),
                &mut streak,
                &mut self.link,
            ))
        }
        fn reply_upstream(
            &mut self,
            step: EngineResult<i32>,
            masked: bool,
            vouch: bool,
        ) -> EngineResult<()> {
            let frames = upstream_reply_frames(&mut self.link, &step, self.seq_up, masked, vouch);
            let up = self.up.clone();
            self.handle.block_on(async move {
                let mut g = up.lock().await;
                for f in &frames {
                    g.send(f).await.unwrap();
                }
            });
            step.map(|_| ())
        }
        fn link_acked(&self) -> bool {
            self.link.acked
        }
        fn note_acked_below(&mut self) {
            self.link.on_acked();
        }
        fn still_answering_below(&mut self) -> bool {
            if self.link.reply_owed {
                let down = self.down.clone().expect("a middle has a downstream");
                self.handle.block_on(drain_late_replies(
                    &down,
                    &OwedAcks::default(),
                    &mut self.link,
                ));
            }
            self.link.reply_owed
        }
        fn drop_warm_resume(&mut self) {
            self.dropped_warm = true;
        }
        fn forward_probe(&mut self) -> EngineResult<()> {
            if self.fail_own {
                return Err(EngineError::Backend("own".into()));
            }
            let down = self.down.clone().expect("a middle has a downstream");
            self.handle
                .block_on(send_probe_frames(&down, self.seq_down, None, 2))
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            self.forwarded = true;
            Ok(())
        }
        fn wait_probe(&mut self) -> Result<i32, TokenWaitFailure> {
            let down = self.down.clone().expect("a middle has a downstream");
            self.handle.block_on(probe_wait_reply(
                &down,
                self.seq_down,
                self.probe_budget,
                &OwedAcks::default(),
                &mut self.link,
            ))
        }
    }

    /// The tail's step as `step_last` runs it: read and decode the pair
    /// against the link's receive cache, then [`relay_last_step`].
    async fn tail_step(
        up: &Arc<tokio::sync::Mutex<ActivationServer>>,
        recv: &mut MaskRecvCache,
        logits: &(Vec<f32>, Vec<usize>),
    ) -> (u32, Option<Result<Vec<u32>, MaskMiss>>) {
        let (up, mut cache, logits) = (up.clone(), std::mem::take(recv), logits.clone());
        let handle = tokio::runtime::Handle::current();
        let (cache, out) = tokio::task::spawn_blocking(move || {
            let (lead, hid) = handle.block_on(recv_hidden_frames(&up, false)).unwrap();
            let step = decode_upstream_step(&lead, &hid.unwrap(), false, &mut cache).unwrap();
            let mut stage = LoopStage {
                handle,
                up,
                down: None,
                link: MaskLink::default(),
                seq_up: step.seq,
                seq_down: 0,
                logits,
                fail_own: false,
                forwarded: false,
                dropped_warm: false,
                ran: false,
                probe_budget: decode_budget(),
            };
            let mask = step.mask.clone();
            let _ = relay_last_step(
                &mut stage,
                step.hidden,
                step.shape,
                step.position,
                step.mask,
            );
            (cache, (step.seq, mask))
        })
        .await
        .unwrap();
        *recv = cache;
        out
    }

    /// A repeated mask goes as the short marker: a lead of today's lanes plus
    /// the `W` lane, no mask words, whatever the vocab. The tail resolves it
    /// to the same mask and picks the same token as with the full mask.
    #[tokio::test]
    async fn a_repeated_mask_goes_as_a_short_marker_and_the_tail_picks_the_same_token() {
        let words = ok_enum_words();
        let w = test_factory().mask_width();
        let (out, shape) = rows(&[bad_then(w, b'"')]);
        for want_pos in [false, true] {
            let pos = want_pos.then_some(4);
            let base = if want_pos { 2u32 } else { 1 };
            let (client, server) = loopback().await;
            let downstream = Arc::new(tokio::sync::Mutex::new(client));
            let upstream = Arc::new(tokio::sync::Mutex::new(server));
            let mut send = MaskSendCache::default();
            let mut recv = MaskRecvCache::default();
            for seq in 1..=3u32 {
                send_hidden_frames_cached(
                    &downstream,
                    seq,
                    pos,
                    Some(&words),
                    &mut send,
                    f16_hidden(seq as u8),
                )
                .await
                .unwrap();
                let (lead, hid) = recv_hidden_frames(&upstream, want_pos).await.unwrap();
                if seq == 1 {
                    assert_eq!(
                        lead.shape,
                        [1, 1, base + 1 + words.len().div_ceil(2) as u32],
                        "the first step goes full"
                    );
                } else {
                    assert_eq!(lead.dtype, WireDType::I64);
                    assert_eq!(lead.shape, [1, 1, base + 1]);
                    assert_eq!(lead.data, repeat_lead_bytes(seq, pos));
                    assert_eq!(lead.data.len(), (base as usize + 1) * 8, "no mask words");
                }
                let step = decode_upstream_step(&lead, &hid.unwrap(), want_pos, &mut recv).unwrap();
                assert_eq!((step.seq, step.position), (seq, pos));
                let mask = step.mask.unwrap().unwrap();
                assert_eq!(mask, words);
                assert_eq!(tail_pick(&out, &shape, Some(&mask)).unwrap(), b'"' as i32);
            }
        }
    }

    /// The first masked step and every changed mask go full; a plain step in
    /// between keeps today's lead and doesn't reset the link.
    #[tokio::test]
    async fn the_first_mask_and_every_changed_mask_go_full() {
        let (a, b) = (ok_enum_words(), other_words());
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        let mut send = MaskSendCache::default();
        let mut recv = MaskRecvCache::default();
        let steps: [(Option<&[u32]>, bool); 6] = [
            (Some(&a), false),
            (Some(&a), true),
            (None, false),
            (Some(&a), true),
            (Some(&b), false),
            (Some(&a), false),
        ];
        for (i, (mask, repeat)) in steps.into_iter().enumerate() {
            let seq = i as u32 + 1;
            send_hidden_frames_cached(&downstream, seq, None, mask, &mut send, f16_hidden(1))
                .await
                .unwrap();
            let (lead, hid) = recv_hidden_frames(&upstream, false).await.unwrap();
            match mask {
                None => assert_eq!(lead, encode_wire_lead(seq, None), "plain lead unchanged"),
                Some(_) if repeat => assert_eq!(lead.data, repeat_lead_bytes(seq, None)),
                Some(words) => assert_eq!(lead, encode_wire_lead_masked(seq, None, words)),
            }
            let step = decode_upstream_step(&lead, &hid.unwrap(), false, &mut recv).unwrap();
            assert_eq!(step.mask.map(Result::unwrap).as_deref(), mask, "step {seq}");
        }
    }

    /// A repeat marker on a fresh receiver (nothing committed) is a miss: the
    /// tail runs no layer and answers the acknowledged mask-miss token. The
    /// head fails the task with the retry message, clears its send cache, and
    /// neither latches nor counts the link as acknowledged; the next masked
    /// step goes full.
    #[tokio::test]
    async fn a_repeat_on_a_fresh_receiver_fails_the_task_without_latching() {
        let owed_none = OwedAcks::default();
        let words = ok_enum_words();
        let w = test_factory().mask_width();
        let logits = rows(&[bad_then(w, b'"')]);
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        let mut link = MaskLink::default();
        // The head believes the tail holds `words`; the tail is fresh.
        link.send.record(0, &words);
        let mut recv = MaskRecvCache::default();
        let mut streak = 0;
        let (head, tail) = tokio::join!(
            masked_exchange(
                &downstream,
                1,
                None,
                &words,
                f16_hidden(1),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut link,
            ),
            tail_step(&upstream, &mut recv, &logits)
        );
        assert_eq!(tail, (1, Some(Err(MaskMiss))));
        let err = head.unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("backend error: {MASK_MISS_MESSAGE}")
        );
        assert!(!err.is_connection_fatal(), "{err}");
        assert!(!link.acked, "a miss never vouches for the link");
        assert!(
            link.refusal(std::time::Instant::now()).is_none(),
            "no latch"
        );
        assert!(link.send.is_empty(), "the head forgets the mask");

        // The miss reply's exact bytes: [-2, seq, ACK].
        let miss = upstream_reply_frames(
            &mut MaskLink::default(),
            &Ok(MASK_MISS_TOKEN),
            9,
            true,
            true,
        );
        assert_eq!(miss, vec![encode_token_reply(MASK_MISS_TOKEN, 9, true)]);
        let lanes: Vec<i32> = miss[0]
            .data
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(lanes, vec![-2, 9, MASK_ACK]);

        // The next task's first masked step goes full, and the tail answers it.
        let (head, tail) = tokio::join!(
            masked_exchange(
                &downstream,
                2,
                None,
                &words,
                f16_hidden(2),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut link,
            ),
            tail_step(&upstream, &mut recv, &logits)
        );
        assert_eq!(tail, (2, Some(Ok(words.clone()))));
        assert_eq!(head.unwrap(), b'"' as i32);
        assert!(link.acked);
    }

    /// The middle's step as `step_middle` runs it: read and decode the pair
    /// against its receive cache, then [`relay_middle_step`] with its own send
    /// cache. Returns whether it forwarded anything and dropped a warm resume.
    async fn cached_middle_step(
        mid_up: &Arc<tokio::sync::Mutex<ActivationServer>>,
        mid_down: &Arc<tokio::sync::Mutex<ActivationClient>>,
        seq_down: u32,
        recv: &mut MaskRecvCache,
        link: &mut MaskLink,
        fail_own_step: bool,
    ) -> (bool, bool) {
        let (up, down) = (mid_up.clone(), mid_down.clone());
        let (mut cache, owned) = (std::mem::take(recv), std::mem::take(link));
        let handle = tokio::runtime::Handle::current();
        let (cache, owned, out) = tokio::task::spawn_blocking(move || {
            let (lead, hid) = handle.block_on(recv_hidden_frames(&up, false)).unwrap();
            let step = decode_upstream_step(&lead, &hid.unwrap(), false, &mut cache).unwrap();
            let mut stage = LoopStage {
                handle,
                up,
                down: Some(down),
                link: owned,
                seq_up: step.seq,
                seq_down,
                logits: (Vec::new(), Vec::new()),
                fail_own: fail_own_step,
                forwarded: false,
                dropped_warm: false,
                ran: false,
                probe_budget: decode_budget(),
            };
            let _ = relay_middle_step(
                &mut stage,
                step.hidden,
                step.shape,
                step.position,
                step.mask,
            );
            let out = (stage.forwarded, stage.dropped_warm);
            (cache, stage.link, out)
        })
        .await
        .unwrap();
        *recv = cache;
        *link = owned;
        out
    }

    type Pipe = (
        Arc<tokio::sync::Mutex<ActivationClient>>,
        Arc<tokio::sync::Mutex<ActivationServer>>,
        Arc<tokio::sync::Mutex<ActivationClient>>,
        Arc<tokio::sync::Mutex<ActivationServer>>,
    );

    async fn three_stage_pipe() -> Pipe {
        let (head_c, mid_s) = loopback().await;
        let (mid_c, tail_s) = loopback().await;
        (
            Arc::new(tokio::sync::Mutex::new(head_c)),
            Arc::new(tokio::sync::Mutex::new(mid_s)),
            Arc::new(tokio::sync::Mutex::new(mid_c)),
            Arc::new(tokio::sync::Mutex::new(tail_s)),
        )
    }

    /// Head → middle → tail, miss at the tail: the middle repeats a mask the
    /// tail no longer holds, the tail answers the mask-miss token, the middle
    /// passes it up unchanged (acknowledged, not turned into a NACK), and the
    /// head fails the task without latching or counting the link as
    /// acknowledged.
    #[tokio::test]
    async fn a_miss_at_the_tail_reaches_the_head_through_a_middle() {
        let owed_none = OwedAcks::default();
        let words = ok_enum_words();
        let w = test_factory().mask_width();
        let logits = rows(&[bad_then(w, b'"')]);
        let (head_down, mid_up, mid_down, tail_up) = three_stage_pipe().await;
        let mut head_link = MaskLink::default();
        let mut mid_link = MaskLink::default();
        let mut mid_recv = MaskRecvCache::default();
        let mut tail_recv = MaskRecvCache::default();
        // The middle believes the tail holds `words`; the tail is fresh.
        mid_link.send.record(0, &words);
        let mut streak = 0;
        let (head, _, tail) = tokio::join!(
            masked_exchange(
                &head_down,
                1,
                None,
                &words,
                f16_hidden(1),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut head_link,
            ),
            cached_middle_step(&mid_up, &mid_down, 11, &mut mid_recv, &mut mid_link, false),
            tail_step(&tail_up, &mut tail_recv, &logits)
        );
        assert_eq!(tail, (11, Some(Err(MaskMiss))));
        let err = head.unwrap_err();
        assert!(err.to_string().contains(MASK_MISS_MESSAGE), "{err}");
        assert!(!head_link.acked, "the head never calls on_acked on a miss");
        assert!(head_link.refusal(std::time::Instant::now()).is_none());
        assert!(
            mid_link.send.is_empty(),
            "the middle forgets its downstream mask"
        );
        assert!(mid_link.refusal(std::time::Instant::now()).is_none());

        // The next step goes full on both hops and succeeds.
        let (head, _, tail) = tokio::join!(
            masked_exchange(
                &head_down,
                2,
                None,
                &words,
                f16_hidden(2),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut head_link,
            ),
            cached_middle_step(&mid_up, &mid_down, 12, &mut mid_recv, &mut mid_link, false),
            tail_step(&tail_up, &mut tail_recv, &logits)
        );
        assert_eq!(tail, (12, Some(Ok(words.clone()))));
        assert_eq!(head.unwrap(), b'"' as i32);
        assert!(head_link.acked);
    }

    /// The grammar rejects, at the head, the token the tail picked: here the
    /// parser row after `{` is past a lowered cap, so the mask allowed `{`
    /// but accepting it fails. The exchange had already ended, so the tail
    /// owes nothing and waits for the next activation as between requests;
    /// the head fails the task (`emit_token` commits after the exchange, and
    /// `step_first` clears the task), and the next task's masked step on the
    /// same link answers at once, with no stage waiting out a timeout.
    #[tokio::test]
    async fn a_grammar_failure_at_the_head_leaves_the_link_ready_for_the_next_task() {
        let owed_none = OwedAcks::default();
        let props: Vec<String> = (0..600).map(|i| format!("\"p{i}\":{{}}")).collect();
        let wide = format!(
            r#"{{"type":"object","properties":{{{}}}}}"#,
            props.join(",")
        );
        let capped = GrammarFactory::byte_level_with_row_cap_for_tests(2000);
        let w = capped.mask_width();
        let mut grammar = start_grammar(&capped.compile(&json_spec(&wide)).unwrap(), &[]).unwrap();
        let words = grammar_mask_words(&mut grammar, w).unwrap();
        let (picks_open, picks_quote) = (rows(&[bad_then(w, b'{')]), rows(&[bad_then(w, b'"')]));
        let (client, server) = loopback().await;
        let down = Arc::new(tokio::sync::Mutex::new(client));
        let up = Arc::new(tokio::sync::Mutex::new(server));
        let (mut link, mut recv, mut streak) = (MaskLink::default(), MaskRecvCache::default(), 0);
        let (head, tail) = tokio::join!(
            masked_exchange(
                &down,
                1,
                None,
                &words,
                f16_hidden(1),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut link,
            ),
            tail_step(&up, &mut recv, &picks_open)
        );
        assert_eq!(tail, (1, Some(Ok(words.clone()))));
        let token = head.unwrap();
        assert_eq!(token, b'{' as i32);
        let err = commit_grammar_token(Some(&mut grammar), token).unwrap_err();
        assert!(
            err.to_string()
                .contains("structured output generation failed"),
            "{err}"
        );

        // The next task, on the same link.
        let next = ok_enum_words();
        let started = std::time::Instant::now();
        let (head, tail) = tokio::join!(
            masked_exchange(
                &down,
                2,
                None,
                &next,
                f16_hidden(2),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut link,
            ),
            tail_step(&up, &mut recv, &picks_quote)
        );
        assert_eq!(tail, (2, Some(Ok(next))));
        assert_eq!(head.unwrap(), b'"' as i32);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(streak, 0, "no token wait timed out");
    }

    /// The best-effort side of the head failure above: the head commits the
    /// tail's `{` through `commit_task_token` (as `emit_token` does), the
    /// grammar fails on it and is dropped (counted, recorded on the task),
    /// the token stands and the task runs on. Its next step carries no mask,
    /// and goes down the same link at once as a plain step.
    #[tokio::test]
    async fn a_best_effort_grammar_failure_at_the_head_drops_it_and_the_next_step_goes_plain() {
        let props: Vec<String> = (0..600).map(|i| format!("\"p{i}\":{{}}")).collect();
        let wide = format!(
            r#"{{"type":"object","properties":{{{}}}}}"#,
            props.join(",")
        );
        let capped = GrammarFactory::byte_level_with_row_cap_for_tests(2000);
        let w = capped.mask_width();
        let spec = cascadia_types::GrammarSpec::best_effort_json_schema(wide.as_str());
        let mut active = active_task(
            4,
            Some(start_grammar(&capped.compile(&spec).unwrap(), &[]).unwrap()),
        );
        active.task.grammar = Some(spec);
        let words = grammar_mask_words(active.grammar.as_mut().unwrap(), w).unwrap();
        let (picks_open, picks_plain) = (rows(&[bad_then(w, b'{')]), rows(&[bad_then(w, b'"')]));
        let (client, server) = loopback().await;
        let down = Arc::new(tokio::sync::Mutex::new(client));
        let up = Arc::new(tokio::sync::Mutex::new(server));
        let (mut link, mut recv, mut streak) = (MaskLink::default(), MaskRecvCache::default(), 0);
        let owed_none = OwedAcks::default();
        let (head, tail) = tokio::join!(
            masked_exchange(
                &down,
                1,
                None,
                &words,
                f16_hidden(1),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut link,
            ),
            tail_step(&up, &mut recv, &picks_open)
        );
        assert_eq!(tail, (1, Some(Ok(words.clone()))));
        let token = head.unwrap();
        assert_eq!(token, b'{' as i32);
        let before = too_complex_count();
        assert!(!commit_task_token(&mut active.task, &mut active.grammar, token).unwrap());
        assert!(active.grammar.is_none() && active.task.grammar.is_none());
        assert!(active.task.grammar_dropped.get());
        assert!(too_complex_count() > before);

        // The task's next step: no mask, a plain step on the same link.
        let gf = structured::LazyGrammarFactory::ready(Ok(capped));
        let now = std::time::Instant::now();
        assert_eq!(
            step_mask_words(Some(&mut active), &gf, &link, 4, now).unwrap(),
            None
        );
        let started = std::time::Instant::now();
        let send = send_hidden_frames_cached(&down, 2, None, None, &mut link.send, f16_hidden(2));
        let (sent, tail) = tokio::join!(send, tail_step(&up, &mut recv, &picks_plain));
        sent.unwrap();
        assert_eq!(tail, (2, None));
        assert_eq!(
            recv_token_seq_checked(&down, 2, false, &owed_none)
                .await
                .unwrap(),
            BAD as i32,
            "the plain argmax"
        );
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(streak, 0, "no token wait timed out");

        // Under the limits engines build with, the same grammar takes `{`
        // and masks on: enforced, nothing dropped.
        let gf = test_factory();
        let mut enforced = active_task(
            4,
            Some(start_grammar(&gf.compile(&best_effort_spec(&wide)).unwrap(), &[]).unwrap()),
        );
        enforced.task.grammar = Some(best_effort_spec(&wide));
        assert!(
            !commit_task_token(&mut enforced.task, &mut enforced.grammar, b'{' as i32).unwrap()
        );
        assert!(enforced.grammar.is_some() && !enforced.task.grammar_dropped.get());
        grammar_mask_words(enforced.grammar.as_mut().unwrap(), gf.mask_width()).unwrap();
    }

    fn best_effort_spec(body: &str) -> cascadia_types::GrammarSpec {
        cascadia_types::GrammarSpec::best_effort_json_schema(body)
    }

    /// A middle resolves the upstream's marker from its own receive cache and
    /// re-encodes for its downstream with its own send cache. When it fails a
    /// step it decoded without forwarding it, its downstream still holds the
    /// older mask, so the upstream's next marker goes downstream full.
    #[tokio::test]
    async fn a_middle_re_encodes_and_a_step_it_did_not_forward_goes_down_full() {
        let (a, b) = (ok_enum_words(), other_words());
        let (head_down, mid_up, mid_down, tail_up) = three_stage_pipe().await;
        let mut head_send = MaskSendCache::default();
        let mut mid_link = MaskLink::default();
        let mut mid_recv = MaskRecvCache::default();
        let mut tail_recv = MaskRecvCache::default();
        let mut tail_leads = Vec::new();
        // (mask the head sends, whether the middle fails its own step)
        let steps: [(&[u32], bool); 4] = [(&a, false), (&a, false), (&b, true), (&b, false)];
        for (i, (words, fail)) in steps.into_iter().enumerate() {
            let seq = i as u32 + 1;
            send_hidden_frames_cached(
                &head_down,
                seq,
                None,
                Some(words),
                &mut head_send,
                f16_hidden(1),
            )
            .await
            .unwrap();
            let tail = async {
                if fail {
                    return;
                }
                let (lead, hid) = recv_hidden_frames(&tail_up, false).await.unwrap();
                tail_leads.push(lead.clone());
                let step =
                    decode_upstream_step(&lead, &hid.unwrap(), false, &mut tail_recv).unwrap();
                assert_eq!(step.mask.unwrap().unwrap(), words);
                let frame = relay_reply_frame(&Ok(b'"' as i32), step.seq, true);
                tail_up.lock().await.send(&frame).await.unwrap();
            };
            let (_, ()) = tokio::join!(
                cached_middle_step(
                    &mid_up,
                    &mid_down,
                    10 + seq,
                    &mut mid_recv,
                    &mut mid_link,
                    fail
                ),
                tail
            );
            let reply = recv_token_reply(
                &head_down,
                seq,
                decode_budget(),
                true,
                &OwedAcks::default(),
                &mut false,
            )
            .await;
            if fail {
                assert!(reply.is_err());
                // A failed step on the head's link clears its send cache.
                head_send.clear();
            } else {
                assert_eq!(reply.unwrap(), b'"' as i32);
            }
        }
        assert_eq!(tail_leads.len(), 3);
        assert_eq!(tail_leads[0], encode_wire_lead_masked(11, None, &a));
        assert_eq!(
            tail_leads[1].data,
            repeat_lead_bytes(12, None),
            "middle re-encodes as a marker"
        );
        assert_eq!(
            tail_leads[2],
            encode_wire_lead_masked(14, None, &b),
            "the tail never saw b: it goes full"
        );
    }

    /// The same, with the head keeping its cache across the middle's failure
    /// (the middle answered, so the head's frames were all decoded): the
    /// head's next frame is a marker, and the middle still sends full.
    #[tokio::test]
    async fn a_marker_from_upstream_goes_down_full_after_the_middle_dropped_a_step() {
        let (a, b) = (ok_enum_words(), other_words());
        let (head_down, mid_up, mid_down, tail_up) = three_stage_pipe().await;
        let mut head_send = MaskSendCache::default();
        let mut mid_link = MaskLink::default();
        let mut mid_recv = MaskRecvCache::default();
        let mut tail_recv = MaskRecvCache::default();
        // a (ok), b (middle fails), b again as a marker from the head.
        head_send.record(0, &a);
        mid_recv.commit(&a);
        mid_link.send.record(0, &a);
        tail_recv.commit(&a);
        send_hidden_frames_cached(&head_down, 1, None, Some(&b), &mut head_send, f16_hidden(1))
            .await
            .unwrap();
        cached_middle_step(&mid_up, &mid_down, 11, &mut mid_recv, &mut mid_link, true).await;
        assert!(recv_token_reply(
            &head_down,
            1,
            decode_budget(),
            true,
            &OwedAcks::default(),
            &mut false
        )
        .await
        .is_err());
        send_hidden_frames_cached(&head_down, 2, None, Some(&b), &mut head_send, f16_hidden(1))
            .await
            .unwrap();
        let tail = async {
            let (lead, hid) = recv_hidden_frames(&tail_up, false).await.unwrap();
            let step = decode_upstream_step(&lead, &hid.unwrap(), false, &mut tail_recv).unwrap();
            let frame = relay_reply_frame(&Ok(1), step.seq, true);
            tail_up.lock().await.send(&frame).await.unwrap();
            (lead, step.mask)
        };
        let (_, (lead, mask)) = tokio::join!(
            cached_middle_step(&mid_up, &mid_down, 12, &mut mid_recv, &mut mid_link, false),
            tail
        );
        assert_eq!(lead, encode_wire_lead_masked(12, None, &b));
        assert_eq!(mask, Some(Ok(b.clone())));
        assert_eq!(
            recv_token_reply(
                &head_down,
                2,
                decode_budget(),
                true,
                &OwedAcks::default(),
                &mut false
            )
            .await
            .unwrap(),
            1
        );
    }

    /// Every failed step on a link clears its send cache: a plain NACK, an
    /// acknowledged NACK, a timeout, a write error. A good reply keeps it.
    #[tokio::test]
    // The timeout knob is process-global: hold its lock for the whole wait.
    #[allow(clippy::await_holding_lock)]
    async fn the_sender_forgets_the_mask_on_every_failed_step() {
        let words = ok_enum_words();
        let replies = [
            (encode_token_with_seq(NACK_TOKEN, 5), false, false),
            (encode_token_reply(NACK_TOKEN, 5, true), true, false),
            (encode_token_reply(7, 5, true), true, true),
            (encode_token_with_seq(7, 5), false, true),
        ];
        for (reply, masked, kept) in replies {
            let (client, mut server) = loopback().await;
            server.send(&reply).await.unwrap();
            let downstream = Arc::new(tokio::sync::Mutex::new(client));
            let mut link = MaskLink::default();
            link.send.record(0, &words);
            let mut streak = 0;
            let got = wait_token_reply(
                &downstream,
                5,
                decode_budget(),
                masked,
                &OwedAcks::default(),
                &mut streak,
                &mut link,
            )
            .await;
            assert_eq!(got.is_ok(), kept, "{got:?}");
            assert_eq!(!link.send.is_empty(), kept, "{reply:?}");
        }

        // Silence on a plain step.
        let (client, _server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut link = MaskLink::default();
        link.send.record(0, &words);
        {
            let _knob = crate::timeout_knob_lock();
            cascadia_transport::set_activation_timeout_secs(1);
            let mut streak = 0;
            let got = wait_token_reply(
                &downstream,
                5,
                decode_budget(),
                false,
                &OwedAcks::default(),
                &mut streak,
                &mut link,
            )
            .await;
            cascadia_transport::set_activation_timeout_secs(0);
            assert!(matches!(got, Err(TokenWaitFailure::TimedOut(_))), "{got:?}");
        }
        assert!(link.send.is_empty(), "a timed-out plain step clears it");

        // A write error.
        let (mut client, server) = loopback().await;
        drop(server);
        client.close().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut send = MaskSendCache::default();
        send.record(0, &words);
        assert!(send_hidden_frames_cached(
            &downstream,
            1,
            None,
            Some(&words),
            &mut send,
            f16_hidden(1)
        )
        .await
        .is_err());
        assert!(send.is_empty(), "a failed write clears it");
    }

    /// A stage that predates the marker reads a repeat lead and its hidden,
    /// rejects the lead (today's decoder, the same as a full masked lead), and
    /// stays aligned: the same latch path as a full mask.
    #[tokio::test]
    async fn an_old_stage_rejects_a_repeat_lead_after_reading_both_frames() {
        let words = ok_enum_words();
        for want_pos in [false, true] {
            let pos = want_pos.then_some(4);
            let (client, server) = loopback().await;
            let downstream = Arc::new(tokio::sync::Mutex::new(client));
            let upstream = Arc::new(tokio::sync::Mutex::new(server));
            let mut send = MaskSendCache::default();
            send.record(0, &words);
            send_hidden_frames_cached(&downstream, 1, pos, Some(&words), &mut send, f16_hidden(1))
                .await
                .unwrap();
            send_hidden_frames_cached(&downstream, 2, pos, None, &mut send, f16_hidden(2))
                .await
                .unwrap();
            let (lead, hid) = recv_hidden_frames(&upstream, want_pos).await.unwrap();
            assert_eq!(lead.data, repeat_lead_bytes(1, pos));
            assert!(hid.is_some(), "both frames of the marker step are consumed");
            assert!(decode_wire_lead(&lead, want_pos).is_err());
            let (lead, hid) = recv_hidden_frames(&upstream, want_pos).await.unwrap();
            assert_eq!(decode_wire_lead(&lead, want_pos).unwrap(), (2, pos));
            assert_eq!(hid.unwrap(), f16_hidden(2), "the stream stayed aligned");
        }
    }

    /// A malformed masked lead, or a masked lead whose hidden has the wrong
    /// dtype, fails to decode and clears the receive cache: a marker after it
    /// misses. A marker with mask words after it is malformed.
    #[test]
    fn a_masked_decode_error_clears_the_receive_cache() {
        let words = ok_enum_words();
        let mut recv = MaskRecvCache::default();
        recv.commit(&words);
        let mut bad = encode_wire_lead(1, None);
        bad.data
            .extend_from_slice(&mask_count_lane(1, REPEAT as usize).to_le_bytes());
        push_mask_lanes(&mut bad.data, &words);
        bad.shape[2] = (bad.data.len() / 8) as u32;
        assert!(decode_upstream_step(&bad, &f16_hidden(1), false, &mut recv).is_err());
        let repeat = encode_wire_lead_repeat(2, None);
        let step = decode_upstream_step(&repeat, &f16_hidden(1), false, &mut recv).unwrap();
        assert_eq!(step.mask, Some(Err(MaskMiss)));

        let full = encode_wire_lead_masked(3, None, &words);
        let i8_hidden = WireTensor::new(WireDType::I8, [1, 1, 2], vec![0, 0]);
        assert!(decode_upstream_step(&full, &i8_hidden, false, &mut recv).is_err());
        let step = decode_upstream_step(&repeat, &f16_hidden(1), false, &mut recv).unwrap();
        assert_eq!(
            step.mask,
            Some(Err(MaskMiss)),
            "not committed before the hidden decoded"
        );
    }

    /// A late mask-miss reply echoing an older seq is discarded as stale and,
    /// unlike other late acknowledged replies, doesn't count as evidence that
    /// the chain masks; the wait returns its own token.
    #[tokio::test]
    async fn a_late_mask_miss_reply_is_discarded_as_stale() {
        let (client, mut server) = loopback().await;
        server
            .send(&encode_token_reply(MASK_MISS_TOKEN, 4, true))
            .await
            .unwrap();
        server.send(&encode_token_reply(9, 5, true)).await.unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut stale_ack = false;
        let got = recv_token_reply(
            &downstream,
            5,
            decode_budget(),
            true,
            &OwedAcks::default(),
            &mut stale_ack,
        )
        .await;
        assert_eq!(got.unwrap(), 9);
        assert!(
            !stale_ack,
            "a late mask miss proves nothing about the chain"
        );
        // A mask-miss token on a plain step is a desync, not a token.
        let (client, mut server) = loopback().await;
        server
            .send(&encode_token_reply(MASK_MISS_TOKEN, 6, true))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let got = recv_token_reply(
            &downstream,
            6,
            decode_budget(),
            false,
            &OwedAcks::default(),
            &mut false,
        )
        .await;
        assert!(matches!(got, Err(TokenWaitFailure::Other(_))), "{got:?}");
    }

    /// Packed plans carry full masks every step: the same masks twice encode
    /// to the same full frame.
    #[test]
    fn packed_plans_never_carry_the_marker() {
        let words = ok_enum_words();
        let plan: PlanRows = vec![Some((0, 3, 0))];
        let masks: PlanMasks = vec![Some(words.clone())];
        let one = encode_packed_plan(&plan, Some(&masks));
        let two = encode_packed_plan(&plan, Some(&masks));
        assert_eq!(one, two);
        assert!(one.data.len() > words.len() * 4, "the words travel in full");
        let (_, decoded) = decode_packed_plan(&one, 1).unwrap();
        let got = decoded.unwrap()[0].clone().unwrap();
        assert_eq!(&got[..words.len()], words.as_slice());
    }

    /// A middle that gets a marker it can't resolve answers the mask-miss
    /// token without forwarding anything (dropping any armed warm resume),
    /// acknowledged only once its chain below has acknowledged a masked step:
    /// a middle that can't vouch for the stages below answers unacknowledged.
    #[tokio::test]
    async fn a_miss_at_a_middle_answers_without_forwarding_and_vouches_only_when_acked() {
        let owed_none = OwedAcks::default();
        let words = ok_enum_words();
        for acked in [true, false] {
            let (head_down, mid_up, mid_down, tail_up) = three_stage_pipe().await;
            let mut head_link = MaskLink::default();
            head_link.send.record(0, &words);
            let mut mid_link = MaskLink {
                acked,
                ..MaskLink::default()
            };
            let mut mid_recv = MaskRecvCache::default();
            let mut streak = 0;
            let (head, (forwarded, dropped_warm)) = tokio::join!(
                masked_exchange(
                    &head_down,
                    1,
                    None,
                    &words,
                    f16_hidden(1),
                    decode_budget(),
                    &owed_none,
                    &mut streak,
                    &mut head_link,
                ),
                cached_middle_step(&mid_up, &mid_down, 11, &mut mid_recv, &mut mid_link, false)
            );
            assert!(!forwarded, "nothing forwarded on a miss");
            assert!(dropped_warm, "the armed warm resume is dropped");
            let nothing = tokio::time::timeout(Duration::from_secs(1), async {
                tail_up.lock().await.wait_readable().await
            })
            .await;
            assert!(nothing.is_err(), "the tail got nothing");
            let err = head.unwrap_err();
            if acked {
                assert!(err.to_string().contains(MASK_MISS_MESSAGE), "{err}");
                assert!(head_link.refusal(std::time::Instant::now()).is_none());
            } else {
                assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
            }
        }
    }

    /// The tail answers a miss acknowledged (it applies masks itself), and
    /// drops any armed warm resume.
    #[tokio::test]
    async fn a_miss_at_the_tail_is_always_acknowledged() {
        let words = ok_enum_words();
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        let mut send = MaskSendCache::default();
        send.record(0, &words);
        send_hidden_frames_cached(&downstream, 4, None, Some(&words), &mut send, f16_hidden(1))
            .await
            .unwrap();
        let handle = tokio::runtime::Handle::current();
        let up = upstream.clone();
        let dropped = tokio::task::spawn_blocking(move || {
            let (lead, hid) = handle.block_on(recv_hidden_frames(&up, false)).unwrap();
            let step =
                decode_upstream_step(&lead, &hid.unwrap(), false, &mut MaskRecvCache::default())
                    .unwrap();
            let mut stage = LoopStage {
                handle,
                up,
                down: None,
                link: MaskLink::default(),
                seq_up: step.seq,
                seq_down: 0,
                logits: (Vec::new(), Vec::new()),
                fail_own: false,
                forwarded: false,
                dropped_warm: false,
                ran: false,
                probe_budget: decode_budget(),
            };
            relay_last_step(
                &mut stage,
                step.hidden,
                step.shape,
                step.position,
                step.mask,
            )
            .unwrap();
            stage.dropped_warm
        })
        .await
        .unwrap();
        assert!(dropped);
        let (t, _) = downstream.lock().await.recv().await.unwrap();
        assert_eq!(t, encode_token_reply(MASK_MISS_TOKEN, 4, true));
    }

    /// A late mask-miss reply skipped by a control-ack read doesn't count as
    /// evidence that the chain masks.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_late_mask_miss_before_a_control_ack_is_no_evidence() {
        let (mut client, mut server) = loopback().await;
        server
            .send(&encode_token_reply(MASK_MISS_TOKEN, 3, true))
            .await
            .unwrap();
        let ack = WireTensor::new(WireDType::I8, [1, 1, 1], vec![6]);
        server.send(&ack).await.unwrap();
        let (got, seen) = read_control_ack(&mut client, Duration::from_secs(5), "ABORT").await;
        assert_eq!(got.unwrap(), ack);
        assert!(!seen.stale_ack);
    }

    // ---- the mask-support probe ----

    /// A short probe wait for tests; the real one is `MASK_PROBE_TIMEOUT`.
    const TEST_PROBE: Duration = Duration::from_millis(60);

    /// What a stage of the main build (the stage wire before masks) does
    /// with one step: read the lead and the hidden, decode the lead with
    /// today's decoder and, when that fails, return without answering, as
    /// its `step_last` does on a `?`. A plain step it answers `[42, seq]`.
    /// Returns whether it answered.
    async fn old_stage_step(
        up: &Arc<tokio::sync::Mutex<ActivationServer>>,
        want_pos: bool,
    ) -> bool {
        let (lead, hid) = recv_hidden_frames(up, want_pos).await.unwrap();
        assert!(hid.is_some(), "both frames of the step are consumed");
        let Ok((seq, _)) = decode_wire_lead(&lead, want_pos) else {
            return false;
        };
        up.lock()
            .await
            .send(&encode_token_with_seq(42, seq))
            .await
            .unwrap();
        true
    }

    /// A relay stage on `up` (and `down` for a middle) whose next step is
    /// decoded and dispatched exactly as `step_last` / `step_middle` do.
    /// Returns the stage after the step, for its flags and link.
    async fn relay_stage_step(
        up: &Arc<tokio::sync::Mutex<ActivationServer>>,
        down: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
        recv: &mut MaskRecvCache,
        want_pos: bool,
        seq_down: u32,
        probe_budget: Duration,
    ) -> (LoopStage, EngineResult<()>) {
        relay_stage_step_with(up, down, recv, want_pos, seq_down, probe_budget, |_| {}).await
    }

    /// [`relay_stage_step`] with the stage set up by `setup` before its step
    /// (its link's evidence, a failure of its own).
    async fn relay_stage_step_with(
        up: &Arc<tokio::sync::Mutex<ActivationServer>>,
        down: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
        recv: &mut MaskRecvCache,
        want_pos: bool,
        seq_down: u32,
        probe_budget: Duration,
        setup: impl FnOnce(&mut LoopStage) + Send + 'static,
    ) -> (LoopStage, EngineResult<()>) {
        let (up, mut cache) = (up.clone(), std::mem::take(recv));
        let handle = tokio::runtime::Handle::current();
        let w = test_factory().mask_width();
        let (cache, out) = tokio::task::spawn_blocking(move || {
            let (lead, hid) = handle.block_on(recv_hidden_frames(&up, want_pos)).unwrap();
            let step = decode_upstream_step(&lead, &hid.unwrap(), want_pos, &mut cache).unwrap();
            let tail = down.is_none();
            let mut stage = LoopStage {
                handle,
                up,
                down,
                link: MaskLink::default(),
                seq_up: step.seq,
                seq_down,
                logits: rows(&[bad_then(w, b'"')]),
                fail_own: false,
                forwarded: false,
                dropped_warm: false,
                ran: false,
                probe_budget,
            };
            setup(&mut stage);
            let res = relay_upstream_step(&mut stage, step, tail);
            (cache, (stage, res))
        })
        .await
        .unwrap();
        *recv = cache;
        out
    }

    /// The probe's exact bytes: today's lead lanes (position 0 when static),
    /// then the tagged `W` lane holding `MASK_PROBE`, no mask lanes; and a
    /// one-row F32 hidden of zeros. The answer is `[-3, seq, MASK_ACK]`.
    #[test]
    fn the_probe_frames_and_their_answer_have_exact_bytes() {
        for (pos, base) in [(None, 1u32), (Some(0), 2)] {
            let lead = encode_wire_lead_probe(7, pos);
            let mut want = encode_wire_lead(7, pos).data;
            want.extend_from_slice(
                &((((MASK_LEAD_TAG | base) as u64) << 32) | MASK_PROBE as u64).to_le_bytes(),
            );
            assert_eq!(lead.dtype, WireDType::I64);
            assert_eq!(lead.shape, [1, 1, base + 1]);
            assert_eq!(lead.data, want);
        }
        let hid = probe_hidden(3);
        assert_eq!(hid, WireTensor::new(WireDType::F32, [1, 1, 3], vec![0; 12]));
        assert_eq!(MASK_PROBE_OK_TOKEN, -3);
        let ok = encode_token_reply(MASK_PROBE_OK_TOKEN, 9, true);
        let mut want = (-3i32).to_le_bytes().to_vec();
        want.extend_from_slice(&9i32.to_le_bytes());
        want.extend_from_slice(&MASK_ACK.to_le_bytes());
        assert_eq!(ok, WireTensor::new(WireDType::I32, [1, 1, 3], want));
    }

    /// New decoders tell a probe from a repeat marker and from a mask; the
    /// main build's decoder rejects it as it rejects any masked lead.
    #[test]
    fn a_probe_lead_decodes_as_a_probe_and_an_old_decoder_rejects_it() {
        for want_pos in [false, true] {
            let pos = want_pos.then_some(0);
            let lead = encode_wire_lead_probe(5, pos);
            let (seq, p, mask) = decode_wire_lead_masks(&lead, want_pos).unwrap();
            assert_eq!((seq, p), (5, pos));
            assert!(matches!(mask, Some(LeadMask::Probe)), "{mask:?}");
            assert!(decode_wire_lead(&lead, want_pos).is_err(), "old decoder");
            let repeat = encode_wire_lead_repeat(5, pos);
            assert!(matches!(
                decode_wire_lead_masks(&repeat, want_pos).unwrap().2,
                Some(LeadMask::Wire(WireMask::Repeat))
            ));
            // A probe lead with mask lanes after it is malformed.
            let mut bad = lead.clone();
            bad.data.extend_from_slice(&0u64.to_le_bytes());
            bad.shape[2] += 1;
            assert!(decode_wire_lead_masks(&bad, want_pos).is_err());
        }
    }

    /// A chain that masks answers the probe at once; the head records the
    /// evidence and its first masked step goes full and gets its token.
    #[tokio::test]
    async fn a_new_tail_acknowledges_the_probe_at_once_then_the_masked_step_runs() {
        let owed_none = OwedAcks::default();
        let words = ok_enum_words();
        let (client, server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let upstream = Arc::new(tokio::sync::Mutex::new(server));
        let mut link = MaskLink::default();
        let mut recv = MaskRecvCache::default();
        assert!(needs_mask_probe(true, true, &link));
        let t0 = std::time::Instant::now();
        let (head, (stage, tail)) = tokio::join!(
            probe_exchange(
                &downstream,
                1,
                None,
                2,
                MASK_PROBE_TIMEOUT,
                &owed_none,
                &mut link
            ),
            relay_stage_step(&upstream, None, &mut recv, false, 0, TEST_PROBE)
        );
        let took = t0.elapsed();
        head.unwrap();
        tail.unwrap();
        assert!(took < Duration::from_secs(2), "answered at once: {took:?}");
        assert!(!stage.ran, "the probe runs no layer");
        assert!(link.acked, "evidence that the chain masks");
        assert!(
            !needs_mask_probe(true, true, &link),
            "evidence: no more probes"
        );
        assert!(link.send.is_empty(), "the probe sends no mask");

        let mut streak = 0;
        let (head, (_, tail)) = tokio::join!(
            masked_exchange(
                &downstream,
                2,
                None,
                &words,
                f16_hidden(2),
                decode_budget(),
                &owed_none,
                &mut streak,
                &mut link,
            ),
            relay_stage_step(&upstream, None, &mut recv, false, 0, TEST_PROBE)
        );
        tail.unwrap();
        assert_eq!(head.unwrap(), b'"' as i32);
    }

    /// An older tail reads both probe frames, fails the lead and answers
    /// nothing. The head gives up at its short probe wait, far under a token
    /// deadline, latches with the upgrade message, and the link stays
    /// aligned: the plain request after it gets its own token.
    #[tokio::test]
    async fn an_old_tail_leaves_the_probe_unanswered_and_the_head_latches_quickly() {
        let owed_none = OwedAcks::default();
        for i in 0..25u32 {
            for want_pos in [false, true] {
                let pos = want_pos.then_some(0);
                let (client, server) = loopback().await;
                let downstream = Arc::new(tokio::sync::Mutex::new(client));
                let upstream = Arc::new(tokio::sync::Mutex::new(server));
                let mut link = MaskLink::default();
                let t0 = std::time::Instant::now();
                let (head, answered) = tokio::join!(
                    probe_exchange(&downstream, 1, pos, 2, TEST_PROBE, &owed_none, &mut link),
                    old_stage_step(&upstream, want_pos)
                );
                let took = t0.elapsed();
                assert!(!answered, "an old stage never answers a probe");
                let err = head.unwrap_err();
                assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
                // A restarted new stage still loading its model is silent too.
                assert!(
                    err.to_string()
                        .contains("a stage that is still loading its model answers the same way"),
                    "{err}"
                );
                assert!(!err.is_connection_fatal(), "{err}");
                assert!(took >= TEST_PROBE, "{i}: {took:?}");
                assert!(took < decode_budget() / 4, "{i}: {took:?}");
                assert!(link.refusal(std::time::Instant::now()).is_some(), "latched");
                assert!(!link.acked);
                // A plain step on the same link: its own token.
                send_hidden_frames(&downstream, 2, pos.map(|_| 3), None, f16_hidden(2))
                    .await
                    .unwrap();
                assert!(old_stage_step(&upstream, want_pos).await);
                let tok = recv_token_reply(
                    &downstream,
                    2,
                    decode_budget(),
                    false,
                    &OwedAcks::default(),
                    &mut false,
                )
                .await
                .unwrap();
                assert_eq!(tok, 42, "{i}: the link stayed aligned");
            }
        }
    }

    /// A probe changes nothing at a new stage: the tail's receive cache
    /// keeps its last mask (a repeat after the probe still resolves), no
    /// layer runs, an armed warm resume stays armed, and the head's send
    /// cache keeps its last mask too. On a static (NPU) link the probe's
    /// position 0 neither runs the ring nor parks the prefill model.
    #[tokio::test]
    async fn a_probe_touches_no_cache_kv_or_position() {
        let owed_none = OwedAcks::default();
        let words = ok_enum_words();
        for want_pos in [false, true] {
            let pos = want_pos.then_some(0);
            let (client, server) = loopback().await;
            let downstream = Arc::new(tokio::sync::Mutex::new(client));
            let upstream = Arc::new(tokio::sync::Mutex::new(server));
            let mut link = MaskLink {
                acked: true,
                ..MaskLink::default()
            };
            let mut recv = MaskRecvCache::default();
            recv.commit(&words);
            link.send.record(0, &words);
            let (head, (stage, tail)) = tokio::join!(
                probe_exchange(&downstream, 1, pos, 2, TEST_PROBE, &owed_none, &mut link),
                relay_stage_step(&upstream, None, &mut recv, want_pos, 0, TEST_PROBE)
            );
            head.unwrap();
            tail.unwrap();
            assert!(!stage.ran, "no layer, no ring, no prefill park");
            assert!(!stage.dropped_warm, "a warm resume stays armed");
            assert_eq!(recv.last(), Some(words.as_slice()), "receive cache kept");
            assert!(link.send.repeats(0, &words), "send cache kept");
        }
    }

    /// Head → middle → tail: the middle forwards its own probe with its own
    /// seq and passes the tail's acknowledged answer up as `-3`,
    /// acknowledged, without running a layer.
    #[tokio::test]
    async fn a_middle_relays_the_probe_and_its_answer() {
        let owed_none = OwedAcks::default();
        let (head_c, mid_s) = loopback().await;
        let (mid_c, tail_s) = loopback().await;
        let head_down = Arc::new(tokio::sync::Mutex::new(head_c));
        let mid_up = Arc::new(tokio::sync::Mutex::new(mid_s));
        let mid_down = Arc::new(tokio::sync::Mutex::new(mid_c));
        let tail_up = Arc::new(tokio::sync::Mutex::new(tail_s));
        let mut link = MaskLink::default();
        let (mut mid_recv, mut tail_recv) = (MaskRecvCache::default(), MaskRecvCache::default());
        let mid_budget = TEST_PROBE.mul_f64(0.75);
        let (head, (mid, mid_res), (tail, tail_res)) = tokio::join!(
            probe_exchange(
                &head_down,
                1,
                None,
                2,
                MASK_PROBE_TIMEOUT,
                &owed_none,
                &mut link
            ),
            relay_stage_step(
                &mid_up,
                Some(mid_down.clone()),
                &mut mid_recv,
                false,
                77,
                mid_budget
            ),
            relay_stage_step(&tail_up, None, &mut tail_recv, false, 0, TEST_PROBE)
        );
        head.unwrap();
        mid_res.unwrap();
        tail_res.unwrap();
        assert!(mid.forwarded && !mid.ran, "forwarded, no layer run");
        assert!(!tail.ran);
        assert_eq!(tail.seq_up, 77, "the middle's own seq");
        assert!(link.acked);
    }

    /// Head → middle → old tail: the middle's shorter probe wait runs out
    /// first and its plain NACK reaches the head inside the head's own wait,
    /// which latches. A middle's probe wait is always shorter than the
    /// head's.
    #[tokio::test]
    async fn a_middle_above_an_old_tail_nacks_the_probe_inside_the_heads_wait() {
        let owed_none = OwedAcks::default();
        for layers in [(8, 16), (16, 24), (8, 31)] {
            let mid = probe_wait_budget(MASK_PROBE_TIMEOUT, &spec(false, false, layers, 32));
            let head = probe_wait_budget(MASK_PROBE_TIMEOUT, &spec(true, false, (0, 8), 32));
            assert_eq!(head, MASK_PROBE_TIMEOUT);
            assert!(mid < head, "{layers:?}: {mid:?} {head:?}");
            assert!(mid >= head / 2, "{layers:?}: {mid:?}");
        }
        for i in 0..20u32 {
            let (head_c, mid_s) = loopback().await;
            let (mid_c, tail_s) = loopback().await;
            let head_down = Arc::new(tokio::sync::Mutex::new(head_c));
            let mid_up = Arc::new(tokio::sync::Mutex::new(mid_s));
            let mid_down = Arc::new(tokio::sync::Mutex::new(mid_c));
            let tail_up = Arc::new(tokio::sync::Mutex::new(tail_s));
            let mut link = MaskLink::default();
            let mut mid_recv = MaskRecvCache::default();
            let head_budget = Duration::from_secs(2);
            let mid_budget = probe_wait_budget(head_budget, &spec(false, false, (8, 16), 32));
            let t0 = std::time::Instant::now();
            let (head, (mid, mid_res), answered) = tokio::join!(
                probe_exchange(&head_down, 1, None, 2, head_budget, &owed_none, &mut link),
                relay_stage_step(
                    &mid_up,
                    Some(mid_down.clone()),
                    &mut mid_recv,
                    false,
                    5,
                    mid_budget
                ),
                old_stage_step(&tail_up, false)
            );
            let took = t0.elapsed();
            assert!(!answered);
            assert!(mid_res.is_err(), "the middle's step failed");
            assert_eq!(
                mid.link.owed_late_ack,
                Some(1),
                "{i}: a late answer is owed upstream"
            );
            let err = head.unwrap_err();
            assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
            assert!(
                err.to_string().contains("acknowledgement"),
                "{i}: the middle's NACK, not the head's own timeout: {err}"
            );
            assert!(took < head_budget, "{i}: {took:?}");
            assert!(link.refusal(std::time::Instant::now()).is_some());
        }
    }

    /// A slow but new tail whose probe answer arrives after the head gave
    /// up: the next structured-output request drains it before refusing,
    /// and the acknowledged late answer clears the latch.
    #[tokio::test]
    async fn a_late_probe_answer_clears_the_latch_on_the_next_request() {
        let owed_none = OwedAcks::default();
        for i in 0..20u32 {
            let (client, server) = loopback().await;
            let downstream = Arc::new(tokio::sync::Mutex::new(client));
            let upstream = Arc::new(tokio::sync::Mutex::new(server));
            let mut link = MaskLink::default();
            let (head, seq) = tokio::join!(
                probe_exchange(&downstream, 1, None, 2, TEST_PROBE, &owed_none, &mut link),
                async {
                    let (lead, _) = recv_hidden_frames(&upstream, false).await.unwrap();
                    decode_wire_lead_masks(&lead, false).unwrap().0
                }
            );
            assert!(head.is_err());
            assert!(link.refusal(std::time::Instant::now()).is_some());
            // Nothing in the socket yet: the drain leaves the latch.
            drain_late_replies(&downstream, &OwedAcks::default(), &mut link).await;
            assert!(link.refusal(std::time::Instant::now()).is_some(), "{i}");
            upstream
                .lock()
                .await
                .send(&encode_token_reply(MASK_PROBE_OK_TOKEN, seq, true))
                .await
                .unwrap();
            until_readable(&downstream).await;
            drain_late_replies(&downstream, &OwedAcks::default(), &mut link).await;
            assert!(
                link.refusal(std::time::Instant::now()).is_none(),
                "{i}: unlatched"
            );
            assert!(link.acked, "{i}");
            assert!(!needs_mask_probe(true, true, &link));
        }
        // A late mask miss drained the same way is no evidence.
        let (client, mut server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut link = MaskLink::default();
        let now = std::time::Instant::now();
        let _ = link.on_probe_unanswered(now, &EngineError::Backend("silence".into()));
        server
            .send(&encode_token_reply(MASK_MISS_TOKEN, 1, true))
            .await
            .unwrap();
        until_readable(&downstream).await;
        drain_late_replies(&downstream, &OwedAcks::default(), &mut link).await;
        assert!(link.refusal(std::time::Instant::now()).is_some());
    }

    /// A late control ack drained before a JSON step settles its owed entry,
    /// so the next exchange's own ack is returned to its wait, not skipped as
    /// the old one (which would cost a RESTORE its whole budget).
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_drained_late_control_ack_settles_what_the_link_owes() {
        let (client, mut server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        owe_control_ack(&owed, OPCODE_RESTORE_ACK);
        let mut link = MaskLink {
            reply_owed: true,
            ..MaskLink::default()
        };
        let late = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 0]);
        server.send(&late).await.unwrap();
        until_readable(&downstream).await;
        drain_late_replies(&downstream, &owed, &mut link).await;
        assert!(lock_owed(&owed).is_empty(), "the late ack was drained");

        let own = WireTensor::new(WireDType::I8, [1, 1, 2], vec![OPCODE_RESTORE_ACK, 1]);
        server.send(&own).await.unwrap();
        let budget = Duration::from_secs(5);
        let mut seen = AckWaitSeen::default();
        let mut g = downstream.lock().await;
        let ack = recv_control_ack(
            &mut g,
            std::time::Instant::now() + budget,
            budget,
            &owed,
            OPCODE_RESTORE_ACK,
            "RESTORE",
            "test",
            &mut seen,
        )
        .await
        .unwrap();
        assert_eq!(
            ack.data,
            vec![OPCODE_RESTORE_ACK, 1],
            "this exchange's own ack"
        );
    }

    /// A token reply drained from the link clears what it owes: the
    /// downstream answers in order, so an earlier ack has come or never will.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_drained_token_reply_clears_the_owed_acks() {
        let (client, mut server) = loopback().await;
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let owed = OwedAcks::default();
        owe_control_ack(&owed, OPCODE_CAPTURE_ACK);
        let mut link = MaskLink {
            reply_owed: true,
            ..MaskLink::default()
        };
        server.send(&encode_token_reply(7, 3, false)).await.unwrap();
        until_readable(&downstream).await;
        drain_late_replies(&downstream, &owed, &mut link).await;
        assert!(lock_owed(&owed).is_empty());
        assert!(!link.reply_owed);
    }

    /// The head's latch check of a strict structured-output task, as submit
    /// and admission run it: the latched link read first, then the refusal.
    fn latched_refusal(
        handle: &tokio::runtime::Handle,
        downstream: Option<&Arc<tokio::sync::Mutex<ActivationClient>>>,
        owed: &OwedAcks,
        link: &mut MaskLink,
    ) -> Option<EngineError> {
        read_latched_link(handle, downstream, owed, link);
        let mut task = GenerationTask::new("j", "p").with_grammar(json_spec(OK_ENUM));
        latched_link_check(&mut task, link, std::time::Instant::now()).err()
    }

    /// A latched head reads a slow but new tail's late probe answer at the
    /// next structured-output request's submit, before it refuses: submit
    /// answers the HTTP request, so a refusal there must not outlive the
    /// answer already on the link. Run as the engine runs: a multi-thread
    /// runtime, entered from a plain thread.
    #[test]
    fn submit_reads_a_late_probe_answer_before_refusing() {
        let owed_none = OwedAcks::default();
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        for i in 0..10u32 {
            let (downstream, upstream, mut link, seq) = rt.block_on(async {
                let (client, server) = loopback().await;
                let downstream = Arc::new(tokio::sync::Mutex::new(client));
                let upstream = Arc::new(tokio::sync::Mutex::new(server));
                let mut link = MaskLink::default();
                let (head, seq) = tokio::join!(
                    probe_exchange(&downstream, 1, None, 2, TEST_PROBE, &owed_none, &mut link),
                    async {
                        let (lead, _) = recv_hidden_frames(&upstream, false).await.unwrap();
                        decode_wire_lead_masks(&lead, false).unwrap().0
                    }
                );
                assert!(head.is_err());
                (downstream, upstream, link, seq)
            });
            // Nothing on the link yet: still refused.
            assert!(
                latched_refusal(
                    rt.handle(),
                    Some(&downstream),
                    &OwedAcks::default(),
                    &mut link
                )
                .is_some(),
                "{i}"
            );
            rt.block_on(async {
                upstream
                    .lock()
                    .await
                    .send(&encode_token_reply(MASK_PROBE_OK_TOKEN, seq, true))
                    .await
                    .unwrap();
            });
            wait_readable(&rt, &downstream);
            assert!(
                latched_refusal(
                    rt.handle(),
                    Some(&downstream),
                    &OwedAcks::default(),
                    &mut link
                )
                .is_none(),
                "{i}: the late answer unlatched the link"
            );
            assert!(link.acked, "{i}");
        }
        // A late mask miss is no evidence: still refused.
        let (downstream, mut link) = rt.block_on(async {
            let (client, mut server) = loopback().await;
            server
                .send(&encode_token_reply(MASK_MISS_TOKEN, 1, true))
                .await
                .unwrap();
            let mut link = MaskLink::default();
            let now = std::time::Instant::now();
            let _ = link.on_probe_unanswered(now, &EngineError::Backend("silence".into()));
            (Arc::new(tokio::sync::Mutex::new(client)), link)
        });
        wait_readable(&rt, &downstream);
        assert!(latched_refusal(
            rt.handle(),
            Some(&downstream),
            &OwedAcks::default(),
            &mut link
        )
        .is_some());
    }

    /// Until the runtime has seen bytes on `downstream`, so the head's
    /// zero-budget drain finds them however loaded the machine is.
    async fn until_readable(downstream: &Arc<tokio::sync::Mutex<ActivationClient>>) {
        tokio::time::timeout(Duration::from_secs(30), async {
            downstream.lock().await.wait_readable().await
        })
        .await
        .expect("the reply reached the head")
        .unwrap();
    }

    /// [`until_readable`] from a plain thread.
    fn wait_readable(
        rt: &tokio::runtime::Runtime,
        downstream: &Arc<tokio::sync::Mutex<ActivationClient>>,
    ) {
        rt.block_on(until_readable(downstream));
    }

    /// A probe's own replies: an unacknowledged answer for its seq latches;
    /// stale replies for other seqs are skipped (an acknowledged one counts
    /// as evidence); a mismatched-shape frame is a link error that fails the
    /// task without latching.
    #[tokio::test]
    async fn the_probe_wait_reads_late_replies_and_judges_only_its_own() {
        // A stale acknowledged token, then the probe's answer.
        let (client, mut server) = loopback().await;
        server.send(&encode_token_reply(7, 4, true)).await.unwrap();
        server
            .send(&encode_token_reply(MASK_PROBE_OK_TOKEN, 5, true))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut link = MaskLink::default();
        let got =
            probe_wait_reply(&downstream, 5, TEST_PROBE, &OwedAcks::default(), &mut link).await;
        assert_eq!(got.unwrap(), MASK_PROBE_OK_TOKEN);
        assert!(link.acked);

        // A plain NACK for the probe's seq (a new middle whose tail is old).
        let (client, mut server) = loopback().await;
        server
            .send(&encode_token_with_seq(NACK_TOKEN, 5))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut link = MaskLink::default();
        let got =
            probe_wait_reply(&downstream, 5, TEST_PROBE, &OwedAcks::default(), &mut link).await;
        assert!(matches!(got, Err(TokenWaitFailure::NoAck(_))), "{got:?}");
        let err = link
            .probe_verdict(std::time::Instant::now(), got)
            .unwrap_err();
        assert!(err.to_string().contains(MASK_UPGRADE_ERROR));

        // A foreign frame: fail without latching.
        let (client, mut server) = loopback().await;
        server
            .send(&WireTensor::new(WireDType::I64, [1, 1, 1], vec![0; 8]))
            .await
            .unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut link = MaskLink::default();
        let got =
            probe_wait_reply(&downstream, 5, TEST_PROBE, &OwedAcks::default(), &mut link).await;
        assert!(matches!(got, Err(TokenWaitFailure::Other(_))), "{got:?}");
        assert!(link.probe_verdict(std::time::Instant::now(), got).is_err());
        assert!(
            link.refusal(std::time::Instant::now()).is_none(),
            "no latch"
        );

        // An acknowledged answer to the probe's seq that isn't the probe's is
        // no answer: the wait goes on to its end.
        let (client, mut server) = loopback().await;
        server.send(&encode_token_reply(7, 5, true)).await.unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut link = MaskLink::default();
        let got =
            probe_wait_reply(&downstream, 5, TEST_PROBE, &OwedAcks::default(), &mut link).await;
        assert!(matches!(got, Err(TokenWaitFailure::TimedOut(_))), "{got:?}");
    }

    /// A latch set by an unanswered probe refuses for a minute, then the next
    /// structured-output request probes again; a latch from a real masked
    /// step keeps the ten-minute window. Only a structured-output task on a
    /// multi-stage link without evidence probes.
    #[test]
    fn a_probe_latch_re_probes_after_a_minute() {
        let now = std::time::Instant::now();
        let sec = Duration::from_secs(1);
        let cause = EngineError::Backend("silence".into());
        let mut link = MaskLink::default();
        let err = link.on_probe_unanswered(now, &cause);
        assert!(err.to_string().contains(MASK_UPGRADE_ERROR), "{err}");
        assert!(link.refusal(now + MASK_PROBE_REPROBE_AFTER - sec).is_some());
        assert!(link.refusal(now + MASK_PROBE_REPROBE_AFTER).is_none());
        assert!(needs_mask_probe(true, true, &link), "probes again");

        let mut link = MaskLink {
            acked: true,
            ..MaskLink::default()
        };
        let err = link.on_unacked(now, &cause);
        assert!(
            !err.to_string().contains("still loading"),
            "a masked step's: {err}"
        );
        assert!(link.refusal(now + MASK_PROBE_REPROBE_AFTER).is_some());
        assert!(link.refusal(now + MASK_REPROBE_AFTER - sec).is_some());
        assert!(link.refusal(now + MASK_REPROBE_AFTER).is_none());
        assert!(needs_mask_probe(true, true, &link));

        assert!(
            !needs_mask_probe(false, true, &MaskLink::default()),
            "plain task"
        );
        assert!(
            !needs_mask_probe(true, false, &MaskLink::default()),
            "one stage"
        );
        let acked = MaskLink {
            acked: true,
            ..MaskLink::default()
        };
        assert!(!needs_mask_probe(true, true, &acked), "evidence");
    }

    /// Plain frames stay byte-identical with the probe in the build, and a
    /// late probe answer read by a plain step's wait is skipped by seq.
    #[tokio::test]
    async fn a_late_probe_answer_in_a_plain_wait_is_stale() {
        let (client, mut server) = loopback().await;
        server
            .send(&encode_token_reply(MASK_PROBE_OK_TOKEN, 1, true))
            .await
            .unwrap();
        server.send(&encode_token_with_seq(42, 2)).await.unwrap();
        let downstream = Arc::new(tokio::sync::Mutex::new(client));
        let mut stale_ack = false;
        let tok = recv_token_reply(
            &downstream,
            2,
            decode_budget(),
            false,
            &OwedAcks::default(),
            &mut stale_ack,
        )
        .await
        .unwrap();
        assert_eq!(tok, 42);
        assert!(stale_ack, "an acknowledged probe answer is evidence");
    }

    /// A middle whose own link below has proved it masks, and which can't
    /// forward the probe (its downstream is gone), answers an acknowledged
    /// NACK for the probe's seq. The head, whose link has no evidence yet
    /// (it restarted), fails the task at once as a lost step: no latch, no
    /// upgrade message, no wait for the probe's deadline.
    #[tokio::test]
    async fn an_acknowledged_nack_to_the_probe_fails_the_task_without_latching() {
        let owed_none = OwedAcks::default();
        for i in 0..20 {
            let (head_c, mid_s) = loopback().await;
            let (mid_c, _tail_s) = loopback().await;
            let head_down = Arc::new(tokio::sync::Mutex::new(head_c));
            let mid_up = Arc::new(tokio::sync::Mutex::new(mid_s));
            let mid_down = Arc::new(tokio::sync::Mutex::new(mid_c));
            let mut link = MaskLink::default();
            let mut mid_recv = MaskRecvCache::default();
            let t0 = std::time::Instant::now();
            let (head, (mid, mid_res)) = tokio::join!(
                probe_exchange(
                    &head_down,
                    1,
                    None,
                    2,
                    MASK_PROBE_TIMEOUT,
                    &owed_none,
                    &mut link
                ),
                relay_stage_step_with(
                    &mid_up,
                    Some(mid_down.clone()),
                    &mut mid_recv,
                    false,
                    9,
                    TEST_PROBE,
                    |s| {
                        s.link.acked = true;
                        s.fail_own = true;
                    }
                )
            );
            let took = t0.elapsed();
            assert!(mid_res.is_err(), "{i}: the middle's own failure");
            assert!(!mid.forwarded);
            let err = head.unwrap_err();
            assert!(matches!(err, EngineError::BatchAborted(_)), "{i}: {err:?}");
            assert!(!err.to_string().contains(MASK_UPGRADE_ERROR), "{i}: {err}");
            assert!(took < MASK_PROBE_TIMEOUT / 4, "{i}: {took:?}");
            assert!(
                link.refusal(std::time::Instant::now()).is_none(),
                "{i}: no latch"
            );
            assert!(
                link.acked,
                "{i}: an acknowledged answer shows the chain masks"
            );
        }
    }
}
