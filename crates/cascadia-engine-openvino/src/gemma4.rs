//! Gemma 4 multi-stage OpenVINO engine (`--engine gemma4`).
//!
//! Serves per-stage `gemma4_cached_v1.x` OV IR shards (exported by
//! `tools/export_gemma4.py`) across the TCP activation transport, single-stage
//! or pipeline-parallel. Own KV is OV internal state, reset between tasks.
//! `gemma4_cached_v1` trees (pre `sliding_window`) still load but attend past
//! the sliding window on long prompts; `load()` warns about them.
//!
//! Pipeline-dir layout:
//! ```text
//! <pipeline-dir>/
//!     pipeline_config.json
//!     tokenizer/                 # HF tokenizer.json + special tokens
//!     stage_0/openvino_model.{xml,bin}, stage_config.json
//!     stage_N/...
//! ```
//!
//! Wire format (downstream, per step): an absolute-position frame (relay stages
//! use it as their `position_ids` base and reset own KV when it is 0 — correct
//! for any prompt length), then the hidden activation (f32, matching the IR's
//! f32 ports; PLI rides inside it), then a self-describing cross-KV header
//! (sequence id, count, per-frame tag and start row) and that many cross-stage
//! shared-KV frames. A frame carries rows `[start, ctx)`: the first frame of a
//! head task starts at 0, later ones only the rows the step added.
//! The tail answers with the picked token. A structured-output task's
//! token-picking steps carry the grammar's token mask inside the hidden frame
//! and get an acknowledged reply (see "structured output on the stage wire"
//! below); every other step's frames are unchanged.
//!
//! Gemma 4 E2B/E4B reuse a few source layers' KV across later layers; when a
//! shared layer's source sits in an earlier stage, that KV crosses the wire as
//! `cross_kv.*` outputs → `external_kv.*` inputs, matched by source-identity tag
//! (`src_layer*2 + is_value`) so pairing is robust to port ordering and stage
//! count. Dense shards (no KV-sharing) have no such ports and take a zero-cost
//! hidden-only relay. Non-adjacent (multi-hop) KV sharing is rejected at load.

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
    MaskRecvCache, MaskSendCache, MASK_MISS_MESSAGE, MASK_MISS_TOKEN, MASK_PROBE,
    MASK_PROBE_OK_TOKEN, MASK_PROBE_REPROBE_AFTER, MASK_PROBE_TIMEOUT, REPEAT,
    STAGE_STEP_FAILED_MESSAGE, STAGE_STILL_ANSWERING_MESSAGE,
};
use cascadia_ov_genai_shim::{
    DType as ShimDType, Error as OvError, PluginConfig, Runtime as OvRuntime,
};
use cascadia_transport::{
    ActivationClient, ActivationServer, DType as WireDType, Tensor as WireTensor, MAX_RANK,
};
use cascadia_types::{
    Chunk, FinishReason, GenerationTask, LoadProgress, PeerLayout, ShardSpec, TaskId,
};
use futures::stream;
use serde::Deserialize;
use tokenizers::Tokenizer;
use tracing::{debug, error, info, warn};

use crate::warn_limit::{StepWarn, StepWarnLimiter};

// -------- pipeline / stage config --------

#[derive(Debug, Deserialize)]
struct PipelineConfig {
    model_id: String,
    num_stages: u32,
    #[serde(default)]
    num_layers: u32,
    #[serde(default)]
    num_kv_shared_layers: u32,
    #[serde(default)]
    hidden_size: u32,
    /// Per-layer-input width (E2B/E4B); 0 on exports without the side channel.
    #[serde(default)]
    pli_dim: u32,
}

/// Bytes per prompt token of the f32 hidden frame a stage sends: `hidden_size` plus one `pli_dim`
/// for each layer after this stage. The largest frame of a prefill; cross-KV frames are narrower.
fn hidden_frame_bytes_per_token(cfg: &PipelineConfig, layer_end: u32) -> usize {
    let tail = cfg.pli_dim as usize * cfg.num_layers.saturating_sub(layer_end) as usize;
    (cfg.hidden_size as usize + tail) * std::mem::size_of::<f32>()
}

/// The prompt bound for a stage that sends hidden frames downstream. A prefill sends one frame per
/// `chunk` tokens, so when a full span fits `MAX_TENSOR_BYTES` only the model window applies.
/// Otherwise (one pass is `usize::MAX`) the whole-prompt frame bound applies.
fn hidden_frame_prompt_window(
    window: Option<u32>,
    frame_bytes_per_token: usize,
    chunk: usize,
) -> Option<u32> {
    if chunk.saturating_mul(frame_bytes_per_token) <= cascadia_transport::MAX_TENSOR_BYTES {
        window
    } else {
        crate::forwarded_prompt_window(window, frame_bytes_per_token)
    }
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
    /// All gemma4 shards are stateful (own KV is OV internal state). The field
    /// is kept so the engine can reject a non-stateful (stateless/NPU) shard
    /// with a clear message — the gemma4 engine has no static-KV path.
    #[serde(default = "default_true")]
    stateful: bool,
    /// Local indices (within this stage) of layers whose own KV a LATER stage
    /// reuses — i.e. the source layers behind this stage's `cross_kv.*` outputs,
    /// in `cross_kv.0,1,…` order. Global source-layer id = `layer_start + this`.
    /// Used to tag each cross_kv frame on the wire by source id so the consumer
    /// pairs explicitly (not positionally). Empty unless this stage produces
    /// cross-stage shared KV.
    #[serde(default)]
    cross_stage_sources_local: Vec<u32>,
    /// The cross-stage shared-KV sources this stage CONSUMES, in
    /// `external_kv.0,1,…` order. Each carries the GLOBAL source-layer id used
    /// to match an incoming wire frame to the right `external_kv.*` input.
    #[serde(default)]
    external_shared_sources: Vec<ExternalSrc>,
    /// `gemma4_cached_v1` (no window band) or `gemma4_cached_v1.1` (sliding
    /// layers masked to `sliding_window`). Informational: echoed by the
    /// load-time warning, which keys off `layer_types`/`sliding_window`, not
    /// this string.
    #[serde(default)]
    export_version: Option<String>,
    /// Per-layer attention type of this stage's layers (`sliding_attention` /
    /// `full_attention`), as exported.
    #[serde(default)]
    layer_types: Vec<String>,
    /// Window baked into the stage's `sliding_attention` layers. Absent on
    /// pre-v1.1 exports, which let those layers attend to the whole prefix.
    #[serde(default)]
    sliding_window: Option<u32>,
    /// KV heads of the model's (sliding) layers, as exported.
    #[serde(default)]
    num_kv_heads: Option<u32>,
}

/// One entry of `external_shared_sources` in stage_config.json. Only the global
/// source-layer id is needed at runtime (to match cross-stage KV by source).
#[derive(Debug, Deserialize, Default, Clone)]
struct ExternalSrc {
    #[serde(default)]
    src_global_layer: u32,
    /// The source layer's attention type and head width, as exported; they fix
    /// the `[kvh, *, hd]` shape a frame for this source may have.
    #[serde(default)]
    layer_type: Option<String>,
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

/// True for a stage exported before `gemma4_cached_v1.1`: its sliding layers
/// attend to the whole prefix (correct only while the prompt is shorter than
/// the window, 512–1024 tokens on shipped Gemma 4 checkpoints). Nothing else
/// in this engine reads `export_version` (genai.rs only prefix-matches it to
/// name the engine), so this is the one place a stale tree is called out.
/// `load()` reports it for the stage being loaded only — the adjacency check's
/// read of `stage_{N-1}` would otherwise warn about the same tree twice.
fn sliding_layers_unwindowed(cfg: &StageConfig) -> bool {
    cfg.layer_types.iter().any(|t| t == "sliding_attention") && cfg.sliding_window.is_none()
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

fn f32_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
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

/// A relay's scrub decision for an incoming hidden frame at absolute wire
/// `position`. Position 0 is a new sequence: clear own KV, which REBUILDS the
/// request after a RESTORE on this rank (`restore_blob_clean` sets
/// `state_restored`; the cheap `reset_state` cannot scrub restore residue) and
/// cheap-resets otherwise. Any other position continues the current sequence,
/// so nothing is cleared: a RESTOREd warm turn never starts at 0, and its
/// restored state must survive to be decoded on.
fn relay_scrub_at_wire_position(
    position: i64,
    rt: &mut impl crate::runtime::OvStateClear,
    state_restored: &mut bool,
) -> EngineResult<()> {
    if position == 0 {
        crate::runtime::clear_ov_state(rt, state_restored)
    } else {
        Ok(())
    }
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

/// Decode a float output port's raw bytes to f32, by its reported dtype.
/// Shared by both output-reading paths (run_first / run_relay).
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

/// Pick the next token from a logits output, guarding the shape so a
/// rank-0 / zero-width / short logits buffer returns a clear error instead
/// of panicking with a slice/underflow.
fn argmax_logits(logits: &[f32], shape: &[usize]) -> EngineResult<i32> {
    let vocab = logits_vocab(logits, shape)?;
    Ok(argmax_last_row(logits, vocab))
}

/// The row width of a logits output, checked against the buffer.
fn logits_vocab(logits: &[f32], shape: &[usize]) -> EngineResult<usize> {
    let vocab = match shape.last() {
        Some(&v) if v > 0 => v,
        _ => {
            return Err(EngineError::Backend(format!(
                "logits output has empty/zero last dim: shape={shape:?}"
            )))
        }
    };
    if vocab > logits.len() {
        return Err(EngineError::Backend(format!(
            "logits len {} < vocab {vocab} (shape={shape:?})",
            logits.len()
        )));
    }
    Ok(vocab)
}

/// Normalize an output shape to a 3D `[batch, seq, hidden]` for the wire.
fn to_shape3(shape: &[usize]) -> [usize; 3] {
    match shape.len() {
        3 => [shape[0], shape[1], shape[2]],
        2 => [1, shape[0], shape[1]],
        _ => [1, 1, shape.last().copied().unwrap_or(0)],
    }
}

/// Pack a Gemma 4 `cross_kv.*` output (rank-4 `[1,kvh,ctx,hd]`) into a rank-3
/// wire frame `[kvh,ctx,hd]`. The batch dim is always 1 (single sequence) and
/// the transport caps tensor rank at MAX_RANK=3, so we drop it; the receiver
/// restores it. Payload is unchanged (dropping a unit dim leaves the element
/// count identical), so the transport's strict `payload == shape*dtype` check
/// still holds. Errors if the output dtype is not F32 (the gemma4 IR emits f32
/// KV; mislabeling it would corrupt the consumer) or the shape is not rank-4
/// batch-1.
fn pack_cross_kv_frame(
    dt: ShimDType,
    shape4: &[usize],
    bytes: Vec<u8>,
) -> EngineResult<WireTensor> {
    if dt != ShimDType::F32 {
        return Err(EngineError::Backend(format!(
            "cross_kv output dtype is {dt:?}, expected F32 (the gemma4 IR emits f32 KV); \
             the wire frame would mislabel it"
        )));
    }
    if shape4.len() != 4 || shape4[0] != 1 {
        return Err(EngineError::Backend(format!(
            "cross_kv output shape {shape4:?} is not [1,kvh,ctx,hd]"
        )));
    }
    let ws = [shape4[1] as u32, shape4[2] as u32, shape4[3] as u32];
    Ok(WireTensor::new(WireDType::F32, ws, bytes))
}

/// First element of every cross-KV header. Marks the sequence/start-row layout,
/// so a peer on the older tags-only layout fails the header check instead of
/// having its frames read as deltas.
const CROSS_KV_HEADER_MAGIC: i64 = 0x4B56_4432; // "KVD2"

/// Encode the cross-KV header: an I64 frame
/// `[MAGIC, seq, count, (tag, start) * count]`. `seq` names the sequence (one
/// head task) the frames belong to. The tag identifies the frame's source layer
/// and key/value role (`src_global_layer * 2 + is_value`), so the consumer reads
/// exactly the right number of frames (desync-proof) and matches each to its
/// `external_kv.*` input by tag (order- and stage-count-independent). `start` is
/// the first context row the frame carries: 0 replaces the consumer's copy,
/// anything else appends to it. Always sent — a count of 0 means no cross-stage
/// KV (single-stage / dense shards).
fn encode_cross_kv_header(seq: u64, entries: &[(i64, i64)]) -> WireTensor {
    let mut vals = Vec::with_capacity(3 + entries.len() * 2);
    vals.push(CROSS_KV_HEADER_MAGIC);
    vals.push(seq as i64);
    vals.push(entries.len() as i64);
    for (tag, start) in entries {
        vals.push(*tag);
        vals.push(*start);
    }
    let n = vals.len() as u32;
    WireTensor::new(WireDType::I64, [1, 1, n], i64_to_bytes(&vals))
}

/// Decode + validate the cross-KV header (see [`encode_cross_kv_header`]).
/// Returns the sequence id and `(tag, start)` for each frame that follows.
fn decode_cross_kv_header(t: &WireTensor) -> EngineResult<(u64, Vec<(i64, i64)>)> {
    if t.dtype != WireDType::I64 || t.data.len() < 24 || !t.data.len().is_multiple_of(8) {
        return Err(EngineError::Backend(format!(
            "expected an I64 cross-KV header frame, got dtype={:?} len={} — likely a \
             desynced activation stream",
            t.dtype,
            t.data.len()
        )));
    }
    let vals: Vec<i64> = t
        .data
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if vals[0] != CROSS_KV_HEADER_MAGIC {
        return Err(EngineError::Backend(format!(
            "cross-KV header starts with {} instead of the start-row marker — the upstream \
             stage runs a different engine build",
            vals[0]
        )));
    }
    let count = vals[2];
    if count < 0 || (count as usize) * 2 != vals.len() - 3 {
        return Err(EngineError::Backend(format!(
            "cross-KV header declares {count} frames but carries {} values",
            vals.len() - 3
        )));
    }
    let entries = vals[3..].chunks_exact(2).map(|p| (p[0], p[1])).collect();
    Ok((vals[1] as u64, entries))
}

/// A fresh id for one head task's shared-KV sequence. Random per process, so a
/// stream from another head (or an earlier run) cannot pass for this one.
fn new_sequence_id() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(N.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    h.finish()
}

/// True when the stage's KV state is stored as f32, i.e. a row read back from
/// state equals the row the step computed. A compressed KV cache
/// (KV_CACHE_PRECISION u8/f16/…) rounds it on store, so the rows a delta
/// assumes the consumer holds would differ from what the full send fed. The
/// CLI knob is applied first and raw OV properties after, so the last match wins.
fn kv_state_is_f32(kv_cache_precision: Option<&str>, ov_properties: &[(String, String)]) -> bool {
    ov_properties
        .iter()
        .rev()
        .find(|(k, _)| k.eq_ignore_ascii_case("KV_CACHE_PRECISION"))
        .map(|(_, v)| v.as_str())
        .or(kv_cache_precision)
        .is_none_or(|v| v.trim().eq_ignore_ascii_case("f32"))
}

/// Rows `[from, to)` of a `[kvh, ctx, hd]` f32 tensor, kept per head.
fn kv_rows(bytes: &[u8], kvh: usize, ctx: usize, hd: usize, from: usize, to: usize) -> Vec<u8> {
    if from == 0 && to == ctx {
        return bytes.to_vec();
    }
    let row = hd * 4;
    let mut out = Vec::with_capacity(kvh * (to - from) * row);
    for h in 0..kvh {
        let base = h * ctx * row;
        out.extend_from_slice(&bytes[base + from * row..base + to * row]);
    }
    out
}

/// What a producer sent of one tag in the current sequence: the context length,
/// and the rows its last step computed (`[fresh_from, len)`).
struct SentKv {
    len: usize,
    fresh_from: usize,
    fresh: Vec<u8>,
}

/// Producer half of the shared-KV link: decides, per tag and step, whether the
/// consumer can be sent just the new rows.
struct CrossKvSender {
    /// False when the KV state may be stored lossy (see [`kv_state_is_f32`]):
    /// every frame is then a full one, as before deltas existed.
    deltas: bool,
    seq: u64,
    sent: std::collections::HashMap<i64, SentKv>,
}

impl CrossKvSender {
    fn new(deltas: bool) -> Self {
        Self {
            deltas,
            seq: 0,
            sent: std::collections::HashMap::new(),
        }
    }

    /// The frame for one shared-KV output and its start row. Rows only grow
    /// (the exporter's `cross_kv` is `cat(past, new)` along ctx; sliding layers
    /// bound attention by mask, not by trimming the cache), so a step that
    /// extends exactly what this sequence sent last time ships only its new
    /// rows. Everything else sends the whole tensor from row 0: a new `seq`
    /// (new task, restore), a tensor that did not grow by `tokens` (a windowed
    /// cache), or last step's rows reading back different (lossy state).
    #[allow(clippy::too_many_arguments)]
    fn frame(
        &mut self,
        seq: u64,
        tag: i64,
        position: i64,
        tokens: usize,
        dt: ShimDType,
        shape4: &[usize],
        bytes: Vec<u8>,
    ) -> EngineResult<(i64, WireTensor)> {
        if seq != self.seq {
            self.seq = seq;
            self.sent.clear();
        }
        let full = pack_cross_kv_frame(dt, shape4, bytes)?;
        let [kvh, ctx, hd] = full.shape.map(|d| d as usize);
        let start = match (self.deltas, self.sent.get(&tag), usize::try_from(position)) {
            (true, Some(s), Ok(p))
                if s.len > 0
                    && s.len == p
                    && ctx == p + tokens
                    && kv_rows(&full.data, kvh, ctx, hd, s.fresh_from, s.len) == s.fresh =>
            {
                p
            }
            _ => 0,
        };
        let fresh_from = ctx.saturating_sub(tokens);
        self.sent.insert(
            tag,
            SentKv {
                len: ctx,
                fresh_from,
                fresh: kv_rows(&full.data, kvh, ctx, hd, fresh_from, ctx),
            },
        );
        if start == 0 {
            return Ok((0, full));
        }
        let rows = kv_rows(&full.data, kvh, ctx, hd, start, ctx);
        let ws = [kvh as u32, (ctx - start) as u32, hd as u32];
        Ok((start as i64, WireTensor::new(WireDType::F32, ws, rows)))
    }
}

/// One accumulated shared-KV tensor, `[kvh, ctx, hd]` f32, contiguous, and the
/// sequence it belongs to.
struct KvTensor {
    seq: u64,
    kvh: usize,
    ctx: usize,
    hd: usize,
    data: Vec<u8>,
}

/// Context cap for held shared KV when the tree's config states no
/// `max_position_embeddings`: the longest Gemma 4 window (262,144 on 31B), so a
/// missing config never rejects a real context.
const SHARED_KV_MAX_CTX_FALLBACK: usize = 262_144;

/// The model's text config, from the copy the exporter puts next to the
/// tokenizer (`text_config` when nested), or the pipeline dir's own config.json.
fn read_text_config(pipeline_dir: &Path) -> Option<serde_json::Value> {
    ["tokenizer/config.json", "config.json"]
        .iter()
        .find_map(|f| {
            let mut v: serde_json::Value =
                serde_json::from_slice(&std::fs::read(pipeline_dir.join(f)).ok()?).ok()?;
            Some(match v.get_mut("text_config") {
                Some(t) => t.take(),
                None => v,
            })
        })
}

/// A positive integer field of a config object.
fn cfg_usize(cfg: &serde_json::Value, key: &str) -> Option<usize> {
    cfg.get(key)?
        .as_u64()
        .filter(|&m| m > 0)
        .and_then(|m| usize::try_from(m).ok())
}

/// `max_position_embeddings` from the model's text config.
fn read_max_ctx(pipeline_dir: &Path) -> Option<usize> {
    cfg_usize(&read_text_config(pipeline_dir)?, "max_position_embeddings")
}

/// The `(kvh, hd)` each consumed source's frames must have, in
/// `external_shared_sources` order — the same rule the exporter sizes the
/// `external_kv.*` ports by: full-attention layers use the global head count and
/// width where the model has them. A source whose shape cannot be worked out is
/// a load error, since the consumer could not bound what it holds.
fn external_kv_dims(
    stage: &StageConfig,
    text: Option<&serde_json::Value>,
) -> EngineResult<Vec<(usize, usize)>> {
    stage
        .external_shared_sources
        .iter()
        .map(|e| {
            let src = e.src_global_layer;
            let layer_type = e.layer_type.clone().or_else(|| {
                text?
                    .get("layer_types")?
                    .get(src as usize)?
                    .as_str()
                    .map(str::to_string)
            });
            let full = layer_type.as_deref() == Some("full_attention");
            let local_kvh = text
                .and_then(|t| cfg_usize(t, "num_key_value_heads"))
                .or(stage.num_kv_heads.map(|k| k as usize));
            let kvh = if full {
                text.and_then(|t| cfg_usize(t, "num_global_key_value_heads"))
                    .or(local_kvh)
            } else {
                local_kvh
            };
            let local_hd = text.and_then(|t| cfg_usize(t, "head_dim"));
            let hd = e.head_dim.map(|h| h as usize).or(if full {
                text.and_then(|t| cfg_usize(t, "global_head_dim"))
                    .or(local_hd)
            } else {
                local_hd
            });
            match (layer_type, kvh, hd) {
                (Some(_), Some(kvh), Some(hd)) => Ok((kvh, hd)),
                _ => Err(EngineError::ShardRejected(format!(
                    "cannot tell the shape of cross-stage KV from source layer {src}: \
                     stage_config.json and the model config give no layer type, KV head count \
                     or head width for it"
                ))),
            }
        })
        .collect()
}

/// Bytes of a `[kvh, ctx, hd]` f32 tensor, or None if that overflows.
fn kv_bytes(kvh: usize, ctx: usize, hd: usize) -> Option<usize> {
    kvh.checked_mul(ctx)?.checked_mul(hd)?.checked_mul(4)
}

/// The shared KV a consumer stage has received this task, per wire tag. Fed
/// whole to the `external_kv.*` inputs each step; frames replace (start 0) or
/// append to it.
struct SharedKvBuf {
    /// Most context rows a held tensor may reach: the model's window. Each
    /// frame is bounded by the transport, but appends are not, so a peer (or a
    /// bug) could otherwise grow a tensor without limit.
    max_ctx: usize,
    /// `(kvh, hd)` each consumed tag's frames must have. With `max_ctx` this
    /// bounds a held tensor at `kvh * max_ctx * hd * 4` bytes.
    expected: std::collections::HashMap<i64, (usize, usize)>,
    tensors: std::collections::HashMap<i64, KvTensor>,
}

impl SharedKvBuf {
    fn new(max_ctx: usize, expected: std::collections::HashMap<i64, (usize, usize)>) -> Self {
        Self {
            max_ctx,
            expected,
            tensors: std::collections::HashMap::new(),
        }
    }

    fn clear(&mut self) {
        self.tensors.clear();
    }

    /// Apply one frame (`shape` = `[kvh, rows, hd]`) of sequence `seq` at
    /// `position`. An append must continue the same sequence at exactly the
    /// held length, which is also the step's position, with the same heads and
    /// width; anything else is an error and leaves the held tensor untouched —
    /// the two ends disagree on what was sent, and feeding either would be garbage.
    fn apply(
        &mut self,
        seq: u64,
        position: i64,
        tag: i64,
        start: i64,
        shape: [u32; 3],
        data: Vec<u8>,
    ) -> EngineResult<()> {
        let [kvh, n, hd] = shape.map(|d| d as usize);
        if self.expected.get(&tag) != Some(&(kvh, hd)) {
            return Err(EngineError::Backend(format!(
                "cross-KV frame (tag {tag}) has shape {shape:?}, but this stage's input for it \
                 takes [kvh, hd] = {:?}",
                self.expected.get(&tag)
            )));
        }
        if kv_bytes(kvh, n, hd) != Some(data.len()) {
            return Err(EngineError::Backend(format!(
                "cross-KV frame (tag {tag}) carries {} bytes for shape {shape:?}",
                data.len()
            )));
        }
        if start == 0 {
            if n > self.max_ctx {
                return Err(EngineError::Backend(format!(
                    "cross-KV frame (tag {tag}) carries {n} context rows, past the model's \
                     window of {}",
                    self.max_ctx
                )));
            }
            self.tensors.insert(
                tag,
                KvTensor {
                    seq,
                    kvh,
                    ctx: n,
                    hd,
                    data,
                },
            );
            return Ok(());
        }
        let held = self.tensors.get_mut(&tag);
        let Some(t) = held.filter(|t| {
            start == position && t.seq == seq && t.ctx as i64 == start && t.kvh == kvh && t.hd == hd
        }) else {
            let have = self
                .tensors
                .get(&tag)
                .map(|t| format!("seq {:x} [{}, {}, {}]", t.seq, t.kvh, t.ctx, t.hd));
            return Err(EngineError::Backend(format!(
                "cross-KV frame (tag {tag}, seq {seq:x}, position {position}) appends at row \
                 {start} with shape {shape:?}, but this stage holds {} — the stages disagree on \
                 the shared KV sent so far",
                have.as_deref().unwrap_or("nothing")
            )));
        };
        // Grow in place: move each head's rows to its new stride, last head
        // first so no source is overwritten before it moves, then fill the gap.
        // reserve_exact keeps the buffer at its real size instead of doubling.
        let row = hd * 4;
        let old = t.ctx;
        let grown = old
            .checked_add(n)
            .filter(|&c| c <= self.max_ctx)
            .and_then(|c| Some((c, kv_bytes(kvh, c, hd)?)));
        let Some((new, bytes)) = grown else {
            return Err(EngineError::Backend(format!(
                "cross-KV frame (tag {tag}) would grow the shared KV from {old} to {old} + {n} \
                 context rows, past the model's window of {}",
                self.max_ctx
            )));
        };
        t.data.reserve_exact(bytes - t.data.len());
        t.data.resize(bytes, 0);
        for h in (0..kvh).rev() {
            t.data
                .copy_within(h * old * row..(h + 1) * old * row, h * new * row);
            t.data[h * new * row + old * row..(h + 1) * new * row]
                .copy_from_slice(&data[h * n * row..(h + 1) * n * row]);
        }
        t.ctx = new;
        Ok(())
    }

    /// The full `[1, kvh, ctx, hd]` tensor held for `tag`.
    fn get(&self, tag: i64) -> Option<([usize; 4], &[u8])> {
        self.tensors
            .get(&tag)
            .map(|t| ([1, t.kvh, t.ctx, t.hd], t.data.as_slice()))
    }
}

/// Apply one step's cross-KV frames to `buf`. Every step must carry a frame
/// for each consumed tag, once: the buffer outlives the step, so a missing tag
/// would otherwise be fed last step's rows.
fn ingest_cross_kv(
    buf: &mut SharedKvBuf,
    inputs: &[ExternalKvIn],
    position: i64,
    seq: u64,
    entries: &[(i64, i64)],
    frames: Vec<WireTensor>,
) -> EngineResult<()> {
    let mut seen = std::collections::HashSet::new();
    for (&(tag, start), wt) in entries.iter().zip(frames) {
        if !inputs.iter().any(|e| e.tag == tag) || !seen.insert(tag) {
            return Err(EngineError::Backend(format!(
                "cross-KV frame tag {tag} is not one this stage consumes, or repeats in one step"
            )));
        }
        if wt.dtype != WireDType::F32 {
            return Err(EngineError::Backend(format!(
                "cross-KV frame (tag {tag}) has dtype {:?}, expected F32",
                wt.dtype
            )));
        }
        buf.apply(seq, position, tag, start, wt.shape, wt.data)?;
    }
    Ok(())
}

/// Parse a `cross_kv.{i}.key|value` / `external_kv.{i}.key|value` port name into
/// its `(index, is_value)`. Returns None for any other port.
fn parse_kv_port(name: &str, prefix: &str) -> Option<(usize, bool)> {
    let rest = name.strip_prefix(prefix)?;
    let mut it = rest.split('.');
    let idx: usize = it.next()?.parse().ok()?;
    let is_value = match it.next()? {
        "value" => true,
        "key" => false,
        _ => return None,
    };
    Some((idx, is_value))
}

/// A `cross_kv.*` output this stage produces: the OV output port index + the
/// wire tag (`src_global_layer * 2 + is_value`) identifying the source layer
/// and key/value role.
#[derive(Clone)]
struct CrossKvOut {
    out_idx: usize,
    tag: i64,
}

/// An `external_kv.*` input this stage consumes: the IR port name + the wire tag
/// (`src_global_layer * 2 + is_value`) it must be fed from.
#[derive(Clone)]
struct ExternalKvIn {
    name: String,
    tag: i64,
}

/// Encode the absolute start-position as its own framed wire tensor (I64
/// `[1,1,1]`), sent before each hidden activation. Relay stages use it directly
/// as their `position_ids` base and reset their stateful KV when it is 0 (start
/// of a new sequence) — so a 1-token prompt is handled correctly, unlike a
/// `seq_len > 1` heuristic. The transport requires `payload_len == shape*dtype`
/// and MAX_RANK=3 leaves no spare slot in the hidden tensor, so position rides
/// as its own frame. Paired with `decode_wire_position` — keep the two in sync.
fn encode_wire_position(position: i64) -> WireTensor {
    WireTensor::new(WireDType::I64, [1, 1, 1], position.to_le_bytes().to_vec())
}

/// Decode + strictly validate a wire position frame. Must be I64 with exactly
/// 8 payload bytes; anything else (a desynced stream, or a stateful peer that
/// sent a hidden tensor where a position was expected) is a hard error rather
/// than a silently zero-padded wrong position.
fn decode_wire_position(t: &WireTensor) -> EngineResult<i64> {
    if t.dtype != WireDType::I64 || t.data.len() != 8 {
        return Err(EngineError::Backend(format!(
            "expected an I64 8-byte position frame, got dtype={:?} len={} — likely a \
             desynced activation stream",
            t.dtype,
            t.data.len()
        )));
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&t.data);
    Ok(i64::from_le_bytes(b))
}

// -------- Engine --------

struct ActiveTask {
    task: GenerationTask,
    prompt_ids: Vec<i64>,
    generated: Vec<i32>,
    last_text: String,
    prefilled: bool,
    last_token: i32,
    /// Option B: leading entries of `generated` that are the resume seed. The
    /// kv_coord capture key must SKIP them — `prompt_ids` already carries the
    /// resume ids, so counting the seed again keys the blob at a depth that
    /// never matches the fed sequence (same defect dist_spec fixed).
    resume_seed_len: usize,
    /// Shared-KV sequence id this task's frames carry downstream. New per task,
    /// so a warm task never appends to the previous task's rows.
    kv_seq: u64,
    /// Issue-34: leading prompt tokens already warm in the OV state (RESTOREd). Prefill feeds only
    /// `prompt_ids[warm_prefix..]`. 0 ⇒ cold (default path unchanged).
    warm_prefix: usize,
    /// Wall-clock when the task became active. Used to compute the
    /// final tok/s the engine prints in its `task done` log line.
    started: std::time::Instant,
    /// Cumulative time inside `run_first` (stage_0 compute + read).
    t_alpha_compute: std::time::Duration,
    /// Cumulative time inside `send_hidden_downstream` +
    /// `recv_token_from_downstream` — i.e. wire send + downstream wait + recv.
    t_wire: std::time::Duration,
    /// The grammar matcher of a structured-output task, advanced over every
    /// token in `generated`. `None` for every other task (unmasked path).
    grammar: Option<GrammarMask>,
}

/// One prefill span's end. Prompt segment (`i < seed_split`): the engine's
/// normal folding, `prefill_chunk()`-sized. Seed segment (`i >= seed_split`):
/// T=1, mirroring the donor's token-by-token decode fold — see the resumed-
/// prefill comment in `step_first_body`. `seed_split == tokens.len()` (no
/// resume seed) reduces to the pre-Option-B behavior exactly.
fn prefill_span_end(i: usize, chunk: usize, seed_split: usize) -> usize {
    if i < seed_split {
        i.saturating_add(chunk).min(seed_split)
    } else {
        i + 1
    }
}

/// Prefill span per chain pass; bounds the last stage's transient `[1, T, vocab]` logits buffer
/// (~1.07 GB f32 at 1,024 with the 262144 vocab, vs ~8.4 GB for an 8,000-token single pass) and each
/// span's wire frame.
///
/// Each span sends only the shared-KV rows it adds (see [`CrossKvSender::frame`]), so the span count
/// no longer multiplies the wire cost. Before that, every span (and every decode token) re-sent the
/// whole shared KV: on a link of about 3.5 MB/s an 8,000-token prompt took ~180 s in one pass, ~380 s
/// at 256 and ~215 s at 1,024.
const PREFILL_CHUNK: usize = 1024;

/// Effective prefill span. Default = `PREFILL_CHUNK`.
///
/// `CASCADIA_GEMMA4_FORCE_T1_PREFILL=1` ⇒ 1: fold EVERY token through the same T=1 path. A warm-resumed
/// SUFFIX prefill (e.g. 22 tokens at position 71) and a cold FULL prefill (93 tokens at 0) otherwise hit
/// different GEMM batch shapes; over int4 weights the rounding delta flips a token, so cross-chain
/// warm != cold byte-identical. Under T=1 both traverse the identical per-token kernel ⇒ bit-identical.
/// Opt-in only — production keeps batched spans (warm-resume stays greedy-equivalent there, not
/// bit-identical). Mirrors `qwen36::prefill_chunk`.
///
/// `CASCADIA_GEMMA4_PREFILL_CHUNK=n` overrides the span (`0` = whole prompt in one pass); test-only,
/// so a hardware check can still send an oversized single frame. FORCE_T1 wins over it.
fn prefill_chunk() -> usize {
    prefill_chunk_from(
        std::env::var("CASCADIA_GEMMA4_FORCE_T1_PREFILL")
            .ok()
            .as_deref(),
        std::env::var("CASCADIA_GEMMA4_PREFILL_CHUNK")
            .ok()
            .as_deref(),
    )
}

fn prefill_chunk_from(force_t1: Option<&str>, chunk: Option<&str>) -> usize {
    if force_t1 == Some("1") {
        return 1;
    }
    match chunk.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(n) => n,
        None => PREFILL_CHUNK,
    }
}

/// The task's last chunk. The API reads `prompt_tokens` and `finish_reason` off
/// the chunk with `is_final` set, so leaving them None reported
/// `usage.prompt_tokens: 0` and a hardcoded `"stop"` on every gemma4 response.
///
/// `n_tokens` is THIS chunk's increment, not the running total: the API sums
/// per-chunk counts (falling back to 1 per non-empty chunk), so a cumulative
/// value double-counts every interim token. It is set explicitly so an empty
/// final delta (EOS decoding to "") still counts its token. Mirrors
/// `runtime.rs` / `qwen36.rs`.
///
/// `stop` is a natural stop (EOS, or a structured-output task whose JSON is
/// complete); otherwise the task hit `max_tokens`.
fn final_chunk(task_id: TaskId, token: i64, delta: String, prompt_len: usize, stop: bool) -> Chunk {
    Chunk {
        task_id,
        token_id: token,
        text: delta,
        is_final: true,
        logprobs: None,
        n_tokens: Some(1),
        prompt_tokens: Some(prompt_len as u32),
        completion_tokens: None,
        error: None,
        invalid_request: false,
        token_ids: Vec::new(),
        decision_logits: None,
        warm_prefix: None,
        grammar_dropped: false,
        finish_reason: Some(if stop {
            FinishReason::Stop
        } else {
            FinishReason::Length
        }),
    }
}

/// The streamed, non-final chunk for decoded token `next` of task `t` (already
/// pushed onto `generated`).
fn decode_token_chunk(task_id: TaskId, next: i32, delta: String, t: &ActiveTask) -> Chunk {
    // Explicit count: a token whose text lands in the next chunk (BPE
    // splitting a glyph) would otherwise count 0 via the non-empty fallback.
    let chunk = Chunk::token(task_id, next as i64, delta)
        .with_n_tokens(1)
        .with_token_ids(vec![next as i64]);
    // The first new token carries the prompt count too, as the final
    // chunk does, so a consumer that stops early has it.
    if t.generated.len() == t.resume_seed_len + 1 {
        chunk.with_prompt_tokens(t.prompt_ids.len() as u32)
    } else {
        chunk
    }
}

/// Decode `generated` (tool-call markers in `keep` kept as text) and return
/// the text added since `last_text`, which is updated to the new decode. The
/// bool is true when the decode diverged from `last_text` and was re-anchored.
///
/// Uses strip_prefix instead of byte-slice indexing — `last_text` is not
/// always a clean byte-prefix of the new decode (BPE can emit a partial UTF-8
/// sequence on token N and complete the glyph on token N+1, in which case the
/// prefix bytes change). Slicing past a UTF-8 boundary panics.
///
/// On divergence RE-ANCHOR (empty delta), never `unwrap_or(&full_text)`: that
/// re-emits everything decoded so far, which under Option B resume is the
/// whole forced prefix duplicated into the client stream. Same contract as
/// the shim's `advance_emitted` — bounded loss at the seam, never duplication.
///
/// A trailing U+FFFD means the newest token ends mid-glyph (byte-fallback
/// BPE): the decode is TRANSIENT, not diverged. Hold — emit nothing and keep
/// `last_text`, so the next token completes the glyph and the strip emits it
/// whole. Updating `last_text` here (the old behavior) baked the replacement
/// char into the anchor, so the completed glyph then failed strip_prefix and
/// was dropped as a fake divergence.
fn text_delta(
    tok: &Tokenizer,
    generated: &[i32],
    last_text: &mut String,
    keep: &[(u32, String)],
) -> tokenizers::Result<(String, bool)> {
    let ids: Vec<u32> = generated.iter().map(|&t| t as u32).collect();
    let full_text = decode_keeping(tok, &ids, keep)?;
    if full_text.ends_with('\u{FFFD}') {
        return Ok((String::new(), false));
    }
    let delta = full_text
        .strip_prefix(last_text.as_str())
        .map(str::to_string);
    *last_text = full_text;
    Ok(match delta {
        Some(d) => (d, false),
        None => (String::new(), true),
    })
}

/// How a task ends after `generated` tokens: `Stop` on EOS or a grammar finish
/// (also when that lands on the last allowed token), `Length` on the budget,
/// `None` while it continues. Without a grammar `grammar_finished` is false
/// and this is the plain EOS / `max_tokens` check.
fn step_end(
    generated: usize,
    max_tokens: usize,
    is_eos: bool,
    grammar_finished: bool,
) -> Option<FinishReason> {
    if is_eos || grammar_finished {
        Some(FinishReason::Stop)
    } else if generated >= max_tokens {
        Some(FinishReason::Length)
    } else {
        None
    }
}

// -------- structured output (grammar-masked picks) --------

/// Submit-time grammar build: `None` for a task without a grammar; an
/// `InvalidConfig` (400) when the model can't do structured output or the
/// schema doesn't compile. Any topology: on a multi-stage pipeline the mask
/// rides the stage wire.
#[cfg(test)]
fn compile_task_grammar(
    factory: &Result<GrammarFactory, String>,
    task: &GenerationTask,
) -> EngineResult<Option<CompiledGrammar>> {
    structured::compile_task_grammar(factory, task)
}

/// Picks the token from the last row of a logits output. `mask` is passed
/// only when that row picks the next generated token of a structured-output
/// task; then the pick is the best token the grammar allows (the lowest
/// allowed one when every allowed logit is `-inf`/NaN; an error when it allows
/// none). `None` is the plain argmax. The engine calls
/// [`pick_tagged`], which also says how a failure is logged.
#[cfg(test)]
fn pick_next_token(
    logits: &[f32],
    shape: &[usize],
    mask: Option<&mut GrammarMask>,
) -> EngineResult<i32> {
    pick_tagged(logits, shape, mask).map_err(|(e, _)| e)
}

/// [`pick_next_token`] with how a failure is logged: only a mask that allows
/// nothing in the row is a schema dead end; a malformed logits output is the
/// stage's own failure.
fn pick_tagged(
    logits: &[f32],
    shape: &[usize],
    mask: Option<&mut GrammarMask>,
) -> Result<i32, (EngineError, Option<GrammarFailure>)> {
    let Some(mask) = mask else {
        return argmax_logits(logits, shape).map_err(|e| (e, None));
    };
    let vocab = logits_vocab(logits, shape).map_err(|e| (e, None))?;
    mask.pick_greedy(&logits[logits.len() - vocab..])
        .map(|t| t as i32)
        .map_err(|e| (e, Some(GrammarFailure::DeadEnd)))
}

/// Runs the prefill spans of a `len`-token prefill in order (see
/// [`prefill_span_end`]) and returns the last span's token, the first
/// generated one. `span` gets the grammar mask only for that last span: the
/// earlier spans' picks are discarded.
fn fold_prefill<F>(
    len: usize,
    chunk: usize,
    seed_split: usize,
    mut mask: Option<&mut GrammarMask>,
    mut span: F,
) -> EngineResult<i32>
where
    F: FnMut(std::ops::Range<usize>, Option<&mut GrammarMask>) -> EngineResult<i32>,
{
    let mut i = 0usize;
    loop {
        let end = prefill_span_end(i, chunk, seed_split);
        let last = end >= len;
        let m = step_mask(mask.as_deref_mut(), true, end, len);
        let token = span(i..end, m)?;
        if last {
            return Ok(token);
        }
        i = end;
    }
}

/// The matcher for one span of a step, or `None`: a decode step's row is
/// always the next generated token; a prefill span only when it ends the
/// prompt (the earlier spans' picks are discarded).
fn step_mask(
    grammar: Option<&mut GrammarMask>,
    prefill: bool,
    span_end: usize,
    len: usize,
) -> Option<&mut GrammarMask> {
    if !prefill || span_end >= len {
        grammar
    } else {
        None
    }
}

/// Advances the active task's matcher past `token`; `Ok(true)` when the JSON
/// is complete. A token the grammar rejects ends the task: `active` is
/// cleared and the error names it.
fn advance_grammar(active: &mut Option<ActiveTask>, token: i32) -> EngineResult<bool> {
    let Some(a) = active.as_mut() else {
        return Ok(false);
    };
    let Some(mask) = a.grammar.as_mut() else {
        return Ok(false);
    };
    match mask.accept(token as u32) {
        Ok(()) => Ok(mask.finished()),
        // A best-effort grammar that fails here is dropped: the task runs on
        // unconstrained with the token it picked.
        Err(e) if structured::drop_failed_grammar(&mut a.task, &mut a.grammar, &e) => Ok(false),
        Err(e) => {
            let id = a.task.task_id.clone();
            *active = None;
            Err(e.for_task(id))
        }
    }
}

/// A structured-output task failure: it ends that task, says nothing about
/// the stage's health, and so stays out of the step-failure streak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GrammarFailure {
    /// The grammar allows no token of the row.
    DeadEnd,
    /// The picked token is not one the grammar allows.
    Rejected,
    /// A later stage couldn't apply the mask to this step.
    Nack,
    /// The chain didn't acknowledge a masked step.
    Upgrade,
    /// Refused at once: the chain didn't acknowledge an earlier masked step.
    Latched,
    /// Refused at once: a stalled masked step's reply is still owed.
    StillAnswering,
}

impl GrammarFailure {
    fn describe(self) -> &'static str {
        match self {
            GrammarFailure::DeadEnd => "the schema allows no token at this point",
            GrammarFailure::Rejected => "the picked token is not one the schema allows",
            GrammarFailure::Nack => "a later stage could not apply the mask",
            GrammarFailure::Upgrade => "a later stage did not acknowledge the mask",
            GrammarFailure::Latched => "structured output is off on this pipeline",
            GrammarFailure::StillAnswering => "a later stage still owes an earlier step's reply",
        }
    }
}

/// Logs a failed step: a structured-output failure with its own message
/// through its own limiter (clients choose the schemas, so they can make
/// these as often as they like), anything else through the rate-limited
/// step-failure WARN.
fn report_step_error(
    limiter: &mut StepWarnLimiter,
    grammar_limiter: &mut StepWarnLimiter,
    grammar: Option<GrammarFailure>,
    e: &EngineError,
    now: std::time::Instant,
) {
    if let Some(what) = grammar {
        let what = what.describe();
        match grammar_limiter.on_failure(now) {
            Some(StepWarn::First) => {
                warn!(error = %e, "gemma4: structured-output task failed: {what}")
            }
            Some(StepWarn::StillFailing { suppressed }) => {
                warn!(error = %e, suppressed, "gemma4: structured-output task failed: {what}")
            }
            None => {}
        }
        return;
    }
    match limiter.on_failure(now) {
        Some(StepWarn::First) => warn!(error = %e, "gemma4 step failed"),
        Some(StepWarn::StillFailing { suppressed }) => {
            warn!(error = %e, suppressed, "gemma4 step still failing")
        }
        None => {}
    }
}

// -------- structured output on the stage wire --------
//
// On a masked step (the step whose last row picks the next token of a
// structured-output task, multi-stage only) the head sends the grammar's
// token mask to the tail inside the hidden frame, and the tail answers with
// an acknowledged two-lane token reply. Every other step's frames are the
// plain ones above, byte for byte.
//
// Masked hidden frame: I32 `[1, n+R, H]`. Rows `0..n` are the f32 bits of
// the `[1, n, H]` hidden; the `R = ceil((W+1)/H)` trailing rows hold the `W`
// mask words (bit `b` of word `i` allows token `32*i + b`), zero padding,
// and `W` itself in the very last element (where a receiver finds it before
// it knows `n`). An older stage rejects the I32 dtype only after it has read
// every frame of the step (the cross-KV header count is unchanged), so the
// link stays aligned; it sends no reply and the head's bounded wait expires.
//
// Replies: plain steps `[1,1,1]` `[token]` (unchanged); masked steps
// `[1,1,2]` `[token, MASK_ACK]`, `[-1, MASK_ACK]` when the stage can't
// serve the masked step (an acknowledged NACK: the chain masks, this step
// failed), or `[-1, MASK_NOT_ACKED]` from a middle stage whose downstream
// did not acknowledge (the chain can't mask). gemma4 replies carry no
// sequence number, so a plain wait discards any two-lane reply as a late
// answer to an earlier masked step, and a masked step drains such replies
// before it sends.
//
// Repeated masks: a masked step whose mask equals the last one sent on the
// link carries the marker instead, I32 `[1, n, H+1]`: each hidden row's f32
// bits followed by `REPEAT` (no mask words, one extra word per row). Its last
// element is `REPEAT` where a full masked frame has `W`, which tells the two
// apart before any width or row check. The
// receiver uses the last mask it decoded (`MaskSendCache` / `MaskRecvCache`).
// A receiver with nothing to repeat runs nothing and answers
// `[MASK_MISS_TOKEN, MASK_ACK]`; middles pass that up unchanged and the head
// fails the task without latching.
//
// Mask-support probe: before a structured-output task's first masked step on
// a pipeline with no evidence that every later stage masks, the head sends a
// step at position 0 whose hidden is I32 `[1, 1, 2]` = `[0, MASK_PROBE]` (one
// zero row; `MASK_PROBE` where a masked frame has `W`), then the decode
// step's cross-KV header and one F32 `[1,1,1]` zero frame per tag. An older
// stage reads every frame (the header's count is the one it expects) and
// rejects the I32 hidden, so it stays aligned and silent; the head stops
// waiting after `MASK_PROBE_TIMEOUT` and latches. A newer middle forwards its
// own probe and passes the answer up; the tail answers
// `[MASK_PROBE_OK_TOKEN, MASK_ACK]` at once. No stage runs a layer or touches
// its KV, position, cross-KV inputs or mask caches for it.

/// Second lane of a masked step's reply from a stage that acknowledged it.
const MASK_ACK: i32 = 0x4d41_534b;
/// Second lane of a middle stage's reply when its downstream didn't acknowledge the mask.
const MASK_NOT_ACKED: i32 = 0x4e4f_4d4b;
/// First lane of a masked step's reply that carries no token.
const MASK_NACK_TOKEN: i32 = -1;
/// How long a head that saw an unacknowledged masked step refuses structured
/// output before it probes the chain again.
const MASK_LATCH_REPROBE: Duration = Duration::from_secs(600);
/// What a structured-output task on an unacknowledging chain fails with.
const UPGRADE_EVERY_STAGE: &str = cascadia_grammar::STAGE_UPGRADE_MESSAGE;

/// Encodes a step's hidden frame. `mask = None` is the plain F32 frame (the
/// encoding every step used before masks); `Some(words)` the masked I32
/// frame described above.
fn encode_hidden_frame(
    hidden: &[f32],
    shape: [usize; 3],
    mask: Option<&[u32]>,
) -> EngineResult<WireTensor> {
    let Some(words) = mask else {
        let mut wire_shape = [1u32; MAX_RANK];
        for (i, d) in shape.iter().enumerate().take(MAX_RANK) {
            wire_shape[i] = *d as u32;
        }
        return Ok(WireTensor::new(
            WireDType::F32,
            wire_shape,
            f32_to_bytes(hidden),
        ));
    };
    let [batch, n, h] = shape;
    if batch != 1 || n == 0 || h == 0 || hidden.len() != n * h || words.is_empty() {
        return Err(EngineError::Backend(format!(
            "can't send a structured-output mask with a hidden of shape {shape:?} \
             ({} values) and {} mask words",
            hidden.len(),
            words.len()
        )));
    }
    let w = words.len();
    let r = (w + 1).div_ceil(h);
    let bytes = (n + r) * h * 4;
    if bytes > cascadia_transport::MAX_TENSOR_BYTES || u32::try_from(n + r).is_err() {
        return Err(EngineError::Backend(format!(
            "a structured-output step of {n} positions is too large for one frame \
             ({bytes} bytes)"
        )));
    }
    let mut data = Vec::with_capacity(bytes);
    data.extend_from_slice(&f32_to_bytes(hidden));
    let mut tail = vec![0u32; r * h];
    tail[..w].copy_from_slice(words);
    tail[r * h - 1] = w as u32;
    for x in &tail {
        data.extend_from_slice(&x.to_le_bytes());
    }
    Ok(WireTensor::new(
        WireDType::I32,
        [1, (n + r) as u32, h as u32],
        data,
    ))
}

/// Turns a full masked hidden frame (see [`encode_hidden_frame`]) into the
/// repeat marker in place: I32 `[1, n, H+1]`, each hidden row followed by
/// [`REPEAT`]. The mask rows are dropped.
fn into_repeat_frame(hid: &mut WireTensor) {
    let h = hid.shape[2] as usize;
    let rows = hid.shape[1] as usize;
    let len = hid.data.len();
    let w = u32::from_le_bytes(hid.data[len - 4..].try_into().unwrap()) as usize;
    let n = rows - (w + 1).div_ceil(h);
    let mut data = Vec::with_capacity(n * (h + 1) * 4);
    for row in hid.data[..n * h * 4].chunks_exact(h * 4) {
        data.extend_from_slice(row);
        data.extend_from_slice(&REPEAT.to_le_bytes());
    }
    hid.data = data;
    hid.shape[1] = n as u32;
    hid.shape[2] = (h + 1) as u32;
}

/// A received hidden frame.
#[derive(Debug, PartialEq)]
enum HiddenIn {
    Plain {
        floats: Vec<f32>,
        shape: [usize; 3],
    },
    Masked {
        floats: Vec<f32>,
        shape: [usize; 3],
        words: Vec<u32>,
    },
    /// A masked frame this stage can't read; it answers with an acknowledged NACK.
    BadMask(String),
    /// The repeat marker, as decoded: the link's last mask applies (see
    /// [`resolve_hidden`]).
    Repeat {
        floats: Vec<f32>,
        shape: [usize; 3],
    },
    /// A repeat marker with no mask to repeat on this link: the stage runs
    /// nothing and answers [`StageReply::MaskMiss`].
    MaskMiss,
    /// A mask-support probe: the stage runs nothing and changes no state; the
    /// tail answers [`StageReply::ProbeOk`], a middle relays it.
    Probe,
}

/// Resolves a decoded hidden frame against the link's receive cache, once
/// every frame of the step is read: a marker becomes the last mask decoded
/// (or [`HiddenIn::MaskMiss`]), a full mask is committed, and a bad masked
/// frame clears the cache.
fn resolve_hidden(h: HiddenIn, cache: &mut MaskRecvCache) -> HiddenIn {
    match h {
        HiddenIn::Repeat { floats, shape } => {
            match cache.resolve(cascadia_grammar::WireMask::Repeat) {
                Ok(words) => HiddenIn::Masked {
                    floats,
                    shape,
                    words,
                },
                Err(_) => HiddenIn::MaskMiss,
            }
        }
        HiddenIn::Masked {
            floats,
            shape,
            words,
        } => {
            cache.commit(&words);
            HiddenIn::Masked {
                floats,
                shape,
                words,
            }
        }
        HiddenIn::BadMask(why) => {
            cache.clear();
            HiddenIn::BadMask(why)
        }
        other => other,
    }
}

/// Decodes a hidden frame (F32/F16 plain, I32 masked).
fn decode_hidden_frame(t: &WireTensor) -> EngineResult<HiddenIn> {
    let shape = [
        t.shape[0] as usize,
        t.shape[1] as usize,
        t.shape[2] as usize,
    ];
    match t.dtype {
        WireDType::F32 => Ok(HiddenIn::Plain {
            floats: t
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            shape,
        }),
        WireDType::F16 => Ok(HiddenIn::Plain {
            floats: f16_bytes_to_f32(&t.data),
            shape,
        }),
        WireDType::I32 => Ok(decode_masked_hidden(t, shape)),
        other => Err(EngineError::Backend(format!(
            "unexpected upstream hidden dtype {other:?}"
        ))),
    }
}

/// The I32 masked hidden frame (see the layout above).
fn decode_masked_hidden(t: &WireTensor, shape: [usize; 3]) -> HiddenIn {
    let [batch, rows, h] = shape;
    let elems: Vec<u32> = t
        .data
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if batch != 1 || h == 0 || elems.len() != rows * h {
        return HiddenIn::BadMask(format!("masked hidden frame of shape {shape:?}"));
    }
    // The probe, then the marker, are checked first: their last element is
    // no word count. A probe is one row of zeros ending in MASK_PROBE.
    if elems.last() == Some(&MASK_PROBE) {
        if rows != 1 || h < 2 || elems[..h - 1].iter().any(|&x| x != 0) {
            return HiddenIn::BadMask(format!("mask-support probe frame of shape {shape:?}"));
        }
        return HiddenIn::Probe;
    }
    // `[1, n, H+1]`, every row ending in REPEAT.
    if elems.last() == Some(&REPEAT) {
        let width = h;
        if rows == 0 || width < 2 || elems.chunks_exact(width).any(|r| r[width - 1] != REPEAT) {
            return HiddenIn::BadMask(format!("repeat-mask hidden frame of shape {shape:?}"));
        }
        return HiddenIn::Repeat {
            floats: elems
                .chunks_exact(width)
                .flat_map(|r| r[..width - 1].iter().map(|&b| f32::from_bits(b)))
                .collect(),
            shape: [1, rows, width - 1],
        };
    }
    let w = elems.last().copied().unwrap_or(0) as usize;
    let r = (w + 1).div_ceil(h);
    if w == 0 || r >= rows {
        return HiddenIn::BadMask(format!(
            "masked hidden frame of shape {shape:?} declares {w} mask words"
        ));
    }
    let n = rows - r;
    let tail = &elems[n * h..];
    if tail[w..tail.len() - 1].iter().any(|&x| x != 0) {
        return HiddenIn::BadMask("masked hidden frame has a non-zero padding".into());
    }
    HiddenIn::Masked {
        floats: elems[..n * h].iter().map(|&b| f32::from_bits(b)).collect(),
        shape: [1, n, h],
        words: tail[..w].to_vec(),
    }
}

/// The head's mask for the next token over `width` tokens (the tokenizer
/// vocab). Fails when the grammar allows nothing.
fn mask_words(mask: &mut GrammarMask, width: usize) -> EngineResult<Vec<u32>> {
    if width == 0 {
        return Err(EngineError::Backend(
            "grammar: the tokenizer vocabulary is empty".into(),
        ));
    }
    crate::structured::mask_words_over(mask, width)
}

/// The tail's pick on a masked step: the best token of the last row the mask
/// words allow (tokens past the words never), the lowest allowed one when
/// every allowed logit is `-inf`/NaN. Words wider than the row allow nothing
/// past it. `Err` when they allow nothing in the row.
fn tail_masked_pick(logits: &[f32], shape: &[usize], words: &[u32]) -> Result<i32, String> {
    let vocab = logits_vocab(logits, shape).map_err(|e| e.to_string())?;
    // A mask wider than the row: tokens past the row are not allowed.
    cascadia_grammar::argmax_allowed(&logits[logits.len() - vocab..], words)
        .map(|t| t as i32)
        .ok_or_else(|| "the mask allows no token of this stage's logits row".into())
}

/// A token reply from downstream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageReply {
    /// `[1,1,1]` (any non-two-lane reply): a plain step's token.
    Plain(i32),
    /// `[token, MASK_ACK]`.
    Token(i32),
    /// `[-1, MASK_ACK]`.
    Nack,
    /// `[-1, MASK_NOT_ACKED]`.
    NotAcked,
    /// `[MASK_MISS_TOKEN, MASK_ACK]`: a stage got a repeat marker with no
    /// mask to repeat.
    MaskMiss,
    /// `[MASK_PROBE_OK_TOKEN, MASK_ACK]`: every stage below can mask (the
    /// answer to a mask-support probe).
    ProbeOk,
}

/// The plain token reply, `[1,1,1]` I32.
fn encode_token_reply(token: i32) -> WireTensor {
    WireTensor::new(WireDType::I32, [1, 1, 1], token.to_le_bytes().to_vec())
}

/// A masked step's two-lane reply (`Plain` encodes as the plain reply).
fn encode_masked_reply(reply: StageReply) -> WireTensor {
    let (token, lane) = match reply {
        StageReply::Plain(t) => return encode_token_reply(t),
        StageReply::Token(t) => (t, MASK_ACK),
        StageReply::Nack => (MASK_NACK_TOKEN, MASK_ACK),
        StageReply::NotAcked => (MASK_NACK_TOKEN, MASK_NOT_ACKED),
        StageReply::MaskMiss => (MASK_MISS_TOKEN, MASK_ACK),
        StageReply::ProbeOk => (MASK_PROBE_OK_TOKEN, MASK_ACK),
    };
    let mut data = token.to_le_bytes().to_vec();
    data.extend_from_slice(&lane.to_le_bytes());
    WireTensor::new(WireDType::I32, [1, 1, 2], data)
}

/// Decodes a token reply. Anything that is not a two-lane I32 `[1,1,2]` is
/// read the way plain replies always were (first four bytes).
fn decode_stage_reply(t: &WireTensor) -> EngineResult<StageReply> {
    let lane = |i: usize| i32::from_le_bytes(t.data[i * 4..i * 4 + 4].try_into().unwrap());
    if t.dtype == WireDType::I32 && t.shape == [1, 1, 2] && t.data.len() == 8 {
        return match (lane(0), lane(1)) {
            (MASK_NACK_TOKEN, MASK_ACK) => Ok(StageReply::Nack),
            (MASK_NACK_TOKEN, MASK_NOT_ACKED) => Ok(StageReply::NotAcked),
            (MASK_MISS_TOKEN, MASK_ACK) => Ok(StageReply::MaskMiss),
            (MASK_PROBE_OK_TOKEN, MASK_ACK) => Ok(StageReply::ProbeOk),
            (token, MASK_ACK) if token >= 0 => Ok(StageReply::Token(token)),
            (a, b) => Err(EngineError::Backend(format!(
                "downstream sent an unrecognised two-lane token reply [{a}, {b}]"
            ))),
        };
    }
    if t.data.len() < 4 {
        return Err(EngineError::Backend(format!(
            "downstream sent {}-byte token tensor; need at least 4",
            t.data.len()
        )));
    }
    Ok(StageReply::Plain(lane(0)))
}

/// Sends one step: position, hidden, cross-KV header, cross-KV frames.
async fn send_step(
    g: &mut ActivationClient,
    pos: &WireTensor,
    hid: &WireTensor,
    header: &WireTensor,
    cross: &[WireTensor],
) -> Result<(), cascadia_transport::TransportError> {
    g.send(pos).await?;
    g.send_prefill_hidden(hid).await?;
    g.send(header).await?;
    for f in cross {
        g.send(f).await?;
    }
    Ok(())
}

/// Sends one step with the link's send cache: a masked step whose mask
/// equals the last one sent on the link goes as the repeat marker (its
/// hidden frame rewritten in place). The cache is checked and updated under
/// the caller's lock on the link, around the write; a write error clears it.
async fn send_step_cached(
    g: &mut ActivationClient,
    frames: &mut StepFrames,
    cache: &mut MaskSendCache,
) -> Result<(), cascadia_transport::TransportError> {
    // The links of this engine never re-dial, so one connection generation;
    // a re-attach clears the cache instead (`reattach_streams`).
    const GENERATION: u64 = 0;
    if let Some(words) = &frames.mask {
        if cache.repeats(GENERATION, words) {
            into_repeat_frame(&mut frames.hid);
        }
    }
    let sent = send_step(g, &frames.pos, &frames.hid, &frames.header, &frames.cross).await;
    match (&sent, &frames.mask) {
        (Err(_), _) => cache.clear(),
        (Ok(()), Some(words)) => cache.record(GENERATION, words),
        (Ok(()), None) => {}
    }
    sent
}

/// [`wait_plain_reply`] on a link with a send cache: a failed wait clears
/// it, so the next masked step goes full.
async fn plain_reply_settled(
    g: &mut ActivationClient,
    prefill: bool,
    owed: &std::sync::atomic::AtomicU32,
    cache: &mut MaskSendCache,
) -> EngineResult<(i32, bool)> {
    wait_plain_reply(g, prefill, owed)
        .await
        .inspect_err(|_| cache.clear())
}

/// Reads the rest of a step after its position frame: the hidden frame, the
/// cross-KV header and its frames (`consumes` = this stage's external-KV
/// input count; a mismatch fails before the frames are read, as always).
async fn recv_step_frames(
    g: &mut ActivationServer,
    consumes: usize,
) -> EngineResult<(WireTensor, (u64, Vec<(i64, i64)>), Vec<WireTensor>)> {
    let be = |e: cascadia_transport::TransportError| EngineError::Backend(e.to_string());
    // Mid-step replies: deadlined so a half-sent step can't wedge the stage.
    let hid = g.recv_reply().await.map_err(be)?.0;
    let header = g.recv_reply().await.map_err(be)?.0;
    let (seq, entries) = decode_cross_kv_header(&header)?;
    let n = entries.len();
    // Strict frame-count guard AND the distributed-deploy runtime backstop
    // for the load-time adjacency guard (skipped when the sibling
    // stage_config isn't on local disk): the immediate upstream must send
    // EXACTLY this stage's external_kv sources.
    if n != consumes {
        return Err(EngineError::Backend(format!(
            "upstream sent {n} cross-KV frame(s) but this stage consumes {consumes} external_kv \
             input(s) — a cross-stage KV source/consumer mismatch (non-adjacent KV sharing \
             across more than one pipeline hop, or a mis-exported pipeline). The immediate \
             upstream must produce exactly this stage's external_kv sources."
        )));
    }
    let mut frames = Vec::with_capacity(n);
    for _ in 0..n {
        frames.push(g.recv_reply().await.map_err(be)?.0);
    }
    Ok((hid, (seq, entries), frames))
}

/// A plain step's token wait (the socket-poisoning reply waits of every
/// plain step). Replies come in request order, so a control ack whose wait
/// timed out arrives ahead of this reply: up to `owed` such acks are skipped,
/// so a late ack costs neither the link nor the token. A two-lane reply is a
/// late answer to an earlier masked step: discarded; the bool says whether one
/// of them was acknowledged. Any other frame goes to `token_from_reply`.
async fn wait_plain_reply(
    g: &mut ActivationClient,
    prefill: bool,
    owed: &std::sync::atomic::AtomicU32,
) -> EngineResult<(i32, bool)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut late_ack = false;
    loop {
        // MID-TASK reply — deadlined; see `recv_tensor_reply` (Item 5).
        // A prefill reply waits on every remaining stage's whole-prompt
        // compute — widened budget (see `recv_tensor_reply_prefill`),
        // CEILINGED here: the transport budget multiplies the operator's
        // frame-transfer knob (recv_timeout × 10 — the rig's 600 s made it
        // 6000 s), and the waiting head holds its admission slot the whole
        // time, so one dead downstream turned the node into a
        // refuse-everything wall for 100 minutes (2026-08-17 incident).
        // ov-runtime ceilings the same coupling at
        // TOKEN_RECV_DEADLINE_CEILING. Measured legit worst here: 51 s (4.2k
        // tokens, 2-stage); the ceiling leaves ~6x headroom for deeper
        // pipelines / longer prompts.
        let res = if prefill {
            recv_prefill_reply_ceilinged(g).await
        } else {
            g.recv_reply().await
        };
        let (tensor, _) = res.map_err(downstream_recv_error)?;
        if owed.load(Relaxed) > 0 && is_control_ack(&tensor) {
            owed.fetch_sub(1, Relaxed);
            debug!("gemma4: skipped a late control ack ahead of a reply");
            continue;
        }
        if tensor.dtype == WireDType::I32 && tensor.shape == [1, 1, 2] && tensor.data.len() == 8 {
            let reply = decode_stage_reply(&tensor)?;
            debug!(
                ?reply,
                "discarding a late reply to an earlier structured-output step"
            );
            // A late mask miss proves nothing about the chain.
            late_ack |= matches!(
                reply,
                StageReply::Token(_) | StageReply::Nack | StageReply::ProbeOk
            );
            continue;
        }
        // An ack still owed behind this reply never comes: the downstream
        // answers in order.
        owed.store(0, Relaxed);
        let token = token_from_reply(g, &tensor.data)
            .await
            .map_err(downstream_recv_error)?;
        return Ok((token, late_ack));
    }
}

/// Reads and discards replies that already arrived (late answers to an
/// earlier masked step) before a masked step is sent; true when one of them
/// was acknowledged. It doesn't wait for one: one yield lets the I/O driver
/// record bytes already on the socket, then a reply is read only while the
/// link shows a frame starting (a peek, which consumes nothing). A
/// zero-time read instead would cost a timer tick (about a millisecond) on
/// every masked step, and miss bytes the driver hasn't recorded yet. An
/// injected link (an embedder's stream) can't be peeked, so there it takes
/// that zero-time read: it reads a frame already buffered, and consumes
/// nothing when none has started. A late control ack it discards pays one of
/// `owed` (see [`wait_plain_reply`]); any other reply settles `reply_owed`
/// (see [`MaskLatch::reply_owed`]).
async fn drain_late_replies(
    g: &mut ActivationClient,
    owed: &std::sync::atomic::AtomicU32,
    reply_owed: &mut bool,
) -> EngineResult<bool> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut late_ack = false;
    tokio::task::yield_now().await;
    loop {
        let res = if g.is_injected() {
            match g.recv_token(Duration::ZERO).await {
                Err(cascadia_transport::TransportError::FrameStartTimeout(_)) => {
                    return Ok(late_ack)
                }
                res => res,
            }
        } else {
            match futures::FutureExt::now_or_never(g.wait_readable()) {
                None => return Ok(late_ack),
                Some(Err(e)) => return Err(EngineError::Backend(e.to_string())),
                Some(Ok(())) => {}
            }
            // A frame has started: its bytes are there or on their way.
            g.recv_token(LATE_REPLY_FRAME_START).await
        };
        match res {
            Err(e) => return Err(EngineError::Backend(e.to_string())),
            Ok((tensor, _)) => {
                if owed.load(Relaxed) > 0 && is_control_ack(&tensor) {
                    owed.fetch_sub(1, Relaxed);
                    debug!("gemma4: discarded a late control ack before a masked step");
                    continue;
                }
                let reply = decode_stage_reply(&tensor);
                debug!(
                    ?reply,
                    "discarding a late reply to an earlier structured-output step"
                );
                *reply_owed = false;
                // A late mask miss proves nothing about the chain.
                late_ack |= matches!(
                    reply,
                    Ok(StageReply::Token(_) | StageReply::Nack | StageReply::ProbeOk)
                );
            }
        }
    }
}

/// Frame-start bound of a late reply whose first byte is already readable.
const LATE_REPLY_FRAME_START: Duration = Duration::from_secs(1);

/// How a masked step's wait ended.
#[derive(Debug)]
enum MaskedWait {
    Token(i32),
    /// An acknowledged NACK: the chain masks, but this step failed.
    Nack,
    /// No acknowledgement (a plain reply, or a middle's not-acknowledged
    /// reply): the chain can't mask.
    Unacked(String),
    /// No reply in time. An older stage is silent too, so without evidence
    /// that the chain masks it counts as [`Self::Unacked`]; with that
    /// evidence it is a stall, the step's own failure.
    TimedOut(String),
    /// A stage below got a repeat marker with no mask to repeat.
    MaskMiss,
    /// The answer to a mask-support probe: every stage below masks.
    ProbeOk,
    /// The link failed.
    Failed(EngineError),
    /// Nothing sent: a stalled step's reply is still owed on the link (see
    /// [`MaskLatch::reply_owed`]).
    StillAnswering,
}

/// Extra wait per stage between this one and the last middle, on a masked
/// decode step: covers that middle's compute and its reply hop.
const MASK_HOP_MARGIN: Duration = Duration::from_secs(5);
/// The same on a masked prefill step (a middle's whole-prompt slice; the
/// measured worst for a whole 2-stage prefill is 51 s).
const MASK_HOP_MARGIN_PREFILL: Duration = Duration::from_secs(60);

/// The bound of a masked step's wait at a stage with `stages_below` stages
/// after it (the head of a 2-stage pipeline: 1). The stage just before the
/// tail waits the plain step's budget; each stage before it waits one margin
/// more than the next, so a middle in front of an old tail times out and its
/// not-acknowledged reply reaches every stage above while it still waits
/// (leaving no late reply on the link).
fn masked_wait_budget(prefill: bool, stages_below: u32) -> Duration {
    let base = cascadia_transport::recv_timeout();
    let hops = stages_below.saturating_sub(1);
    if prefill {
        base.saturating_mul(cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR)
            .min(G_PREFILL_REPLY_CEILING)
            .saturating_add(MASK_HOP_MARGIN_PREFILL.saturating_mul(hops))
    } else {
        base.saturating_add(MASK_HOP_MARGIN.saturating_mul(hops))
    }
}

/// A masked step's wait. Bounded and never closes the socket: a stage that
/// doesn't answer leaves the link usable for the next plain step. Up to
/// `owed` late control acks ahead of the reply are skipped, as in
/// [`wait_plain_reply`].
async fn wait_masked_reply(
    g: &mut ActivationClient,
    budget: Duration,
    owed: &std::sync::atomic::AtomicU32,
) -> MaskedWait {
    use std::sync::atomic::Ordering::Relaxed;
    let deadline = std::time::Instant::now() + budget;
    let reply = loop {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        let tensor = match g.recv_token(remaining).await {
            Ok((t, _)) => t,
            Err(cascadia_transport::TransportError::FrameStartTimeout(_)) => {
                return MaskedWait::TimedOut(format!(
                    "no reply within {budget:?} to a structured-output step"
                ))
            }
            Err(e) => return MaskedWait::Failed(EngineError::Backend(e.to_string())),
        };
        if owed.load(Relaxed) > 0 && is_control_ack(&tensor) {
            owed.fetch_sub(1, Relaxed);
            debug!("gemma4: skipped a late control ack ahead of a masked reply");
            continue;
        }
        match decode_stage_reply(&tensor) {
            // A probe answer never answers a step: a late one, skipped.
            Ok(StageReply::ProbeOk) => {
                debug!("discarding a late answer to a mask-support probe");
            }
            reply => {
                // An ack still owed behind this reply never comes: the
                // downstream answers in order.
                owed.store(0, Relaxed);
                break reply;
            }
        }
    };
    match reply {
        Ok(StageReply::ProbeOk) => MaskedWait::ProbeOk,
        Ok(StageReply::Token(t)) => MaskedWait::Token(t),
        Ok(StageReply::Nack) => MaskedWait::Nack,
        Ok(StageReply::MaskMiss) => MaskedWait::MaskMiss,
        Ok(StageReply::NotAcked) => MaskedWait::Unacked(
            "a later stage relayed a structured-output step to a stage that did not \
             acknowledge it"
                .into(),
        ),
        Ok(StageReply::Plain(_)) => MaskedWait::Unacked(
            "the reply to a structured-output step did not acknowledge the mask".into(),
        ),
        Err(e) => MaskedWait::Failed(e),
    }
}

/// What a middle stage sends upstream after its own masked wait, and the
/// error that still fails its step. `below_masks` is the middle's evidence
/// that the chain below masks: set by an acknowledged reply, it turns
/// silence below into an acknowledged NACK (a stall, which the head fails
/// without latching) instead of a not-acknowledged one.
fn middle_reply(w: MaskedWait, below_masks: &mut bool) -> (StageReply, Option<EngineError>) {
    match w {
        MaskedWait::Token(t) => {
            *below_masks = true;
            (StageReply::Token(t), None)
        }
        MaskedWait::Nack => {
            *below_masks = true;
            (StageReply::Nack, None)
        }
        // Passed up unchanged: the head fails the task without latching.
        MaskedWait::MaskMiss => (StageReply::MaskMiss, None),
        // Never the answer to a masked step (see `wait_masked_reply`).
        MaskedWait::ProbeOk => (StageReply::Nack, None),
        MaskedWait::TimedOut(why) if *below_masks => {
            warn!(%why, "gemma4: the chain below acknowledged masks, then stalled on a \
                  structured-output step; answering an acknowledged NACK");
            (StageReply::Nack, Some(EngineError::Backend(why)))
        }
        MaskedWait::Unacked(why) | MaskedWait::TimedOut(why) => {
            warn!(%why, "gemma4: downstream did not acknowledge a structured-output step");
            (StageReply::NotAcked, None)
        }
        // This stage's link failed, not a stage's version: an acknowledged
        // NACK fails the head's task without disabling structured output.
        MaskedWait::Failed(e) => (StageReply::Nack, Some(e)),
        // The stage below stalled with evidence (`below_masks`): an
        // acknowledged NACK at once, nothing sent down.
        MaskedWait::StillAnswering => (
            StageReply::Nack,
            Some(EngineError::Backend(STAGE_STILL_ANSWERING_MESSAGE.into())),
        ),
    }
}

/// One step's frames, in send order (see [`send_step`]).
struct StepFrames {
    pos: WireTensor,
    hid: WireTensor,
    header: WireTensor,
    cross: Vec<WireTensor>,
    /// The mask `hid` carries, on a masked step.
    mask: Option<Vec<u32>>,
}

/// A masked step on the downstream link, as the head and every middle run
/// it: discard late replies, send the step (a repeated mask as the marker,
/// see [`send_step_cached`]), wait for its reply. The bool says a discarded
/// late reply was acknowledged. Any outcome but a token clears `cache`.
///
/// `reply_owed` ([`MaskLatch::reply_owed`]): gemma4 replies carry no
/// sequence number, so while a stalled step's reply is owed nothing is sent
/// (`StillAnswering`), or that late reply would be read as this step's. A
/// timeout with `proven` (the chain below acknowledged a mask) sets it.
async fn masked_round(
    g: &mut ActivationClient,
    frames: &mut StepFrames,
    budget: Duration,
    owed: &std::sync::atomic::AtomicU32,
    cache: &mut MaskSendCache,
    reply_owed: &mut bool,
    proven: bool,
) -> (MaskedWait, bool) {
    let late_ack = match drain_late_replies(g, owed, reply_owed).await {
        Ok(late_ack) => late_ack,
        Err(e) => {
            cache.clear();
            return (MaskedWait::Failed(e), false);
        }
    };
    if *reply_owed {
        cache.clear();
        return (MaskedWait::StillAnswering, late_ack);
    }
    if let Err(e) = send_step_cached(g, frames, cache).await {
        return (
            MaskedWait::Failed(EngineError::Backend(e.to_string())),
            late_ack,
        );
    }
    let wait = wait_masked_reply(g, budget, owed).await;
    if !matches!(wait, MaskedWait::Token(_)) {
        cache.clear();
    }
    if proven && matches!(wait, MaskedWait::TimedOut(_)) {
        warn!(
            "gemma4: a structured-output step timed out on a link that acknowledged masks; \
              refusing structured-output steps until its reply arrives"
        );
        *reply_owed = true;
    }
    (wait, late_ack)
}

/// A middle stage's masked step after it has read the step from upstream:
/// `prepared` is its relayed step (or why it couldn't relay it). Returns the
/// reply it owes upstream (always one, so the head never waits out its
/// deadline on a failed middle), the error that still fails its step, and
/// whether the round discarded an acknowledged late reply from below (see
/// [`OwedLateAck::after_masked_reply`]). `below_masks`: see [`middle_reply`].
async fn middle_masked_step(
    down: &mut ActivationClient,
    prepared: EngineResult<StepFrames>,
    budget: Duration,
    owed: &std::sync::atomic::AtomicU32,
    cache: &mut MaskSendCache,
    below_masks: &mut bool,
    reply_owed: &mut bool,
) -> (StageReply, Option<EngineError>, bool) {
    match prepared {
        Err(e) => (StageReply::Nack, Some(e), false),
        Ok(mut frames) => {
            let (wait, late_ack) = masked_round(
                down,
                &mut frames,
                budget,
                owed,
                cache,
                reply_owed,
                *below_masks,
            )
            .await;
            *below_masks |= late_ack;
            let (reply, err) = middle_reply(wait, below_masks);
            (reply, err, late_ack)
        }
    }
}

/// The tail's masked step after its relay: the reply it owes upstream and
/// the error that still fails its step.
fn tail_masked_reply(
    relayed: EngineResult<(Vec<f32>, Vec<usize>)>,
    words: &[u32],
) -> (StageReply, Option<EngineError>) {
    let (out, out_shape) = match relayed {
        Ok(r) => r,
        Err(e) => return (StageReply::Nack, Some(e)),
    };
    match tail_masked_pick(&out, &out_shape, words) {
        Ok(token) => (StageReply::Token(token), None),
        Err(why) => {
            warn!(%why, "gemma4: can't apply a structured-output mask; answering NACK");
            (StageReply::Nack, None)
        }
    }
}

/// Middles: what this stage owes upstream after answering a masked step
/// without an acknowledgement. Once a stage below acknowledges anything (a
/// slow but capable tail), the head's latch can clear: this stage passes an
/// acknowledged NACK up before its next plain reply or control ack, which
/// the head skips as a late reply and reads as that evidence. Never before a
/// masked reply: those carry no sequence number, so the head would take it
/// for the current step's answer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum OwedLateAck {
    #[default]
    Nothing,
    /// Answered a masked step unacknowledged; nothing below has acked since.
    Owed,
    /// And a stage below has acknowledged since: pass it up.
    Proven,
}

impl OwedLateAck {
    /// This stage answered a masked step upstream with `reply`.
    fn on_masked_reply_sent(&mut self, reply: StageReply) {
        *self = if matches!(reply, StageReply::NotAcked) {
            Self::Owed
        } else {
            // An acknowledged reply already told the head.
            Self::Nothing
        };
    }

    /// A stage below acknowledged a reply this stage discarded as late.
    fn on_ack_from_below(&mut self) {
        if *self == Self::Owed {
            *self = Self::Proven;
        }
    }

    /// This stage answered a masked step upstream with `reply`, after its
    /// masked round discarded a late reply from below (`late_ack`: that reply
    /// was acknowledged). The step's own answer comes first, then the
    /// evidence, so an unacknowledged answer still passes it up.
    fn after_masked_reply(&mut self, reply: StageReply, late_ack: bool) {
        self.on_masked_reply_sent(reply);
        if late_ack {
            self.on_ack_from_below();
        }
    }
}

/// The frames that answer upstream with `reply` (a plain token reply or a
/// control ack): an acknowledged NACK first when a late acknowledgement is
/// owed and proven (see [`OwedLateAck`]).
fn upstream_plain_frames(owed: &mut OwedLateAck, reply: WireTensor) -> Vec<WireTensor> {
    let mut frames = Vec::with_capacity(2);
    if *owed == OwedLateAck::Proven {
        *owed = OwedLateAck::Nothing;
        frames.push(encode_masked_reply(StageReply::Nack));
    }
    frames.push(reply);
    frames
}

/// "This pipeline can't mask": set by an unacknowledged masked step, it makes
/// structured-output tasks fail at once (no frames sent) until a late
/// acknowledged reply clears it or [`MASK_LATCH_REPROBE`] has passed. Lives on
/// the engine; a re-attach that replaces the downstream (possibly a different
/// peer) resets it.
#[derive(Debug, Default)]
struct MaskLatch {
    since: Option<std::time::Instant>,
    /// How long the latch set at `since` refuses.
    reprobe_after: Duration,
    /// A later stage has acknowledged a masked step or a mask-support probe
    /// since the last latch: no probe is needed.
    evidence: bool,
    /// Head and middles: a masked step timed out on the downstream link
    /// after the chain below acknowledged a mask (a stall), and its reply is
    /// still owed. Replies carry no sequence number, so no masked step or
    /// probe goes down until a reply is read from the link (any one: they
    /// come in order) — by a drain before a masked step or at admission, or
    /// by a plain step's wait. Meanwhile the head refuses structured-output
    /// tasks at once with [`STAGE_STILL_ANSWERING_MESSAGE`] and a middle
    /// answers an acknowledged NACK. Nothing is latched.
    reply_owed: bool,
}

impl MaskLatch {
    /// A masked step went unacknowledged.
    fn trip(&mut self, now: std::time::Instant) {
        self.trip_for(now, MASK_LATCH_REPROBE);
    }

    /// A mask-support probe went unanswered: a shorter latch, since a probe
    /// costs a request only a short wait.
    fn trip_probe(&mut self, now: std::time::Instant) {
        self.trip_for(now, MASK_PROBE_REPROBE_AFTER);
    }

    fn trip_for(&mut self, now: std::time::Instant, reprobe_after: Duration) {
        if self.since.is_none() {
            warn!(
                reprobe_after = ?reprobe_after,
                "gemma4: structured output disabled on this pipeline: {UPGRADE_EVERY_STAGE}"
            );
        }
        self.since = Some(now);
        self.reprobe_after = reprobe_after;
        self.evidence = false;
    }

    /// A later stage acknowledged a structured-output step or probe.
    fn on_evidence(&mut self) {
        self.evidence = true;
    }

    /// A control ack was read from the downstream link; `late_ack`: an
    /// acknowledged late reply was skipped on the way. Acks come in order
    /// after replies, so an owed reply was skipped on the way or will never
    /// come: it is settled.
    #[cfg(feature = "kv_coord")]
    fn on_control_ack(&mut self, late_ack: bool) {
        self.reply_owed = false;
        if late_ack {
            self.clear();
        }
    }

    /// How a refusal by [`Self::refusal`] is logged.
    fn refusal_kind(&self) -> GrammarFailure {
        if self.reply_owed {
            GrammarFailure::StillAnswering
        } else {
            GrammarFailure::Latched
        }
    }

    /// A late acknowledged reply: the chain masks after all.
    fn clear(&mut self) {
        self.evidence = true;
        if self.since.take().is_some() {
            info!("gemma4: a later stage acknowledged a structured-output step; structured output re-enabled");
        }
    }

    /// Whether [`Self::refusal`] refuses at `now` (a stalled step's reply
    /// still owed, or the latch), without dropping an expired latch.
    fn refusing(&self, now: std::time::Instant) -> bool {
        self.reply_owed
            || self
                .since
                .is_some_and(|t| now.saturating_duration_since(t) < self.reprobe_after)
    }

    /// `Err` while latched; an expired latch is dropped (the next masked
    /// step probes the chain again).
    fn refusal(&mut self, now: std::time::Instant) -> EngineResult<()> {
        if self.reply_owed {
            return Err(EngineError::Backend(STAGE_STILL_ANSWERING_MESSAGE.into()));
        }
        match self.since {
            Some(t) if now.saturating_duration_since(t) < self.reprobe_after => {
                Err(EngineError::Backend(UPGRADE_EVERY_STAGE.into()))
            }
            Some(_) => {
                self.since = None;
                Ok(())
            }
            None => Ok(()),
        }
    }
}

/// The structured-output gate of a task on this pipeline: `Err` (the
/// upgrade message) while the latch is set, for a structured-output task on
/// a multi-stage pipeline. Checked at activation, before any warm-resume
/// exchange or frame, and again on every step of such a task.
fn latched_refusal(
    latch: &mut MaskLatch,
    multi_stage: bool,
    has_grammar: bool,
    now: std::time::Instant,
) -> EngineResult<()> {
    if multi_stage && has_grammar {
        latch.refusal(now)
    } else {
        Ok(())
    }
}

/// [`latched_refusal`] at a task's admission, where a best-effort grammar on
/// a multi-stage pipeline whose latch refuses now is dropped instead (see
/// [`structured::drop_on_latched_link`]) and the task is stepped unmasked.
/// An expired latch is cleared as for a strict task, which then re-probes.
/// `Ok(true)` when the task keeps a grammar.
fn admit_on_latch(
    latch: &mut MaskLatch,
    multi_stage: bool,
    task: &mut GenerationTask,
    has_grammar: bool,
    now: std::time::Instant,
) -> EngineResult<bool> {
    if multi_stage && has_grammar && structured::drop_on_latched_link(task, latch.refusing(now)) {
        return Ok(false);
    }
    latched_refusal(latch, multi_stage, has_grammar, now)?;
    Ok(has_grammar)
}

/// The head's token from a masked step's wait, or the error that fails the
/// task with how to log it.
fn head_masked_token(
    w: MaskedWait,
    latch: &mut MaskLatch,
    now: std::time::Instant,
) -> Result<i32, (EngineError, Option<GrammarFailure>)> {
    match w {
        MaskedWait::Token(t) => {
            latch.on_evidence();
            Ok(t)
        }
        // The chain masks, but this step failed below (a stage's own
        // failure, a broken link below a middle, or a middle refusing while
        // the stage below it still owes a reply): a retryable decline.
        MaskedWait::Nack => Err((
            EngineError::Backend(STAGE_STEP_FAILED_MESSAGE.into()),
            Some(GrammarFailure::Nack),
        ))
        .inspect_err(|_| latch.on_evidence()),
        // A stage below lost its mask state: fail the task (the client may
        // retry), never latch.
        MaskedWait::MaskMiss => Err((EngineError::Backend(MASK_MISS_MESSAGE.into()), None)),
        // Silence on a link whose chain acknowledged a mask: a stall (a hung
        // stage), not an older build. The step fails with the timeout;
        // nothing is latched and the evidence stays (a late answer is
        // drained before the next step).
        MaskedWait::TimedOut(why) if latch.evidence => {
            warn!(%why, "gemma4: a structured-output step timed out on a link that \
                  acknowledged masks; failing the step without latching");
            Err((EngineError::Backend(why), None))
        }
        MaskedWait::Unacked(why) | MaskedWait::TimedOut(why) => {
            latch.trip(now);
            Err((
                EngineError::Backend(format!("{why}; {UPGRADE_EVERY_STAGE}")),
                Some(GrammarFailure::Upgrade),
            ))
        }
        // Never the answer to a masked step (see `wait_masked_reply`).
        MaskedWait::ProbeOk => Err((
            EngineError::Backend("a mask-support probe answer to a structured-output step".into()),
            None,
        )),
        MaskedWait::Failed(e) => Err((e, None)),
        MaskedWait::StillAnswering => Err((
            EngineError::Backend(STAGE_STILL_ANSWERING_MESSAGE.into()),
            Some(GrammarFailure::StillAnswering),
        )),
    }
}

/// The frames of a mask-support probe (see the stage-wire notes above
/// `MASK_ACK`): position 0, the one-row probe hidden, and for each of `tags`
/// (this stage's cross-KV outputs, so the next stage reads the count it
/// expects) an F32 `[1,1,1]` zero frame.
fn probe_frames(tags: &[i64]) -> StepFrames {
    let mut hid = 0u32.to_le_bytes().to_vec();
    hid.extend_from_slice(&MASK_PROBE.to_le_bytes());
    let zero = WireTensor::new(WireDType::F32, [1, 1, 1], vec![0; 4]);
    StepFrames {
        pos: encode_wire_position(0),
        hid: WireTensor::new(WireDType::I32, [1, 1, 2], hid),
        // Sequence 0 and start row 0: an older stage reads every frame, then
        // rejects the first [1,1,1] frame's shape before it stores any row.
        header: encode_cross_kv_header(0, &tags.iter().map(|&t| (t, 0)).collect::<Vec<_>>()),
        cross: vec![zero; tags.len()],
        mask: None,
    }
}

/// The wait for a probe's answer at a stage with `stages_below` stages after
/// it: `probe_timeout` just before the tail, a fifth of it more per stage
/// above (the [`masked_wait_budget`] pattern), so a middle above a silent
/// stage answers inside its upstream's wait.
fn probe_wait_budget(probe_timeout: Duration, stages_below: u32) -> Duration {
    let hops = stages_below.saturating_sub(1);
    probe_timeout.saturating_add((probe_timeout / 5).saturating_mul(hops))
}

/// A probe's wait: bounded, never closes the socket. Its answer is
/// [`StageReply::ProbeOk`]; a middle's not-acknowledged answer means a stage
/// below can't mask; an acknowledged NACK means a stage that masks failed it
/// (a lost link below a middle). Every other reply is a late one to an earlier step
/// (gemma4 replies carry no sequence number): skipped, the wait goes on, and
/// so is a late control ack while `owed` counts one. The bool says a skipped
/// reply was acknowledged (a late mask miss proves nothing).
async fn wait_probe_reply(
    g: &mut ActivationClient,
    budget: Duration,
    owed: &std::sync::atomic::AtomicU32,
) -> (MaskedWait, bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let deadline = std::time::Instant::now() + budget;
    let mut late_ack = false;
    loop {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        let tensor = match g.recv_token(remaining).await {
            Ok((t, _)) => t,
            Err(cascadia_transport::TransportError::FrameStartTimeout(_)) => {
                return (
                    MaskedWait::TimedOut(format!(
                        "no answer within {budget:?} to a mask-support probe; {}",
                        cascadia_grammar::STAGE_LOADING_NOTE
                    )),
                    late_ack,
                )
            }
            Err(e) => {
                return (
                    MaskedWait::Failed(EngineError::Backend(e.to_string())),
                    late_ack,
                )
            }
        };
        if owed.load(Relaxed) > 0 && is_control_ack(&tensor) {
            owed.fetch_sub(1, Relaxed);
            debug!("gemma4: skipped a late control ack in a mask-support probe's wait");
            continue;
        }
        match decode_stage_reply(&tensor) {
            Ok(StageReply::ProbeOk) => return (MaskedWait::ProbeOk, late_ack),
            // A stage that masks failed the probe (a middle lost its link
            // below): a failed step, not an older stage. The late replies
            // before the probe were drained, so this is its answer.
            Ok(StageReply::Nack) => return (MaskedWait::Nack, late_ack),
            Ok(StageReply::NotAcked) => {
                return (
                    // Silence below that middle included: a stage still
                    // loading its model answers the same way.
                    MaskedWait::Unacked(format!(
                        "a later stage relayed a mask-support probe to a stage that did not \
                         acknowledge it; {}",
                        cascadia_grammar::STAGE_LOADING_NOTE
                    )),
                    late_ack,
                );
            }
            Ok(reply) => {
                debug!(
                    ?reply,
                    "discarding a late reply in a mask-support probe's wait"
                );
                late_ack |= matches!(reply, StageReply::Token(_));
            }
            Err(e) => return (MaskedWait::Failed(e), late_ack),
        }
    }
}

/// A probe on the downstream link, as the head and every middle run it:
/// discard late replies, send the probe (the send cache untouched), wait for
/// its answer. The bool says a discarded late reply was acknowledged.
async fn probe_round(
    g: &mut ActivationClient,
    frames: StepFrames,
    budget: Duration,
    owed: &std::sync::atomic::AtomicU32,
    reply_owed: &mut bool,
) -> (MaskedWait, bool) {
    let late_ack = match drain_late_replies(g, owed, reply_owed).await {
        Ok(late_ack) => late_ack,
        Err(e) => return (MaskedWait::Failed(e), false),
    };
    // A probe's answer carries no sequence number either (see
    // [`masked_round`]).
    if *reply_owed {
        return (MaskedWait::StillAnswering, late_ack);
    }
    if let Err(e) = send_step(g, &frames.pos, &frames.hid, &frames.header, &frames.cross).await {
        return (
            MaskedWait::Failed(EngineError::Backend(e.to_string())),
            late_ack,
        );
    }
    let (wait, more) = wait_probe_reply(g, budget, owed).await;
    (wait, late_ack || more)
}

/// A middle's probe after it read one from upstream: forward `frames` (its
/// own probe) and wait. Returns the answer it owes upstream —
/// [`StageReply::ProbeOk`] only when the stage below answered so, else
/// [`StageReply::NotAcked`] — and whether the round discarded an
/// acknowledged late reply from below. `below_masks`: see [`middle_reply`];
/// with it, silence below answers an acknowledged NACK.
async fn middle_probe_step(
    down: &mut ActivationClient,
    frames: StepFrames,
    budget: Duration,
    owed: &std::sync::atomic::AtomicU32,
    below_masks: &mut bool,
    reply_owed: &mut bool,
) -> (StageReply, bool) {
    let (wait, late_ack) = probe_round(down, frames, budget, owed, reply_owed).await;
    *below_masks |= late_ack || matches!(wait, MaskedWait::ProbeOk | MaskedWait::Nack);
    let reply = match wait {
        MaskedWait::ProbeOk => StageReply::ProbeOk,
        MaskedWait::TimedOut(why) if *below_masks => {
            warn!(%why, "gemma4: the chain below acknowledged masks, then stalled on a \
                  mask-support probe; answering an acknowledged NACK");
            StageReply::Nack
        }
        // This stage's link below failed, or a stage below that masks failed
        // the probe: an acknowledged NACK, so the head fails the task without
        // taking it for an older stage.
        MaskedWait::Failed(e) => {
            warn!(error = %e, "gemma4: the link below failed a mask-support probe");
            StageReply::Nack
        }
        MaskedWait::Nack => StageReply::Nack,
        MaskedWait::StillAnswering => {
            warn!("gemma4: the stage below still owes an earlier step's reply; NACKing a probe");
            StageReply::Nack
        }
        other => {
            warn!(
                ?other,
                "gemma4: the stage below did not acknowledge a mask-support probe"
            );
            StageReply::NotAcked
        }
    };
    (reply, late_ack)
}

/// The head's verdict on a probe's answer: `Ok` records the evidence that
/// every later stage masks; silence or a not-acknowledged answer latches
/// (for [`MASK_PROBE_REPROBE_AFTER`]) and fails the task with the upgrade
/// message; a link failure fails the task without latching.
fn head_probe_verdict(
    w: MaskedWait,
    latch: &mut MaskLatch,
    now: std::time::Instant,
) -> Result<(), (EngineError, Option<GrammarFailure>)> {
    match w {
        MaskedWait::ProbeOk => {
            latch.on_evidence();
            Ok(())
        }
        MaskedWait::Unacked(why) | MaskedWait::TimedOut(why) => {
            latch.trip_probe(now);
            Err((
                EngineError::Backend(format!("{why}; {UPGRADE_EVERY_STAGE}")),
                Some(GrammarFailure::Upgrade),
            ))
        }
        MaskedWait::Failed(e) => Err((e, None)),
        MaskedWait::StillAnswering => Err((
            EngineError::Backend(STAGE_STILL_ANSWERING_MESSAGE.into()),
            Some(GrammarFailure::StillAnswering),
        )),
        // A stage that masks failed the probe: the chain masks; the task
        // fails as a lost step, nothing is latched.
        MaskedWait::Nack => {
            latch.on_evidence();
            Err((
                EngineError::Backend(STAGE_STEP_FAILED_MESSAGE.into()),
                Some(GrammarFailure::Nack),
            ))
        }
        other => Err((
            EngineError::Backend(format!(
                "unexpected answer to a mask-support probe: {other:?}"
            )),
            None,
        )),
    }
}

/// Whether a structured-output task admitted now must probe the pipeline
/// first: more than one stage, and no evidence yet that every later stage
/// masks (never shown, or latched since).
fn needs_mask_probe(latch: &MaskLatch, multi_stage: bool, has_grammar: bool) -> bool {
    multi_stage && has_grammar && !latch.evidence
}

/// A queued task with its grammar compiled at submit.
struct PendingTask {
    task: GenerationTask,
    grammar: Option<CompiledGrammar>,
}

pub struct Gemma4Engine {
    spec: ShardSpec,
    /// Count of layers whose own KV lives entirely in stage_0 and is SHARED by later stages
    /// (Gemma 4 E2B/E4B KV-sharing). Own-KV layers are `[0, total_layers - num_kv_shared_layers)`.
    /// Zero for dense models (every stage bears its own KV).
    num_kv_shared_layers: u32,
    /// Total pipeline stages (= `Gemma4Builder::total`). Used to map own-KV layers → KV-bearing ranks.
    num_stages: u32,
    runtime: OvRuntime,
    tokenizer: Option<Arc<Tokenizer>>,
    /// The model's window, which `submit` refuses a longer prompt against.
    prompt_window: Option<u32>,
    /// Tool-call marker tokens decoded as text (Gemma 4); empty for other
    /// vocabularies or without a tokenizer. See `decode_keep`.
    tool_markers: Vec<(u32, String)>,
    /// All EOS token ids configured for the model. Generation stops on
    /// the first token that matches ANY of these. See `lookup_eos`.
    eos_token_ids: Vec<u32>,
    /// Builds structured-output grammars for this tokenizer; `Err` holds why
    /// it couldn't be built (structured-output tasks are then refused).
    grammar_factory: structured::LazyGrammarFactory,
    upstream: Option<Arc<tokio::sync::Mutex<ActivationServer>>>,
    downstream: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
    runtime_handle: tokio::runtime::Handle,
    position: i64,
    /// Issue-34: a warm restore (`set_state_blob`) leaves residue this model's cheap
    /// `reset_state` cannot scrub (see shim.cpp). Track it so the next reset rebuilds the
    /// request instead — mirrors qwen36. Without it, restore-over-live-state corrupts the
    /// warm continuation AND leaks (reasoning-channel `***`) into the following cold turn.
    state_restored: bool,
    /// Map of canonical name (e.g. "input_ids", "attention_mask") to the
    /// IR's primary port name. Resolved at engine build time via the
    /// alias lookup (the IR's primary name is sometimes an internal
    /// node id, not the canonical name). Empty for v3 IRs.
    canonical_inputs: std::collections::HashMap<String, String>,
    pending: Vec<PendingTask>,
    active: Option<ActiveTask>,
    /// Cross-stage shared KV this stage PRODUCES (Gemma 4 E2B/E4B KV-sharing):
    /// each `cross_kv.*` output port + its wire tag (source layer + key/value).
    /// Read after each infer and sent downstream tagged so the consumer pairs
    /// by source identity, not port position. Empty for single-stage / dense
    /// shards (e.g. 31B → zero-cost pure hidden relay).
    cross_kv_out: Vec<CrossKvOut>,
    /// Cross-stage shared KV this stage CONSUMES: each `external_kv.*` input
    /// port + the wire tag it must be fed from. Matched against the tagged
    /// frames received from upstream each step.
    external_kv_in: Vec<ExternalKvIn>,
    /// Cross-stage KV received from upstream this task, keyed by wire tag, fed
    /// whole into the `external_kv.*` inputs each step.
    external_kv: SharedKvBuf,
    /// What this stage sent downstream of each `cross_kv.*` tag, per sequence.
    cross_kv_tx: CrossKvSender,
    step_warn: StepWarnLimiter,
    /// Control acks the downstream link still owes: each CAPTURE/RESTORE/ABORT ack wait that
    /// timed out leaves one ack in flight. See `wait_plain_reply`.
    control_acks_owed: std::sync::atomic::AtomicU32,
    /// Set when the head's downstream link is closed for good (see `fail_if_downstream_closed`).
    /// Handed out by `failure()`, so the server exits for a supervisor restart.
    failure: cascadia_engine::EngineFailure,
    /// Rate limit of the structured-output task-failure WARN.
    grammar_warn: StepWarnLimiter,
    /// Why the current step failed when the failure is a structured-output
    /// task's own (set where it happens, taken by `step`); `None` otherwise.
    grammar_failure: Option<GrammarFailure>,
    /// Head: set when a later stage didn't acknowledge a masked step.
    mask_latch: MaskLatch,
    /// The last token mask sent downstream, so a repeat goes as the short
    /// marker. Cleared on every failed step, an ABORT and a latch.
    mask_send: MaskSendCache,
    /// Relay stages: the last token mask decoded from the upstream, which a
    /// repeat marker stands for. Cleared when a re-attach replaces the upstream.
    mask_recv: MaskRecvCache,
    /// Middles: see [`OwedLateAck`].
    owed_late_ack: OwedLateAck,
    /// Middles: the chain below has acknowledged a mask (see
    /// [`middle_reply`]). Cleared when a re-attach replaces the downstream.
    below_masks: bool,
    /// Pipeline stages after this one (0 on the tail); sizes masked waits.
    stages_below: u32,
    /// How long the stage just before the tail waits for the answer to a
    /// mask-support probe; stages above it wait a little more
    /// ([`probe_wait_budget`]).
    mask_probe_timeout: Duration,
    /// Issue-34 Option C: opaque KV blob cache for the coordination plane.
    #[cfg(feature = "kv_coord")]
    kv: crate::kv_coordination::OvKvCache,
    /// Issue-34 Option C: lock-free holder mirror of `kv` — the capture sites write both, and
    /// `kv_holder()` hands this out so a busy engine answers pulls without contending the engine lock.
    #[cfg(feature = "kv_coord")]
    kv_share: crate::kv_coordination::SharedKvCache,
}

impl Gemma4Engine {
    /// Resolve a canonical input name to the IR's primary port name.
    fn input_named(&self, canonical: &str) -> Option<&str> {
        self.canonical_inputs.get(canonical).map(|s| s.as_str())
    }

    fn build_feed_first(&mut self, input_ids: &[i64], position: i64) -> EngineResult<()> {
        // Gemma4: input_ids + position_ids only. The causal mask is baked into
        // the IR (no attention_mask input) and RoPE is computed internally from
        // position_ids (no cos/sin). Own KV is OV-stateful; cross-stage shared
        // KV (external_kv.*) is fed by feed_external_kv().
        let seq_len = input_ids.len();
        let pos: Vec<i64> = (position..position + seq_len as i64).collect();
        let in_ids = self
            .input_named("input_ids")
            .ok_or_else(|| EngineError::Backend("gemma4 IR missing input_ids".into()))?
            .to_string();
        let in_pos = self
            .input_named("position_ids")
            .ok_or_else(|| EngineError::Backend("gemma4 IR missing position_ids".into()))?
            .to_string();
        self.runtime
            .set_input(
                &in_ids,
                ShimDType::I64,
                &[1, seq_len],
                &i64_to_bytes(input_ids),
            )
            .map_err(map_ov_err)?;
        self.runtime
            .set_input(&in_pos, ShimDType::I64, &[1, seq_len], &i64_to_bytes(&pos))
            .map_err(map_ov_err)?;
        self.feed_external_kv()?;
        Ok(())
    }

    fn build_feed_relay(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
    ) -> EngineResult<()> {
        // hidden_states (f32) + position_ids. `shape[2]` is the full width
        // (hidden_size + the per-layer-embedding tail when pli_dim>0); the IR
        // input accepts that width, so PLI rides inside hidden_states with no
        // special handling here.
        let seq_len = shape[1];
        let pos: Vec<i64> = (position..position + seq_len as i64).collect();
        let in_hs = self
            .input_named("hidden_states")
            .ok_or_else(|| EngineError::Backend("gemma4 IR missing hidden_states".into()))?
            .to_string();
        let in_pos = self
            .input_named("position_ids")
            .ok_or_else(|| EngineError::Backend("gemma4 IR missing position_ids".into()))?
            .to_string();
        // Gemma 4 keeps activations in f32 — the IR's hidden_states input is
        // f32 (unlike v5, whose hidden is f16). Feed raw f32; the upstream
        // stage sends it as f32 over the wire (see send_hidden_downstream).
        let hs_bytes = f32_to_bytes(hidden);
        self.runtime
            .set_input(&in_hs, ShimDType::F32, &shape, &hs_bytes)
            .map_err(map_ov_err)?;
        self.runtime
            .set_input(&in_pos, ShimDType::I64, &[1, seq_len], &i64_to_bytes(&pos))
            .map_err(map_ov_err)?;
        self.feed_external_kv()?;
        Ok(())
    }

    /// Feed cross-stage shared KV (`external_kv.{i}.{key,value}` inputs) from
    /// the tensors accumulated from upstream this task, matched by wire TAG (source
    /// layer + key/value role) rather than by position — so pairing is correct
    /// regardless of port ordering, and a missing source is a clear error, not
    /// silent wrong-KV. No-op for stages with no external sources (single-stage
    /// / dense shards).
    fn feed_external_kv(&mut self) -> EngineResult<()> {
        if self.external_kv_in.is_empty() {
            return Ok(());
        }
        for ext in &self.external_kv_in {
            let (shape, bytes) = self.external_kv.get(ext.tag).ok_or_else(|| {
                EngineError::Backend(format!(
                    "external_kv input {} needs cross-stage KV (tag {}) but no matching frame \
                     arrived from upstream — the immediate upstream stage does not produce it. \
                     Non-adjacent KV sharing across more than one pipeline hop is not supported; \
                     export with KV source/consumer on adjacent stages (or fewer stages).",
                    ext.name, ext.tag
                ))
            })?;
            self.runtime
                .set_input(&ext.name, ShimDType::F32, &shape, bytes)
                .map_err(map_ov_err)?;
        }
        Ok(())
    }

    fn run_first(
        &mut self,
        input_ids: &[i64],
        position: i64,
    ) -> EngineResult<(Vec<f32>, Vec<usize>)> {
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
        self.build_feed_relay(hidden, shape, position)?;
        self.runtime.infer().map_err(map_ov_err)?;
        let (dtype, out_shape, bytes) = self.runtime.output(0).map_err(map_ov_err)?;
        Ok((bytes_to_f32(dtype, &bytes)?, out_shape))
    }

    /// Head only: after a failed exchange, a closed downstream link fails the engine with `cause`.
    fn check_downstream_link(&self, cause: &dyn std::fmt::Display) {
        if let Some(downstream) = &self.downstream {
            let link = self.block_on(downstream.lock());
            fail_if_downstream_closed(&self.failure, &link, cause);
        }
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

    /// Return to a clean between-requests state after `reattach_streams`: drop the
    /// active task, reset the OV internal KV and rewind the wire position. The
    /// field writes happen before the OV call, so they take effect even when the
    /// reset errors — mirrors `step_first`'s error path.
    ///
    /// `state_restored` is deliberately KEPT: the cheap `reset_state` cannot scrub
    /// warm-restore residue, and the flag is what makes the next new sequence
    /// rebuild the request (`scrub_for_new_sequence`). Clearing it here would run
    /// the next cold turn on the restore residue.
    fn reset_session_state(&mut self) -> Result<(), OvError> {
        self.active = None;
        self.position = 0;
        self.runtime.reset_state()
    }

    /// Scrub own KV before a new sequence starts at position 0 (head cold
    /// admission, relay wire position 0). A prior restore leaves residue the
    /// cheap `reset_state` can't scrub, so rebuild the request instead and only
    /// then forget the restore; on a failed rebuild the flag stays set so the
    /// next new sequence retries it (`crate::runtime::clear_ov_state`).
    fn scrub_for_new_sequence(&mut self) -> EngineResult<()> {
        crate::runtime::clear_ov_state(&mut self.runtime, &mut self.state_restored)
    }

    /// Relay half of [`Self::scrub_for_new_sequence`]: see
    /// [`relay_scrub_at_wire_position`].
    fn relay_scrub(&mut self, position: i64) -> EngineResult<()> {
        relay_scrub_at_wire_position(position, &mut self.runtime, &mut self.state_restored)
    }

    /// Sends one step downstream. `mask` (the next token's mask words) only
    /// on a masked step: the hidden frame then carries it (see
    /// [`encode_hidden_frame`]); every other frame is unchanged.
    fn send_hidden_downstream(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
        seq: u64,
        mask: Option<Vec<u32>>,
    ) -> EngineResult<()> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        let mut f = self.step_frames(hidden, shape, position, seq, mask)?;
        let cache = &mut self.mask_send;
        crate::dist_spec::run_async_pub(&self.runtime_handle, async move {
            let mut guard = downstream.lock().await;
            send_step_cached(&mut guard, &mut f, cache).await
        })
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(())
    }

    /// The frames of one step from this stage's last inference. `mask` moves
    /// into the frames: the send compares and records it there.
    fn step_frames(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
        seq: u64,
        mask: Option<Vec<u32>>,
    ) -> EngineResult<StepFrames> {
        // Gemma 4 activations are f32 (the IR's hidden_states input/output are
        // f32). Send raw f32 so the downstream stage feeds it without a lossy
        // f16 round-trip — matches the f32 Core reference.
        let hid = encode_hidden_frame(hidden, shape, mask.as_deref())?;
        // The absolute start-position rides as its own frame (sent first): relay
        // stages use it directly as their position_ids base and reset their KV
        // when it is 0. MAX_RANK=3 + the strict payload==shape*dtype check leave
        // no room to pack it into the hidden tensor.
        let pos = encode_wire_position(position);
        // Gemma 4 E2B/E4B: this stage's source layers produced cross-stage
        // shared KV (`cross_kv.*` outputs) downstream stages consume as their
        // `external_kv.*` inputs. Read each from the just-completed inference,
        // pack the rank-4 [1,kvh,ctx,hd] tensor into a rank-3 wire frame
        // [kvh,ctx,hd] (batch is always 1; transport caps rank at MAX_RANK=3),
        // and tag it by source so the consumer pairs explicitly. Only the rows
        // this step added go out once the consumer holds the rest (see
        // `CrossKvSender::frame`). A self-describing header (seq, count, tag/start
        // per frame) precedes the frames so the consumer reads exactly the right
        // number — desync-proof. Count 0 for single-stage / dense shards.
        let outs = self.cross_kv_out.clone();
        let mut entries = Vec::with_capacity(outs.len());
        let mut cross_frames = Vec::with_capacity(outs.len());
        for o in &outs {
            let (dt, oshape, bytes) = self.runtime.output(o.out_idx).map_err(map_ov_err)?;
            // Issue-34 diag: on a PREFILL send (multi-token), log this shared-KV frame's context
            // depth. Warm-resume must ship cat(restored_prefix, suffix) — i.e. ctx == full prompt
            // len. If warm ctx == suffix len only, the cross_kv side-output is NOT reading the
            // set_state-restored variable (stale/unfused copy) ⇒ that is the warm≠cold root cause.
            // `kv_coordination` (and so `fnv1a64`) only exists under the `kv_coord` feature, so this
            // diagnostic must be gated with it — ungated it broke `cargo check` with default features.
            #[cfg(feature = "kv_coord")]
            if shape[1] > 1 && oshape.len() == 4 {
                info!(
                    tag = o.tag,
                    ctx = oshape[2],
                    tokens = shape[1],
                    position,
                    fnv = crate::kv_coordination::fnv1a64(&bytes),
                    "gemma4_cross_kv_prefill_ctx"
                );
            }
            let (start, frame) = self
                .cross_kv_tx
                .frame(seq, o.tag, position, shape[1], dt, &oshape, bytes)?;
            cross_frames.push(frame);
            entries.push((o.tag, start));
        }
        Ok(StepFrames {
            pos,
            hid,
            header: encode_cross_kv_header(seq, &entries),
            cross: cross_frames,
            mask,
        })
    }

    /// A plain step's token (see [`wait_plain_reply`]). A late acknowledged
    /// reply it skips proves the chain masks: it clears the latch.
    fn recv_token_from_downstream(&mut self, prefill: bool) -> EngineResult<i32> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        let owed = &self.control_acks_owed;
        let cache = &mut self.mask_send;
        let (token, late_ack) =
            crate::dist_spec::run_async_pub(&self.runtime_handle, async move {
                let mut guard = downstream.lock().await;
                plain_reply_settled(&mut guard, prefill, owed, cache).await
            })?;
        // Replies come in order: a stalled step's owed reply came before this
        // one (skipped) or will never come.
        self.mask_latch.reply_owed = false;
        if late_ack {
            self.mask_latch.clear();
            self.owed_late_ack.on_ack_from_below();
        }
        Ok(token)
    }

    /// The upstream's next step: its hidden frame, resolved against this
    /// link's receive cache once every frame of the step is read (a repeat
    /// marker becomes the last mask decoded, or [`HiddenIn::MaskMiss`]), its
    /// position and its sequence id. A read or decode error clears the cache.
    fn recv_hidden_from_upstream(&mut self) -> EngineResult<(HiddenIn, i64, u64)> {
        match self.recv_step_from_upstream() {
            Ok((hidden_in, position, seq)) => Ok((
                resolve_hidden(hidden_in, &mut self.mask_recv),
                position,
                seq,
            )),
            Err(e) => {
                self.mask_recv.clear();
                Err(e)
            }
        }
    }

    fn recv_step_from_upstream(&mut self) -> EngineResult<(HiddenIn, i64, u64)> {
        // Wire order per step: position frame, hidden frame, cross-KV header, then `count` cross-KV
        // frames. The position read transparently absorbs any I8 control frame (CAPTURE/RESTORE)
        // that arrives between turns (stateful workers only).
        let pos_t = self.recv_position_or_control()?;
        let upstream = self
            .upstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no upstream".into()))?;
        let consumes = self.external_kv_in.len();
        // pos was already read via recv_position_or_control (the IDLE wait that
        // also absorbs a CAPTURE/RESTORE control frame between turns); the
        // frames that FOLLOW are mid-step replies (Item 5).
        let (hid_t, (seq, entries), ext_tensors) = self.block_on(async move {
            let mut guard = upstream.lock().await;
            recv_step_frames(&mut guard, consumes).await
        })?;
        // Decode + strictly validate the position outside the transport
        // closure (so a bad frame is a clear EngineError, not a silent desync).
        let position = decode_wire_position(&pos_t)?;
        // Every frame of the step is read before the hidden is decoded, so a
        // frame this stage rejects leaves the link aligned. A mask-support
        // probe leaves this stage's cross-KV inputs as they were.
        let hidden_in = decode_hidden_frame(&hid_t)?;
        if hidden_in == HiddenIn::Probe {
            return Ok((hidden_in, position, seq));
        }
        ingest_cross_kv(
            &mut self.external_kv,
            &self.external_kv_in,
            position,
            seq,
            &entries,
            ext_tensors,
        )?;
        Ok((hidden_in, position, seq))
    }

    /// Read one frame from upstream, transparently handling any I8 control frame (CAPTURE/RESTORE/
    /// ABORT) and looping until a real (non-control) frame — the position tensor — arrives.
    fn recv_position_or_control(&mut self) -> EngineResult<WireTensor> {
        // Re-iterates only on the kv_coord control-frame path (I8 → continue); without kv_coord
        // that branch is compiled out and the body runs exactly once.
        #[cfg_attr(not(feature = "kv_coord"), allow(clippy::never_loop))]
        loop {
            let upstream = self
                .upstream
                .clone()
                .ok_or_else(|| EngineError::Backend("no upstream".into()))?;
            let t = self
                .block_on(async move {
                    let mut guard = upstream.lock().await;
                    Ok::<_, cascadia_transport::TransportError>(guard.recv().await?.0)
                })
                .map_err(|e| EngineError::Backend(e.to_string()))?;
            #[cfg(feature = "kv_coord")]
            if t.dtype == WireDType::I8 {
                self.handle_inbound_control(&t)?;
                continue;
            }
            return Ok(t);
        }
    }

    fn send_token_to_upstream(&mut self, token: i32) -> EngineResult<()> {
        let upstream = self
            .upstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no upstream".into()))?;
        let frames = upstream_plain_frames(&mut self.owed_late_ack, encode_token_reply(token));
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

    /// A masked step's two-lane reply upstream. `late_ack`: this step's
    /// masked round discarded an acknowledged late reply from below.
    fn send_masked_reply_upstream(
        &mut self,
        reply: StageReply,
        late_ack: bool,
    ) -> EngineResult<()> {
        let upstream = self
            .upstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no upstream".into()))?;
        let tensor = encode_masked_reply(reply);
        self.owed_late_ack.after_masked_reply(reply, late_ack);
        self.block_on(async move {
            let mut guard = upstream.lock().await;
            guard.send(&tensor).await
        })
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(())
    }

    fn step_first(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.active.is_none() && !self.pending.is_empty() {
            let PendingTask { mut task, grammar } = self.pending.remove(0);
            if let Some(refusal) = head_failed_refusal(&self.failure, &task.task_id) {
                return Ok(refusal);
            }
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
            // prefill below carries them as context. No-op when not resuming
            // (`resume_ids()` normalizes a wire-legal `Some([])` too).
            let resume = task.resume_ids().map(<[i32]>::to_vec);
            if let Some(r) = resume.as_deref() {
                // Peer-supplied indices reach native OV prefill — bound them first.
                let vocab = crate::resume_vocab_bound(&tok);
                if let Err(e) = cascadia_types::validate_resume_ids(r, Some(vocab)) {
                    let id = task.task_id.clone();
                    return Ok(vec![(
                        id.clone(),
                        Chunk::error(id, format!("invalid resume prefix: {e}")),
                    )]);
                }
                // Exhausted budget: finish Length with ZERO new tokens — the old
                // flow pushed the first token before its length check and
                // overshot prefix+new past max_tokens.
                if r.len() >= task.max_tokens.max(1) as usize {
                    let mut c = Chunk::final_marker(task.task_id.clone(), "");
                    c.n_tokens = Some(0);
                    c.finish_reason = Some(cascadia_types::FinishReason::Length);
                    return Ok(vec![(task.task_id.clone(), c)]);
                }
            }
            // Structured output: the matcher starts after the resume seed (if
            // any), before any model work, so a seed the grammar rejects costs
            // nothing and fails this task only.
            let mut grammar = match grammar.as_ref().map(|g| {
                start_grammar(g, &cascadia_types::resume_generated_seed(resume.as_deref()))
            }) {
                None => None,
                Some(Ok(mask)) => Some(mask),
                Some(Err(e)) => {
                    let id = task.task_id.clone();
                    return Ok(vec![(id.clone(), Chunk::error(id, e.to_string()))]);
                }
            };
            // A structured-output task on a pipeline that didn't acknowledge an
            // earlier masked step fails here, before any warm-resume exchange.
            // A slow but new tail's late answer, already in the socket, clears
            // the latch first.
            let multi_stage = !(self.spec.is_first_stage && self.spec.is_last_stage);
            if multi_stage
                && grammar.is_some()
                && (self.mask_latch.since.is_some() || self.mask_latch.reply_owed)
            {
                self.drain_late_downstream_replies();
            }
            match admit_on_latch(
                &mut self.mask_latch,
                multi_stage,
                &mut task,
                grammar.is_some(),
                std::time::Instant::now(),
            ) {
                Ok(keep) => {
                    if !keep {
                        grammar = None;
                    }
                }
                Err(e) => {
                    self.grammar_failure = Some(self.mask_latch.refusal_kind());
                    return Err(e.for_task(task.task_id.clone()));
                }
            }
            // No evidence yet that every later stage masks: probe now, before
            // any warm-resume exchange or prefill, so an older stage costs this
            // task a short probe wait, not a token deadline.
            if needs_mask_probe(&self.mask_latch, multi_stage, grammar.is_some()) {
                if let Err((e, kind)) = self.probe_downstream() {
                    // An unanswered probe latched the pipeline: a best-effort
                    // task is stepped unmasked instead of failing.
                    if structured::drop_on_latched_link(&mut task, self.mask_latch.since.is_some())
                    {
                        grammar = None;
                    } else {
                        self.grammar_failure = kind;
                        return Err(e.for_task(task.task_id.clone()));
                    }
                }
            }
            cascadia_types::append_resume_ids(&mut prompt_ids, resume.as_deref());
            // Issue-34 warm-resume (gated, single-stage for now — multi-stage needs the RESTORE
            // broadcast). Restore a cached strict-prefix blob and prefill only the suffix; else cold.
            #[cfg_attr(not(feature = "kv_coord"), allow(unused_mut))]
            let mut warm_prefix = 0usize;
            #[cfg(feature = "kv_coord")]
            {
                let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
                if let Some((blob, len, plane_pulled)) =
                    self.kv.take_warm(&task.tenant, &prompt_i32)
                {
                    // Restore must land on a CLEAN request: this model's `reset_state` leaves residue
                    // (shim.cpp), and set_state over the prior throwaway turn's live state corrupts the
                    // warm continuation + leaks into the next cold turn. Rebuild first, mark restored so
                    // the following cold reset upgrades to a rebuild too.
                    let set_ok = self.restore_blob_clean(&blob);
                    // Issue-34 diag (mirror qwen36 70687b9): does set_state round-trip at the DECLARED
                    // level on THIS device? gemma4's head IR uniquely has cross_kv side-consumers on the
                    // KV concat. Mismatch ⇒ plugin set_state infidelity (mode A); exact ⇒ the warm≠cold
                    // delta is the cross_kv side-output reading a stale buffer (mode B, exporter fix).
                    if set_ok
                        && std::env::var("CASCADIA_GEMMA4_POSTPREFILL_FP")
                            .ok()
                            .as_deref()
                            == Some("1")
                    {
                        match self.runtime.get_state_blob() {
                            Ok(rt) => {
                                let a = crate::kv_coordination::fnv1a64(&blob);
                                let b = crate::kv_coordination::fnv1a64(&rt);
                                if a != b {
                                    warn!(set_fnv = a, rt_fnv = b, set_len = blob.len(), rt_len = rt.len(),
                                        "gemma4_state_roundtrip_mismatch (set_state lossy at declared level)");
                                } else {
                                    info!(
                                        fnv = a,
                                        len = blob.len(),
                                        "gemma4_state_roundtrip_exact (declared state faithful)"
                                    );
                                }
                            }
                            Err(e) => {
                                warn!(error = %e, "gemma4: get_state_blob round-trip diag failed")
                            }
                        }
                    }
                    if set_ok {
                        // Multi-stage: RESTORE the whole downstream chain (all-or-nothing); any rank
                        // short ⇒ ABORT everyone + cold (never a partial/corrupt warm).
                        let multi = self.downstream.is_some() && !self.spec.is_last_stage;
                        let chain_ok = !multi || {
                            let epoch = crate::kv_coordination::synth_epoch(&prompt_i32[..len]);
                            match self.send_restore_downstream(epoch) {
                                Ok(true) => true,
                                r => {
                                    if let Err(e) = r {
                                        self.check_downstream_link(&format!("RESTORE: {e}"));
                                    }
                                    let _ = self.send_abort_downstream();
                                    false
                                }
                            }
                        };
                        if chain_ok {
                            // Real KV depth, not the token count (off-by-one — see kv_seq_from_blob).
                            warm_prefix = crate::kv_coordination::kv_seq_from_blob(&blob)
                                .map(|s| s.min(len))
                                .unwrap_or(len);
                            info!(
                                warm_prefix,
                                matched = len,
                                plane_pulled,
                                "gemma4 warm-resumed from KV blob"
                            );
                        } else {
                            let _ = self.runtime.reset_state();
                            warn!("gemma4: pipeline restore incomplete; cold reprefill");
                        }
                    }
                }
            }
            if warm_prefix == 0 {
                // A prior restore leaves residue cheap reset_state can't scrub — rebuild the request so
                // this cold turn (incl. a fresh session after a warm-migrated turn on the same runtime)
                // starts truly clean, not in the donor's reasoning-channel trajectory.
                self.scrub_for_new_sequence()?;
            }
            self.position = warm_prefix as i64;
            info!(
                task = %task.task_id,
                prompt_tokens = prompt_ids.len(),
                warm_prefix,
                "gemma4 task active"
            );
            // Option B: pre-seed `generated` + `last_text` with the resumed
            // tokens so the budget check bounds prefix+new (not just new) and
            // the first NEW tail token decodes WITH the prefix as context.
            // Empty seed on a normal turn ⇒ identical to today.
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
                last_text: resume_last_text,
                prefilled: false,
                last_token: 0,
                warm_prefix,
                resume_seed_len,
                kv_seq: new_sequence_id(),
                started: std::time::Instant::now(),
                t_alpha_compute: std::time::Duration::ZERO,
                t_wire: std::time::Duration::ZERO,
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
            // DEBUG, not WARN: the outer step() emits the rate-limited WARN
            // for the same error (StepWarnLimiter); a second unconditional
            // WARN here would bypass the limiter and double-log every
            // first-stage failure.
            debug!(
                error = %e,
                "step_first failed; clearing active + reset_state so next \
                 task starts fresh (downstream socket may still be dead)"
            );
            self.check_downstream_link(&e);
            // Attribute to the failed task (if one was active) before we
            // null it, so the runner routes the failure to that task's
            // stream instead of ending whichever stream observes the Err.
            let failed = self.active.as_ref().map(|a| a.task.task_id.clone());
            self.active = None;
            let _ = self.runtime.reset_state();
            self.position = 0;
            res = Err(match failed {
                Some(id) => e.for_task(id),
                None => e,
            });
        }
        res
    }

    fn step_first_body(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.active.is_none() {
            return Ok(Vec::new());
        }
        let (prefill, tokens, seed_len) = {
            let a = self.active.as_mut().unwrap();
            if !a.prefilled {
                a.prefilled = true;
                // warm_prefix is 0 on the cold/default path ⇒ full prompt (unchanged).
                (
                    true,
                    a.prompt_ids[a.warm_prefix..].to_vec(),
                    a.resume_seed_len,
                )
            } else {
                (false, vec![a.last_token as i64], 0)
            }
        };
        let single_stage = self.spec.is_first_stage && self.spec.is_last_stage;

        // A structured-output task on a pipeline that didn't acknowledge an
        // earlier masked step fails at once, before any frame is sent.
        let has_grammar = self.active.as_ref().is_some_and(|a| a.grammar.is_some());
        if let Err(e) = latched_refusal(
            &mut self.mask_latch,
            !single_stage,
            has_grammar,
            std::time::Instant::now(),
        ) {
            self.grammar_failure = Some(self.mask_latch.refusal_kind());
            return Err(e);
        }

        // A generation request must carry at least one prompt token; an empty
        // prompt would otherwise emit a fabricated token with no inference.
        if prefill && tokens.is_empty() {
            return Err(EngineError::Backend(
                "empty prompt: no tokens to prefill".into(),
            ));
        }

        // The whole prompt (prefill) or one decode token in a single
        // multi-token inference; the IR keeps own KV internally. The absolute
        // start-position is sent downstream so relay stages align position_ids
        // and reset on 0.
        // Issue-34: fold the prefill in `prefill_chunk()`-sized spans. Default = PREFILL_CHUNK (1,024),
        // bounding the last stage's logits buffer. CASCADIA_GEMMA4_FORCE_T1_PREFILL=1 ⇒ T=1, so a warm-resumed SUFFIX prefill
        // and a cold FULL prefill traverse the identical per-token kernel. Without it the two use
        // different GEMM batch shapes (e.g. 22 vs 93 tokens) over int4 weights, and the rounding delta
        // flips a token ⇒ cross-chain warm != cold. Mirrors qwen36's FORCE_T1_PREFILL.
        let chunk = prefill_chunk();
        // Option B: a resumed prefill must reproduce the DONOR's compute
        // pattern — the rendered prompt in the engine's normal (batched)
        // prefill shape, then the resume SEED folded one token at a time,
        // exactly as the donor generated it token-by-token. Folding the seed
        // into the prompt batch changes the int4 GEMM batch shape, and the
        // rounding delta at the seam flips the first continued token under
        // greedy (rig 2026-08-27: the alternate gemma4 continued 3 tokens
        // then bailed to its EOS mode — REGENERATED verdict). Same numerics
        // class the FORCE_T1_PREFILL knob exists for, but resume needs the
        // SPLIT shape (all-T=1 would instead diverge the PROMPT segment from
        // the donor's batched prefill), and needs it unconditionally.
        let seed_split = if prefill {
            tokens.len().saturating_sub(seed_len)
        } else {
            tokens.len()
        };
        let mut alpha = std::time::Duration::ZERO;
        let mut wire = std::time::Duration::ZERO;
        let next_token: i32;
        let position = self.position;
        // A structured-output task's matcher, held out of `active` for this
        // step's pick (emit_token puts it back). `None` for every other task.
        let mut grammar = self.active.as_mut().and_then(|a| a.grammar.take());
        if prefill && tokens.len() > 1 && (chunk < tokens.len() || seed_split < tokens.len()) {
            next_token = fold_prefill(
                tokens.len(),
                chunk,
                seed_split,
                grammar.as_mut(),
                |range, mask| {
                    let span = &tokens[range];
                    let pos = self.position;
                    let ts = std::time::Instant::now();
                    let (out, shape) = self.run_first(span, pos)?;
                    alpha += ts.elapsed();
                    self.position += span.len() as i64;
                    // Every span goes downstream so each stage folds the same way; the tokens from all
                    // but the final span are discarded (the last one is the first decode token).
                    // Always use the PREFILL (widened) deadline here even for T=1 spans: this is a
                    // prefill, and the first span after a warm RESTORE follows a heavy set_state on the
                    // downstream stage — the strict decode budget wedges there and the turn returns empty.
                    let (tok, w) =
                        self.resolve_next_token(&out, &shape, single_stage, pos, true, mask)?;
                    wire += w;
                    Ok(tok)
                },
            )?;
        } else {
            let ts = std::time::Instant::now();
            let (out, shape) = self.run_first(&tokens, position)?;
            alpha = ts.elapsed();
            self.position += tokens.len() as i64;
            // 1-token prompt prefill costs the same downstream as a decode step —
            // keep the strict deadline (mirrors step_middle's shape[1] > 1) so
            // wedge eviction stays fast.
            let (tok, w) = self.resolve_next_token(
                &out,
                &shape,
                single_stage,
                position,
                prefill && tokens.len() > 1,
                step_mask(grammar.as_mut(), prefill, tokens.len(), tokens.len()),
            )?;
            wire = w;
            next_token = tok;
        }
        if let Some(a) = self.active.as_mut() {
            a.t_alpha_compute += alpha;
            a.t_wire += wire;
            // A best-effort grammar dropped during the step leaves its matcher.
            a.grammar = grammar.filter(|_| !a.task.grammar_dropped.get());
        }

        self.emit_token(next_token)
    }

    /// From a first-stage output, produce the next token: argmax locally when
    /// this is the only stage, otherwise forward the hidden state downstream
    /// and await the token from the pipeline tail. Returns the token + the
    /// wire round-trip time (zero for single-stage).
    ///
    /// `mask` is the structured-output matcher, passed only when this output's
    /// token is the next generated one (see [`pick_next_token`]). On a
    /// multi-stage pipeline its mask words ride the step to the tail, which
    /// picks the token and acknowledges the mask.
    fn resolve_next_token(
        &mut self,
        out: &[f32],
        shape: &[usize],
        single_stage: bool,
        position: i64,
        prefill: bool,
        mask: Option<&mut GrammarMask>,
    ) -> EngineResult<(i32, std::time::Duration)> {
        if single_stage {
            match pick_tagged(out, shape, mask) {
                Ok(token) => Ok((token, std::time::Duration::ZERO)),
                // A best-effort grammar that fails here is dropped: the plain
                // argmax.
                Err((e, Some(_))) if self.drop_failed_grammar(&e) => {
                    Ok((argmax_logits(out, shape)?, std::time::Duration::ZERO))
                }
                Err((e, kind)) => {
                    self.grammar_failure = kind;
                    Err(e)
                }
            }
        } else if let Some(mask) = mask {
            let s3 = to_shape3(shape);
            let ts = std::time::Instant::now();
            let width = self
                .grammar_factory
                .mask_width()
                .map_err(EngineError::Backend)?;
            let words = match mask_words(mask, width) {
                Ok(words) => words,
                // A best-effort grammar that fails here is dropped: this step
                // and every later one go unmasked.
                Err(e) if width > 0 && self.drop_failed_grammar(&e) => {
                    return self.resolve_next_token(out, shape, false, position, prefill, None);
                }
                Err(e) => {
                    // A zero width is a broken factory, not a schema dead end.
                    self.grammar_failure = (width > 0).then_some(GrammarFailure::DeadEnd);
                    return Err(e);
                }
            };
            let seq = self.active.as_ref().map(|a| a.kv_seq).ok_or_else(|| {
                EngineError::Backend("downstream send with no active task".into())
            })?;
            let mut frames = self.step_frames(out, s3, position, seq, Some(words))?;
            let downstream = self
                .downstream
                .clone()
                .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
            let budget = masked_wait_budget(prefill, self.stages_below);
            let owed = &self.control_acks_owed;
            let cache = &mut self.mask_send;
            let proven = self.mask_latch.evidence;
            let reply_owed = &mut self.mask_latch.reply_owed;
            let (wait, late_ack) =
                crate::dist_spec::run_async_pub(&self.runtime_handle, async move {
                    let mut guard = downstream.lock().await;
                    masked_round(
                        &mut guard,
                        &mut frames,
                        budget,
                        owed,
                        cache,
                        reply_owed,
                        proven,
                    )
                    .await
                });
            if late_ack {
                self.mask_latch.clear();
            }
            match head_masked_token(wait, &mut self.mask_latch, std::time::Instant::now()) {
                Ok(token) => Ok((token, ts.elapsed())),
                Err((e, kind)) => {
                    self.grammar_failure = kind;
                    Err(e)
                }
            }
        } else {
            let s3 = to_shape3(shape);
            let seq = self.active.as_ref().map(|a| a.kv_seq).ok_or_else(|| {
                EngineError::Backend("downstream send with no active task".into())
            })?;
            let ts = std::time::Instant::now();
            self.send_hidden_downstream(out, s3, position, seq, None)?;
            let token = self.recv_token_from_downstream(prefill)?;
            Ok((token, ts.elapsed()))
        }
    }

    /// The active task's matcher (held apart for the step) failed: a
    /// best-effort grammar is dropped from the task, and the step discards
    /// the matcher (see [`structured::drop_failed_task_grammar`]).
    fn drop_failed_grammar(&mut self, error: &EngineError) -> bool {
        self.active
            .as_mut()
            .is_some_and(|a| structured::drop_failed_task_grammar(&mut a.task, error))
    }

    /// Decode the delta text for `next_token`, append it to the active task,
    /// check stop conditions, and build the streamed chunk (first stage only).
    fn emit_token(&mut self, next_token: i32) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.active.is_none() {
            return Err(EngineError::Backend(
                "emit_token with no active task".into(),
            ));
        }
        // Structured output: advance the matcher past the picked token (a
        // rejection ends the task); a complete JSON ends it with `stop`.
        let grammar_finished = advance_grammar(&mut self.active, next_token)
            .inspect_err(|_| self.grammar_failure = Some(GrammarFailure::Rejected))?;
        let active = self
            .active
            .as_mut()
            .ok_or_else(|| EngineError::Backend("emit_token with no active task".into()))?;
        active.last_token = next_token;
        active.generated.push(next_token);

        let tok = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| EngineError::Backend("first stage requires tokenizer".into()))?;
        let (delta, diverged) = text_delta(
            tok,
            &active.generated,
            &mut active.last_text,
            &self.tool_markers,
        )
        .map_err(|e| EngineError::Backend(format!("tokenizer decode: {e}")))?;
        if diverged {
            warn!(
                task = %active.task.task_id,
                "decode diverged from the emitted prefix; re-anchoring (delta dropped)"
            );
        }

        let max_tokens = active.task.max_tokens.max(1) as usize;
        let is_eos = self.eos_token_ids.contains(&(next_token as u32));
        let end = step_end(active.generated.len(), max_tokens, is_eos, grammar_finished);
        let is_final = end.is_some();

        let task_id = active.task.task_id.clone();
        let chunk = if is_final {
            final_chunk(
                task_id.clone(),
                next_token as i64,
                delta,
                active.prompt_ids.len(),
                end == Some(FinishReason::Stop),
            )
        } else {
            decode_token_chunk(task_id.clone(), next_token, delta, active)
        };

        if is_final {
            let elapsed = active.started.elapsed();
            let tok_s = active.generated.len() as f64 / elapsed.as_secs_f64();
            let alpha_ms = active.t_alpha_compute.as_millis() as u64;
            let wire_ms = active.t_wire.as_millis() as u64;
            let total_ms = elapsed.as_millis() as u64;
            let other_ms = total_ms.saturating_sub(alpha_ms).saturating_sub(wire_ms);
            info!(
                task = %task_id,
                tokens = active.generated.len(),
                elapsed_s = elapsed.as_secs_f64(),
                tok_s,
                alpha_ms,
                wire_ms,
                other_ms,
                "gemma4 task done"
            );
            // Issue-34: capture this stage's KV under (prompt + generated) for warm-pull. Best-effort
            // + gated. (Multi-stage CAPTURE broadcast added with the control protocol.)
            #[cfg(feature = "kv_coord")]
            {
                // Skip the resume seed: `prompt_ids` already carries those ids.
                let full: Vec<i32> = active
                    .prompt_ids
                    .iter()
                    .map(|&t| t as i32)
                    .chain(
                        active
                            .generated
                            .iter()
                            .skip(active.resume_seed_len)
                            .copied(),
                    )
                    .collect();
                // H.1b R2: this turn's namespace, read off THIS task's own state — never off a
                // plane-asserted value, which describes a pulled entry, not this turn.
                let tenant = active.task.tenant.clone();
                match self.runtime.get_state_blob() {
                    Ok(blob) => {
                        // Multi-stage head: broadcast CAPTURE so every downstream rank snapshots its
                        // slice under this turn's content epoch. Best-effort.
                        if self.downstream.is_some() && !self.spec.is_last_stage {
                            let epoch = crate::kv_coordination::synth_epoch(&full);
                            if let Err(e) = self.send_capture_downstream(epoch, &full, &tenant) {
                                warn!(error = %e, "gemma4: CAPTURE broadcast failed (best-effort)");
                                self.check_downstream_link(&format!("CAPTURE: {e}"));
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
                    Err(e) => tracing::debug!(error = %e, "gemma4 get_state_blob skipped"),
                }
            }
            self.active = None;
        }

        Ok(vec![(task_id, chunk)])
    }

    /// Relay stages: scrub own KV at a new sequence (wire position 0, see
    /// [`Self::relay_scrub`]) and run this stage's slice of the model.
    fn relay(
        &mut self,
        hidden: &[f32],
        shape: [usize; 3],
        position: i64,
    ) -> EngineResult<(Vec<f32>, Vec<usize>)> {
        self.relay_scrub(position)?;
        self.run_relay(hidden, shape, position)
    }

    fn step_last(&mut self) -> EngineResult<()> {
        // The upstream stage carries the absolute start-position; use it
        // directly as the position_ids base and reset own KV when it is 0 (a
        // new sequence). Correct for any prompt length, including 1 token.
        let (hidden_in, position, _) = self.recv_hidden_from_upstream()?;
        match hidden_in {
            HiddenIn::Plain { floats, shape } => {
                let (out, out_shape) = self.relay(&floats, shape, position)?;
                let next = argmax_logits(&out, &out_shape)?;
                self.send_token_to_upstream(next)
            }
            HiddenIn::Masked {
                floats,
                shape,
                words,
            } => {
                let relayed = self.relay(&floats, shape, position);
                let (reply, err) = tail_masked_reply(relayed, &words);
                // A failed relay still answers (an acknowledged NACK), so the
                // head fails this task instead of waiting out its deadline.
                let sent = self.send_masked_reply_upstream(reply, false);
                match err {
                    Some(e) => Err(e),
                    None => sent,
                }
            }
            HiddenIn::BadMask(why) => {
                warn!(%why, "gemma4: can't read a structured-output step; answering NACK");
                self.send_masked_reply_upstream(StageReply::Nack, false)
            }
            HiddenIn::MaskMiss => self.answer_mask_miss(),
            // Nothing runs: the answer goes up at once.
            HiddenIn::Probe => self.send_masked_reply_upstream(StageReply::ProbeOk, false),
            // `recv_hidden_from_upstream` resolves every marker.
            HiddenIn::Repeat { .. } => self.send_masked_reply_upstream(StageReply::Nack, false),
        }
    }

    /// A middle's mask-support probe: forward its own probe (nothing runs)
    /// and pass the answer up (see [`middle_probe_step`]).
    fn relay_probe(&mut self) -> EngineResult<()> {
        let tags: Vec<i64> = self.cross_kv_out.iter().map(|o| o.tag).collect();
        let budget = probe_wait_budget(self.mask_probe_timeout, self.stages_below);
        let owed = &self.control_acks_owed;
        let below = &mut self.below_masks;
        let reply_owed = &mut self.mask_latch.reply_owed;
        let (reply, late_ack) = match self.downstream.clone() {
            Some(downstream) => crate::dist_spec::run_async_pub(&self.runtime_handle, async move {
                let mut guard = downstream.lock().await;
                middle_probe_step(
                    &mut guard,
                    probe_frames(&tags),
                    budget,
                    owed,
                    below,
                    reply_owed,
                )
                .await
            }),
            None => (StageReply::Nack, false),
        };
        self.send_masked_reply_upstream(reply, late_ack)
    }

    /// Head: probe the pipeline for mask support (see [`probe_round`]) and
    /// judge the answer ([`head_probe_verdict`]).
    fn probe_downstream(&mut self) -> Result<(), (EngineError, Option<GrammarFailure>)> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| (EngineError::Backend("no downstream".into()), None))?;
        let tags: Vec<i64> = self.cross_kv_out.iter().map(|o| o.tag).collect();
        let budget = probe_wait_budget(self.mask_probe_timeout, self.stages_below);
        let t0 = std::time::Instant::now();
        let owed = &self.control_acks_owed;
        let reply_owed = &mut self.mask_latch.reply_owed;
        let (wait, late_ack) = crate::dist_spec::run_async_pub(&self.runtime_handle, async move {
            let mut guard = downstream.lock().await;
            probe_round(&mut guard, probe_frames(&tags), budget, owed, reply_owed).await
        });
        if late_ack {
            self.mask_latch.clear();
        }
        let verdict = head_probe_verdict(wait, &mut self.mask_latch, std::time::Instant::now());
        info!(
            ok = verdict.is_ok(),
            took_ms = t0.elapsed().as_millis() as u64,
            "gemma4: mask-support probe answered"
        );
        verdict
    }

    /// Head: skip, without waiting, replies already in the downstream socket;
    /// an acknowledged one (a slow but new tail's late answer) clears the
    /// latch.
    fn drain_late_downstream_replies(&mut self) {
        let Some(downstream) = self.downstream.clone() else {
            return;
        };
        let owed = &self.control_acks_owed;
        let reply_owed = &mut self.mask_latch.reply_owed;
        let drained = crate::dist_spec::run_async_pub(&self.runtime_handle, async move {
            let mut guard = downstream.lock().await;
            drain_late_replies(&mut guard, owed, reply_owed).await
        });
        match drained {
            Ok(true) => self.mask_latch.clear(),
            Ok(false) => {}
            Err(e) => warn!(error = %e, "gemma4: reading late replies from downstream failed"),
        }
    }

    /// Answers a repeat marker this stage has no mask for: the mask-miss
    /// reply, with no layer run and nothing forwarded.
    fn answer_mask_miss(&mut self) -> EngineResult<()> {
        warn!("gemma4: a repeat token mask arrived with no mask to repeat; answering a mask miss");
        self.send_masked_reply_upstream(StageReply::MaskMiss, false)
    }

    fn step_middle(&mut self) -> EngineResult<()> {
        // A relay's own frames continue the head's sequence.
        let (hidden_in, position, seq) = self.recv_hidden_from_upstream()?;
        let (hidden, shape, words) = match hidden_in {
            HiddenIn::Plain { floats, shape } => (floats, shape, None),
            HiddenIn::Masked {
                floats,
                shape,
                words,
            } => (floats, shape, Some(words)),
            HiddenIn::BadMask(why) => {
                warn!(%why, "gemma4: can't read a structured-output step; answering NACK");
                return self.send_masked_reply_upstream(StageReply::Nack, false);
            }
            HiddenIn::MaskMiss => return self.answer_mask_miss(),
            HiddenIn::Probe => return self.relay_probe(),
            // `recv_hidden_from_upstream` resolves every marker.
            HiddenIn::Repeat { .. } => {
                return self.send_masked_reply_upstream(StageReply::Nack, false)
            }
        };
        // Multi-token hidden = prefill: the token reply waits on every
        // remaining stage's whole-prompt compute — widened budget.
        let prefill_reply = shape[1] > 1;
        let Some(words) = words else {
            let (out, out_shape) = self.relay(&hidden, shape, position)?;
            let s3 = to_shape3(&out_shape);
            // Forward the SAME absolute position downstream so every stage aligns.
            self.send_hidden_downstream(&out, s3, position, seq, None)?;
            let token = self.recv_token_from_downstream(prefill_reply)?;
            return self.send_token_to_upstream(token);
        };
        // Masked step: relay the mask with the hidden, and pass the
        // acknowledgement up only when the downstream acknowledged. A failure
        // here still answers upstream (an acknowledged NACK), so the head
        // fails this task instead of waiting out its deadline.
        let prepared = self
            .relay(&hidden, shape, position)
            .and_then(|(out, out_shape)| {
                self.step_frames(&out, to_shape3(&out_shape), position, seq, Some(words))
            });
        let budget = masked_wait_budget(prefill_reply, self.stages_below);
        let owed = &self.control_acks_owed;
        let cache = &mut self.mask_send;
        let below = &mut self.below_masks;
        let reply_owed = &mut self.mask_latch.reply_owed;
        let (reply, err, late_ack) = match self.downstream.clone() {
            Some(downstream) => crate::dist_spec::run_async_pub(&self.runtime_handle, async move {
                let mut guard = downstream.lock().await;
                middle_masked_step(&mut guard, prepared, budget, owed, cache, below, reply_owed)
                    .await
            }),
            None => (
                StageReply::Nack,
                Some(EngineError::Backend("no downstream".into())),
                false,
            ),
        };
        let sent = self.send_masked_reply_upstream(reply, late_ack);
        match err {
            Some(e) => Err(e),
            None => sent,
        }
    }

    /// Issue #76: a relay on injected streams parks with its links still open
    /// (over TCP/UDS the process exit closes them). After a failed step whose
    /// injected downstream is dead, nothing answers the upstream any more, so
    /// the previous stage would wait its whole reply budget. Close each
    /// injected link this stage holds, so that it sees EOF at once. There is no
    /// NACK to send first: every value of a gemma4 token frame is a real token.
    ///
    /// Keyed on the link state, not on the step error: a send timeout or a
    /// malformed reply drops the link, but its error text is not
    /// connection-fatal. The next step then fails with `NotConnected` on the
    /// upstream, which parks the relay. No-op while the downstream is good
    /// (only the upstream died) and on TCP/UDS links.
    fn close_injected_links_if_downstream_is_gone(&self) {
        let (Some(down), Some(up)) = (self.downstream.clone(), self.upstream.clone()) else {
            return;
        };
        let closed = self.block_on(async move {
            let mut closed = 0;
            let mut d = down.lock().await;
            if !d.is_injected() || d.is_connected() {
                return closed;
            }
            if d.holds_stream() {
                d.close().await;
                closed += 1;
            }
            let mut u = up.lock().await;
            if u.is_injected() && u.holds_stream() {
                u.close().await;
                closed += 1;
            }
            closed
        });
        // A repeated step finds nothing left to close and stays quiet.
        if closed > 0 {
            warn!(
                closed,
                "gemma4 relay lost its downstream; closed its injected links so peers see EOF \
                 (re-attach all of them)"
            );
        }
    }
}

impl Engine for Gemma4Engine {
    fn warmup(&mut self) {
        if !(self.spec.is_first_stage) {
            info!("gemma4 warmup skipped on non-first stage");
            return;
        }
        let tok = match self.tokenizer.clone() {
            Some(t) => t,
            None => {
                warn!("gemma4 warmup skipped: no tokenizer");
                return;
            }
        };
        let enc = match tok.encode("Hi", false) {
            Ok(e) => e,
            Err(e) => {
                warn!(error = %e, "gemma4 warmup tokenize failed");
                return;
            }
        };
        let ids: Vec<i64> = enc.get_ids().iter().map(|&u| u as i64).collect();
        // A single token is enough to JIT the OV graph.
        let warm = &ids[..ids.len().min(1)];
        match self.run_first(warm, 0) {
            Ok(_) => {
                let _ = self.runtime.reset_state();
                self.position = 0;
                info!("gemma4 warmup ok");
            }
            Err(e) => warn!(error = %e, "gemma4 warmup failed"),
        }
    }

    fn submit(&mut self, mut task: GenerationTask) -> EngineResult<()> {
        if !self.spec.is_first_stage {
            warn!("gemma4 submit() ignored on non-first stage");
            return Err(EngineError::Backend(
                "non-first stage does not accept tasks directly".into(),
            ));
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
                "gemma4: pending queue at cap; rejecting task"
            );
            return Err(EngineError::QueueFull {
                queued: self.pending.len(),
                cap: crate::dist_spec::MAX_PENDING_TASKS,
            });
        }
        crate::refuse_over_model_window(
            self.tokenizer.as_deref(),
            &task.prompt,
            self.prompt_window,
            0,
        )?;
        let grammar = self
            .grammar_factory
            .admit(self.tokenizer.as_deref(), &mut task)?;
        structured::log_grammar_warnings("gemma4", &task.task_id, grammar.as_ref());
        self.pending.push(PendingTask { task, grammar });
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        // Step-wise engine: drop the queued task and clear the active one so
        // step() stops decoding it. cancel/step never overlap (runner mutex).
        self.pending.retain(|p| &p.task.task_id != task_id);
        if self
            .active
            .as_ref()
            .is_some_and(|a| &a.task.task_id == task_id)
        {
            // Dropping the handle is enough: every admission scrubs before it
            // runs (cold: `scrub_for_new_sequence`, warm: `restore_blob_clean`)
            // and sets `position`, and relays scrub at wire position 0. Resetting
            // here would only duplicate that work under the engine lock.
            self.active = None;
        }
    }

    fn reattach_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        // Validate before touching anything: PeerRejected here means the engine
        // is untouched and the runner will not fence. gemma4 relays reset at wire
        // position 0, so a stateful stage may keep a healthy downstream — no
        // downstream:None rejection (that rule is ov-runtime-only). Pipeline-only,
        // so the stage LinkShape has ep_driver=false, ep_workers=0 and any EP link
        // is rejected here too.
        cascadia_engine::check_reattach_streams(
            cascadia_engine::LinkShape::pipeline(
                self.upstream.is_some(),
                self.downstream.is_some(),
            ),
            &links,
        )?;
        self.block_on(crate::runtime::check_kept_downstream_live(
            self.downstream.clone(),
            links.downstream.is_none(),
        ))?;
        let cascadia_engine::StreamLinks {
            upstream,
            downstream,
            ..
        } = links;
        // Resolve every target before swapping anything: validation guarantees
        // the handles, but if that ever broke, the error must be PeerRejected
        // (nothing swapped, engine untouched), not Backend, which fences.
        let missing = |side: &str| {
            EngineError::PeerRejected(format!(
                "gemma4 reattach_streams: validated {side} has no handle on this stage"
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
        if let Some((server, s)) = up {
            self.block_on(cascadia_transport::attach_server(&server, s));
            // A new connection: the fresh upstream's next repeat marker can't
            // stand for a mask the old one sent, and a late ack owed to the
            // old upstream means nothing to the fresh one.
            self.mask_recv.clear();
            self.owed_late_ack = OwedLateAck::Nothing;
        }
        if let Some((client, s)) = down {
            self.block_on(cascadia_transport::attach_client(&client, s));
            // What the link learned about masks (evidence, latch, owed reply,
            // a middle's evidence from below, last mask sent) is the old
            // peer's: the fresh one may be an older or an upgraded build, and
            // owes no reply or control ack of the old stream.
            self.mask_latch = MaskLatch::default();
            self.below_masks = false;
            self.mask_send.clear();
            self.control_acks_owed
                .store(0, std::sync::atomic::Ordering::SeqCst);
        }
        // Clean between-requests state. A failure here is post-swap, so it is
        // Backend (never PeerRejected): the runner fences until a later re-attach.
        self.reset_session_state().map_err(|e| {
            EngineError::Backend(format!("gemma4 reattach reset_state failed: {e}"))
        })?;
        Ok(())
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        self.grammar_failure = None;
        let result: EngineResult<Vec<(TaskId, Chunk)>> = if self.spec.is_first_stage {
            self.step_first()
        } else if self.spec.is_last_stage {
            self.step_last().map(|_| Vec::new())
        } else {
            let res = self.step_middle();
            if res.is_err() {
                self.close_injected_links_if_downstream_is_gone();
            }
            res.map(|_| Vec::new())
        };
        if result.is_err() && !self.spec.is_first_stage {
            // A failed relay step may have half-applied a frame; the next task
            // starts from row 0 anyway, so drop the memory now.
            self.external_kv.clear();
        }
        // Keep main's rate-limited WARN (a persistently-failing step() must
        // not flood logs), but surface the Err to the caller — step_first
        // already cleared active + reset_state, so callers can now tell
        // "engine failed" from "still prefilling" (both were empty vecs).
        match &result {
            Ok(v) => {
                // First-stage idle steps return Ok(empty) even mid-failure
                // (a failed step_first clears `active`; the next poll
                // no-ops), so only a step that did real work closes a
                // streak. Relay-stage Ok is always a completed relay round.
                if !v.is_empty() || !self.spec.is_first_stage {
                    if let Some(suppressed) = self.step_warn.on_success() {
                        info!(suppressed, "gemma4 step recovered");
                    }
                }
            }
            Err(e) => report_step_error(
                &mut self.step_warn,
                &mut self.grammar_warn,
                self.grammar_failure.take(),
                e,
                std::time::Instant::now(),
            ),
        }
        result
    }

    fn failure(&self) -> cascadia_engine::EngineFailure {
        self.failure.clone()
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
}

// -------- Issue-34 §8 multi-stage CAPTURE/RESTORE over gemma4's frameless transport --------
// Same I8-control-tensor scheme as ov-runtime (real frames are F16/I64/F32, never I8 ⇒ collision
// -free). Stateful shards only; `kv_coord`-gated. gemma4's recv reads pos+hidden+cross-KV, so the
// demux peeks the FIRST frame's dtype before the multi-frame read.
#[cfg(feature = "kv_coord")]
const G_OPCODE_CAPTURE: u8 = 1;
#[cfg(feature = "kv_coord")]
const G_OPCODE_CAPTURE_ACK: u8 = 2;
#[cfg(feature = "kv_coord")]
const G_OPCODE_RESTORE: u8 = 3;
#[cfg(feature = "kv_coord")]
const G_OPCODE_RESTORE_ACK: u8 = 4;
#[cfg(feature = "kv_coord")]
const G_OPCODE_ABORT: u8 = 5;
#[cfg(feature = "kv_coord")]
const G_OPCODE_ABORT_ACK: u8 = 6;
/// H.1b (R2): CAPTURE whose body also carries the turn's TENANT (`capture_body_bytes_v2`). Separate
/// opcode, not a wider v1 body — the v1 codec enforces an exact length and hard-errors mid-chain on
/// a mismatch. Emitted only for a non-empty tenant, so a chain that names none stays on v1.
/// A reply too short to be a token is a control ack that arrived after its exchange gave up. This
/// frame's real reply is still coming and would answer the next one, so the connection goes too.
async fn token_from_reply(
    g: &mut cascadia_transport::ActivationClient,
    data: &[u8],
) -> Result<i32, cascadia_transport::TransportError> {
    let Some(token) = data.first_chunk::<4>() else {
        g.close().await;
        return Err(cascadia_transport::TransportError::Io(std::io::Error::new(
            std::io::ErrorKind::ConnectionAborted,
            format!(
                "downstream reply of {} byte(s) is too short for a token; closed the link so \
                 its real reply cannot answer the next request",
                data.len()
            ),
        )));
    };
    Ok(i32::from_le_bytes(*token))
}

/// Ceiling on the widened prefill-reply wait (transport budget = recv_timeout × 10, which is
/// operator-frame-knob-coupled, not compute-coupled). Measured legit worst: 51 s. See the call site.
const G_PREFILL_REPLY_CEILING: std::time::Duration = std::time::Duration::from_secs(300);

/// The prefill reply wait, ceilinged. One definition for the call site and its test — a test that
/// re-implements the pattern inline pins nothing (deleting the call-site ceiling would leave it
/// green; this file has shipped that mistake before).
async fn recv_prefill_reply_ceilinged(
    g: &mut cascadia_transport::ActivationClient,
) -> Result<
    (
        cascadia_transport::Tensor,
        cascadia_transport::TransferStats,
    ),
    cascadia_transport::TransportError,
> {
    match tokio::time::timeout(G_PREFILL_REPLY_CEILING, g.recv_reply_prefill()).await {
        Ok(r) => r,
        Err(_) => {
            // Replies carry no sequence number: left open, the late one answers the next request.
            g.close().await;
            Err(cascadia_transport::TransportError::Io(std::io::Error::new(
                std::io::ErrorKind::ConnectionAborted,
                format!(
                    "no reply within the {}s prefill reply ceiling; closed the link so a late \
                     reply cannot answer the next request",
                    G_PREFILL_REPLY_CEILING.as_secs()
                ),
            )))
        }
    }
}

/// A token-reply recv error as `step_first` and `step_middle` get it. A link that this side closed
/// (kind `ConnectionAborted`) stays a typed `Io` error, so `is_connection_fatal` reads its kind and a
/// relay rank exits for a rebuild. Other errors keep their `Backend` text.
fn downstream_recv_error(e: cascadia_transport::TransportError) -> EngineError {
    match e {
        cascadia_transport::TransportError::Io(io)
            if io.kind() == std::io::ErrorKind::ConnectionAborted =>
        {
            EngineError::Io(io)
        }
        e => EngineError::Backend(e.to_string()),
    }
}

/// A CAPTURE/RESTORE/ABORT ack: I8 (no reply frame is) with an ack opcode.
#[cfg(feature = "kv_coord")]
fn is_control_ack(t: &WireTensor) -> bool {
    t.dtype == WireDType::I8
        && matches!(
            t.data.first(),
            Some(&(G_OPCODE_CAPTURE_ACK | G_OPCODE_RESTORE_ACK | G_OPCODE_ABORT_ACK))
        )
}

/// Without `kv_coord` the head sends no control frames, so no ack is ever owed.
#[cfg(not(feature = "kv_coord"))]
fn is_control_ack(_: &WireTensor) -> bool {
    false
}

/// The head dials its downstream once, at connect, and nothing dials it again. So a failed
/// exchange that closed the link fails the engine with its cause: the server exits, and its
/// supervisor restarts the rank. Without this, every later request fails with `NotConnected`
/// while the process stays up. The first reason is kept.
///
/// An injected downstream (#76) is the exception: the embedder replaces it with
/// `Runner::reattach`, which resets the head, so a closed one only fails requests
/// (`NotConnected`) until then and never fails the engine for good.
fn fail_if_downstream_closed(
    failure: &cascadia_engine::EngineFailure,
    link: &ActivationClient,
    cause: &dyn std::fmt::Display,
) {
    if link.is_connected() || link.is_injected() || failure.reason().is_some() {
        return;
    }
    let why = format!("gemma4 head lost its downstream link: {cause}");
    error!(reason = %why, "gemma4: engine failed; every later task is refused until a restart");
    failure.set(why);
}

/// The refusal every task gets once the head has failed: at once, as a `backend error`.
fn head_failed_refusal(
    failure: &cascadia_engine::EngineFailure,
    task_id: &TaskId,
) -> Option<Vec<(TaskId, Chunk)>> {
    let why = failure.reason()?;
    warn!(task = %task_id, reason = %why, "gemma4: refusing task (engine failed)");
    let reason = EngineError::Backend(format!("{why}; restart the server")).to_string();
    Some(vec![(
        task_id.clone(),
        Chunk::error(task_id.clone(), reason),
    )])
}

#[cfg(feature = "kv_coord")]
/// Bound on a downstream CAPTURE/RESTORE/ABORT ack; mirrors ov-runtime's RESTORE_ACK_TIMEOUT.
/// Every driver-side control exchange is bounded (qwen36 does the same via `reply_bounded`):
/// a dead peer must error the exchange, not wedge the engine step forever.
const G_CONTROL_ACK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(15);

/// Bounded control-ack recv shared by the CAPTURE/RESTORE/ABORT exchanges. A
/// peer that dies without acking must surface as an error here — the caller
/// holds the downstream lock, so an unbounded wait wedges the engine step (and
/// with it the whole rank) forever.
///
/// Two-lane I32 `[1,1,2]` replies are late answers to an earlier
/// structured-output step (they carry no sequence number): skipped, so they
/// are never taken for the ack, which would shift every later reply by one.
/// The bool says one of them was acknowledged. One bound covers the whole read.
#[cfg(feature = "kv_coord")]
async fn recv_control_ack_bounded(
    g: &mut cascadia_transport::ActivationClient,
    owed: &std::sync::atomic::AtomicU32,
) -> Result<(WireTensor, bool), cascadia_transport::TransportError> {
    // Left open on purpose, unlike a token reply: capture is best-effort, and a peer that never
    // acks must not cost the connection. The ack is counted as owed, and the next reply read
    // skips it when it arrives late (`wait_plain_reply`). A two-lane reply to an earlier masked
    // step queued ahead of the ack is skipped inside the same bound.
    tokio::time::timeout(G_CONTROL_ACK_TIMEOUT, async {
        let mut late_ack = false;
        loop {
            let (t, _) = g.recv().await?;
            if t.dtype == WireDType::I32 && t.shape == [1, 1, 2] {
                let reply = decode_stage_reply(&t);
                debug!(
                    ?reply,
                    "discarding a late reply to an earlier structured-output step"
                );
                // A late mask miss proves nothing about the chain.
                late_ack |= matches!(
                    reply,
                    Ok(StageReply::Token(_) | StageReply::Nack | StageReply::ProbeOk)
                );
                continue;
            }
            return Ok((t, late_ack));
        }
    })
    .await
    .map_err(|_| {
        owed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        cascadia_transport::TransportError::SocketClosed
    })?
}

/// One CAPTURE/RESTORE/ABORT exchange with downstream: send `frame`, read its
/// ack (see [`recv_control_ack_bounded`]); the bool says a late acknowledged
/// structured-output reply was discarded on the way.
#[cfg(feature = "kv_coord")]
async fn control_exchange(
    g: &mut cascadia_transport::ActivationClient,
    frame: &WireTensor,
    owed: &std::sync::atomic::AtomicU32,
) -> Result<(WireTensor, bool), cascadia_transport::TransportError> {
    g.send(frame).await?;
    recv_control_ack_bounded(g, owed).await
}

/// An I8 control frame: opcode then payload.
#[cfg(feature = "kv_coord")]
fn control_frame(opcode: u8, payload: &[u8]) -> WireTensor {
    let mut data = vec![opcode];
    data.extend_from_slice(payload);
    WireTensor::new(WireDType::I8, [1, 1, data.len() as u32], data)
}
const G_OPCODE_CAPTURE_V2: u8 = 7;

#[cfg(feature = "kv_coord")]
impl Gemma4Engine {
    /// A non-empty `tenant` upgrades the frame to `G_OPCODE_CAPTURE_V2` so the downstream rank —
    /// which never sees the `GenerationTask` — can tag its own capture with the same namespace.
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
        let t = if tenant.is_empty() {
            control_frame(
                G_OPCODE_CAPTURE,
                &crate::kv_coordination::capture_body_bytes(epoch, tokens),
            )
        } else {
            control_frame(
                G_OPCODE_CAPTURE_V2,
                &crate::kv_coordination::capture_body_bytes_v2(epoch, tokens, tenant),
            )
        };
        // Bounded, for the same reason ov-runtime bounds its CAPTURE ack: a peer on an
        // older build that meets G_OPCODE_CAPTURE_V2 errors WITHOUT acking, and an
        // unbounded wait here wedges this rank while it holds the downstream lock.
        let ack = self.control_exchange_downstream(downstream, t)?;
        if ack.dtype == WireDType::I8 && ack.data.first() == Some(&G_OPCODE_CAPTURE_ACK) {
            Ok(())
        } else {
            Err(EngineError::Backend("gemma4: bad CAPTURE ack".into()))
        }
    }

    fn send_restore_downstream(&mut self, epoch: u64) -> EngineResult<bool> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        let t = control_frame(G_OPCODE_RESTORE, &epoch.to_le_bytes());
        // Bounded like CAPTURE above: an unbounded wait on a dead peer
        // wedges this rank while it holds the downstream lock.
        let ack = self.control_exchange_downstream(downstream, t)?;
        if ack.dtype == WireDType::I8 && ack.data.first() == Some(&G_OPCODE_RESTORE_ACK) {
            Ok(ack.data.get(1) == Some(&1))
        } else {
            Err(EngineError::Backend("gemma4: bad RESTORE ack".into()))
        }
    }

    fn send_abort_downstream(&mut self) -> EngineResult<()> {
        let downstream = self
            .downstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no downstream".into()))?;
        // Bounded like CAPTURE above: an unbounded wait on a dead peer
        // wedges this rank while it holds the downstream lock.
        // The chain resets: the next masked step goes full.
        self.mask_send.clear();
        self.control_exchange_downstream(downstream, control_frame(G_OPCODE_ABORT, &[]))
            .map(|_| ())
    }

    /// [`control_exchange`] on the downstream link; a late acknowledged
    /// structured-output reply it skipped clears the latch.
    fn control_exchange_downstream(
        &mut self,
        downstream: Arc<tokio::sync::Mutex<ActivationClient>>,
        frame: WireTensor,
    ) -> EngineResult<WireTensor> {
        let owed = &self.control_acks_owed;
        let (ack, late_ack) = self
            .block_on(async move {
                let mut g = downstream.lock().await;
                control_exchange(&mut g, &frame, owed).await
            })
            .map_err(|e| EngineError::Backend(e.to_string()))?;
        self.mask_latch.on_control_ack(late_ack);
        if late_ack {
            self.owed_late_ack.on_ack_from_below();
        }
        Ok(ack)
    }

    fn send_control_ack_upstream(&mut self, ack_opcode: u8, payload: &[u8]) -> EngineResult<()> {
        let upstream = self
            .upstream
            .clone()
            .ok_or_else(|| EngineError::Backend("no upstream".into()))?;
        let frames =
            upstream_plain_frames(&mut self.owed_late_ack, control_frame(ack_opcode, payload));
        self.block_on(async move {
            let mut g = upstream.lock().await;
            for f in &frames {
                g.send(f).await?;
            }
            Ok::<_, cascadia_transport::TransportError>(())
        })
        .map_err(|e| EngineError::Backend(e.to_string()))?;
        Ok(())
    }

    /// Handle an inbound I8 control tensor on a worker (called transparently inside the recv loop).
    fn handle_inbound_control(&mut self, t: &WireTensor) -> EngineResult<()> {
        match t.data.first().copied() {
            // V2 additionally carries the turn's tenant, which tags the stash and rides the chain on.
            Some(op @ (G_OPCODE_CAPTURE | G_OPCODE_CAPTURE_V2)) => {
                let (epoch, tokens, tenant) = if op == G_OPCODE_CAPTURE_V2 {
                    crate::kv_coordination::parse_capture_body_v2(&t.data[1..])
                        .ok_or_else(|| EngineError::Backend("gemma4: bad CAPTURE_V2 body".into()))?
                } else {
                    let (e, tk) = crate::kv_coordination::parse_capture_body(&t.data[1..])
                        .ok_or_else(|| EngineError::Backend("gemma4: bad CAPTURE body".into()))?;
                    (e, tk, crate::kv_coordination::LOCAL_NS.to_string())
                };
                // CAPTURE follows a task's last token, the one task-end signal a
                // relay stage gets; the next task starts its shared KV from row 0.
                self.external_kv.clear();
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
                        warn!(error = %e, "gemma4: CAPTURE chain downstream failed (best-effort)");
                    }
                }
                self.send_control_ack_upstream(G_OPCODE_CAPTURE_ACK, &[])
            }
            Some(G_OPCODE_RESTORE) => {
                let epoch = t
                    .data
                    .get(1..9)
                    .and_then(|b| b.try_into().ok())
                    .map(u64::from_le_bytes)
                    .ok_or_else(|| EngineError::Backend("gemma4: bad RESTORE body".into()))?;
                // No warm flag needed: gemma4 workers reset on the carried frame position, so the
                // head's warm prefill (position = warm_len > 0) skips reset, and a cold turn
                // (position 0) resets everyone — restored or not.
                self.external_kv.clear();
                let local_ok = if !self.has_own_kv() {
                    // KV-sharing tail: this stage holds no own KV (all shared upstream), so there is
                    // nothing to restore — a trivial success (never abort the chain on this rank).
                    true
                } else {
                    match self.kv.take_capture(epoch) {
                        Some((_, blob)) => self.restore_blob_clean(&blob),
                        None => false,
                    }
                };
                let down_ok = if self.spec.is_last_stage {
                    true
                } else {
                    self.send_restore_downstream(epoch).unwrap_or(false)
                };
                self.send_control_ack_upstream(
                    G_OPCODE_RESTORE_ACK,
                    &[u8::from(local_ok && down_ok)],
                )
            }
            Some(G_OPCODE_ABORT) => {
                let _ = self.runtime.reset_state();
                self.position = 0;
                self.external_kv.clear();
                if !self.spec.is_last_stage {
                    let _ = self.send_abort_downstream();
                }
                self.send_control_ack_upstream(G_OPCODE_ABORT_ACK, &[])
            }
            other => Err(EngineError::Backend(format!(
                "gemma4: unknown control opcode {other:?}"
            ))),
        }
    }
}

#[cfg(feature = "kv_coord")]
impl Gemma4Engine {
    /// Stable model+stage fingerprint — a stage only matches the identical stage on a peer chain.
    fn kv_model_fingerprint(&self) -> u64 {
        let s = &self.spec;
        let mut buf = s.model_id.clone().into_bytes();
        buf.extend_from_slice(&s.layer_start.to_le_bytes());
        buf.extend_from_slice(&s.layer_end.to_le_bytes());
        buf.extend_from_slice(&s.total_layers.to_le_bytes());
        crate::kv_coordination::fnv1a64(&buf)
    }
    /// Whether this stage bears any OWN KV: true iff its layer range starts before the own-KV
    /// layers `[0, total_layers - num_kv_shared_layers)`. Dense stages are always true (shared = 0);
    /// gemma4's KV-sharing tail (all own-KV upstream in stage_0) is false.
    /// `set_state_blob` onto a CLEAN request. gemma4's `reset_state` leaves residue (shim.cpp), so a
    /// bare set over the prior turn's live state corrupts the warm continuation AND leaks into the next
    /// cold turn. The head path established this as load-bearing, but the worker RESTORE handler and the
    /// plane `apply_warm_resume` were doing a bare set — so any non-head rank that bears own KV restored
    /// over dirty state. Returns false (⇒ that rank votes cold) if the rebuild fails, instead of
    /// proceeding into exactly the corruption the rebuild exists to prevent.
    #[cfg(feature = "kv_coord")]
    fn restore_blob_clean(&mut self, blob: &[u8]) -> bool {
        if let Err(e) = self.runtime.recreate_request() {
            warn!(error = %e, "gemma4: recreate_request before restore failed; cold reprefill");
            self.state_restored = true;
            return false;
        }
        self.state_restored = true;
        self.runtime.set_state_blob(blob).is_ok()
    }

    fn has_own_kv(&self) -> bool {
        self.spec.layer_start
            < self
                .spec
                .total_layers
                .saturating_sub(self.num_kv_shared_layers)
    }
}

#[cfg(feature = "kv_coord")]
impl cascadia_engine::KvCoordination for Gemma4Engine {
    fn model_fingerprint(&self) -> u64 {
        self.kv_model_fingerprint()
    }
    fn layout_version(&self) -> u16 {
        cascadia_kv_wire::OPAQUE_KV_LAYOUT
    }
    fn engine_rev(&self) -> u64 {
        crate::kv_coordination::KV_ENGINE_REV
    }
    fn tokenize(&self, text: &str) -> Option<Vec<i32>> {
        let enc = self.tokenizer.as_ref()?.encode(text, false).ok()?;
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
        let fp = self.kv_model_fingerprint();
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

    fn apply_warm_resume(&mut self, epoch: u64) -> bool {
        // Plane path (§0(B), multi-rank downstream): the pull staged this rank's slice under `epoch`;
        // set_state it now. Mirrors the RESTORE handler's local apply. step_first's take_warm then
        // re-warms + sets position (idempotent double-set; gemma4 keeps no warm flag). Not on the
        // total=1 path (the head warms its own rank-0 slice via take_warm).
        match self.kv.take_capture(epoch) {
            Some((_, blob)) => self.restore_blob_clean(&blob),
            None => false,
        }
    }

    fn abort_warm_resume(&mut self, epoch: u64) {
        // Drop a STAGED slice first so a later commit cannot resurrect it.
        let _ = self.kv.take_capture(epoch);
        // Verdict rejected after this rank applied — rebuild the request to drop the restored state.
        // gemma4 keeps no warm flag, so the rebuild alone returns it to cold. Only a FAILED rebuild
        // leaves `state_restored` set, upgrading the next new sequence's clear to a rebuild (this
        // model's reset_state leaves residue); a successful one is not repeated there.
        if let Err(e) =
            crate::runtime::scrub_restore_now(&mut self.runtime, &mut self.state_restored)
        {
            warn!(error = %e, "gemma4: recreate_request on warm-resume abort failed");
        }
    }

    fn kv_bearing_ranks(&self, total_ranks: usize) -> usize {
        // A stage bears own KV iff its layer range starts before the own-KV layers [0, own).
        // Layers split ceil(total/num_stages) per stage (matches export_gemma4.py).
        let own = self
            .spec
            .total_layers
            .saturating_sub(self.num_kv_shared_layers);
        if own == 0 || self.num_stages == 0 {
            return total_ranks;
        }
        let per_stage = self.spec.total_layers.div_ceil(self.num_stages);
        if per_stage == 0 {
            return total_ranks;
        }
        let n = (0..self.num_stages)
            .filter(|k| (k * per_stage) < own)
            .count();
        n.max(1).min(total_ranks)
    }
}

// -------- Builder --------

#[derive(Default)]
pub struct Gemma4Builder {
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
    spec: Option<ShardSpec>,
    /// KV-sharing layer count from pipeline_config.json, stashed in load() for build(). See
    /// [`Gemma4Engine::num_kv_shared_layers`].
    num_kv_shared_layers: u32,
    /// Hidden-frame size from load(), for build()'s prompt bound.
    frame_bytes_per_token: usize,
    /// Model context window, read in load() for the shared-KV cap.
    max_ctx: usize,
    /// `(kvh, hd)` per `external_src_ids` entry, read in load().
    external_kv_dims: Vec<(usize, usize)>,
    tokenizer: Option<Arc<Tokenizer>>,
    eos_token_ids: Vec<u32>,
    upstream: Option<Arc<tokio::sync::Mutex<ActivationServer>>>,
    downstream: Option<Arc<tokio::sync::Mutex<ActivationClient>>>,
    listen_host: String,
    listen_port: Option<u16>,
    /// Global source-layer id for each `cross_kv.{i}` this stage produces, in
    /// port-index order (= layer_start + cross_stage_sources_local[i]). Used in
    /// build() to tag each cross_kv frame by source. Populated in load().
    cross_src_ids: Vec<i64>,
    /// Global source-layer id for each `external_kv.{i}` this stage consumes, in
    /// port-index order (= external_shared_sources[i].src_global_layer).
    external_src_ids: Vec<i64>,
}

impl Gemma4Builder {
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
impl Builder for Gemma4Builder {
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

    /// Issue #76: wire up with already-connected streams instead of
    /// dialing/listening. Role is read from `rank`/`total` exactly as `connect`
    /// reads presence from `peers`: upstream iff not rank 0, downstream iff not
    /// the last rank. Pipeline-only, so the stage `LinkShape` has
    /// `ep_driver=false`, `ep_workers=0` and any EP link is rejected by the
    /// exact-match `check_connect_streams`. gemma4 does no connect-time handshake
    /// (relays re-sync at wire position 0), so wrapping and storing the handles is
    /// all that is needed. `configure_listen` is ignored on this path.
    async fn connect_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        cascadia_engine::check_connect_streams(
            cascadia_engine::LinkShape::pipeline(self.rank > 0, self.rank + 1 < self.total),
            &links,
        )?;
        let cascadia_engine::StreamLinks {
            upstream,
            downstream,
            ..
        } = links;
        if let Some(up) = upstream {
            self.upstream = Some(Arc::new(tokio::sync::Mutex::new(
                ActivationServer::from_stream(up),
            )));
        }
        if let Some(down) = downstream {
            self.downstream = Some(Arc::new(tokio::sync::Mutex::new(
                ActivationClient::from_stream(down),
            )));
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

        // A pre-v1.1 tree still loads (the gap only shows past the window), but
        // it has to reach the operator: on a multi-node deployment nobody reads
        // each node's stderr, so the same warning also rides the load stream.
        if sliding_layers_unwindowed(&stage_cfg) {
            warn!(
                stage_dir = %stage_dir.display(),
                export_version = stage_cfg.export_version.as_deref().unwrap_or("?"),
                "gemma4: sliding_attention layers carry no sliding_window (pre-v1.1 export): \
                 prompts longer than the model's window will degrade; re-export with \
                 `cascadia shard` to get gemma4_cached_v1.1"
            );
            events.push(LoadProgress::message(format!(
                "warning: {} has sliding_attention layers with no sliding_window (pre-v1.1 \
                 export); prompts longer than the model's window will degrade — re-export with \
                 `cascadia shard`",
                stage_dir.display()
            )));
        }

        // The gemma4 engine only runs stateful shards (own KV is OV internal
        // state); there is no stateless/static-KV (NPU) path. Reject clearly.
        if !stage_cfg.stateful {
            return Err(EngineError::ShardRejected(format!(
                "stage_{} is a stateless (static-KV/NPU) shard; the gemma4 engine requires \
                 stateful shards. Re-export without the static/NPU target.",
                self.rank
            )));
        }

        // Cross-stage shared-KV source ids (Gemma 4 E2B/E4B KV-sharing).
        // Producer: cross_kv.{i} ← layer_start + cross_stage_sources_local[i].
        // Consumer: external_kv.{i} ← external_shared_sources[i].src_global_layer.
        // build() tags each wire frame by these so pairing is by source identity,
        // never by port position.
        self.cross_src_ids = stage_cfg
            .cross_stage_sources_local
            .iter()
            .map(|s| (stage_cfg.layer_start + s) as i64)
            .collect();
        self.external_src_ids = stage_cfg
            .external_shared_sources
            .iter()
            .map(|e| e.src_global_layer as i64)
            .collect();

        // Load-time adjacency guard: every cross-stage source this stage
        // consumes must be PRODUCED by the immediately-upstream stage (the only
        // peer that sends us cross-KV frames). Non-adjacent sharing (a source >1
        // hop upstream) is not supported — pass-through forwarding is a separate
        // follow-up. Validate against the sibling config when present locally
        // (single-host multi-process); for distributed deploys the per-frame tag
        // match in feed_external_kv is the immediate, deterministic backstop.
        if self.rank > 0 && !self.external_src_ids.is_empty() {
            let up_dir = self.pipeline_dir.join(format!("stage_{}", self.rank - 1));
            if let Ok(up) = read_stage_config(&up_dir) {
                let produced: std::collections::HashSet<i64> = up
                    .cross_stage_sources_local
                    .iter()
                    .map(|s| (up.layer_start + s) as i64)
                    .collect();
                if let Some(missing) = self.external_src_ids.iter().find(|s| !produced.contains(s))
                {
                    return Err(EngineError::ShardRejected(format!(
                        "stage_{} consumes cross-stage KV from source layer {missing}, but the \
                         immediate upstream stage_{} does not produce it (it produces {:?}). \
                         Non-adjacent KV sharing across more than one pipeline hop is not \
                         supported — re-export with KV source/consumer on adjacent stages, or \
                         use fewer stages.",
                        self.rank,
                        self.rank - 1,
                        produced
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
        self.spec = Some(spec);
        self.num_kv_shared_layers = pipeline_cfg.num_kv_shared_layers;
        self.frame_bytes_per_token =
            hidden_frame_bytes_per_token(&pipeline_cfg, stage_cfg.layer_end);
        let text_cfg = read_text_config(&self.pipeline_dir);
        self.external_kv_dims = external_kv_dims(&stage_cfg, text_cfg.as_ref())?;
        self.max_ctx = read_max_ctx(&self.pipeline_dir).unwrap_or_else(|| {
            warn!(
                fallback = SHARED_KV_MAX_CTX_FALLBACK,
                "gemma4: config.json states no max_position_embeddings; capping shared KV at the \
                 fallback"
            );
            SHARED_KV_MAX_CTX_FALLBACK
        });

        events.push(LoadProgress::message(format!(
            "compiling stage {} on {}",
            self.rank, self.device
        )));
        let plugin = self.plugin();
        let xml_path = stage_dir.join("openvino_model.xml");
        let runtime =
            OvRuntime::compile(xml_path.to_str().unwrap_or_default(), &self.device, &plugin)
                .map_err(map_ov_err)?;
        self.runtime = Some(runtime);

        events.push(LoadProgress::message("loading tokenizer".to_string()));

        // Gemma 4 bakes RoPE into the IR (computed internally from
        // position_ids), so unlike the v3 path there is no host-side rotary to
        // load here — only the tokenizer dir, used for the tokenizer + EOS ids.
        let tokenizer_dir = self.pipeline_dir.join("tokenizer");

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
        let runtime = self.runtime.ok_or(EngineError::NotLoaded)?;
        let spec = self.spec.ok_or(EngineError::NotLoaded)?;
        let kv_deltas = kv_state_is_f32(self.kv_cache_precision.as_deref(), &self.ov_properties);

        // Resolve canonical port names via the alias list. v5 IRs export
        // input ports under conventional names ("input_ids", "attention_mask",
        // ...) but the IR's "primary" name is sometimes an internal node id;
        // the alias list is what carries the canonical name.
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

        // Cross-stage shared-KV ports (Gemma 4 E2B/E4B KV-sharing).
        // `cross_kv.{i}.{key|value}` are OUTPUTS this stage produces; the global
        // source-layer id is cross_src_ids[i] (set in load()). `external_kv.{i}`
        // are INPUTS it consumes, source id external_src_ids[i]. Each gets a
        // wire TAG = src*2 + is_value so the consumer matches frames to inputs
        // by source identity, not port position (robust to ordering and >9
        // ports). Empty for single-stage / dense shards (no such ports).
        let output_names = runtime.output_names().map_err(map_ov_err)?;
        let mut cross_kv_out = Vec::new();
        for (oidx, name) in output_names.iter().enumerate() {
            if let Some((ci, is_value)) = parse_kv_port(name, "cross_kv.") {
                let src = *self.cross_src_ids.get(ci).ok_or_else(|| {
                    EngineError::Backend(format!(
                        "{name}: no source-id metadata (stage_config \
                         cross_stage_sources_local has {} entries)",
                        self.cross_src_ids.len()
                    ))
                })?;
                cross_kv_out.push(CrossKvOut {
                    out_idx: oidx,
                    tag: src * 2 + is_value as i64,
                });
            }
        }
        let input_names = runtime.input_names().map_err(map_ov_err)?;
        let mut external_kv_in = Vec::new();
        for name in &input_names {
            if let Some((ei, is_value)) = parse_kv_port(name, "external_kv.") {
                let src = *self.external_src_ids.get(ei).ok_or_else(|| {
                    EngineError::Backend(format!(
                        "{name}: no source-id metadata (stage_config \
                         external_shared_sources has {} entries)",
                        self.external_src_ids.len()
                    ))
                })?;
                external_kv_in.push(ExternalKvIn {
                    name: name.clone(),
                    tag: src * 2 + is_value as i64,
                });
            }
        }
        let mut external_kv_expected = std::collections::HashMap::new();
        for e in &external_kv_in {
            let dims = self
                .external_src_ids
                .iter()
                .position(|&s| s == e.tag / 2)
                .and_then(|i| self.external_kv_dims.get(i))
                .ok_or_else(|| EngineError::Backend(format!("{}: no expected shape", e.name)))?;
            external_kv_expected.insert(e.tag, *dims);
        }
        if !cross_kv_out.is_empty() || !external_kv_in.is_empty() {
            info!(
                cross_kv_out = cross_kv_out.len(),
                external_kv_in = external_kv_in.len(),
                "gemma4 cross-stage shared KV wired"
            );
        }

        // Structured output is built on the first json task, on the stage
        // that receives tasks.
        let grammar_factory = if spec.is_first_stage {
            structured::LazyGrammarFactory::new("gemma4", self.eos_token_ids.clone())
        } else {
            structured::LazyGrammarFactory::unavailable("this stage has no tokenizer")
        };

        Ok(Box::new(Gemma4Engine {
            spec,
            num_kv_shared_layers: self.num_kv_shared_layers,
            num_stages: self.total,
            runtime,
            prompt_window: {
                let window = crate::pipeline_model_window(&self.pipeline_dir);
                if self.downstream.is_some() {
                    hidden_frame_prompt_window(window, self.frame_bytes_per_token, prefill_chunk())
                } else {
                    window
                }
            },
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
            state_restored: false,
            canonical_inputs,
            pending: Vec::new(),
            active: None,
            cross_kv_out,
            external_kv_in,
            external_kv: SharedKvBuf::new(self.max_ctx, external_kv_expected),
            cross_kv_tx: CrossKvSender::new(kv_deltas),
            step_warn: StepWarnLimiter::default(),
            control_acks_owed: Default::default(),
            failure: Default::default(),
            grammar_warn: StepWarnLimiter::default(),
            grammar_failure: None,
            mask_latch: MaskLatch::default(),
            mask_send: MaskSendCache::default(),
            mask_recv: MaskRecvCache::default(),
            owed_late_ack: OwedLateAck::default(),
            below_masks: false,
            mask_probe_timeout: MASK_PROBE_TIMEOUT,
            stages_below: self.total.saturating_sub(self.rank + 1),
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: std::sync::Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Streaming a Gemma 4 call token by token hands the client the markers,
    /// and the anchor it diffs against is decoded the same way.
    #[test]
    fn text_delta_streams_the_tool_call_markers() {
        use crate::decode_keep::{tests as dk, tool_marker_ids};
        let tok = dk::marker_tokenizer();
        let keep = tool_marker_ids(&tok);
        let mut last_text = String::new();
        let mut client = String::new();
        for n in 1..=dk::CALL_IDS.len() {
            let ids: Vec<i32> = dk::CALL_IDS[..n].iter().map(|&t| t as i32).collect();
            let (delta, diverged) = text_delta(&tok, &ids, &mut last_text, &keep).unwrap();
            assert!(!diverged, "prefix {n} diverged");
            client.push_str(&delta);
        }
        assert_eq!(client, dk::CALL_TEXT);
        assert_eq!(last_text, dk::CALL_TEXT);
    }
    use cascadia_types::PeerLayout;

    /// Gemma 4 E2B on two stages refused 11,428 tokens at 269,152,256 bytes on the rig: 23,552 per
    /// token, the width the export gives stage 0 (hidden + PLI for the 17 layers after it).
    #[test]
    fn hidden_frame_size_counts_the_layers_after_this_stage() {
        let cfg = |hidden_size, pli_dim| PipelineConfig {
            num_layers: 35,
            hidden_size,
            pli_dim,
            ..serde_json::from_str(r#"{"model_id":"m","num_stages":2}"#).unwrap()
        };
        assert_eq!(hidden_frame_bytes_per_token(&cfg(1536, 256), 18), 23_552);
        assert_eq!(hidden_frame_bytes_per_token(&cfg(1536, 256), 35), 6_144);
        assert_eq!(hidden_frame_bytes_per_token(&cfg(1536, 0), 18), 6_144);
    }

    /// Rig incident (2026-08-17): RESTORE/ABORT ack recvs were UNBOUNDED while
    /// CAPTURE's was bounded, so a peer that died without acking wedged the
    /// engine step forever (holding the downstream lock). Every control-ack
    /// recv now routes through `recv_control_ack_bounded`, which must ERROR on
    /// a silent peer once the budget lapses, never wedge.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn control_ack_recv_errors_instead_of_wedging_on_a_silent_peer() {
        // A peer that accepts and then never writes — the dead-peer shape.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let accept = tokio::spawn(async move { listener.accept().await.unwrap().0 });
        let mut client = cascadia_transport::ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        let _held_open = accept.await.unwrap();

        // Pause AFTER the real connect so auto-advance only drives the recv
        // bound (and the test's own backstop), not the connect timeout.
        tokio::time::pause();
        let res = tokio::time::timeout(
            G_CONTROL_ACK_TIMEOUT * 4,
            super::recv_control_ack_bounded(&mut client, &Default::default()),
        )
        .await;
        match res {
            Ok(Err(_)) => {} // bounded: the dead peer surfaces as an error
            Ok(Ok(_)) => panic!("a silent peer cannot produce an ack"),
            Err(_) => panic!("control-ack recv wedged past its bound on a silent peer"),
        }
    }

    /// Same incident, prefill flavor: the transport's widened prefill budget is
    /// recv_timeout × 10 — the rig's 600 s knob made it 6000 s, and the waiting
    /// head held its admission slot the whole time (a one-slot node refused
    /// everything for 100 minutes). The ceiling must error a silent downstream
    /// at G_PREFILL_REPLY_CEILING regardless of how large the operator knob is.
    #[tokio::test]
    async fn prefill_reply_wait_is_ceilinged_on_a_silent_downstream() {
        let _knob = crate::timeout_knob_lock();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let accept = tokio::spawn(async move { listener.accept().await.unwrap().0 });
        let mut client = cascadia_transport::ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        let _held_open = accept.await.unwrap();

        tokio::time::pause();
        // Under a paused clock BOTH the ceiling and the transport's own 10× budget fire instantly
        // in real time, so "errors eventually" cannot distinguish them (a first draft of this test
        // passed with the ceiling deleted). Discriminate on ELAPSED VIRTUAL TIME: with the ceiling,
        // the error lands at exactly G_PREFILL_REPLY_CEILING; without it, at the transport budget.
        let budget = cascadia_transport::recv_timeout()
            .saturating_mul(cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR);
        assert!(
            budget > G_PREFILL_REPLY_CEILING,
            "precondition: the transport budget ({budget:?}) must exceed the ceiling in this test \
             env or the assertion below cannot discriminate — raise the ceiling gap or the env knob"
        );
        let t0 = tokio::time::Instant::now();
        let res = super::recv_prefill_reply_ceilinged(&mut client).await;
        let elapsed = t0.elapsed();
        assert!(
            res.is_err(),
            "a silent downstream cannot produce a prefill reply"
        );
        assert!(
            elapsed <= G_PREFILL_REPLY_CEILING + std::time::Duration::from_secs(1),
            "prefill reply errored only after {elapsed:?} — the ceiling was not applied \
             (transport budget is {budget:?})"
        );
    }

    /// #244: a late reply has no sequence number, so a connection left open after the ceiling hands
    /// it to the next request as that request's answer. Measured on a real chain: HTTP 200 with
    /// the previous prompt's token spliced into the text.
    #[tokio::test]
    async fn prefill_ceiling_closes_the_connection_so_a_late_reply_cannot_answer_the_next_request()
    {
        let _knob = crate::timeout_knob_lock();
        let (mut client, mut peer) = connected_pair().await;
        tokio::time::pause();
        assert!(super::recv_prefill_reply_ceilinged(&mut client)
            .await
            .is_err());
        tokio::time::resume();
        crate::assert_closed(&mut client, &mut peer).await;
    }

    /// A late control ack read as a token: the frame's real reply is still owed, so keeping the
    /// connection would shift every later reply by one.
    #[tokio::test]
    async fn a_reply_too_short_for_a_token_closes_the_connection() {
        let (mut client, mut peer) = connected_pair().await;
        assert!(super::token_from_reply(&mut client, &[7u8]).await.is_err());
        crate::assert_closed(&mut client, &mut peer).await;
    }

    /// A relay rank exits for a rebuild only on an `is_connection_fatal` error. Both closes of the
    /// downstream link must give `step_middle` such an error, or the stage stays up with no link.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn both_downstream_closes_are_connection_fatal_on_a_relay_rank() {
        let _knob = crate::timeout_knob_lock();
        let (mut client, _peer) = connected_pair().await;
        let short = super::downstream_recv_error(
            super::token_from_reply(&mut client, &[7u8])
                .await
                .unwrap_err(),
        );
        assert!(short.is_connection_fatal(), "{short}");
        assert!(
            short.to_string().contains("too short for a token"),
            "{short}"
        );
        let (mut client, _peer) = connected_pair().await;
        tokio::time::pause();
        let ceiling = super::downstream_recv_error(
            super::recv_prefill_reply_ceilinged(&mut client)
                .await
                .unwrap_err(),
        );
        tokio::time::resume();
        assert!(ceiling.is_connection_fatal(), "{ceiling}");
        assert!(
            ceiling.to_string().contains("prefill reply ceiling"),
            "{ceiling}"
        );
    }

    /// The mirror: a peer on an older build never acks a CAPTURE it can't parse. That costs one
    /// turn its cache, and must not cost the connection, or every such turn reloads the chain.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_control_ack_timeout_keeps_the_connection() {
        let (mut client, _peer) = connected_pair().await;
        tokio::time::pause();
        assert!(
            super::recv_control_ack_bounded(&mut client, &Default::default())
                .await
                .is_err()
        );
        tokio::time::resume();
        assert!(
            client.send_raw(b"x").await.is_ok(),
            "the connection must survive a missing ack"
        );
    }

    /// The head dials its downstream once. After the prefill ceiling closes the link, the engine
    /// must fail with that cause, so the server exits for its supervisor. The next request gets
    /// a refusal that names the cause, not `NotConnected`.
    // The knob lock is held for the whole test: the ceiling must fire before the transport budget.
    #[allow(clippy::await_holding_lock)]
    #[tokio::test]
    async fn a_prefill_ceiling_close_fails_the_head_and_refuses_the_next_request() {
        let _knob = crate::timeout_knob_lock();
        let (mut client, _peer) = connected_pair().await;
        tokio::time::pause();
        let err = super::recv_prefill_reply_ceilinged(&mut client)
            .await
            .unwrap_err();
        tokio::time::resume();
        let failure = cascadia_engine::EngineFailure::default();
        super::fail_if_downstream_closed(&failure, &client, &err);
        let reason = failure
            .reason()
            .expect("a closed link must fail the engine");
        assert!(reason.contains("prefill reply ceiling"), "{reason}");
        let refusal = super::head_failed_refusal(&failure, &TaskId::from("next"))
            .expect("a failed engine must refuse the next request");
        let text = refusal[0].1.error.clone().unwrap_or_default();
        assert!(text.contains("prefill reply ceiling"), "{text}");
    }

    /// The same for a reply too short for a token: a distinct cause in the reason.
    #[tokio::test]
    async fn a_short_reply_close_fails_the_head_and_refuses_the_next_request() {
        let (mut client, _peer) = connected_pair().await;
        let err = super::token_from_reply(&mut client, &[7u8])
            .await
            .unwrap_err();
        let failure = cascadia_engine::EngineFailure::default();
        super::fail_if_downstream_closed(&failure, &client, &err);
        let reason = failure
            .reason()
            .expect("a closed link must fail the engine");
        assert!(reason.contains("too short for a token"), "{reason}");
        let refusal = super::head_failed_refusal(&failure, &TaskId::from("next"))
            .expect("a failed engine must refuse the next request");
        let text = refusal[0].1.error.clone().unwrap_or_default();
        assert!(text.contains("too short for a token"), "{text}");
    }

    /// A closed injected downstream (#76) waits for a re-attach: it must not fail the head for
    /// good, or the server would exit instead of being re-attached.
    #[tokio::test]
    async fn a_closed_injected_downstream_does_not_fail_the_head() {
        let (near, _far) = tokio::io::duplex(64);
        let mut client = ActivationClient::from_stream(Box::new(near));
        let err = super::token_from_reply(&mut client, &[7u8])
            .await
            .unwrap_err();
        assert!(!client.is_connected(), "the short reply closed the link");
        let failure = cascadia_engine::EngineFailure::default();
        super::fail_if_downstream_closed(&failure, &client, &err);
        assert_eq!(failure.reason(), None);
        assert!(super::head_failed_refusal(&failure, &TaskId::from("next")).is_none());
    }

    /// A failed exchange that keeps the link open (a control ack timeout) must not fail the head.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_failed_exchange_that_keeps_the_link_does_not_fail_the_head() {
        let (mut client, _peer) = connected_pair().await;
        tokio::time::pause();
        let err = super::recv_control_ack_bounded(&mut client, &Default::default())
            .await
            .unwrap_err();
        tokio::time::resume();
        let failure = cascadia_engine::EngineFailure::default();
        super::fail_if_downstream_closed(&failure, &client, &err);
        assert_eq!(failure.reason(), None);
        assert!(super::head_failed_refusal(&failure, &TaskId::from("next")).is_none());
    }

    /// A RESTORE ack that times out and then arrives late is ahead of the cold prefill's token
    /// reply. The reply read must skip it and get the real token, and the link must stay open.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_late_control_ack_is_skipped_by_the_next_reply_read() {
        let (mut client, mut peer) = connected_pair().await;
        let owed = std::sync::atomic::AtomicU32::new(0);
        tokio::time::pause();
        assert!(super::recv_control_ack_bounded(&mut client, &owed)
            .await
            .is_err());
        tokio::time::resume();
        let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![G_OPCODE_RESTORE_ACK, 1]);
        cascadia_transport::send_tensor(&mut peer, &ack)
            .await
            .unwrap();
        let reply = WireTensor::new(WireDType::I32, [1, 1, 1], 42i32.to_le_bytes().to_vec());
        cascadia_transport::send_tensor(&mut peer, &reply)
            .await
            .unwrap();
        let (token, _) = super::wait_plain_reply(&mut client, true, &owed)
            .await
            .unwrap();
        assert_eq!(token, 42);
        assert!(client.is_connected());
        assert_eq!(owed.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    /// With no ack owed, a control ack in a reply read is still an unexpected frame: it closes.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_control_ack_that_is_not_owed_still_closes_the_link() {
        let (mut client, mut peer) = connected_pair().await;
        let owed = std::sync::atomic::AtomicU32::new(0);
        let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![G_OPCODE_RESTORE_ACK, 1]);
        cascadia_transport::send_tensor(&mut peer, &ack)
            .await
            .unwrap();
        assert!(super::wait_plain_reply(&mut client, true, &owed)
            .await
            .is_err());
        crate::assert_closed(&mut client, &mut peer).await;
    }

    /// A control ack whose wait timed out, then arrives late: `owed` is 1 and the ack is on
    /// the link ahead of whatever comes next.
    #[cfg(feature = "kv_coord")]
    async fn owe_a_late_ack(
        client: &mut cascadia_transport::ActivationClient,
        peer: &mut tokio::net::TcpStream,
        owed: &std::sync::atomic::AtomicU32,
    ) {
        tokio::time::pause();
        assert!(super::recv_control_ack_bounded(client, owed).await.is_err());
        tokio::time::resume();
        assert_eq!(owed.load(std::sync::atomic::Ordering::Relaxed), 1);
        let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![G_OPCODE_CAPTURE_ACK, 1]);
        cascadia_transport::send_tensor(peer, &ack).await.unwrap();
    }

    /// A structured-output step after a control ack missed its bound: the late ack is ahead
    /// of the masked reply. The masked wait skips it, takes the real token and pays the debt.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_masked_step_skips_an_owed_control_ack_ahead_of_its_reply() {
        let (mut client, mut peer) = connected_pair().await;
        let owed = std::sync::atomic::AtomicU32::new(0);
        owe_a_late_ack(&mut client, &mut peer, &owed).await;
        cascadia_transport::send_tensor(&mut peer, &encode_masked_reply(StageReply::Token(42)))
            .await
            .unwrap();
        let w = super::wait_masked_reply(&mut client, Duration::from_secs(5), &owed).await;
        assert!(matches!(w, MaskedWait::Token(42)), "{w:?}");
        assert!(client.is_connected());
        assert_eq!(owed.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    /// The drain before a masked step that reads a late owed ack pays the debt, so the next
    /// read doesn't wait for an ack that already came.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn draining_a_late_owed_control_ack_pays_the_debt() {
        let (mut client, mut peer) = connected_pair().await;
        let owed = std::sync::atomic::AtomicU32::new(0);
        owe_a_late_ack(&mut client, &mut peer, &owed).await;
        until_readable(&mut client).await;
        assert!(!super::drain_late_replies(&mut client, &owed, &mut false)
            .await
            .unwrap());
        assert_eq!(owed.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    /// No control ack owed, for a wait whose future outlives a temporary
    /// (inside `join!`). Never counts up: only a timed-out control exchange does.
    static NOT_OWED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    async fn connected_pair() -> (cascadia_transport::ActivationClient, tokio::net::TcpStream) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let accept = tokio::spawn(async move { listener.accept().await.unwrap().0 });
        let mut client = cascadia_transport::ActivationClient::new("127.0.0.1", port);
        client.connect().await.unwrap();
        (client, accept.await.unwrap())
    }

    #[tokio::test]
    async fn rejects_missing_pipeline_config() {
        let mut b = Gemma4Builder::new("/non/existent", 0, 1, "CPU");
        let res = b.load(ShardSpec::single_stage("m", "CPU")).await;
        assert!(res.is_err());
    }

    #[tokio::test]
    async fn build_before_load_errors() {
        let b = Box::new(Gemma4Builder::new("/x", 0, 1, "CPU"));
        assert!(matches!(b.build(), Err(EngineError::NotLoaded)));
    }

    #[tokio::test]
    async fn connect_no_peers_is_noop_for_single_stage() {
        let mut b = Gemma4Builder::new("/x", 0, 1, "CPU");
        b.connect(PeerLayout::single_stage()).await.unwrap();
    }

    /// The load-time adjacency guard must reject a 3-stage pipeline where a
    /// stage consumes cross-stage KV from a source the immediate upstream does
    /// NOT produce (non-adjacent / multi-hop sharing) — with a clear error,
    /// before compiling the IR. Hermetic: only stage_config.json files are
    /// needed (the guard runs ahead of OV compile), so no IR / transport.
    #[tokio::test]
    async fn rejects_non_adjacent_cross_stage_kv() {
        let dir = std::env::temp_dir().join(format!("cascadia_g4_guard_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("stage_1")).unwrap();
        std::fs::create_dir_all(dir.join("stage_2")).unwrap();
        std::fs::write(
            dir.join("pipeline_config.json"),
            r#"{"model_id":"m","num_stages":3,"num_layers":30}"#,
        )
        .unwrap();
        // stage_1 (the immediate upstream of stage_2) produces NO cross-stage KV.
        std::fs::write(
            dir.join("stage_1/stage_config.json"),
            r#"{"layer_start":10,"layer_end":20,"stateful":true,"cross_stage_sources_local":[]}"#,
        )
        .unwrap();
        // stage_2 consumes source layer 5 — which lives in stage_0, two hops up.
        std::fs::write(
            dir.join("stage_2/stage_config.json"),
            r#"{"layer_start":20,"layer_end":30,"has_head":true,"stateful":true,
                "external_shared_sources":[{"src_global_layer":5}]}"#,
        )
        .unwrap();
        let mut b = Gemma4Builder::new(&dir, 2, 3, "CPU");
        let res = b.load(ShardSpec::single_stage("m", "CPU")).await;
        std::fs::remove_dir_all(&dir).ok();
        match res {
            Err(EngineError::ShardRejected(msg)) => {
                assert!(
                    msg.contains("non-adjacent") || msg.contains("does not produce"),
                    "expected a non-adjacency rejection, got: {msg}"
                );
            }
            Err(e) => panic!("expected ShardRejected, got a different error: {e:?}"),
            Ok(_) => {
                panic!("expected ShardRejected for non-adjacent KV sharing, but load() succeeded")
            }
        }
    }

    /// A pre-v1.1 tree: sliding layers, no `sliding_window`, no
    /// `export_version`. Both optional keys must be absent-tolerant (a stale
    /// tree has to LOAD, warned, not fail to parse) and the predicate must
    /// catch it — this is the shape the warning exists for.
    #[test]
    fn pre_v1_1_stage_config_reads_as_unwindowed() {
        let cfg: StageConfig = serde_json::from_str(
            r#"{"layer_start":0,"layer_end":6,"has_embed":true,"stateful":true,
                "layer_types":["sliding_attention","full_attention"]}"#,
        )
        .unwrap();
        assert_eq!(cfg.export_version, None);
        assert_eq!(cfg.sliding_window, None);
        assert!(sliding_layers_unwindowed(&cfg));
    }

    /// The shape `gemma4_cached_v1.1` writes for a stage with sliding layers:
    /// window present, so nothing to warn about.
    #[test]
    fn v1_1_stage_config_carries_the_window() {
        let cfg: StageConfig = serde_json::from_str(
            r#"{"layer_start":0,"layer_end":6,"has_embed":true,"stateful":true,
                "layer_types":["sliding_attention","full_attention"],
                "sliding_window":1024,"export_version":"gemma4_cached_v1.1"}"#,
        )
        .unwrap();
        assert_eq!(cfg.sliding_window, Some(1024));
        assert_eq!(cfg.export_version.as_deref(), Some("gemma4_cached_v1.1"));
        assert!(!sliding_layers_unwindowed(&cfg));
    }

    /// An architecture with no window: the exporter writes an explicit
    /// `"sliding_window": null`. That must deserialise (not error) and must not
    /// be read as a stale tree — there are no sliding layers to bound.
    #[test]
    fn full_attention_only_stage_with_null_window_is_not_stale() {
        let cfg: StageConfig = serde_json::from_str(
            r#"{"layer_start":0,"layer_end":6,"stateful":true,
                "layer_types":["full_attention","full_attention"],
                "sliding_window":null,"export_version":"gemma4_cached_v1.1"}"#,
        )
        .unwrap();
        assert_eq!(cfg.sliding_window, None);
        assert!(!sliding_layers_unwindowed(&cfg));
    }

    /// With no `layer_types` key at all there is no evidence of a sliding
    /// layer, so the predicate stays quiet instead of warning on every config
    /// written before the key existed.
    #[test]
    fn stage_config_without_layer_types_is_not_stale() {
        let cfg: StageConfig =
            serde_json::from_str(r#"{"layer_start":0,"layer_end":6,"stateful":true}"#).unwrap();
        assert!(cfg.layer_types.is_empty());
        assert!(!sliding_layers_unwindowed(&cfg));
    }

    #[test]
    fn a_spanned_prefill_bounds_the_prompt_by_one_span_frame() {
        // E2B stage 0 at layer_end 18 sends 23,552 bytes per token. One whole-prompt frame passes
        // MAX_TENSOR_BYTES past 11,397 tokens; a 1,024-token span frame does not.
        let window = Some(131_072);
        let spanned = hidden_frame_prompt_window(window, 23_552, PREFILL_CHUNK);
        assert!(spanned > Some(11_397), "{spanned:?}");
        assert_eq!(spanned, window);
        let one_pass = prefill_chunk_from(None, Some("0"));
        assert_eq!(
            hidden_frame_prompt_window(window, 23_552, one_pass),
            Some(11_397)
        );
        // A span whose frame passes the cap keeps the whole-prompt bound.
        assert_eq!(
            hidden_frame_prompt_window(window, 23_552, 20_000),
            Some(11_397)
        );
    }

    #[test]
    fn prefill_chunk_defaults_to_1024() {
        assert_eq!(prefill_chunk_from(None, None), 1024);
    }

    #[test]
    fn prefill_chunk_knob_zero_is_one_pass() {
        assert_eq!(prefill_chunk_from(None, Some("0")), usize::MAX);
    }

    #[test]
    fn prefill_chunk_knob_sets_the_span() {
        assert_eq!(prefill_chunk_from(None, Some("512")), 512);
    }

    #[test]
    fn prefill_chunk_knob_garbage_keeps_the_default() {
        assert_eq!(prefill_chunk_from(None, Some("lots")), 1024);
        assert_eq!(prefill_chunk_from(None, Some("")), 1024);
    }

    #[test]
    fn prefill_chunk_force_t1_wins_over_the_knob() {
        assert_eq!(prefill_chunk_from(Some("1"), Some("512")), 1);
        assert_eq!(prefill_chunk_from(Some("1"), Some("0")), 1);
    }

    #[test]
    fn prefill_spans_default_chunk_splits_a_long_prompt() {
        // 2,500-token cold prompt, no seed: 1,024 + 1,024 + 452.
        let (mut i, mut spans) = (0, Vec::new());
        while i < 2500 {
            let end = prefill_span_end(i, PREFILL_CHUNK, 2500);
            spans.push((i, end));
            i = end;
        }
        assert_eq!(spans, vec![(0, 1024), (1024, 2048), (2048, 2500)]);
    }

    #[test]
    fn prefill_spans_without_seed_match_the_old_folding() {
        // chunk = usize::MAX (CASCADIA_GEMMA4_PREFILL_CHUNK=0): one span over everything.
        assert_eq!(prefill_span_end(0, usize::MAX, 10), 10);
        // explicit chunking, no seed: plain min(i+chunk, len).
        assert_eq!(prefill_span_end(0, 4, 10), 4);
        assert_eq!(prefill_span_end(4, 4, 10), 8);
        assert_eq!(prefill_span_end(8, 4, 10), 10);
    }

    #[test]
    fn prefill_spans_fold_the_resume_seed_at_t1() {
        // 10 tokens, last 3 are the seed: prompt in one MAX-chunk span, then
        // three T=1 spans — the donor's exact compute pattern.
        let (chunk, split, len) = (usize::MAX, 7, 10);
        let mut i = 0;
        let mut spans = Vec::new();
        while i < len {
            let end = prefill_span_end(i, chunk, split);
            spans.push((i, end));
            i = end;
        }
        assert_eq!(spans, vec![(0, 7), (7, 8), (8, 9), (9, 10)]);
    }

    #[test]
    fn prefill_spans_warm_covered_seed_is_all_t1() {
        // warm_prefix ate into the seed: seed_split saturates to 0 ⇒ every
        // remaining token folds at T=1.
        assert_eq!(prefill_span_end(0, usize::MAX, 0), 1);
        assert_eq!(prefill_span_end(1, usize::MAX, 0), 2);
    }

    /// The EOS path carries the usage the API reads off the final chunk. Every
    /// gemma4 response reported `usage.prompt_tokens: 0` because these three
    /// fields were left None.
    #[test]
    fn final_chunk_on_eos_carries_usage_and_stop() {
        let c = final_chunk("t1".to_string(), 106, "!".to_string(), 93, true);
        assert!(c.is_final);
        assert_eq!(c.finish_reason, Some(FinishReason::Stop));
        assert_eq!(c.prompt_tokens, Some(93));
        assert_eq!(c.n_tokens, Some(1));
        // The wire shape of the chunk is otherwise unchanged.
        assert_eq!(c.token_id, 106);
        assert_eq!(c.text, "!");
    }

    /// A max_tokens stop must not read as a natural stop — the API maps
    /// `finish_reason` straight through, and client retry logic keys on
    /// `"length"`.
    #[test]
    fn final_chunk_on_max_tokens_reports_length() {
        let c = final_chunk("t1".to_string(), 42, "x".to_string(), 7, false);
        assert_eq!(c.finish_reason, Some(FinishReason::Length));
        assert_eq!(c.prompt_tokens, Some(7));
    }

    /// EOS usually detokenizes to "", and the API's fallback counts a non-empty
    /// chunk as 1 token — so the last token would go uncounted unless
    /// `n_tokens` is explicit.
    #[test]
    fn final_chunk_with_an_empty_delta_still_counts_its_token() {
        let c = final_chunk("t1".to_string(), 106, String::new(), 93, true);
        assert_eq!(c.n_tokens, Some(1));
        assert_eq!(c.token_count(), 1);
    }

    /// The prompt count rides the first NEW token (past a resume seed), and
    /// only that one, so an answer cut before its final chunk still has it.
    #[test]
    fn first_decoded_token_carries_the_prompt_count() {
        let mut t = ActiveTask {
            task: GenerationTask::new("t1", "hello"),
            prompt_ids: vec![1, 2, 3],
            generated: vec![9, 5],
            last_text: String::new(),
            prefilled: true,
            last_token: 5,
            resume_seed_len: 1,
            kv_seq: 0,
            warm_prefix: 0,
            started: std::time::Instant::now(),
            t_alpha_compute: std::time::Duration::ZERO,
            t_wire: std::time::Duration::ZERO,
            grammar: None,
        };
        let c = decode_token_chunk("t1".into(), 5, String::new(), &t);
        assert_eq!(c.prompt_tokens, Some(3));
        assert_eq!(c.token_ids, vec![5]);
        assert_eq!(c.token_count(), 1);
        assert!(!c.is_final);
        t.generated.push(6);
        let c = decode_token_chunk("t1".into(), 6, "y".into(), &t);
        assert_eq!(c.prompt_tokens, None);
        t.resume_seed_len = 0;
        t.generated = vec![5];
        let c = decode_token_chunk("t1".into(), 5, "x".into(), &t);
        assert_eq!(c.prompt_tokens, Some(3));
    }

    /// `[kvh, ctx, hd]` f32 tensor whose every value names its (seed, head,
    /// absolute position, dim), so a misplaced row cannot compare equal (kept
    /// under 2^24, where f32 still holds the `+ 0.5`). Rows
    /// before `stored_below` are offset, as a lossy state store would change
    /// them on read-back.
    fn kv_tensor_stored(
        seed: u32,
        kvh: usize,
        first_pos: usize,
        ctx: usize,
        hd: usize,
        stored_below: usize,
    ) -> Vec<u8> {
        let mut v = Vec::with_capacity(kvh * ctx * hd);
        for h in 0..kvh {
            for p in first_pos..first_pos + ctx {
                for d in 0..hd {
                    let x = (seed * 100_000 + h as u32 * 10_000 + p as u32 * 10 + d as u32) as f32;
                    v.push(if p < stored_below { x + 0.5 } else { x });
                }
            }
        }
        f32_to_bytes(&v)
    }

    fn kv_tensor(seed: u32, kvh: usize, first_pos: usize, ctx: usize, hd: usize) -> Vec<u8> {
        kv_tensor_stored(seed, kvh, first_pos, ctx, hd, 0)
    }

    fn ext_in(tags: &[i64]) -> Vec<ExternalKvIn> {
        tags.iter()
            .map(|&tag| ExternalKvIn {
                name: format!("external_kv.{tag}"),
                tag,
            })
            .collect()
    }

    #[test]
    fn cross_kv_header_round_trips_seq_tag_and_start() {
        let entries = vec![(26, 0), (27, 0), (28, 4096), (29, 4096)];
        let seq = 0xdead_beef_0123_4567;
        assert_eq!(
            decode_cross_kv_header(&encode_cross_kv_header(seq, &entries)).unwrap(),
            (seq, entries)
        );
        let (s, e) = decode_cross_kv_header(&encode_cross_kv_header(7, &[])).unwrap();
        assert_eq!((s, e.len()), (7, 0));
    }

    /// A tags-only header from a build without start rows must not be read as
    /// one with them.
    #[test]
    fn cross_kv_header_rejects_the_tags_only_layout() {
        let old = WireTensor::new(WireDType::I64, [1, 1, 3], i64_to_bytes(&[2, 26, 27]));
        assert!(decode_cross_kv_header(&old).is_err());
        let old_empty = WireTensor::new(WireDType::I64, [1, 1, 1], i64_to_bytes(&[0]));
        assert!(decode_cross_kv_header(&old_empty).is_err());
        // Four tags that the count rule alone would read as seq 9, (tag 2, start 3).
        let old_aliased =
            WireTensor::new(WireDType::I64, [1, 1, 5], i64_to_bytes(&[4, 9, 1, 2, 3]));
        assert!(decode_cross_kv_header(&old_aliased).is_err());
        let short = WireTensor::new(
            WireDType::I64,
            [1, 1, 4],
            i64_to_bytes(&[CROSS_KV_HEADER_MAGIC, 7, 1, 26]),
        );
        assert!(decode_cross_kv_header(&short).is_err());
    }

    #[test]
    fn sequence_ids_do_not_repeat() {
        let ids: std::collections::HashSet<u64> = (0..1000).map(|_| new_sequence_id()).collect();
        assert_eq!(ids.len(), 1000);
    }

    #[test]
    fn deltas_only_when_kv_state_is_f32() {
        let props = |k: &str, v: &str| vec![(k.to_string(), v.to_string())];
        assert!(kv_state_is_f32(None, &[]));
        assert!(kv_state_is_f32(Some("f32"), &[]));
        assert!(kv_state_is_f32(Some(" F32 "), &[]));
        assert!(!kv_state_is_f32(Some("u8"), &[]));
        assert!(!kv_state_is_f32(Some("f16"), &[]));
        assert!(!kv_state_is_f32(None, &props("KV_CACHE_PRECISION", "u8")));
        assert!(!kv_state_is_f32(None, &props("kv_cache_precision", "f16")));
        // Raw properties are applied after the CLI knob.
        assert!(kv_state_is_f32(
            Some("u8"),
            &props("KV_CACHE_PRECISION", "f32")
        ));
        assert!(!kv_state_is_f32(
            Some("f32"),
            &props("KV_CACHE_PRECISION", "u8")
        ));
        assert!(kv_state_is_f32(Some("f32"), &props("CACHE_DIR", "x")));
    }

    #[test]
    fn sender_sends_a_delta_only_when_it_extends_this_sequence() {
        const KVH: usize = 2;
        const HD: usize = 3;
        let mut tx = CrossKvSender::new(true);
        let send = |tx: &mut CrossKvSender, seq, pos: usize, t: usize, bytes: Vec<u8>, ctx| {
            let (start, f) = tx
                .frame(
                    seq,
                    26,
                    pos as i64,
                    t,
                    ShimDType::F32,
                    &[1, KVH, ctx, HD],
                    bytes,
                )
                .unwrap();
            (start, f.shape[1] as usize)
        };
        let g = |seed, ctx| kv_tensor(seed, KVH, 0, ctx, HD);
        assert_eq!(
            send(&mut tx, 1, 0, 4, g(1, 4), 4),
            (0, 4),
            "first step of a sequence"
        );
        assert_eq!(send(&mut tx, 1, 4, 2, g(1, 6), 6), (4, 2), "continuation");
        assert_eq!(send(&mut tx, 1, 6, 1, g(1, 7), 7), (6, 1), "decode");
        // Same content, same length, but a new task: the consumer holds the
        // old sequence's rows, so only a full frame is acceptable to it.
        assert_eq!(send(&mut tx, 2, 7, 1, g(1, 8), 8), (0, 8), "new sequence");
        assert_eq!(send(&mut tx, 2, 8, 1, g(1, 9), 9), (8, 1));
        assert_eq!(
            send(&mut tx, 2, 10, 1, g(1, 11), 11),
            (0, 11),
            "skipped position"
        );
        // Did not grow by the step's tokens (a windowed cache).
        let w = |first| kv_tensor(1, KVH, first, 6, HD);
        assert_eq!(send(&mut tx, 2, 11, 1, w(6), 6), (0, 6));
        // Rows the last step sent read back different (lossy state).
        let lossy = kv_tensor_stored(1, KVH, 0, 13, HD, 12);
        send(&mut tx, 3, 0, 12, g(1, 12), 12);
        assert_eq!(
            send(&mut tx, 3, 12, 1, lossy, 13),
            (0, 13),
            "lossy read-back"
        );
        let mut off = CrossKvSender::new(false);
        send(&mut off, 1, 0, 4, g(1, 4), 4);
        assert_eq!(
            send(&mut off, 1, 4, 1, g(1, 5), 5),
            (0, 5),
            "deltas disabled"
        );
    }

    #[test]
    fn shared_kv_buf_appends_rows_per_head() {
        let mut b = kv_buf(SHARED_KV_MAX_CTX_FALLBACK, &[(26, 2, 2)]);
        b.apply(9, 0, 26, 0, [2, 3, 2], kv_tensor(1, 2, 0, 3, 2))
            .unwrap();
        b.apply(9, 3, 26, 3, [2, 2, 2], kv_tensor(1, 2, 3, 2, 2))
            .unwrap();
        let (shape, bytes) = b.get(26).unwrap();
        assert_eq!(shape, [1, 2, 5, 2]);
        assert_eq!(bytes, kv_tensor(1, 2, 0, 5, 2).as_slice());
        // Grown to its exact size, not doubled.
        assert_eq!(b.tensors[&26].data.capacity(), bytes.len());
    }

    #[test]
    fn shared_kv_buf_rejects_an_append_it_cannot_line_up() {
        let mut b = kv_buf(SHARED_KV_MAX_CTX_FALLBACK, &[(26, 2, 2)]);
        let d = |p, n, kvh, hd| kv_tensor(1, kvh, p, n, hd);
        // Nothing held yet.
        assert!(b.apply(9, 4, 26, 4, [2, 1, 2], d(4, 1, 2, 2)).is_err());
        b.apply(9, 0, 26, 0, [2, 4, 2], d(0, 4, 2, 2)).unwrap();
        // Another sequence's delta onto an equal-length buffer.
        assert!(b.apply(8, 4, 26, 4, [2, 1, 2], d(4, 1, 2, 2)).is_err());
        // A start that is not the step's position.
        assert!(b.apply(9, 5, 26, 4, [2, 1, 2], d(4, 1, 2, 2)).is_err());
        // Gap, overlap, head count and width changes.
        assert!(b.apply(9, 5, 26, 5, [2, 1, 2], d(5, 1, 2, 2)).is_err());
        assert!(b.apply(9, 3, 26, 3, [2, 1, 2], d(3, 1, 2, 2)).is_err());
        assert!(b.apply(9, 4, 26, 4, [1, 1, 2], d(4, 1, 1, 2)).is_err());
        assert!(b.apply(9, 4, 26, 4, [2, 1, 3], d(4, 1, 2, 3)).is_err());
        // Payload that does not match its shape.
        assert!(b.apply(9, 4, 26, 4, [2, 1, 2], vec![0; 4]).is_err());
        // The held tensor survives every rejected frame and still takes the right one.
        assert_eq!(b.get(26).unwrap().0, [1, 2, 4, 2]);
        b.apply(9, 4, 26, 4, [2, 1, 2], d(4, 1, 2, 2)).unwrap();
        assert_eq!(b.get(26).unwrap().1, kv_tensor(1, 2, 0, 5, 2).as_slice());
    }

    /// Every frame is bounded by the transport; the held tensor is bounded only
    /// here. A frame past the window, or whose size overflows, is rejected and
    /// the held tensor is left as it was.
    #[test]
    fn shared_kv_buf_caps_the_context_and_rejects_overflow() {
        let mut b = kv_buf(8, &[(26, 2, 2), (27, 2, 2)]);
        let d = |p, n| kv_tensor(1, 2, p, n, 2);
        assert!(
            b.apply(9, 0, 26, 0, [2, 9, 2], d(0, 9)).is_err(),
            "full frame past the window"
        );
        b.apply(9, 0, 26, 0, [2, 6, 2], d(0, 6)).unwrap();
        assert!(
            b.apply(9, 6, 26, 6, [2, 3, 2], d(6, 3)).is_err(),
            "append past the window"
        );
        let huge = [u32::MAX; 3];
        assert!(
            b.apply(9, 6, 26, 6, huge, vec![0; 4]).is_err(),
            "size overflow"
        );
        assert!(
            b.apply(9, 0, 27, 0, huge, vec![0; 4]).is_err(),
            "size overflow, full"
        );
        assert!(b.get(27).is_none());
        let (shape, bytes) = b.get(26).unwrap();
        assert_eq!((shape, bytes), ([1, 2, 6, 2], d(0, 6).as_slice()));
        // Up to the window is still fine.
        b.apply(9, 6, 26, 6, [2, 2, 2], d(6, 2)).unwrap();
        assert_eq!(b.get(26).unwrap().1, kv_tensor(1, 2, 0, 8, 2).as_slice());
    }

    #[test]
    fn max_ctx_comes_from_the_copied_model_config() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_max_ctx(dir.path()), None);
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings": 4096}"#,
        )
        .unwrap();
        assert_eq!(read_max_ctx(dir.path()), Some(4096));
        std::fs::create_dir(dir.path().join("tokenizer")).unwrap();
        std::fs::write(
            dir.path().join("tokenizer/config.json"),
            r#"{"text_config": {"max_position_embeddings": 131072}}"#,
        )
        .unwrap();
        assert_eq!(read_max_ctx(dir.path()), Some(131072));
    }

    fn kv_buf(max_ctx: usize, dims: &[(i64, usize, usize)]) -> SharedKvBuf {
        SharedKvBuf::new(max_ctx, dims.iter().map(|&(t, k, h)| (t, (k, h))).collect())
    }

    /// The row cap alone would let a first frame with a huge `kvh * hd` and few
    /// rows set a row width that appends then multiply by the whole window.
    #[test]
    fn shared_kv_buf_takes_only_the_shape_its_input_expects() {
        let mut b = kv_buf(SHARED_KV_MAX_CTX_FALLBACK, &[(26, 2, 2)]);
        let wide = WireTensor::new(WireDType::F32, [1024, 1, 1024], vec![0; 1024 * 1024 * 4]);
        assert!(
            b.apply(9, 0, 26, 0, wide.shape, wide.data).is_err(),
            "huge kvh * hd"
        );
        assert!(
            b.apply(9, 0, 26, 0, [3, 1, 2], kv_tensor(1, 3, 0, 1, 2))
                .is_err(),
            "kvh"
        );
        assert!(
            b.apply(9, 0, 26, 0, [2, 1, 3], kv_tensor(1, 2, 0, 1, 3))
                .is_err(),
            "hd"
        );
        assert!(
            b.apply(9, 0, 30, 0, [2, 1, 2], kv_tensor(1, 2, 0, 1, 2))
                .is_err(),
            "unknown tag"
        );
        assert!(b.tensors.is_empty(), "a rejected frame holds nothing");
        b.apply(9, 0, 26, 0, [2, 1, 2], kv_tensor(1, 2, 0, 1, 2))
            .unwrap();
    }

    #[test]
    fn external_kv_dims_follow_the_exporter_rule() {
        let src = |l: u32, lt: Option<&str>, hd: Option<u32>| ExternalSrc {
            src_global_layer: l,
            layer_type: lt.map(str::to_string),
            head_dim: hd,
        };
        let stage = StageConfig {
            num_kv_heads: Some(1),
            external_shared_sources: vec![
                src(13, Some("sliding_attention"), Some(256)),
                src(14, Some("full_attention"), Some(512)),
            ],
            ..Default::default()
        };
        let e2b =
            serde_json::json!({"num_key_value_heads": 1, "head_dim": 256, "global_head_dim": 512});
        assert_eq!(
            external_kv_dims(&stage, Some(&e2b)).unwrap(),
            [(1, 256), (1, 512)]
        );
        let global = serde_json::json!({"num_key_value_heads": 8, "num_global_key_value_heads": 2});
        assert_eq!(
            external_kv_dims(&stage, Some(&global)).unwrap(),
            [(8, 256), (2, 512)]
        );
        // Stage config alone is enough.
        assert_eq!(
            external_kv_dims(&stage, None).unwrap(),
            [(1, 256), (1, 512)]
        );
        // Layer type and width from the model config when the stage lacks them.
        let bare = StageConfig {
            external_shared_sources: vec![src(1, None, None)],
            ..Default::default()
        };
        let types = serde_json::json!({"layer_types": ["sliding_attention", "full_attention"],
            "num_key_value_heads": 1, "head_dim": 256, "global_head_dim": 512});
        assert_eq!(external_kv_dims(&bare, Some(&types)).unwrap(), [(1, 512)]);
        assert!(external_kv_dims(&bare, None).is_err());
        assert!(external_kv_dims(&StageConfig::default(), None)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn ingest_requires_each_consumed_tag_once_per_step() {
        let inputs = ext_in(&[26, 27]);
        let f = || WireTensor::new(WireDType::F32, [1, 1, 1], f32_to_bytes(&[1.0]));
        let mut b = kv_buf(SHARED_KV_MAX_CTX_FALLBACK, &[(26, 1, 1), (27, 1, 1)]);
        let ing = |b: &mut SharedKvBuf, pos, seq, e: &[(i64, i64)], fr| {
            ingest_cross_kv(b, &inputs, pos, seq, e, fr)
        };
        assert!(ing(&mut b, 0, 1, &[(26, 0), (26, 0)], vec![f(), f()]).is_err());
        assert!(ing(&mut b, 0, 1, &[(26, 0), (30, 0)], vec![f(), f()]).is_err());
        let i8 = WireTensor::new(WireDType::I8, [1, 1, 4], vec![0; 4]);
        assert!(ing(&mut b, 0, 1, &[(26, 0), (27, 0)], vec![f(), i8]).is_err());
        ing(&mut b, 0, 1, &[(26, 0), (27, 0)], vec![f(), f()]).unwrap();
        ing(&mut b, 1, 1, &[(26, 1), (27, 1)], vec![f(), f()]).unwrap();
        assert_eq!(b.get(26).unwrap().0, [1, 1, 2, 1]);
        // The sequence id rides the header, so it reaches every frame.
        assert!(ing(&mut b, 2, 2, &[(26, 2), (27, 2)], vec![f(), f()]).is_err());
        // A delta at position 0 has nothing to extend.
        assert!(ing(&mut b, 0, 1, &[(26, 2), (27, 2)], vec![f(), f()]).is_err());
    }

    /// Steps of one simulated chain: producer -> header/frames -> consumer.
    /// After every step the consumer must hold exactly the tensor the
    /// full-send path fed. Tag 26 grows like the exporter's `cat(past, new)`;
    /// tag 28 is a hypothetical rolling window of 6 rows (rows shift).
    #[test]
    fn delta_frames_rebuild_the_tensors_the_full_send_fed() {
        const KVH: usize = 2;
        const HD: usize = 3;
        const WIN: usize = 6;
        enum Step {
            /// A new head task at this position (0 = cold, >0 = warm restore)
            /// with this content seed.
            Task(i64, u32),
            /// A prefill span or decode of this many tokens.
            Run(usize),
        }
        use Step::*;
        let script = [
            Task(0, 1),
            Run(4),
            Run(4),
            Run(2),
            Run(1),
            Run(1),
            Run(1),
            // Warm task at exactly the length the consumer holds, other content.
            Task(13, 2),
            Run(1),
            Run(1),
            // Warm continuation of the same content.
            Task(15, 2),
            Run(3),
            Run(1),
            // Warm task at a shorter prefix.
            Task(5, 3),
            Run(1),
            Run(1),
            Task(0, 4),
            Run(1),
            Run(2),
        ];
        // (fresh seq per task, lossy state, deltas enabled) -> delta rows (tag 26, tag 28)
        let modes = [
            ((true, false, true), (14, 2)),
            // A constant seq (no task boundary seen): the read-back check alone
            // still refuses to append onto other content.
            ((false, false, true), (17, 2)),
            ((true, true, true), (0, 0)),
            ((true, false, false), (0, 0)),
        ];
        let inputs = ext_in(&[26, 28]);
        for ((fresh_seq, lossy, deltas), want) in modes {
            let mode = format!("fresh_seq={fresh_seq} lossy={lossy} deltas={deltas}");
            let mut tx = CrossKvSender::new(deltas);
            let mut buf = kv_buf(SHARED_KV_MAX_CTX_FALLBACK, &[(26, KVH, HD), (28, KVH, HD)]);
            let (mut pos, mut seed, mut seq) = (0i64, 0u32, 1u64);
            let mut delta_rows = std::collections::HashMap::<i64, usize>::new();
            for step in &script {
                let t = match *step {
                    Task(p, s) => {
                        (pos, seed) = (p, s);
                        if fresh_seq {
                            seq = new_sequence_id();
                        }
                        continue;
                    }
                    Run(t) => t,
                };
                let ctx = pos as usize + t;
                let stored_below = if lossy { pos as usize } else { 0 };
                let mut entries = Vec::new();
                let mut frames = Vec::new();
                let mut fed = Vec::new();
                for (tag, first, len) in [(26, 0, ctx), (28, ctx.saturating_sub(WIN), ctx.min(WIN))]
                {
                    let full =
                        kv_tensor_stored(seed + tag as u32, KVH, first, len, HD, stored_below);
                    let (start, frame) = tx
                        .frame(
                            seq,
                            tag,
                            pos,
                            t,
                            ShimDType::F32,
                            &[1, KVH, len, HD],
                            full.clone(),
                        )
                        .unwrap();
                    if start > 0 {
                        assert_eq!(
                            frame.shape[1] as usize, t,
                            "{mode}: a delta is just the new rows"
                        );
                        *delta_rows.entry(tag).or_default() += t;
                    }
                    entries.push((tag, start));
                    frames.push(frame);
                    fed.push((tag, [1, KVH, len, HD], full));
                }
                let (hseq, header) =
                    decode_cross_kv_header(&encode_cross_kv_header(seq, &entries)).unwrap();
                ingest_cross_kv(&mut buf, &inputs, pos, hseq, &header, frames)
                    .unwrap_or_else(|e| panic!("{mode}: position {pos}: {e}"));
                for (tag, shape, full) in fed {
                    let (s, bytes) = buf.get(tag).unwrap();
                    assert_eq!(s, shape, "{mode}: tag {tag} at position {pos}");
                    assert!(
                        bytes == full.as_slice(),
                        "{mode}: tag {tag} rows differ at {pos}"
                    );
                }
                pos += t as i64;
            }
            let got = (
                delta_rows.get(&26).copied().unwrap_or(0),
                delta_rows.get(&28).copied().unwrap_or(0),
            );
            assert_eq!(got, want, "{mode}");
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_wires_injected_handles_for_a_middle_stage() {
        // rank 1 of 3 ⇒ middle stage: both sides required.
        let mut b = Gemma4Builder::new("/x", 1, 3, "CPU");
        let (_up_far, up_near) = tokio::io::duplex(1 << 16);
        let (_down_far, down_near) = tokio::io::duplex(1 << 16);
        b.connect_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up_near)),
            Some(Box::new(down_near)),
        ))
        .await
        .unwrap();
        assert!(b.upstream.is_some() && b.downstream.is_some());
        assert!(
            b.upstream.as_ref().unwrap().lock().await.is_injected(),
            "upstream server was built via from_stream"
        );
        assert!(
            b.downstream.as_ref().unwrap().lock().await.is_injected(),
            "downstream client was built via from_stream"
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_rejects_shape_mismatch() {
        // first stage (rank 0 of 2): downstream only. An upstream stream, or a
        // missing downstream, is a role error (engine untouched).
        let mut b = Gemma4Builder::new("/x", 0, 2, "CPU");
        let (_f, n) = tokio::io::duplex(64);
        assert!(matches!(
            b.connect_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(n)),
                None
            ))
            .await,
            Err(EngineError::PeerRejected(_))
        ));
        let mut b2 = Gemma4Builder::new("/x", 0, 2, "CPU");
        assert!(matches!(
            b2.connect_streams(cascadia_engine::StreamLinks::default())
                .await,
            Err(EngineError::PeerRejected(_))
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_rejects_ep_links() {
        // Pipeline-only engine: an EP link alongside the correct pipeline shape is
        // a role error (exact-match against a pipeline LinkShape).
        let mut b = Gemma4Builder::new("/x", 1, 3, "CPU"); // middle: both sides
        let (_fu, up) = tokio::io::duplex(64);
        let (_fd, down) = tokio::io::duplex(64);
        let (_fe, ep) = tokio::io::duplex(64);
        assert!(matches!(
            b.connect_streams({
                let mut l = cascadia_engine::StreamLinks::pipeline(
                    Some(Box::new(up)),
                    Some(Box::new(down)),
                );
                l.ep_driver = Some(Box::new(ep));
                l
            })
            .await,
            Err(EngineError::PeerRejected(_))
        ));
        assert!(b.upstream.is_none() && b.downstream.is_none());
    }

    /// Build a `Gemma4Engine` without weights. `cascadia_ov_genai_shim::Runtime`
    /// is a zero-field (zero-sized) struct in a stub, non-`openvino` build, so
    /// `OvRuntime {}` constructs with no IR or device — enough to drive the pure
    /// state logic of `cancel()` / `reattach_streams`. That literal does not
    /// compile against the real shim, so this helper and every test using it are
    /// stub-only. In the stub every OV call (`reset_state`, `recreate_request`)
    /// returns an error; the tests assert on engine state, not on that error.
    /// Injected handles are built from throwaway duplex pairs whose far ends are
    /// dropped unless a test keeps them to check the swapped stream is live.
    #[cfg(not(feature = "openvino"))]
    fn stub_gemma4(is_first: bool, is_last: bool) -> Gemma4Engine {
        let mut spec = ShardSpec::single_stage("m", "CPU");
        spec.is_first_stage = is_first;
        spec.is_last_stage = is_last;
        let upstream = if is_first {
            None
        } else {
            let (_far, near) = tokio::io::duplex(1 << 16);
            Some(Arc::new(tokio::sync::Mutex::new(
                ActivationServer::from_stream(Box::new(near)),
            )))
        };
        let downstream = if is_last {
            None
        } else {
            let (_far, near) = tokio::io::duplex(1 << 16);
            Some(Arc::new(tokio::sync::Mutex::new(
                ActivationClient::from_stream(Box::new(near)),
            )))
        };
        Gemma4Engine {
            spec,
            num_kv_shared_layers: 0,
            num_stages: if is_first && is_last { 1 } else { 2 },
            runtime: OvRuntime {},
            prompt_window: None,
            tokenizer: None,
            tool_markers: Vec::new(),
            eos_token_ids: Vec::new(),
            grammar_factory: structured::LazyGrammarFactory::unavailable("no tokenizer"),
            upstream,
            downstream,
            runtime_handle: tokio::runtime::Handle::current(),
            position: 0,
            state_restored: false,
            canonical_inputs: std::collections::HashMap::new(),
            pending: Vec::new(),
            active: None,
            cross_kv_out: Vec::new(),
            external_kv_in: Vec::new(),
            external_kv: SharedKvBuf::new(
                SHARED_KV_MAX_CTX_FALLBACK,
                std::collections::HashMap::new(),
            ),
            cross_kv_tx: CrossKvSender::new(true),
            step_warn: StepWarnLimiter::default(),
            control_acks_owed: Default::default(),
            failure: Default::default(),
            grammar_warn: StepWarnLimiter::default(),
            grammar_failure: None,
            mask_latch: MaskLatch::default(),
            mask_send: MaskSendCache::default(),
            mask_recv: MaskRecvCache::default(),
            owed_late_ack: OwedLateAck::default(),
            below_masks: false,
            mask_probe_timeout: MASK_PROBE_TIMEOUT,
            stages_below: u32::from(!is_last),
            #[cfg(feature = "kv_coord")]
            kv: crate::kv_coordination::OvKvCache::default(),
            #[cfg(feature = "kv_coord")]
            kv_share: std::sync::Arc::new(std::sync::Mutex::new(
                crate::kv_coordination::OvKvCache::default(),
            )),
        }
    }

    #[cfg(not(feature = "openvino"))]
    fn stub_active(id: &str) -> ActiveTask {
        ActiveTask {
            task: GenerationTask::new(id, "hello"),
            prompt_ids: vec![1, 2, 3],
            generated: Vec::new(),
            last_text: String::new(),
            prefilled: false,
            last_token: 0,
            resume_seed_len: 0,
            warm_prefix: 0,
            started: std::time::Instant::now(),
            t_alpha_compute: std::time::Duration::ZERO,
            t_wire: std::time::Duration::ZERO,
            kv_seq: new_sequence_id(),
            grammar: None,
        }
    }

    /// Counts which clear a relay chose; `fail_recreate` makes the rebuild fail.
    #[derive(Default)]
    struct CountingClear {
        resets: u32,
        recreates: u32,
        fail_recreate: bool,
    }

    impl crate::runtime::OvStateClear for CountingClear {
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

    /// The relay's wire-position-0 decision after a RESTORE: a new sequence at position 0 rebuilds
    /// (once), a warm turn continuing at the restored position clears nothing, and without a
    /// restore position 0 is the cheap reset.
    #[test]
    fn relay_rebuilds_at_wire_position_zero_only_after_a_restore() {
        let mut rt = CountingClear::default();
        // RESTOREd, then the warm turn's suffix arrives at the restored position: keep the state.
        let mut restored = true;
        relay_scrub_at_wire_position(17, &mut rt, &mut restored).unwrap();
        assert_eq!(
            (rt.resets, rt.recreates),
            (0, 0),
            "a warm turn is not wiped"
        );
        assert!(restored);
        // The next new sequence starts at 0: rebuild, then forget the restore.
        relay_scrub_at_wire_position(0, &mut rt, &mut restored).unwrap();
        assert_eq!(
            (rt.resets, rt.recreates),
            (0, 1),
            "reset_state cannot scrub a restore"
        );
        assert!(!restored);
        // Another new sequence: nothing restored any more, so the cheap reset.
        relay_scrub_at_wire_position(0, &mut rt, &mut restored).unwrap();
        assert_eq!((rt.resets, rt.recreates), (1, 1));
        // A failed rebuild keeps the flag, so the next position 0 retries it.
        let mut rt = CountingClear {
            fail_recreate: true,
            ..Default::default()
        };
        let mut restored = true;
        assert!(relay_scrub_at_wire_position(0, &mut rt, &mut restored).is_err());
        assert!(restored);
    }

    /// Regression (review C1): a warm-restored turn leaves residue the cheap
    /// `reset_state` cannot scrub; only the `state_restored` flag makes the next
    /// cold admission rebuild the request. Cancelling must not forget it.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test]
    async fn cancel_after_a_warm_restore_keeps_the_rebuild_for_the_next_cold_admission() {
        let mut e = stub_gemma4(true, true);
        e.active = Some(stub_active("t0"));
        e.state_restored = true;
        let id = e.active.as_ref().unwrap().task.task_id.clone();
        e.cancel(&id);
        assert!(e.active.is_none());
        assert!(
            e.state_restored,
            "next cold admission must rebuild, not cheap-reset over restore residue"
        );
    }

    /// Regression (review C1), re-attach flavour of the test above.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_after_a_warm_restore_keeps_the_rebuild_for_the_next_cold_admission() {
        let mut e = stub_gemma4(true, false);
        e.state_restored = true;
        let (_far, near) = tokio::io::duplex(1 << 16);
        let res = e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            None,
            Some(Box::new(near)),
        ));
        assert!(
            !matches!(res, Err(EngineError::PeerRejected(_))),
            "got {res:?}"
        );
        assert!(
            e.state_restored,
            "next cold admission must rebuild, not cheap-reset over restore residue"
        );
    }

    /// `cancel()` keeps main's behaviour: it drops the task and nothing else
    /// (every admission scrubs; see `cancel`).
    #[cfg(not(feature = "openvino"))]
    #[tokio::test]
    async fn cancel_drops_only_the_matching_active_task() {
        let mut e = stub_gemma4(true, true);
        e.active = Some(stub_active("t0"));
        e.position = 5;
        let active_id = e.active.as_ref().unwrap().task.task_id.clone();
        let other_id = GenerationTask::new("other", "x").task_id;

        // Cancelling a different task must NOT disturb the active one.
        e.cancel(&other_id);
        assert!(e.active.is_some());
        assert_eq!(e.position, 5);

        e.cancel(&active_id);
        assert!(e.active.is_none(), "active cleared");
    }

    #[cfg(not(feature = "openvino"))]
    #[tokio::test]
    async fn reattach_streams_rejects_bad_shape_before_touching_state() {
        // head: downstream only.
        let mut e = stub_gemma4(true, false);
        assert!(matches!(
            e.reattach_streams(cascadia_engine::StreamLinks::default()),
            Err(EngineError::PeerRejected(_))
        ));
        let (_f, n) = tokio::io::duplex(64);
        assert!(matches!(
            e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(n)),
                None
            )),
            Err(EngineError::PeerRejected(_))
        ));
        // Validation rejected before any swap: the downstream Arc is intact.
        assert!(e.downstream.is_some());
    }

    #[cfg(not(feature = "openvino"))]
    #[tokio::test]
    async fn reattach_streams_rejects_ep_links() {
        // Pipeline-only engine: an EP link alongside a valid downstream
        // replacement is still a role error, rejected before any swap.
        let mut e = stub_gemma4(true, false); // head: downstream only
        let (_fd, down) = tokio::io::duplex(64);
        let (_fe, ep) = tokio::io::duplex(64);
        assert!(matches!(
            e.reattach_streams({
                let mut l = cascadia_engine::StreamLinks::pipeline(None, Some(Box::new(down)));
                l.ep_driver = Some(Box::new(ep));
                l
            }),
            Err(EngineError::PeerRejected(_))
        ));
        assert!(
            e.downstream.is_some(),
            "a rejected shape leaves the engine untouched"
        );
    }

    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_streams_swaps_downstream_live_and_resets_session_state() {
        use tokio::io::AsyncReadExt;
        let mut e = stub_gemma4(true, false); // head: downstream only
        let down_before = e.downstream.clone().unwrap();
        e.active = Some(stub_active("t0"));
        e.position = 7;

        let (mut far, near) = tokio::io::duplex(1 << 16);
        // The swap passed validation, so whatever the OV reset returns (the
        // stub's `Err(Stub)` maps to Backend; a real runtime returns Ok), it is
        // never PeerRejected. The swap and field resets happen first either way.
        let res = e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            None,
            Some(Box::new(near)),
        ));
        assert!(
            !matches!(res, Err(EngineError::PeerRejected(_))),
            "got {res:?}"
        );
        assert!(e.active.is_none());
        assert_eq!(e.position, 0);
        assert!(Arc::ptr_eq(&down_before, e.downstream.as_ref().unwrap()));

        // The new stream is live: bytes sent via the engine's client arrive on
        // the far end of the stream passed to reattach_streams.
        e.downstream
            .as_ref()
            .unwrap()
            .lock()
            .await
            .send_raw(b"ping")
            .await
            .unwrap();
        let mut buf = [0u8; 4];
        far.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"ping");
    }

    /// What the structured-output link state learned belongs to one stream:
    /// replacing the upstream forgets the last mask decoded from it and the
    /// late ack owed to it; replacing the downstream forgets the evidence, the
    /// latch, the owed reply and the last mask sent. A kept side keeps its own.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_forgets_the_mask_state_of_a_replaced_link() {
        let mut e = stub_gemma4(false, false); // relay: both links
        let dirty = |e: &mut Gemma4Engine| {
            e.mask_recv.commit(&[1, 2]);
            e.owed_late_ack = OwedLateAck::Proven;
            e.mask_latch.trip(std::time::Instant::now());
            e.mask_latch.reply_owed = true;
            e.mask_send.record(0, &[3, 4]);
            e.below_masks = true;
            e.control_acks_owed
                .store(2, std::sync::atomic::Ordering::SeqCst);
        };
        dirty(&mut e);

        let (_up_far, near) = tokio::io::duplex(1 << 16);
        let _ = e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(near)),
            None,
        ));
        assert!(
            e.mask_recv.last().is_none(),
            "no mask decoded on the fresh upstream"
        );
        assert_eq!(
            e.owed_late_ack,
            OwedLateAck::Nothing,
            "nothing owed upstream"
        );
        assert!(
            e.mask_latch.since.is_some(),
            "the kept downstream keeps its latch"
        );
        assert!(
            e.mask_latch.reply_owed,
            "the kept downstream still owes its reply"
        );
        assert!(
            !e.mask_send.is_empty(),
            "the kept downstream's peer keeps its mask"
        );
        assert!(e.below_masks, "the kept chain below keeps its evidence");
        assert_eq!(
            e.control_acks_owed
                .load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the kept downstream still owes its acks"
        );

        dirty(&mut e);
        let (_up_far, up) = tokio::io::duplex(1 << 16);
        let (_down_far, down) = tokio::io::duplex(1 << 16);
        let _ = e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up)),
            Some(Box::new(down)),
        ));
        assert!(e.mask_latch.since.is_none(), "the old peer's latch is gone");
        assert!(
            !e.mask_latch.reply_owed,
            "the fresh downstream owes no reply"
        );
        assert!(
            !e.mask_latch.evidence,
            "the fresh downstream has proved nothing"
        );
        assert!(
            e.mask_send.is_empty(),
            "the fresh peer has no mask to repeat"
        );
        assert!(
            !e.below_masks,
            "the fresh chain below has acknowledged nothing"
        );
        assert_eq!(
            e.control_acks_owed
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "the fresh downstream owes no control ack"
        );
    }

    /// M2: keeping a downstream that can no longer carry frames is refused
    /// before anything is swapped; keeping a live one is fine.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_refuses_keeping_a_dead_downstream() {
        let mut e = stub_gemma4(false, false); // relay: both links
        e.downstream.as_ref().unwrap().lock().await.close().await;
        let (_far, near) = tokio::io::duplex(1 << 16);
        let res = e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(near)),
            None,
        ));
        assert!(
            matches!(&res, Err(EngineError::PeerRejected(m)) if m.contains("kept downstream link is dead")),
            "got {res:?}"
        );
        let mut e = stub_gemma4(false, false);
        let (_far, near) = tokio::io::duplex(1 << 16);
        let res = e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(near)),
            None,
        ));
        assert!(
            !matches!(res, Err(EngineError::PeerRejected(_))),
            "a live downstream may be kept, got {res:?}"
        );
    }

    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn reattach_streams_swaps_upstream_live() {
        use tokio::io::AsyncWriteExt;
        let mut e = stub_gemma4(false, true); // tail: upstream only
        let (mut far, near) = tokio::io::duplex(1 << 16);
        let res = e.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(near)),
            None,
        ));
        // Past validation: never PeerRejected (see the downstream test above).
        assert!(
            !matches!(res, Err(EngineError::PeerRejected(_))),
            "got {res:?}"
        );
        far.write_all(b"pong").await.unwrap();
        let got = e
            .upstream
            .as_ref()
            .unwrap()
            .lock()
            .await
            .recv_raw(4)
            .await
            .unwrap();
        assert_eq!(got, b"pong");
    }

    /// Send the frames of one decode step to a relay. Position 5 continues a
    /// sequence, so the relay scrubs nothing and reaches its (stub) inference.
    #[cfg(not(feature = "openvino"))]
    async fn send_decode_frames(prev: &mut ActivationClient) {
        let hidden = WireTensor::new(WireDType::F32, [1, 1, 4], vec![0; 16]);
        prev.send(&encode_wire_position(5)).await.unwrap();
        prev.send(&hidden).await.unwrap();
        prev.send(&encode_cross_kv_header(1, &[])).await.unwrap();
    }

    /// A relay whose injected downstream died must not leave the previous stage
    /// waiting for a token. The stub runtime fails before the downstream hop,
    /// so the test marks the downstream dead first, and the step error is one
    /// that is not connection-fatal. The next step must be, to park the relay.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dead_injected_downstream_closes_the_upstream_too() {
        let mut e = stub_gemma4(false, false);
        let (up_near, up_far) = tokio::io::duplex(1 << 16);
        e.upstream = Some(Arc::new(tokio::sync::Mutex::new(
            ActivationServer::from_stream(Box::new(up_near)),
        )));
        let mut prev = ActivationClient::from_stream(Box::new(up_far));
        // The far end of the stub's downstream is already dropped.
        let down = e.downstream.clone().unwrap();
        assert!(down.lock().await.recv().await.is_err());
        assert!(!down.lock().await.is_connected());
        assert!(down.lock().await.holds_stream());

        send_decode_frames(&mut prev).await;
        let err = e.step().unwrap_err();
        assert!(!err.is_connection_fatal(), "got {err:?}");
        let eof = tokio::time::timeout(Duration::from_secs(5), prev.recv())
            .await
            .expect("the previous stage sees EOF at once");
        assert!(
            matches!(eof, Err(cascadia_transport::TransportError::SocketClosed)),
            "no frame expected, got {eof:?}"
        );
        assert!(!down.lock().await.holds_stream());

        let err = e.step().unwrap_err();
        assert!(err.is_connection_fatal(), "the relay parks, got {err:?}");
    }

    /// A dead upstream must not cost a healthy downstream: a re-attach may keep it.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dead_injected_upstream_keeps_the_downstream_open() {
        // The far end of the stub's upstream is already dropped.
        let mut e = stub_gemma4(false, false);
        let (down_near, down_far) = tokio::io::duplex(1 << 16);
        e.downstream = Some(Arc::new(tokio::sync::Mutex::new(
            ActivationClient::from_stream(Box::new(down_near)),
        )));
        let mut next = ActivationServer::from_stream(Box::new(down_far));

        let err = e.step().unwrap_err();
        assert!(err.is_connection_fatal(), "got {err:?}");
        assert!(e.downstream.as_ref().unwrap().lock().await.is_connected());
        assert!(
            tokio::time::timeout(Duration::from_millis(200), next.recv())
                .await
                .is_err(),
            "the next stage sees neither a frame nor EOF"
        );
    }

    /// TCP links are left to the process exit, as before.
    #[cfg(not(feature = "openvino"))]
    #[tokio::test(flavor = "multi_thread")]
    async fn a_dead_tcp_downstream_leaves_the_tcp_upstream_open() {
        let mut e = stub_gemma4(false, false);
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let mut prev = ActivationClient::new("127.0.0.1", server.port());
        let (accepted, connected) = tokio::join!(server.accept(), prev.connect());
        accepted.unwrap();
        connected.unwrap();
        e.upstream = Some(Arc::new(tokio::sync::Mutex::new(server)));
        let (mut down, _peer) = connected_pair().await;
        down.close().await;
        e.downstream = Some(Arc::new(tokio::sync::Mutex::new(down)));

        send_decode_frames(&mut prev).await;
        assert!(e.step().is_err());
        assert!(e.upstream.as_ref().unwrap().lock().await.is_connected());
    }

    // ---- structured output (grammar-masked picks) ----

    /// A control byte JSON never allows: the raw argmax the mask must reject.
    const BAD: u8 = 0x01;
    const OK_ENUM: &str = r#"{"type":"string","enum":["ok"]}"#;

    fn json_spec(body: &str) -> cascadia_types::GrammarSpec {
        cascadia_types::GrammarSpec::json_schema(body)
    }

    fn ok_grammar() -> CompiledGrammar {
        GrammarFactory::single_byte_for_tests()
            .compile(&json_spec(OK_ENUM))
            .unwrap()
    }

    fn seed(s: &str) -> Vec<i64> {
        s.bytes().map(i64::from).collect()
    }

    /// A one-row logits output peaking on `BAD`, with `t` as the runner-up.
    fn bad_then(width: usize, t: u32) -> (Vec<f32>, Vec<usize>) {
        let mut r = vec![0.0f32; width];
        r[BAD as usize] = 10.0;
        r[t as usize] = 5.0;
        (r, vec![1, 1, width])
    }

    #[test]
    fn plain_pick_is_the_unmasked_argmax() {
        let (row, shape) = bad_then(300, b'"' as u32);
        assert_eq!(pick_next_token(&row, &shape, None).unwrap(), BAD as i32);
        assert_eq!(
            pick_next_token(&row, &shape, None).unwrap(),
            argmax_logits(&row, &shape).unwrap()
        );
    }

    #[test]
    fn masked_pick_takes_the_best_allowed_token_of_the_last_row() {
        let mut mask = start_grammar(&ok_grammar(), &[]).unwrap();
        // Two rows: the earlier one is a prompt position and is never read.
        let mut logits = vec![0.0f32; 600];
        logits[b'"' as usize] = 20.0;
        logits[300 + BAD as usize] = 10.0;
        logits[300 + b'"' as usize] = 5.0;
        let shape = [1, 2, 300];
        assert_eq!(
            pick_next_token(&logits, &shape, Some(&mut mask)).unwrap(),
            b'"' as i32
        );
    }

    #[test]
    fn only_the_last_prefill_span_is_masked() {
        let mut mask = start_grammar(&ok_grammar(), &[]).unwrap();
        let mut masked = Vec::new();
        // 7 tokens in spans of 3: [0,3) [3,6) [6,7).
        let tok = fold_prefill(7, 3, 7, Some(&mut mask), |span, m| {
            masked.push((span.clone(), m.is_some()));
            let (row, shape) = bad_then(300, b'"' as u32);
            pick_next_token(&row, &shape, m)
        })
        .unwrap();
        assert_eq!(
            masked,
            vec![(0..3, false), (3..6, false), (6..7, true)],
            "earlier spans' picks are discarded and must not be masked"
        );
        assert_eq!(tok, b'"' as i32);
    }

    #[test]
    fn prefill_spans_fold_the_seed_and_mask_only_the_last() {
        let mut masked = Vec::new();
        // 4 prompt tokens in one span, then a 2-token seed at T=1.
        let mut mask = start_grammar(&ok_grammar(), &[]).unwrap();
        fold_prefill(6, usize::MAX, 4, Some(&mut mask), |span, m| {
            masked.push((span, m.is_some()));
            Ok(0)
        })
        .unwrap();
        assert_eq!(masked, vec![(0..4, false), (4..5, false), (5..6, true)]);
    }

    #[test]
    fn prefill_without_a_grammar_passes_no_mask() {
        let mut seen = Vec::new();
        let tok = fold_prefill(5, 2, 5, None, |span, m| {
            seen.push(m.is_some());
            Ok(span.end as i32)
        })
        .unwrap();
        assert_eq!(seen, vec![false, false, false]);
        assert_eq!(tok, 5);
    }

    #[test]
    fn a_dead_end_is_an_error_not_an_unmasked_pick() {
        let mut mask = start_grammar(&ok_grammar(), &[]).unwrap();
        // A row narrower than any allowed token: nothing in it is allowed.
        let row = vec![10.0f32; 4];
        let err = pick_next_token(&row, &[1, 1, 4], Some(&mut mask)).unwrap_err();
        assert!(matches!(err, EngineError::Backend(_)), "{err:?}");
    }

    #[test]
    fn a_grammar_finish_on_the_last_allowed_token_is_stop() {
        // `"ok` replayed; the closing quote both finishes the JSON and reaches max_tokens.
        let mut mask = start_grammar(&ok_grammar(), &seed("\"ok")).unwrap();
        mask.accept(b'"' as u32).unwrap();
        assert!(mask.finished());
        assert_eq!(
            step_end(4, 4, false, mask.finished()),
            Some(FinishReason::Stop)
        );
        let c = final_chunk("t".into(), b'"' as i64, "\"".into(), 3, true);
        assert_eq!(c.finish_reason, Some(FinishReason::Stop));
    }

    #[test]
    fn step_end_without_a_grammar_is_unchanged() {
        assert_eq!(step_end(3, 4, false, false), None);
        assert_eq!(step_end(4, 4, false, false), Some(FinishReason::Length));
        assert_eq!(step_end(2, 4, true, false), Some(FinishReason::Stop));
        assert_eq!(step_end(4, 4, true, false), Some(FinishReason::Stop));
    }

    #[test]
    fn a_grammar_task_on_the_budget_without_a_finish_is_length() {
        assert_eq!(step_end(4, 4, false, false), Some(FinishReason::Length));
        assert_eq!(step_end(2, 4, false, true), Some(FinishReason::Stop));
    }

    #[test]
    fn a_rejected_token_is_an_error() {
        let mut mask = start_grammar(&ok_grammar(), &[]).unwrap();
        assert!(mask.accept(BAD as u32).is_err());
    }

    fn active_task(grammar: Option<GrammarMask>) -> ActiveTask {
        ActiveTask {
            task: GenerationTask::new("t1", "p"),
            prompt_ids: vec![1, 2],
            generated: Vec::new(),
            last_text: String::new(),
            prefilled: true,
            last_token: 0,
            resume_seed_len: 0,
            warm_prefix: 0,
            started: std::time::Instant::now(),
            t_alpha_compute: std::time::Duration::ZERO,
            t_wire: std::time::Duration::ZERO,
            kv_seq: 0,
            grammar,
        }
    }

    #[test]
    fn a_decode_step_row_is_masked_and_only_the_last_prefill_span() {
        let mut mask = start_grammar(&ok_grammar(), &[]).unwrap();
        // Decode: one token, always the next generated one.
        assert!(step_mask(Some(&mut mask), false, 1, 1).is_some());
        // Prefill: only the span that ends the prompt.
        assert!(step_mask(Some(&mut mask), true, 3, 7).is_none());
        assert!(step_mask(Some(&mut mask), true, 7, 7).is_some());
        // No grammar: never.
        assert!(step_mask(None, false, 1, 1).is_none());
        assert!(step_mask(None, true, 7, 7).is_none());
    }

    #[test]
    fn a_rejected_token_clears_the_active_task_and_names_it() {
        let mut active = Some(active_task(Some(
            start_grammar(&ok_grammar(), &[]).unwrap(),
        )));
        let err = advance_grammar(&mut active, BAD as i32).unwrap_err();
        assert!(active.is_none(), "a rejected token must end the task");
        assert!(
            matches!(&err, EngineError::Task { task_id, .. } if task_id == "t1"),
            "{err:?}"
        );
        // An allowed token keeps it; a task without a grammar is untouched.
        let mut active = Some(active_task(Some(
            start_grammar(&ok_grammar(), &[]).unwrap(),
        )));
        assert!(!advance_grammar(&mut active, b'"' as i32).unwrap());
        assert!(active.is_some());
        let mut plain = Some(active_task(None));
        assert!(!advance_grammar(&mut plain, BAD as i32).unwrap());
        assert!(plain.is_some());
    }

    /// A matcher in llguidance's error state, as one is after a token commit
    /// or a mask ran past a parser limit: every later mask and commit fails.
    fn failed_mask() -> GrammarMask {
        let mut m = start_grammar(&ok_grammar(), &[]).unwrap();
        assert!(m.accept(BAD as u32).is_err());
        m
    }

    /// A best-effort grammar that fails at run time (a token commit) is
    /// dropped, counted as too complex, and the task runs on with the token
    /// it picked; a strict one ends the task, as before.
    #[test]
    fn a_best_effort_grammar_that_fails_mid_task_is_dropped_and_the_task_runs_on() {
        let count = || {
            cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
                .with_label_values(&[cascadia_metrics::UnenforcedReason::TooComplex.as_str()])
                .get()
        };
        let before = count();
        let mut soft = active_task(Some(failed_mask()));
        soft.task.grammar = Some(cascadia_types::GrammarSpec::best_effort_json_schema(
            OK_ENUM,
        ));
        let dropped = soft.task.grammar_dropped.clone();
        let mut active = Some(soft);
        assert!(!advance_grammar(&mut active, b'"' as i32).unwrap());
        let a = active.as_ref().expect("the task runs on");
        assert!(a.grammar.is_none() && a.task.grammar.is_none());
        assert!(dropped.get());
        assert!(count() > before);

        let mut strict = active_task(Some(failed_mask()));
        strict.task.grammar = Some(json_spec(OK_ENUM));
        let mut active = Some(strict);
        assert!(advance_grammar(&mut active, b'"' as i32).is_err());
        assert!(active.is_none());
    }

    #[test]
    fn a_structured_output_failure_does_not_start_a_step_failure_streak() {
        let mut limiter = StepWarnLimiter::default();
        let mut grammar = StepWarnLimiter::default();
        let now = std::time::Instant::now();
        let e = EngineError::Backend("grammar: no token of the logits row is allowed".into());
        report_step_error(
            &mut limiter,
            &mut grammar,
            Some(GrammarFailure::DeadEnd),
            &e,
            now,
        );
        report_step_error(
            &mut limiter,
            &mut grammar,
            Some(GrammarFailure::Rejected),
            &e,
            now,
        );
        // The next real failure is still the first of a streak (logged in full).
        assert!(matches!(limiter.on_failure(now), Some(StepWarn::First)));
        // A real failure does count.
        let mut limiter = StepWarnLimiter::default();
        let mut grammar = StepWarnLimiter::default();
        report_step_error(&mut limiter, &mut grammar, None, &e, now);
        assert!(limiter.on_failure(now).is_none());
        assert!(matches!(grammar.on_failure(now), Some(StepWarn::First)));
    }

    #[test]
    fn structured_output_failure_warnings_are_rate_limited() {
        let mut limiter = StepWarnLimiter::default();
        let mut grammar = StepWarnLimiter::default();
        let now = std::time::Instant::now();
        let e = EngineError::Backend("x".into());
        report_step_error(
            &mut limiter,
            &mut grammar,
            Some(GrammarFailure::DeadEnd),
            &e,
            now,
        );
        // Within the interval a further one is suppressed, not logged.
        assert!(grammar.on_failure(now).is_none());
    }

    #[test]
    fn only_a_mask_that_allows_nothing_is_a_dead_end() {
        let mut mask = start_grammar(&ok_grammar(), &[]).unwrap();
        // A malformed logits output (zero last dim): the stage's own failure.
        let (_, kind) = pick_tagged(&[], &[1, 1, 0], Some(&mut mask)).unwrap_err();
        assert_eq!(kind, None);
        let (_, kind) = pick_tagged(&[1.0; 4], &[1, 1, 8], Some(&mut mask)).unwrap_err();
        assert_eq!(kind, None);
        // Nothing in the row allowed: a dead end.
        let (_, kind) = pick_tagged(&[10.0; 4], &[1, 1, 4], Some(&mut mask)).unwrap_err();
        assert_eq!(kind, Some(GrammarFailure::DeadEnd));
        // Without a mask, nothing is tagged.
        let (_, kind) = pick_tagged(&[], &[1, 1, 0], None).unwrap_err();
        assert_eq!(kind, None);
    }

    #[test]
    fn single_stage_compiles_at_submit_and_reports_bad_schemas_and_missing_factories() {
        let factory = Ok(GrammarFactory::single_byte_for_tests());
        let good = GenerationTask::new("t", "p").with_grammar(json_spec(OK_ENUM));
        assert!(compile_task_grammar(&factory, &good).unwrap().is_some());
        let bad = GenerationTask::new("t", "p").with_grammar(json_spec(r#"{"type":42}"#));
        assert!(matches!(
            compile_task_grammar(&factory, &bad),
            Err(EngineError::InvalidConfig(_))
        ));
        let none: Result<GrammarFactory, String> = Err("no tokenizer".into());
        match compile_task_grammar(&none, &good) {
            Err(EngineError::InvalidConfig(m)) => assert_eq!(
                m,
                "structured output is not available for this model: no tokenizer"
            ),
            other => panic!("{:?}", other.map(|g| g.is_some())),
        }
    }

    // -------- structured output on the stage wire --------

    use cascadia_transport::TransportError;

    fn ok_words() -> Vec<u32> {
        let mut m = start_grammar(&ok_grammar(), &[]).unwrap();
        mask_words(&mut m, GrammarFactory::single_byte_for_tests().mask_width()).unwrap()
    }

    /// A one-row logits output peaking on `BAD`, `"` the runner-up: the masked
    /// pick of the `"ok"` enum's first token is `"`.
    fn tail_row() -> (Vec<f32>, Vec<usize>) {
        bad_then(300, b'"' as u32)
    }

    fn sample_hidden() -> (Vec<f32>, [usize; 3]) {
        ((0..8).map(|i| i as f32 * 0.25 - 1.0).collect(), [1, 2, 4])
    }

    /// Cross-KV header entries `(tag, start row)` and their frames.
    fn sample_cross() -> (Vec<(i64, i64)>, Vec<WireTensor>) {
        let f = |v: f32| WireTensor::new(WireDType::F32, [1, 1, 2], f32_to_bytes(&[v, v]));
        (vec![(10, 0), (11, 0)], vec![f(1.0), f(2.0)])
    }

    fn step_bytes(frames: &[&WireTensor]) -> Vec<u8> {
        let mut out = Vec::new();
        let write = async {
            for f in frames {
                cascadia_transport::send_tensor(&mut out, f).await.unwrap();
            }
        };
        // The send arms a write deadline, which needs a Tokio timer: inside an
        // async test the test's own; otherwise a small one here. A Vec sink
        // never waits, so blocking on it inside an async test is fine.
        match tokio::runtime::Handle::try_current() {
            Ok(_) => futures::executor::block_on(write),
            Err(_) => tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .unwrap()
                .block_on(write),
        }
        out
    }

    /// [`masked_round`] on a link with no owed reply and no evidence.
    async fn unproven_round(
        g: &mut ActivationClient,
        frames: &mut StepFrames,
        budget: Duration,
        owed: &std::sync::atomic::AtomicU32,
        cache: &mut MaskSendCache,
    ) -> (MaskedWait, bool) {
        masked_round(g, frames, budget, owed, cache, &mut false, false).await
    }

    /// [`probe_round`] on a link with no owed reply.
    async fn unowed_probe_round(
        g: &mut ActivationClient,
        frames: StepFrames,
        budget: Duration,
        owed: &std::sync::atomic::AtomicU32,
    ) -> (MaskedWait, bool) {
        probe_round(g, frames, budget, owed, &mut false).await
    }

    /// [`drain_late_replies`] on a link with no owed reply.
    async fn drain_unowed(
        g: &mut ActivationClient,
        owed: &std::sync::atomic::AtomicU32,
    ) -> EngineResult<bool> {
        drain_late_replies(g, owed, &mut false).await
    }

    async fn link() -> (ActivationServer, ActivationClient) {
        let mut server = ActivationServer::new("127.0.0.1", 0);
        server.start().await.unwrap();
        let mut client = ActivationClient::new("127.0.0.1", server.port());
        let (a, c) = tokio::join!(server.accept(), client.connect());
        a.unwrap();
        c.unwrap();
        (server, client)
    }

    async fn send_sample_step(
        g: &mut ActivationClient,
        position: i64,
        mask: Option<&[u32]>,
    ) -> (Vec<f32>, [usize; 3]) {
        let (hidden, shape) = sample_hidden();
        let (tags, cross) = sample_cross();
        let hid = encode_hidden_frame(&hidden, shape, mask).unwrap();
        send_step(
            g,
            &encode_wire_position(position),
            &hid,
            &encode_cross_kv_header(0, &tags),
            &cross,
        )
        .await
        .unwrap();
        (hidden, shape)
    }

    /// The relay stage's step read before masks existed, kept verbatim as the
    /// stand-in for an older stage: what it does with a masked step is what a
    /// deployed older build does.
    async fn old_stage_read(
        g: &mut ActivationServer,
        consumes: usize,
    ) -> EngineResult<(Vec<f32>, [usize; 3], i64)> {
        let be = |e: TransportError| EngineError::Backend(e.to_string());
        let pos_t = g.recv().await.map_err(be)?.0;
        let hid_t = g.recv_reply().await.map_err(be)?.0;
        let header_t = g.recv_reply().await.map_err(be)?.0;
        let position = decode_wire_position(&pos_t)?;
        let (_, tags) = decode_cross_kv_header(&header_t)?;
        let n = tags.len();
        if n != consumes {
            return Err(EngineError::Backend("cross-KV count mismatch".into()));
        }
        let mut ext = Vec::with_capacity(n);
        for _ in 0..n {
            ext.push(g.recv_reply().await.map_err(be)?.0);
        }
        for ((tag, _), wt) in tags.iter().zip(ext.iter()) {
            if wt.dtype != WireDType::F32 {
                return Err(EngineError::Backend(format!(
                    "cross-KV frame (tag {tag}) has dtype {:?}, expected F32",
                    wt.dtype
                )));
            }
        }
        let shape = [
            hid_t.shape[0] as usize,
            hid_t.shape[1] as usize,
            hid_t.shape[2] as usize,
        ];
        let floats = match hid_t.dtype {
            WireDType::F32 => hid_t
                .data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            WireDType::F16 => f16_bytes_to_f32(&hid_t.data),
            other => {
                return Err(EngineError::Backend(format!(
                    "unexpected upstream hidden dtype {other:?}"
                )))
            }
        };
        Ok((floats, shape, position))
    }

    /// One relay-stage step read the way the engine reads it.
    async fn new_stage_read(g: &mut ActivationServer, consumes: usize) -> (HiddenIn, i64) {
        let pos_t = g.recv().await.unwrap().0;
        let (hid, _tags, _frames) = recv_step_frames(g, consumes).await.unwrap();
        (
            decode_hidden_frame(&hid).unwrap(),
            decode_wire_position(&pos_t).unwrap(),
        )
    }

    /// The tail's masked step (`step_last`, the model replaced by `tail_row`).
    async fn new_tail_step(up: &mut ActivationServer) {
        let (hidden_in, _) = new_stage_read(up, 2).await;
        let reply = match hidden_in {
            HiddenIn::Masked { words, .. } => {
                let (row, shape) = tail_row();
                let (reply, err) = tail_masked_reply(Ok((row, shape)), &words);
                assert!(err.is_none());
                reply
            }
            HiddenIn::BadMask(_) => StageReply::Nack,
            other => panic!("expected a masked step, got {other:?}"),
        };
        up.send(&encode_masked_reply(reply)).await.unwrap();
    }

    /// The middle's masked step (`step_middle`, the model an identity).
    async fn new_middle_step(
        up: &mut ActivationServer,
        down: &mut ActivationClient,
        budget: Duration,
    ) {
        let pos_t = up.recv().await.unwrap().0;
        let (hid, (seq, tags), frames) = recv_step_frames(up, 2).await.unwrap();
        let HiddenIn::Masked {
            floats,
            shape,
            words,
        } = decode_hidden_frame(&hid).unwrap()
        else {
            panic!("expected a masked step")
        };
        let prepared = encode_hidden_frame(&floats, shape, Some(&words)).map(|hid| StepFrames {
            pos: pos_t,
            hid,
            header: encode_cross_kv_header(seq, &tags),
            cross: frames,
            mask: Some(words),
        });
        let (reply, err, _) = middle_masked_step(
            down,
            prepared,
            budget,
            &Default::default(),
            &mut MaskSendCache::default(),
            &mut false,
            &mut false,
        )
        .await;
        up.send(&encode_masked_reply(reply)).await.unwrap();
        assert!(err.is_none());
    }

    #[test]
    fn plain_step_frames_are_byte_identical_to_the_base_encoding() {
        // Bytes of the frames before masks existed: 20-byte big-endian header
        // (payload len, dtype, shape) then the little-endian payload.
        let hid = encode_hidden_frame(&[1.0, -2.0], [1, 1, 2], None).unwrap();
        assert_eq!(
            step_bytes(&[&hid]),
            [
                0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, //
                0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0xc0,
            ]
        );
        assert_eq!(
            step_bytes(&[&encode_token_reply(7)]),
            [0, 0, 0, 4, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 7, 0, 0, 0]
        );
        assert_eq!(
            step_bytes(&[&encode_wire_position(5)]),
            [0, 0, 0, 8, 0, 0, 0, 4, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 5, 0, 0, 0, 0, 0, 0, 0]
        );
        // The plain hidden frame is exactly the old construction.
        let (hidden, shape) = sample_hidden();
        assert_eq!(
            encode_hidden_frame(&hidden, shape, None).unwrap(),
            WireTensor::new(WireDType::F32, [1, 2, 4], f32_to_bytes(&hidden))
        );
        // A plain reply decodes as the first four bytes, as before.
        assert_eq!(
            decode_stage_reply(&encode_token_reply(7)).unwrap(),
            StageReply::Plain(7)
        );
        assert!(
            decode_stage_reply(&WireTensor::new(WireDType::I8, [1, 1, 2], vec![1, 2])).is_err()
        );
    }

    #[tokio::test]
    async fn a_plain_step_on_the_wire_is_the_base_byte_stream() {
        let (mut server, mut client) = link().await;
        let (hidden, shape) = sample_hidden();
        let (tags, cross) = sample_cross();
        let pos = encode_wire_position(3);
        let hid = WireTensor::new(WireDType::F32, [1, 2, 4], f32_to_bytes(&hidden));
        let header = encode_cross_kv_header(0, &tags);
        let expected = step_bytes(&[&pos, &hid, &header, &cross[0], &cross[1]]);
        send_sample_step(&mut client, 3, None).await;
        let got = server.recv_raw(expected.len()).await.unwrap();
        assert_eq!(got, expected);
        let _ = shape;
    }

    #[test]
    fn a_masked_hidden_frame_round_trips_for_any_hidden_width() {
        let words = ok_words();
        assert_eq!(words.len(), 262usize.div_ceil(32));
        for h in [1usize, 2, 3, 4, 9, 10, 300] {
            let n = 3;
            let hidden: Vec<f32> = (0..n * h).map(|i| i as f32 * 0.5 - 7.25).collect();
            let t = encode_hidden_frame(&hidden, [1, n, h], Some(&words)).unwrap();
            let r = (words.len() + 1).div_ceil(h);
            assert_eq!(t.dtype, WireDType::I32);
            assert_eq!(t.shape, [1, (n + r) as u32, h as u32], "h={h}");
            assert_eq!(
                decode_hidden_frame(&t).unwrap(),
                HiddenIn::Masked {
                    floats: hidden.clone(),
                    shape: [1, n, h],
                    words: words.clone()
                },
                "h={h}"
            );
        }
    }

    #[test]
    fn the_head_mask_is_the_grammar_mask_bit_for_bit() {
        let width = GrammarFactory::single_byte_for_tests().mask_width();
        let words = ok_words();
        let mut m = start_grammar(&ok_grammar(), &[]).unwrap();
        for tok in 0..width {
            let bit = words[tok / 32] >> (tok % 32) & 1 == 1;
            assert_eq!(bit, m.allowed(tok as u32), "token {tok}");
        }
        // A grammar that allows nothing is a dead end at the head, before any frame.
        let mut m = start_grammar(&ok_grammar(), &[]).unwrap();
        let _ = m.accept(BAD as u32);
        assert!(mask_words(&mut m, width).is_err());
    }

    /// The head's encoder reads the allowed set from the matcher, not from
    /// `apply` on a zero row; the words are unchanged.
    #[test]
    fn the_head_mask_equals_the_apply_readback() {
        let width = GrammarFactory::single_byte_for_tests().mask_width();
        for done in ["", "\"", "\"o", "\"ok\""] {
            let mut m = start_grammar(&ok_grammar(), &seed(done)).unwrap();
            let want = crate::structured::words_via_apply(&mut m, width).unwrap();
            assert_eq!(mask_words(&mut m, width).unwrap(), want, "after {done:?}");
        }
    }

    /// An all `-inf` (or NaN) row whose last index is the disallowed EOS:
    /// the head's and the tail's picks are the lowest allowed token.
    #[test]
    fn an_all_neg_inf_row_never_picks_a_disallowed_eos() {
        let width = GrammarFactory::single_byte_for_tests().mask_width();
        let eos = width as u32 - 1;
        let shape = [1, 1, width];
        let mut m = start_grammar(&ok_grammar(), &[]).unwrap();
        assert!(!m.allowed(eos));
        let words = mask_words(&mut m, width).unwrap();
        for fill in [f32::NEG_INFINITY, f32::NAN] {
            let row = vec![fill; width];
            assert_eq!(
                pick_next_token(&row, &shape, Some(&mut m)).unwrap(),
                b'"' as i32
            );
            assert_eq!(tail_masked_pick(&row, &shape, &words).unwrap(), b'"' as i32);
        }
    }

    #[test]
    fn the_tail_masks_its_row_and_nacks_what_it_cannot_serve() {
        let words = ok_words();
        let (row, shape) = tail_row();
        assert_eq!(argmax_logits(&row, &shape).unwrap(), BAD as i32);
        assert_eq!(tail_masked_pick(&row, &shape, &words).unwrap(), b'"' as i32);
        // Words wider than the tail's logits row: tokens past the row are
        // simply not allowed, as on the other engines' tails.
        let narrow = vec![1.0f32; 64];
        assert_eq!(
            tail_masked_pick(&narrow, &[1, 1, 64], &words).unwrap(),
            b'"' as i32
        );
        let err = tail_masked_pick(&narrow[..16], &[1, 1, 16], &words).unwrap_err();
        assert!(err.contains("allows no token"), "{err}");
        // Nothing allowed in the row.
        assert!(tail_masked_pick(&row, &shape, &[0; 9]).is_err());
        // A padded row (wider than the mask): the excess is masked.
        let mut padded = vec![0.0f32; 400];
        padded[350] = 99.0;
        padded[b'"' as usize] = 1.0;
        assert_eq!(
            tail_masked_pick(&padded, &[1, 1, 400], &words).unwrap(),
            b'"' as i32
        );
    }

    #[test]
    fn a_malformed_masked_frame_is_nacked_not_read_as_hidden() {
        let words = ok_words();
        let (hidden, shape) = sample_hidden();
        let good = encode_hidden_frame(&hidden, shape, Some(&words)).unwrap();
        let mut zero_w = good.clone();
        let len = zero_w.data.len();
        zero_w.data[len - 4..].copy_from_slice(&0i32.to_le_bytes());
        let mut huge_w = good.clone();
        huge_w.data[len - 4..].copy_from_slice(&10_000i32.to_le_bytes());
        let mut dirty_pad = good.clone();
        dirty_pad.data[len - 8..len - 4].copy_from_slice(&1i32.to_le_bytes());
        for t in [zero_w, huge_w, dirty_pad] {
            assert!(
                matches!(decode_hidden_frame(&t).unwrap(), HiddenIn::BadMask(_)),
                "{:?}",
                t.shape
            );
        }
    }

    #[test]
    fn masked_replies_round_trip() {
        for r in [
            StageReply::Token(42),
            StageReply::Nack,
            StageReply::NotAcked,
        ] {
            let t = encode_masked_reply(r);
            assert_eq!((t.dtype, t.shape), (WireDType::I32, [1, 1, 2]));
            assert_eq!(decode_stage_reply(&t).unwrap(), r);
        }
        let ack = encode_masked_reply(StageReply::Token(42));
        assert_eq!(&ack.data[4..], &MASK_ACK.to_le_bytes());
        // An unknown second lane is an error, never a token.
        let odd = WireTensor::new(WireDType::I32, [1, 1, 2], i64_to_bytes(&[7]));
        assert!(decode_stage_reply(&odd).is_err());
    }

    #[test]
    fn an_unacknowledged_masked_step_fails_with_the_upgrade_error_and_latches() {
        let t0 = std::time::Instant::now();
        let sec = Duration::from_secs(1);
        let mut latch = MaskLatch::default();
        assert!(latch.refusal(t0).is_ok());
        let (e, kind) =
            head_masked_token(MaskedWait::Unacked("no reply".into()), &mut latch, t0).unwrap_err();
        assert!(
            matches!(&e, EngineError::Backend(m) if m.contains(UPGRADE_EVERY_STAGE)),
            "{e}"
        );
        assert_eq!(kind, Some(GrammarFailure::Upgrade));
        // Later structured-output tasks fail at once with the upgrade message.
        match latch.refusal(t0 + sec) {
            Err(EngineError::Backend(m)) => assert_eq!(m, UPGRADE_EVERY_STAGE),
            other => panic!("{other:?}"),
        }
        assert!(latch.refusal(t0 + MASK_LATCH_REPROBE - sec).is_err());
        // Re-probed after the latch period.
        assert!(latch.refusal(t0 + MASK_LATCH_REPROBE).is_ok());
        assert!(latch.refusal(t0 + MASK_LATCH_REPROBE + sec).is_ok());
        // A late acknowledged reply clears it.
        latch.trip(t0);
        latch.clear();
        assert!(latch.refusal(t0 + sec).is_ok());
        // An acknowledged NACK is a failed step, not an old stage: no latch.
        let mut latch = MaskLatch::default();
        let (_, kind) = head_masked_token(MaskedWait::Nack, &mut latch, t0).unwrap_err();
        assert_eq!(kind, Some(GrammarFailure::Nack));
        assert!(latch.refusal(t0 + sec).is_ok());
        // A link failure is the step's own error, logged as one.
        let (_, kind) = head_masked_token(
            MaskedWait::Failed(EngineError::Backend("reset".into())),
            &mut latch,
            t0,
        )
        .unwrap_err();
        assert_eq!(kind, None);
        assert!(latch.refusal(t0 + sec).is_ok());
        assert_eq!(
            head_masked_token(MaskedWait::Token(9), &mut latch, t0).unwrap(),
            9
        );
    }

    /// An acknowledged NACK from below, to a masked step or to a probe: the
    /// retryable step-failed decline, and nothing latched.
    #[test]
    fn an_acknowledged_nack_is_the_step_failed_decline() {
        let now = std::time::Instant::now();
        let mut latch = MaskLatch::default();
        let (e, kind) = head_probe_verdict(MaskedWait::Nack, &mut latch, now).unwrap_err();
        assert!(
            matches!(&e, EngineError::Backend(m) if m == STAGE_STEP_FAILED_MESSAGE),
            "{e}"
        );
        assert_eq!(kind, Some(GrammarFailure::Nack));
        let (e, _) = head_masked_token(MaskedWait::Nack, &mut latch, now).unwrap_err();
        assert!(
            matches!(&e, EngineError::Backend(m) if m == STAGE_STEP_FAILED_MESSAGE),
            "{e}"
        );
        assert!(latch.refusal(now).is_ok(), "nothing latched");
    }

    #[tokio::test]
    async fn a_masked_wait_needs_the_acknowledgement() {
        let (mut server, mut client) = link().await;
        let budget = Duration::from_secs(5);
        server.send(&encode_token_reply(BAD as i32)).await.unwrap();
        assert!(matches!(
            wait_masked_reply(&mut client, budget, &Default::default()).await,
            MaskedWait::Unacked(_)
        ));
        server
            .send(&encode_masked_reply(StageReply::NotAcked))
            .await
            .unwrap();
        assert!(matches!(
            wait_masked_reply(&mut client, budget, &Default::default()).await,
            MaskedWait::Unacked(_)
        ));
        server
            .send(&encode_masked_reply(StageReply::Nack))
            .await
            .unwrap();
        assert!(matches!(
            wait_masked_reply(&mut client, budget, &Default::default()).await,
            MaskedWait::Nack
        ));
        server
            .send(&encode_masked_reply(StageReply::Token(34)))
            .await
            .unwrap();
        assert!(matches!(
            wait_masked_reply(&mut client, budget, &Default::default()).await,
            MaskedWait::Token(34)
        ));
    }

    #[tokio::test]
    async fn a_masked_step_round_trips_through_a_new_tail() {
        let (mut server, mut client) = link().await;
        let words = ok_words();
        let tail = tokio::spawn(async move {
            new_tail_step(&mut server).await;
            server
        });
        send_sample_step(&mut client, 0, Some(&words)).await;
        let w = wait_masked_reply(&mut client, Duration::from_secs(5), &Default::default()).await;
        assert!(
            matches!(w, MaskedWait::Token(t) if t == b'"' as i32),
            "{w:?}"
        );
        // The tail decoded the hidden rows intact.
        let mut server = tail.await.unwrap();
        send_sample_step(&mut client, 9, Some(&words)).await;
        let (hidden_in, pos) = new_stage_read(&mut server, 2).await;
        let (hidden, shape) = sample_hidden();
        assert_eq!(pos, 9);
        assert_eq!(
            hidden_in,
            HiddenIn::Masked {
                floats: hidden,
                shape,
                words
            }
        );
    }

    #[tokio::test]
    async fn an_old_stage_reads_every_frame_of_a_masked_step_then_fails() {
        let (mut server, mut client) = link().await;
        let words = ok_words();
        send_sample_step(&mut client, 4, Some(&words)).await;
        send_sample_step(&mut client, 6, None).await;
        let err = old_stage_read(&mut server, 2).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("unexpected upstream hidden dtype I32"),
            "{err}"
        );
        // Still aligned: the next plain step decodes.
        let (floats, shape, pos) = old_stage_read(&mut server, 2).await.unwrap();
        let (hidden, hshape) = sample_hidden();
        assert_eq!((floats, shape, pos), (hidden, hshape, 6));
    }

    #[tokio::test]
    async fn a_masked_step_times_out_on_an_old_tail_and_the_link_survives() {
        let (mut server, mut client) = link().await;
        let words = ok_words();
        send_sample_step(&mut client, 0, Some(&words)).await;
        // The old tail consumes the step and answers nothing.
        assert!(old_stage_read(&mut server, 2).await.is_err());
        let w =
            wait_masked_reply(&mut client, Duration::from_millis(200), &Default::default()).await;
        let mut latch = MaskLatch::default();
        let now = std::time::Instant::now();
        assert!(matches!(&w, MaskedWait::TimedOut(_)), "{w:?}");
        let (e, _) = head_masked_token(w, &mut latch, now).unwrap_err();
        assert!(e.to_string().contains(UPGRADE_EVERY_STAGE));
        assert!(latch.refusal(now).is_err());
        // The socket survived the timeout: a plain request works after it.
        send_sample_step(&mut client, 0, None).await;
        let (_, _, pos) = old_stage_read(&mut server, 2).await.unwrap();
        assert_eq!(pos, 0);
        server.send(&encode_token_reply(17)).await.unwrap();
        assert_eq!(
            wait_plain_reply(&mut client, false, &Default::default())
                .await
                .unwrap(),
            (17, false)
        );
    }

    /// Drains of an empty link find nothing and don't wait: the fastest of
    /// 20 is far under a timer tick (a 1 ms wait measured about 2 ms each).
    /// The fastest, so a busy test machine's preemption doesn't count.
    async fn assert_empty_drains_dont_wait(client: &mut ActivationClient) {
        let mut fastest = Duration::MAX;
        for _ in 0..20 {
            let t = std::time::Instant::now();
            assert!(!drain_unowed(client, &Default::default()).await.unwrap());
            fastest = fastest.min(t.elapsed());
        }
        assert!(fastest < Duration::from_micros(500), "{fastest:?}");
    }

    /// Until the runtime has seen bytes on `c`, so a drain that looks
    /// without waiting finds them however loaded the machine is.
    async fn until_readable(c: &mut ActivationClient) {
        tokio::time::timeout(Duration::from_secs(30), c.wait_readable())
            .await
            .expect("the reply reached this end")
            .unwrap();
    }

    /// The drain before a masked step doesn't wait: a reply that landed
    /// while the stage computed is drained, and an empty link returns at once.
    /// The thread sleeps instead of awaiting, so the I/O driver doesn't run
    /// between send and drain (on the current-thread flavor only the drain's
    /// own yield runs it).
    async fn drain_sees_a_reply_sent_just_before() {
        let (mut server, mut client) = link().await;
        server
            .send(&encode_masked_reply(StageReply::Token(34)))
            .await
            .unwrap();
        std::thread::sleep(Duration::from_millis(2));
        assert!(drain_unowed(&mut client, &Default::default())
            .await
            .unwrap());
        assert_empty_drains_dont_wait(&mut client).await;
        server.send(&encode_token_reply(19)).await.unwrap();
        assert_eq!(
            wait_plain_reply(&mut client, false, &Default::default())
                .await
                .unwrap(),
            (19, false)
        );
    }

    #[tokio::test]
    async fn the_drain_is_immediate_and_sees_a_reply_already_sent() {
        drain_sees_a_reply_sent_just_before().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_drain_is_immediate_and_sees_a_reply_already_sent_multi_thread() {
        drain_sees_a_reply_sent_just_before().await;
    }

    /// The engine's own context: `block_on` from a blocking thread, where the
    /// yield can't run the driver and the runtime's workers record the
    /// bytes. A late reply lands while the stage still computes (here 20 ms
    /// before the drain, enough for the driver to record it on a busy
    /// machine); the drain sees it and an empty link costs no wait.
    #[test]
    fn the_drain_sees_a_reply_already_sent_from_a_blocking_thread() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let (mut server, mut client) = rt.block_on(link());
        let handle = rt.handle().clone();
        std::thread::spawn(move || {
            for _ in 0..50 {
                handle.block_on(async {
                    server
                        .send(&encode_masked_reply(StageReply::Nack))
                        .await
                        .unwrap();
                });
                std::thread::sleep(Duration::from_millis(20));
                handle.block_on(async {
                    assert!(drain_unowed(&mut client, &Default::default())
                        .await
                        .unwrap());
                    assert_empty_drains_dont_wait(&mut client).await;
                });
            }
        })
        .join()
        .unwrap();
    }

    /// A middle that answered a masked step unacknowledged, and then sees an
    /// acknowledged reply from below (a slow but capable tail), passes an
    /// acknowledged NACK up before its next plain reply, so the head's latch
    /// clears. Never before a masked reply: those carry no sequence number,
    /// so the head would read it as the current step's answer.
    #[tokio::test]
    async fn a_middle_passes_a_late_acknowledgement_up_before_its_next_plain_reply() {
        let mut owed = OwedLateAck::default();
        // Nothing owed: today's frames.
        assert_eq!(
            upstream_plain_frames(&mut owed, encode_token_reply(5)).len(),
            1
        );
        owed.on_masked_reply_sent(StageReply::NotAcked);
        // Owed but nothing below has acknowledged yet: nothing extra.
        assert_eq!(
            upstream_plain_frames(&mut owed, encode_token_reply(5)).len(),
            1
        );
        owed.on_ack_from_below();
        let frames = upstream_plain_frames(&mut owed, encode_token_reply(6));
        assert_eq!(
            frames,
            vec![encode_masked_reply(StageReply::Nack), encode_token_reply(6)]
        );
        // Paid once.
        assert_eq!(
            upstream_plain_frames(&mut owed, encode_token_reply(7)).len(),
            1
        );
        // An acknowledged masked reply settles what was owed.
        owed.on_masked_reply_sent(StageReply::NotAcked);
        owed.on_masked_reply_sent(StageReply::Token(3));
        owed.on_ack_from_below();
        assert_eq!(
            upstream_plain_frames(&mut owed, encode_token_reply(8)).len(),
            1
        );

        // The head reads the pair: the token, and the latch-clearing ack.
        let (mut server, mut client) = link().await;
        for f in &frames {
            server.send(f).await.unwrap();
        }
        assert_eq!(
            wait_plain_reply(&mut client, false, &Default::default())
                .await
                .unwrap(),
            (6, true)
        );
    }

    #[tokio::test]
    async fn a_late_acknowledged_reply_is_discarded_as_stale() {
        let (mut server, mut client) = link().await;
        // A slow new tail: the masked wait expires, then its reply lands.
        let w =
            wait_masked_reply(&mut client, Duration::from_millis(100), &Default::default()).await;
        assert!(matches!(w, MaskedWait::TimedOut(_)));
        server
            .send(&encode_masked_reply(StageReply::Token(34)))
            .await
            .unwrap();
        server.send(&encode_token_reply(17)).await.unwrap();
        // The next plain wait skips it and reports the acknowledgement.
        assert_eq!(
            wait_plain_reply(&mut client, false, &Default::default())
                .await
                .unwrap(),
            (17, true)
        );
        // A middle's not-acknowledged reply is skipped without clearing anything.
        server
            .send(&encode_masked_reply(StageReply::NotAcked))
            .await
            .unwrap();
        server.send(&encode_token_reply(18)).await.unwrap();
        assert_eq!(
            wait_plain_reply(&mut client, true, &Default::default())
                .await
                .unwrap(),
            (18, false)
        );
        // Before a masked step, replies that already arrived are drained.
        server
            .send(&encode_masked_reply(StageReply::Nack))
            .await
            .unwrap();
        until_readable(&mut client).await;
        assert!(drain_unowed(&mut client, &Default::default())
            .await
            .unwrap());
        assert!(!drain_unowed(&mut client, &Default::default())
            .await
            .unwrap());
        server.send(&encode_token_reply(19)).await.unwrap();
        assert_eq!(
            wait_plain_reply(&mut client, false, &Default::default())
                .await
                .unwrap(),
            (19, false)
        );
    }

    #[tokio::test]
    async fn a_three_stage_chain_relays_the_mask_and_the_acknowledgement() {
        let (mut mid_up, mut head) = link().await;
        let (mut tail_up, mut mid_down) = link().await;
        let words = ok_words();
        let tail = tokio::spawn(async move { new_tail_step(&mut tail_up).await });
        let mid = tokio::spawn(async move {
            new_middle_step(&mut mid_up, &mut mid_down, Duration::from_secs(5)).await;
        });
        send_sample_step(&mut head, 0, Some(&words)).await;
        let w = wait_masked_reply(&mut head, Duration::from_secs(10), &Default::default()).await;
        assert!(
            matches!(w, MaskedWait::Token(t) if t == b'"' as i32),
            "{w:?}"
        );
        tail.await.unwrap();
        mid.await.unwrap();
    }

    #[test]
    fn each_stage_waits_longer_than_the_stage_after_it() {
        let _knob = crate::timeout_knob_lock();
        for prefill in [false, true] {
            // A 2-stage head waits exactly the plain step's budget.
            let plain = if prefill {
                cascadia_transport::recv_timeout()
                    .saturating_mul(cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR)
                    .min(G_PREFILL_REPLY_CEILING)
            } else {
                cascadia_transport::recv_timeout()
            };
            assert_eq!(masked_wait_budget(prefill, 1), plain);
            for k in 1..6 {
                assert!(
                    masked_wait_budget(prefill, k + 1)
                        >= masked_wait_budget(prefill, k) + Duration::from_secs(5),
                    "prefill={prefill} k={k}"
                );
            }
        }
    }

    /// With the engine's own budgets (base 1 s), a middle in front of an old
    /// tail times out first and its not-acknowledged reply reaches the head
    /// inside the head's wait, so no late reply is left on the link.
    #[test]
    fn a_middle_whose_downstream_is_old_answers_not_acknowledged_in_time() {
        let _knob = crate::timeout_knob_lock();
        /// Puts the process-wide knob back even when an assertion fails.
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                cascadia_transport::set_activation_timeout_secs(0);
            }
        }
        cascadia_transport::set_activation_timeout_secs(1);
        let _reset = Reset;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (mut mid_up, mut head) = link().await;
            let (mut tail_up, mut mid_down) = link().await;
            let words = ok_words();
            let tail = tokio::spawn(async move {
                assert!(old_stage_read(&mut tail_up, 2).await.is_err());
                tail_up
            });
            let mid = tokio::spawn(async move {
                new_middle_step(&mut mid_up, &mut mid_down, masked_wait_budget(false, 1)).await;
                (mid_up, mid_down)
            });
            send_sample_step(&mut head, 0, Some(&words)).await;
            let w = wait_masked_reply(&mut head, masked_wait_budget(false, 2), &Default::default())
                .await;
            assert!(
                matches!(&w, MaskedWait::Unacked(m) if m.contains("relayed")),
                "the head must get the middle's answer, not time out: {w:?}"
            );
            let mut latch = MaskLatch::default();
            let (e, _) = head_masked_token(w, &mut latch, std::time::Instant::now()).unwrap_err();
            assert!(e.to_string().contains(UPGRADE_EVERY_STAGE));
            let _links = mid.await.unwrap();
            let _tail = tail.await.unwrap();
            assert!(!drain_unowed(&mut head, &Default::default()).await.unwrap());
        });
    }

    /// A middle acknowledges upward only what the chain below acknowledged;
    /// silence below is acknowledged (a stall) only once the chain below has
    /// acknowledged a mask, and a reply without the acknowledgement never is.
    #[test]
    fn a_middle_relays_the_acknowledgement_only_when_its_downstream_acked() {
        let x = || "x".to_string();
        let mut below = false;
        assert_eq!(
            middle_reply(MaskedWait::TimedOut(x()), &mut below).0,
            StageReply::NotAcked
        );
        assert_eq!(
            middle_reply(MaskedWait::Unacked(x()), &mut below).0,
            StageReply::NotAcked
        );
        assert_eq!(
            middle_reply(MaskedWait::MaskMiss, &mut below).0,
            StageReply::MaskMiss
        );
        assert!(!below, "neither proves the chain below masks");
        let (r, e) = middle_reply(MaskedWait::Failed(EngineError::Backend(x())), &mut below);
        assert_eq!(r, StageReply::Nack);
        assert!(e.is_some());
        assert_eq!(
            middle_reply(MaskedWait::Token(5), &mut below).0,
            StageReply::Token(5)
        );
        assert!(below);
        let (r, e) = middle_reply(MaskedWait::TimedOut(x()), &mut below);
        assert_eq!(r, StageReply::Nack, "a stall below a chain that masks");
        assert!(e.is_some());
        assert_eq!(
            middle_reply(MaskedWait::Unacked(x()), &mut below).0,
            StageReply::NotAcked
        );
        let mut below = false;
        assert_eq!(
            middle_reply(MaskedWait::Nack, &mut below).0,
            StageReply::Nack
        );
        assert!(below);
    }

    #[test]
    fn multi_stage_pipelines_compile_grammar_tasks_at_submit() {
        let factory = Ok(GrammarFactory::single_byte_for_tests());
        let task = GenerationTask::new("t", "p").with_grammar(json_spec(OK_ENUM));
        assert!(compile_task_grammar(&factory, &task).unwrap().is_some());
        let plain = GenerationTask::new("t", "p");
        assert!(compile_task_grammar(&factory, &plain).unwrap().is_none());
    }

    #[test]
    fn a_latched_pipeline_refuses_structured_output_tasks_before_any_exchange() {
        let now = std::time::Instant::now();
        let mut latch = MaskLatch::default();
        assert!(latched_refusal(&mut latch, true, true, now).is_ok());
        latch.trip(now);
        match latched_refusal(&mut latch, true, true, now) {
            Err(EngineError::Backend(m)) => assert_eq!(m, UPGRADE_EVERY_STAGE),
            other => panic!("{other:?}"),
        }
        // Plain tasks and single-stage pipelines are never refused.
        assert!(latched_refusal(&mut latch, true, false, now).is_ok());
        assert!(latched_refusal(&mut latch, false, true, now).is_ok());
    }

    /// A late two-lane reply still queued when a control exchange starts must
    /// not be read as its ack: that would shift every later reply by one, and
    /// every plain step would return the previous step's token.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_late_masked_reply_is_not_read_as_a_restore_ack() {
        let (mut server, mut client) = link().await;
        server
            .send(&encode_masked_reply(StageReply::NotAcked))
            .await
            .unwrap();
        server
            .send(&encode_masked_reply(StageReply::Token(34)))
            .await
            .unwrap();
        let peer = tokio::spawn(async move {
            let (t, _) = server.recv().await.unwrap();
            assert_eq!(t, control_frame(G_OPCODE_RESTORE, &7u64.to_le_bytes()));
            server
                .send(&control_frame(G_OPCODE_RESTORE_ACK, &[1]))
                .await
                .unwrap();
            let _ = server.recv().await.unwrap();
            server.send(&encode_token_reply(17)).await.unwrap();
        });
        let restore = control_frame(G_OPCODE_RESTORE, &7u64.to_le_bytes());
        let (ack, late_ack) = control_exchange(&mut client, &restore, &Default::default())
            .await
            .unwrap();
        assert_eq!(ack, control_frame(G_OPCODE_RESTORE_ACK, &[1]));
        assert!(late_ack, "the acknowledged late reply clears the latch");
        client.send(&encode_wire_position(0)).await.unwrap();
        assert_eq!(
            wait_plain_reply(&mut client, false, &Default::default())
                .await
                .unwrap(),
            (17, false)
        );
        peer.await.unwrap();
    }

    /// A stalled masked step's late reply, read by a control exchange
    /// instead (the ABORT after the failed step): skipped on the way to the
    /// ack. Acks come in order after replies, so that read settles the owed
    /// reply: the next JSON step is admitted and served, not refused as still
    /// answering. `middle`: the stage above the tail is a middle relaying the
    /// ABORT below (its own owed state); else the head.
    #[cfg(feature = "kv_coord")]
    async fn a_control_ack_settles_an_owed_reply(middle: bool) {
        let (mut mid_up, mut head) = link().await;
        let (mut tail_up, mut mid_down) = link().await;
        let words = ok_words();
        let now = std::time::Instant::now();
        let (mut head_send, mut mid_send) = (MaskSendCache::default(), MaskSendCache::default());
        let (mut mid_recv, mut tail_recv) = (MaskRecvCache::default(), MaskRecvCache::default());
        // The stage above the tail: its latch (owed state) and evidence.
        let mut above = MaskLatch::default();
        let mut mid_below = false;
        let mut head_latch = MaskLatch::default();

        // 1. Served: the chain proves it masks.
        let mut frames = sample_frames(Some(&words));
        let w = if middle {
            let ((w, _), _, _) = tokio::join!(
                masked_round(
                    &mut head,
                    &mut frames,
                    Duration::from_secs(10),
                    &NOT_OWED,
                    &mut head_send,
                    &mut head_latch.reply_owed,
                    head_latch.evidence
                ),
                cached_middle_step(
                    &mut mid_up,
                    &mut mid_down,
                    &mut mid_recv,
                    &mut mid_send,
                    &mut mid_below,
                    &mut above.reply_owed,
                    false
                ),
                cached_tail_step(&mut tail_up, &mut tail_recv)
            );
            w
        } else {
            let ((w, _), _) = tokio::join!(
                masked_round(
                    &mut mid_down,
                    &mut frames,
                    Duration::from_secs(10),
                    &NOT_OWED,
                    &mut mid_send,
                    &mut above.reply_owed,
                    above.evidence
                ),
                cached_tail_step(&mut tail_up, &mut tail_recv)
            );
            w
        };
        if middle {
            head_masked_token(w, &mut head_latch, now).unwrap();
        } else {
            head_masked_token(w, &mut above, now).unwrap();
        }

        // 2. The tail reads the next step and stalls.
        let mut frames = sample_frames(Some(&words));
        if middle {
            let ((w, _), reply, _) = tokio::join!(
                masked_round(
                    &mut head,
                    &mut frames,
                    Duration::from_secs(10),
                    &NOT_OWED,
                    &mut head_send,
                    &mut head_latch.reply_owed,
                    head_latch.evidence
                ),
                cached_middle_step(
                    &mut mid_up,
                    &mut mid_down,
                    &mut mid_recv,
                    &mut mid_send,
                    &mut mid_below,
                    &mut above.reply_owed,
                    false
                ),
                cached_stage_read(&mut tail_up, &mut tail_recv)
            );
            assert_eq!(reply, StageReply::Nack);
            assert!(head_masked_token(w, &mut head_latch, now).is_err());
        } else {
            let ((w, _), _) = tokio::join!(
                masked_round(
                    &mut mid_down,
                    &mut frames,
                    Duration::from_millis(300),
                    &NOT_OWED,
                    &mut mid_send,
                    &mut above.reply_owed,
                    above.evidence
                ),
                cached_stage_read(&mut tail_up, &mut tail_recv)
            );
            assert!(head_masked_token(w, &mut above, now).is_err());
        }
        assert!(above.reply_owed, "the stage above the tail owes its reply");
        assert!(above.refusal(now).is_err());

        // 3. The ABORT: the tail answers the late reply, then the ack.
        let tail = async {
            let (t, _) = tail_up.recv().await.unwrap();
            assert_eq!(t.data[0], G_OPCODE_ABORT);
            tail_up
                .send(&encode_masked_reply(StageReply::Token(5)))
                .await
                .unwrap();
            tail_up
                .send(&control_frame(G_OPCODE_ABORT_ACK, &[]))
                .await
                .unwrap();
        };
        let abort = control_frame(G_OPCODE_ABORT, &[]);
        let (read, ()) = tokio::join!(control_exchange(&mut mid_down, &abort, &NOT_OWED), tail);
        let (ack, late_ack) = read.unwrap();
        assert_eq!(ack, control_frame(G_OPCODE_ABORT_ACK, &[]));
        above.on_control_ack(late_ack);
        assert!(
            above.refusal(now).is_ok(),
            "the control read consumed the late reply: admitted again"
        );

        // 4. The next JSON step is served.
        let mut frames = sample_frames(Some(&words));
        if middle {
            let ((w, _), reply, _) = tokio::join!(
                masked_round(
                    &mut head,
                    &mut frames,
                    Duration::from_secs(10),
                    &NOT_OWED,
                    &mut head_send,
                    &mut head_latch.reply_owed,
                    head_latch.evidence
                ),
                cached_middle_step(
                    &mut mid_up,
                    &mut mid_down,
                    &mut mid_recv,
                    &mut mid_send,
                    &mut mid_below,
                    &mut above.reply_owed,
                    false
                ),
                cached_tail_step(&mut tail_up, &mut tail_recv)
            );
            assert!(matches!(reply, StageReply::Token(_)), "{reply:?}");
            head_masked_token(w, &mut head_latch, now).unwrap();
        } else {
            let ((w, _), _) = tokio::join!(
                masked_round(
                    &mut mid_down,
                    &mut frames,
                    Duration::from_secs(10),
                    &NOT_OWED,
                    &mut mid_send,
                    &mut above.reply_owed,
                    above.evidence
                ),
                cached_tail_step(&mut tail_up, &mut tail_recv)
            );
            head_masked_token(w, &mut above, now).unwrap();
        }
    }

    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_control_ack_at_the_head_settles_an_owed_reply() {
        a_control_ack_settles_an_owed_reply(false).await;
    }

    /// The head's latch check at admission: a best-effort task on a latched
    /// pipeline is stepped unmasked, counted, and never pays for the
    /// re-probe; a strict one is refused as before.
    #[test]
    fn a_best_effort_task_is_stepped_unmasked_on_a_latched_pipeline() {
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
        let mut latch = MaskLatch::default();
        let mut t = soft();
        assert!(admit_on_latch(&mut latch, true, &mut t, true, now).unwrap());
        assert!(t.grammar.is_some());

        latch.trip_probe(now);
        let before = count();
        let mut t = soft();
        assert!(!admit_on_latch(&mut latch, true, &mut t, true, now).unwrap());
        assert_eq!(t.grammar, None);
        assert!(count() > before);
        let mut t = strict();
        match admit_on_latch(&mut latch, true, &mut t, true, now) {
            Err(EngineError::Backend(m)) => assert_eq!(m, UPGRADE_EVERY_STAGE),
            other => panic!("{other:?}"),
        }

        // Due a re-probe: the best-effort task re-probes like a strict one
        // (the expired latch is cleared).
        let later = now + MASK_PROBE_REPROBE_AFTER;
        let mut t = soft();
        assert!(admit_on_latch(&mut latch, true, &mut t, true, later).unwrap());
        assert!(t.grammar.is_some());
        assert!(latch.since.is_none(), "the expired latch is cleared");
        assert!(needs_mask_probe(&latch, true, true));
        // That re-probe goes unanswered: it trips the latch again, and the
        // best-effort task is stepped unmasked instead of failing.
        latch.trip_probe(later);
        assert!(structured::drop_on_latched_link(
            &mut t,
            latch.since.is_some()
        ));
        assert_eq!(t.grammar, None);
        let mut t = strict();
        assert!(admit_on_latch(&mut latch, true, &mut t, true, later).is_err());

        // Single-stage pipelines and plain tasks are never touched.
        let mut t = soft();
        latch.trip(now);
        assert!(admit_on_latch(&mut latch, false, &mut t, true, now).unwrap());
        assert!(t.grammar.is_some());
        let mut plain = GenerationTask::new("p", "p");
        assert!(!admit_on_latch(&mut latch, true, &mut plain, false, now).unwrap());
    }

    /// While a stalled step's reply is still owed (no latch set), the head's
    /// admission drops a best-effort grammar like a latch does, counted as
    /// `stage_unsupported`; a strict task gets the still-answering refusal.
    #[test]
    fn a_best_effort_task_is_stepped_unmasked_while_a_reply_is_owed() {
        let reason = cascadia_metrics::UnenforcedReason::StageUnsupported;
        let count = || {
            cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
                .with_label_values(&[reason.as_str()])
                .get()
        };
        let now = std::time::Instant::now();
        let mut latch = MaskLatch {
            reply_owed: true,
            ..MaskLatch::default()
        };
        assert!(latch.since.is_none());
        let before = count();
        let mut t = GenerationTask::new("s", "p").with_grammar(
            cascadia_types::GrammarSpec::best_effort_json_schema(OK_ENUM),
        );
        assert!(!admit_on_latch(&mut latch, true, &mut t, true, now).unwrap());
        assert_eq!(t.grammar, None);
        assert!(count() > before);

        let mut t = GenerationTask::new("j", "p").with_grammar(json_spec(OK_ENUM));
        match admit_on_latch(&mut latch, true, &mut t, true, now) {
            Err(EngineError::Backend(m)) => assert_eq!(m, STAGE_STILL_ANSWERING_MESSAGE),
            other => panic!("{other:?}"),
        }
        assert!(t.grammar.is_some());
        assert!(matches!(
            latch.refusal_kind(),
            GrammarFailure::StillAnswering
        ));
    }

    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_control_ack_at_a_middle_settles_an_owed_reply() {
        a_control_ack_settles_an_owed_reply(true).await;
    }

    /// Same through a middle: its RESTORE relay to the tail skips the late
    /// reply, so its ack upstream and the next plain token line up.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn a_middle_restore_relay_skips_a_late_masked_reply() {
        let (mut mid_up, mut head) = link().await;
        let (mut tail_up, mut mid_down) = link().await;
        tail_up
            .send(&encode_masked_reply(StageReply::NotAcked))
            .await
            .unwrap();
        let tail = tokio::spawn(async move {
            let (t, _) = tail_up.recv().await.unwrap();
            assert_eq!(t.data[0], G_OPCODE_RESTORE);
            tail_up
                .send(&control_frame(G_OPCODE_RESTORE_ACK, &[1]))
                .await
                .unwrap();
            let _ = tail_up.recv().await.unwrap();
            tail_up.send(&encode_token_reply(21)).await.unwrap();
        });
        let mid = tokio::spawn(async move {
            // handle_inbound_control's RESTORE: relay down, ack up.
            let (t, _) = mid_up.recv().await.unwrap();
            let (ack, _) = control_exchange(&mut mid_down, &t, &Default::default())
                .await
                .unwrap();
            let ok = ack.data.first() == Some(&G_OPCODE_RESTORE_ACK) && ack.data.get(1) == Some(&1);
            mid_up
                .send(&control_frame(G_OPCODE_RESTORE_ACK, &[u8::from(ok)]))
                .await
                .unwrap();
            // The next plain step.
            let t = mid_up.recv().await.unwrap().0;
            mid_down.send(&t).await.unwrap();
            let (token, _) = wait_plain_reply(&mut mid_down, false, &Default::default())
                .await
                .unwrap();
            mid_up.send(&encode_token_reply(token)).await.unwrap();
        });
        let restore = control_frame(G_OPCODE_RESTORE, &9u64.to_le_bytes());
        let (ack, _) = control_exchange(&mut head, &restore, &Default::default())
            .await
            .unwrap();
        assert_eq!(ack, control_frame(G_OPCODE_RESTORE_ACK, &[1]));
        head.send(&encode_wire_position(0)).await.unwrap();
        assert_eq!(
            wait_plain_reply(&mut head, false, &Default::default())
                .await
                .unwrap(),
            (21, false)
        );
        mid.await.unwrap();
        tail.await.unwrap();
    }

    #[test]
    fn a_tail_whose_relay_fails_still_answers_with_an_acknowledged_nack() {
        let words = ok_words();
        let (reply, err) =
            tail_masked_reply(Err(EngineError::Backend("infer failed".into())), &words);
        assert_eq!(reply, StageReply::Nack);
        assert!(err.is_some(), "the tail's step still fails");
        // A mask that allows nothing in its row: NACK, but the step itself is fine.
        let (reply, err) = tail_masked_reply(Ok((vec![1.0; 16], vec![1, 1, 16])), &words);
        assert_eq!(reply, StageReply::Nack);
        assert!(err.is_none());
        let (row, shape) = tail_row();
        assert_eq!(
            tail_masked_reply(Ok((row, shape)), &words).0,
            StageReply::Token(b'"' as i32)
        );
    }

    #[tokio::test]
    async fn a_middle_whose_relay_fails_answers_nack_and_sends_nothing_down() {
        let (mut tail_up, mut down) = link().await;
        let (reply, err, _) = middle_masked_step(
            &mut down,
            Err(EngineError::Backend("infer failed".into())),
            Duration::from_secs(5),
            &Default::default(),
            &mut MaskSendCache::default(),
            &mut false,
            &mut false,
        )
        .await;
        assert_eq!(reply, StageReply::Nack);
        assert!(err.is_some());
        // Nothing reached the tail.
        let nothing = tokio::time::timeout(Duration::from_millis(100), tail_up.recv()).await;
        assert!(nothing.is_err(), "{nothing:?}");
    }

    #[tokio::test]
    async fn a_middle_whose_downstream_link_fails_answers_nack() {
        let (tail_up, mut down) = link().await;
        drop(tail_up);
        let words = ok_words();
        let (hidden, shape) = sample_hidden();
        let (tags, cross) = sample_cross();
        let frames = StepFrames {
            pos: encode_wire_position(0),
            hid: encode_hidden_frame(&hidden, shape, Some(&words)).unwrap(),
            header: encode_cross_kv_header(0, &tags),
            cross,
            mask: Some(words.clone()),
        };
        let (reply, err, _) = middle_masked_step(
            &mut down,
            Ok(frames),
            Duration::from_secs(5),
            &Default::default(),
            &mut MaskSendCache::default(),
            &mut false,
            &mut false,
        )
        .await;
        assert_eq!(reply, StageReply::Nack);
        assert!(err.is_some());
    }

    /// A middle's masked round drains a late acknowledged reply from below,
    /// then its own step goes unanswered. The drained acknowledgement is not
    /// dropped: it is evidence that the chain below masks, so the middle
    /// answers the stall with an acknowledged NACK at once and owes nothing.
    /// A not-acknowledged answer with a drained acknowledgement (a plain
    /// reply below) owes it: the middle passes it up before its next plain
    /// reply.
    #[tokio::test]
    async fn a_middle_keeps_the_late_acknowledgement_its_masked_round_drained() {
        let (mut server, mut down) = link().await;
        server
            .send(&encode_masked_reply(StageReply::Token(5)))
            .await
            .unwrap();
        until_readable(&mut down).await;
        let words = ok_words();
        let (hidden, shape) = sample_hidden();
        let (tags, cross) = sample_cross();
        let frames = StepFrames {
            pos: encode_wire_position(0),
            hid: encode_hidden_frame(&hidden, shape, Some(&words)).unwrap(),
            header: encode_cross_kv_header(0, &tags),
            cross,
            mask: Some(words.clone()),
        };
        // The tail reads nothing and never answers: the wait times out.
        let mut below = false;
        let (reply, err, late_ack) = middle_masked_step(
            &mut down,
            Ok(frames),
            Duration::from_millis(100),
            &Default::default(),
            &mut MaskSendCache::default(),
            &mut below,
            &mut false,
        )
        .await;
        assert!(late_ack, "the drained reply was acknowledged");
        assert!(below, "and is evidence that the chain below masks");
        assert_eq!(reply, StageReply::Nack);
        assert!(err.is_some());
        let mut owed = OwedLateAck::default();
        owed.after_masked_reply(reply, late_ack);
        assert_eq!(owed, OwedLateAck::Nothing);

        let mut owed = OwedLateAck::default();
        owed.after_masked_reply(StageReply::NotAcked, true);
        assert_eq!(owed, OwedLateAck::Proven);
        let frames = upstream_plain_frames(&mut owed, encode_token_reply(7));
        assert_eq!(frames.len(), 2, "the acknowledged NACK goes up first");
        assert_eq!(decode_stage_reply(&frames[0]).unwrap(), StageReply::Nack);

        // Without a drained acknowledgement the step is only owed.
        let mut owed = OwedLateAck::default();
        owed.after_masked_reply(StageReply::NotAcked, false);
        assert_eq!(owed, OwedLateAck::Owed);
        // An acknowledged reply already told the head.
        let mut owed = OwedLateAck::Owed;
        owed.after_masked_reply(StageReply::Token(3), true);
        assert_eq!(owed, OwedLateAck::Nothing);
    }

    #[tokio::test]
    async fn a_masked_round_drains_then_sends_then_waits() {
        let (mut server, mut client) = link().await;
        // A late acknowledged reply already queued.
        server
            .send(&encode_masked_reply(StageReply::Token(5)))
            .await
            .unwrap();
        until_readable(&mut client).await;
        let words = ok_words();
        let tail = tokio::spawn(async move {
            new_tail_step(&mut server).await;
        });
        let (hidden, shape) = sample_hidden();
        let (tags, cross) = sample_cross();
        let frames = StepFrames {
            pos: encode_wire_position(0),
            hid: encode_hidden_frame(&hidden, shape, Some(&words)).unwrap(),
            header: encode_cross_kv_header(0, &tags),
            cross,
            mask: Some(words.clone()),
        };
        let mut frames = frames;
        let (w, late_ack) = unproven_round(
            &mut client,
            &mut frames,
            Duration::from_secs(5),
            &Default::default(),
            &mut MaskSendCache::default(),
        )
        .await;
        assert!(late_ack);
        assert!(
            matches!(w, MaskedWait::Token(t) if t == b'"' as i32),
            "{w:?}"
        );
        tail.await.unwrap();
    }

    // ---- repeated masks on the stage wire ----

    /// A different mask of the same width as [`ok_words`].
    fn other_words() -> Vec<u32> {
        vec![u32::MAX; ok_words().len()]
    }

    /// The sample step's frames, carrying `mask`.
    fn sample_frames(mask: Option<&[u32]>) -> StepFrames {
        let (hidden, shape) = sample_hidden();
        let (tags, cross) = sample_cross();
        StepFrames {
            pos: encode_wire_position(0),
            hid: encode_hidden_frame(&hidden, shape, mask).unwrap(),
            header: encode_cross_kv_header(0, &tags),
            cross,
            mask: mask.map(<[u32]>::to_vec),
        }
    }

    /// The marker's exact hidden frame for `hidden` of `[1, n, H]`: I32
    /// `[1, n, H+1]`, each row's H f32 bits followed by `REPEAT`.
    fn repeat_frame_of(hidden: &[f32], [_, n, h]: [usize; 3]) -> WireTensor {
        let mut data = Vec::new();
        for row in hidden.chunks(h) {
            data.extend_from_slice(&f32_to_bytes(row));
            data.extend_from_slice(&REPEAT.to_le_bytes());
        }
        WireTensor::new(WireDType::I32, [1, n as u32, h as u32 + 1], data)
    }

    fn sample_repeat_frame() -> WireTensor {
        let (hidden, shape) = sample_hidden();
        repeat_frame_of(&hidden, shape)
    }

    /// The marker costs the plain frame plus one word per row, whatever the
    /// vocab: n=1, H=4096 with a 128k-token mask (4096 words, which a full
    /// masked frame needs a second row for).
    #[test]
    fn a_marker_costs_one_word_per_row_over_the_plain_frame() {
        for (n, h) in [(1usize, 4096usize), (3, 4096), (2, 4)] {
            let hidden: Vec<f32> = (0..n * h).map(|i| i as f32 * 0.5).collect();
            let words = vec![0x5555_5555u32; 131_072 / 32];
            let plain = encode_hidden_frame(&hidden, [1, n, h], None).unwrap();
            let mut hid = encode_hidden_frame(&hidden, [1, n, h], Some(&words)).unwrap();
            into_repeat_frame(&mut hid);
            assert_eq!(hid, repeat_frame_of(&hidden, [1, n, h]));
            assert_eq!(hid.data.len(), plain.data.len() + 4 * n, "n={n} H={h}");
            let mut recv = MaskRecvCache::default();
            recv.commit(&words);
            match resolve_hidden(decode_hidden_frame(&hid).unwrap(), &mut recv) {
                HiddenIn::Masked {
                    floats,
                    shape,
                    words: got,
                } => {
                    assert_eq!((floats, shape), (hidden.clone(), [1, n, h]));
                    assert_eq!(got, words);
                }
                other => panic!("{other:?}"),
            }
        }
    }

    /// A relay stage's step read the way the engine reads it, with the link's
    /// receive cache.
    async fn cached_stage_read(
        g: &mut ActivationServer,
        recv: &mut MaskRecvCache,
    ) -> (WireTensor, HiddenIn) {
        let _pos = g.recv().await.unwrap().0;
        let (hid, _tags, _frames) = recv_step_frames(g, 2).await.unwrap();
        let decoded = resolve_hidden(decode_hidden_frame(&hid).unwrap(), recv);
        (hid, decoded)
    }

    /// The tail's step as `step_last` runs it on the cached wire: a miss runs
    /// nothing and answers the mask-miss reply.
    async fn cached_tail_step(up: &mut ActivationServer, recv: &mut MaskRecvCache) -> HiddenIn {
        let (_, hidden_in) = cached_stage_read(up, recv).await;
        let reply = match &hidden_in {
            HiddenIn::Masked { words, .. } => {
                let (row, shape) = tail_row();
                tail_masked_reply(Ok((row, shape)), words).0
            }
            HiddenIn::MaskMiss => StageReply::MaskMiss,
            other => panic!("expected a masked step, got {other:?}"),
        };
        up.send(&encode_masked_reply(reply)).await.unwrap();
        hidden_in
    }

    /// A repeated mask goes as the marker, a frame of the hidden plus one
    /// row whatever the vocab; the tail resolves it and picks the same token.
    #[tokio::test]
    async fn a_repeated_mask_goes_as_a_short_marker_and_the_tail_picks_the_same_token() {
        let (mut server, mut client) = link().await;
        let words = ok_words();
        let mut send = MaskSendCache::default();
        let mut recv = MaskRecvCache::default();
        let (hidden, shape) = sample_hidden();
        for step in 0..3 {
            let mut frames = sample_frames(Some(&words));
            let tail = async {
                let (hid, decoded) = cached_stage_read(&mut server, &mut recv).await;
                let (row, rshape) = tail_row();
                let HiddenIn::Masked { words: got, .. } = &decoded else {
                    panic!("{decoded:?}")
                };
                let reply = tail_masked_reply(Ok((row, rshape)), got).0;
                server.send(&encode_masked_reply(reply)).await.unwrap();
                (hid, decoded)
            };
            let ((w, _), (hid, decoded)) = tokio::join!(
                unproven_round(
                    &mut client,
                    &mut frames,
                    Duration::from_secs(5),
                    &NOT_OWED,
                    &mut send
                ),
                tail
            );
            assert!(
                matches!(w, MaskedWait::Token(t) if t == b'"' as i32),
                "{w:?}"
            );
            if step == 0 {
                assert_eq!(
                    hid,
                    encode_hidden_frame(&hidden, shape, Some(&words)).unwrap()
                );
            } else {
                assert_eq!(hid, sample_repeat_frame(), "step {step}");
                assert_eq!(
                    hid.data.len(),
                    shape[1] * (shape[2] + 1) * 4,
                    "one marker word per row, no mask words"
                );
            }
            assert_eq!(
                decoded,
                HiddenIn::Masked {
                    floats: hidden.clone(),
                    shape,
                    words: words.clone()
                }
            );
        }
    }

    /// The first masked step and every changed mask go full; a plain step in
    /// between is the base byte stream and doesn't reset the link.
    #[tokio::test]
    async fn the_first_mask_and_every_changed_mask_go_full() {
        let (mut server, mut client) = link().await;
        let (a, b) = (ok_words(), other_words());
        let mut send = MaskSendCache::default();
        let mut recv = MaskRecvCache::default();
        let (hidden, shape) = sample_hidden();
        let steps: [(Option<&[u32]>, bool); 6] = [
            (Some(&a), false),
            (Some(&a), true),
            (None, false),
            (Some(&a), true),
            (Some(&b), false),
            (Some(&a), false),
        ];
        for (mask, repeat) in steps {
            let mut frames = sample_frames(mask);
            send_step_cached(&mut client, &mut frames, &mut send)
                .await
                .unwrap();
            let (hid, decoded) = cached_stage_read(&mut server, &mut recv).await;
            match mask {
                None => assert_eq!(hid, encode_hidden_frame(&hidden, shape, None).unwrap()),
                Some(_) if repeat => assert_eq!(hid, sample_repeat_frame()),
                Some(words) => {
                    assert_eq!(
                        hid,
                        encode_hidden_frame(&hidden, shape, Some(words)).unwrap()
                    )
                }
            }
            match (mask, decoded) {
                (None, HiddenIn::Plain { .. }) => {}
                (Some(want), HiddenIn::Masked { words, .. }) => assert_eq!(words, want),
                (m, d) => panic!("{m:?} {d:?}"),
            }
        }
    }

    /// A marker on a fresh receiver is a miss: the tail runs nothing and
    /// answers `[-2, MASK_ACK]`. The head fails the task with the retry
    /// message, clears its send cache, and doesn't latch; the next masked
    /// step goes full.
    #[tokio::test]
    async fn a_repeat_on_a_fresh_receiver_fails_the_task_without_latching() {
        let (mut server, mut client) = link().await;
        let words = ok_words();
        let mut send = MaskSendCache::default();
        send.record(0, &words);
        let mut recv = MaskRecvCache::default();
        let mut frames = sample_frames(Some(&words));
        let ((w, late), got) = tokio::join!(
            unproven_round(
                &mut client,
                &mut frames,
                Duration::from_secs(5),
                &NOT_OWED,
                &mut send
            ),
            cached_tail_step(&mut server, &mut recv)
        );
        assert_eq!(got, HiddenIn::MaskMiss);
        assert!(!late);
        assert!(matches!(w, MaskedWait::MaskMiss), "{w:?}");
        assert!(send.is_empty(), "the head forgets the mask");
        let mut latch = MaskLatch::default();
        let now = std::time::Instant::now();
        let (err, kind) = head_masked_token(w, &mut latch, now).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("backend error: {MASK_MISS_MESSAGE}")
        );
        assert_eq!(kind, None);
        assert!(latch.refusal(now).is_ok(), "no latch");

        // The miss reply's exact bytes.
        let miss = encode_masked_reply(StageReply::MaskMiss);
        assert_eq!(miss.shape, [1, 1, 2]);
        let mut want = MASK_MISS_TOKEN.to_le_bytes().to_vec();
        want.extend_from_slice(&MASK_ACK.to_le_bytes());
        assert_eq!(miss.data, want);
        assert_eq!(decode_stage_reply(&miss).unwrap(), StageReply::MaskMiss);

        // The next step goes full and succeeds.
        let mut frames = sample_frames(Some(&words));
        let ((w, _), got) = tokio::join!(
            unproven_round(
                &mut client,
                &mut frames,
                Duration::from_secs(5),
                &NOT_OWED,
                &mut send
            ),
            cached_tail_step(&mut server, &mut recv)
        );
        assert!(matches!(got, HiddenIn::Masked { .. }), "{got:?}");
        assert!(
            matches!(w, MaskedWait::Token(t) if t == b'"' as i32),
            "{w:?}"
        );
    }

    /// A tail that proved it masks, then stalls on a masked step (a hung
    /// device): the head fails the step with its timeout and latches
    /// nothing, and the next step is served once the tail answers again.
    /// Without that evidence the same silence latches (an older stage), and
    /// a reply without the acknowledgement latches either way.
    #[tokio::test]
    async fn a_stall_on_a_proven_link_fails_the_step_without_a_latch() {
        let words = ok_words();
        let now = std::time::Instant::now();
        let short = Duration::from_millis(100);

        // No evidence: silence latches.
        let (_tail_up, mut head) = link().await;
        let mut send = MaskSendCache::default();
        let mut latch = MaskLatch::default();
        let (w, _) = masked_round(
            &mut head,
            &mut sample_frames(Some(&words)),
            short,
            &NOT_OWED,
            &mut send,
            &mut latch.reply_owed,
            latch.evidence,
        )
        .await;
        let (e, kind) = head_masked_token(w, &mut latch, now).unwrap_err();
        assert!(e.to_string().contains(UPGRADE_EVERY_STAGE), "{e}");
        assert_eq!(kind, Some(GrammarFailure::Upgrade));
        assert!(latch.refusal(now).is_err());

        // Evidence: the timeout, no latch.
        let (mut tail_up, mut head) = link().await;
        let mut send = MaskSendCache::default();
        let mut latch = MaskLatch::default();
        latch.on_evidence();
        let (w, _) = masked_round(
            &mut head,
            &mut sample_frames(Some(&words)),
            short,
            &NOT_OWED,
            &mut send,
            &mut latch.reply_owed,
            latch.evidence,
        )
        .await;
        let (e, kind) = head_masked_token(w, &mut latch, now).unwrap_err();
        assert!(!e.to_string().contains(UPGRADE_EVERY_STAGE), "{e}");
        assert_eq!(kind, None);
        assert!(latch.evidence);
        // Its reply is owed: JSON requests are refused at once, retryable,
        // with no latch and no upgrade text.
        match latch.refusal(now) {
            Err(EngineError::Backend(m)) => assert_eq!(m, STAGE_STILL_ANSWERING_MESSAGE),
            other => panic!("{other:?}"),
        }
        assert_eq!(latch.refusal_kind(), GrammarFailure::StillAnswering);
        assert!(latch.since.is_none(), "no latch");
        // The stalled tail has read that step (every frame of it).
        while tokio::time::timeout(Duration::from_millis(100), tail_up.recv())
            .await
            .is_ok()
        {}

        // The next JSON request comes before the late reply, which lands
        // during that step's wait: gemma4 replies carry no sequence number,
        // so the late token must never be read as that step's answer.
        let mut frames = sample_frames(Some(&words));
        let ((w, _), ()) = tokio::join!(
            masked_round(
                &mut head,
                &mut frames,
                Duration::from_secs(5),
                &NOT_OWED,
                &mut send,
                &mut latch.reply_owed,
                latch.evidence
            ),
            async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                tail_up
                    .send(&encode_masked_reply(StageReply::Token(5)))
                    .await
                    .unwrap();
            }
        );
        assert!(
            !matches!(w, MaskedWait::Token(5)),
            "the late reply taken as this step's token: {w:?}"
        );
        assert!(matches!(w, MaskedWait::StillAnswering), "{w:?}");
        let (e, kind) = head_masked_token(w, &mut latch, now).unwrap_err();
        assert!(e.to_string().contains(STAGE_STILL_ANSWERING_MESSAGE), "{e}");
        assert_eq!(kind, Some(GrammarFailure::StillAnswering));
        let nothing = tokio::time::timeout(Duration::from_millis(100), tail_up.recv()).await;
        assert!(nothing.is_err(), "no step went down while a reply is owed");

        // Once the late reply is in, the next step drains it and is served.
        until_readable(&mut head).await;
        let mut frames = sample_frames(Some(&words));
        let ((w, late_ack), ()) = tokio::join!(
            masked_round(
                &mut head,
                &mut frames,
                Duration::from_secs(5),
                &NOT_OWED,
                &mut send,
                &mut latch.reply_owed,
                latch.evidence
            ),
            async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                tail_up
                    .send(&encode_masked_reply(StageReply::Token(7)))
                    .await
                    .unwrap();
            }
        );
        assert!(late_ack);
        assert_eq!(head_masked_token(w, &mut latch, now).unwrap(), 7);
        assert!(!latch.reply_owed);
        assert!(latch.refusal(now).is_ok(), "admitted again");

        // A reply without the acknowledgement latches, evidence or not.
        let mut frames = sample_frames(Some(&words));
        let ((w, _), ()) = tokio::join!(
            masked_round(
                &mut head,
                &mut frames,
                Duration::from_secs(5),
                &NOT_OWED,
                &mut send,
                &mut latch.reply_owed,
                latch.evidence
            ),
            async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                tail_up.send(&encode_token_reply(BAD as i32)).await.unwrap();
            }
        );
        let (e, kind) = head_masked_token(w, &mut latch, now).unwrap_err();
        assert!(e.to_string().contains(UPGRADE_EVERY_STAGE), "{e}");
        assert_eq!(kind, Some(GrammarFailure::Upgrade));
        assert!(latch.refusal(now).is_err());
    }

    /// Head → middle → tail, all new: the tail proves it masks, then
    /// stalls. The middle, with its own evidence that the chain below masks,
    /// answers an acknowledged NACK, so the head fails the step without
    /// latching; the next step is served once the tail answers again. (A
    /// middle without that evidence answers not-acknowledged:
    /// `a_middle_keeps_the_late_acknowledgement_its_masked_round_drained`.)
    #[tokio::test]
    async fn a_stall_below_a_proven_middle_is_not_an_upgrade() {
        let (mut mid_up, mut head) = link().await;
        let (mut tail_up, mut mid_down) = link().await;
        let words = ok_words();
        let mut head_send = MaskSendCache::default();
        let (mut mid_recv, mut mid_send) = (MaskRecvCache::default(), MaskSendCache::default());
        let mut tail_recv = MaskRecvCache::default();
        let mut mid_below = false;
        let mut mid_owed = false;
        let mut latch = MaskLatch::default();
        let now = std::time::Instant::now();
        let mut frames = sample_frames(Some(&words));
        let ((w, _), mid_reply, _) = tokio::join!(
            masked_round(
                &mut head,
                &mut frames,
                Duration::from_secs(10),
                &NOT_OWED,
                &mut head_send,
                &mut latch.reply_owed,
                latch.evidence
            ),
            cached_middle_step(
                &mut mid_up,
                &mut mid_down,
                &mut mid_recv,
                &mut mid_send,
                &mut mid_below,
                &mut mid_owed,
                false
            ),
            cached_tail_step(&mut tail_up, &mut tail_recv)
        );
        assert!(matches!(mid_reply, StageReply::Token(_)), "{mid_reply:?}");
        head_masked_token(w, &mut latch, now).unwrap();

        // The tail reads the step and stalls.
        let mut frames = sample_frames(Some(&words));
        let ((w, _), mid_reply, _) = tokio::join!(
            masked_round(
                &mut head,
                &mut frames,
                Duration::from_secs(10),
                &NOT_OWED,
                &mut head_send,
                &mut latch.reply_owed,
                latch.evidence
            ),
            cached_middle_step(
                &mut mid_up,
                &mut mid_down,
                &mut mid_recv,
                &mut mid_send,
                &mut mid_below,
                &mut mid_owed,
                false
            ),
            cached_stage_read(&mut tail_up, &mut tail_recv)
        );
        assert_eq!(mid_reply, StageReply::Nack, "acknowledged: the chain masks");
        assert!(mid_owed, "the middle owes the tail's reply");
        let (e, _) = head_masked_token(w, &mut latch, now).unwrap_err();
        assert!(!e.to_string().contains(UPGRADE_EVERY_STAGE), "{e}");
        assert!(
            e.to_string().contains(STAGE_STEP_FAILED_MESSAGE),
            "the middle's acknowledged NACK: {e}"
        );
        assert!(latch.refusal(now).is_ok(), "no latch: {e}");

        // The next JSON request comes before the tail's late reply, which
        // lands during the middle's wait: never read as that step's answer.
        let mut frames = sample_frames(Some(&words));
        let ((w, _), mid_reply, ()) = tokio::join!(
            masked_round(
                &mut head,
                &mut frames,
                Duration::from_secs(10),
                &NOT_OWED,
                &mut head_send,
                &mut latch.reply_owed,
                latch.evidence
            ),
            cached_middle_step(
                &mut mid_up,
                &mut mid_down,
                &mut mid_recv,
                &mut mid_send,
                &mut mid_below,
                &mut mid_owed,
                false
            ),
            async {
                tokio::time::sleep(Duration::from_millis(200)).await;
                tail_up
                    .send(&encode_masked_reply(StageReply::Token(5)))
                    .await
                    .unwrap();
            }
        );
        assert!(
            !matches!(w, MaskedWait::Token(5)),
            "the late reply taken as this step's token: {w:?}"
        );
        assert_eq!(mid_reply, StageReply::Nack, "refused, acknowledged");
        let (e, _) = head_masked_token(w, &mut latch, now).unwrap_err();
        assert!(!e.to_string().contains(UPGRADE_EVERY_STAGE), "{e}");
        assert!(
            e.to_string().contains(STAGE_STEP_FAILED_MESSAGE),
            "the middle's acknowledged NACK: {e}"
        );
        assert!(latch.refusal(now).is_ok(), "no latch: {e}");
        let nothing = tokio::time::timeout(Duration::from_millis(100), tail_up.recv()).await;
        assert!(nothing.is_err(), "no step went down while a reply is owed");

        // Once the late reply is in, the middle drains it; the next step is
        // served.
        until_readable(&mut mid_down).await;
        let mut frames = sample_frames(Some(&words));
        let ((w, _), mid_reply, _) = tokio::join!(
            masked_round(
                &mut head,
                &mut frames,
                Duration::from_secs(10),
                &NOT_OWED,
                &mut head_send,
                &mut latch.reply_owed,
                latch.evidence
            ),
            cached_middle_step(
                &mut mid_up,
                &mut mid_down,
                &mut mid_recv,
                &mut mid_send,
                &mut mid_below,
                &mut mid_owed,
                false
            ),
            cached_tail_step(&mut tail_up, &mut tail_recv)
        );
        assert!(matches!(mid_reply, StageReply::Token(_)), "{mid_reply:?}");
        head_masked_token(w, &mut latch, now).unwrap();
        assert!(!mid_owed);
    }

    /// The middle's step as `step_middle` runs it on the cached wire (the
    /// model an identity): a miss from upstream answers the mask-miss reply
    /// and sends nothing down; else it re-encodes with its own send cache.
    /// `fail_own_step` fails its own work before it forwards.
    async fn cached_middle_step(
        up: &mut ActivationServer,
        down: &mut ActivationClient,
        recv: &mut MaskRecvCache,
        send: &mut MaskSendCache,
        below: &mut bool,
        reply_owed: &mut bool,
        fail_own_step: bool,
    ) -> StageReply {
        let pos_t = up.recv().await.unwrap().0;
        let (hid, (seq, tags), frames) = recv_step_frames(up, 2).await.unwrap();
        let reply = match resolve_hidden(decode_hidden_frame(&hid).unwrap(), recv) {
            HiddenIn::MaskMiss => StageReply::MaskMiss,
            HiddenIn::Masked {
                floats,
                shape,
                words,
            } => {
                let prepared = if fail_own_step {
                    Err(EngineError::Backend("own".into()))
                } else {
                    encode_hidden_frame(&floats, shape, Some(&words)).map(|hid| StepFrames {
                        pos: pos_t,
                        hid,
                        header: encode_cross_kv_header(seq, &tags),
                        cross: frames,
                        mask: Some(words),
                    })
                };
                middle_masked_step(
                    down,
                    prepared,
                    Duration::from_secs(5),
                    &Default::default(),
                    send,
                    below,
                    reply_owed,
                )
                .await
                .0
            }
            other => panic!("expected a masked step, got {other:?}"),
        };
        up.send(&encode_masked_reply(reply)).await.unwrap();
        reply
    }

    /// Head → middle → tail, miss at the tail: the middle passes the
    /// mask-miss reply up unchanged; the head fails the task without
    /// latching, and the middle forgets its downstream mask.
    #[tokio::test]
    async fn a_miss_at_the_tail_reaches_the_head_through_a_middle() {
        let (mut mid_up, mut head) = link().await;
        let (mut tail_up, mut mid_down) = link().await;
        let words = ok_words();
        let mut head_send = MaskSendCache::default();
        let mut mid_recv = MaskRecvCache::default();
        let mut mid_send = MaskSendCache::default();
        let mut mid_below = false;
        let mut mid_owed = false;
        // The middle believes the tail holds `words`; the tail is fresh.
        mid_send.record(0, &words);
        let mut tail_recv = MaskRecvCache::default();
        let mut frames = sample_frames(Some(&words));
        let ((w, _), mid_reply, tail_got) = tokio::join!(
            unproven_round(
                &mut head,
                &mut frames,
                Duration::from_secs(10),
                &NOT_OWED,
                &mut head_send
            ),
            cached_middle_step(
                &mut mid_up,
                &mut mid_down,
                &mut mid_recv,
                &mut mid_send,
                &mut mid_below,
                &mut mid_owed,
                false
            ),
            cached_tail_step(&mut tail_up, &mut tail_recv)
        );
        assert_eq!(tail_got, HiddenIn::MaskMiss);
        assert_eq!(
            mid_reply,
            StageReply::MaskMiss,
            "relayed, not turned into a NACK"
        );
        assert!(mid_send.is_empty());
        let mut latch = MaskLatch::default();
        let now = std::time::Instant::now();
        let (err, _) = head_masked_token(w, &mut latch, now).unwrap_err();
        assert!(err.to_string().contains(MASK_MISS_MESSAGE), "{err}");
        assert!(latch.refusal(now).is_ok(), "no latch");
        assert!(head_send.is_empty());

        // The next step goes full on both hops and succeeds.
        let mut frames = sample_frames(Some(&words));
        let ((w, _), mid_reply, tail_got) = tokio::join!(
            unproven_round(
                &mut head,
                &mut frames,
                Duration::from_secs(10),
                &NOT_OWED,
                &mut head_send
            ),
            cached_middle_step(
                &mut mid_up,
                &mut mid_down,
                &mut mid_recv,
                &mut mid_send,
                &mut mid_below,
                &mut mid_owed,
                false
            ),
            cached_tail_step(&mut tail_up, &mut tail_recv)
        );
        assert!(matches!(tail_got, HiddenIn::Masked { .. }), "{tail_got:?}");
        assert_eq!(mid_reply, StageReply::Token(b'"' as i32));
        assert!(
            matches!(w, MaskedWait::Token(t) if t == b'"' as i32),
            "{w:?}"
        );
    }

    /// A middle resolves the upstream's marker and re-encodes it with its own
    /// cache. When it fails a step it decoded without forwarding it, the
    /// upstream's next marker goes downstream full.
    #[tokio::test]
    async fn a_marker_from_upstream_goes_down_full_after_the_middle_dropped_a_step() {
        let (mut mid_up, mut head) = link().await;
        let (mut tail_up, mut mid_down) = link().await;
        let (a, b) = (ok_words(), other_words());
        let mut head_send = MaskSendCache::default();
        let mut mid_recv = MaskRecvCache::default();
        let mut mid_send = MaskSendCache::default();
        let mut mid_below = false;
        let mut mid_owed = false;
        let mut tail_recv = MaskRecvCache::default();
        let (hidden, shape) = sample_hidden();
        let mut tail_hids = Vec::new();
        // (mask the head sends, the middle fails its own step)
        let steps: [(&[u32], bool); 4] = [(&a, false), (&a, false), (&b, true), (&b, false)];
        for (words, fail) in steps {
            let mut frames = sample_frames(Some(words));
            // The head keeps its cache across the middle's failure: the
            // middle decoded every frame it was sent.
            send_step_cached(&mut head, &mut frames, &mut head_send)
                .await
                .unwrap();
            let tail = async {
                if fail {
                    return;
                }
                let (hid, decoded) = cached_stage_read(&mut tail_up, &mut tail_recv).await;
                tail_hids.push(hid);
                let HiddenIn::Masked { words: got, .. } = decoded else {
                    panic!("{decoded:?}")
                };
                assert_eq!(got, words);
                tail_up
                    .send(&encode_masked_reply(StageReply::Token(1)))
                    .await
                    .unwrap();
            };
            let (reply, ()) = tokio::join!(
                cached_middle_step(
                    &mut mid_up,
                    &mut mid_down,
                    &mut mid_recv,
                    &mut mid_send,
                    &mut mid_below,
                    &mut mid_owed,
                    fail
                ),
                tail
            );
            let w = wait_masked_reply(&mut head, Duration::from_secs(5), &Default::default()).await;
            if fail {
                assert_eq!(reply, StageReply::Nack);
                assert!(matches!(w, MaskedWait::Nack), "{w:?}");
            } else {
                assert!(matches!(w, MaskedWait::Token(1)), "{w:?}");
            }
        }
        assert_eq!(tail_hids.len(), 3);
        assert_eq!(
            tail_hids[0],
            encode_hidden_frame(&hidden, shape, Some(&a)).unwrap()
        );
        assert_eq!(
            tail_hids[1],
            sample_repeat_frame(),
            "the middle re-encodes as a marker"
        );
        assert_eq!(
            tail_hids[2],
            encode_hidden_frame(&hidden, shape, Some(&b)).unwrap(),
            "the tail never saw b: it goes full"
        );
    }

    /// Every failed step on a link clears its send cache: an acknowledged
    /// NACK, an unacknowledged reply, silence, a failed plain wait, a write
    /// error. A good reply keeps it.
    #[tokio::test]
    async fn the_sender_forgets_the_mask_on_every_failed_step() {
        let words = ok_words();
        let replies = [
            (Some(StageReply::Nack), false),
            (Some(StageReply::NotAcked), false),
            (Some(StageReply::Plain(3)), false),
            (None, false),
            (Some(StageReply::Token(3)), true),
        ];
        for (reply, kept) in replies {
            let (mut server, mut client) = link().await;
            let mut send = MaskSendCache::default();
            send.record(0, &words);
            let mut frames = sample_frames(Some(&words));
            let tail = async {
                let _ = cached_stage_read(&mut server, &mut MaskRecvCache::default()).await;
                if let Some(r) = reply {
                    server.send(&encode_masked_reply(r)).await.unwrap();
                }
            };
            let ((w, _), ()) = tokio::join!(
                unproven_round(
                    &mut client,
                    &mut frames,
                    // Short only where no reply comes.
                    if reply.is_some() {
                        Duration::from_secs(5)
                    } else {
                        Duration::from_millis(100)
                    },
                    &NOT_OWED,
                    &mut send
                ),
                tail
            );
            assert_eq!(!send.is_empty(), kept, "{reply:?} {w:?}");
        }

        // A failed plain wait (the downstream went away).
        let (server, mut client) = link().await;
        drop(server);
        let mut send = MaskSendCache::default();
        send.record(0, &words);
        assert!(
            plain_reply_settled(&mut client, false, &Default::default(), &mut send)
                .await
                .is_err()
        );
        assert!(send.is_empty());

        // A write error.
        let (server, mut client) = link().await;
        drop(server);
        client.close().await;
        let mut send = MaskSendCache::default();
        send.record(0, &words);
        let mut frames = sample_frames(Some(&words));
        assert!(send_step_cached(&mut client, &mut frames, &mut send)
            .await
            .is_err());
        assert!(send.is_empty());
    }

    /// A stage that predates the marker reads every frame of a marker step,
    /// then fails on the I32 hidden exactly as for a full mask, and stays
    /// aligned.
    #[tokio::test]
    async fn an_old_stage_reads_every_frame_of_a_marker_step_then_fails() {
        let (mut server, mut client) = link().await;
        let words = ok_words();
        let mut send = MaskSendCache::default();
        send.record(0, &words);
        let mut frames = sample_frames(Some(&words));
        frames.pos = encode_wire_position(4);
        send_step_cached(&mut client, &mut frames, &mut send)
            .await
            .unwrap();
        assert_eq!(frames.hid, sample_repeat_frame());
        send_sample_step(&mut client, 6, None).await;
        let err = old_stage_read(&mut server, 2).await.unwrap_err();
        assert!(
            err.to_string()
                .contains("unexpected upstream hidden dtype I32"),
            "{err}"
        );
        let (floats, shape, pos) = old_stage_read(&mut server, 2).await.unwrap();
        let (hidden, hshape) = sample_hidden();
        assert_eq!((floats, shape, pos), (hidden, hshape, 6));
    }

    /// A malformed marker (non-zero padding, or more than one trailing row)
    /// is a bad mask, and a bad masked frame clears the receive cache: a
    /// marker after it misses.
    #[test]
    fn a_bad_masked_frame_clears_the_receive_cache() {
        let words = ok_words();
        let mut recv = MaskRecvCache::default();
        recv.commit(&words);
        // A row whose last element isn't the marker.
        let mut bad = sample_repeat_frame();
        bad.data[16..20].copy_from_slice(&7u32.to_le_bytes());
        let decoded = decode_hidden_frame(&bad).unwrap();
        assert!(matches!(decoded, HiddenIn::BadMask(_)), "{decoded:?}");
        assert!(matches!(
            resolve_hidden(decoded, &mut recv),
            HiddenIn::BadMask(_)
        ));
        let repeat = decode_hidden_frame(&sample_repeat_frame()).unwrap();
        assert_eq!(resolve_hidden(repeat, &mut recv), HiddenIn::MaskMiss);
    }

    /// A late mask-miss reply is discarded like any late masked reply (by the
    /// plain wait and by the drain before a masked step), but unlike the
    /// others it is no evidence that the chain masks.
    #[tokio::test]
    async fn a_late_mask_miss_reply_is_discarded_as_stale() {
        let (mut server, mut client) = link().await;
        server
            .send(&encode_masked_reply(StageReply::MaskMiss))
            .await
            .unwrap();
        server.send(&encode_token_reply(7)).await.unwrap();
        // Discarded, and no evidence that the chain masks.
        assert_eq!(
            wait_plain_reply(&mut client, false, &Default::default())
                .await
                .unwrap(),
            (7, false)
        );
        server
            .send(&encode_masked_reply(StageReply::MaskMiss))
            .await
            .unwrap();
        // The reply is on the socket before the drain looks.
        tokio::time::timeout(Duration::from_secs(5), client.wait_readable())
            .await
            .expect("the late reply arrives")
            .unwrap();
        assert!(!drain_unowed(&mut client, &Default::default())
            .await
            .unwrap());
        // Drained: the link is empty again.
        let empty = tokio::time::timeout(Duration::from_millis(200), client.wait_readable()).await;
        assert!(empty.is_err());
    }

    /// An embedder's injected link (a re-attach) can't be peeked: the drain
    /// before a masked step still finds nothing on an empty one, and drains a
    /// late reply already written, settling an owed reply as on TCP.
    #[tokio::test]
    async fn the_drain_works_on_an_injected_link() {
        let (near, far) = tokio::io::duplex(1 << 16);
        let mut client = ActivationClient::from_stream(Box::new(near));
        let mut server = ActivationServer::from_stream(Box::new(far));
        let mut reply_owed = true;
        assert!(
            !drain_late_replies(&mut client, &Default::default(), &mut reply_owed)
                .await
                .unwrap()
        );
        assert!(reply_owed, "nothing came, so the reply is still owed");
        server
            .send(&encode_masked_reply(StageReply::Token(34)))
            .await
            .unwrap();
        assert!(
            drain_late_replies(&mut client, &Default::default(), &mut reply_owed)
                .await
                .unwrap()
        );
        assert!(!reply_owed);
        assert!(client.is_connected());
        server.send(&encode_token_reply(19)).await.unwrap();
        assert_eq!(
            wait_plain_reply(&mut client, false, &Default::default())
                .await
                .unwrap(),
            (19, false)
        );
    }

    /// A late control ack on an injected link is drained and pays its debt.
    #[cfg(feature = "kv_coord")]
    #[tokio::test]
    async fn the_drain_pays_a_late_control_ack_on_an_injected_link() {
        let (near, far) = tokio::io::duplex(1 << 16);
        let mut client = ActivationClient::from_stream(Box::new(near));
        let mut server = ActivationServer::from_stream(Box::new(far));
        let owed = std::sync::atomic::AtomicU32::new(1);
        let ack = WireTensor::new(WireDType::I8, [1, 1, 2], vec![G_OPCODE_CAPTURE_ACK, 1]);
        server.send(&ack).await.unwrap();
        assert!(!drain_unowed(&mut client, &owed).await.unwrap());
        assert_eq!(owed.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(client.is_connected());
    }

    // ---- the mask-support probe ----

    /// A short probe wait for tests; the real one is `MASK_PROBE_TIMEOUT`.
    const TEST_PROBE: Duration = Duration::from_millis(60);

    /// The tail's step on a probe or a masked step, as `step_last` answers
    /// them (the model replaced by `tail_row`). Returns what it read.
    async fn new_tail_answer(up: &mut ActivationServer, cache: &mut MaskRecvCache) -> HiddenIn {
        let (hidden_in, _) = new_stage_read(up, 2).await;
        let hidden_in = resolve_hidden(hidden_in, cache);
        let reply = match &hidden_in {
            HiddenIn::Probe => StageReply::ProbeOk,
            HiddenIn::Masked { words, .. } => {
                let (row, shape) = tail_row();
                tail_masked_reply(Ok((row, shape)), words).0
            }
            other => panic!("expected a probe or a masked step, got {other:?}"),
        };
        up.send(&encode_masked_reply(reply)).await.unwrap();
        hidden_in
    }

    /// The middle's step on a probe (`step_middle`): forward its own probe
    /// and pass the answer up.
    async fn new_middle_probe(
        up: &mut ActivationServer,
        down: &mut ActivationClient,
        budget: Duration,
    ) {
        let (hidden_in, _) = new_stage_read(up, 2).await;
        assert_eq!(hidden_in, HiddenIn::Probe);
        let (reply, _) = middle_probe_step(
            down,
            probe_frames(&[10, 11]),
            budget,
            &Default::default(),
            &mut false,
            &mut false,
        )
        .await;
        up.send(&encode_masked_reply(reply)).await.unwrap();
    }

    /// The probe's exact frames: position 0, an I32 `[1,1,2]` hidden of one
    /// zero element and `MASK_PROBE`, the decode step's cross-KV header and
    /// one F32 `[1,1,1]` zero frame per tag. Its answer is `[-3, MASK_ACK]`.
    #[test]
    fn the_probe_frames_and_their_answer_have_exact_bytes() {
        let f = probe_frames(&[10, 11]);
        assert_eq!(f.pos, encode_wire_position(0));
        let mut hid = 0u32.to_le_bytes().to_vec();
        hid.extend_from_slice(&MASK_PROBE.to_le_bytes());
        assert_eq!(f.hid, WireTensor::new(WireDType::I32, [1, 1, 2], hid));
        assert_eq!(f.header, encode_cross_kv_header(0, &[(10, 0), (11, 0)]));
        let zero = WireTensor::new(WireDType::F32, [1, 1, 1], vec![0; 4]);
        assert_eq!(f.cross, vec![zero.clone(), zero]);
        assert!(f.mask.is_none(), "a probe carries no mask");
        assert!(probe_frames(&[]).cross.is_empty());
        let mut ok = (-3i32).to_le_bytes().to_vec();
        ok.extend_from_slice(&MASK_ACK.to_le_bytes());
        assert_eq!(
            encode_masked_reply(StageReply::ProbeOk),
            WireTensor::new(WireDType::I32, [1, 1, 2], ok)
        );
        assert_eq!(
            decode_stage_reply(&encode_masked_reply(StageReply::ProbeOk)).unwrap(),
            StageReply::ProbeOk
        );
    }

    /// New decoders read a probe before a repeat marker or a mask; anything
    /// but one zero row ending in `MASK_PROBE` is a bad masked frame.
    #[test]
    fn a_probe_hidden_decodes_as_a_probe_and_nothing_else_does() {
        let f = probe_frames(&[]);
        assert_eq!(decode_hidden_frame(&f.hid).unwrap(), HiddenIn::Probe);
        let i32s = |v: &[u32], shape: [u32; 3]| {
            WireTensor::new(
                WireDType::I32,
                shape,
                v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            )
        };
        // Wider rows are a probe too.
        assert_eq!(
            decode_hidden_frame(&i32s(&[0, 0, 0, MASK_PROBE], [1, 1, 4])).unwrap(),
            HiddenIn::Probe
        );
        for bad in [
            i32s(&[7, MASK_PROBE], [1, 1, 2]),
            i32s(&[0, MASK_PROBE, 0, MASK_PROBE], [1, 2, 2]),
            i32s(&[MASK_PROBE], [1, 1, 1]),
        ] {
            assert!(
                matches!(decode_hidden_frame(&bad).unwrap(), HiddenIn::BadMask(_)),
                "{bad:?}"
            );
        }
    }

    /// A chain that masks answers the probe at once; the head records the
    /// evidence, stops probing, and its masked step runs.
    #[tokio::test]
    async fn a_new_tail_acknowledges_the_probe_at_once_then_the_masked_step_runs() {
        let (mut up, mut head) = link().await;
        let mut latch = MaskLatch::default();
        assert!(needs_mask_probe(&latch, true, true));
        let mut recv = MaskRecvCache::default();
        let t0 = std::time::Instant::now();
        let ((wait, _), read) = tokio::join!(
            unowed_probe_round(
                &mut head,
                probe_frames(&[10, 11]),
                MASK_PROBE_TIMEOUT,
                &NOT_OWED
            ),
            new_tail_answer(&mut up, &mut recv)
        );
        assert!(t0.elapsed() < Duration::from_secs(2), "{:?}", t0.elapsed());
        assert_eq!(read, HiddenIn::Probe);
        head_probe_verdict(wait, &mut latch, std::time::Instant::now()).unwrap();
        assert!(
            !needs_mask_probe(&latch, true, true),
            "evidence: no more probes"
        );

        let words = ok_words();
        let (hidden, shape) = sample_hidden();
        let (tags, cross) = sample_cross();
        let mut frames = StepFrames {
            pos: encode_wire_position(0),
            hid: encode_hidden_frame(&hidden, shape, Some(&words)).unwrap(),
            header: encode_cross_kv_header(0, &tags),
            cross,
            mask: Some(words),
        };
        let mut send = MaskSendCache::default();
        let ((wait, _), _) = tokio::join!(
            unproven_round(
                &mut head,
                &mut frames,
                MASK_PROBE_TIMEOUT,
                &NOT_OWED,
                &mut send
            ),
            new_tail_answer(&mut up, &mut recv)
        );
        assert!(
            matches!(wait, MaskedWait::Token(t) if t == b'"' as i32),
            "{wait:?}"
        );
    }

    /// An older tail (the relay read before masks) reads every probe frame,
    /// the cross-KV header's count included, rejects the hidden and answers
    /// nothing. The head gives up at its short probe wait, latches with the
    /// upgrade message, and the link stays aligned for the next plain step.
    #[tokio::test]
    async fn an_old_tail_leaves_the_probe_unanswered_and_the_head_latches_quickly() {
        for i in 0..25 {
            let (mut up, mut head) = link().await;
            let mut latch = MaskLatch::default();
            let t0 = std::time::Instant::now();
            let ((wait, _), old) = tokio::join!(
                unowed_probe_round(&mut head, probe_frames(&[10, 11]), TEST_PROBE, &NOT_OWED),
                old_stage_read(&mut up, 2)
            );
            let took = t0.elapsed();
            let why = old.unwrap_err().to_string();
            assert!(
                why.contains("hidden dtype"),
                "{i}: rejected at the hidden: {why}"
            );
            let (e, kind) =
                head_probe_verdict(wait, &mut latch, std::time::Instant::now()).unwrap_err();
            assert!(e.to_string().contains(UPGRADE_EVERY_STAGE), "{e}");
            // A restarted new stage still loading its model is silent too.
            assert!(
                e.to_string()
                    .contains("a stage that is still loading its model answers the same way"),
                "{e}"
            );
            assert_eq!(kind, Some(GrammarFailure::Upgrade));
            assert!(took >= TEST_PROBE, "{i}: {took:?}");
            assert!(took < Duration::from_secs(5), "{i}: {took:?}");
            assert!(latch.refusal(std::time::Instant::now()).is_err(), "latched");
            // The next plain step: read whole by the old stage, answered.
            send_sample_step(&mut head, 0, None).await;
            let (_, shape, pos) = old_stage_read(&mut up, 2).await.unwrap();
            assert_eq!((shape, pos), (sample_hidden().1, 0), "{i}: aligned");
            up.send(&encode_token_reply(42)).await.unwrap();
            assert_eq!(
                wait_plain_reply(&mut head, false, &Default::default())
                    .await
                    .unwrap(),
                (42, false)
            );
        }
    }

    /// A probe changes no state at a new stage: the receive cache keeps its
    /// last mask, and the head's send cache isn't touched.
    #[tokio::test]
    async fn a_probe_touches_no_mask_cache() {
        let words = ok_words();
        let (mut up, mut head) = link().await;
        let mut recv = MaskRecvCache::default();
        recv.commit(&words);
        let ((wait, _), _) = tokio::join!(
            unowed_probe_round(
                &mut head,
                probe_frames(&[10, 11]),
                MASK_PROBE_TIMEOUT,
                &NOT_OWED
            ),
            new_tail_answer(&mut up, &mut recv)
        );
        assert!(matches!(wait, MaskedWait::ProbeOk), "{wait:?}");
        assert_eq!(recv.last(), Some(words.as_slice()));
        assert_eq!(resolve_hidden(HiddenIn::Probe, &mut recv), HiddenIn::Probe);
        assert_eq!(recv.last(), Some(words.as_slice()));
    }

    /// Head → middle → tail: the middle forwards its own probe and passes
    /// the tail's answer up. A middle's probe wait is shorter than the stage
    /// above it.
    #[tokio::test]
    async fn a_middle_relays_the_probe_and_its_answer() {
        for k in 1..5 {
            assert!(
                probe_wait_budget(MASK_PROBE_TIMEOUT, k)
                    < probe_wait_budget(MASK_PROBE_TIMEOUT, k + 1)
            );
        }
        assert_eq!(probe_wait_budget(MASK_PROBE_TIMEOUT, 1), MASK_PROBE_TIMEOUT);
        let (mut mid_up, mut head) = link().await;
        let (mut tail_up, mut mid_down) = link().await;
        let mut recv = MaskRecvCache::default();
        let mut latch = MaskLatch::default();
        let ((wait, _), _, read) = tokio::join!(
            unowed_probe_round(
                &mut head,
                probe_frames(&[10, 11]),
                probe_wait_budget(MASK_PROBE_TIMEOUT, 2),
                &NOT_OWED
            ),
            new_middle_probe(
                &mut mid_up,
                &mut mid_down,
                probe_wait_budget(MASK_PROBE_TIMEOUT, 1)
            ),
            new_tail_answer(&mut tail_up, &mut recv)
        );
        assert_eq!(read, HiddenIn::Probe);
        head_probe_verdict(wait, &mut latch, std::time::Instant::now()).unwrap();
        assert!(!needs_mask_probe(&latch, true, true));
    }

    /// Head → middle → old tail: the middle's shorter wait runs out first and
    /// its not-acknowledged answer reaches the head inside the head's wait.
    #[tokio::test]
    async fn a_middle_above_an_old_tail_answers_the_probe_inside_the_heads_wait() {
        for i in 0..10 {
            let (mut mid_up, mut head) = link().await;
            let (mut tail_up, mut mid_down) = link().await;
            let mut latch = MaskLatch::default();
            // A 2 s base gives the head a 400 ms margin over the middle, so a
            // loaded test runner can't let the head's own timer win the race.
            let base = std::time::Duration::from_secs(2);
            let head_budget = probe_wait_budget(base, 2);
            let t0 = std::time::Instant::now();
            let ((wait, _), _, old) = tokio::join!(
                unowed_probe_round(&mut head, probe_frames(&[10, 11]), head_budget, &NOT_OWED),
                new_middle_probe(&mut mid_up, &mut mid_down, probe_wait_budget(base, 1)),
                old_stage_read(&mut tail_up, 2)
            );
            assert!(old.is_err());
            assert!(t0.elapsed() < head_budget, "{i}: {:?}", t0.elapsed());
            assert!(
                matches!(&wait, MaskedWait::Unacked(m) if m.contains("relayed")),
                "{i}: the middle's answer, not the head's own timeout: {wait:?}"
            );
            assert!(head_probe_verdict(wait, &mut latch, std::time::Instant::now()).is_err());
            assert!(latch.refusal(std::time::Instant::now()).is_err());
        }
    }

    /// A slow but new tail whose answer arrives after the head gave up: the
    /// next structured-output request drains it before the refusal, and the
    /// acknowledged late answer clears the latch.
    #[tokio::test]
    async fn a_late_probe_answer_clears_the_latch_on_the_next_request() {
        for i in 0..20 {
            let (mut up, mut head) = link().await;
            let mut latch = MaskLatch::default();
            let ((wait, _), _) = tokio::join!(
                unowed_probe_round(&mut head, probe_frames(&[10, 11]), TEST_PROBE, &NOT_OWED),
                new_stage_read(&mut up, 2)
            );
            assert!(head_probe_verdict(wait, &mut latch, std::time::Instant::now()).is_err());
            assert!(
                !drain_unowed(&mut head, &Default::default()).await.unwrap(),
                "{i}: nothing yet"
            );
            up.send(&encode_masked_reply(StageReply::ProbeOk))
                .await
                .unwrap();
            until_readable(&mut head).await;
            assert!(
                drain_unowed(&mut head, &Default::default()).await.unwrap(),
                "{i}: the late answer"
            );
            latch.clear();
            assert!(latch.refusal(std::time::Instant::now()).is_ok());
            assert!(!needs_mask_probe(&latch, true, true), "{i}: evidence");
        }
    }

    /// In a probe's wait every reply but its own answer (or an acknowledged
    /// NACK) is a late one: skipped (acknowledged ones counted as evidence)
    /// while the wait goes on. A plain wait and the drain skip a late probe
    /// answer the same way.
    #[tokio::test]
    async fn the_probe_wait_skips_late_replies() {
        let (mut up, mut head) = link().await;
        for r in [
            encode_token_reply(4),
            encode_masked_reply(StageReply::Token(5)),
            encode_masked_reply(StageReply::MaskMiss),
            encode_masked_reply(StageReply::ProbeOk),
        ] {
            up.send(&r).await.unwrap();
        }
        let (wait, late_ack) = wait_probe_reply(&mut head, TEST_PROBE, &Default::default()).await;
        assert!(matches!(wait, MaskedWait::ProbeOk), "{wait:?}");
        assert!(late_ack);
        // An acknowledged NACK answers the probe: a stage that masks failed it.
        up.send(&encode_masked_reply(StageReply::Nack))
            .await
            .unwrap();
        let (wait, _) = wait_probe_reply(&mut head, TEST_PROBE, &Default::default()).await;
        assert!(matches!(wait, MaskedWait::Nack), "{wait:?}");
        // Only a mask miss before it: no evidence, and the wait runs out.
        up.send(&encode_masked_reply(StageReply::MaskMiss))
            .await
            .unwrap();
        let (wait, late_ack) = wait_probe_reply(&mut head, TEST_PROBE, &Default::default()).await;
        assert!(matches!(wait, MaskedWait::TimedOut(_)), "{wait:?}");
        assert!(!late_ack);

        up.send(&encode_masked_reply(StageReply::ProbeOk))
            .await
            .unwrap();
        up.send(&encode_token_reply(42)).await.unwrap();
        assert_eq!(
            wait_plain_reply(&mut head, false, &Default::default())
                .await
                .unwrap(),
            (42, true)
        );
        up.send(&encode_masked_reply(StageReply::ProbeOk))
            .await
            .unwrap();
        up.send(&encode_masked_reply(StageReply::Token(7)))
            .await
            .unwrap();
        let w = wait_masked_reply(&mut head, TEST_PROBE, &Default::default()).await;
        assert!(matches!(w, MaskedWait::Token(7)), "{w:?}");
    }

    /// A latch set by an unanswered probe refuses for a minute; one set by a
    /// masked step keeps ten. Either way the next request after it probes.
    /// Only a structured-output task on a multi-stage pipeline without
    /// evidence probes.
    #[test]
    fn a_probe_latch_re_probes_after_a_minute() {
        let t0 = std::time::Instant::now();
        let sec = Duration::from_secs(1);
        let mut latch = MaskLatch::default();
        latch.trip_probe(t0);
        assert!(latch.refusal(t0 + MASK_PROBE_REPROBE_AFTER - sec).is_err());
        assert!(latch.refusal(t0 + MASK_PROBE_REPROBE_AFTER).is_ok());
        assert!(needs_mask_probe(&latch, true, true));

        let mut latch = MaskLatch::default();
        latch.on_evidence();
        assert!(!needs_mask_probe(&latch, true, true));
        latch.trip(t0);
        assert!(latch.refusal(t0 + MASK_PROBE_REPROBE_AFTER).is_err());
        assert!(latch.refusal(t0 + MASK_LATCH_REPROBE).is_ok());
        assert!(needs_mask_probe(&latch, true, true));

        assert!(
            !needs_mask_probe(&MaskLatch::default(), true, false),
            "plain task"
        );
        assert!(
            !needs_mask_probe(&MaskLatch::default(), false, true),
            "one stage"
        );
        // A masked step's acknowledged reply is evidence too.
        let mut latch = MaskLatch::default();
        head_masked_token(MaskedWait::Token(3), &mut latch, t0).unwrap();
        assert!(!needs_mask_probe(&latch, true, true));
        let mut latch = MaskLatch::default();
        let _ = head_masked_token(MaskedWait::Nack, &mut latch, t0);
        assert!(!needs_mask_probe(&latch, true, true));
    }

    /// A middle whose own downstream is gone can't forward the probe: it
    /// answers the acknowledged NACK (a stage that masks failed the step),
    /// and the head fails the task at once without latching or naming an
    /// upgrade.
    #[tokio::test]
    async fn a_middle_that_loses_its_downstream_fails_the_probe_without_a_latch() {
        for i in 0..20 {
            let (mut mid_up, mut head) = link().await;
            let (mut tail_up, mut mid_down) = link().await;
            tail_up.close().await;
            drop(tail_up);
            let mut latch = MaskLatch::default();
            let t0 = std::time::Instant::now();
            let ((wait, _), _) = tokio::join!(
                unowed_probe_round(
                    &mut head,
                    probe_frames(&[10, 11]),
                    MASK_PROBE_TIMEOUT,
                    &NOT_OWED
                ),
                new_middle_probe(
                    &mut mid_up,
                    &mut mid_down,
                    probe_wait_budget(MASK_PROBE_TIMEOUT, 1)
                )
            );
            assert!(
                t0.elapsed() < MASK_PROBE_TIMEOUT / 4,
                "{i}: {:?}",
                t0.elapsed()
            );
            let (e, kind) =
                head_probe_verdict(wait, &mut latch, std::time::Instant::now()).unwrap_err();
            assert!(!e.to_string().contains(UPGRADE_EVERY_STAGE), "{i}: {e}");
            assert_eq!(kind, Some(GrammarFailure::Nack), "{i}");
            assert!(
                latch.refusal(std::time::Instant::now()).is_ok(),
                "{i}: no latch"
            );
        }
    }
}
