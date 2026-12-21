//! OpenAI-compatible HTTP server.
//!
//! Mirrors the subset of `cascadia/api/server.py` needed for parity with PR
//! #2's e2e bench: `/health`, `/v1/models`, `/v1/chat/completions`
//! (non-streaming + SSE streaming). Tools, logprobs, /events, /state,
//! Ollama dialect deferred — see Phase 5 follow-up.

pub mod decisions;
mod generation_info;
#[cfg(test)]
mod spec_schema;
pub use generation_info::{read_model_generation_info, ModelGenerationInfo};

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{header, StatusCode};
use axum::response::IntoResponse;
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use cascadia_runner::Runner;
use cascadia_types::{ChatTurn, GenerationTask};
use futures::stream::{self, Stream};
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tracing::{info, warn};
use uuid::Uuid;

/// Maximum HTTP request body the chat-completions endpoint accepts. 64
/// KiB is plenty for any legitimate chat completion (prompt + system +
/// few past turns); 1 MiB-class adversarial bodies are rejected with
/// 413 Payload Too Large. Increase only with awareness of the
/// downstream KV-cache cost (attention is O(seq²)).
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 * 1024;

/// Default cap on concurrent chat-completion requests. The single
/// engine processes one task at a time anyway, so a small queue is
/// healthier than unbounded admission. Adjustable via
/// [`Config::max_concurrent_requests`].
pub const DEFAULT_MAX_CONCURRENT: usize = 16;

/// Default cap on concurrent decision requests (`/v1/decisions`, `/v1/systemone`), a pool of
/// its own so decisions and chat never take each other's permits: up to
/// [`DEFAULT_MAX_CONCURRENT`] chat plus this many decision requests are admitted at once. Like
/// chat's, it bounds admission and queue depth, not parallelism: the engine still runs one pass
/// at a time. Adjustable via
/// [`Config::max_concurrent_decisions`] (the CLI's `--max-decision-requests`).
pub const DEFAULT_MAX_CONCURRENT_DECISIONS: usize = 16;

/// Default cap on tokenized prompt length passed to the engine.
/// Bounded so a 64 KiB JSON body of "a"*N characters that compresses
/// to a multi-million-token prompt cannot trigger O(seq²) GPU work.
/// Mirrors the Llama-3.1 default 128 K context window minus headroom.
pub const DEFAULT_MAX_PROMPT_BYTES: usize = 32 * 1024;

/// Live request/token counters bumped on the chat hot path. Shared (via
/// `Arc`) with the dashboard's `/api/stats`. Defined in `cascadia-types`
/// (re-exported here) so the dashboard can read it without depending on
/// this whole HTTP-server crate.
pub use cascadia_types::ApiStats;

/// Reconcile per-request and global streaming counters together. A final
/// authoritative count replaces estimates, including when it is lower.
fn record_stream_tokens(
    chunk: &cascadia_types::Chunk,
    stats: &ApiStats,
    completion: &std::sync::atomic::AtomicU32,
) {
    let before = completion.load(Ordering::Relaxed);
    let mut after = before;
    chunk.accumulate_tokens(&mut after);
    completion.store(after, Ordering::Relaxed);
    if after >= before {
        stats
            .tokens_total
            .fetch_add(u64::from(after - before), Ordering::Relaxed);
    } else {
        stats
            .tokens_total
            .fetch_sub(u64::from(before - after), Ordering::Relaxed);
    }
}

/// RAII guard: bumps `requests_in_flight` on construction and decrements it
/// on drop, so the gauge is correct even on early return, client disconnect,
/// or a mid-stream engine error. Mirrors into the Prometheus
/// `cascadia_inflight_tasks` gauge (#16) so both the dashboard and
/// `/metrics` see the same lifecycle.
struct InFlightGuard(Arc<ApiStats>);

impl InFlightGuard {
    fn new(stats: Arc<ApiStats>) -> Self {
        stats.requests_in_flight.fetch_add(1, Ordering::Relaxed);
        cascadia_metrics::INFLIGHT_TASKS.inc();
        InFlightGuard(stats)
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.0.requests_in_flight.fetch_sub(1, Ordering::Relaxed);
        cascadia_metrics::INFLIGHT_TASKS.dec();
    }
}

/// Count a pre-engine rejection in `cascadia_api_rejected_total`. Reasons
/// are a closed set — see the metric's docs in `cascadia-metrics`.
fn count_rejected(reason: &str) {
    cascadia_metrics::API_REJECTED_TOTAL
        .with_label_values(&[reason])
        .inc();
}

#[derive(Clone)]
pub struct AppState {
    pub runner: Arc<Runner>,
    pub model_id: String,
    pub permits: Arc<Semaphore>,
    /// Admission for decision requests, separate from chat's [`AppState::permits`]. A decision
    /// holds one from before its encode until its last pass (a tournament's finals included).
    pub decision_permits: Arc<Semaphore>,
    /// Live counters, shared with the dashboard. See [`ApiStats`].
    pub stats: Arc<ApiStats>,
    pub max_prompt_bytes: usize,
    /// Pre-built minijinja environment for the model's HF chat template (from
    /// tokenizer_config.json's `chat_template` field or a sibling
    /// `chat_template.jinja`), parsed ONCE at router construction. When set,
    /// /v1/chat/completions renders messages through it; when None (no template
    /// or a parse error), falls back to the legacy "role: content\n…" join.
    pub chat_env: Option<Arc<minijinja::Environment<'static>>>,
    pub bos_token: Arc<str>,
    pub eos_token: Arc<str>,
    /// Engines that own their native chat templating (ov-genai): defer to the
    /// engine for the thinking-ON path and only render here when thinking is
    /// OFF (to inject the empty `<think></think>`). Keeps the working
    /// thinking-on path byte-identical to the engine's native render.
    pub defer_template_on_thinking: bool,
    /// The engine applies the model's chat template itself (sycl-llama: the
    /// llama-server child renders the GGUF template on the structured turns
    /// the task carries). Render here is a placeholder so the empty-prompt
    /// guard stays honest; tools flow through GenerationTask, so the
    /// no-template refusal does not apply.
    pub engine_applies_template: bool,
    /// The chat template distinguishes OpenAI's `reasoning_effort` words
    /// (probed at load: "low" and "medium" render differently). When true the
    /// caller's own word reaches the template; when false the GLM high/max
    /// mapping applies. See [`EffortArgs`].
    pub effort_words: bool,
    /// Special-token message framing to translate back into text delimiters
    /// (Inkling). See [`MarkerDialect`].
    pub marker_dialect: Option<MarkerDialect>,
    /// Pipeline readiness for `/health`. Starts `true`; a completion that fails
    /// with a 5xx (e.g. the distributed pipeline dropped a peer link) flips it
    /// `false`, a success flips it back `true` — so `/health` reflects the real
    /// state of the chain instead of always returning 200 while requests 503.
    pub ready: Arc<std::sync::atomic::AtomicBool>,
    /// Values for the sampling fields a request leaves unset. See
    /// [`GenerationDefaults`].
    pub generation_defaults: GenerationDefaults,
    /// Idle time after which a stream sends an SSE keep-alive comment. See
    /// [`SSE_KEEPALIVE_INTERVAL`].
    pub sse_keepalive: Duration,
    /// Decision models (`decision.json` next to the weights): serves `/v1/systemone`. `None` for a
    /// plain chat model, which answers decision routes with 501.
    pub decisions: Option<Arc<decisions::DecisionService>>,
    /// `--decision-dump FILE`, opened once at startup (0600, no symlinks): one JSON line per
    /// decision pass. Records request-derived token ids.
    pub decision_dump: Option<Arc<DecisionDump>>,
}

/// Where the dump's bytes go: the opened file, or a test double.
pub(crate) trait DumpSink: std::io::Write + Send {
    /// Cut the file back to `len` bytes (drops a torn tail after a failed write).
    fn truncate_to(&mut self, len: u64) -> std::io::Result<()>;
}

impl DumpSink for std::fs::File {
    fn truncate_to(&mut self, len: u64) -> std::io::Result<()> {
        self.set_len(len)
    }
}

/// The open `--decision-dump` file and its optional size cap (`--decision-dump-max-bytes`).
/// Closes for good (a latch) once a request would pass the cap or a write fails, so the file is
/// always a prefix of the run's requests, whole lines only.
pub struct DecisionDump {
    /// Set once: checked before a request's lines are cloned or serialized.
    closed: std::sync::atomic::AtomicBool,
    pub(crate) file: std::sync::Mutex<DumpFile>,
}

pub(crate) struct DumpFile {
    sink: Box<dyn DumpSink>,
    /// File size so far (the length found at open plus every byte appended since).
    len: u64,
    max_bytes: Option<u64>,
}

impl DecisionDump {
    pub(crate) fn new(sink: Box<dyn DumpSink>, len: u64, max_bytes: Option<u64>) -> Self {
        Self {
            closed: std::sync::atomic::AtomicBool::new(false),
            file: std::sync::Mutex::new(DumpFile {
                sink,
                len,
                max_bytes,
            }),
        }
    }

    /// Open `path` as the OSS server opens `--decision-dump` (append, mode 0600; a symlink, a
    /// non-regular file, a file with other hard links or another user's file is refused),
    /// appending after what the file already holds, closing once it reaches `max_bytes` when set.
    /// For embedders passing a dump to [`decisions::evaluate_with`]; the line format is the
    /// tools' (docs/DECISIONS.md), not a stable interface.
    pub fn open(path: &std::path::Path, max_bytes: Option<u64>) -> std::io::Result<Self> {
        let file = open_decision_dump(path)?;
        let len = file.metadata().map_or(0, |m| m.len());
        Ok(Self::new(Box::new(file), len, max_bytes))
    }

    /// No later request is written: skip the clone and the serialization.
    pub(crate) fn is_closed(&self) -> bool {
        self.closed.load(std::sync::atomic::Ordering::Acquire)
    }

    /// The file's size as counted (tests).
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> u64 {
        self.file.lock().unwrap_or_else(|e| e.into_inner()).len
    }

    fn close(&self, why: &str) {
        if !self.closed.swap(true, std::sync::atomic::Ordering::AcqRel) {
            tracing::warn!("--decision-dump {why}; later requests are not recorded");
        }
    }

    /// Append one request's lines whole. Once they would pass the cap, nothing more is written,
    /// this request's lines nor any later request's. A failed write drops the bytes it left
    /// (or, if the file cannot be cut back, counts them) and closes the dump.
    pub(crate) fn append(&self, lines: &[u8]) -> std::io::Result<()> {
        // A poisoned lock (a panic mid-write) must not take the endpoint down: keep the state.
        let mut f = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_closed() {
            return Ok(());
        }
        let after = f.len.saturating_add(lines.len() as u64);
        if f.max_bytes.is_some_and(|m| after > m) {
            self.close("reached --decision-dump-max-bytes");
            return Ok(());
        }
        let mut written = 0;
        while written < lines.len() {
            match f.sink.write(&lines[written..]) {
                Ok(0) => {
                    return Err(self.write_failed(
                        &mut f,
                        written,
                        std::io::ErrorKind::WriteZero.into(),
                    ))
                }
                Ok(n) => written += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(self.write_failed(&mut f, written, e)),
            }
        }
        f.len = after;
        if f.max_bytes.is_some_and(|m| f.len >= m) {
            self.close("reached --decision-dump-max-bytes");
        }
        Ok(())
    }

    fn write_failed(&self, f: &mut DumpFile, written: usize, e: std::io::Error) -> std::io::Error {
        if written > 0 {
            let base = f.len;
            if f.sink.truncate_to(base).is_err() {
                f.len = base.saturating_add(written as u64);
            }
        }
        self.close("write failed");
        e
    }
}

/// How long a stream may go without sending anything before it sends the SSE
/// comment `: keep-alive`. One-shot engines produce no bytes until
/// their whole answer is done; proxies with a 60 s idle timeout would cut
/// such a stream. A comment, not a `data:` frame: OpenAI clients skip it.
pub const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// The SSE keep-alive comment line (see [`SSE_KEEPALIVE_INTERVAL`]).
const SSE_KEEPALIVE_COMMENT: &str = ": keep-alive\n\n";

#[derive(Clone, Debug, Default)]
pub struct ChatTemplateConfig {
    pub template: Option<String>,
    pub bos_token: Option<String>,
    pub eos_token: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub max_body_bytes: usize,
    pub max_concurrent_requests: usize,
    /// See [`DEFAULT_MAX_CONCURRENT_DECISIONS`].
    pub max_concurrent_decisions: usize,
    pub max_prompt_bytes: usize,
    pub chat_template: ChatTemplateConfig,
    /// See [`AppState::defer_template_on_thinking`]. Set by the CLI for ov-genai.
    pub defer_template_on_thinking: bool,
    /// See [`AppState::engine_applies_template`]. Set by the CLI for sycl-llama.
    pub engine_applies_template: bool,
    /// See [`MarkerDialect`]; the CLI loads it with [`MarkerDialect::load`].
    pub marker_dialect: Option<MarkerDialect>,
    /// See [`AppState::decisions`]; the CLI loads it with [`decisions::DecisionService::load`].
    pub decisions: Option<Arc<decisions::DecisionService>>,
    /// See [`AppState::decision_dump`]. Startup only (the CLI's `--decision-dump`), never an env var.
    pub decision_dump: Option<std::path::PathBuf>,
    /// Stop writing the dump once a request's lines would take it past this many bytes; no later
    /// request is written either (`None`: unlimited).
    pub decision_dump_max_bytes: Option<u64>,
    /// What a request that leaves `max_tokens`/`temperature`/`top_p` unset
    /// gets. See [`GenerationDefaults`]; the CLI resolves it per model.
    pub generation_defaults: GenerationDefaults,
    /// See [`AppState::sse_keepalive`]; [`SSE_KEEPALIVE_INTERVAL`] by default.
    pub sse_keepalive: Duration,
}

/// Output-token limit for a request that sets none, when the model's context
/// window is unknown (the repo's default context: sycl-llama `--llama-ctx`,
/// the sparse-moe staged max sequence).
pub const DEFAULT_MAX_TOKENS: u32 = 4096;

/// Server-wide values for the sampling fields a request leaves unset (or
/// sends as `null`). No limit means "until the model stops", sent
/// to the engines as one context window (`max_tokens`); `temperature`/`top_p`
/// come from the model's `generation_config.json`, else the OpenAI default 1.
/// The CLI resolves these per model (`--default-max-tokens`,
/// `--default-temperature`); the defaults here are the no-model fallback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerationDefaults {
    pub max_tokens: u32,
    pub temperature: f32,
    /// `temperature` is only the OpenAI default 1: no flag or model file
    /// gave one. Requests that set none are marked
    /// ([`cascadia_types::SamplingParams::temperature_unset`]) so an engine
    /// with its own default applies that.
    pub temperature_unset: bool,
    pub top_p: f32,
    /// The model's context window when a real source gives it (the engine's
    /// own limit or `config.json`), never the [`DEFAULT_MAX_TOKENS`] fallback
    /// or `--default-max-tokens`. An explicit request limit above it is sent
    /// as the window. When it is known the API also ends every generation
    /// with `length` once the prompt plus the answer fill it, on engines that
    /// do not stop there themselves (see [`WindowGuard`]).
    pub context_window: Option<u32>,
}

impl Default for GenerationDefaults {
    fn default() -> Self {
        Self {
            max_tokens: DEFAULT_MAX_TOKENS,
            temperature: 1.0,
            temperature_unset: true,
            top_p: 1.0,
            context_window: None,
        }
    }
}

impl GenerationDefaults {
    /// The limit sent to the engine for a request that asked for
    /// `requested`: the server default when unset, else the request's own
    /// limit, at most the known context window.
    pub fn max_tokens_for(&self, requested: Option<u32>) -> u32 {
        match (requested, self.context_window) {
            (None, _) => self.max_tokens,
            (Some(n), Some(window)) => n.min(window),
            (Some(n), None) => n,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_concurrent_requests: DEFAULT_MAX_CONCURRENT,
            max_concurrent_decisions: DEFAULT_MAX_CONCURRENT_DECISIONS,
            max_prompt_bytes: DEFAULT_MAX_PROMPT_BYTES,
            chat_template: ChatTemplateConfig::default(),
            defer_template_on_thinking: false,
            engine_applies_template: false,
            marker_dialect: None,
            decisions: None,
            decision_dump: None,
            decision_dump_max_bytes: None,
            generation_defaults: GenerationDefaults::default(),
            sse_keepalive: SSE_KEEPALIVE_INTERVAL,
        }
    }
}

/// Message framing made of SPECIAL tokens (Inkling): the model emits
/// `<|message_model|><|content_thinking|>…<|end_message|>` for its scratchpad,
/// `<|message_model|><|content_text|>…<|end_message|>` for the answer and
/// `<|message_model|>NAME<|content_invoke_tool_json|>{"name":…,"args":…}<|end_message|>`
/// for a tool call. Engines decode with special tokens stripped, so that
/// framing vanishes from the text stream and the reasoning is glued to the
/// answer. The API reads the marker ids off each chunk instead and re-inserts
/// the textual delimiters every other served template uses (`<think>…</think>`,
/// Hermes `<tool_call>{"name","arguments"}</tool_call>`), so the response side
/// keeps a single dialect.
///
/// An engine that hands out text only (ov-genai) keeps the special tokens in
/// its decode instead ([`Self::in_text`]): [`MarkerFilter`] then reads the same
/// markers off the text (the marker strings, also split across chunks) and
/// drops the text of every other special token, as a stripped decode would.
///
/// Muse Glimmer frames by recipient instead ([`MarkerIds::Recipient`]):
/// `<|start|>assistant to=self<|message|>…<|eom|>` is its reasoning, `to=user`
/// and `to=commentary` are visible text, any other recipient is a tool call.
/// The prompt ends with `<|start|>assistant`, so a reply begins inside a header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarkerDialect {
    pub ids: MarkerIds,
    /// The text of every other special token (`special: true` in
    /// `added_tokens_decoder`), dropped where it appears in chunk text.
    pub specials: Vec<String>,
    /// The engine keeps special tokens in its text, so the markers are read
    /// off the text. Off (the default from [`Self::load`]), only ids are read
    /// and text passes as is: an engine that strips special tokens can only
    /// carry `<|…|>` text the model wrote as ordinary tokens. The CLI sets it
    /// for ov-genai.
    pub in_text: bool,
}

/// The marker token ids of each framing a [`MarkerDialect`] can translate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerIds {
    Inkling {
        message_model: i64,
        content_text: i64,
        content_thinking: i64,
        end_message: i64,
        invoke_tool_json: i64,
    },
    Recipient {
        start: i64,
        message: i64,
        eom: i64,
        eot: i64,
    },
}

impl MarkerIds {
    /// Every marker's text and id.
    fn table(&self) -> Vec<(&'static str, i64)> {
        match *self {
            Self::Inkling {
                message_model,
                content_text,
                content_thinking,
                end_message,
                invoke_tool_json,
            } => MARKER_TEXTS
                .into_iter()
                .zip([
                    message_model,
                    content_text,
                    content_thinking,
                    end_message,
                    invoke_tool_json,
                ])
                .collect(),
            Self::Recipient {
                start,
                message,
                eom,
                eot,
            } => RECIPIENT_MARKER_TEXTS
                .into_iter()
                .zip([start, message, eom, eot])
                .collect(),
        }
    }
}

/// The marker strings of [`MarkerIds::Recipient`], in its field order.
const RECIPIENT_MARKER_TEXTS: [&str; 4] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];

/// What a chat template that frames by recipient writes for past reasoning.
/// No other served template contains it.
const RECIPIENT_FRAMING: &str = "<|start|>assistant to=self<|message|>";

/// The marker strings of [`MarkerIds::Inkling`], in its field order.
const MARKER_TEXTS: [&str; 5] = [
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_invoke_tool_json|>",
];

impl MarkerDialect {
    /// Read the marker ids from `<tok_dir>/tokenizer_config.json`
    /// (`added_tokens_decoder`) when `template` frames its output with
    /// `<|content_thinking|>`, or from `<tok_dir>/tokenizer.json` when it
    /// frames by recipient; `None` for every other template.
    pub fn load(tok_dir: &std::path::Path, template: Option<&str>) -> Option<Self> {
        let template = template?;
        if !template.contains("<|content_thinking|>") {
            if template.contains(RECIPIENT_FRAMING) {
                return Self::load_recipient(tok_dir);
            }
            // This template does not frame its output with special tokens;
            // there is nothing to translate. Silent None is correct here.
            return None;
        }
        // From here the template DOES frame with markers, so failing to resolve
        // the ids is a broken export, not an ordinary non-marker template. Warn
        // instead of silently returning None (which strips the markers from the
        // stream and glues the model's reasoning into the visible answer).
        let cfg = tok_dir.join("tokenizer_config.json");
        let v = match std::fs::read(&cfg)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        {
            Some(v) => v,
            None => {
                warn!(
                    path = %cfg.display(),
                    "chat template frames output with <|content_thinking|> but tokenizer_config.json could not be read/parsed; marker translation disabled (reasoning may be merged into the answer)"
                );
                return None;
            }
        };
        let table = match v.get("added_tokens_decoder").and_then(|t| t.as_object()) {
            Some(t) => t,
            None => {
                warn!(
                    "marker-framed template but tokenizer_config.json has no added_tokens_decoder object; marker translation disabled (reasoning may be merged into the answer)"
                );
                return None;
            }
        };
        let id_of = |name: &str| -> Option<i64> {
            table.iter().find_map(|(id, tok)| {
                (tok.get("content")?.as_str()? == name).then(|| id.parse::<i64>().ok())?
            })
        };
        let need = |name: &str| -> Option<i64> {
            let id = id_of(name);
            if id.is_none() {
                warn!(
                    token = name,
                    "marker-framed template but this marker token id is missing/unparseable in added_tokens_decoder; marker translation disabled (reasoning may be merged into the answer)"
                );
            }
            id
        };
        let mut specials: Vec<String> = table
            .values()
            .filter(|tok| tok.get("special").and_then(|v| v.as_bool()) == Some(true))
            .filter_map(|tok| tok.get("content")?.as_str())
            .filter(|t| !t.is_empty() && !MARKER_TEXTS.contains(t))
            .map(str::to_owned)
            .collect();
        specials.sort();
        specials.dedup();
        let d = Self {
            ids: MarkerIds::Inkling {
                message_model: need(MARKER_TEXTS[0])?,
                content_text: need(MARKER_TEXTS[1])?,
                content_thinking: need(MARKER_TEXTS[2])?,
                end_message: need(MARKER_TEXTS[3])?,
                invoke_tool_json: need(MARKER_TEXTS[4])?,
            },
            specials,
            in_text: false,
        };
        info!(
            ?d,
            "chat template frames output with special tokens; translating markers"
        );
        Some(d)
    }

    /// [`MarkerIds::Recipient`] from `tokenizer.json`: these exports' own
    /// `tokenizer_config.json` lists the special tokens without their ids.
    fn load_recipient(tok_dir: &std::path::Path) -> Option<Self> {
        #[derive(Deserialize)]
        struct Tokenizer {
            added_tokens: Vec<AddedToken>,
        }
        #[derive(Deserialize)]
        struct AddedToken {
            id: i64,
            content: String,
            #[serde(default)]
            special: bool,
        }
        let path = tok_dir.join("tokenizer.json");
        let tokens = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Tokenizer>(&b).ok())
            .map(|t| t.added_tokens)
            .unwrap_or_default();
        let ids: Vec<i64> = RECIPIENT_MARKER_TEXTS
            .iter()
            .filter_map(|t| tokens.iter().find(|tok| tok.content == *t))
            .map(|tok| tok.id)
            .collect();
        let Ok([start, message, eom, eot]) = <[i64; 4]>::try_from(ids) else {
            warn!(
                path = %path.display(),
                "chat template frames output by recipient but tokenizer.json does not give the ids of all its marker tokens; marker translation disabled (reasoning may be merged into the answer)"
            );
            return None;
        };
        let ids = MarkerIds::Recipient {
            start,
            message,
            eom,
            eot,
        };
        info!(
            ?ids,
            "chat template frames output by recipient; translating markers"
        );
        Some(Self {
            ids,
            specials: tokens
                .into_iter()
                .filter(|t| t.special && !RECIPIENT_MARKER_TEXTS.contains(&t.content.as_str()))
                .map(|t| t.content)
                .collect(),
            in_text: false,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MarkerMode {
    Idle,
    /// The start of a reply framed by recipient: the rest of the header the
    /// prompt opened, until its text can no longer be one (an unframed reply).
    Opening,
    /// After `<|message_model|>`: text until the content-type marker (a tool
    /// call's name lives here). After `<|start|>`: role and recipient.
    Header,
    Thinking,
    Text,
    /// After `<|content_invoke_tool_json|>`: the call's JSON until
    /// `<|end_message|>`. Framed by recipient: the call's `<atem:…>` block.
    Tool,
    /// Framed by recipient: a message the model wrote for a role other than
    /// its own (a made-up tool result or user turn), never shown.
    Dropped,
}

/// `text` with every `<think>`/`</think>` escaped (`&lt;`), so only a
/// [`MarkerFilter`] writes the real ones.
fn escape_think(text: &str) -> String {
    text.replace(THINK_OPEN, "&lt;think>")
        .replace(THINK_CLOSE, "&lt;/think>")
}

/// `text` is, or may become, what is left of a header after `<|start|>`:
/// `assistant to=RECIPIENT`, its role already in the prompt or not.
fn may_be_recipient_header(text: &str) -> bool {
    let text = text.trim_start();
    let to = text.strip_prefix("assistant").unwrap_or(text).trim_start();
    "assistant".starts_with(text) || "to=".starts_with(to) || to.starts_with("to=")
}

/// Bytes of `text` that finish the header begun by `held`, where the marker
/// between header and body was stripped: `to=userHello` is `user` + `Hello`.
fn recipient_header_len(held: &str, text: &str) -> usize {
    let all = format!("{held}{text}");
    let Some(at) = all.find("to=").map(|i| i + "to=".len()) else {
        return text.len();
    };
    let to = &all[at..];
    let name = to
        .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')))
        .unwrap_or(to.len());
    let body = &to[name..];
    let is_call = !body.is_empty() && (body.starts_with(ATEM_OPEN) || ATEM_OPEN.starts_with(body));
    let len = ["self", "user", "commentary"]
        .iter()
        .find(|w| !is_call && to.starts_with(**w))
        .map_or(name, |w| w.len());
    (at + len).saturating_sub(held.len())
}

const ATEM_OPEN: &str = "<atem:function_calls>";

/// Muse Glimmer's tool-call body, as its template's `render_atem` writes it →
/// `(name, arguments)` per call. Values are raw text; one that parses as JSON
/// is that JSON, anything else a string (the model's own `response_template`
/// reads them so). `None` for anything the format does not produce, so a
/// truncated or ambiguous call is never fired with wrong arguments.
fn parse_atem_calls(body: &str) -> Option<Vec<(String, serde_json::Value)>> {
    let attr = |s: &str| {
        s.replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&amp;", "&")
    };
    let mut rest = body.trim().strip_prefix(ATEM_OPEN)?.trim_start();
    let mut calls = Vec::new();
    while let Some(r) = rest.strip_prefix("<atem:invoke name=\"") {
        let (name, r) = r.split_once("\">")?;
        let mut args = serde_json::Map::new();
        let mut r = r.trim_start();
        while let Some(p) = r.strip_prefix("<atem:parameter name=\"") {
            let (key, p) = p.split_once("\">")?;
            let (raw, p) = p.split_once("</atem:parameter>")?;
            let value = serde_json::from_str(raw).unwrap_or_else(|_| raw.into());
            args.insert(attr(key), value);
            r = p.trim_start();
        }
        rest = r.strip_prefix("</atem:invoke>")?.trim_start();
        calls.push((attr(name), args.into()));
    }
    (rest == "</atem:function_calls>" && !calls.is_empty()).then_some(calls)
}

/// Per-response translator for a [`MarkerDialect`]: feed every engine chunk,
/// take the text the response should carry. Text arriving in the `Header` and
/// `Tool` states is withheld until the marker that types it, so a streamed
/// tool call surfaces as one `<tool_call>` block.
pub struct MarkerFilter {
    d: MarkerDialect,
    mode: MarkerMode,
    header: String,
    tool_json: String,
    /// Every special token's text with its marker id (`None`: dropped).
    texts: Vec<(String, Option<i64>)>,
    /// The bytes a special token's text starts with.
    first_bytes: [bool; 256],
    /// Chunk text that may be the start of a special token's text the next
    /// chunk completes: held until it does, or doesn't.
    pending: String,
    /// Framed by recipient, see [`Self::with_calls_out_of_band`]: the calls,
    /// none of them in the text.
    calls: Option<Vec<ToolCall>>,
    /// Framed by recipient: the reasoning goes out (`<think>…</think>`), or
    /// is dropped (thinking off).
    show_thinking: bool,
    /// Text that may be a `<think>`/`</think>` split across chunks.
    think_tail: String,
    /// Framed by recipient, in [`MarkerMode::Tool`]: the call's recipient.
    recipient: String,
}

impl MarkerFilter {
    pub fn new(d: MarkerDialect) -> Self {
        let texts: Vec<(String, Option<i64>)> = d
            .ids
            .table()
            .into_iter()
            .map(|(t, id)| (t.to_owned(), Some(id)))
            .chain(d.specials.iter().map(|t| (t.clone(), None)))
            .filter(|(t, _)| !t.is_empty())
            .collect();
        let mut first_bytes = [false; 256];
        for (t, _) in &texts {
            first_bytes[t.as_bytes()[0] as usize] = true;
        }
        let mode = match d.ids {
            MarkerIds::Inkling { .. } => MarkerMode::Idle,
            MarkerIds::Recipient { .. } => MarkerMode::Opening,
        };
        Self {
            d,
            mode,
            header: String::new(),
            tool_json: String::new(),
            texts,
            first_bytes,
            pending: String::new(),
            calls: None,
            show_thinking: true,
            think_tail: String::new(),
            recipient: String::new(),
        }
    }

    /// Framed by recipient: a call is kept out of the text, for
    /// [`Self::take_calls`], so no text the model writes (reasoning, answer, a
    /// body that does not parse) can become one. For a reply whose text is
    /// scanned for calls; elsewhere a call is shown as `<tool_call>` text.
    pub fn with_calls_out_of_band(mut self) -> Self {
        if let MarkerIds::Recipient { .. } = self.d.ids {
            self.calls = Some(Vec::new());
        }
        self
    }

    /// Framed by recipient: thinking off drops the reasoning from the reply.
    pub fn with_thinking(mut self, on: bool) -> Self {
        self.show_thinking = on;
        self
    }

    /// Calls are kept out of the text (see [`Self::with_calls_out_of_band`]).
    pub fn calls_out_of_band(&self) -> bool {
        self.calls.is_some()
    }

    /// The calls kept out of the text (see [`Self::with_calls_out_of_band`]);
    /// `None` when they are in the text, to be scanned for there.
    pub fn take_calls(&mut self) -> Option<Vec<ToolCall>> {
        self.calls.as_mut().map(std::mem::take)
    }

    /// Text framed by recipient, reasoning or answer. A `<think>` or
    /// `</think>` the model writes in it is escaped (`&lt;`), so every real one
    /// is this filter's and no text can close or reopen a reasoning block;
    /// dropping it instead could join the text around it into a new one.
    fn route_escaped(&mut self, text: &str, out: &mut String, show: bool) {
        let mut buf = std::mem::take(&mut self.think_tail) + text;
        if let Some(at) = buf.rfind('<').filter(|&at| {
            let tail = &buf[at..];
            [THINK_OPEN, THINK_CLOSE]
                .iter()
                .any(|t| t.len() > tail.len() && t.starts_with(tail))
        }) {
            self.think_tail = buf.split_off(at);
        }
        if show {
            out.push_str(&escape_think(&buf));
        }
    }

    /// Ends a message framed by recipient: what is held goes out.
    fn end_message(&mut self, out: &mut String) {
        let tail = std::mem::take(&mut self.think_tail);
        match self.mode {
            MarkerMode::Thinking if self.show_thinking => {
                out.push_str(&tail);
                out.push_str(THINK_CLOSE);
            }
            MarkerMode::Thinking | MarkerMode::Dropped => {}
            MarkerMode::Tool => out.push_str(&self.tool_call_block()),
            // The reply ended before its header did: no header (one always
            // ends in `<|message|>`), so the text is the answer, unless it
            // names a recipient.
            MarkerMode::Opening => {
                let held = std::mem::take(&mut self.header);
                if !held.contains("to=") {
                    self.mode = MarkerMode::Text;
                    self.route_escaped(&held, out, true);
                    out.push_str(&std::mem::take(&mut self.think_tail));
                }
            }
            _ => out.push_str(&tail),
        }
    }

    /// Plain text, routed by the current state.
    fn route(&mut self, text: &str, out: &mut String) {
        match self.mode {
            MarkerMode::Header => self.header.push_str(text),
            MarkerMode::Opening => {
                self.header.push_str(text);
                if !may_be_recipient_header(&self.header) {
                    let held = std::mem::take(&mut self.header);
                    self.mode = MarkerMode::Text;
                    self.route(&held, out);
                }
            }
            MarkerMode::Tool => self.tool_json.push_str(text),
            MarkerMode::Dropped => {}
            _ if matches!(self.d.ids, MarkerIds::Recipient { .. }) => {
                let show = self.mode != MarkerMode::Thinking || self.show_thinking;
                self.route_escaped(text, out, show)
            }
            _ => out.push_str(text),
        }
    }

    /// The special token text `s` starts with (the longest): its length and
    /// marker id.
    fn special_at(&self, s: &str) -> Option<(usize, Option<i64>)> {
        self.texts
            .iter()
            .filter(|(t, _)| s.starts_with(t.as_str()))
            .max_by_key(|(t, _)| t.len())
            .map(|(t, id)| (t.len(), *id))
    }

    /// `s` is the start of a special token's text, cut short.
    fn starts_special(&self, s: &str) -> bool {
        self.texts
            .iter()
            .any(|(t, _)| t.len() > s.len() && t.starts_with(s))
    }

    /// Chunk text with the special tokens' text in it (an engine that keeps
    /// them in its decode): a marker drives the state as its id does, any
    /// other special token's text is dropped, plain text is routed. A tail
    /// that may be a special token cut short is held for the next chunk.
    fn feed_text(&mut self, text: &str) -> String {
        let mut out = String::new();
        let mut buf = std::mem::take(&mut self.pending);
        buf.push_str(text);
        let mut plain = 0;
        let mut i = 0;
        while i < buf.len() {
            let rest = &buf[i..];
            if self.first_bytes[rest.as_bytes()[0] as usize] {
                if let Some((len, id)) = self.special_at(rest) {
                    self.route(&buf[plain..i], &mut out);
                    if let Some(id) = id {
                        self.on_marker(id, &mut out);
                    }
                    i += len;
                    plain = i;
                    continue;
                }
                if self.starts_special(rest) {
                    self.route(&buf[plain..i], &mut out);
                    self.pending = rest.to_owned();
                    return out;
                }
            }
            i += rest.chars().next().map_or(1, char::len_utf8);
        }
        self.route(&buf[plain..], &mut out);
        out
    }

    fn on_marker(&mut self, id: i64, out: &mut String) -> bool {
        let MarkerIds::Inkling {
            message_model,
            content_text,
            content_thinking,
            end_message,
            invoke_tool_json,
        } = self.d.ids
        else {
            return self.on_recipient_marker(id, out);
        };
        if id == message_model {
            self.mode = MarkerMode::Header;
            self.header.clear();
        } else if id == content_thinking {
            out.push_str("<think>");
            self.mode = MarkerMode::Thinking;
        } else if id == content_text {
            // Header text before a text body is not a name; keep it.
            out.push_str(&std::mem::take(&mut self.header));
            self.mode = MarkerMode::Text;
        } else if id == invoke_tool_json {
            self.mode = MarkerMode::Tool;
            self.tool_json.clear();
        } else if id == end_message {
            match self.mode {
                MarkerMode::Thinking => out.push_str("</think>"),
                MarkerMode::Tool => out.push_str(&self.tool_call_block()),
                MarkerMode::Header => out.push_str(&std::mem::take(&mut self.header)),
                _ => {}
            }
            self.mode = MarkerMode::Idle;
        } else {
            return false;
        }
        true
    }

    /// [`Self::on_marker`] for [`MarkerIds::Recipient`].
    fn on_recipient_marker(&mut self, id: i64, out: &mut String) -> bool {
        let MarkerIds::Recipient {
            start,
            message,
            eom,
            eot,
        } = self.d.ids
        else {
            return false;
        };
        if id == message {
            if matches!(self.mode, MarkerMode::Header | MarkerMode::Opening) {
                let header = std::mem::take(&mut self.header);
                // After a `<|start|>` the model wrote, the role is its own
                // (`assistant`, or left out) or the message is not its to show.
                let h = header.trim_start();
                let own = self.mode == MarkerMode::Opening
                    || h.starts_with("assistant")
                    || h.starts_with("to=");
                self.mode = match header.split_once("to=").map(|(_, to)| to.trim()) {
                    _ if !own => MarkerMode::Dropped,
                    Some("self") => {
                        if self.show_thinking {
                            out.push_str(THINK_OPEN);
                        }
                        MarkerMode::Thinking
                    }
                    None | Some("user" | "commentary") => MarkerMode::Text,
                    Some(name) => {
                        self.recipient = name.to_owned();
                        MarkerMode::Tool
                    }
                };
            }
        } else if id == start || id == eom || id == eot {
            self.end_message(out);
            self.header.clear();
            self.mode = if id == start {
                MarkerMode::Header
            } else {
                MarkerMode::Idle
            };
        } else {
            return false;
        }
        true
    }

    /// `NAME<|content_invoke_tool_json|>{"name":…,"args":…}` → the Hermes
    /// block `parse_tool_calls` already understands.
    fn tool_call_block(&mut self) -> String {
        let name_hdr = std::mem::take(&mut self.header);
        let raw = std::mem::take(&mut self.tool_json);
        if let MarkerIds::Recipient { .. } = self.d.ids {
            // Not a call the format produces (or one cut short), or one to
            // another function than the message's recipient: visible as is.
            let recipient = std::mem::take(&mut self.recipient);
            let Some(calls) =
                parse_atem_calls(&raw).filter(|c| c.iter().all(|(name, _)| *name == recipient))
            else {
                return escape_think(&raw);
            };
            let calls = calls
                .into_iter()
                .map(|(name, args)| serde_json::json!({ "name": name, "arguments": args }));
            return match self.calls.as_mut() {
                Some(out) => {
                    out.extend(calls.filter_map(|c| call_from_value(&c)));
                    String::new()
                }
                None => calls
                    .map(|c| format!("<tool_call>{c}</tool_call>"))
                    .collect(),
            };
        }
        let name_hdr = name_hdr.trim();
        let body = match serde_json::from_str::<serde_json::Value>(raw.trim()) {
            Ok(v) => {
                let name = v
                    .get("name")
                    .and_then(|n| n.as_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| name_hdr.to_owned());
                let args = v
                    .get("args")
                    .or_else(|| v.get("arguments"))
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                serde_json::json!({ "name": name, "arguments": args }).to_string()
            }
            // Unparseable: pass it through inside the block; parse_tool_calls
            // skips a malformed block rather than failing the response.
            Err(_) => raw,
        };
        format!("<tool_call>{body}</tool_call>")
    }

    /// Translate one chunk. Marker ids (empty text after special-token
    /// stripping) drive the state; other text is routed by the current state.
    /// A chunk carrying several ids (spec-decode) routes its text by the state
    /// after all of them. With [`MarkerDialect::in_text`], marker text in the
    /// chunk's text drives the state the same way.
    pub fn feed(&mut self, chunk: &cascadia_types::Chunk) -> String {
        let mut out = String::new();
        let ids: Vec<i64> = if chunk.token_ids.is_empty() {
            vec![chunk.token_id]
        } else {
            chunk.token_ids.clone()
        };
        if matches!(self.d.ids, MarkerIds::Recipient { .. })
            && !self.d.in_text
            && ids.len() > 1
            && !chunk.text.is_empty()
        {
            self.feed_recipient_ids(&ids, &chunk.text, &mut out);
            return out;
        }
        let mut all_markers = !ids.is_empty();
        for id in ids {
            if self.is_marker(id) {
                // Held text came before this marker: it belongs to the
                // state the marker ends.
                let pending = std::mem::take(&mut self.pending);
                self.route(&pending, &mut out);
            }
            if !self.on_marker(id, &mut out) {
                all_markers = false;
            }
        }
        if all_markers && chunk.text.is_empty() {
            return out;
        }
        if self.d.in_text {
            out.push_str(&self.feed_text(&chunk.text));
        } else {
            self.route(&chunk.text, &mut out);
        }
        out
    }

    /// Several ids framed by recipient, with the markers stripped from their
    /// joined `text`: header text is told from body text by its own shape, as
    /// routing it all by the last state would put headers in the answer.
    fn feed_recipient_ids(&mut self, ids: &[i64], text: &str, out: &mut String) {
        let mut rest = text;
        let mut unrouted = false;
        for (i, &id) in ids.iter().enumerate() {
            if !self.is_marker(id) {
                unrouted = true;
                continue;
            }
            if std::mem::take(&mut unrouted) {
                let len = if ids[i..].iter().all(|&id| self.is_marker(id)) {
                    rest.len()
                } else if matches!(self.mode, MarkerMode::Header | MarkerMode::Opening) {
                    recipient_header_len(&self.header, rest)
                } else {
                    rest.find("assistant to=")
                        .or_else(|| rest.rfind("assistant"))
                        .unwrap_or(rest.len())
                };
                let (before, after) = rest.split_at(len);
                self.route(before, out);
                rest = after;
            }
            self.on_marker(id, out);
        }
        self.route(rest, out);
    }

    fn is_marker(&self, id: i64) -> bool {
        self.d.ids.table().iter().any(|(_, m)| *m == id)
    }

    /// Flush anything still withheld (the stream ended mid-header / mid-call,
    /// or on text that only looked like the start of a special token).
    pub fn finish(&mut self) -> String {
        let mut out = String::new();
        let pending = std::mem::take(&mut self.pending);
        self.route(&pending, &mut out);
        if let MarkerIds::Recipient { .. } = self.d.ids {
            self.end_message(&mut out);
            self.header.clear();
            self.mode = MarkerMode::Idle;
            return out;
        }
        out.push_str(&std::mem::take(&mut self.header));
        if self.mode == MarkerMode::Tool && !self.tool_json.is_empty() {
            out.push_str(&self.tool_call_block());
        } else if self.mode == MarkerMode::Thinking {
            out.push_str(THINK_CLOSE);
        }
        self.mode = MarkerMode::Idle;
        out
    }
}

/// Read tokenizer_config.json from the shard's `tokenizer/` subdir and
/// extract the chat_template + bos/eos token strings. Returns Default
/// (all None) if any step fails — the caller falls back to the legacy
/// "role: content" formatting in that case. Some HF tokenizer configs
/// store special tokens as objects ({"content": "...", ...}) rather than
/// strings; both shapes are handled.
///
/// Newer HF exports (Gemma 3/4, recent Llama) drop the inline
/// `chat_template` JSON field and ship the template as a sibling
/// `chat_template.jinja` file instead — too large/complex to embed in
/// JSON. When the inline field is absent we fall back to that file, so
/// instruct models render through their real template rather than the
/// legacy formatter (which degenerates instruct models).
pub fn load_chat_template_config(model_dir: &std::path::Path) -> ChatTemplateConfig {
    // Strict, unchanged semantics: a present AND parsable
    // tokenizer_config.json is required before anything (including the
    // sibling jinja file) is considered.
    let tok_dir = model_dir.join("tokenizer");
    let Ok(bytes) = std::fs::read(tok_dir.join("tokenizer_config.json")) else {
        return ChatTemplateConfig::default();
    };
    if serde_json::from_slice::<serde_json::Value>(&bytes).is_err() {
        return ChatTemplateConfig::default();
    }
    load_chat_template_config_at(&tok_dir)
}

/// Like [`load_chat_template_config`] but reads `dir` itself instead of a
/// `tokenizer/` subdir, and accepts a `chat_template.jinja` without any
/// `tokenizer_config.json`. For model layouts that keep tokenizer files at
/// the model root (the qwen36 surgery shard tree, which ships the jinja
/// file but no tokenizer_config).
pub fn load_chat_template_config_at(tok_dir: &std::path::Path) -> ChatTemplateConfig {
    let v = std::fs::read(tok_dir.join("tokenizer_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .unwrap_or_default();
    let template = v
        .get("chat_template")
        .and_then(|t| t.as_str())
        .map(|s| s.to_owned())
        .or_else(|| std::fs::read_to_string(tok_dir.join("chat_template.jinja")).ok())
        // An empty / whitespace-only template (a zero-byte placeholder, or a
        // download truncated to empty) must NOT be treated as usable: rendering
        // through it produces an empty prompt, which is worse than the legacy
        // "role: content" formatter. Drop to None so the caller falls back.
        .filter(|s| !s.trim().is_empty());
    let extract_token = |key: &str| -> Option<String> {
        let val = v.get(key)?;
        if let Some(s) = val.as_str() {
            return Some(s.to_owned());
        }
        val.get("content")
            .and_then(|c| c.as_str())
            .map(|s| s.to_owned())
    };
    ChatTemplateConfig {
        template,
        bos_token: extract_token("bos_token"),
        eos_token: extract_token("eos_token"),
    }
}

/// Open the `--decision-dump` file for appending, mode 0600. Refuses a symlink at the path
/// (`O_NOFOLLOW`), and, checked on the opened descriptor, anything but a regular file this user
/// owns with one link: a FIFO (with `O_NONBLOCK` the open cannot block startup), a device, or a
/// hardlink to another file the server account owns.
fn open_decision_dump(p: &std::path::Path) -> std::io::Result<std::fs::File> {
    let mut o = std::fs::OpenOptions::new();
    o.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    let f = o.open(p)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let m = f.metadata()?;
        let refuse = |why: &str| Err(std::io::Error::other(why.to_string()));
        if !m.file_type().is_file() {
            return refuse("not a regular file");
        }
        if m.nlink() != 1 {
            return refuse("the file has other hard links");
        }
        // SAFETY: geteuid has no preconditions and cannot fail.
        if m.uid() != unsafe { libc::geteuid() } {
            return refuse("the file is owned by another user");
        }
        // `mode` only applies on create: tighten a pre-existing file too.
        f.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|e| std::io::Error::other(format!("chmod 0600: {e}")))?;
    }
    Ok(f)
}

/// Build the router with default request-size + concurrency limits.
/// For custom limits use [`make_router_with_config`].
pub fn make_router(runner: Arc<Runner>, model_id: impl Into<String>) -> Router {
    make_router_with_config(runner, model_id, Config::default())
}

pub fn make_router_with_config(
    runner: Arc<Runner>,
    model_id: impl Into<String>,
    cfg: Config,
) -> Router {
    make_router_with_stats(runner, model_id, cfg, Arc::new(ApiStats::default()))
}

/// Like [`make_router_with_config`] but takes a caller-owned [`ApiStats`] so
/// the same counter set can be shared with the dashboard's `/api/stats`.
pub fn make_router_with_stats(
    runner: Arc<Runner>,
    model_id: impl Into<String>,
    cfg: Config,
    stats: Arc<ApiStats>,
) -> Router {
    let decision_dump = cfg.decision_dump.as_ref().map(|p| {
        Arc::new(
            DecisionDump::open(p, cfg.decision_dump_max_bytes)
                .unwrap_or_else(|e| panic!("--decision-dump {}: {e}", p.display())),
        )
    });
    make_router_inner(runner, model_id, cfg, stats, decision_dump)
}

/// [`make_router_with_stats`] with the decision dump already opened.
fn make_router_inner(
    runner: Arc<Runner>,
    model_id: impl Into<String>,
    cfg: Config,
    stats: Arc<ApiStats>,
    decision_dump: Option<Arc<DecisionDump>>,
) -> Router {
    let state = AppState {
        runner,
        model_id: model_id.into(),
        permits: Arc::new(Semaphore::new(cfg.max_concurrent_requests)),
        decision_permits: Arc::new(Semaphore::new(cfg.max_concurrent_decisions)),
        stats,
        max_prompt_bytes: cfg.max_prompt_bytes,
        // Parse the chat template once here (not per request). A parse error
        // downgrades to the legacy formatter rather than failing every request.
        chat_env: cfg
            .chat_template
            .template
            .as_deref()
            .and_then(|src| match build_chat_env(src) {
                Ok(env) => {
                    report_chat_template_smoke(&env);
                    Some(Arc::new(env))
                }
                Err(e) => {
                    warn!(error = %e, "chat_template failed to parse at startup; using legacy formatter");
                    None
                }
            }),
        bos_token: Arc::from(cfg.chat_template.bos_token.clone().unwrap_or_default()),
        eos_token: Arc::from(cfg.chat_template.eos_token.clone().unwrap_or_default()),
        defer_template_on_thinking: cfg.defer_template_on_thinking,
        engine_applies_template: cfg.engine_applies_template,
        effort_words: false,
        marker_dialect: cfg.marker_dialect.clone(),
        ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        decisions: cfg.decisions.clone(),
        decision_dump,
        generation_defaults: cfg.generation_defaults,
        sse_keepalive: cfg.sse_keepalive,
    };
    let state = AppState {
        effort_words: state
            .chat_env
            .as_deref()
            .map(|env| template_speaks_effort_words(env, &state.bos_token, &state.eos_token))
            .unwrap_or(false),
        ..state
    };
    if state.effort_words {
        info!(
            "chat_template distinguishes OpenAI reasoning_effort words; passing the caller's own"
        );
    }
    // Register the label-less metric families up-front so a scrape before
    // any traffic still lists them (#16). Idempotent.
    cascadia_metrics::init();
    let mw_state = state.clone();
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/decisions", post(decisions::openai::decide))
        .route("/v1/systemone", post(decisions::handler::decide))
        .route("/v1/cancel/:task_id", post(cancel))
        .with_state(state)
        // Flip `ready` from each completion's final status so /health tracks the
        // pipeline (a peer-link drop fails generation with a 5xx before streaming
        // starts, so the response status is authoritative for that case).
        .layer(axum::middleware::from_fn_with_state(
            mw_state,
            track_pipeline_health,
        ))
        // Cap the JSON body so an attacker can't OOM the server with
        // a multi-GB request. Apply at router level so it applies to
        // every route, not just chat_completions.
        .layer(DefaultBodyLimit::max(cfg.max_body_bytes))
        // Outermost: request count + latency per matched route (#16), so it
        // observes rejections from the inner layers too.
        .layer(axum::middleware::from_fn(track_http_metrics))
}

/// Request middleware: per-route request counter + latency histogram. Uses
/// the MATCHED route template (bounded cardinality), never the raw URI; a
/// request that matched no route is bucketed as `other`. For streaming
/// (SSE) responses the duration is time-to-response-head — full generation
/// time is `cascadia_generation_duration_seconds` (see `cascadia-metrics`).
async fn track_http_metrics(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let endpoint = req
        .extensions()
        .get::<axum::extract::MatchedPath>()
        .map(|p| p.as_str().to_owned())
        .unwrap_or_else(|| "other".to_owned());
    let start = std::time::Instant::now();
    let resp = next.run(req).await;
    cascadia_metrics::HTTP_REQUEST_DURATION_SECONDS
        .with_label_values(&[&endpoint])
        .observe(start.elapsed().as_secs_f64());
    cascadia_metrics::HTTP_REQUESTS_TOTAL
        .with_label_values(&[&endpoint, resp.status().as_str()])
        .inc();
    resp
}

/// `GET /metrics` — Prometheus text exposition format (#16). Serves the
/// process-global registry: request, generation, engine, and transport
/// metrics. Only stages started with `--api` expose it (same as every
/// other HTTP route); relay-only stages have no HTTP listener.
async fn metrics() -> impl IntoResponse {
    let (content_type, body) = cascadia_metrics::encode_text();
    ([(header::CONTENT_TYPE, content_type)], body)
}

/// Marks a 5xx raised before the request ever reached the engine, so
/// [`track_pipeline_health`] does not read it as the pipeline failing.
///
/// The readiness flip is a latch with an asymmetry: a 5xx that keeps serving
/// other traffic (a capacity 503) heals on the next 2xx, but one that a load
/// balancer gates on `/health` stops the traffic that would have healed it.
/// A chat-template render failure is request-shape-determined and never
/// touches the pipeline, so letting it latch drains a healthy node
/// permanently on a single request.
#[derive(Clone, Copy)]
struct PreEngineFailure;

/// Response middleware: for completion routes, flip `AppState.ready` from the
/// response status (5xx → not ready, 2xx → ready) so `/health` reflects whether
/// the pipeline is actually serving. Non-completion routes don't touch it.
/// 5xx responses tagged [`PreEngineFailure`] are excluded — they say nothing
/// about the pipeline.
async fn track_pipeline_health(
    axum::extract::State(state): axum::extract::State<AppState>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    use std::sync::atomic::Ordering;
    let is_completion = matches!(req.uri().path(), "/v1/chat/completions" | "/v1/completions");
    let resp = next.run(req).await;
    if is_completion {
        let s = resp.status();
        if s.is_server_error() && resp.extensions().get::<PreEngineFailure>().is_none() {
            state.ready.store(false, Ordering::Relaxed);
        } else if s.is_success() {
            state.ready.store(true, Ordering::Relaxed);
        }
    }
    resp
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

async fn health(
    axum::extract::State(state): axum::extract::State<AppState>,
) -> (StatusCode, Json<HealthResponse>) {
    use std::sync::atomic::Ordering;
    if state.ready.load(Ordering::Relaxed) {
        (StatusCode::OK, Json(HealthResponse { status: "ok" }))
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(HealthResponse { status: "degraded" }),
        )
    }
}

#[derive(Serialize)]
struct ModelEntry {
    id: String,
    object: &'static str,
    created: i64,
    owned_by: &'static str,
}

#[derive(Serialize)]
struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelEntry>,
}

async fn list_models(State(state): State<AppState>) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelEntry {
            id: state.model_id.clone(),
            object: "model",
            created: 0,
            owned_by: "cascadia",
        }],
    })
}

#[derive(Deserialize, Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, deserialize_with = "de_null_default")]
    pub content: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

/// OpenAI tool spec (request input). `function` is opaque JSON (name,
/// description, parameters schema) forwarded verbatim to the chat template.
#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Tool {
    pub r#type: String,
    pub function: serde_json::Value,
}

/// A structured tool call (response output + round-trip input).
#[derive(Deserialize, Serialize, Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub r#type: String,
    pub function: FunctionCall,
}

#[derive(Deserialize, Serialize, Debug, Clone, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded argument object (OpenAI ships this as a string).
    pub arguments: String,
}

/// `null` -> the type's default, for fields the spec marks nullable: message
/// `content` (assistant tool-call turns send `null`), `stream`, `logprobs`,
/// `echo`. Pair with `#[serde(default)]` so an absent field is the same.
fn de_null_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// `seed`: a signed or an unsigned 64-bit integer (or `null`), as the
/// engine's `u64`; negative values wrap (`-1` → `u64::MAX`), a stable
/// mapping so the same seed always gives the same stream.
fn de_seed<'de, D>(d: D) -> Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum AnySeed {
        Unsigned(u64),
        Signed(i64),
    }
    Ok(Option::<AnySeed>::deserialize(d)?.map(|s| match s {
        AnySeed::Unsigned(u) => u,
        AnySeed::Signed(i) => i as u64,
    }))
}

/// OpenAI `stop` is either a single string or an array of strings.
#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum StopSpec {
    Single(String),
    Multiple(Vec<String>),
}

/// OpenAI `stream_options`. Only `include_usage` is honored today.
#[derive(Deserialize, Debug, Default)]
pub struct StreamOptions {
    /// `null` = unset = false.
    #[serde(default, deserialize_with = "de_null_default")]
    pub include_usage: bool,
}

/// A request's `messages`, plus the `reasoning_content` its assistant turns
/// carried, which [`ChatMessage`] has no field for (see [`WireChatMessage`]).
#[derive(Debug)]
pub struct ChatMessages {
    turns: Vec<ChatMessage>,
    /// By index into `turns`.
    reasoning: Vec<(usize, String)>,
}

impl std::ops::Deref for ChatMessages {
    type Target = [ChatMessage];
    fn deref(&self) -> &[ChatMessage] {
        &self.turns
    }
}

impl ChatMessages {
    /// Writes the `reasoning_content` sent back into each turn's content the
    /// way a reply carries it, for a template that reads it from there.
    fn inline_reasoning(&mut self) {
        for (i, reasoning) in self.reasoning.drain(..) {
            let content = &mut self.turns[i].content;
            if !content.trim_start().starts_with(THINK_OPEN) {
                *content = format!("{THINK_OPEN}{reasoning}{THINK_CLOSE}{content}");
            }
        }
    }
}

#[derive(Deserialize, Debug)]
pub struct ChatCompletionRequest {
    pub model: String,
    /// Legacy `function_call` / role `function` turns arrive already mapped
    /// onto tool calls (see [`de_chat_messages`]).
    #[serde(deserialize_with = "de_chat_messages")]
    pub messages: ChatMessages,
    /// Deprecated in the OpenAI spec in favour of `max_completion_tokens`;
    /// still honoured when that field is absent. `null` = unset.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// OpenAI's current output-token limit; wins over `max_tokens` when both
    /// are sent. `null` = unset.
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    /// `null` = unset = the server default ([`GenerationDefaults`]).
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    /// Any integer from `i64::MIN` to `u64::MAX` (the spec's `seed` is a
    /// plain integer); a negative one reaches the engine as its
    /// two's-complement `u64` (`-1` → `u64::MAX`). See [`de_seed`].
    #[serde(default, deserialize_with = "de_seed")]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// OpenAI `logprobs` (bool). When true, per-token logprobs are returned
    /// (engine-permitting). `null` = unset.
    #[serde(default, deserialize_with = "de_null_default")]
    pub logprobs: bool,
    /// OpenAI `top_logprobs` (0..=20): how many alternatives per position.
    #[serde(default)]
    pub top_logprobs: Option<u32>,
    /// `null` = unset.
    #[serde(default, deserialize_with = "de_null_default")]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// Hybrid-reasoning switch (Qwen3+ convention). Omitted = model-default
    /// (thinking on, subject to the `reasoning_effort: "none"` override below);
    /// an explicit `true`/`false` always wins. `Option` rather than `bool` so
    /// "explicitly set" is distinguishable from "defaulted" — see
    /// [`ChatCompletionRequest::effective_enable_thinking`].
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Reasoning depth, mapped onto GLM-5's two template levels (High, Max) by
    /// [`ChatCompletionRequest::effective_reasoning_effort`] before it reaches
    /// the template — see that method for the mapping table.
    ///
    /// `"none"` additionally disables thinking (sets the effective
    /// `enable_thinking` to false), unless the request explicitly set
    /// `enable_thinking` itself, which always wins. This exists so
    /// OpenAI-shaped clients, which have no thinking toggle, still have an
    /// off-switch.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// vLLM/SGLang's convention for reaching the underlying chat template:
    /// `{"enable_thinking": false}`. Outranks the legacy top-level
    /// `enable_thinking` and the `reasoning_effort: "none"` off-switch — see
    /// [`ChatCompletionRequest::effective_enable_thinking`] for the full
    /// precedence chain. The map is free-form in the ecosystem; members other
    /// than `enable_thinking` are accepted and ignored, never forwarded to
    /// the template.
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    /// Deprecated `functions` (bare function definitions): moved onto `tools`
    /// by [`ChatCompletionRequest::apply_legacy_functions`].
    #[serde(default)]
    pub functions: Option<Vec<serde_json::Value>>,
    /// Deprecated `function_call` (`"none"`, `"auto"` or `{"name": N}`):
    /// moved onto `tool_choice` the same way.
    #[serde(default)]
    pub function_call: Option<serde_json::Value>,
    /// The request used `functions`, so the answer takes the legacy shape:
    /// `function_call` instead of `tool_calls`.
    #[serde(skip)]
    legacy_functions: bool,
}

/// A request message as sent: today's [`ChatMessage`] fields plus the
/// deprecated assistant `function_call`. `ChatMessage` itself stays
/// unchanged because callers outside this crate build it as a struct literal.
/// The fields are spelled out (no `#[serde(flatten)]`) so a 422 names the
/// field's full path, e.g. `messages[0].content`.
#[derive(Deserialize)]
struct WireChatMessage {
    role: String,
    #[serde(default, deserialize_with = "de_null_default")]
    content: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    function_call: Option<FunctionCall>,
    /// Any JSON: what is not a string is ignored, as the whole field was.
    #[serde(default)]
    reasoning_content: Option<serde_json::Value>,
}

/// Prefix of the ids synthesised for legacy calls: no client sends it, so a
/// synthesised id never collides with a client's own `call_0`.
const LEGACY_CALL_ID_PREFIX: &str = "call_fn_";

/// `messages`, with the deprecated function-calling turns mapped onto tool
/// calls: an assistant `function_call` becomes one `tool_calls` entry with a
/// synthesised id (`call_fn_0`, `call_fn_1`, … in message order), and the
/// `function`-role reply right after it becomes a `tool` turn carrying that
/// id. An assistant turn that also sends non-empty `tool_calls` keeps those
/// (the reply then answers their first call); an empty `tool_calls` is the
/// same as none. A `function` turn with no call before it still becomes a
/// `tool` turn, with a fresh id of its own: templates that require an id get
/// one, and it matches no call, which is what the history says.
fn de_chat_messages<'de, D>(d: D) -> Result<ChatMessages, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let wire = Vec::<WireChatMessage>::deserialize(d)?;
    let mut next_id = 0usize;
    let mut fresh_id = || {
        let id = format!("{LEGACY_CALL_ID_PREFIX}{next_id}");
        next_id += 1;
        id
    };
    // The id of the call made by the message just before, awaiting its reply.
    let mut awaiting: Option<String> = None;
    let mut messages = Vec::with_capacity(wire.len());
    let mut reasoning = Vec::new();
    for w in wire {
        if let Some(serde_json::Value::String(r)) = w.reasoning_content {
            if w.role == "assistant" {
                reasoning.push((messages.len(), r));
            }
        }
        let mut message = ChatMessage {
            role: w.role,
            content: w.content,
            name: w.name,
            tool_calls: w.tool_calls.filter(|c| !c.is_empty()),
            tool_call_id: w.tool_call_id,
        };
        let call_id = awaiting.take();
        if message.role == "function" {
            message.role = "tool".into();
            if message.tool_call_id.is_none() {
                message.tool_call_id = Some(call_id.unwrap_or_else(&mut fresh_id));
            }
        } else if let Some(function) = w.function_call {
            if message.role == "assistant" {
                match &message.tool_calls {
                    Some(calls) => awaiting = Some(calls[0].id.clone()),
                    None => {
                        let id = fresh_id();
                        awaiting = Some(id.clone());
                        message.tool_calls = Some(vec![ToolCall {
                            id,
                            r#type: "function".into(),
                            function,
                        }]);
                    }
                }
            }
        }
        messages.push(message);
    }
    Ok(ChatMessages {
        turns: messages,
        reasoning,
    })
}

/// `chat_template_kwargs` as sent by vLLM/SGLang-shaped clients. Only
/// `enable_thinking` is consumed; unknown members deserialize to nothing and
/// are silently dropped rather than erroring.
#[derive(Deserialize, Debug, Default)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

impl ChatCompletionRequest {
    /// Moves the deprecated `functions` / `function_call` onto `tools` /
    /// `tool_choice`, before [`validate_tool_choice`](Self::validate_tool_choice).
    /// Mixing a legacy field with its replacement is a 400, so the answer's
    /// shape (legacy `function_call` or `tool_calls`) is never ambiguous.
    fn apply_legacy_functions(&mut self) -> Result<(), String> {
        if self.functions.is_some() && self.tools.is_some() {
            return Err(
                "`functions` and `tools` cannot be sent together; send only `tools` \
                 (`functions` is deprecated)"
                    .into(),
            );
        }
        if self.function_call.is_some() && self.tool_choice.is_some() {
            return Err(
                "`function_call` and `tool_choice` cannot be sent together; send only \
                 `tool_choice` (`function_call` is deprecated)"
                    .into(),
            );
        }
        if let Some(functions) = self.functions.take() {
            self.tools = Some(
                functions
                    .into_iter()
                    .map(|function| Tool {
                        r#type: "function".into(),
                        function,
                    })
                    .collect(),
            );
            self.legacy_functions = true;
        }
        let Some(call) = self.function_call.take() else {
            return Ok(());
        };
        if matches!(call.as_str(), Some("none" | "auto")) {
            self.tool_choice = Some(call);
            return Ok(());
        }
        let name = call
            .get("name")
            .and_then(|n| n.as_str())
            .filter(|n| !n.is_empty())
            .ok_or_else(|| {
                "function_call must be \"none\", \"auto\" or {\"name\":...}".to_string()
            })?;
        let declared = self
            .tools
            .iter()
            .flatten()
            .any(|t| t.function.get("name").and_then(|n| n.as_str()) == Some(name));
        if !declared {
            let list = if self.legacy_functions {
                "functions"
            } else {
                "tools"
            };
            return Err(format!(
                "function_call names function '{name}', which is not in {list}"
            ));
        }
        self.tool_choice =
            Some(serde_json::json!({"type": "function", "function": {"name": name}}));
        Ok(())
    }

    /// The output-token limit the client asked for, if any:
    /// `max_completion_tokens` wins over the deprecated `max_tokens` (as vLLM).
    fn requested_max_tokens(&self) -> Option<u32> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    /// Build the engine-facing `SamplingParams`: an omitted `top_p` takes the
    /// server default, omitted penalties the OpenAI default 0.0.
    fn sampling_params(&self, defaults: &GenerationDefaults) -> cascadia_types::SamplingParams {
        cascadia_types::SamplingParams {
            top_p: self.top_p.unwrap_or(defaults.top_p),
            top_k: self.top_k.unwrap_or(0),
            seed: self.seed,
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            stop: self
                .stop
                .as_ref()
                .map(|s| match s {
                    StopSpec::Single(x) => vec![x.clone()],
                    StopSpec::Multiple(v) => v.clone(),
                })
                .unwrap_or_default(),
            temperature_unset: self.temperature.is_none() && defaults.temperature_unset,
        }
    }

    /// Top-logprobs count to request from the engine (0 = disabled).
    fn logprobs_count(&self) -> u32 {
        if self.logprobs {
            self.top_logprobs.unwrap_or(1).clamp(1, 20)
        } else {
            0
        }
    }

    /// `tool_choice` must be one of the OpenAI shapes: `"auto"`, `"none"`,
    /// `"required"`, or `{"type":"function","function":{"name":N}}` naming a
    /// function present in `tools`. Anything else is the caller's mistake
    /// (a 400), not something an engine should guess at.
    fn validate_tool_choice(&self) -> Result<(), String> {
        let Some(choice) = &self.tool_choice else {
            return Ok(());
        };
        if let Some(s) = choice.as_str() {
            return match s {
                "auto" | "none" | "required" => Ok(()),
                other => Err(format!(
                    "tool_choice '{other}' is not one of \"auto\", \"none\", \"required\""
                )),
            };
        }
        let name = choice
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
            .filter(|n| choice.get("type").and_then(|t| t.as_str()) == Some("function") && !n.is_empty())
            .ok_or_else(|| {
                "tool_choice must be a string or {\"type\":\"function\",\"function\":{\"name\":...}}"
                    .to_string()
            })?;
        let declared = self
            .tools
            .iter()
            .flatten()
            .any(|t| t.function.get("name").and_then(|n| n.as_str()) == Some(name));
        if declared {
            Ok(())
        } else {
            Err(format!(
                "tool_choice names function '{name}', which is not in tools"
            ))
        }
    }

    /// Resolves `enable_thinking`, highest precedence first:
    /// `chat_template_kwargs.enable_thinking` (the vLLM/SGLang convention),
    /// then the legacy top-level `enable_thinking`, then `reasoning_effort:
    /// "none"` turning thinking off; omission of all three means on. Both
    /// explicit toggles must beat `"none"` for the same reason: `"none"`
    /// exists to give clients *without* a toggle an off-switch, and must
    /// never override a client that used one.
    fn effective_enable_thinking(&self) -> bool {
        self.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.enable_thinking)
            .or(self.enable_thinking)
            .unwrap_or_else(|| self.reasoning_effort.as_deref() != Some("none"))
    }

    /// Maps the OpenAI effort vocabulary onto what GLM-5's template can
    /// express — exactly two levels, selected by the literal string `"high"`
    /// vs. anything else (including undefined), which resolves to Max:
    ///
    /// | client sends                                       | template sees   |
    /// | --------------------------------------------------- | --------------- |
    /// | omitted, `minimal`, `low`, `medium`, `high`, `none`, unrecognised | `"high"` |
    /// | `xhigh`, `max`                                       | `"max"` (also resolves to Max) |
    ///
    /// Omission must NOT reach the template as undefined — that is the Max-by
    /// -omission defect this mapping exists to close. `"none"` sits in the
    /// conservative `"high"` bucket rather than with `xhigh`/`max`: it signals
    /// *less* than minimal effort, not more, and its value is moot for the
    /// common case anyway since `effective_enable_thinking` gates the whole
    /// effort line off. It only matters when an explicit `enable_thinking:
    /// true` keeps thinking on despite `"none"` — bucketing it with Max there
    /// would silently escalate, which is the exact failure this mapping exists
    /// to prevent.
    ///
    /// Returns a literal `"max"` rather than `None`/undefined for `xhigh`/
    /// `max`: an explicit choice and an omitted one both currently render the
    /// same template output (`defined and == 'high'` is false either way),
    /// but they are not the same fact, and collapsing them to `None` would
    /// make "caller chose max" indistinguishable from "caller said nothing"
    /// at the Rust type level.
    fn effective_reasoning_effort(&self) -> &'static str {
        match self.reasoning_effort.as_deref() {
            Some("xhigh") | Some("max") => "max",
            _ => "high",
        }
    }
}

#[derive(Serialize)]
struct ChatChoiceMessage {
    role: &'static str,
    /// `Option` so a tool-call turn emits `content: null` (OpenAI shape).
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
    /// The legacy single call, answering a `functions` request.
    #[serde(skip_serializing_if = "Option::is_none")]
    function_call: Option<FunctionCall>,
}

impl ChatChoiceMessage {
    /// The legacy shape: the first tool call as `function_call` (the legacy
    /// field holds one call), no `tool_calls`.
    fn into_legacy(mut self) -> Self {
        self.function_call = self
            .tool_calls
            .take()
            .and_then(|calls| calls.into_iter().next())
            .map(|c| c.function);
        self
    }
}

/// OpenAI chat `logprobs` object: one entry per generated token under
/// `content`. An object only when the request set `logprobs: true` AND the
/// engine emitted per-token logprobs; otherwise the choice carries `null`.
#[derive(Serialize)]
struct ChatLogprobs {
    content: Vec<cascadia_types::TokenLogprobs>,
}

#[derive(Serialize)]
struct ChatChoice {
    index: u32,
    message: ChatChoiceMessage,
    finish_reason: &'static str,
    /// Required (nullable) by the OpenAI schema: serialized as `null` when absent.
    logprobs: Option<ChatLogprobs>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
}

#[derive(Serialize)]
struct ChatCompletionResponse {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: Usage,
}

// --- Legacy /v1/completions (OpenAI-compatible) -------------------------

/// OpenAI `prompt` is a single string or an array of strings.
#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum PromptSpec {
    Single(String),
    Multiple(Vec<String>),
}

#[derive(Deserialize, Debug)]
pub struct CompletionRequest {
    pub model: String,
    pub prompt: PromptSpec,
    /// `null` = unset = the server default ([`GenerationDefaults`]). This
    /// endpoint has no `max_completion_tokens` (OpenAI's legacy schema).
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// `null` = unset = the server default ([`GenerationDefaults`]).
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    /// Any integer from `i64::MIN` to `u64::MAX` (the spec's `seed` is a
    /// plain integer); a negative one reaches the engine as its
    /// two's-complement `u64` (`-1` → `u64::MAX`). See [`de_seed`].
    #[serde(default, deserialize_with = "de_seed")]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub logprobs: Option<u32>,
    /// `null` = unset.
    #[serde(default, deserialize_with = "de_null_default")]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// Prepend the prompt to the returned text (OpenAI `echo`). `null` = unset.
    #[serde(default, deserialize_with = "de_null_default")]
    pub echo: bool,
}

impl CompletionRequest {
    /// See [`ChatCompletionRequest::sampling_params`].
    fn sampling_params(&self, defaults: &GenerationDefaults) -> cascadia_types::SamplingParams {
        cascadia_types::SamplingParams {
            top_p: self.top_p.unwrap_or(defaults.top_p),
            top_k: self.top_k.unwrap_or(0),
            seed: self.seed,
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            stop: self
                .stop
                .as_ref()
                .map(|s| match s {
                    StopSpec::Single(x) => vec![x.clone()],
                    StopSpec::Multiple(v) => v.clone(),
                })
                .unwrap_or_default(),
            temperature_unset: self.temperature.is_none() && defaults.temperature_unset,
        }
    }

    /// Legacy `logprobs` is an integer count (number of top logprobs), unlike
    /// the chat endpoint's bool. 0 / None disables.
    fn logprobs_count(&self) -> u32 {
        self.logprobs.unwrap_or(0).min(20)
    }
}

#[derive(Serialize)]
struct CompletionChoice {
    text: String,
    index: u32,
    finish_reason: &'static str,
    // NOTE: the real OpenAI *legacy* completions `logprobs` object has a
    // different shape than chat's (`{tokens, token_logprobs, top_logprobs,
    // text_offset}` vs chat's `{content: [...]}`). We reuse the chat-style
    // `ChatLogprobs` here for now; it's moot until an engine actually emits
    // per-token logprobs (none do yet — same deferral as #14), at which point
    // converting to the legacy schema is the follow-up. The field is `null`
    // when empty (the OpenAI schema requires it, nullable), so a legacy client
    // sees no malformed object today.
    logprobs: Option<ChatLogprobs>,
}

#[derive(Serialize)]
struct CompletionResponse {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<CompletionChoice>,
    usage: Usage,
}

fn now_unix() -> i64 {
    jiff::Timestamp::now().as_second()
}

/// Last-resort formatting when no chat template is available.
///
/// The previous behaviour joined every turn as `role: content\n…`,
/// which works on permissive base models but produces visibly broken
/// transcripts on instruct models and on the mock engine — the engine
/// sees the assistant's prior turn re-inserted as input, and on the
/// next request the response includes that prior content verbatim.
///
/// Without a real chat template we can't reconstruct the model's
/// multi-turn format honestly, so render only the latest user message.
/// That gives one-shot prompting (no multi-turn memory) but doesn't
/// produce confusing duplicated output. Multi-turn coherence requires
/// a real tokenizer_config.json with `chat_template` populated.
///
/// When there's no `user` turn at all (e.g. a system-only request), fall
/// back to the last message of any role rather than rendering empty — an
/// empty render trips the 400 "no prompt content" guard and would reject
/// a request the old all-turns formatter admitted.
fn render_prompt_legacy(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .or_else(|| messages.last())
        .map(|m| m.content.clone())
        .unwrap_or_default()
}

/// Build the minijinja environment for a model's HF chat template ONCE, with
/// the template pre-parsed and the HF-compat shims installed. The template is
/// fixed at model load, so this is built at router construction and reused
/// across every request — the ~17 KB Gemma 3/4 macro template is parsed once,
/// not on each `/v1/chat/completions` call. Returns Err on parse failure so the
/// caller can fall back to the legacy formatter.
/// serde_json formatter with Python `json.dumps` separators: the default
/// `(", ", ": ")`, or whatever the template passed as `separators=` (Inkling's
/// template asks for the compact `(",", ":")`). serde_json's compact formatter
/// omits both spaces, which is why the default is not simply the builtin.
struct PyDumpsCompact {
    item: Vec<u8>,
    key: Vec<u8>,
}

impl Default for PyDumpsCompact {
    fn default() -> Self {
        Self {
            item: b", ".to_vec(),
            key: b": ".to_vec(),
        }
    }
}

impl serde_json::ser::Formatter for PyDumpsCompact {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(&self.item)
        }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(&self.item)
        }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(&self.key)
    }
}

/// `json.dumps(sort_keys=True)`: rebuild every object with its keys in sorted
/// order (recursively), leaving arrays and scalars untouched.
fn sort_json_keys(v: serde_json::Value) -> serde_json::Value {
    match v {
        serde_json::Value::Object(m) => {
            let mut entries: Vec<(String, serde_json::Value)> = m.into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut out = serde_json::Map::new();
            for (k, val) in entries {
                out.insert(k, sort_json_keys(val));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(a) => {
            serde_json::Value::Array(a.into_iter().map(sort_json_keys).collect())
        }
        other => other,
    }
}

/// Escape every non-ASCII scalar as `\uXXXX` (surrogate pairs above the BMP),
/// the way `json.dumps(ensure_ascii=True)` does. Safe to run over serialized
/// JSON: structural bytes are all ASCII, so only string contents are touched.
fn escape_non_ascii(s: &str) -> String {
    if s.is_ascii() {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut buf = [0u16; 2];
            for unit in c.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// `tojson` with Python `json.dumps` semantics, shadowing minijinja's builtin.
///
/// transformers replaces Jinja2's `tojson` with a bare `json.dumps(...,
/// ensure_ascii=False)`, so every HF chat template was authored against that
/// output. minijinja's builtin differs twice over: it escapes `< > & '` to
/// `\uXXXX` for HTML safety, and it uses serde_json's space-free separators.
/// Rendering through it puts tool schemas on the wire in bytes the model never
/// saw during training. The builtin also rejects any kwarg but `indent`, and a
/// rejected kwarg fails the whole render — which is how `ensure_ascii=False`
/// silently cost GLM-5 its tools.
fn py_tojson(
    value: minijinja::value::Value,
    indent: Option<minijinja::value::Value>,
    args: minijinja::value::Kwargs,
) -> Result<minijinja::value::Value, minijinja::Error> {
    use minijinja::value::Value;
    use minijinja::{Error, ErrorKind};

    let indent = match indent {
        Some(v) => Some(v),
        None => args.get::<Option<Value>>("indent")?,
    };
    let indent = match indent {
        None => None,
        Some(v) => match bool::try_from(v.clone()).ok() {
            Some(true) => Some(2),
            Some(false) => None,
            None => Some(usize::try_from(v)?),
        },
    };
    let ensure_ascii = args.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    // transformers' shim also accepts sort_keys and separators (Inkling's
    // template renders tool specs and tool calls with
    // `tojson(sort_keys=true, separators=(",", ":"))`). Both are honoured with
    // json.dumps semantics; anything else unknown still fails the render
    // rather than silently producing a prompt the model never saw.
    let sort_keys = args.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let separators = match args.get::<Option<Value>>("separators")? {
        None => None,
        Some(v) => {
            let parts: Vec<String> = v
                .try_iter()
                .ok()
                .map(|it| it.map(|x| x.to_string()).collect())
                .unwrap_or_default();
            if parts.len() != 2 {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "tojson: separators= must be a (item, key) pair",
                ));
            }
            Some((parts[0].clone(), parts[1].clone()))
        }
    };
    args.assert_all_used()?;
    // Python honours an explicit separators tuple under indent (items end in
    // the item separator, keys use the key separator); serde_json's pretty
    // formatter has fixed separators. Refuse the combination rather than
    // silently emitting bytes the template did not ask for.
    if indent.is_some() && separators.is_some() {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "tojson: separators= together with indent= is not supported",
        ));
    }

    // Route through serde_json::Value when keys must be sorted (a serde_json
    // Map may preserve insertion order when the `preserve_order` feature is
    // unified into the build; sorting explicitly keeps the output stable).
    let sorted: Option<serde_json::Value> = if sort_keys {
        Some(sort_json_keys(serde_json::to_value(&value).map_err(
            |err| {
                Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(err)
            },
        )?))
    } else {
        None
    };
    let mut out = Vec::<u8>::new();
    let res = match indent {
        // Python switches to `(',', ': ')` under indent, which is exactly what
        // serde_json's pretty formatter already emits.
        Some(n) => {
            let pad = " ".repeat(n);
            let fmt = serde_json::ser::PrettyFormatter::with_indent(pad.as_bytes());
            let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
            match &sorted {
                Some(sv) => serde::Serialize::serialize(sv, &mut ser),
                None => serde::Serialize::serialize(&value, &mut ser),
            }
        }
        None => {
            let fmt = match &separators {
                Some((item, key)) => PyDumpsCompact {
                    item: item.as_bytes().to_vec(),
                    key: key.as_bytes().to_vec(),
                },
                None => PyDumpsCompact::default(),
            };
            let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
            match &sorted {
                Some(sv) => serde::Serialize::serialize(sv, &mut ser),
                None => serde::Serialize::serialize(&value, &mut ser),
            }
        }
    };
    res.map_err(|err| {
        Error::new(ErrorKind::InvalidOperation, "cannot serialize to JSON").with_source(err)
    })?;

    let json = String::from_utf8(out).map_err(|err| {
        Error::new(ErrorKind::InvalidOperation, "JSON output was not UTF-8").with_source(err)
    })?;
    let json = if ensure_ascii {
        escape_non_ascii(&json)
    } else {
        json
    };
    // Safe-string like the builtin: the value is already JSON-encoded and must
    // not be HTML-escaped again if a caller enables autoescape.
    Ok(Value::from_safe_string(json))
}

/// Render a spread of message shapes through `env` and report the ones that
/// fail for engine-compatibility reasons.
///
/// A template that parses is not a template that renders. Every compatibility
/// gap found so far — a `tojson` kwarg, a Python string method, `strftime_now`
/// — lives inside a branch that only executes for a particular message shape,
/// so a tools-only failure stays invisible until the first tools request.
/// Running the shapes at load turns that into a startup signal.
///
/// `Rejected` outcomes are omitted: a template refusing a system role is it
/// doing its job, not a defect.
/// Log the smoke battery's verdict once, at load.
fn report_chat_template_smoke(env: &minijinja::Environment<'static>) {
    for (case, err) in chat_template_smoke_failures(env) {
        tracing::error!(
            case,
            error = %err,
            "chat_template does not render this message shape; requests of this shape will fail"
        );
    }
}

fn chat_template_smoke_failures(
    env: &minijinja::Environment<'static>,
) -> Vec<(&'static str, String)> {
    fn m(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }
    let tools = [Tool {
        r#type: "function".into(),
        function: serde_json::json!({
            "name": "get_weather",
            "description": "Get the weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }),
    }];
    let call = m("assistant", "");
    let call = ChatMessage {
        tool_calls: Some(vec![ToolCall {
            id: "call_0".into(),
            r#type: "function".into(),
            function: FunctionCall {
                name: "get_weather".into(),
                arguments: r#"{"city":"Paris"}"#.into(),
            },
        }]),
        ..call
    };
    let tool_reply = ChatMessage {
        tool_call_id: Some("call_0".into()),
        ..m("tool", "18C and clear")
    };

    let plain = [m("user", "hi")];
    let with_system = [m("system", "be brief"), m("user", "hi")];
    let multi_turn = [m("user", "hi"), m("assistant", "hello"), m("user", "more")];
    let round_trip = [m("user", "weather in Paris?"), call, tool_reply];

    #[allow(clippy::type_complexity)]
    let cases: [(&'static str, &[ChatMessage], Option<&[Tool]>, bool); 7] = [
        ("plain", &plain, None, true),
        ("system", &with_system, None, true),
        ("multi-turn", &multi_turn, None, true),
        ("tools", &plain, Some(&tools), true),
        ("tools+thinking-off", &plain, Some(&tools), false),
        ("tool-call round trip", &round_trip, Some(&tools), true),
        ("thinking-off", &plain, None, false),
    ];

    cases
        .into_iter()
        .filter_map(|(name, msgs, tools, thinking)| {
            match render_with_chat_env(env, msgs, "", "", thinking, None, tools) {
                Err(PromptRenderError::Failed(e)) => Some((name, e)),
                _ => None,
            }
        })
        .collect()
}

fn build_chat_env(template_src: &str) -> Result<minijinja::Environment<'static>, String> {
    use minijinja::value::Value;
    use minijinja::{Environment, Error, ErrorKind};

    let mut env = Environment::new();
    // HF chat templates were authored against transformers' Jinja2 env,
    // which calls Python string methods (.startswith, .endswith, .strip,
    // .split, .find, .replace, …). Minijinja doesn't ship those by
    // default, so we install the pycompat unknown-method callback —
    // Qwen3's template, for example, calls messages[0].role.startswith
    // and would otherwise fail.
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    // HF templates throw via raise_exception("...") on malformed input
    // (e.g. a system message after the first user message). We surface
    // the message as a render error so the caller can decide whether to
    // fall back; either way the request shouldn't 500.
    env.add_function("raise_exception", |msg: String| -> Result<Value, Error> {
        Err(Error::new(ErrorKind::InvalidOperation, msg.clone())
            .with_source(TemplateRejection(msg)))
    });
    // Some templates (Llama 3) call strftime_now() to embed the current date in
    // the system prompt. UTC keeps the render reproducible across a fleet whose
    // nodes need not share a timezone. An unsupported format is an error, not
    // an empty string: a blank date reads as a model quirk, not a bug.
    env.add_function("strftime_now", |fmt: String| -> Result<Value, Error> {
        // jiff's strict `strtime::format` rejects an unknown directive (the
        // `Display` form of `Timestamp::strftime` would echo it). A UTC `Zoned`
        // makes `%Z` render "UTC".
        let now = jiff::Timestamp::now().to_zoned(jiff::tz::TimeZone::UTC);
        let out = jiff::fmt::strtime::format(&fmt, &now).map_err(|_| {
            Error::new(
                ErrorKind::InvalidOperation,
                format!("strftime_now: unsupported format string {fmt:?}"),
            )
        })?;
        Ok(Value::from(out))
    });
    // Shadows minijinja's HTML-safe builtin; see `py_tojson`.
    env.add_filter("tojson", py_tojson);

    // HF templates authored for Jinja2 use the Python `.N` subscript
    // (`m.content.0.type`) which minijinja's parser rejects as a float
    // ("unexpected float, expected identifier or integer"). Rewrite it to the
    // bracket form `m.content[0]` that minijinja accepts. GLM-5's tool handling
    // hits this; without the rewrite the whole template fails to parse and the
    // API silently drops to the legacy formatter.
    //
    // HF's `{% generation %}` / `{% endgeneration %}` (Qwen3.8 wraps assistant
    // turns in them) only mark assistant tokens for transformers'
    // `return_assistant_tokens_mask`; the rendered text is the same. minijinja
    // has no such statement and fails the whole parse, so turn them into
    // `{% with %}` / `{% endwith %}`, which scope their body the way
    // transformers' generation block does (a `{% set %}` inside stays inside).
    let src = sanitize_hf_generation_tags(template_src);
    let src = sanitize_numeric_dot_index(&src).into_owned();

    // add_template_owned (not add_template) so the Environment owns the source
    // and is 'static — it can then live in AppState behind an Arc.
    env.add_template_owned("chat", src)
        .map_err(|e| format!("template parse: {e}"))?;
    Ok(env)
}

/// Whether the API renders ov-genai's prompts with `template_src`: the
/// template parses and renders the "thinking-off" smoke case (a plain user
/// turn, thinking off), the one shape ov-genai receives pre-rendered (a
/// thinking-on prompt is left for ov-genai to render). `Err` carries the parse
/// or render error. A request whose own render fails still falls back to the
/// legacy formatter, per request. For callers outside the router (the CLI)
/// that must agree with the API on whether the prompt arrives already
/// templated.
pub fn check_chat_template(template_src: &str) -> Result<(), String> {
    let env = build_chat_env(template_src)?;
    let failed: Vec<String> = chat_template_smoke_failures(&env)
        .into_iter()
        .filter(|(case, _)| *case == "thinking-off")
        .map(|(case, e)| format!("{case}: {e}"))
        .collect();
    if failed.is_empty() {
        Ok(())
    } else {
        Err(format!("template render: {}", failed.join("; ")))
    }
}

/// Rewrite HF's `{% generation %}` / `{% endgeneration %}` statements to
/// `{% with %}` / `{% endwith %}` (same scoping, same output), keeping
/// whitespace-control markers (`{%-`, `{%+`, `-%}`, `+%}`) and inner whitespace
/// as they were. Only the statement name directly after the block opener is
/// matched, as a whole word, so `add_generation_prompt` and `generation`
/// elsewhere are left alone, and `{% raw %}…{% endraw %}` spans are skipped.
/// Not handled: a `{% generation %}` spelled inside a string literal, which no
/// known template does.
fn sanitize_hf_generation_tags(src: &str) -> std::borrow::Cow<'_, str> {
    let b = src.as_bytes();
    // Byte offset of the statement name in the block tag opening at `open`.
    let name_at = |open: usize| {
        let mut j = open + 2;
        if matches!(b.get(j), Some(b'-' | b'+')) {
            j += 1;
        }
        while b.get(j).is_some_and(u8::is_ascii_whitespace) {
            j += 1;
        }
        j
    };
    // Whether the word at `at` is exactly `word`.
    let is_word = |at: usize, word: &str| {
        src[at..].starts_with(word)
            && b.get(at + word.len())
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || *c == b'_'))
    };
    let mut out = String::new();
    let mut last = 0usize;
    let mut i = 0usize;
    while let Some(off) = src[i..].find("{%") {
        let open = i + off;
        let j = name_at(open);
        let (word, replacement) = if is_word(j, "endgeneration") {
            ("endgeneration", "endwith")
        } else if is_word(j, "generation") {
            ("generation", "with")
        } else if is_word(j, "raw") {
            // Everything up to the matching `{% endraw %}` is literal text.
            let mut k = j;
            i = loop {
                match src[k..].find("{%") {
                    Some(o) => {
                        let n = name_at(k + o);
                        if is_word(n, "endraw") {
                            break n;
                        }
                        k = k + o + 2;
                    }
                    None => break src.len(),
                }
            };
            continue;
        } else {
            i = open + 2;
            continue;
        };
        out.push_str(&src[last..j]);
        out.push_str(replacement);
        last = j + word.len();
        i = last;
    }
    if last == 0 {
        return std::borrow::Cow::Borrowed(src);
    }
    out.push_str(&src[last..]);
    std::borrow::Cow::Owned(out)
}

/// Rewrite Jinja2 numeric dot-index (`foo.0`, `bar.12`) to bracket-index
/// (`foo[0]`, `bar[12]`). Only a `.` that follows an identifier char / `]` / `)`
/// and precedes a digit run is converted, so real float literals (`1.5`, where
/// the `.` follows a digit) are left untouched. Byte-slice copies keep it
/// UTF-8-safe (the `.` and digits are ASCII, always char boundaries).
fn sanitize_numeric_dot_index(src: &str) -> std::borrow::Cow<'_, str> {
    let b = src.as_bytes();
    let mut out = String::new();
    let mut last = 0usize;
    let mut i = 0usize;
    let mut changed = false;
    while i < b.len() {
        if b[i] == b'.' && i > 0 {
            let prev = b[i - 1];
            let prev_base =
                prev.is_ascii_alphabetic() || prev == b'_' || prev == b']' || prev == b')';
            if prev_base && b.get(i + 1).is_some_and(|a| a.is_ascii_digit()) {
                let mut j = i + 1;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
                out.push_str(&src[last..i]);
                out.push('[');
                out.push_str(&src[i + 1..j]);
                out.push(']');
                last = j;
                i = j;
                changed = true;
                continue;
            }
        }
        i += 1;
    }
    if !changed {
        return std::borrow::Cow::Borrowed(src);
    }
    out.push_str(&src[last..]);
    std::borrow::Cow::Owned(out)
}

/// Render messages through a pre-built chat environment (see [`build_chat_env`]).
/// Returns Err on any render error so the caller can fall back to
/// [`render_prompt_legacy`] rather than fail the request entirely.
fn render_with_chat_env(
    env: &minijinja::Environment<'static>,
    messages: &[ChatMessage],
    bos_token: &str,
    eos_token: &str,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    tools: Option<&[Tool]>,
) -> Result<String, PromptRenderError> {
    use minijinja::context;
    use minijinja::value::Value;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| PromptRenderError::Failed(format!("template lookup: {e}")))?;
    let by_recipient = tmpl.source().contains(RECIPIENT_FRAMING);
    let messages_value: Vec<Value> = messages
        .iter()
        .map(|m| {
            let mut obj = serde_json::json!({ "role": m.role, "content": m.content });
            if by_recipient && m.role == "assistant" {
                // A past reply's `<think>` block goes back to the private
                // message it came from, not into the visible one.
                if let Some((reasoning, answer)) = m
                    .content
                    .trim_start()
                    .strip_prefix(THINK_OPEN)
                    .and_then(|c| c.split_once(THINK_CLOSE))
                {
                    obj["reasoning_content"] = serde_json::json!(reasoning);
                    obj["content"] = serde_json::json!(answer);
                }
            }
            if let Some(tc) = &m.tool_calls {
                // HF chat templates (Qwen3 etc.) iterate `tool_call.arguments | items`,
                // expecting a JSON object; OpenAI ships `arguments` as a string. Parse it for
                // the template context (the wire format stays a string) so the render doesn't
                // error ("cannot convert value into pairs") and silently fall back to legacy.
                let mut tcv = serde_json::to_value(tc).unwrap_or_default();
                if let Some(arr) = tcv.as_array_mut() {
                    for call in arr {
                        if let Some(s) = call
                            .pointer("/function/arguments")
                            .and_then(|v| v.as_str())
                            .map(str::to_owned)
                        {
                            if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&s) {
                                call["function"]["arguments"] = parsed;
                            }
                        }
                    }
                }
                obj["tool_calls"] = tcv;
            }
            if let Some(id) = &m.tool_call_id {
                obj["tool_call_id"] = serde_json::json!(id);
            }
            if let Some(name) = &m.name {
                obj["name"] = serde_json::json!(name);
            }
            Value::from_serialize(obj)
        })
        .collect();
    let tools_value: Option<Vec<Value>> =
        tools.map(|ts| ts.iter().map(Value::from_serialize).collect());
    let ctx = context! {
        messages => messages_value,
        add_generation_prompt => true,
        enable_thinking => enable_thinking,
        bos_token => bos_token,
        eos_token => eos_token,
        tools => tools_value,
    };
    // `reasoning_effort` is added only when Some: a `None` value renders as
    // Jinja `none`, which `is defined` / `default()` treat as a caller's choice.
    // Left out entirely, the template's own default applies (GLM-5 resolves
    // undefined to 'max'; Qwen3.8 to 'xhigh').
    let ctx = match reasoning_effort {
        Some(effort) => context! { reasoning_effort => effort, ..ctx },
        None => ctx,
    };
    tmpl.render(ctx).map_err(|e| classify_render_error(&e))
}

/// Marker attached to `raise_exception(...)` errors so a template's own
/// validation stays distinguishable from an engine compatibility gap after
/// minijinja has wrapped it in template context.
#[derive(Debug)]
struct TemplateRejection(String);

impl std::fmt::Display for TemplateRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TemplateRejection {}

/// Why a chat-prompt render produced no prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptRenderError {
    /// The request cannot be served as asked: the template rejected it via
    /// `raise_exception(...)` (role ordering, an unsupported role), or it needs
    /// a capability this model lacks. A client error — resending unchanged
    /// cannot help.
    Rejected(String),
    /// The template could not be rendered, or none is loaded and the request
    /// needs one. A server error — the request was well-formed.
    Failed(String),
}

impl std::fmt::Display for PromptRenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rejected(m) => write!(f, "chat template rejected the request: {m}"),
            Self::Failed(m) => write!(f, "chat template render failed: {m}"),
        }
    }
}

impl std::error::Error for PromptRenderError {}

fn classify_render_error(err: &minijinja::Error) -> PromptRenderError {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(reject) = e.downcast_ref::<TemplateRejection>() {
            return PromptRenderError::Rejected(reject.0.clone());
        }
        cur = e.source();
    }
    PromptRenderError::Failed(format!("template render: {err}"))
}

/// The one place that decides what a failed render means.
///
/// A template render is the only thing that can put tool definitions into a
/// prompt — [`render_prompt_legacy`] has no way to express them, and emits none
/// of the model's role markers. Falling back on a tools request therefore
/// returns a confident answer to a question the model was never asked, so tools
/// requests fail loudly instead. Tool-less requests keep the fallback, since a
/// degraded prompt still beats a dead endpoint.
/// What the template should see as `reasoning_effort`, and how it was chosen.
#[derive(Clone, Copy, Debug, Default)]
pub struct EffortArgs<'a> {
    /// The API's word: OpenAI vocabulary mapped onto GLM's high/max levels
    /// (`effective_reasoning_effort`).
    pub mapped: Option<&'a str>,
    /// The caller's own word, verbatim.
    pub raw: Option<&'a str>,
    /// The caller set `enable_thinking` explicitly (a toggle beats an effort
    /// word that would switch thinking off).
    pub explicit_thinking: bool,
    /// The template distinguishes the OpenAI words (see
    /// [`template_speaks_effort_words`]).
    pub template_words: bool,
}

/// Does `env` treat OpenAI's `reasoning_effort` words as distinct levels?
/// Probed once at load by rendering the same message with "low" and "medium":
/// Inkling (none/minimal/low/medium/high/max → a numeric thinking level) and
/// Qwen3.8 (xhigh/medium/low) render them differently; GLM-5 (`'high' if
/// reasoning_effort == 'high' else 'max'`) and templates that ignore the
/// effort render them identically, and keep the GLM mapping.
pub fn template_speaks_effort_words(
    env: &minijinja::Environment<'static>,
    bos_token: &str,
    eos_token: &str,
) -> bool {
    let msgs = [ChatMessage {
        role: "user".into(),
        content: "probe".into(),
        name: None,
        tool_calls: None,
        tool_call_id: None,
    }];
    let render =
        |w: &str| render_with_chat_env(env, &msgs, bos_token, eos_token, true, Some(w), None);
    match (render("low"), render("medium")) {
        (Ok(a), Ok(b)) => a != b,
        // A probe render that errors is indeterminate, not "identical" — a
        // template that genuinely speaks the effort words but throws on the
        // bare probe input (e.g. it requires a system turn) would otherwise be
        // silently mapped GLM-style, escalating a thinking-off/low request.
        // Fall back to the mapping but leave a trace so the mis-detection is
        // visible.
        (Err(e), _) | (_, Err(e)) => {
            warn!(
                error = %e,
                "reasoning_effort probe could not render the chat template; assuming GLM-style high/max mapping (effort words will not reach the template)"
            );
            false
        }
    }
}

/// The template frames by recipient (see [`MarkerIds::Recipient`]).
fn frames_by_recipient(env: &minijinja::Environment<'static>) -> bool {
    env.get_template("chat")
        .is_ok_and(|t| t.source().contains(RECIPIENT_FRAMING))
}

fn render_or_fallback(
    env: Option<&minijinja::Environment<'static>>,
    messages: &[ChatMessage],
    bos_token: &str,
    eos_token: &str,
    enable_thinking: bool,
    effort: EffortArgs<'_>,
    tools: Option<&[Tool]>,
) -> Result<String, PromptRenderError> {
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    let Some(env) = env else {
        if has_tools {
            // vLLM likewise refuses tool use without a chat template rather
            // than answering as if no tools had been sent.
            return Err(PromptRenderError::Rejected(
                "this model has no chat template, so tool definitions cannot be rendered".into(),
            ));
        }
        return Ok(render_prompt_legacy(messages));
    };
    // Which `reasoning_effort` the template sees, in order of preference.
    //
    // Templates that distinguish OpenAI's words (`template_words`, probed at
    // load — Inkling, Qwen3.8) get the caller's own word: the GLM mapping
    // would silently turn "none" or "low" into "high" (measured on Inkling:
    // a thinking-off request rendered at level 0.9). Thinking off with no
    // effort given sends "none" (Inkling switches thinking through the
    // effort). An explicit `enable_thinking: true` beats a "none" — the
    // documented toggle-wins rule — by sending the mapped word instead. Then
    // the mapped word, then undefined (the template's default) so Qwen3.8's
    // rejection of "high" lands on its `default('xhigh')`.
    //
    // Every other template (GLM-5's high/max vocabulary, or one that ignores
    // the effort) sees the mapped word first, as before; on a rejection, the
    // caller's own word if it differs, else undefined.
    //
    // A word the caller chose that the template rejects stays a rejection
    // (the 400 below) — unless it is also the API's mapped word, which is the
    // API's to discard. Serving a rejected caller word at another level would
    // drop a parameter the caller believed had taken effect.
    //
    // Substring match, coupled to the templates' `raise_exception` prose:
    // Qwen3.8 says "Unexpected reasoning effort ...", Inkling "Unknown
    // reasoning_effort: ...", and the underscore spelling covers a template
    // that names the parameter instead.
    let rejects_effort = |r: &Result<String, PromptRenderError>| {
        matches!(r, Err(PromptRenderError::Rejected(m)) if {
            let m = m.to_ascii_lowercase();
            m.contains("reasoning effort") || m.contains("reasoning_effort")
        })
    };
    // Muse Glimmer takes low/medium/high/xhigh only and cannot switch its
    // reasoning off: thinking off is its smallest effort, and no effort given
    // is the template's own default rather than the mapped word.
    let by_recipient = frames_by_recipient(env);
    let effort = if !by_recipient {
        effort
    } else if !enable_thinking {
        EffortArgs {
            mapped: Some("low"),
            ..Default::default()
        }
    } else if effort.template_words && matches!(effort.raw, None | Some("none")) {
        EffortArgs::default()
    } else {
        effort
    };
    let EffortArgs {
        mapped,
        raw,
        explicit_thinking,
        template_words,
    } = effort;
    fn push<'a>(order: &mut Vec<Option<&'a str>>, w: Option<&'a str>) {
        if !order.contains(&w) {
            order.push(w);
        }
    }
    // OpenAI's "minimal" is Muse Glimmer's nearest word: "low". Other
    // templates keep their 400.
    let low_for_minimal = |r: &str| by_recipient && r == "minimal";
    fn push_raw<'a>(order: &mut Vec<Option<&'a str>>, r: &'a str, low: bool) {
        push(order, Some(r));
        if low {
            push(order, Some("low"));
        }
    }
    let mut order: Vec<Option<&str>> = Vec::with_capacity(5);
    if template_words {
        match raw {
            Some("none") if enable_thinking && explicit_thinking => push(&mut order, mapped),
            Some(r) => push_raw(&mut order, r, low_for_minimal(r)),
            None if !enable_thinking => push(&mut order, Some("none")),
            None => push(&mut order, mapped),
        }
        push(&mut order, mapped);
    } else {
        push(&mut order, mapped);
        if let Some(r) = raw {
            push_raw(&mut order, r, low_for_minimal(r));
        }
    }
    push(&mut order, None);
    // The caller's own word, when it is not also the API's ("minimal" is
    // refused only once "low" is too).
    let callers = raw
        .map(|r| if low_for_minimal(r) { "low" } else { r })
        .filter(|r| Some(*r) != mapped);
    let mut first = Err(PromptRenderError::Failed("no render attempted".into()));
    for (i, candidate) in order.iter().enumerate() {
        first = render_with_chat_env(
            env,
            messages,
            bos_token,
            eos_token,
            enable_thinking,
            *candidate,
            tools,
        );
        if !rejects_effort(&first) {
            break;
        }
        // The caller's own word was rejected: that is their 400 to see.
        if callers.is_some() && *candidate == callers {
            break;
        }
        if i + 1 < order.len() {
            tracing::info!(
                rejected = ?candidate,
                next = ?order[i + 1],
                "chat_template rejected a reasoning_effort word; rendering again"
            );
        }
    }
    match first {
        Ok(s) => Ok(s),
        // A raise_exception is the template validating its own input; other
        // engines surface it rather than papering over it.
        Err(e @ PromptRenderError::Rejected(_)) => Err(e),
        Err(e @ PromptRenderError::Failed(_)) if has_tools => Err(e),
        Err(e) => {
            tracing::error!(
                error = %e,
                "chat_template render failed; falling back to legacy formatter — prompt will lack role markers"
            );
            Ok(render_prompt_legacy(messages))
        }
    }
}

fn render_prompt(
    state: &AppState,
    messages: &[ChatMessage],
    enable_thinking: bool,
    effort: EffortArgs<'_>,
    tools: Option<&[Tool]>,
) -> Result<String, PromptRenderError> {
    // ov-genai applies the model's own template, so the engine gets raw text.
    // Tools would be dropped on the floor here, so refuse rather than pretend.
    // `reasoning_effort` (the caller's parameter above) is also dropped on
    // this branch, intentionally: ov-genai applies its own template with the
    // effort undefined, so there is nowhere for the mapped value to go.
    if state.engine_applies_template {
        // the child renders the GGUF chat template on the forwarded turns;
        // the prompt is a fallback and must simply be non-empty
        return Ok(render_prompt_legacy(messages));
    }
    if state.defer_template_on_thinking && enable_thinking {
        if tools.is_some_and(|t| !t.is_empty()) {
            return Err(PromptRenderError::Failed(
                "engine-side templating is active for thinking requests; tools cannot be forwarded"
                    .into(),
            ));
        }
        return Ok(render_prompt_legacy(messages));
    }
    render_or_fallback(
        state.chat_env.as_deref(),
        messages,
        &state.bos_token,
        &state.eos_token,
        enable_thinking,
        EffortArgs {
            template_words: state.effort_words,
            ..effort
        },
        tools,
    )
}

/// Tools sent and not switched off: the reply may be a tool call.
fn tools_active(tool_choice: &Option<serde_json::Value>, tools_present: bool) -> bool {
    tools_present && tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none")
}

/// A chat reply's [`MarkerFilter`]; with `tools_active`, the calls a dialect
/// frames out of band are kept out of its text.
fn chat_marker(
    state: &AppState,
    enable_thinking: bool,
    tools_active: bool,
) -> Option<MarkerFilter> {
    let f = MarkerFilter::new(state.marker_dialect.clone()?).with_thinking(enable_thinking);
    Some(if tools_active {
        f.with_calls_out_of_band()
    } else {
        f
    })
}

/// Decide the response message + finish_reason from accumulated text.
/// `tool_choice == Some("none")` skips parsing (always "stop").
/// `out_of_band`: the calls a marker dialect kept out of `buf`
/// ([`MarkerFilter::take_calls`]); `buf` is then not scanned for calls.
fn build_choice(
    buf: String,
    tool_choice: &Option<serde_json::Value>,
    tools_present: bool,
    enable_thinking: bool,
    out_of_band: Option<Vec<ToolCall>>,
) -> (ChatChoiceMessage, &'static str) {
    if tools_active(tool_choice, tools_present) {
        let calls = match out_of_band {
            Some(calls) => (!calls.is_empty()).then_some(calls),
            None => parse_tool_calls(tool_call_scan_text(&buf, enable_thinking)),
        };
        if let Some(calls) = calls {
            return (
                ChatChoiceMessage {
                    role: "assistant",
                    content: None,
                    tool_calls: Some(calls),
                    function_call: None,
                },
                "tool_calls",
            );
        }
    }
    (
        ChatChoiceMessage {
            role: "assistant",
            content: Some(buf),
            tool_calls: None,
            function_call: None,
        },
        "stop",
    )
}

/// Closing delimiter every hybrid-reasoning template this stack serves uses
/// (GLM-4.5+, Qwen3, R1-distill). Deliberately NOT a dialect registry: only
/// one delimiter is in use today. Add a second the day a second one ships on
/// real hardware, not before.
const THINK_CLOSE: &str = "</think>";

/// Restrict tool-call scanning to text after the model's private scratchpad,
/// so a `<tool_call>` block drafted while reasoning isn't executed as a real
/// call. Splits on the FIRST `</think>` — the answer itself may go on to
/// mention the literal string again, and that must not re-open the scratchpad.
///
/// Armed by `enable_thinking` from the REQUEST, not by sniffing `buf`:
/// tool-call markers are self-announcing, a reasoning delimiter is not, so
/// arming is decided by the REQUEST. Sniffing the first `</think>` regardless
/// of arming state is wrong in both directions — thinking-off has no
/// scratchpad, so a real call whose own arguments happen to contain the
/// literal `</think>` gets truncated and silently dropped (a regression this
/// arming closes); thinking-on still cannot be fully unambiguous since the
/// scratchpad and the delimiter both come from the model, but that is the
/// pre-existing, narrower risk this function was written to bound.
///
/// A request truncated mid-reasoning has no `</think>` at all, so the whole
/// buffer — scratchpad included — is still scanned and a drafted call can
/// still fire. Closing that gap needs a request-armed reasoning/answer split,
/// deferred to a follow-up along with the wiring that would use it.
fn tool_call_scan_text(buf: &str, enable_thinking: bool) -> &str {
    if !enable_thinking {
        return buf;
    }
    buf.find(THINK_CLOSE)
        .map_or(buf, |idx| &buf[idx + THINK_CLOSE.len()..])
}

/// Opening marker of the `<tool_call>…</tool_call>` block dialects
/// (Hermes/Qwen JSON, Qwen3 `<function=…>` XML, GLM arg-kv).
const TOOL_CALL_OPEN: &str = "<tool_call>";

/// Llama-3.1's explicit whole-output tool-call marker.
const PYTHON_TAG: &str = "<|python_tag|>";

/// Incremental content/tool-call split for a streamed chat reply with tools
/// active. Fed the same translated text the non-streaming path accumulates,
/// it releases every byte that can no longer become part of a tool call and
/// withholds the rest, so content streams live while the final decision is
/// still exactly `parse_tool_calls(tool_call_scan_text(full_text, …))`.
///
/// Withheld from the hold point on, where scanning starts at 0 or (thinking
/// on) just past the first `</think>`, mirroring `tool_call_scan_text`:
/// * from the scan start, while the first non-whitespace text there is
///   undecided or starts a whole-output call (`{`, `[`, `<|python_tag|>` or
///   a prefix of it) — the bare-JSON / Llama-3.1 dialects parse the whole
///   scan text, so none of it is content until the reply ends;
/// * otherwise from the first `<tool_call>`, or from a trailing proper
///   prefix of it (a marker split across chunks).
///
/// Before `</think>` arrives the rules apply from 0; once it does, text held
/// only for a scratchpad draft is released. Released text is never taken
/// back, and every boundary sits on an ASCII byte, so no UTF-8 char splits.
struct ToolStreamSplitter {
    buf: String,
    /// Bytes of `buf` already released as content.
    emitted: usize,
    enable_thinking: bool,
    /// Where tool-call scanning starts: 0, or just past the first `</think>`.
    scan_start: usize,
    /// Thinking on, no `</think>` yet: where the next search for it starts.
    think_from: Option<usize>,
    /// First non-whitespace byte at/after `scan_start` (`buf.len()` while
    /// only whitespace has arrived). Advanced per feed, so a long leading
    /// whitespace run is scanned once, not on every feed.
    lead: usize,
}

/// The decision at the end of a tools-active stream.
enum ToolStreamEnd<'a> {
    /// No call: the text not yet released, so the content deltas add up to
    /// the whole reply.
    Content(&'a str),
    /// Calls parsed: `content` is the text still releasable before the hold
    /// point; everything from the hold point on is dropped.
    ToolCalls {
        content: &'a str,
        calls: Vec<ToolCall>,
    },
}

impl ToolStreamSplitter {
    fn new(enable_thinking: bool) -> Self {
        Self {
            buf: String::new(),
            emitted: 0,
            enable_thinking,
            scan_start: 0,
            think_from: enable_thinking.then_some(0),
            lead: 0,
        }
    }

    /// Append `text`; return the newly releasable content (possibly empty).
    fn feed(&mut self, text: &str) -> &str {
        self.push(text);
        let start = self.emitted;
        self.emitted = self.hold_point().max(start);
        &self.buf[start..self.emitted]
    }

    /// Append the final `text` and decide: calls, or the rest as content.
    fn finish(&mut self, text: &str) -> ToolStreamEnd<'_> {
        self.push(text);
        let start = self.emitted;
        let calls = parse_tool_calls(tool_call_scan_text(&self.buf, self.enable_thinking));
        let end = if calls.is_some() {
            self.hold_point().max(start)
        } else {
            self.buf.len()
        };
        self.emitted = self.buf.len();
        let content = &self.buf[start..end];
        match calls {
            Some(calls) => ToolStreamEnd::ToolCalls { content, calls },
            None => ToolStreamEnd::Content(content),
        }
    }

    fn push(&mut self, text: &str) {
        self.buf.push_str(text);
        if let Some(from) = self.think_from {
            match self.buf[from..].find(THINK_CLOSE) {
                Some(i) => {
                    self.scan_start = from + i + THINK_CLOSE.len();
                    self.think_from = None;
                    self.lead = self.scan_start;
                }
                // Only the last `len - 1` bytes can start a delimiter that the
                // next feed completes.
                None => {
                    let mut next = self.buf.len().saturating_sub(THINK_CLOSE.len() - 1);
                    while !self.buf.is_char_boundary(next) {
                        next -= 1;
                    }
                    self.think_from = Some(next.max(from));
                }
            }
        }
        let rest = &self.buf[self.lead..];
        self.lead += rest.len() - rest.trim_start().len();
    }

    /// First byte that may still belong to a tool call.
    fn hold_point(&self) -> usize {
        let start = self.scan_start;
        let lead = &self.buf[self.lead..];
        if lead.is_empty()
            || lead.starts_with(['{', '['])
            || lead.starts_with(PYTHON_TAG)
            || PYTHON_TAG.starts_with(lead)
        {
            return start;
        }
        // Released text holds no marker at/after `start`, so the search can
        // resume at the release point.
        let from = start.max(self.emitted);
        let rest = &self.buf[from..];
        from + rest.find(TOOL_CALL_OPEN).unwrap_or_else(|| {
            (1..TOOL_CALL_OPEN.len())
                .rev()
                .find(|&k| rest.ends_with(&TOOL_CALL_OPEN[..k]))
                .map_or(rest.len(), |k| rest.len() - k)
        })
    }
}

/// Parse model tool-call output into structured calls; None when none found.
/// Shape-based + engine-agnostic; never panics (each block parsed independently,
/// malformed blocks skipped).
pub fn parse_tool_calls(text: &str) -> Option<Vec<ToolCall>> {
    let mut calls = Vec::new();
    if text.contains("<tool_call>") {
        // Qwen/Hermes: each <tool_call>…</tool_call> block.
        let mut rest = text;
        while let Some(start) = rest.find("<tool_call>") {
            let after = &rest[start + "<tool_call>".len()..];
            let inner = after.trim_start();
            // JSON Hermes: scan a brace-balanced (string/escape-aware) object so a
            // literal "</tool_call>" inside an argument value can't truncate the
            // block. Fall back to the close-tag delimiter for the XML dialect.
            if inner.starts_with('{') || inner.starts_with('[') {
                let off = after.len() - inner.len();
                if let Some(len) = balanced_json_end(&after[off..]) {
                    if let Ok(v) =
                        serde_json::from_str::<serde_json::Value>(after[off..off + len].trim())
                    {
                        if let Some(c) = call_from_value(&v) {
                            calls.push(c);
                        }
                    }
                    let tail = &after[off + len..];
                    rest = match tail.find("</tool_call>") {
                        Some(e) => &tail[e + "</tool_call>".len()..],
                        None => tail,
                    };
                    continue;
                }
            }
            let Some(end) = after.find("</tool_call>") else {
                break;
            };
            // Two non-JSON dialects share this delimiter. Try the Qwen3/MoE
            // `<function=…><parameter=…>` shape first, then GLM's bare-name +
            // `<arg_key>`/`<arg_value>` shape. Order is irrelevant to
            // correctness — each requires a marker the other never emits — but
            // keeping the older one first leaves its behaviour untouched.
            if let Some(c) = call_from_xml_function(&after[..end])
                .or_else(|| call_from_glm_arg_kv(&after[..end]))
            {
                calls.push(c);
            }
            rest = &after[end + "</tool_call>".len()..];
        }
    } else {
        // Llama-3.1: <|python_tag|> is an explicit tool-call marker. A BARE
        // whole-output JSON (no marker) is only treated as a call if it carries
        // `arguments`/`parameters` — a real Llama call always does (`parameters`,
        // even `{}`), so a plain JSON DATA answer with a stray `name` key (e.g.
        // {"name":"Alice","age":30}) isn't misread as a tool call.
        let trimmed = text.trim();
        let explicit = trimmed.starts_with("<|python_tag|>");
        let candidate = trimmed
            .strip_prefix("<|python_tag|>")
            .map(str::trim)
            .unwrap_or(trimmed);
        let looks_json = candidate.starts_with('{') || candidate.starts_with('[');
        if explicit || looks_json {
            let tool_shaped = |v: &serde_json::Value| {
                explicit || v.get("arguments").is_some() || v.get("parameters").is_some()
            };
            if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(candidate) {
                for v in &arr {
                    if tool_shaped(v) {
                        if let Some(c) = call_from_value(v) {
                            calls.push(c);
                        }
                    }
                }
            } else if let Ok(v) = serde_json::from_str::<serde_json::Value>(candidate) {
                if tool_shaped(&v) {
                    if let Some(c) = call_from_value(&v) {
                        calls.push(c);
                    }
                }
            }
        }
    }
    (!calls.is_empty()).then_some(calls)
}

/// Byte length of the balanced JSON value starting at `s[0]` (`{` or `[`),
/// string-/escape-aware so brackets inside string values don't miscount.
/// `None` if `s` doesn't start with a bracket or never balances.
fn balanced_json_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let (open, close) = match bytes.first()? {
        b'{' => (b'{', b'}'),
        b'[' => (b'[', b']'),
        _ => return None,
    };
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

/// One `ToolCall` from a parsed JSON value. `name` required (else None → skip).
/// `arguments` (preferred) or `parameters` (Llama alias); default "{}"; an
/// already-string arguments value passes through.
fn call_from_value(v: &serde_json::Value) -> Option<ToolCall> {
    let name = v.get("name")?.as_str()?.to_string();
    let arguments = match v.get("arguments").or_else(|| v.get("parameters")) {
        None => "{}".to_string(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(other) => serde_json::to_string(other).ok()?,
    };
    Some(ToolCall {
        id: format!("call_{}", Uuid::new_v4().simple()),
        r#type: "function".to_string(),
        function: FunctionCall { name, arguments },
    })
}

/// Parse the Qwen3 `<function=NAME>…<parameter=K>V</parameter>…</function>` XML
/// tool-call dialect emitted inside a `<tool_call>` block by some Qwen3/MoE
/// templates (instead of the JSON Hermes form). Parameter values are kept as
/// strings (the model emits text); arguments is serialised to a JSON object.
fn call_from_xml_function(block: &str) -> Option<ToolCall> {
    let fstart = block.find("<function=")?;
    let after = &block[fstart + "<function=".len()..];
    let nend = after.find('>')?;
    let name = after[..nend].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut args = serde_json::Map::new();
    let mut rest = &after[nend + 1..];
    while let Some(ps) = rest.find("<parameter=") {
        let pa = &rest[ps + "<parameter=".len()..];
        let Some(ke) = pa.find('>') else { break };
        let key = pa[..ke].trim().to_string();
        let val_rest = &pa[ke + 1..];
        let Some(ve) = val_rest.find("</parameter>") else {
            break;
        };
        if !key.is_empty() {
            args.insert(
                key,
                serde_json::Value::String(val_rest[..ve].trim().to_string()),
            );
        }
        rest = &val_rest[ve + "</parameter>".len()..];
    }
    Some(ToolCall {
        id: format!("call_{}", Uuid::new_v4().simple()),
        r#type: "function".to_string(),
        function: FunctionCall {
            name,
            arguments: serde_json::to_string(&serde_json::Value::Object(args)).ok()?,
        },
    })
}

/// Shape test for a bare tool-call name with no arguments: `^[A-Za-z_][A-Za-z0-9_.-]*$`.
/// Prose disqualifies itself — it contains spaces or punctuation this pattern
/// excludes — so this is what separates GLM's zero-argument call shape
/// (`<tool_call>get_current_time\n</tool_call>`) from arbitrary text that
/// happens to land inside a `<tool_call>` block without `<arg_key>`.
fn is_bare_function_name(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
}

/// GLM-4.5+/GLM-5 `<tool_call>` dialect: the function name sits bare right
/// after the open tag, followed by `<arg_key>`/`<arg_value>` pairs.
///
/// ```text
/// <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>
/// ```
///
/// Neither of the other dialects matches this: [`call_from_xml_function`]
/// requires `<function=`, and the JSON arm requires the block to start with a
/// brace. Without this the block parses as nothing and the whole generation
/// ships as ordinary content — a tool call the model genuinely made, silently
/// dropped. Measured on a GLM-5 fleet: the model's own `chat_template.jinja`
/// contains `arg_key`/`arg_value` and neither `<function=` nor `<|python_tag|>`,
/// so tool calling could never work for that model.
///
/// Values follow the template's own encoding — `v | tojson if v is not string
/// else v` — so a value that parses as JSON is kept as that JSON type and
/// anything else stays a string. Parsing a bare `Paris` as JSON fails, which is
/// correct: it is a string.
///
/// A zero-argument call has no `<arg_key>` at all — just the bare name, e.g.
/// `<tool_call>get_current_time\n</tool_call>` — and is emitted with
/// `arguments: "{}"`. See [`is_bare_function_name`] for how that's told apart
/// from prose landing in a block with no `<arg_key>`.
fn call_from_glm_arg_kv(block: &str) -> Option<ToolCall> {
    // No `<arg_key>` at all is either a different dialect, or GLM's
    // zero-argument shape: `<tool_call>name\n</tool_call>`, a bare function
    // name and nothing else. Distinguish by shape rather than bailing
    // outright — arbitrary prose must still be rejected, but prose always
    // contains whitespace/punctuation a bare identifier doesn't, so the shape
    // test alone tells them apart without inventing a call from free text.
    let Some(first_key) = block.find("<arg_key>") else {
        let name = block.trim();
        return is_bare_function_name(name).then(|| ToolCall {
            id: format!("call_{}", Uuid::new_v4().simple()),
            r#type: "function".to_string(),
            function: FunctionCall {
                name: name.to_string(),
                arguments: "{}".to_string(),
            },
        });
    };
    let name = block[..first_key].trim();
    if name.is_empty() || name.contains('<') {
        return None;
    }
    let mut args = serde_json::Map::new();
    let mut rest = &block[first_key..];
    while let Some(ks) = rest.find("<arg_key>") {
        // A malformed pair means the block does not say what the model asked
        // for, so no call is emitted. These used to `break`, which fell through
        // to the unconditional `Some(..)` below and fired the call with the
        // arguments parsed so far — `send(to = "a@b.com")` with `body` silently
        // gone, reported as a clean `finish_reason: "tool_calls"`. Truncation
        // here is not rare: an `<arg_value>` containing the literal
        // `</tool_call>` ends the block early, which is routine when an agent
        // writes about the tool-call format itself.
        //
        // The loop only runs on a remaining `<arg_key>`, so trailing junk is
        // ignored unless it opens one — in which case a complete set of pairs
        // is dropped too. Without the request's tool schemas there is no way to
        // tell that apart from a truncation, and dropping fires nothing wrong
        // where the old behaviour fired something wrong.
        let ka = &rest[ks + "<arg_key>".len()..];
        let ke = ka.find("</arg_key>")?;
        let key = ka[..ke].trim().to_string();
        let after_key = &ka[ke + "</arg_key>".len()..];
        let vs = after_key.find("<arg_value>")?;
        let va = &after_key[vs + "<arg_value>".len()..];
        let ve = va.find("</arg_value>")?;
        let raw = va[..ve].trim();
        if !key.is_empty() {
            let value = serde_json::from_str::<serde_json::Value>(raw)
                .unwrap_or_else(|_| serde_json::Value::String(raw.to_string()));
            args.insert(key, value);
        }
        rest = &va[ve + "</arg_value>".len()..];
    }
    Some(ToolCall {
        id: format!("call_{}", Uuid::new_v4().simple()),
        r#type: "function".to_string(),
        function: FunctionCall {
            name: name.to_string(),
            arguments: serde_json::to_string(&serde_json::Value::Object(args)).ok()?,
        },
    })
}

/// `AppState`-free chat-prompt renderer for in-process callers. Parses the
/// chat template once in [`new`](Self::new); reuse across requests.
#[derive(Clone)]
pub struct ChatPromptRenderer {
    env: Option<Arc<minijinja::Environment<'static>>>,
    bos_token: String,
    eos_token: String,
}

impl ChatPromptRenderer {
    /// Compile the chat template once. An unparseable template is treated as
    /// absent so [`render`](Self::render) falls back to the legacy formatter.
    pub fn new(cfg: &ChatTemplateConfig) -> Self {
        let env = cfg
            .template
            .as_deref()
            .and_then(|src| match build_chat_env(src) {
                Ok(env) => {
                    report_chat_template_smoke(&env);
                    Some(Arc::new(env))
                }
                Err(e) => {
                    warn!(error = %e, "chat_template failed to parse; using legacy formatter");
                    None
                }
            });
        Self {
            env,
            bos_token: cfg.bos_token.clone().unwrap_or_default(),
            eos_token: cfg.eos_token.clone().unwrap_or_default(),
        }
    }

    /// Render `messages` with optional `tools`. `enable_thinking = true` — use
    /// [`render_with_opts`](Self::render_with_opts) to control the template's
    /// thinking branch.
    pub fn render_with_tools(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
    ) -> Result<String, PromptRenderError> {
        self.render_with_opts(messages, tools, true)
    }

    /// Render with an explicit `enable_thinking` for hybrid-reasoning
    /// templates (GLM/Qwen3 convention): the value lands in the template's
    /// `enable_thinking` variable, same as the server's `render_prompt` path.
    pub fn render_with_opts(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        enable_thinking: bool,
    ) -> Result<String, PromptRenderError> {
        self.render_with_effort(messages, tools, enable_thinking, None)
    }

    /// As [`render_with_opts`](Self::render_with_opts) but also setting the
    /// template's `reasoning_effort`.
    ///
    /// GLM-5's template resolves an undefined `reasoning_effort` to `'max'` and
    /// injects a `Reasoning Effort: Max` system line, so leaving it unset is not
    /// neutral — it is the most expensive setting, chosen by omission.
    pub fn render_with_effort(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<String, PromptRenderError> {
        render_or_fallback(
            self.env.as_deref(),
            messages,
            &self.bos_token,
            &self.eos_token,
            enable_thinking,
            EffortArgs {
                mapped: reasoning_effort,
                ..Default::default()
            },
            tools,
        )
    }

    /// Render `messages` with no tools. Falls back to
    /// [`render_prompt_legacy`] when no template is set or rendering fails;
    /// still errors if the template rejected the messages outright.
    pub fn render(&self, messages: &[ChatMessage]) -> Result<String, PromptRenderError> {
        self.render_with_tools(messages, None)
    }
}

/// One-shot chat-prompt render for standalone / embedded callers that hold a
/// [`ChatTemplateConfig`] directly (e.g. an embedded shard backend) and render
/// outside the router's `AppState`. Builds a [`ChatPromptRenderer`] per call;
/// callers that render repeatedly should construct one [`ChatPromptRenderer`]
/// and reuse it. Falls back to [`render_prompt_legacy`] on parse/render failure.
pub fn render_chat_prompt(
    cfg: &ChatTemplateConfig,
    messages: &[ChatMessage],
) -> Result<String, PromptRenderError> {
    ChatPromptRenderer::new(cfg).render(messages)
}

/// The engine-side structured turns from a chat request: tool fields travel
/// as the OpenAI wire JSON a downstream chat server (llama-server's jinja)
/// expects verbatim.
fn chat_turns(req: &ChatCompletionRequest) -> Vec<ChatTurn> {
    req.messages
        .iter()
        .map(|m| ChatTurn {
            role: m.role.clone(),
            content: m.content.clone(),
            tool_calls: m
                .tool_calls
                .as_ref()
                .and_then(|cs| serde_json::to_value(cs).ok()),
            tool_call_id: m.tool_call_id.clone(),
            name: m.name.clone(),
        })
        .collect()
}

/// The request's tool definitions as wire JSON for the engine.
fn chat_tools(req: &ChatCompletionRequest) -> Option<serde_json::Value> {
    req.tools
        .as_ref()
        .and_then(|ts| serde_json::to_value(ts).ok())
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(mut req): Json<ChatCompletionRequest>,
) -> axum::response::Response {
    let task_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    if let Err(e) = req
        .apply_legacy_functions()
        .and_then(|()| req.validate_tool_choice())
    {
        count_rejected("invalid_request");
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": e })),
        )
            .into_response();
    }
    if state.chat_env.as_deref().is_some_and(frames_by_recipient) {
        req.messages.inline_reasoning();
    }
    let enable_thinking = req.effective_enable_thinking();
    // effective_reasoning_effort() hardcodes GLM's high/max vocabulary and is
    // applied to every model this server serves, not just GLM-5. A template
    // with its own scale (Qwen3.8: xhigh/medium/low) rejects the mapped word;
    // render_or_fallback then retries with the caller's own word, so a
    // client's "low" reaches such a template unescalated — or, when the caller
    // sent nothing of their own, with the effort undefined (the template's
    // default). A caller word the template also rejects is a 400.
    let prompt = match render_prompt(
        &state,
        &req.messages,
        enable_thinking,
        EffortArgs {
            mapped: Some(req.effective_reasoning_effort()),
            raw: req.reasoning_effort.as_deref(),
            explicit_thinking: req.enable_thinking.is_some(),
            template_words: state.effort_words,
        },
        req.tools.as_deref(),
    ) {
        Ok(p) => p,
        // A tools request that cannot be templated must not return a 200: the
        // model would answer without ever seeing the tools, and the caller
        // cannot tell that from "the model chose not to call one".
        Err(e @ PromptRenderError::Rejected(_)) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response();
        }
        Err(e @ PromptRenderError::Failed(_)) => {
            tracing::error!(error = %e, "chat_template render failed for a request that needs it");
            // Stays a 5xx: a template that cannot render is a server-side fault
            // an operator needs to see, not the caller's mistake. But it is
            // raised before the engine is involved, so it must not latch
            // readiness — see `PreEngineFailure`.
            let mut resp = (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": e.to_string() })),
            )
                .into_response();
            resp.extensions_mut().insert(PreEngineFailure);
            return resp;
        }
    };
    // Degenerate input (no messages, or a render that collapses to nothing)
    // is a client error. Reject here with 400 rather than admitting an empty
    // prompt to the engine, which would generate nothing and return a 200
    // with empty content — indistinguishable from a real failure.
    if prompt.trim().is_empty() {
        count_rejected("empty_prompt");
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": "no prompt content: `messages` is empty or rendered to an empty prompt"
            })),
        )
            .into_response();
    }
    if prompt.len() > state.max_prompt_bytes {
        count_rejected("prompt_too_large");
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(serde_json::json!({
                "error": format!(
                    "prompt is {} bytes; max allowed is {} (max_prompt_bytes)",
                    prompt.len(),
                    state.max_prompt_bytes,
                )
            })),
        )
            .into_response();
    }
    // Same bound on the structured turns: tool-call results ride as
    // messages and never count toward prompt.len(), so a request could
    // pass the prompt check while shipping a megabyte of tool output.
    let messages_bytes: usize = req
        .messages
        .iter()
        .map(|m| {
            m.content.len()
                + m.tool_calls
                    .as_ref()
                    .map_or(0, |cs| serde_json::to_string(cs).map_or(0, |s| s.len()))
                + m.tool_call_id.as_ref().map_or(0, String::len)
                + m.name.as_ref().map_or(0, String::len)
        })
        .sum();
    if messages_bytes > state.max_prompt_bytes {
        count_rejected("prompt_too_large");
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(serde_json::json!({
                "error": format!(
                    "messages are {messages_bytes} bytes (content + tool fields); \
                     max allowed is {} (max_prompt_bytes)",
                    state.max_prompt_bytes,
                )
            })),
        )
            .into_response();
    }
    // `stop` matches the answer only, never the reasoning (see `StopMatcher`).
    // A one-shot engine (ov-genai, sparse-moe) gets the stops and checks them
    // itself, to end the generation early instead of running to `max_tokens`;
    // its check (`OneShotStop`) waits for the end of the reasoning by this
    // same rule, told by `reply_opens_in_reasoning` whether the prompt opened
    // it (it can't see a prompt it renders itself). The API's matcher still
    // makes the cut. sycl-llama's stops are always withheld, thinking on or
    // off: llama-server's stop words see reasoning and answer as one text and
    // would end it inside the reasoning, and its template (which may open the
    // reasoning even thinking off, as DeepSeek-R1-Distill's does) is not seen
    // here. llama-server sends that reasoning as `reasoning_content`, which
    // never reaches the text, so the matcher sees the answer only and still
    // ends the request early (llama.cpp streams to the API). A marker-dialect
    // model (Inkling) reasons even thinking off: its engine runs no stop
    // check of its own (the CLI's `engine_stop_check`).
    let opens_in_reasoning = reply_opens_in_reasoning(&state, &req, enable_thinking, &prompt);
    // Framed by recipient, the reply can reason again after its answer began.
    let every_block = state
        .marker_dialect
        .as_ref()
        .is_some_and(|d| matches!(d.ids, MarkerIds::Recipient { .. }));
    let mut sampling = req.sampling_params(&state.generation_defaults);
    let reply_stops = sampling.stop.clone();
    if state.engine_applies_template {
        sampling.stop.clear();
    }
    let task = GenerationTask {
        task_id: task_id.clone(),
        prompt,
        // Structured turns for engines that forward the conversation to a
        // downstream chat server applying its own template (sycl-llama:
        // llama-server renders the GGUF chat template). Other engines ignore
        // the field and keep consuming `prompt`.
        messages: chat_turns(&req),
        tools: chat_tools(&req),
        tool_choice: req.tool_choice.clone(),
        // Unset limit = one context window, an explicit one
        // at most the window when it is known; unset temperature/top_p
        // = the model's generation_config.json, else 1 (an unset
        // temperature with no source is marked in `sampling`).
        max_tokens: state
            .generation_defaults
            .max_tokens_for(req.requested_max_tokens()),
        temperature: req
            .temperature
            .unwrap_or(state.generation_defaults.temperature),
        logprobs: req.logprobs_count(),
        sampling,
        enable_thinking,
        trust_remote_code: false,
        // H.1b: hardcoded, never read from the request. The tenant is a KV-namespace boundary; a
        // client that could set it from request JSON could name another tenant's namespace and
        // resume off its prefix. The real value is assigned server-side from the admitted identity.
        tenant: String::new(),
        // Never client-settable, same class as `tenant`: a client that could
        // seed it from request JSON would inject arbitrary token-ids into the
        // model's context PAST the rendered prompt. Only the scheduler's
        // rescue path sets it, engine-side of this API.
        resume_token_ids: None,
        decision: None,
        // A non-streamed client gets the engine's exact final text.
        client_streams: req.stream,
        reply_opens_in_reasoning: opens_in_reasoning,
    };

    // Acquire a request slot before touching the engine. Contended streams
    // no longer block a tokio worker (#122: they park on a failed `try_lock`,
    // and submits go out via `spawn_blocking`), so this gate is not what
    // keeps the runtime alive — it bounds the two resources that are still
    // finite: the engine's own queue/slot depth, and the blocking pool the
    // submits land on. Backpressure is 503; clients should retry with
    // backoff.
    let permit = match state.permits.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            count_rejected("capacity");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "error": "engine at capacity; retry after current requests complete"
                })),
            )
                .into_response();
        }
    };

    // Past the gate = an admitted request. Bump the cumulative counter and
    // hold an in-flight guard for the request's lifetime (the guard's Drop
    // decrements the gauge on any exit path).
    state.stats.requests_total.fetch_add(1, Ordering::Relaxed);
    let inflight = InFlightGuard::new(state.stats.clone());

    if req.stream {
        let include_usage = req
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        let tool_choice = req.tool_choice.clone();
        let tools_present = req.tools.as_ref().is_some_and(|t| !t.is_empty());
        return stream_completion(
            state,
            req.model,
            task,
            StopMatcher::for_reply(&reply_stops, opens_in_reasoning)
                .every_reasoning_block(every_block),
            permit,
            inflight,
            include_usage,
            tool_choice,
            tools_present,
            req.legacy_functions,
        )
        .await
        .into_response();
    }

    // Non-streaming: collect full output. The engine stream runs on a
    // forwarder task, so a client that goes away drops this handler (and
    // interrupts a running step) even while a step blocks. The handler holds
    // the permit + in-flight guard itself: they are released when it returns
    // (or is dropped), not when the forwarder ends, so a stop match answers
    // without waiting for the step the forwarder may be in. The cost: after a
    // stop the engine may still hold that stopped task for up to one step
    // while the freed permit already admits the next request, so the engine
    // can briefly carry one step's worth of stopped tasks beyond the permit
    // count.
    let _slot = RequestSlot {
        _permit: permit,
        _inflight: inflight,
    };
    let mut chunks = match generate_in_window(&state, task.clone()).await {
        Ok(s) => spawn_engine_forwarder(
            task_id.clone(),
            state.runner.clone(),
            StreamWithPermit::without_slot(s),
        ),
        Err(err) => return engine_error_response(err),
    };
    let tools_present = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let mut marker = chat_marker(
        &state,
        enable_thinking,
        tools_active(&req.tool_choice, tools_present),
    );
    let mut buf = String::new();
    let mut completion_tokens: u32 = 0;
    let mut prompt_tokens: u32 = 0;
    // OpenAI `finish_reason`: `length` when the engine hit max_tokens, else
    // `stop`. Engines that don't distinguish leave it None → "stop".
    let mut finish_reason: &'static str = "stop";
    let mut logprobs_content: Vec<cascadia_types::TokenLogprobs> = Vec::new();
    let stops = reply_stops;
    let mut stop =
        StopMatcher::for_reply(&stops, opens_in_reasoning).every_reasoning_block(every_block);
    let mut early = None;
    while let Some(chunk) = chunks.recv().await {
        // A failed task carries `error` on its final chunk. Without this
        // branch the empty text below would build a normal 200 with empty
        // content — indistinguishable from "the model said nothing". Fail
        // loud with a 5xx instead (e.g. a sharded chain poisoned by a
        // handshake/manifest mismatch).
        if let Some(reason) = &chunk.error {
            warn!(task = %task_id, reason = %reason, "engine failed task; returning 503");
            chunks.close(None).await;
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": reason })),
            )
                .into_response();
        }
        // Count every chunk, but replace the running sum when the final
        // carries authoritative usage (including hidden thinking/tools).
        let text = match marker.as_mut() {
            Some(f) => {
                let mut t = f.feed(&chunk);
                if chunk.is_final {
                    t.push_str(&f.finish());
                }
                t
            }
            None => chunk.text.clone(),
        };
        buf.push_str(&stop.push(&text));
        chunk.accumulate_tokens(&mut completion_tokens);
        if let Some(lp) = &chunk.logprobs {
            logprobs_content.push(lp.clone());
        }
        // The latest count any chunk carries: token-streaming engines report
        // it on their first chunk too, so it is known before an early stop.
        if let Some(n) = chunk.prompt_tokens {
            prompt_tokens = n;
        }
        if chunk.is_final {
            if let Some(fr) = chunk.finish_reason {
                finish_reason = fr.as_openai_str();
            }
        }
        // Early stop: end at the match. Finishing the stream with `stop`
        // cancels the engine task; usage counts the tokens received so far.
        if stop.stopped() {
            finish_reason = "stop";
            early = Some(cascadia_types::FinishReason::Stop);
            break;
        }
    }
    // Ended without a final chunk (cancelled): what the marker filter holds
    // goes out too (a second `finish` after a final one adds nothing).
    if early.is_none() {
        if let Some(f) = marker.as_mut() {
            buf.push_str(&stop.push(&f.finish()));
        }
    }
    chunks.close(early).await;
    buf.push_str(&stop.finish());
    state
        .stats
        .tokens_total
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);

    // Final guard on `stop`: the matcher above already ended the generation
    // at the earliest match; trimming the assembled text again keeps the
    // OpenAI output contract whatever reached `buf`. Only the answer is
    // searched, as the matcher does.
    let cut = if stops.is_empty() {
        None
    } else if every_block {
        // Every reasoning block is exempt: the matcher's own rule, rerun.
        let mut m = StopMatcher::for_reply(&stops, opens_in_reasoning).every_reasoning_block(true);
        let kept = m.push(&buf);
        m.stopped().then_some(kept.len())
    } else {
        reply_answer_start(&buf, opens_in_reasoning).and_then(|from| {
            stops
                .iter()
                .filter(|s| !s.is_empty())
                .filter_map(|s| buf[from..].find(s.as_str()))
                .min()
                .map(|cut| from + cut)
        })
    };
    if let Some(cut) = cut {
        buf.truncate(cut);
        finish_reason = "stop";
    }

    let (mut message, choice_finish) = build_choice(
        buf,
        &req.tool_choice,
        tools_present,
        enable_thinking,
        marker.as_mut().and_then(MarkerFilter::take_calls),
    );
    // A parsed tool call overrides `stop`. A generation cut at its limit
    // keeps `length` and still carries the calls that came out whole, as
    // OpenAI sends what was generated with `length`.
    if choice_finish == "tool_calls" {
        if req.legacy_functions {
            message = message.into_legacy();
        }
        if finish_reason != "length" {
            finish_reason = if req.legacy_functions {
                "function_call"
            } else {
                "tool_calls"
            };
        }
    }
    Json(ChatCompletionResponse {
        id: task_id,
        object: "chat.completion",
        created: now_unix(),
        model: req.model,
        choices: vec![ChatChoice {
            index: 0,
            message,
            finish_reason,
            logprobs: if logprobs_content.is_empty() {
                None
            } else {
                Some(ChatLogprobs {
                    content: logprobs_content,
                })
            },
        }],
        usage: Usage {
            // From the engine's final chunk; 0 when the engine can't tell
            // (e.g. an engine that reports no prompt-token count).
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    })
    .into_response()
}

/// OpenAI-compatible legacy `/v1/completions`. A raw-`prompt` sibling of
/// `/v1/chat/completions` — no chat-template render, returns `text` instead
/// of a `message`. Reuses the same sampling/finish_reason/usage path.
async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> axum::response::Response {
    // Multi-prompt batching needs cross-task batching infra the engines don't
    // have yet (one task per step). Reject the array form with a clean 400.
    let prompt = match &req.prompt {
        PromptSpec::Single(s) => s.clone(),
        PromptSpec::Multiple(_) => {
            count_rejected("multi_prompt");
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": "multi-prompt batching not yet supported; submit one prompt per request"
                })),
            )
                .into_response();
        }
    };
    let task_id = format!("cmpl-{}", Uuid::new_v4().simple());
    if prompt.trim().is_empty() {
        count_rejected("empty_prompt");
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "no prompt content: `prompt` is empty" })),
        )
            .into_response();
    }
    if prompt.len() > state.max_prompt_bytes {
        count_rejected("prompt_too_large");
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(serde_json::json!({
                "error": format!(
                    "prompt is {} bytes; max allowed is {} (max_prompt_bytes)",
                    prompt.len(),
                    state.max_prompt_bytes,
                )
            })),
        )
            .into_response();
    }
    let task = GenerationTask {
        task_id: task_id.clone(),
        // Raw prompt — the legacy endpoint does NOT apply a chat template.
        prompt: prompt.clone(),
        // Prompt-only: no structured turns on the /v1/completions path.
        messages: Vec::new(),
        tools: None,
        tool_choice: None,
        // Same defaults and window clamp as chat.
        max_tokens: state.generation_defaults.max_tokens_for(req.max_tokens),
        temperature: req
            .temperature
            .unwrap_or(state.generation_defaults.temperature),
        logprobs: req.logprobs_count(),
        sampling: req.sampling_params(&state.generation_defaults),
        enable_thinking: false,
        trust_remote_code: false,
        // H.1b: hardcoded server-side; see the note on the chat endpoint's task above.
        tenant: String::new(),
        // Never client-settable; see the chat endpoint's note.
        resume_token_ids: None,
        decision: None,
        // A non-streamed client gets the engine's exact final text.
        client_streams: req.stream,
        // A raw prompt is never read as opening reasoning (the API's matcher
        // here is `StopMatcher::new`).
        reply_opens_in_reasoning: false,
    };

    let permit = match state.permits.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            count_rejected("capacity");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "error": "engine at capacity; retry after current requests complete"
                })),
            )
                .into_response();
        }
    };
    state.stats.requests_total.fetch_add(1, Ordering::Relaxed);
    let inflight = InFlightGuard::new(state.stats.clone());

    if req.stream {
        let include_usage = req
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        let echo_prefix = if req.echo { Some(prompt) } else { None };
        return stream_text_completion(
            state,
            req.model,
            task,
            echo_prefix,
            permit,
            inflight,
            include_usage,
        )
        .await
        .into_response();
    }

    // On a forwarder task, the slot held here, as the chat path (see there).
    let _slot = RequestSlot {
        _permit: permit,
        _inflight: inflight,
    };
    let mut chunks = match generate_in_window(&state, task).await {
        Ok(s) => spawn_engine_forwarder(
            task_id.clone(),
            state.runner.clone(),
            StreamWithPermit::without_slot(s),
        ),
        Err(err) => return engine_error_response(err),
    };
    let mut marker = state.marker_dialect.clone().map(MarkerFilter::new);
    let mut buf = String::new();
    let mut completion_tokens: u32 = 0;
    let mut prompt_tokens: u32 = 0;
    let mut finish_reason: &'static str = "stop";
    let mut logprobs_content: Vec<cascadia_types::TokenLogprobs> = Vec::new();
    let stops = req.sampling_params(&state.generation_defaults).stop;
    let mut stop = StopMatcher::new(&stops);
    let mut early = None;
    while let Some(chunk) = chunks.recv().await {
        if let Some(reason) = &chunk.error {
            warn!(task = %task_id, reason = %reason, "engine failed task; returning 503");
            chunks.close(None).await;
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": reason })),
            )
                .into_response();
        }
        let text = match marker.as_mut() {
            Some(f) => {
                let mut t = f.feed(&chunk);
                if chunk.is_final {
                    t.push_str(&f.finish());
                }
                t
            }
            None => chunk.text.clone(),
        };
        buf.push_str(&stop.push(&text));
        chunk.accumulate_tokens(&mut completion_tokens);
        if let Some(lp) = &chunk.logprobs {
            logprobs_content.push(lp.clone());
        }
        // The latest count any chunk carries: token-streaming engines report
        // it on their first chunk too, so it is known before an early stop.
        if let Some(n) = chunk.prompt_tokens {
            prompt_tokens = n;
        }
        if chunk.is_final {
            if let Some(fr) = chunk.finish_reason {
                finish_reason = fr.as_openai_str();
            }
        }
        // Early stop: end at the match. Finishing the stream with `stop`
        // cancels the engine task; usage counts the tokens received so far.
        if stop.stopped() {
            finish_reason = "stop";
            early = Some(cascadia_types::FinishReason::Stop);
            break;
        }
    }
    // Ended without a final chunk (cancelled): what the marker filter holds
    // goes out too (a second `finish` after a final one adds nothing).
    if early.is_none() {
        if let Some(f) = marker.as_mut() {
            buf.push_str(&stop.push(&f.finish()));
        }
    }
    chunks.close(early).await;
    buf.push_str(&stop.finish());
    state
        .stats
        .tokens_total
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);

    // Stop-sequence final guard (same as the chat path).
    if !stops.is_empty() {
        if let Some(cut) = stops
            .iter()
            .filter(|s| !s.is_empty())
            .filter_map(|s| buf.find(s.as_str()))
            .min()
        {
            buf.truncate(cut);
            finish_reason = "stop";
        }
    }

    // `echo`: prepend the (raw) prompt to the returned text.
    let text = if req.echo {
        format!("{prompt}{buf}")
    } else {
        buf
    };

    Json(CompletionResponse {
        id: task_id,
        object: "text_completion",
        created: now_unix(),
        model: req.model,
        choices: vec![CompletionChoice {
            text,
            index: 0,
            finish_reason,
            logprobs: if logprobs_content.is_empty() {
                None
            } else {
                Some(ChatLogprobs {
                    content: logprobs_content,
                })
            },
        }],
        usage: Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens: prompt_tokens + completion_tokens,
        },
    })
    .into_response()
}

/// SSE variant of `/v1/completions`: emits `text_completion` chunks with
/// `choices[].text` deltas. `echo_prefix`, when set, is prepended to the very
/// first content frame.
async fn stream_text_completion(
    state: AppState,
    model: String,
    task: GenerationTask,
    echo_prefix: Option<String>,
    permit: tokio::sync::OwnedSemaphorePermit,
    inflight: InFlightGuard,
    include_usage: bool,
) -> axum::response::Response {
    let task_id = task.task_id.clone();
    let stop = task.sampling.stop.clone();
    let chunk_stream = match generate_in_window(&state, task).await {
        Ok(s) => s,
        Err(err) => {
            warn!(error = %err, "completions-stream: generate failed");
            return engine_error_response(err);
        }
    };
    let text_stream = TextStream {
        chunks: Some(spawn_engine_forwarder(
            task_id.clone(),
            state.runner.clone(),
            StreamWithPermit::with_slot(chunk_stream, permit, inflight),
        )),
        keepalive: KeepAlive::new(state.sse_keepalive),
        kind: TextStreamKind::Completion { echo: echo_prefix },
        // The raw-prompt endpoint streams the engine's text as is.
        marker: None,
        stop: StopMatcher::new(&stop),
        stats: state.stats.clone(),
        completion: std::sync::atomic::AtomicU32::new(0),
        held_tokens: 0,
        prompt_tokens: 0,
        finished: false,
        phase: ToolStreamPhase::Streaming,
        task_id,
        model,
        include_usage,
    };
    sse_response(stream::unfold(text_stream, |mut s| async move {
        let frame = s.next_frame().await?;
        s.keepalive.sent();
        Some((frame, s))
    }))
}

// Streaming carries the usage handles (inflight/include_usage) and the tool
// gate (tool_choice/tools_present) alongside the task plumbing.
#[allow(clippy::too_many_arguments)]
async fn stream_completion(
    state: AppState,
    model: String,
    task: GenerationTask,
    // The reply's stops: the task's own may be withheld from the engine.
    stop: StopMatcher,
    permit: tokio::sync::OwnedSemaphorePermit,
    inflight: InFlightGuard,
    include_usage: bool,
    tool_choice: Option<serde_json::Value>,
    tools_present: bool,
    legacy_functions: bool,
) -> axum::response::Response {
    let task_id = task.task_id.clone();
    // Captured before `task` moves into `generate` below — arms the tool-call
    // scan the same way the non-streaming path does (see `tool_call_scan_text`).
    let enable_thinking = task.enable_thinking;

    let chunk_stream = match generate_in_window(&state, task).await {
        Ok(s) => s,
        Err(err) => {
            warn!(error = %err, "ov-stream: generate failed");
            return engine_error_response(err);
        }
    };
    // Move the permit + in-flight guard into the engine stream, which its
    // forwarder task owns: they are released when the forwarder ends (the
    // stream finished, or the body dropped its receiver on a client
    // disconnect or a stop match).
    let chunks = Some(spawn_engine_forwarder(
        task_id.clone(),
        state.runner.clone(),
        StreamWithPermit::with_slot(chunk_stream, permit, inflight),
    ));
    // Tools present and not disabled: content streams as the splitter
    // releases it; whether the reply is a tool call is decided at the final
    // chunk, on the same text and parse as the non-streaming path.
    if tools_active(&tool_choice, tools_present) {
        let tool_stream = ToolStream {
            chunks,
            keepalive: KeepAlive::new(state.sse_keepalive),
            marker: chat_marker(&state, enable_thinking, true),
            stop,
            splitter: ToolStreamSplitter::new(enable_thinking),
            stats: state.stats.clone(),
            completion: std::sync::atomic::AtomicU32::new(0),
            held_tokens: 0,
            prompt_tokens: 0,
            finished: false,
            phase: ToolStreamPhase::Streaming,
            task_id,
            model,
            include_usage,
            legacy_functions,
        };
        return sse_response(stream::unfold(tool_stream, |mut s| async move {
            let frame = s.next_frame().await?;
            s.keepalive.sent();
            Some((frame, s))
        }));
    }
    // Each chunk becomes a raw SSE frame `data: <json>\n\n`, sent as its
    // own body chunk via `Body::from_stream`.
    //
    // Why raw bytes instead of `axum::response::sse::Sse`:
    // `Sse::new(stream).keep_alive(KeepAlive::default())` wraps the
    // stream in a KeepAlive forwarder that, per measurement at the
    // raw-socket level, accumulates ~16 events (~3500 B) before the
    // body framer flushes — so an audience watching the chat sees
    // mega-bursts every ~1 s instead of one token at the engine's
    // ~12 tok/s natural cadence. Going straight to `Body::from_stream`
    // makes each chunk its own HTTP/1.1 chunked-encoding frame, which
    // Hyper writes immediately (combined with TCP_NODELAY set on the
    // accepted connection in cascadia-cli's serve loop, this lands the
    // per-token chunk on the wire as a separate ~220 B packet). Our own
    // keep-alive ([`KeepAlive`]) times out the engine `next()` instead.
    //
    // Each frame is followed by a `yield_now`: cascadia_runner's
    // ChunkStream::poll_next calls engine.step() inside a
    // parking_lot::Mutex, which blocks the tokio worker for ~80 ms per
    // chunk without yielding. Without an explicit yield, tokio's
    // cooperative scheduling lets this task hog its worker for ~1 s at a
    // time, and the per-chunk body writes accumulate in Hyper's buffer and
    // flush as one ~3500 B burst — visible in the demo as 16 tokens at once
    // every ~1 s. Yielding lets the body sink run between chunks so each
    // frame goes to TCP individually.
    let text_stream = TextStream {
        chunks,
        keepalive: KeepAlive::new(state.sse_keepalive),
        kind: TextStreamKind::Chat,
        marker: chat_marker(&state, enable_thinking, false),
        stop,
        stats: state.stats.clone(),
        completion: std::sync::atomic::AtomicU32::new(0),
        held_tokens: 0,
        prompt_tokens: 0,
        finished: false,
        phase: ToolStreamPhase::Streaming,
        task_id,
        model,
        include_usage,
    };
    sse_response(stream::unfold(text_stream, |mut s| async move {
        let frame = s.next_frame().await?;
        s.keepalive.sent();
        Some((frame, s))
    }))
}

/// A request's concurrency permit and its `requests_in_flight` entry, both
/// released on drop.
struct RequestSlot {
    _permit: tokio::sync::OwnedSemaphorePermit,
    /// Decrements `requests_in_flight` when dropped.
    _inflight: InFlightGuard,
}

/// Wraps a [`cascadia_runner::ChunkStream`], optionally with the request's
/// [`RequestSlot`], released when the stream is dropped. A streamed request
/// moves its slot in here, so the forwarder that owns the stream frees it
/// when it ends (the stream finished, or the SSE body went away). A
/// non-streaming handler keeps its slot itself, so the slot is free when the
/// handler returns, without waiting for a forwarder still blocked in a step.
/// So after a non-streaming stop the engine can hold up to one step's worth of
/// stopped tasks beyond the permit count, until their forwarders' steps return.
struct StreamWithPermit {
    inner: WindowGuard<cascadia_runner::ChunkStream>,
    _slot: Option<RequestSlot>,
}

impl StreamWithPermit {
    /// A streamed request's stream: it owns the slot.
    fn with_slot(
        inner: WindowGuard<cascadia_runner::ChunkStream>,
        permit: tokio::sync::OwnedSemaphorePermit,
        inflight: InFlightGuard,
    ) -> Self {
        Self {
            inner,
            _slot: Some(RequestSlot {
                _permit: permit,
                _inflight: inflight,
            }),
        }
    }

    /// A non-streaming request's stream: the handler holds the slot.
    fn without_slot(inner: WindowGuard<cascadia_runner::ChunkStream>) -> Self {
        Self { inner, _slot: None }
    }

    /// Ends the engine stream with `reason` (see [`FinishEarly`]), then
    /// releases the slot, if it holds one.
    fn finish_early(mut self, reason: cascadia_types::FinishReason) {
        self.inner.finish_early(reason);
    }
}

impl Stream for StreamWithPermit {
    type Item = cascadia_types::Chunk;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        std::pin::Pin::new(&mut self.inner).poll_next(cx)
    }
}

/// Ends a generation at the model's context window. Several engines do not
/// stop there themselves, so a prompt of P tokens plus an answer of up to one
/// window would run past it. When a token chunk makes the prompt plus the
/// answer so far reach `window`, that chunk becomes the final one
/// (`finish_reason: length`) and the engine stream is finished early with
/// `length`, which cancels the task. The prompt count is the latest one any chunk carried
/// (token-streaming engines report it on their first chunk), 0 when none
/// did. Errors, progress markers and the engine's own final chunk pass
/// through unchanged; with no known window, or a prompt that alone reaches
/// it (the engine accepted it, so the window read is not its real limit),
/// every chunk does.
struct WindowGuard<S> {
    /// `None` once the engine stream has been finished early.
    inner: Option<S>,
    window: Option<u32>,
    prompt: Option<u32>,
    /// Answer tokens so far, counted as [`Chunk::accumulate_tokens`] does.
    completion: u32,
}

fn guard_window<S>(inner: S, window: Option<u32>) -> WindowGuard<S> {
    WindowGuard {
        inner: Some(inner),
        window,
        prompt: None,
        completion: 0,
    }
}

impl<S> Stream for WindowGuard<S>
where
    S: Stream<Item = cascadia_types::Chunk> + Unpin + FinishEarly,
{
    type Item = cascadia_types::Chunk;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use std::task::Poll;
        let this = &mut *self;
        let Some(inner) = this.inner.as_mut() else {
            return Poll::Ready(None);
        };
        let Some(mut chunk) = std::task::ready!(std::pin::Pin::new(inner).poll_next(cx)) else {
            return Poll::Ready(None);
        };
        let Some(window) = this.window else {
            return Poll::Ready(Some(chunk));
        };
        if let Some(n) = chunk.prompt_tokens {
            this.prompt = Some(n);
        }
        if chunk.error.is_some() || chunk.is_final || chunk.is_progress() {
            return Poll::Ready(Some(chunk));
        }
        chunk.accumulate_tokens(&mut this.completion);
        let prompt = this.prompt.unwrap_or(0);
        // A prompt that alone reaches the window was taken and pre-filled by
        // the engine, so the window read is not its real limit: the engine
        // bounds this answer itself.
        if prompt < window && prompt.saturating_add(this.completion) >= window {
            chunk.is_final = true;
            chunk.finish_reason = Some(cascadia_types::FinishReason::Length);
            chunk.prompt_tokens = this.prompt;
            // The consumers add this chunk's own count to theirs.
            chunk.completion_tokens = None;
            this.finish_early(cascadia_types::FinishReason::Length);
        }
        Poll::Ready(Some(chunk))
    }
}

/// An engine stream the API can end itself once it has the whole answer: a
/// context-window cut (`length`) or a stop match (`stop`). Unlike a plain
/// drop, which is a client going away, this books the outcome like an
/// engine final with `reason`; it still cancels the engine task and frees
/// everything a drop frees.
trait FinishEarly {
    fn finish_early(self, reason: cascadia_types::FinishReason);
}

impl FinishEarly for cascadia_runner::ChunkStream {
    fn finish_early(self, reason: cascadia_types::FinishReason) {
        cascadia_runner::ChunkStream::finish_early(self, reason);
    }
}

impl<S: FinishEarly> WindowGuard<S> {
    /// Ends the engine stream with `reason` (see [`FinishEarly`]); nothing
    /// once it has ended.
    fn finish_early(&mut self, reason: cascadia_types::FinishReason) {
        if let Some(inner) = self.inner.take() {
            inner.finish_early(reason);
        }
    }
}

/// Starts `task` with its stream ended at the model's context window (see
/// [`WindowGuard`]). Every generation path goes through here.
async fn generate_in_window(
    state: &AppState,
    task: GenerationTask,
) -> Result<WindowGuard<cascadia_runner::ChunkStream>, cascadia_engine::EngineError> {
    let window = state.generation_defaults.context_window;
    let stream = state.runner.generate_async(task).await?;
    Ok(guard_window(stream, window))
}

/// Finds `stop` sequences in generated text as it arrives, so the
/// API can end a generation at the match instead of trimming a whole window
/// of output afterwards. Pushed text comes back once it can no longer be the
/// start of a stop sequence: only a tail that is a prefix of some stop is
/// held, so without a match nothing is delayed.
///
/// The cut is at the first stop to complete; of several completing on the
/// same byte, the one that starts earliest. Stop strings are client input of
/// any length, so the work is linear: each stop is a KMP automaton fed byte
/// by byte (O(stops) per byte, amortized), and the held tail is an offset
/// into a buffer compacted as it is released, never rescanned.
///
/// A chat reply ([`Self::for_reply`]) matches stops in its answer only, never
/// in the model's reasoning: text of a reply that opens in reasoning (the
/// rendered prompt ends inside `<think>`, or the reply starts with `<think>`,
/// which [`MarkerFilter`] also writes for a marker dialect's thinking block)
/// passes through untouched, unheld and unmatched, up to and including the
/// first `</think>`; matching starts right after it. A reply that never closes
/// its reasoning ignores its stop strings: `max_tokens` (or the model's own
/// end) ends it. Only the leading reasoning block is exempt; a later
/// `<think>` is answer text, unless [`Self::every_reasoning_block`]. A reply with no reasoning is matched from its
/// first byte as before; only a start that is still a prefix of `<think>`
/// waits for the next text to decide. Raw-prompt completions
/// ([`Self::new`]) have no reasoning and match everything.
#[derive(Debug, Default)]
struct StopMatcher {
    stops: Vec<StopAutomaton>,
    /// `buf[start..]` is the text not yet released.
    buf: String,
    start: usize,
    stopped: bool,
    phase: ReplyPhase,
    /// [`ReplyPhase::Start`]: the reply so far, a proper prefix of `<think>`.
    /// [`ReplyPhase::Reasoning`]: the last reasoning bytes (already released),
    /// kept to find a `</think>` split across pushes.
    lead: String,
    /// Every `<think>…</think>` block is exempt, not only the leading one:
    /// for a [`MarkerFilter`] that writes every real `<think>` whole, in one
    /// push, and escapes the model's own (framed by recipient).
    every_block: bool,
}

/// Where a reply's text is relative to its reasoning (see [`StopMatcher`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum ReplyPhase {
    /// Stops are matched: no reasoning, or it has closed.
    #[default]
    Answer,
    /// Nothing decided yet: the reply so far may still become `<think>`.
    Start,
    /// Inside the leading reasoning: passed through until `</think>`.
    Reasoning,
}

/// Opening delimiter of the reasoning block (see [`THINK_CLOSE`]).
const THINK_OPEN: &str = "<think>";

/// The rendered prompt leaves the model inside a reasoning block (templates
/// that end the generation prompt with `<think>`), so the reply starts in
/// reasoning without writing `<think>` itself.
fn prompt_opens_reasoning(prompt: &str) -> bool {
    prompt.trim_end().ends_with(THINK_OPEN)
}

/// Whether a chat reply starts inside reasoning because its prompt opened it.
/// The prompt the engine gets is `prompt`, except where the engine renders the
/// template itself: for ov-genai's thinking-on render (same template, effort
/// left undefined as ov-genai leaves it, no tools) the ending is rendered here
/// to be looked at; llama-server's render is not seen, and its reasoning never
/// reaches the text (it streams it as `reasoning_content`). A prompt the
/// legacy formatter made (no chat template, or this request's render fell
/// back) is the user's own text: a `<think>` it ends with opens nothing.
fn reply_opens_in_reasoning(
    state: &AppState,
    req: &ChatCompletionRequest,
    enable_thinking: bool,
    prompt: &str,
) -> bool {
    if state.engine_applies_template {
        return false;
    }
    if state.defer_template_on_thinking && enable_thinking {
        return state.chat_env.as_deref().is_some_and(|env| {
            render_with_chat_env(
                env,
                &req.messages,
                &state.bos_token,
                &state.eos_token,
                true,
                None,
                None,
            )
            .is_ok_and(|p| prompt_opens_reasoning(&p))
        });
    }
    prompt_opens_reasoning(prompt)
        && state.chat_env.is_some()
        && prompt != render_prompt_legacy(&req.messages)
}

/// Byte offset where the answer of a whole `reply` starts, by the rule
/// [`StopMatcher::for_reply`] applies while streaming; `None` when the reply
/// opened reasoning and never closed it (it has no answer to match).
fn reply_answer_start(reply: &str, opens_in_reasoning: bool) -> Option<usize> {
    if opens_in_reasoning || reply.starts_with(THINK_OPEN) {
        reply.find(THINK_CLOSE).map(|i| i + THINK_CLOSE.len())
    } else {
        Some(0)
    }
}

/// One stop string as a Knuth-Morris-Pratt automaton over its bytes.
#[derive(Debug)]
struct StopAutomaton {
    pattern: Vec<u8>,
    /// `fail[i]`: length of the longest proper prefix of `pattern[..=i]`
    /// that is also its suffix.
    fail: Vec<usize>,
    /// Bytes of `pattern` matched by the end of the text seen so far.
    matched: usize,
}

impl StopAutomaton {
    fn new(stop: &str) -> Self {
        let pattern = stop.as_bytes().to_vec();
        let mut fail = vec![0; pattern.len()];
        let mut k = 0;
        for i in 1..pattern.len() {
            while k > 0 && pattern[i] != pattern[k] {
                k = fail[k - 1];
            }
            if pattern[i] == pattern[k] {
                k += 1;
            }
            fail[i] = k;
        }
        Self {
            pattern,
            fail,
            matched: 0,
        }
    }

    /// Advances by one byte; true when the whole pattern has just matched.
    fn step(&mut self, b: u8) -> bool {
        while self.matched > 0 && self.pattern[self.matched] != b {
            self.matched = self.fail[self.matched - 1];
        }
        if self.pattern[self.matched] == b {
            self.matched += 1;
        }
        if self.matched == self.pattern.len() {
            self.matched = self.fail[self.matched - 1];
            return true;
        }
        false
    }
}

impl StopMatcher {
    /// Empty stop strings match nothing and are dropped.
    fn new(stops: &[String]) -> Self {
        Self {
            stops: stops
                .iter()
                .filter(|s| !s.is_empty())
                .map(|s| StopAutomaton::new(s))
                .collect(),
            ..Self::default()
        }
    }

    /// For a chat reply: stops match only its answer (see the type docs).
    /// `opens_in_reasoning`: the rendered prompt already opened the reasoning
    /// ([`prompt_opens_reasoning`]).
    fn for_reply(stops: &[String], opens_in_reasoning: bool) -> Self {
        Self {
            phase: if opens_in_reasoning {
                ReplyPhase::Reasoning
            } else {
                ReplyPhase::Start
            },
            ..Self::new(stops)
        }
    }

    fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    /// A stop sequence matched: the text before it has been released and
    /// every later push returns nothing.
    fn stopped(&self) -> bool {
        self.stopped
    }

    /// Adds `text`; returns what can be released now. On a match that is the
    /// text up to the match, and [`stopped`](Self::stopped) turns true.
    fn push(&mut self, text: &str) -> String {
        if self.stopped {
            return String::new();
        }
        if self.stops.is_empty() {
            return text.to_owned();
        }
        match self.phase {
            ReplyPhase::Answer => self.push_answer_blocks(text),
            ReplyPhase::Start => {
                self.lead.push_str(text);
                if self.lead.starts_with(THINK_OPEN) {
                    self.phase = ReplyPhase::Reasoning;
                    let lead = std::mem::take(&mut self.lead);
                    self.push_reasoning(&lead)
                } else if THINK_OPEN.starts_with(self.lead.as_str()) {
                    String::new()
                } else {
                    self.phase = ReplyPhase::Answer;
                    let lead = std::mem::take(&mut self.lead);
                    self.push_answer_blocks(&lead)
                }
            }
            ReplyPhase::Reasoning => self.push_reasoning(text),
        }
    }

    /// See [`StopMatcher::every_block`].
    fn every_reasoning_block(mut self, on: bool) -> Self {
        self.every_block = on;
        self
    }

    /// Answer text; with [`Self::every_reasoning_block`], a `<think>` in it
    /// opens another block that is not matched.
    fn push_answer_blocks(&mut self, text: &str) -> String {
        let Some(i) = text.find(THINK_OPEN).filter(|_| self.every_block) else {
            return self.push_answer(text);
        };
        let mut out = self.push_answer(&text[..i]);
        if self.stopped {
            return out;
        }
        // A stop does not span a reasoning block: what is held goes out.
        out.push_str(&self.buf[self.start..]);
        self.buf.clear();
        self.start = 0;
        for stop in &mut self.stops {
            stop.matched = 0;
        }
        self.phase = ReplyPhase::Reasoning;
        out.push_str(&self.push_reasoning(&text[i..]));
        out
    }

    /// Reasoning text: released as is, never matched. At the first
    /// `</think>` (also one split across pushes) the rest is the answer.
    fn push_reasoning(&mut self, text: &str) -> String {
        // `lead` holds fewer bytes than `</think>`, so a close found in it
        // ends inside `text`.
        let seen = self.lead.len();
        self.lead.push_str(text);
        if let Some(i) = self.lead.find(THINK_CLOSE) {
            let end = i + THINK_CLOSE.len();
            let mut out = self.lead[seen..end].to_owned();
            let answer = self.lead[end..].to_owned();
            self.lead = String::new();
            self.phase = ReplyPhase::Answer;
            out.push_str(&self.push_answer_blocks(&answer));
            return out;
        }
        let mut keep = self.lead.len().saturating_sub(THINK_CLOSE.len() - 1);
        while !self.lead.is_char_boundary(keep) {
            keep -= 1;
        }
        self.lead.drain(..keep);
        text.to_owned()
    }

    /// Answer text: matched against the stops, a possible stop start held.
    fn push_answer(&mut self, text: &str) -> String {
        let base = self.buf.len();
        self.buf.push_str(text);
        for (j, &b) in text.as_bytes().iter().enumerate() {
            let end = base + j + 1;
            let mut cut: Option<usize> = None;
            for stop in &mut self.stops {
                if stop.step(b) {
                    let at = end - stop.pattern.len();
                    cut = Some(cut.map_or(at, |c| c.min(at)));
                }
            }
            if let Some(cut) = cut {
                // `cut` starts a stop string, so it is a char boundary.
                self.stopped = true;
                let out = self.buf[self.start..cut].to_owned();
                self.buf = String::new();
                self.start = 0;
                return out;
            }
        }
        // Hold the longest partial match: the bytes that may begin a stop.
        // They equal a stop's prefix, so they start on a char boundary.
        let hold = self.stops.iter().map(|s| s.matched).max().unwrap_or(0);
        let mut keep = self.buf.len() - hold;
        while !self.buf.is_char_boundary(keep) {
            keep -= 1;
        }
        let keep = keep.max(self.start);
        let out = self.buf[self.start..keep].to_owned();
        self.start = keep;
        // Compact once the released prefix outgrows the held tail, so each
        // byte is moved O(1) times overall.
        if self.start > self.buf.len() - self.start {
            self.buf.drain(..self.start);
            self.start = 0;
        }
        out
    }

    /// Releases whatever is held (the generation ended without a match). A
    /// reply that ended on a prefix of `<think>` is answer text: it is matched
    /// first, so a stop in it still cuts.
    fn finish(&mut self) -> String {
        let mut out = String::new();
        if self.phase == ReplyPhase::Start {
            self.phase = ReplyPhase::Answer;
            let lead = std::mem::take(&mut self.lead);
            out = self.push(&lead);
        }
        self.lead = String::new();
        out.push_str(&self.buf[self.start..]);
        self.buf = String::new();
        self.start = 0;
        out
    }
}

/// What a stream got while waiting on the engine. Matched as soon as it is
/// returned, once per chunk, so the chunk stays inline: boxing it would add an
/// allocation per token to keep a short-lived value small.
#[allow(clippy::large_enum_variant)]
enum StreamNext {
    Chunk(Option<cascadia_types::Chunk>),
    /// Nothing was sent for the keep-alive interval: send the comment.
    Idle,
}

/// Idle timer of an SSE stream (see [`SSE_KEEPALIVE_INTERVAL`]). The timeout
/// wraps the engine stream's `next()`, which is cancel-safe; axum's
/// `KeepAlive` is not used for the batching reason noted in
/// [`stream_completion`].
struct KeepAlive {
    interval: Duration,
    last_sent: tokio::time::Instant,
}

impl KeepAlive {
    fn new(interval: Duration) -> Self {
        Self {
            interval,
            last_sent: tokio::time::Instant::now(),
        }
    }

    /// Something was just sent.
    fn sent(&mut self) {
        self.last_sent = tokio::time::Instant::now();
    }

    /// The next engine chunk, or [`StreamNext::Idle`] once the interval
    /// passes with nothing sent. `None` chunks (no stream) end the body.
    async fn next(&mut self, chunks: Option<&mut EngineChunks>) -> StreamNext {
        let Some(chunks) = chunks else {
            return StreamNext::Chunk(None);
        };
        let deadline = self.last_sent + self.interval;
        // Checked first: an engine that keeps returning chunks that send
        // nothing (progress markers, held text) never lets the timeout fire.
        if tokio::time::Instant::now() >= deadline {
            self.sent();
            return StreamNext::Idle;
        }
        match tokio::time::timeout_at(deadline, chunks.recv()).await {
            Ok(chunk) => StreamNext::Chunk(chunk),
            Err(_) => {
                self.sent();
                StreamNext::Idle
            }
        }
    }
}

/// The receiving end of an engine stream run by [`spawn_engine_forwarder`].
/// Dropping it ends the engine stream as a client cancel, and also
/// interrupts a step already running for the task (see [`Runner::interrupt`]);
/// [`EngineChunks::finish_early`] ends it with a reason instead.
struct EngineChunks {
    rx: tokio::sync::mpsc::Receiver<cascadia_types::Chunk>,
    /// Set before `rx` drops when the body ended the answer itself; the
    /// forwarder reads it once the channel closes.
    early: Arc<std::sync::OnceLock<cascadia_types::FinishReason>>,
    runner: Arc<Runner>,
    task_id: cascadia_types::TaskId,
    /// A final chunk arrived, or the forwarder ended: nothing to interrupt.
    ended: bool,
    /// Set by the forwarder once the engine stream has ended for it: it took
    /// a final chunk, or it is about to drop or finish the stream. A drop
    /// after that interrupts nothing, even while the forwarder still runs
    /// its tail (`JoinHandle::is_finished` is false until it returns).
    stream_ended: Arc<std::sync::atomic::AtomicBool>,
    forwarder: tokio::task::JoinHandle<()>,
}

impl EngineChunks {
    async fn recv(&mut self) -> Option<cascadia_types::Chunk> {
        let chunk = self.rx.recv().await;
        if chunk.as_ref().is_none_or(|c| c.is_final) {
            self.ended = true;
        }
        chunk
    }

    /// The body has the whole answer (a stop match): the forwarder ends the
    /// engine stream with `reason` rather than as a client cancel.
    fn finish_early(self, reason: cascadia_types::FinishReason) {
        let _ = self.early.set(reason);
    }

    /// Ends the engine stream. For the non-streaming handlers, which hold
    /// the request's slot themselves.
    ///
    /// With `reason` (the answer ended early, a stop match) it returns at
    /// once: the forwarder may be blocked in the engine's next step, and the
    /// answer is whole already. The forwarder finishes the engine stream with
    /// that reason (as [`EngineChunks::finish_early`]) once the step returns.
    /// With `None` (a final chunk or an error came in) the forwarder is about
    /// to end, and this waits for it, so the runner has booked the task
    /// before the answer goes out.
    async fn close(mut self, reason: Option<cascadia_types::FinishReason>) {
        // The reason first: the forwarder reads it once it sees the close.
        if let Some(reason) = reason {
            let _ = self.early.set(reason);
        }
        self.rx.close();
        if reason.is_none() {
            let _ = (&mut self.forwarder).await;
        }
    }
}

impl Drop for EngineChunks {
    /// A body or handler dropped before the answer ended (a client
    /// disconnect): the forwarder, blocked inside the task's step, can't drop
    /// its stream until the step returns, so ask the engine to end the step.
    /// Not once the engine stream has ended for the forwarder (the task is
    /// over, its final perhaps still unread in the channel or not yet sent):
    /// that would only park a finished id in the engine's early-cancel set.
    fn drop(&mut self) {
        if !self.ended
            && self.early.get().is_none()
            && !self.stream_ended.load(std::sync::atomic::Ordering::Acquire)
        {
            self.runner.interrupt(&self.task_id);
        }
    }
}

/// Chunks the forwarder may hold ahead of the SSE body. One keeps the
/// engine paced by the body as before (it can be at most a chunk or two
/// ahead), so a stop match or a disconnect still stops it within a step.
const FORWARD_BUFFER: usize = 1;

/// Drives `chunks` on its own task and forwards each chunk into a bounded
/// channel. `ChunkStream::poll_next` runs `engine.step()` inline, so a long
/// one-shot step blocks whichever task polls it; polled here, it blocks this
/// task's worker, and the SSE body, reading the channel on another worker,
/// still sends keep-alive comments.
///
/// Dropping the receiver (the body or the non-streaming handler, dropped on
/// a client disconnect) ends the forwarder at its next poll, which drops the
/// engine stream — that cancels the task and releases the permit and
/// in-flight guard. A step already running is interrupted too: the drop
/// signals the engine's in-flight handle ([`Runner::interrupt`]), so an
/// engine that polls it ends the step early with a `Cancelled` final; one
/// that doesn't runs the step out first. A receiver ended with
/// [`EngineChunks::finish_early`] (a stop match) finishes the engine stream
/// with that reason instead, which cancels and releases the same way, and
/// interrupts nothing.
///
/// The forwarder reads one step ahead of its receiver. So when a stop match
/// ends the answer (streamed or not) and the engine's very next chunk is its
/// final, the forwarder may already have taken that final: the runner then
/// books the final's reason (e.g. `length`) and its tokens while the response
/// says `stop`. Metrics only; the response is cut at the match either way.
///
/// A panic inside `step()` is caught here and forwarded as an error chunk,
/// so the client sees an SSE error event rather than a clean `[DONE]` after
/// partial text; the engine stream is dropped (cancel, permit, in-flight
/// guard) as on every other exit.
fn spawn_engine_forwarder(
    task_id: cascadia_types::TaskId,
    runner: Arc<Runner>,
    mut chunks: StreamWithPermit,
) -> EngineChunks {
    use futures::FutureExt;
    let (tx, rx) = tokio::sync::mpsc::channel(FORWARD_BUFFER);
    let early = Arc::new(std::sync::OnceLock::new());
    let finished = early.clone();
    let stream_ended = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ended_flag = stream_ended.clone();
    let forwarded_id = task_id.clone();
    let forwarder = tokio::spawn(async move {
        let task_id = forwarded_id;
        let end_stream = || ended_flag.store(true, std::sync::atomic::Ordering::Release);
        loop {
            tokio::select! {
                biased;
                () = tx.closed() => break,
                chunk = std::panic::AssertUnwindSafe(chunks.next()).catch_unwind() => match chunk {
                    Ok(Some(chunk)) => {
                        if chunk.is_final {
                            end_stream();
                        }
                        if tx.send(chunk).await.is_err() {
                            break;
                        }
                        // The woken body sits in this worker's LIFO slot; step
                        // the engine again (which may block for a whole step)
                        // only after it has run, or the chunk and any
                        // keep-alive go out a step late.
                        tokio::task::yield_now().await;
                    }
                    Ok(None) => break,
                    Err(panic) => {
                        let what = panic
                            .downcast_ref::<&str>()
                            .map(|s| (*s).to_owned())
                            .or_else(|| panic.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unknown panic".into());
                        warn!(task = %task_id, panic = %what, "engine step panicked mid-stream");
                        let _ = tx
                            .send(cascadia_types::Chunk::error(
                                task_id.clone(),
                                format!("engine panicked: {what}"),
                            ))
                            .await;
                        break;
                    }
                },
            }
        }
        end_stream();
        match finished.get() {
            Some(&reason) => chunks.finish_early(reason),
            None => drop(chunks),
        }
    });
    EngineChunks {
        rx,
        early,
        runner,
        task_id,
        ended: false,
        stream_ended,
        forwarder,
    }
}

/// The OpenAI `include_usage` frame (successful completions only) + `[DONE]`.
fn usage_tail(task_id: &str, model: &str, object: &str, usage: Option<(u32, u32)>) -> Bytes {
    let mut out = String::new();
    if let Some((prompt, completion)) = usage {
        let usage = serde_json::json!({
            "id": task_id,
            "object": object,
            "created": now_unix(),
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        });
        out.push_str(&format!("data: {usage}\n\n"));
    }
    out.push_str("data: [DONE]\n\n");
    Bytes::from(out)
}

/// SSE `data:` frame for an engine error. The 200 headers are already on the
/// wire, so the failure travels as an explicit error event.
fn error_frame(task_id: &str, reason: &str) -> Bytes {
    let payload = serde_json::json!({
        "id": task_id,
        "object": "error",
        "error": { "message": reason, "type": "engine_error" },
    });
    Bytes::from(format!("data: {payload}\n\n"))
}

/// Which wire shape a [`TextStream`] sends.
enum TextStreamKind {
    /// `chat.completion.chunk` deltas (`/v1/chat/completions` without tools).
    Chat,
    /// `text_completion` chunks (`/v1/completions`); `echo` is prepended to
    /// the first frame, once.
    Completion { echo: Option<String> },
}

/// Body state of a plain (no tools) chat stream or a `/v1/completions`
/// stream: one frame per engine chunk, `stop` applied as the text arrives,
/// keep-alive comments while idle. Owns the permit + in-flight guard through
/// `chunks`; dropping `chunks` (client disconnect) or finishing it early (a
/// stop match) releases both and cancels the engine task.
struct TextStream {
    chunks: Option<EngineChunks>,
    keepalive: KeepAlive,
    kind: TextStreamKind,
    marker: Option<MarkerFilter>,
    stop: StopMatcher,
    stats: Arc<ApiStats>,
    completion: std::sync::atomic::AtomicU32,
    /// Model tokens whose text the stop matcher still holds.
    held_tokens: u32,
    prompt_tokens: u32,
    /// Completed normally (not failed, not cancelled): gates the usage frame.
    finished: bool,
    phase: ToolStreamPhase,
    task_id: String,
    model: String,
    include_usage: bool,
}

impl TextStream {
    /// Next SSE frame; `None` once `[DONE]` has been sent.
    async fn next_frame(&mut self) -> Option<Bytes> {
        loop {
            match self.phase {
                ToolStreamPhase::Streaming => {}
                ToolStreamPhase::Tail => {
                    self.phase = ToolStreamPhase::Done;
                    return Some(self.tail());
                }
                ToolStreamPhase::Done => return None,
            }
            let chunk = match self.keepalive.next(self.chunks.as_mut()).await {
                StreamNext::Idle => {
                    return Some(Bytes::from_static(SSE_KEEPALIVE_COMMENT.as_bytes()))
                }
                StreamNext::Chunk(Some(chunk)) => chunk,
                // Ended without a final chunk (cancelled): no usage. Text
                // the stop matcher held never matched, so it goes out first
                // (as the tools stream settles what it holds).
                StreamNext::Chunk(None) => {
                    self.phase = ToolStreamPhase::Done;
                    // What the marker filter holds goes through the matcher
                    // first (a stop there still cuts it).
                    let mut rest = match self.marker.as_mut() {
                        Some(f) => self.stop.push(&f.finish()),
                        None => String::new(),
                    };
                    rest.push_str(&self.stop.finish());
                    if rest.is_empty() {
                        return Some(self.tail());
                    }
                    let n_tokens = std::mem::take(&mut self.held_tokens);
                    let mut out = self.frame(rest, n_tokens, None, None).into_bytes();
                    out.extend_from_slice(&self.tail());
                    return Some(Bytes::from(out));
                }
            };
            // A progress marker (a long prompt still going down the
            // pipeline): nothing to send, nothing to count. Yield so a run of
            // them cannot hold this worker.
            if chunk.is_progress() {
                tokio::task::yield_now().await;
                continue;
            }
            if let Some(reason) = &chunk.error {
                warn!(task = %self.task_id, reason = %reason, "engine failed task mid-stream; emitting SSE error");
                // Terminal: only `[DONE]` follows (no held text, no usage).
                self.chunks = None;
                self.phase = ToolStreamPhase::Tail;
                tokio::task::yield_now().await;
                return Some(error_frame(&self.task_id, reason));
            }
            record_stream_tokens(&chunk, &self.stats, &self.completion);
            // Latest count from any chunk, before the stop check.
            if let Some(n) = chunk.prompt_tokens {
                self.prompt_tokens = n;
            }
            if chunk.is_final {
                self.finished =
                    chunk.finish_reason != Some(cascadia_types::FinishReason::Cancelled);
            }
            // Special-token framing (Inkling) → textual delimiters, same
            // translation as the non-streaming path.
            let text = match self.marker.as_mut() {
                Some(f) => {
                    let mut t = f.feed(&chunk);
                    if chunk.is_final {
                        t.push_str(&f.finish());
                    }
                    t
                }
                None => chunk.text.clone(),
            };
            let mut released = self.stop.push(&text);
            let n_tokens = std::mem::take(&mut self.held_tokens) + chunk.token_count();
            let finish = if self.stop.stopped() {
                // Cut at the match: end the choice here and finish the
                // engine stream with `stop`, which cancels the task.
                self.finished = true;
                if let Some(chunks) = self.chunks.take() {
                    chunks.finish_early(cascadia_types::FinishReason::Stop);
                }
                self.phase = ToolStreamPhase::Tail;
                Some("stop")
            } else if chunk.is_final {
                released.push_str(&self.stop.finish());
                self.phase = ToolStreamPhase::Tail;
                Some(
                    chunk
                        .finish_reason
                        .map(|f| f.as_openai_str())
                        .unwrap_or("stop"),
                )
            } else {
                None
            };
            if finish.is_none() && self.stop.is_active() && released.is_empty() {
                // All of it may begin a stop sequence: hold it (and its
                // token count) for the next frame.
                self.held_tokens = n_tokens;
                continue;
            }
            // A stop cut ends the stream here, so the engine's final count
            // never arrives: report the tokens received so far, the number
            // `usage` reports.
            let completion_tokens = if self.stop.stopped() {
                Some(self.completion.load(Ordering::Relaxed))
            } else {
                chunk.completion_tokens
            };
            let frame = self.frame(released, n_tokens, completion_tokens, finish);
            // Yield between chunks so the body-sink task can drain this
            // frame to TCP (see the note in `stream_completion`).
            tokio::task::yield_now().await;
            return Some(Bytes::from(frame));
        }
    }

    fn frame(
        &mut self,
        mut text: String,
        n_tokens: u32,
        completion_tokens: Option<u32>,
        finish_reason: Option<&str>,
    ) -> String {
        match &mut self.kind {
            TextStreamKind::Chat => content_frame(
                &self.task_id,
                &self.model,
                &text,
                n_tokens,
                completion_tokens,
                finish_reason,
            ),
            TextStreamKind::Completion { echo } => {
                if let Some(prefix) = echo.take() {
                    text.insert_str(0, &prefix);
                }
                let payload = serde_json::json!({
                    "id": self.task_id,
                    "object": "text_completion",
                    "created": now_unix(),
                    "model": self.model,
                    "n_tokens": n_tokens,
                    "completion_tokens": completion_tokens,
                    "choices": [{
                        "index": 0,
                        "text": text,
                        "finish_reason": finish_reason,
                    }],
                });
                format!("data: {payload}\n\n")
            }
        }
    }

    fn tail(&self) -> Bytes {
        let object = match self.kind {
            TextStreamKind::Chat => "chat.completion.chunk",
            TextStreamKind::Completion { .. } => "text_completion",
        };
        let usage = (self.include_usage && self.finished)
            .then(|| (self.prompt_tokens, self.completion.load(Ordering::Relaxed)));
        usage_tail(&self.task_id, &self.model, object, usage)
    }
}

/// The SSE response around a stream body. Raw `Body::from_stream`, not
/// axum's `Sse`: see the batching note in [`stream_completion`].
fn sse_response<S>(body: S) -> axum::response::Response
where
    S: Stream<Item = Bytes> + Send + 'static,
{
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(
            body.map(Ok::<Bytes, std::convert::Infallible>),
        ))
        .unwrap()
        .into_response()
}

/// Body state of a tools-active chat stream. Owns the permit + in-flight
/// guard through `chunks`, so dropping the body (client disconnect) releases
/// both and cancels the engine task, exactly like the plain stream.
struct ToolStream {
    /// `None` once a stop match has dropped (and so cancelled) the task.
    chunks: Option<EngineChunks>,
    keepalive: KeepAlive,
    marker: Option<MarkerFilter>,
    /// Applied before the splitter, as the non-streaming path trims before
    /// parsing.
    stop: StopMatcher,
    splitter: ToolStreamSplitter,
    stats: Arc<ApiStats>,
    completion: std::sync::atomic::AtomicU32,
    /// Model tokens not yet reported in a frame's `n_tokens` (their text is
    /// still held).
    held_tokens: u32,
    prompt_tokens: u32,
    /// Completed normally (not failed, not cancelled): gates the usage frame.
    finished: bool,
    phase: ToolStreamPhase,
    task_id: String,
    model: String,
    include_usage: bool,
    /// Answer a `functions` request: `delta.function_call`.
    legacy_functions: bool,
}

enum ToolStreamPhase {
    Streaming,
    /// The choice is closed (or failed); the usage frame + `[DONE]` are next.
    Tail,
    Done,
}

impl ToolStream {
    /// Next SSE frame; `None` once `[DONE]` has been sent.
    async fn next_frame(&mut self) -> Option<Bytes> {
        loop {
            match self.phase {
                ToolStreamPhase::Streaming => {}
                ToolStreamPhase::Tail => {
                    self.phase = ToolStreamPhase::Done;
                    return Some(self.tail());
                }
                ToolStreamPhase::Done => return None,
            }
            let chunk = match self.keepalive.next(self.chunks.as_mut()).await {
                StreamNext::Idle => {
                    return Some(Bytes::from_static(SSE_KEEPALIVE_COMMENT.as_bytes()))
                }
                StreamNext::Chunk(Some(chunk)) => chunk,
                StreamNext::Chunk(None) => {
                    // Ended without a final chunk (cancelled): settle what
                    // is held instead of dropping it.
                    self.phase = ToolStreamPhase::Tail;
                    let mut rest = match self.marker.as_mut() {
                        Some(f) => self.stop.push(&f.finish()),
                        None => String::new(),
                    };
                    rest.push_str(&self.stop.finish());
                    return Some(self.close_choice(&rest, None, "stop"));
                }
            };
            // Progress chunks carry nothing to send or count.
            if chunk.is_progress() {
                tokio::task::yield_now().await;
                continue;
            }
            // The 200 headers are already on the wire: surface the failure
            // as an SSE error event. No tool_calls or usage follow it.
            if let Some(reason) = &chunk.error {
                warn!(task = %self.task_id, reason = %reason, "engine failed tool task mid-stream; SSE error");
                self.phase = ToolStreamPhase::Tail;
                tokio::task::yield_now().await;
                return Some(error_frame(&self.task_id, reason));
            }
            record_stream_tokens(&chunk, &self.stats, &self.completion);
            self.held_tokens += chunk.token_count();
            // Latest count from any chunk, before the stop check.
            if let Some(n) = chunk.prompt_tokens {
                self.prompt_tokens = n;
            }
            let translated = self.marker.as_mut().map(|f| {
                let mut t = f.feed(&chunk);
                if chunk.is_final {
                    t.push_str(&f.finish());
                }
                t
            });
            let mut text = self.stop.push(translated.as_deref().unwrap_or(&chunk.text));
            let frame = if self.stop.stopped() {
                // Cut at the match: close the choice on what came before it
                // and finish the engine stream with `stop`, which cancels
                // the task.
                self.finished = true;
                if let Some(chunks) = self.chunks.take() {
                    chunks.finish_early(cascadia_types::FinishReason::Stop);
                }
                self.phase = ToolStreamPhase::Tail;
                // The tokens received so far, as `usage` reports them.
                let completion = self.completion.load(Ordering::Relaxed);
                Some(self.close_choice(&text, Some(completion), "stop"))
            } else if chunk.is_final {
                text.push_str(&self.stop.finish());
                self.finished =
                    chunk.finish_reason != Some(cascadia_types::FinishReason::Cancelled);
                self.phase = ToolStreamPhase::Tail;
                let reason = chunk
                    .finish_reason
                    .map(|f| f.as_openai_str())
                    .unwrap_or("stop");
                Some(self.close_choice(&text, chunk.completion_tokens, reason))
            } else {
                // Calls kept out of the text: none of it is held for one.
                let content = if self
                    .marker
                    .as_ref()
                    .is_some_and(MarkerFilter::calls_out_of_band)
                {
                    text.as_str()
                } else {
                    self.splitter.feed(&text)
                };
                if content.is_empty() {
                    None
                } else {
                    let n_tokens = std::mem::take(&mut self.held_tokens);
                    Some(Bytes::from(content_frame(
                        &self.task_id,
                        &self.model,
                        content,
                        n_tokens,
                        chunk.completion_tokens,
                        None,
                    )))
                }
            };
            // Same per-chunk yield as the plain stream (see the comment
            // there): lets the body sink drain each frame to TCP.
            tokio::task::yield_now().await;
            if let Some(frame) = frame {
                return Some(frame);
            }
        }
    }

    /// Close the choice: the rest as content with the engine's
    /// finish_reason, or the still-releasable content, one indexed
    /// tool_calls delta, and a `tool_calls` finish — for a `functions`
    /// request, one `function_call` delta (the first call) and a
    /// `function_call` finish instead. A `length` finish stays `length`,
    /// after the calls that came out whole.
    fn close_choice(
        &mut self,
        text: &str,
        completion_tokens: Option<u32>,
        finish_reason: &str,
    ) -> Bytes {
        let n_tokens = std::mem::take(&mut self.held_tokens);
        let (task_id, model) = (&self.task_id, &self.model);
        let legacy = self.legacy_functions;
        let end = match self.marker.as_mut().and_then(MarkerFilter::take_calls) {
            Some(calls) if calls.is_empty() => ToolStreamEnd::Content(text),
            Some(calls) => ToolStreamEnd::ToolCalls {
                content: text,
                calls,
            },
            None => self.splitter.finish(text),
        };
        let out = match end {
            ToolStreamEnd::Content(content) => content_frame(
                task_id,
                model,
                content,
                n_tokens,
                completion_tokens,
                Some(finish_reason),
            ),
            ToolStreamEnd::ToolCalls { content, calls } => {
                // The held tokens are the call's: they ride the tool_calls
                // delta, so each model token is counted in exactly one frame.
                let mut out = String::new();
                if !content.is_empty() {
                    out.push_str(&content_frame(task_id, model, content, 0, None, None));
                }
                let (call_delta, call_finish) = if legacy {
                    let first = calls.into_iter().next().map(|c| c.function);
                    (
                        serde_json::json!({ "role": "assistant", "function_call": first }),
                        "function_call",
                    )
                } else {
                    let tool_calls: Vec<serde_json::Value> = calls
                        .into_iter()
                        .enumerate()
                        .map(|(i, c)| {
                            serde_json::json!({
                                "index": i, "id": c.id, "type": c.r#type,
                                "function": { "name": c.function.name, "arguments": c.function.arguments },
                            })
                        })
                        .collect();
                    (
                        serde_json::json!({ "role": "assistant", "tool_calls": tool_calls }),
                        "tool_calls",
                    )
                };
                let delta = serde_json::json!({
                    "id": task_id, "object": "chat.completion.chunk",
                    "created": now_unix(), "model": model,
                    "n_tokens": n_tokens, "completion_tokens": completion_tokens,
                    "choices": [{ "index": 0,
                        "delta": call_delta,
                        "finish_reason": serde_json::Value::Null }],
                });
                // A generation cut at its limit keeps `length`, with the
                // calls that came out whole above.
                let finish_reason = if finish_reason == "length" {
                    finish_reason
                } else {
                    call_finish
                };
                let finish = serde_json::json!({
                    "id": task_id, "object": "chat.completion.chunk",
                    "created": now_unix(), "model": model,
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                });
                out.push_str(&format!("data: {delta}\n\ndata: {finish}\n\n"));
                out
            }
        };
        Bytes::from(out)
    }

    /// OpenAI `include_usage` frame (successful completions only) + `[DONE]`.
    fn tail(&self) -> Bytes {
        let usage = (self.include_usage && self.finished)
            .then(|| (self.prompt_tokens, self.completion.load(Ordering::Relaxed)));
        usage_tail(&self.task_id, &self.model, "chat.completion.chunk", usage)
    }
}

/// One `chat.completion.chunk` content delta, in the plain stream's shape.
fn content_frame(
    task_id: &str,
    model: &str,
    content: &str,
    n_tokens: u32,
    completion_tokens: Option<u32>,
    finish_reason: Option<&str>,
) -> String {
    let payload = serde_json::json!({
        "id": task_id,
        "object": "chat.completion.chunk",
        "created": now_unix(),
        "model": model,
        "n_tokens": n_tokens,
        "completion_tokens": completion_tokens,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant", "content": content },
            "finish_reason": finish_reason,
        }],
    });
    format!("data: {payload}\n\n")
}

fn engine_error_response(err: cascadia_engine::EngineError) -> axum::response::Response {
    use cascadia_engine::EngineError;
    // An engine-queue-full 503 is the same "at capacity" experience as the
    // permit-gate 503 (engines cap pending tasks BELOW the default permit
    // count, so this path is reachable at default config) — count it under
    // the same rejection reason or capacity pressure hides from the metric.
    //
    // A prompt the engine cannot window is a rejection too, and the one an
    // operator most needs to see: at 8 packed slots on a 1024-context export
    // the per-slot region is 127 tokens, so it is the common path, not an
    // edge case, and the fix is a sizing change (fewer slots, wider context).
    // Its own reason rather than `prompt_too_large` — that is the API's byte
    // limit on the request body, a different knob with a different owner.
    // Exhaustive on purpose — no `_` arm. Every variant reaching here is a
    // request rejected before generation started, which is exactly what this
    // metric promises to count, and a catch-all is how PromptTooLong stayed
    // invisible until someone went looking. A new EngineError variant should
    // fail to compile until it is classified, not silently vanish.
    //
    // Reasons name the knob, not the status: `engine_unavailable` means bring
    // the stage or its peer up, `engine_error` means read that node's logs,
    // `invalid_request` means the caller sent something this worker can't
    // serve. Without these a node failing 100% of requests looked identical
    // to a healthy idle one on every metric here.
    count_rejected(match &err {
        EngineError::QueueFull { .. } => "capacity",
        EngineError::PromptTooLong(_) => "prompt_over_window",
        EngineError::NotLoaded | EngineError::NotConnected => "engine_unavailable",
        EngineError::Backend(_)
        | EngineError::Io(_)
        | EngineError::Task { .. }
        | EngineError::BatchAborted(_) => "engine_error",
        EngineError::InvalidConfig(_)
        | EngineError::PeerRejected(_)
        | EngineError::ShardRejected(_)
        | EngineError::ModelNotFound(_) => "invalid_request",
    });
    let status = match &err {
        EngineError::QueueFull { .. } => StatusCode::SERVICE_UNAVAILABLE,
        EngineError::NotLoaded | EngineError::NotConnected => StatusCode::SERVICE_UNAVAILABLE,
        // Permanent for this request: retrying sends the identical prompt into
        // the identical window. 413 is what every SDK treats as non-retryable.
        EngineError::PromptTooLong(_) => StatusCode::PAYLOAD_TOO_LARGE,
        EngineError::InvalidConfig(_)
        | EngineError::PeerRejected(_)
        | EngineError::ShardRejected(_) => StatusCode::BAD_REQUEST,
        EngineError::ModelNotFound(_) => StatusCode::NOT_FOUND,
        EngineError::Backend(_) | EngineError::Io(_) => StatusCode::INTERNAL_SERVER_ERROR,
        // A task-attributed step failure: the engine abandoned a task; the
        // underlying cause is a backend/transport failure.
        EngineError::Task { .. } => StatusCode::INTERNAL_SERVER_ERROR,
        // A pipeline stage abandoned the in-flight batch. Server-side and
        // this node's to explain, like any other engine failure.
        EngineError::BatchAborted(_) => StatusCode::INTERNAL_SERVER_ERROR,
    };
    (status, Json(serde_json::json!({"error": err.to_string()}))).into_response()
}

async fn cancel(State(state): State<AppState>, Path(task_id): Path<String>) -> impl IntoResponse {
    state.runner.cancel(&task_id);
    info!(task = %task_id, "cancelled");
    (
        StatusCode::OK,
        Json(serde_json::json!({"cancelled": task_id})),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use cascadia_engine_mock::MockBuilder;
    use cascadia_types::{Chunk, PeerLayout, ShardSpec};
    use serde_json::Value;
    use tower::ServiceExt;

    #[test]
    fn sanitizes_numeric_dot_index_for_minijinja() {
        // `.N` subscript -> `[N]`; float literals (digit before `.`) untouched.
        assert_eq!(
            sanitize_numeric_dot_index("m.content.0.type"),
            "m.content[0].type"
        );
        assert_eq!(
            sanitize_numeric_dot_index("a.content.12 is mapping"),
            "a.content[12] is mapping"
        );
        assert_eq!(
            sanitize_numeric_dot_index("temp = 1.5 or 0.0"),
            "temp = 1.5 or 0.0"
        );
        assert_eq!(sanitize_numeric_dot_index("plain text"), "plain text");
        // A template using the Python `.N` subscript (as GLM-5's tool handling
        // does) must now parse instead of falling back to the legacy formatter.
        let src = "{%- if m.content.0.type == 'x' -%}{{ m.content.0.output }}{%- endif -%}";
        assert!(
            build_chat_env(src).is_ok(),
            "`.N` subscript template should parse after dot-index sanitization"
        );
        // minijinja rejects the raw form, proving the sanitizer is what fixes it.
        let mut raw = minijinja::Environment::new();
        assert!(raw.add_template_owned("t", src.to_owned()).is_err());
    }

    /// Qwen/Qwen3.8-27B's own chat_template.jinja (Apache-2.0, see
    /// THIRD_PARTY_NOTICES.md), byte for byte.
    const QWEN38_TEMPLATE: &str = include_str!("testdata/qwen3.8-27b.chat_template.jinja");

    #[test]
    fn qwen38_template_with_generation_tags_builds() {
        // The template wraps assistant turns in HF's `{%- generation %}` /
        // `{%- endgeneration %}`. Unknown to minijinja, they failed the whole
        // parse and the API fell back to its legacy formatter: the last user
        // message's text only (no chat markers, history or system prompt), and
        // requests with tools refused with a 400.
        assert!(QWEN38_TEMPLATE.contains("{%- generation %}"));
        if let Err(e) = build_chat_env(QWEN38_TEMPLATE) {
            panic!("Qwen3.8 template must build: {e}");
        }
        assert_eq!(check_chat_template(QWEN38_TEMPLATE), Ok(()));
    }

    #[test]
    fn qwen38_template_renders_like_transformers() {
        // Golden prompts rendered by transformers from the same template
        // (source + version in the fixture). Each case goes through the
        // render path requests use: the request JSON is deserialized, and the
        // thinking flag, effort arguments and tools are derived exactly as
        // `chat_completions` derives them for `render_or_fallback`.
        let golden: serde_json::Value =
            serde_json::from_str(include_str!("testdata/qwen3.8-27b.golden.json")).unwrap();
        let cases = golden["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 4);
        let env = build_chat_env(QWEN38_TEMPLATE).expect("template builds");
        let template_words = template_speaks_effort_words(&env, "", "");
        let mut mismatches = Vec::new();
        for case in cases {
            let name = case["name"].as_str().unwrap();
            assert_eq!(case["add_generation_prompt"], true, "{name}");
            // transformers takes tool-call arguments as an object; on the
            // OpenAI wire they are a JSON string, which the API parses back
            // into an object for the template.
            let mut messages = case["messages"].clone();
            for m in messages.as_array_mut().unwrap() {
                for call in m["tool_calls"].as_array_mut().into_iter().flatten() {
                    let args = &mut call["function"]["arguments"];
                    if !args.is_string() {
                        *args = serde_json::Value::String(args.to_string());
                    }
                }
            }
            let mut body = serde_json::json!({
                "model": "x",
                "messages": messages,
                "chat_template_kwargs": case["kwargs"],
            });
            if let Some(tools) = case.get("tools").filter(|t| !t.is_null()) {
                body["tools"] = tools.clone();
            }
            let req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
            let got = render_or_fallback(
                Some(&env),
                &req.messages,
                "",
                "",
                req.effective_enable_thinking(),
                EffortArgs {
                    mapped: Some(req.effective_reasoning_effort()),
                    raw: req.reasoning_effort.as_deref(),
                    explicit_thinking: req.enable_thinking.is_some(),
                    template_words,
                },
                req.tools.as_deref(),
            )
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let want = case["expected"].as_str().unwrap();
            if got != want {
                mismatches.push(format!("{name}:\n  got:  {got:?}\n  want: {want:?}"));
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }

    #[test]
    fn sanitizes_hf_generation_tags() {
        use std::borrow::Cow;
        let s = sanitize_hf_generation_tags;
        // Plain and every whitespace-control variant, markers kept as written.
        assert_eq!(
            s("{% generation %}x{% endgeneration %}"),
            "{% with %}x{% endwith %}"
        );
        assert_eq!(
            s("{%- generation -%}x{%- endgeneration -%}"),
            "{%- with -%}x{%- endwith -%}"
        );
        assert_eq!(
            s("{%+ generation +%}x{%+ endgeneration +%}"),
            "{%+ with +%}x{%+ endwith +%}"
        );
        assert_eq!(
            s("{%generation%}x{%endgeneration%}"),
            "{%with%}x{%endwith%}"
        );
        assert_eq!(
            s("{%-  \n\tgeneration  %}x{%-\nendgeneration\n-%}"),
            "{%-  \n\twith  %}x{%-\nendwith\n-%}"
        );
        // Every rewritten form parses.
        for src in [
            "{%- generation %}a{%- endgeneration %}",
            "{%+ generation +%}a{%+ endgeneration +%}",
            "{%generation%}a{%endgeneration%}",
        ] {
            assert!(build_chat_env(src).is_ok(), "{src}");
        }
        // `generation` anywhere but the statement name is untouched, and a
        // template without the tag is returned as is, not copied.
        let untouched = [
            "{%- if add_generation_prompt %}x{%- endif %}",
            "{{ generation }}{% set generation_x = 1 %}{% if generation %}{% endif %}",
            "{% generations %}{% endgenerationx %}{% generation_prompt %}",
            "a generation of text",
            "{%- for m in messages %}{{ m.content }}{%- endfor %}",
        ];
        for src in untouched {
            assert!(matches!(s(src), Cow::Borrowed(p) if p == src), "{src}");
        }
        // The real template has the tags, so it is rewritten.
        assert!(matches!(s(QWEN38_TEMPLATE), Cow::Owned(_)));
        // Multi-byte text around the tag survives.
        assert_eq!(
            s("é{% generation %}ü{% endgeneration %}→"),
            "é{% with %}ü{% endwith %}→"
        );
        // A raw span is literal text: its tags stay, the ones after it change.
        let raw = "{% raw %}{% generation %}{% endgeneration %}{% endraw %}{% generation %}{% endgeneration %}";
        assert_eq!(
            s(raw),
            "{% raw %}{% generation %}{% endgeneration %}{% endraw %}{% with %}{% endwith %}"
        );
        assert_eq!(
            s("{%- raw -%}{% generation %}{%- endraw %}"),
            "{%- raw -%}{% generation %}{%- endraw %}"
        );
        let env = build_chat_env(raw).unwrap();
        let out = env.get_template("chat").unwrap().render(()).unwrap();
        assert_eq!(out, "{% generation %}{% endgeneration %}");
        // An unterminated raw span is left alone (minijinja rejects it anyway).
        assert_eq!(s("{% raw %}{% generation %}"), "{% raw %}{% generation %}");
    }

    #[test]
    fn generation_block_scopes_like_transformers() {
        // transformers parses `{% generation %}` as a call block, which scopes
        // its body: a `{% set %}` inside does not leak out. Outer variables,
        // `loop` and namespace assignments still work inside.
        let render = |src: &str| {
            let env = build_chat_env(src).unwrap_or_else(|e| panic!("{src}: {e}"));
            env.get_template("chat")
                .unwrap()
                .render(minijinja::context! { messages => vec!["a", "b"], y => 7 })
                .unwrap()
        };
        assert_eq!(
            render("{% generation %}{% set x = 1 %}{% endgeneration %}[{{ x }}]"),
            "[]"
        );
        assert_eq!(
            render(
                "{%- set ns = namespace(n=0) %}\
                 {%- for m in messages %}{%- generation %}{{ loop.index }}{{ m }}{{ y }}\
                 {%- set ns.n = ns.n + 1 %}{%- endgeneration %}{%- endfor %}|{{ ns.n }}"
            ),
            "1a72b7|2"
        );
    }

    #[test]
    fn check_chat_template_requires_the_smoke_renders() {
        // Parses, but every render fails: the API would fall back to its
        // legacy formatter, so the template must not count as usable.
        let src = "{{ messages[0].content.missing.deeper }}";
        assert!(build_chat_env(src).is_ok());
        let err = check_chat_template(src).unwrap_err();
        assert!(err.starts_with("template render: thinking-off: "), "{err}");
        assert!(!err.contains("plain"), "{err}");
        // A parse error is reported as one.
        let err = check_chat_template("{% no_such_statement %}").unwrap_err();
        assert!(err.starts_with("template parse: "), "{err}");
        // Fails only in a branch the plain cases never reach (tools): still
        // usable for the requests ov-genai is told are templated.
        assert_eq!(
            check_chat_template("{% if tools %}{{ nope.missing.deeper }}{% endif %}ok"),
            Ok(())
        );
        // Fails only with thinking on, which ov-genai renders itself (the API
        // defers that render to it): the thinking-off prompt the API sends is
        // templated, so ov-genai must be told so, or it templates it again.
        assert_eq!(
            check_chat_template(
                "{% if enable_thinking is not defined or enable_thinking %}\
                 {{ messages[0].content.missing.deeper }}{% endif %}ok"
            ),
            Ok(())
        );
    }

    // Guards the contract the ov-genai usage fix (#55) depends on: when an
    // engine sets `n_tokens` on a single text-bearing final chunk, that count
    // is authoritative (not the "1 per chunk" fallback), so `usage` reflects
    // the real generated-token count rather than 0/1.
    /// A prompt that cannot fit the engine's per-request window is a permanent,
    /// deterministic rejection of THIS request — not backpressure. It must not
    /// map to 503: the official SDKs retry 5xx with backoff, so a request that
    /// can never succeed would be sent three times before surfacing, and the
    /// operator could not tell it apart from genuine "engine at capacity".
    #[test]
    fn prompt_too_long_maps_to_413_not_503() {
        let r = engine_error_response(cascadia_engine::EngineError::PromptTooLong(
            "prompt is 207 tokens but this worker's per-slot KV region holds 127".into(),
        ));
        assert_eq!(r.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    /// The window rejection is a rejection, and it must be countable on its
    /// own: at 8 packed slots on a 1024-context export the per-slot region is
    /// 127 tokens, so an operator watching a worker shed traffic needs to see
    /// "resize the slots" separately from `capacity` (add workers) and from
    /// `prompt_too_large` (raise the API's byte limit). Folding it into
    /// either would point at the wrong knob.
    /// A request that fails at `submit()` never builds a `ChunkStream`, so
    /// the runner's `tasks_failed_total` cannot see it. If these aren't
    /// counted as rejections either, a worker failing 100% of requests is
    /// indistinguishable from a healthy idle one on every metric we export.
    ///
    /// Strictly-greater deltas throughout: `reason` has no isolating label
    /// and the registry is process-global, so other tests in this binary
    /// drive the same arms concurrently.
    #[test]
    fn every_engine_error_books_a_rejection_reason() {
        use cascadia_engine::EngineError;
        // (error, expected reason) — one per arm of the classifier.
        let cases: Vec<(EngineError, &str)> = vec![
            (EngineError::QueueFull { queued: 8, cap: 8 }, "capacity"),
            (EngineError::PromptTooLong("x".into()), "prompt_over_window"),
            (EngineError::NotLoaded, "engine_unavailable"),
            (EngineError::NotConnected, "engine_unavailable"),
            (EngineError::Backend("boom".into()), "engine_error"),
            (EngineError::BatchAborted("x".into()), "engine_error"),
            (EngineError::InvalidConfig("bad".into()), "invalid_request"),
            (EngineError::ModelNotFound("nope".into()), "invalid_request"),
        ];
        for (err, reason) in cases {
            let before = cascadia_metrics::API_REJECTED_TOTAL
                .with_label_values(&[reason])
                .get();
            let status = engine_error_response(err).status();
            let after = cascadia_metrics::API_REJECTED_TOTAL
                .with_label_values(&[reason])
                .get();
            assert!(
                after > before,
                "{status} was returned but booked no {reason} rejection"
            );
        }
    }

    /// Strictly-greater, not an exact delta: the registry is process-global
    /// and `prompt_too_long_maps_to_413_not_503` drives the same arm on
    /// another test thread, so an `== before + 1` assertion races it. That
    /// this is NOT also booked as `capacity` needs no assertion — the two
    /// live in exclusive arms of one `match`.
    #[test]
    fn prompt_over_window_counts_its_own_rejection_reason() {
        let before = cascadia_metrics::API_REJECTED_TOTAL
            .with_label_values(&["prompt_over_window"])
            .get();
        let r = engine_error_response(cascadia_engine::EngineError::PromptTooLong(
            "prompt is 207 tokens but this worker's per-slot KV region holds 127".into(),
        ));
        assert_eq!(r.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let after = cascadia_metrics::API_REJECTED_TOTAL
            .with_label_values(&["prompt_over_window"])
            .get();
        assert!(
            after > before,
            "a windowed-out prompt must count as a rejection ({before} -> {after})"
        );
    }

    #[test]
    fn chunk_token_count_honors_engine_count() {
        // ov-genai's shape: whole response on one final chunk, n_tokens set.
        let c = Chunk::final_marker("t", "The capital of France is Paris.").with_n_tokens(8);
        assert_eq!(c.token_count(), 8);

        // Same shape WITHOUT n_tokens falls back to 1 (the pre-#55 behavior
        // that under-counted ov-genai) — documents why the engine must set it.
        let c = Chunk::final_marker("t", "The capital of France is Paris.");
        assert_eq!(c.token_count(), 1);

        // Empty final marker (mock/runtime) contributes 0 — no phantom token.
        let c = Chunk::final_marker("t", "");
        assert_eq!(c.token_count(), 0);

        // A normal per-token chunk counts as 1.
        let c = Chunk::token("t", 123, "Paris");
        assert_eq!(c.token_count(), 1);
    }

    // The R1-family chat template the exporter (tools/export_deepseek_v4.py,
    // DSV4_CHAT_TEMPLATE) writes for DeepSeek-V4-Flash, which ships no jinja
    // template of its own. Kept byte-identical here so this test guards the
    // exact string that reaches production.
    const DSV4_CHAT_TEMPLATE: &str = concat!(
        "{% if not add_generation_prompt is defined %}",
        "{% set add_generation_prompt = false %}{% endif %}",
        "{{ bos_token }}",
        "{% for message in messages %}",
        "{% if message['role'] == 'system' %}{{ message['content'] }}",
        "{% elif message['role'] == 'user' %}",
        "{{ '<｜User｜>' + message['content'] }}",
        "{% elif message['role'] == 'assistant' %}",
        "{{ '<｜Assistant｜>' + message['content'] + '<｜end▁of▁sentence｜>' }}",
        "{% endif %}{% endfor %}",
        "{% if add_generation_prompt %}{{ '<｜Assistant｜>' }}{% endif %}",
    );

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.into(),
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }
    }

    // Qwen3.x templates group consecutive tool results into one user turn with
    // `loop.previtem` / `loop.nextitem`. Without minijinja's
    // `adjacent_loop_items` feature both are undefined: a tool result followed
    // by anything failed to render (HTTP 500), and the first tool result lost
    // its `<|im_start|>user` header.
    #[test]
    fn tool_results_group_with_adjacent_loop_items() {
        let env = build_chat_env(concat!(
            "{%- for message in messages %}",
            "{%- if message.role == 'tool' %}",
            "{%- if loop.previtem and loop.previtem.role != 'tool' %}{{- '<|im_start|>user' }}{%- endif %}",
            "{{- '\\n<tool_response>' + message.content + '</tool_response>' }}",
            "{%- if not loop.last and loop.nextitem.role != 'tool' %}{{- '<|im_end|>\\n' }}",
            "{%- elif loop.last %}{{- '<|im_end|>\\n' }}{%- endif %}",
            "{%- else %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}",
            "{%- endif %}{%- endfor %}",
        ))
        .unwrap();
        let render = |msgs: &[ChatMessage]| {
            render_with_chat_env(&env, msgs, "", "", false, None, None).unwrap()
        };

        // A tool result followed by a user turn.
        let out = render(&[
            msg("user", "q"),
            msg("assistant", ""),
            msg("tool", "r1"),
            msg("user", "next"),
        ]);
        assert!(
            out.contains("<|im_start|>user\n<tool_response>r1</tool_response><|im_end|>\n<|im_start|>user\nnext"),
            "{out}"
        );

        // Two tool results in a row share one user turn.
        let out = render(&[
            msg("user", "q"),
            msg("assistant", ""),
            msg("tool", "r1"),
            msg("tool", "r2"),
        ]);
        assert!(
            out.ends_with("<|im_start|>user\n<tool_response>r1</tool_response>\n<tool_response>r2</tool_response><|im_end|>\n"),
            "{out}"
        );

        // Two tool rounds.
        let out = render(&[
            msg("user", "q"),
            msg("assistant", ""),
            msg("tool", "r1"),
            msg("assistant", ""),
            msg("tool", "r2"),
        ]);
        assert_eq!(
            out.matches("<|im_start|>user\n<tool_response>").count(),
            2,
            "{out}"
        );
    }

    // Proves the dsv4 chat fix at the render boundary: WITHOUT a template the
    // API degenerates an instruct model into a "role: content" join; WITH the
    // R1 template it emits the <｜User｜>/<｜Assistant｜> markers the model was
    // aligned on. Same messages through both paths — the diff is the fix.
    #[test]
    fn dsv4_chat_template_renders_r1_format_not_legacy_join() {
        let msgs = [
            msg("user", "What is 2+2?"),
            msg("assistant", "4"),
            msg("user", "And 3+3?"),
        ];

        // No template (a dsv4 export before the fix): generic formatter, no
        // R1 turn markers — the state that degrades instruct chat.
        let legacy = ChatPromptRenderer::new(&ChatTemplateConfig::default())
            .render(&msgs)
            .unwrap();
        assert!(
            !legacy.contains("<｜User｜>") && !legacy.contains("<｜Assistant｜>"),
            "legacy formatter must NOT emit R1 markers, got: {legacy}"
        );

        // With the R1 template + the model's real bos/eos tokens.
        let cfg = ChatTemplateConfig {
            template: Some(DSV4_CHAT_TEMPLATE.to_string()),
            bos_token: Some("<｜begin▁of▁sentence｜>".to_string()),
            eos_token: Some("<｜end▁of▁sentence｜>".to_string()),
        };
        let r1 = ChatPromptRenderer::new(&cfg).render(&msgs).unwrap();
        let want = "<｜begin▁of▁sentence｜><｜User｜>What is 2+2?<｜Assistant｜>4<｜end▁of▁sentence｜><｜User｜>And 3+3?<｜Assistant｜>";
        assert_eq!(r1, want, "R1 render mismatch");
    }

    // Proves the CLI's sparse-moe root-layout path (load_chat_template_config_at,
    // which the SparseMoe arm now uses) resolves the template the exporter
    // writes to the model root, and extracts bos/eos from the AddedToken object
    // shape dsv4's tokenizer_config uses.
    #[test]
    fn load_chat_template_at_reads_root_jinja_and_addedtoken_tokens() {
        let dir = std::env::temp_dir().join(format!("dsv4_tpl_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // dsv4 export layout: tokenizer_config.json with AddedToken bos/eos and
        // NO inline chat_template, plus a sibling chat_template.jinja.
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"add_bos_token":false,"bos_token":{"__type":"AddedToken","content":"<｜begin▁of▁sentence｜>"},"eos_token":{"__type":"AddedToken","content":"<｜end▁of▁sentence｜>"}}"#,
        )
        .unwrap();
        std::fs::write(dir.join("chat_template.jinja"), DSV4_CHAT_TEMPLATE).unwrap();

        let cfg = load_chat_template_config_at(&dir);
        assert!(cfg.template.is_some(), "template must load from root jinja");
        assert_eq!(cfg.bos_token.as_deref(), Some("<｜begin▁of▁sentence｜>"));
        assert_eq!(cfg.eos_token.as_deref(), Some("<｜end▁of▁sentence｜>"));

        // ...and it renders end-to-end through the same public renderer.
        let out = ChatPromptRenderer::new(&cfg)
            .render(&[msg("user", "hi")])
            .unwrap();
        assert_eq!(out, "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜>");

        let _ = std::fs::remove_dir_all(&dir);
    }

    async fn make_app() -> Router {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        make_router(Arc::new(runner), "mock-model")
    }

    async fn make_decision_app() -> Router {
        make_decision_app_full(1000, 4000, None).await
    }

    async fn make_decision_app_with(max_tokens: usize, max_total_tokens: usize) -> Router {
        make_decision_app_full(max_tokens, max_total_tokens, None).await
    }

    /// The word-level Kev test tokenizer with the mock engine's sentinel words.
    fn kev_test_tokenizer() -> tokenizers::Tokenizer {
        let words = [
            "[unk]",
            "<|fim_prefix|>",
            "<|fim_middle|>",
            "<|box_start|>",
            "<|box_end|>",
            "<|fim_suffix|>",
        ];
        let mut vocab: std::collections::HashMap<String, u32> = words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.to_string(), i as u32))
            .collect();
        // The mock engine's decision sentinels: a failed task, non-finite logits (NaN, +inf,
        // -inf), an evicted snapshot (`require_warm`) and a prefix the cache cannot hold
        // (`needs_snapshot`).
        use cascadia_engine_mock as mock;
        vocab.insert("__engine_error__".into(), mock::DECISION_FAIL_ID);
        vocab.insert("__non_finite__".into(), mock::DECISION_NON_FINITE_ID);
        vocab.insert("__evicted__".into(), mock::DECISION_EVICTED_ID);
        vocab.insert("__uncacheable__".into(), mock::DECISION_UNCACHEABLE_ID);
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[unk]".into())
            .build()
            .unwrap();
        let mut tok = tokenizers::Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::whitespace::WhitespaceSplit,
        ));
        tok.add_special_tokens(
            &words[1..]
                .iter()
                .map(|w| tokenizers::AddedToken::from(w.to_string(), true))
                .collect::<Vec<_>>(),
        );
        tok
    }

    async fn make_decision_app_full(
        max_tokens: usize,
        max_total_tokens: usize,
        dump: Option<(std::path::PathBuf, Option<u64>)>,
    ) -> Router {
        let tok = kev_test_tokenizer();
        let codec = decisions::kev::KevCodec::new(
            tok,
            decisions::profile::KevProfile { temperature: 1.0 },
            max_tokens,
            max_total_tokens,
        )
        .unwrap();
        decision_app_with_codec(
            Box::new(codec),
            max_tokens,
            max_total_tokens,
            dump,
            Arc::new(ApiStats::default()),
        )
        .await
    }

    /// A mock-engine router serving decisions through `codec` (any family).
    async fn decision_app_with_codec(
        codec: Box<dyn decisions::Codec>,
        max_tokens: usize,
        max_total_tokens: usize,
        dump: Option<(std::path::PathBuf, Option<u64>)>,
        stats: Arc<ApiStats>,
    ) -> Router {
        decision_app_on(
            Box::new(MockBuilder::new()),
            decisions::profile::Family::Kev,
            codec,
            max_tokens,
            max_total_tokens,
            dump,
            stats,
        )
        .await
    }

    /// [`decision_app_with_codec`] on any engine, with the service's `family`.
    async fn decision_app_on(
        builder: Box<dyn cascadia_engine::Builder>,
        family: decisions::profile::Family,
        codec: Box<dyn decisions::Codec>,
        max_tokens: usize,
        max_total_tokens: usize,
        dump: Option<(std::path::PathBuf, Option<u64>)>,
        stats: Arc<ApiStats>,
    ) -> Router {
        let runner = Runner::new(builder);
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            decisions: Some(Arc::new(decisions::DecisionService {
                family,
                codec,
                max_tokens,
                max_total_tokens,
                max_questions: 32,
                prefix_reuse: true,
                encode_slots: decisions::default_encode_slots(),
            })),
            decision_dump: dump.as_ref().map(|d| d.0.clone()),
            decision_dump_max_bytes: dump.and_then(|d| d.1),
            max_body_bytes: 1 << 20,
            ..Config::default()
        };
        make_router_with_stats(Arc::new(runner), "mock-model", cfg, stats)
    }

    /// Raw JSON text: `serde_json::json!` sorts object keys, which would hide question-order bugs.
    async fn post_decisions(app: Router, payload: &str) -> (StatusCode, Value, String) {
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/systemone")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_owned()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 65536).await.unwrap();
        let text = String::from_utf8_lossy(&body).into_owned();
        (
            status,
            serde_json::from_slice(&body).unwrap_or(Value::Null),
            text,
        )
    }

    /// POST to the OpenAI-format route `/v1/decisions` (raw JSON text, like `post_decisions`).
    async fn post_openai(app: Router, payload: &str) -> (StatusCode, Value) {
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/decisions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_owned()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 65536).await.unwrap();
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    }

    /// The Kev service `make_decision_app_with` serves, for driving the core without a router.
    fn kev_service(max_tokens: usize, max_total_tokens: usize) -> Arc<decisions::DecisionService> {
        let codec = decisions::kev::KevCodec::new(
            kev_test_tokenizer(),
            decisions::profile::KevProfile { temperature: 1.0 },
            max_tokens,
            max_total_tokens,
        )
        .unwrap();
        Arc::new(decisions::DecisionService {
            family: decisions::profile::Family::Kev,
            codec: Box::new(codec),
            max_tokens,
            max_total_tokens,
            max_questions: 32,
            prefix_reuse: true,
            encode_slots: decisions::default_encode_slots(),
        })
    }

    /// An embedder's pass runner, not the OSS `Runner`: answers every pass with the mock engine's
    /// logits (`[0, -1, ...]`) and prompt count, or fails it, and records each pass's length.
    struct FakePasses {
        fail: bool,
        prompts: std::sync::Mutex<Vec<usize>>,
    }

    impl FakePasses {
        fn new(fail: bool) -> Self {
            Self {
                fail,
                prompts: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait::async_trait]
    impl decisions::PassRunner for FakePasses {
        async fn run_pass(
            &self,
            task: GenerationTask,
        ) -> Result<futures::stream::BoxStream<'static, Chunk>, cascadia_engine::EngineError>
        {
            let d = task.decision.expect("a decision pass");
            self.prompts.lock().unwrap().push(d.prompt_ids.len());
            let last = if self.fail {
                Chunk::error(task.task_id.clone(), "fake engine failure")
            } else {
                Chunk::final_marker(task.task_id.clone(), "")
                    .with_prompt_tokens(d.prompt_ids.len() as u32)
                    .with_decision_logits((0..d.head.output_len()).map(|i| -(i as f32)).collect())
            };
            // A non-final chunk first: the core reads the stream to its end.
            let first = Chunk::token(task.task_id, 0, "");
            Ok(futures::stream::iter([first, last]).boxed())
        }
    }

    async fn evaluate_fake(
        svc: &Arc<decisions::DecisionService>,
        permits: usize,
        runner: &FakePasses,
        req: &decisions::schema::DecisionRequest,
    ) -> Result<
        (indexmap::IndexMap<String, decisions::schema::Answer>, u64),
        decisions::DecisionError,
    > {
        let permits = Arc::new(Semaphore::new(permits));
        let ctx = decisions::DecisionContext {
            service: svc,
            permits: &permits,
            dump: None,
            runner,
            stats: None,
        };
        decisions::evaluate_with(&ctx, req).await
    }

    /// The embedder seam: `evaluate_with` on a fake pass runner (no OSS `Runner`, no stats, no
    /// dump) answers exactly as `/v1/systemone` does on the mock engine, and `systemone_body`
    /// renders the same bytes.
    #[tokio::test]
    async fn evaluate_with_on_an_embedders_pass_runner_matches_the_route() {
        let so = r#"{"model": "m", "state": "a b", "questions": {
            "team": {"type": "choice", "instructions": "who", "criteria": {"billing": "x", "tech": "y"}},
            "urgent": {"type": "noul"},
            "sev": {"type": "score", "criteria": ["lo", "mid", "hi"]}}}"#;
        let req: decisions::schema::DecisionRequest = serde_json::from_str(so).unwrap();
        let runner = FakePasses::new(false);
        let (answers, input_tokens) = evaluate_fake(&kev_service(1000, 4000), 1, &runner, &req)
            .await
            .unwrap();
        let prompts = runner.prompts.lock().unwrap().clone();
        assert_eq!(prompts.len(), 3, "one Kev pass per question");
        assert_eq!(input_tokens, prompts.iter().sum::<usize>() as u64);
        assert_eq!(
            answers.keys().map(String::as_str).collect::<Vec<_>>(),
            ["team", "urgent", "sev"]
        );
        // mock logits [0, -1, ...] => the first option wins
        assert_eq!(
            serde_json::to_value(&answers["team"]).unwrap()["choice"],
            "billing"
        );
        let (status, _, text) = post_decisions(make_decision_app().await, so).await;
        assert_eq!(status, StatusCode::OK);
        let body = decisions::systemone_body("mock-model", answers, input_tokens);
        assert_eq!(serde_json::to_string(&body).unwrap(), text);
    }

    /// The rendering helpers are what the routes return, for each error class: not served (501),
    /// capacity (503), validation (400) and an engine failure (503), in both formats.
    #[tokio::test]
    async fn decision_error_helpers_match_the_routes() {
        let svc = kev_service(1000, 4000);
        let ok = r#"{"model": "m", "state": "a b", "questions": {"u": {"type": "noul"}}}"#;
        let ok_oa = r#"{"input": "a b", "questions": [{"type": "predicate", "name": "u", "instructions": "x"}]}"#;
        let failing =
            r#"{"model": "m", "state": "__engine_error__", "questions": {"u": {"type": "noul"}}}"#;
        let failing_oa = r#"{"input": "__engine_error__", "questions": [{"type": "predicate", "name": "u", "instructions": "x"}]}"#;
        let empty = r#"{"model": "m", "state": "a b", "questions": {}}"#;
        let empty_oa = r#"{"input": "a b", "questions": []}"#;
        let so = |s: &str| serde_json::from_str::<decisions::schema::DecisionRequest>(s).unwrap();
        let oa = |s: &str| {
            decisions::openai::to_internal(&decisions::openai::parse_request(s).unwrap())
                .unwrap()
                .0
        };

        // Each error as the core returns it to an embedder, on the fake runner.
        let capacity = evaluate_fake(&svc, 0, &FakePasses::new(false), &so(ok))
            .await
            .unwrap_err();
        let capacity_oa = evaluate_fake(&svc, 0, &FakePasses::new(false), &oa(ok_oa))
            .await
            .unwrap_err();
        let invalid = evaluate_fake(&svc, 1, &FakePasses::new(false), &so(empty))
            .await
            .unwrap_err();
        let invalid_oa = evaluate_fake(&svc, 1, &FakePasses::new(false), &oa(empty_oa))
            .await
            .unwrap_err();
        let engine = evaluate_fake(&svc, 1, &FakePasses::new(true), &so(ok))
            .await
            .unwrap_err();
        let engine_oa = evaluate_fake(&svc, 1, &FakePasses::new(true), &oa(ok_oa))
            .await
            .unwrap_err();
        assert_eq!(capacity.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
        assert!(
            matches!(engine, decisions::DecisionError::Engine(_)),
            "{engine:?}"
        );

        // ... and what the routes answer for the same request.
        let capacity_app = || async {
            let runner = Runner::new(Box::new(MockBuilder::new()));
            runner
                .start(
                    PeerLayout::single_stage(),
                    ShardSpec::single_stage("mock-model", "CPU"),
                )
                .await
                .unwrap();
            let cfg = Config {
                decisions: Some(kev_service(1000, 4000)),
                max_concurrent_decisions: 0,
                ..Config::default()
            };
            make_router_with_config(Arc::new(runner), "mock-model", cfg)
        };
        let not_served = decisions::DecisionError::NotServed;
        let cases = [
            (
                make_app().await,
                make_app().await,
                ok,
                ok_oa,
                &not_served,
                &not_served,
            ),
            (
                capacity_app().await,
                capacity_app().await,
                ok,
                ok_oa,
                &capacity,
                &capacity_oa,
            ),
            (
                make_decision_app().await,
                make_decision_app().await,
                empty,
                empty_oa,
                &invalid,
                &invalid_oa,
            ),
            (
                make_decision_app().await,
                make_decision_app().await,
                failing,
                failing_oa,
                &engine,
                &engine_oa,
            ),
        ];
        for (app, app_oa, body, body_oa, e, e_oa) in cases {
            let (status, text) =
                post_raw(app, "/v1/systemone", Some("application/json"), body).await;
            assert_eq!(
                json_bytes(decisions::systemone_error(e)),
                (status, text),
                "{body}"
            );
            let (status, text) =
                post_raw(app_oa, "/v1/decisions", Some("application/json"), body_oa).await;
            assert_eq!(
                json_bytes(decisions::openai_error(e_oa)),
                (status, text),
                "{body_oa}"
            );
        }
    }

    /// POST `body` to `uri` with `content_type`: the status and the body bytes as text, plus a
    /// check that the body is JSON exactly when the route says so.
    async fn post_raw(
        app: Router,
        uri: &str,
        content_type: Option<&str>,
        body: &str,
    ) -> (StatusCode, String) {
        let mut req = Request::builder().method("POST").uri(uri);
        if let Some(ct) = content_type {
            req = req.header("content-type", ct);
        }
        let response = app
            .oneshot(req.body(Body::from(body.to_owned())).unwrap())
            .await
            .unwrap();
        let status = response.status();
        let ct = response.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .to_owned();
        let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let json = serde_json::from_str::<Value>(&text).is_ok();
        assert_eq!(ct == "application/json", json, "{ct}: {text}");
        (status, text)
    }

    /// The bytes `Json(value)` sends.
    fn json_bytes((status, v): (StatusCode, Value)) -> (StatusCode, String) {
        (status, serde_json::to_string(&v).unwrap())
    }

    /// Raw-body parsing for embedders: for a malformed body, one that does not fit the schema and
    /// a valid one, `systemone_parse` / `openai_parse` give the route's status and bytes.
    #[tokio::test]
    async fn raw_body_parsers_match_the_routes() {
        // SystemOne: the extractor's syntax (400) and data (422) rejections, as text/plain.
        for body in [
            r#"{"model": "m", "#,
            r#"{"model": "m", "state": "s", "strategy": "vote", "questions": {"u": {"type": "noul"}}}"#,
            r#"{"model": "m", "state": "s", "questions": {"u": {"type": "maybe"}}}"#,
        ] {
            let route = post_raw(
                make_decision_app().await,
                "/v1/systemone",
                Some("application/json"),
                body,
            )
            .await;
            assert_ne!(route.0, StatusCode::OK, "{body}");
            assert_eq!(
                decisions::systemone_parse(body.as_bytes()).unwrap_err(),
                route,
                "{body}"
            );
        }
        // OpenAI: the extractor's syntax rejection in the envelope, then `parse_request`'s 400s.
        for body in [
            r#"{"input": "x", "#,
            r#"{"input": "x", "questions": [{"type": "rank", "name": "u", "instructions": "x"}]}"#,
            r#"{"input": "x", "input": "y", "questions": []}"#,
        ] {
            let route = post_raw(
                make_decision_app().await,
                "/v1/decisions",
                Some("application/json"),
                body,
            )
            .await;
            assert_ne!(route.0, StatusCode::OK, "{body}");
            assert_eq!(
                json_bytes(decisions::openai_parse(body.as_bytes()).unwrap_err()),
                route,
                "{body}"
            );
        }
        // Valid bodies: parsed, evaluated and rendered through the seam, the route's 200 bytes.
        let so = r#"{"model": "m", "state": "a b", "questions": {"u": {"type": "noul"}, "c": {"type": "choice", "criteria": {"x": "1", "y": "2"}}}}"#;
        let req = decisions::systemone_parse(so.as_bytes()).unwrap();
        let (answers, n) =
            evaluate_fake(&kev_service(1000, 4000), 1, &FakePasses::new(false), &req)
                .await
                .unwrap();
        let body = decisions::systemone_body("mock-model", answers, n);
        let route = post_raw(
            make_decision_app().await,
            "/v1/systemone",
            Some("application/json"),
            so,
        )
        .await;
        assert_eq!(
            (StatusCode::OK, serde_json::to_string(&body).unwrap()),
            route
        );
        let oa = r#"{"input": "a b", "questions": [{"type": "predicate", "name": "u", "instructions": "x"}, {"type": "choice", "name": "c", "instructions": "x", "choices": [{"value": 10000000000000000000000001}, {"value": "y"}]}]}"#;
        let (req, meta) =
            decisions::openai::to_internal(&decisions::openai_parse(oa.as_bytes()).unwrap())
                .unwrap();
        let (answers, n) =
            evaluate_fake(&kev_service(1000, 4000), 1, &FakePasses::new(false), &req)
                .await
                .unwrap();
        let mine =
            serde_json::to_string(&decisions::openai::to_openai(&answers, &meta, n).unwrap())
                .unwrap();
        let (status, route) = post_raw(
            make_decision_app().await,
            "/v1/decisions",
            Some("application/json"),
            oa,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        // The response id is fresh per response (`dec-` + 32 hex digits); the rest is the same bytes.
        let strip = |t: &str| t[t.find(r#""answers""#).unwrap()..].to_string();
        assert_eq!(strip(&mine), strip(&route));
        assert!(route.contains("10000000000000000000000001"), "{route}");
    }

    /// The rejections that come before the body is read, which an embedder's gateway owns: the
    /// texts docs/DECISIONS.md ("Embedding the decision core") quotes.
    #[tokio::test]
    async fn pre_parse_rejections_are_the_documented_ones() {
        let ok = r#"{"model": "m", "state": "a b", "questions": {"u": {"type": "noul"}}}"#;
        const CT: &str = "Expected request with `Content-Type: application/json`";
        const BIG: &str = "Failed to buffer the request body: length limit exceeded";
        let route = post_raw(make_decision_app().await, "/v1/systemone", None, ok).await;
        assert_eq!(route, (StatusCode::UNSUPPORTED_MEDIA_TYPE, CT.to_string()));
        let route = post_raw(
            make_decision_app().await,
            "/v1/decisions",
            Some("text/plain"),
            ok,
        )
        .await;
        assert_eq!(
            route,
            json_bytes(decisions::openai_envelope(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "invalid_request_error",
                CT.into()
            ))
        );
        // The decision test app's body limit is 1 MiB (`max_body_bytes`).
        let big = format!(
            r#"{{"model": "m", "state": "{}", "questions": {{}}}}"#,
            "x".repeat(1 << 20)
        );
        let route = post_raw(
            make_decision_app().await,
            "/v1/systemone",
            Some("application/json"),
            &big,
        )
        .await;
        assert_eq!(route, (StatusCode::PAYLOAD_TOO_LARGE, BIG.to_string()));
        let route = post_raw(
            make_decision_app().await,
            "/v1/decisions",
            Some("application/json"),
            &big,
        )
        .await;
        assert_eq!(
            route,
            json_bytes(decisions::openai_envelope(
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_request_error",
                BIG.into()
            ))
        );
    }

    #[tokio::test]
    async fn openai_decisions_route_answers_in_openai_shape() {
        let (status, v) = post_openai(
            make_decision_app().await,
            r#"{"model": "gpt-6-luna", "input": "I was charged twice for my order.",
            "questions": [{"type": "choice", "name": "department", "instructions": "Which department?",
              "choices": [{"value": "billing", "description": "Payments."}, {"value": "technical", "description": "Bugs."}]},
              {"type": "predicate", "name": "urgent", "instructions": "Urgent?"}]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["answers"][0]["type"], "choice");
        assert_eq!(v["answers"][0]["name"], "department");
        assert_eq!(v["answers"][0]["choice"], "billing");
        assert_eq!(v["answers"][0]["probabilities"][1]["value"], "technical");
        assert_eq!(v["answers"][1]["type"], "predicate");
        assert!(
            v["answers"][1]["probability"].as_f64().unwrap() < 0.5,
            "mock: first option (false) wins"
        );
    }

    #[tokio::test]
    async fn openai_errors_use_openai_error_shape() {
        let (status, v) = post_openai(
            make_decision_app().await,
            r#"{"input": "x", "questions": []}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"].is_string());
    }

    /// Every response carries a unique `id` and the `usage` the core computed.
    #[tokio::test]
    async fn openai_response_has_id_and_usage() {
        let oa = r#"{"input": "a b", "questions": [{"type": "predicate", "name": "u", "instructions": "x"}]}"#;
        let so = r#"{"model": "m", "state": "a b", "questions": {"u": {"type": "noul", "instructions": "x"}}}"#;
        let (status, a) = post_openai(make_decision_app().await, oa).await;
        assert_eq!(status, StatusCode::OK, "{a}");
        let (_, b) = post_openai(make_decision_app().await, oa).await;
        let id = a["id"].as_str().unwrap();
        assert!(id.starts_with("dec-"), "{id}");
        assert_ne!(a["id"], b["id"], "ids must be unique per response");
        let (_, s, _) = post_decisions(make_decision_app().await, so).await;
        let input = a["usage"]["input_tokens"].as_u64().unwrap();
        assert!(input > 0);
        assert_eq!(input, s["usage"]["input_tokens"].as_u64().unwrap());
        assert_eq!(a["usage"]["output_tokens"], 0);
        assert_eq!(a["usage"]["total_tokens"].as_u64(), Some(input));
    }

    /// A body the request schema rejects gets OpenAI's envelope, not the framework's 422 text.
    #[tokio::test]
    async fn openai_bad_content_parts_use_openai_error_shape() {
        let q = r#""questions": [{"type": "predicate", "name": "u", "instructions": "x"}]"#;
        let cases = [
            (
                format!(
                    r#"{{"input": [{{"role": "user", "content": [{{"type": "input_file", "file_id": "f"}}]}}], {q}}}"#
                ),
                "unsupported content part type 'input_file'",
            ),
            (
                format!(
                    r#"{{"input": [{{"role": "user", "content": [{{"type": "input_text"}}]}}], {q}}}"#
                ),
                r#"input_text parts need a string "text""#,
            ),
            (
                format!(
                    r#"{{"input": [{{"role": "user", "content": [{{"text": "x"}}]}}], {q}}}"#
                ),
                r#"every content part needs a "type""#,
            ),
            (
                format!(
                    r#"{{"input": [{{"role": "user", "content": [{{"type": 5, "text": "x"}}]}}], {q}}}"#
                ),
                r#"content part "type" must be a string"#,
            ),
            (
                format!(
                    r#"{{"input": [{{"role": "user", "content": [{{"type": "input_image"}}]}}], {q}}}"#
                ),
                r#"input_image parts need a string "image_url""#,
            ),
            // OpenAI's newer object form of `image_url` is not accepted (a string URL only).
            (
                format!(
                    r#"{{"input": [{{"role": "user", "content": [{{"type": "input_image", "image_url": {{"url": "https://x/y.png"}}}}]}}], {q}}}"#
                ),
                r#"input_image parts need a string "image_url""#,
            ),
            // an unknown question type and plain malformed JSON get the envelope too
            (
                r#"{"input": "x", "questions": [{"type": "rank", "name": "u", "instructions": "x"}]}"#
                    .to_string(),
                "rank",
            ),
            (r#"{"input": "x", "#.to_string(), "JSON"),
        ];
        for (body, needle) in cases {
            let (status, v) = post_openai(make_decision_app().await, &body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}: {v}");
            assert_eq!(v["error"]["type"], "invalid_request_error", "{body}: {v}");
            assert!(v["error"]["code"].is_null(), "{v}");
            let m = v["error"]["message"].as_str().unwrap();
            assert!(m.contains(needle), "{body}: {m}");
        }
        // the framework's other rejections keep their status, inside the envelope
        let big = format!(r#"{{"input": "{}", {q}}}"#, "x".repeat(2 << 20));
        let (status, v) = post_openai(make_decision_app().await, &big).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let response = make_decision_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/decisions")
                    .body(Body::from(format!(r#"{{"input": "x", {q}}}"#)))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        let body = to_bytes(response.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    /// A 30-digit integer and a 17-digit float survive both routes digit for digit
    /// (checked on the RAW body: `serde_json::Value` would round both through f64).
    #[tokio::test]
    async fn exact_numbers_on_both_routes() {
        let (big, f17) = ("123456789012345678901234567890", "0.18466034385487662");
        let oa = format!(
            r#"{{"input": "a b", "questions": [{{"type": "choice", "name": "c", "instructions": "x", "choices": [{{"value": {big}}}, {{"value": {f17}}}]}}]}}"#
        );
        let response = make_decision_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/decisions")
                    .header("content-type", "application/json")
                    .body(Body::from(oa))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 65536).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        // mock logits [0, -1, ...] ⇒ the first option wins
        assert!(text.contains(&format!(r#""choice":{big},"#)), "{text}");
        assert!(text.contains(&format!(r#""value":{big},"#)), "{text}");
        assert!(text.contains(&format!(r#""value":{f17},"#)), "{text}");
        let so = format!(
            r#"{{"model": "m", "state": {{"id": {big}, "f": {f17}}}, "questions": {{"s": {{"type": "score", "criteria": [{big}, {f17}]}}}}}}"#
        );
        let (status, v, text) = post_decisions(make_decision_app().await, &so).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        // Kev's legend is its rendered level text (Python `str()`), so every digit is there.
        assert!(
            text.contains(&format!(r#""legend":{{"0":"{big}","1":"{f17}"}}"#)),
            "{text}"
        );
    }

    /// A repeated top-level key is a 400 in OpenAI's envelope.
    #[tokio::test]
    async fn openai_duplicate_keys_are_400() {
        let (status, v) = post_openai(
            make_decision_app().await,
            r#"{"input": "x", "input": "y", "questions": [{"type": "predicate", "name": "u", "instructions": "x"}]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let m = v["error"]["message"].as_str().unwrap();
        assert!(m.contains("duplicate field `input`"), "{m}");
    }

    #[tokio::test]
    async fn openai_and_systemone_routes_agree() {
        let oa = r#"{"input": "a b", "questions": [{"type": "choice", "name": "team", "instructions": "who", "choices": [{"value": "billing", "description": "x"}, {"value": "tech", "description": "y"}]},
                    {"type": "score", "name": "sev", "instructions": "how", "levels": [{"label": "lo"}, {"label": "mid"}, {"label": "hi"}]}]}"#;
        let so = r#"{"model": "m", "state": "a b", "questions": {"team": {"type": "choice", "instructions": "who", "criteria": {"billing": "x", "tech": "y"}},
                    "sev": {"type": "score", "instructions": "how", "criteria": ["lo", "mid", "hi"]}}}"#;
        let (_, a) = post_openai(make_decision_app().await, oa).await;
        let (_, b, _) = post_decisions(make_decision_app().await, so).await;
        assert_eq!(
            a["answers"][0]["probabilities"][0]["probability"],
            b["answers"]["team"]["probabilities"]["billing"]
        );
        assert_eq!(a["answers"][1]["score"], b["answers"]["sev"]["score"]);
        assert_eq!(
            a["answers"][1]["confidence"],
            b["answers"]["sev"]["confidence"]
        );
    }

    #[tokio::test]
    async fn decisions_answer_every_question_in_order() {
        let (status, v, body) = post_decisions(
            make_decision_app().await,
            r#"{
            "model": "mock-model", "state": "a b",
            "questions": {
                "team": {"type": "choice", "instructions": "who", "criteria": {"billing": "x", "tech": "y"}},
                "urgent": {"type": "noul"},
                "sev": {"type": "score", "criteria": ["lo", "mid", "hi"]}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        // Order is checked on the RAW body: parsing into serde_json::Value sorts keys.
        let (t, u, s) = (
            body.find("\"team\"").unwrap(),
            body.find("\"urgent\"").unwrap(),
            body.find("\"sev\"").unwrap(),
        );
        assert!(t < u && u < s, "answers out of request order: {body}");
        // mock logits [0, -1, ...] ⇒ first option wins
        assert_eq!(v["answers"]["team"]["choice"], "billing");
        assert!(v["answers"]["urgent"]["noul"].as_f64().unwrap() < 0.5);
        assert_eq!(v["usage"]["output_tokens"], 0);
        assert!(v["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert_eq!(v["model"], "mock-model");
    }

    #[tokio::test]
    async fn decisions_on_a_chat_model_is_501() {
        let (status, _, _) = post_decisions(
            make_app().await,
            r#"{"model": "m", "state": "s", "questions": {"u": {"type": "noul"}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    }

    #[tokio::test]
    async fn decisions_validation_is_400() {
        let (status, v, _) = post_decisions(
            make_decision_app().await,
            r#"{"model": "m", "state": "s", "questions": {}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    }

    #[tokio::test]
    async fn decisions_over_the_total_token_budget_is_413() {
        // 32 passes of ~11 tokens > max_total_tokens = 40
        let qs: Vec<String> = (0..32)
            .map(|i| format!(r#""q{i}": {{"type": "noul"}}"#))
            .collect();
        let body = format!(
            r#"{{"model": "m", "state": "a b", "questions": {{{}}}}}"#,
            qs.join(",")
        );
        let app = make_decision_app_with(1000, 40).await;
        let (status, v, _) = post_decisions(app, &body).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
        // 32 passes of 11 tokens (<fim_prefix> a b + an 8-token branch) = 352: the prefill budget,
        // not the per-pass cap, is what rejects it. A 3-token prefix is under MIN_PREFIX_TOKENS,
        // which the engine never caches, so it is counted in every pass.
        assert_eq!(
            v["error"],
            "this request needs 352 prefill tokens; the per-request limit is 40"
        );
    }

    #[tokio::test]
    async fn kev_deeply_nested_state_is_413_before_the_indented_expansion() {
        // 120 nested arrays around 15,000 ones: ~30 KB of compact JSON, far under the byte
        // pre-check (400,000 x 8 = 3.2 MB), but Kev's `render` indents every leaf by up to 238 spaces,
        // ~3.6 MB of text. The render budget must refuse it before building that string.
        let depth = 120;
        let leaves = vec!["1"; 15_000].join(",");
        let state = format!("{}{leaves}{}", "[".repeat(depth), "]".repeat(depth));
        let body = format!(
            r#"{{"model": "m", "state": {state}, "questions": {{"u": {{"type": "noul"}}}}}}"#
        );
        assert!(body.len() < 1 << 20);
        let app = make_decision_app_with(100_000, 400_000).await;
        let (status, v, _) = post_decisions(app, &body).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
        assert_eq!(
            v["error"],
            "the rendered request text exceeds 3200000 bytes; the limit is 8 bytes per token of the 400000-token request budget"
        );
    }

    #[tokio::test]
    async fn kev_state_at_the_pass_cap_is_413() {
        // 10 state tokens + <fim_prefix> = 11 >= max_tokens 11: rejected right after the state is
        // tokenized, before it is cloned into any question's row.
        let state = ["a"; 10].join(" ");
        let body = format!(
            r#"{{"model": "m", "state": "{state}", "questions": {{"u": {{"type": "noul"}}}}}}"#
        );
        let app = make_decision_app_with(11, 1000).await;
        let (status, v, _) = post_decisions(app, &body).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
        assert_eq!(
            v["error"],
            "the state is 11 tokens; a decision pass is limited to 11"
        );
    }

    #[tokio::test]
    async fn decisions_dump_writes_one_line_per_pass() {
        let path = std::env::temp_dir().join(format!("decision-dump-{}.jsonl", std::process::id()));
        let _ = std::fs::remove_file(&path);
        // a pre-existing world-readable file must be tightened to 0600 at startup
        std::fs::write(&path, "").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        }
        let app = make_decision_app_full(1000, 4000, Some((path.clone(), None))).await;
        let (status, v, _) = post_decisions(
            app,
            r#"{"model": "m", "state": "a", "questions": {"u": {"type": "noul"}, "w": {"type": "noul"}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(
            lines.len(),
            2,
            "pre-existing empty file plus 2 appended lines"
        );
        assert_eq!(lines[0]["parts"][0][0], "u");
        assert!(lines[0]["readout"]["prompt_ids"].as_array().unwrap().len() > 2);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn decisions_dump_stops_appending_at_its_byte_cap() {
        // --decision-dump-max-bytes. A request's lines are written whole or not at
        // all, and the request itself is unaffected.
        let dir = std::env::temp_dir().join(format!("decision-dump-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let body = r#"{"model": "m", "state": "a", "questions": {"u": {"type": "noul"}, "w": {"type": "noul"}}}"#;
        let free = dir.join("free.jsonl");
        let app = make_decision_app_full(1000, 4000, Some((free.clone(), None))).await;
        assert_eq!(post_decisions(app, body).await.0, StatusCode::OK);
        let one = std::fs::metadata(&free).unwrap().len();
        assert!(one > 0);
        // Room for exactly one request's lines: the first is written, the second skipped.
        let capped = dir.join("capped.jsonl");
        let app = make_decision_app_full(1000, 4000, Some((capped.clone(), Some(one)))).await;
        assert_eq!(post_decisions(app.clone(), body).await.0, StatusCode::OK);
        assert_eq!(std::fs::metadata(&capped).unwrap().len(), one);
        assert_eq!(post_decisions(app, body).await.0, StatusCode::OK);
        assert_eq!(
            std::fs::metadata(&capped).unwrap().len(),
            one,
            "over the cap"
        );
        // Too small for even one request: nothing, not half a request.
        let tiny = dir.join("tiny.jsonl");
        let app = make_decision_app_full(1000, 4000, Some((tiny.clone(), Some(one - 1)))).await;
        assert_eq!(post_decisions(app, body).await.0, StatusCode::OK);
        assert_eq!(std::fs::metadata(&tiny).unwrap().len(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn decisions_dump_cap_latches_so_no_later_request_is_written() {
        // Once one request would pass the cap, no later request is
        // written, even one that would still fit: the file stays a prefix of the run.
        let dir = std::env::temp_dir().join(format!("decision-dump-latch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let small = r#"{"model": "m", "state": "a", "questions": {"u": {"type": "noul"}}}"#;
        let big = r#"{"model": "m", "state": "a", "questions": {"u": {"type": "noul"}, "w": {"type": "noul"}, "x": {"type": "noul"}}}"#;
        let probe = dir.join("probe.jsonl");
        let app = make_decision_app_full(1000, 4000, Some((probe.clone(), None))).await;
        assert_eq!(post_decisions(app, small).await.0, StatusCode::OK);
        let s = std::fs::metadata(&probe).unwrap().len();
        // Room for two small requests: small fits, big is skipped, and the next small (which
        // would fit) is not written either.
        let capped = dir.join("capped.jsonl");
        let app = make_decision_app_full(1000, 4000, Some((capped.clone(), Some(2 * s)))).await;
        assert_eq!(post_decisions(app.clone(), small).await.0, StatusCode::OK);
        assert_eq!(post_decisions(app.clone(), big).await.0, StatusCode::OK);
        assert_eq!(post_decisions(app, small).await.0, StatusCode::OK);
        assert_eq!(std::fs::metadata(&capped).unwrap().len(), s, "latched");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Accepts `room` bytes, then fails like a full disk; records truncations.
    struct FullDisk {
        data: Arc<std::sync::Mutex<Vec<u8>>>,
        room: usize,
    }

    impl std::io::Write for FullDisk {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let mut d = self.data.lock().unwrap();
            let n = buf.len().min(self.room.saturating_sub(d.len()));
            if n == 0 {
                return Err(std::io::Error::other("no space left on device"));
            }
            d.extend_from_slice(&buf[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl DumpSink for FullDisk {
        fn truncate_to(&mut self, len: u64) -> std::io::Result<()> {
            self.data.lock().unwrap().truncate(len as usize);
            Ok(())
        }
    }

    #[test]
    fn a_failed_dump_write_drops_its_torn_line_and_closes_the_dump() {
        // ENOSPC mid-request must not leave a torn line (parity_check parses every
        // line) nor a byte count short of the file. The dump stops at the first failure.
        let data = Arc::new(std::sync::Mutex::new(b"0123".to_vec()));
        let dump = DecisionDump::new(
            Box::new(FullDisk {
                data: data.clone(),
                room: 10,
            }),
            4,
            None,
        );
        assert!(dump.append(b"abc\n").is_ok());
        assert_eq!(&*data.lock().unwrap(), b"0123abc\n");
        assert!(!dump.is_closed());
        assert!(dump.append(b"defgh\n").is_err(), "only 2 of 6 bytes fit");
        assert_eq!(
            &*data.lock().unwrap(),
            b"0123abc\n",
            "the torn tail is dropped"
        );
        assert!(dump.is_closed());
        assert!(
            dump.append(b"x\n").is_ok(),
            "closed: nothing written, no error"
        );
        assert_eq!(&*data.lock().unwrap(), b"0123abc\n");
    }

    #[test]
    fn a_dump_that_cannot_drop_its_torn_tail_counts_it() {
        struct NoTruncate(FullDisk);
        impl std::io::Write for NoTruncate {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.write(buf)
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        impl DumpSink for NoTruncate {
            fn truncate_to(&mut self, _: u64) -> std::io::Result<()> {
                Err(std::io::Error::other("read-only"))
            }
        }
        let data = Arc::new(std::sync::Mutex::new(Vec::new()));
        let dump = DecisionDump::new(
            Box::new(NoTruncate(FullDisk {
                data: data.clone(),
                room: 3,
            })),
            0,
            Some(100),
        );
        assert!(dump.append(b"abcdef\n").is_err());
        assert_eq!(dump.bytes(), 3, "the bytes that reached the file");
        assert!(dump.is_closed());
    }

    #[tokio::test]
    // Holding the dump's lock across the awaits is the stalled disk this test simulates.
    #[allow(clippy::await_holding_lock)]
    async fn decisions_disconnect_keeps_the_permit_until_the_dump_write_ends() {
        // A client that leaves while its request waits on the dump must not free its
        // permit while the detached write still holds a request-sized clone.
        use std::sync::atomic::Ordering::SeqCst;
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let data = Arc::new(std::sync::Mutex::new(Vec::new()));
        let dump = Arc::new(DecisionDump::new(
            Box::new(FullDisk {
                data: data.clone(),
                room: usize::MAX,
            }),
            0,
            None,
        ));
        let cfg = Config {
            decisions: Some(Arc::new(decisions::DecisionService {
                family: decisions::profile::Family::Kev,
                codec: Box::new(
                    decisions::kev::KevCodec::new(
                        kev_test_tokenizer(),
                        decisions::profile::KevProfile { temperature: 1.0 },
                        1000,
                        4000,
                    )
                    .unwrap(),
                ),
                max_tokens: 1000,
                max_total_tokens: 4000,
                max_questions: 32,
                prefix_reuse: false,
                encode_slots: decisions::default_encode_slots(),
            })),
            max_concurrent_decisions: 1,
            ..Config::default()
        };
        let stats = Arc::new(ApiStats::default());
        let app = make_router_inner(
            Arc::new(runner),
            "mock-model",
            cfg,
            stats.clone(),
            Some(dump.clone()),
        );
        let body = r#"{"model": "m", "state": "s", "questions": {"u": {"type": "noul"}}}"#;
        // The disk stalls: the write waits on the dump's lock.
        let stall = dump.file.lock().unwrap();
        let first = tokio::spawn(app.clone().oneshot(systemone_request(body)));
        for _ in 0..200 {
            if Arc::strong_count(&dump) > 2 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        first.abort();
        let _ = first.await;
        // The orphaned write still holds the only permit: a new request is refused at once.
        let r = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            app.clone().oneshot(systemone_request(body)),
        )
        .await
        .expect("refused, not queued behind the stalled dump")
        .unwrap();
        assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(stats.requests_in_flight.load(SeqCst), 1);
        drop(stall);
        for _ in 0..200 {
            if stats.requests_in_flight.load(SeqCst) == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(stats.requests_in_flight.load(SeqCst), 0);
        assert!(
            !data.lock().unwrap().is_empty(),
            "the orphan's lines were written"
        );
        let r = app.oneshot(systemone_request(body)).await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
    }

    #[cfg(unix)]
    #[test]
    fn decisions_dump_refuses_fifos_and_hardlinks() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("decision-dump-kinds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // A FIFO: without O_NONBLOCK the open would block startup forever.
        let fifo = dir.join("fifo.jsonl");
        let c = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: a valid NUL-terminated path.
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        assert!(open_decision_dump(&fifo).is_err());
        // A hardlink to a file this account owns.
        let victim = dir.join("victim");
        std::fs::write(&victim, "keep").unwrap();
        std::fs::set_permissions(&victim, std::fs::Permissions::from_mode(0o644)).unwrap();
        let link = dir.join("dump.jsonl");
        std::fs::hard_link(&victim, &link).unwrap();
        let e = open_decision_dump(&link).unwrap_err();
        assert!(e.to_string().contains("hard links"), "{e}");
        assert_eq!(
            std::fs::metadata(&victim).unwrap().permissions().mode() & 0o777,
            0o644,
            "not chmodded"
        );
        // A fresh path is created 0600; reopening appends.
        let ok = dir.join("ok.jsonl");
        open_decision_dump(&ok).unwrap();
        assert_eq!(
            std::fs::metadata(&ok).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert!(open_decision_dump(&ok).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn decisions_dump_refuses_a_symlink_at_the_path() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("decision-dump-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("victim");
        std::fs::write(&target, "keep").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o644)).unwrap();
        let link = dir.join("dump.jsonl");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let runner = Arc::new(runner);
        let cfg = Config {
            decision_dump: Some(link.clone()),
            ..Config::default()
        };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            make_router_with_config(runner, "mock-model", cfg)
        }));
        let msg = match res {
            Ok(_) => panic!("a symlinked --decision-dump path was opened"),
            Err(e) => e.downcast_ref::<String>().cloned().unwrap_or_default(),
        };
        assert!(msg.starts_with("--decision-dump"), "{msg}");
        // The symlink target is untouched: not appended to, not chmodded.
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "keep");
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o644
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn decisions_oversized_state_is_rejected_before_tokenizing() {
        let big = "a ".repeat(4000 * 8);
        let body = format!(
            r#"{{"model": "m", "state": "{big}", "questions": {{"u": {{"type": "noul"}}}}}}"#
        );
        let (status, v, _) = post_decisions(make_decision_app_with(1000, 4000).await, &body).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        // The byte pre-check fired (64000 > 4000 x 8), not a token-count check after encoding.
        assert_eq!(v["error"], "state is 64000 bytes; the limit is 32000");
    }

    #[tokio::test]
    async fn decisions_engine_error_text_is_not_returned() {
        // the mock fails a task whose prompt_ids contain DECISION_FAIL_ID
        let (status, v, body) = post_decisions(
            make_decision_app().await,
            r#"{"model": "m", "state": "__engine_error__", "questions": {"u": {"type": "noul"}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert_eq!(v["error"], "decision engine error");
        assert!(!body.contains("mock"), "{body}");
    }

    #[tokio::test]
    async fn decisions_non_finite_logits_are_an_engine_error_not_a_200() {
        // the mock returns NaN/+inf/-inf logits for DECISION_NON_FINITE_ID; softmax of those is
        // NaN, which would serialise as `null` with a fabricated first-option answer
        for q in [
            r#"{"u": {"type": "noul"}}"#,
            r#"{"c": {"type": "choice", "criteria": {"a": "x", "b": "y", "c": "z"}}}"#,
        ] {
            let (status, v, body) = post_decisions(
                make_decision_app().await,
                &format!(r#"{{"model": "m", "state": "__non_finite__", "questions": {q}}}"#),
            )
            .await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{v}");
            assert_eq!(v["error"], "decision engine error");
            assert!(!body.contains("null"), "{body}");
        }
        // the OpenAI route maps the same core error into its own envelope
        let response = make_decision_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/decisions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        r#"{"input": "__non_finite__", "questions": [{"type": "predicate", "name": "u", "instructions": "x"}]}"#,
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["message"], "decision engine error");
        assert_eq!(v["error"]["type"], "server_error");
    }

    /// The Kev test codec with one probability replaced by `bad` (finite logits whose
    /// calibration overflowed, so the codec's softmax returned NaN or inf).
    struct NonFiniteProbCodec {
        inner: decisions::kev::KevCodec,
        bad: f64,
    }

    impl decisions::Codec for NonFiniteProbCodec {
        fn limits(&self) -> decisions::schema::Limits {
            self.inner.limits()
        }
        fn encode_until(
            &self,
            req: &decisions::schema::DecisionRequest,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> Result<Vec<decisions::Pass>, decisions::DecisionError> {
            self.inner.encode_until(req, cancel)
        }
        fn probabilities(
            &self,
            req: &decisions::schema::DecisionRequest,
            part: &decisions::PassPart,
            logits: &[f32],
        ) -> Vec<f64> {
            let mut p = self.inner.probabilities(req, part, logits);
            p[0] = self.bad;
            p
        }
    }

    async fn non_finite_prob_app(bad: f64) -> Router {
        let codec = decisions::kev::KevCodec::new(
            kev_test_tokenizer(),
            decisions::profile::KevProfile { temperature: 1.0 },
            1000,
            4000,
        )
        .unwrap();
        decision_app_with_codec(
            Box::new(NonFiniteProbCodec { inner: codec, bad }),
            1000,
            4000,
            None,
            Arc::new(ApiStats::default()),
        )
        .await
    }

    #[tokio::test]
    async fn decisions_non_finite_probabilities_are_an_engine_error_not_a_200() {
        // The logits are finite, but the codec's probabilities are not (a calibration that
        // overflowed `(l + b) / t`). Without a check they serialise as `null` in a 200.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let (status, v, body) = post_decisions(
                non_finite_prob_app(bad).await,
                r#"{"model": "m", "state": "s", "questions": {"u": {"type": "noul"}}}"#,
            )
            .await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{bad}: {v}");
            assert_eq!(v["error"], "decision engine error");
            assert!(!body.contains("null"), "{body}");
            let (status, v) = post_openai(
                non_finite_prob_app(bad).await,
                r#"{"input": "s", "questions": [{"type": "predicate", "name": "u", "instructions": "x"}]}"#,
            )
            .await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{bad}: {v}");
            assert_eq!(v["error"]["message"], "decision engine error");
            assert_eq!(v["error"]["type"], "server_error");
        }
        // the same app with finite probabilities still answers
        let (status, v, _) = post_decisions(
            non_finite_prob_app(0.25).await,
            r#"{"model": "m", "state": "s", "questions": {"u": {"type": "noul"}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    /// A codec whose first encode blocks until released (a slow tokenization), then records
    /// whether it saw the cancel flag. Every encode answers one noul question with a tiny
    /// pointer pass.
    struct GateCodec {
        started: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
        release: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        saw_cancel: Arc<std::sync::atomic::AtomicBool>,
        finished: Arc<std::sync::atomic::AtomicBool>,
    }

    impl decisions::Codec for GateCodec {
        fn limits(&self) -> decisions::schema::Limits {
            decisions::schema::Limits {
                max_questions: 32,
                max_options: 16,
                min_levels: 2,
                max_levels: 16,
                image_parts: false,
            }
        }
        fn encode_until(
            &self,
            req: &decisions::schema::DecisionRequest,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> Result<Vec<decisions::Pass>, decisions::DecisionError> {
            if let Some(tx) = self.started.lock().unwrap().take() {
                let _ = tx.send(());
                let rx = self.release.lock().unwrap().take().unwrap();
                let _ = rx.recv();
                self.saw_cancel.store(
                    cancel.load(std::sync::atomic::Ordering::SeqCst),
                    std::sync::atomic::Ordering::SeqCst,
                );
                self.finished
                    .store(true, std::sync::atomic::Ordering::SeqCst);
            }
            let qid = req.questions.keys().next().unwrap().clone();
            Ok(vec![decisions::Pass {
                readout: cascadia_types::DecisionReadout {
                    prompt_ids: vec![1, 2, 3, 4],
                    head: cascadia_types::ReadoutHead::Pointer {
                        decide_pos: 3,
                        option_pos: vec![1, 2],
                    },
                    cache_prefix: None,
                    require_warm: false,
                    needs_snapshot: false,
                },
                parts: vec![decisions::PassPart {
                    question_id: qid,
                    logits: 0..2,
                }],
            }])
        }
        fn probabilities(
            &self,
            _req: &decisions::schema::DecisionRequest,
            _part: &decisions::PassPart,
            logits: &[f32],
        ) -> Vec<f64> {
            decisions::softmax(&logits.iter().map(|&x| x as f64).collect::<Vec<_>>())
        }
    }

    /// Records how many encodes run at once (each holds the tokenizer for 50 ms).
    struct CountingCodec {
        inner: GateCodec,
        now: std::sync::atomic::AtomicUsize,
        max: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl decisions::Codec for CountingCodec {
        fn limits(&self) -> decisions::schema::Limits {
            self.inner.limits()
        }
        fn encode_until(
            &self,
            req: &decisions::schema::DecisionRequest,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> Result<Vec<decisions::Pass>, decisions::DecisionError> {
            use std::sync::atomic::Ordering::SeqCst;
            let n = self.now.fetch_add(1, SeqCst) + 1;
            self.max.fetch_max(n, SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(50));
            self.now.fetch_sub(1, SeqCst);
            self.inner.encode_until(req, cancel)
        }
        fn probabilities(
            &self,
            req: &decisions::schema::DecisionRequest,
            part: &decisions::PassPart,
            logits: &[f32],
        ) -> Vec<f64> {
            self.inner.probabilities(req, part, logits)
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn decision_encodes_are_bounded_by_their_own_slots_not_the_request_permits() {
        // 16 decision permits must not mean 16 concurrent tokenizer transients. Six
        // requests within the permits all answer, but at most `encode_slots` (2) encode at once.
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let max = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let codec = CountingCodec {
            inner: GateCodec {
                started: std::sync::Mutex::new(None),
                release: std::sync::Mutex::new(None),
                saw_cancel: Default::default(),
                finished: Default::default(),
            },
            now: Default::default(),
            max: max.clone(),
        };
        let cfg = Config {
            decisions: Some(Arc::new(decisions::DecisionService {
                family: decisions::profile::Family::Kev,
                codec: Box::new(codec),
                max_tokens: 1000,
                max_total_tokens: 4000,
                max_questions: 32,
                prefix_reuse: false,
                encode_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            })),
            max_concurrent_decisions: 16,
            ..Config::default()
        };
        let app = make_router_with_stats(
            Arc::new(runner),
            "mock-model",
            cfg,
            Arc::new(ApiStats::default()),
        );
        let body = r#"{"model": "m", "state": "s", "questions": {"u": {"type": "noul"}}}"#;
        let reqs: Vec<_> = (0..6)
            .map(|_| tokio::spawn(app.clone().oneshot(systemone_request(body))))
            .collect();
        for r in reqs {
            assert_eq!(r.await.unwrap().unwrap().status(), StatusCode::OK);
        }
        let seen = max.load(std::sync::atomic::Ordering::SeqCst);
        assert!((1..=2).contains(&seen), "{seen} encodes ran at once");
    }

    #[test]
    fn default_encode_slots_are_few() {
        let n = decisions::default_encode_slots().available_permits();
        assert!((1..=4).contains(&n), "{n}");
    }

    fn systemone_request(body: &str) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/systemone")
            .header("content-type", "application/json")
            .body(Body::from(body.to_owned()))
            .unwrap()
    }

    /// A router whose decision codec holds its first encode until `release` sends, so a test can
    /// keep one decision permit taken while it sends other requests.
    async fn gated_decision_app(
        max_concurrent_requests: usize,
        max_concurrent_decisions: usize,
    ) -> (
        Router,
        tokio::sync::oneshot::Receiver<()>,
        std::sync::mpsc::Sender<()>,
    ) {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let codec = GateCodec {
            started: std::sync::Mutex::new(Some(started_tx)),
            release: std::sync::Mutex::new(Some(release_rx)),
            saw_cancel: Default::default(),
            finished: Default::default(),
        };
        let cfg = Config {
            decisions: Some(Arc::new(decisions::DecisionService {
                family: decisions::profile::Family::Kev,
                codec: Box::new(codec),
                max_tokens: 1000,
                max_total_tokens: 4000,
                max_questions: 32,
                prefix_reuse: false,
                encode_slots: decisions::default_encode_slots(),
            })),
            max_concurrent_requests,
            max_concurrent_decisions,
            ..Config::default()
        };
        let app = make_router_with_stats(
            Arc::new(runner),
            "mock-model",
            cfg,
            Arc::new(ApiStats::default()),
        );
        (app, started_rx, release_tx)
    }

    fn chat_hello() -> serde_json::Value {
        serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": false,
        })
    }

    #[test]
    fn decision_pool_defaults_to_the_chat_pool_size() {
        let cfg = Config::default();
        assert_eq!(
            cfg.max_concurrent_decisions,
            DEFAULT_MAX_CONCURRENT_DECISIONS
        );
        assert_eq!(DEFAULT_MAX_CONCURRENT_DECISIONS, 16);
        assert_eq!(cfg.max_concurrent_requests, DEFAULT_MAX_CONCURRENT);
    }

    #[tokio::test]
    async fn a_full_decision_pool_refuses_decisions_but_not_chat() {
        let body = r#"{"model": "m", "state": "s", "questions": {"u": {"type": "noul"}}}"#;
        let (app, started, release) = gated_decision_app(1, 1).await;
        let first = tokio::spawn(app.clone().oneshot(systemone_request(body)));
        started.await.unwrap();
        // The one decision permit is held mid-encode: a second decision is refused at once, with
        // the same text as before.
        let (status, v, _) = post_decisions(app.clone(), body).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert_eq!(
            v["error"],
            "engine at capacity; retry after current requests complete"
        );
        // The chat pool's only permit is still free.
        let (status, v) = post_chat(app.clone(), chat_hello()).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        release.send(()).unwrap();
        let r = first.await.unwrap().unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let (status, v, _) = post_decisions(app, body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    #[tokio::test]
    async fn an_exhausted_chat_pool_does_not_refuse_decisions() {
        // A chat pool of zero is one that is always full.
        let body = r#"{"model": "m", "state": "s", "questions": {"u": {"type": "noul"}}}"#;
        let (app, _started, release) = gated_decision_app(0, 1).await;
        let (status, _) = post_chat(app.clone(), chat_hello()).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        // The gate holds only the first encode; release it up front so the decision runs.
        release.send(()).unwrap();
        let (status, v, _) = post_decisions(app, body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    #[tokio::test]
    async fn decisions_disconnect_keeps_the_permit_until_the_encode_ends() {
        // A client disconnect drops the request future but not its spawn_blocking encode.
        // The permit must stay held by the encode, or orphaned encodes pile up unbounded.
        use std::sync::atomic::Ordering::SeqCst;
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let saw_cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let codec = GateCodec {
            started: std::sync::Mutex::new(Some(started_tx)),
            release: std::sync::Mutex::new(Some(release_rx)),
            saw_cancel: saw_cancel.clone(),
            finished: finished.clone(),
        };
        let cfg = Config {
            decisions: Some(Arc::new(decisions::DecisionService {
                family: decisions::profile::Family::Kev,
                codec: Box::new(codec),
                max_tokens: 1000,
                max_total_tokens: 4000,
                max_questions: 32,
                prefix_reuse: false,
                encode_slots: decisions::default_encode_slots(),
            })),
            max_concurrent_decisions: 1,
            ..Config::default()
        };
        let stats = Arc::new(ApiStats::default());
        let app = make_router_with_stats(Arc::new(runner), "mock-model", cfg, stats.clone());
        let body = r#"{"model": "m", "state": "s", "questions": {"u": {"type": "noul"}}}"#;
        let first = tokio::spawn(app.clone().oneshot(systemone_request(body)));
        started_rx.await.unwrap();
        assert_eq!(stats.requests_in_flight.load(SeqCst), 1);
        assert_eq!(stats.requests_total.load(SeqCst), 1);
        // The client goes away mid-encode.
        first.abort();
        let _ = first.await;
        // The orphaned encode still holds the only permit: a new request is refused.
        let r = app.clone().oneshot(systemone_request(body)).await.unwrap();
        assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(stats.requests_in_flight.load(SeqCst), 1);
        release_tx.send(()).unwrap();
        for _ in 0..200 {
            if finished.load(SeqCst) && stats.requests_in_flight.load(SeqCst) == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            saw_cancel.load(SeqCst),
            "the encode was told the client left"
        );
        assert_eq!(stats.requests_in_flight.load(SeqCst), 0);
        let r = app.oneshot(systemone_request(body)).await.unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        assert_eq!(
            stats.requests_total.load(SeqCst),
            2,
            "the refusal is not a request"
        );
    }

    /// One noul pass with a probability vector one short: a codec bug must be a 503, not a panic
    /// or a silently truncated answer.
    struct ShortCodec(GateCodec);

    impl decisions::Codec for ShortCodec {
        fn limits(&self) -> decisions::schema::Limits {
            self.0.limits()
        }
        fn encode_until(
            &self,
            req: &decisions::schema::DecisionRequest,
            cancel: &std::sync::atomic::AtomicBool,
        ) -> Result<Vec<decisions::Pass>, decisions::DecisionError> {
            self.0.encode_until(req, cancel)
        }
        fn probabilities(
            &self,
            _req: &decisions::schema::DecisionRequest,
            _part: &decisions::PassPart,
            _logits: &[f32],
        ) -> Vec<f64> {
            vec![1.0]
        }
    }

    #[tokio::test]
    async fn decisions_probability_count_mismatch_is_a_503() {
        let codec = ShortCodec(GateCodec {
            started: std::sync::Mutex::new(None),
            release: std::sync::Mutex::new(None),
            saw_cancel: Default::default(),
            finished: Default::default(),
        });
        let app =
            decision_app_with_codec(Box::new(codec), 1000, 4000, None, Default::default()).await;
        let (status, v, _) = post_decisions(
            app,
            r#"{"model": "m", "state": "s", "questions": {"u": {"type": "noul"}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert_eq!(v["error"], "decision engine error");
    }

    #[tokio::test]
    async fn kev_pass_whose_snapshot_was_evicted_is_a_503_not_a_cold_reprefill() {
        // State of 21 tokens (<state> + 20), 3 noul passes of 29 (tail 8). Reuse work 45,
        // full work 87. Under a 60-token budget passes 2 and 3 must resume warm; the mock
        // reports their snapshot evicted, so the request is refused rather than re-prefilled.
        let state = format!("__evicted__{}", " a".repeat(19));
        let body = format!(
            r#"{{"model": "m", "state": "{state}", "questions": {{"a": {{"type": "noul"}}, "b": {{"type": "noul"}}, "c": {{"type": "noul"}}}}}}"#
        );
        let (status, v, _) = post_decisions(make_decision_app_with(1000, 60).await, &body).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert_eq!(
            v["error"],
            "engine at capacity; retry after current requests complete"
        );
        // On the discount at all, every later pass resumes: 66 used to let pass 2 run
        // cold; now the request fails at the first pass that misses its snapshot.
        let (status, v, _) = post_decisions(make_decision_app_with(1000, 66).await, &body).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        // A budget that covers every pass cold never asks for a warm resume.
        let (status, v, _) = post_decisions(make_decision_app_with(1000, 100).await, &body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["input_tokens"], 87);
    }

    #[tokio::test]
    async fn kev_prefix_the_cache_can_never_hold_is_a_413_not_a_retry() {
        // The engine refuses the FIRST pass (no prefill) when its cache can never hold
        // the shared prefix; the client is told the full need, not to retry.
        let state = format!("__uncacheable__{}", " a".repeat(19));
        let body = format!(
            r#"{{"model": "m", "state": "{state}", "questions": {{"a": {{"type": "noul"}}, "b": {{"type": "noul"}}, "c": {{"type": "noul"}}}}}}"#
        );
        let (status, v, _) = post_decisions(make_decision_app_with(1000, 60).await, &body).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
        assert_eq!(
            v["error"],
            "this request needs 87 prefill tokens without prefix reuse (the shared prefix cannot \
             fit the prefix cache); the per-request limit is 60"
        );
        // Within the budget in full: nothing is flagged, the cache is not needed.
        let (status, v, _) = post_decisions(make_decision_app_with(1000, 87).await, &body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    #[tokio::test]
    async fn kev_state_too_short_to_cache_is_budgeted_in_full() {
        // A 6-token prefix (<state> + 5) is under MIN_PREFIX_TOKENS, which the engine
        // never snapshots, so it earns no discount: 3 passes of 14 need 42, not 6 + 3 x 8 = 30.
        let body = r#"{"model": "m", "state": "x a a a a", "questions": {"a": {"type": "noul"}, "b": {"type": "noul"}, "c": {"type": "noul"}}}"#;
        let (status, v, _) = post_decisions(make_decision_app_with(1000, 30).await, body).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
        assert_eq!(
            v["error"],
            "this request needs 42 prefill tokens; the per-request limit is 30"
        );
        let (status, v, _) = post_decisions(make_decision_app_with(1000, 42).await, body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["input_tokens"], 42);
    }

    #[tokio::test]
    async fn kev_score_legend_is_the_rendered_level_text() {
        let (status, v, _) = post_decisions(
            make_decision_app().await,
            r#"{"model": "m", "state": "a", "questions": {"s": {"type": "score", "criteria": [{"name": "x"}, "lo"]}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(
            v["answers"]["s"]["legend"],
            serde_json::json!({"0": "name: x", "1": "lo"})
        );
    }

    /// One token per character (Clef span arithmetic stays checkable).
    fn char_tokenizer() -> tokenizers::Tokenizer {
        let mut vocab: std::collections::HashMap<String, u32> = (32u8..127)
            .map(|b| ((b as char).to_string(), b as u32))
            .collect();
        vocab.insert("\n".into(), 10);
        vocab.insert("[unk]".into(), 0);
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[unk]".into())
            .build()
            .unwrap();
        let mut t = tokenizers::Tokenizer::new(model);
        t.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::split::Split::new(
                tokenizers::pre_tokenizers::split::SplitPattern::Regex("".into()),
                tokenizers::SplitDelimiterBehavior::Isolated,
                false,
            )
            .unwrap(),
        ));
        t
    }

    async fn clef_app() -> Router {
        let codec = decisions::clef::ClefCodec::new(char_tokenizer(), 16384, None).unwrap();
        decision_app_with_codec(Box::new(codec), 16384, 65536, None, Default::default()).await
    }

    async fn jev_app() -> Router {
        let verbalizers: Vec<String> = [
            "false", "true", "0", "1", "2", "3", "4", "5", "A", "B", "C", "D",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let kinds = |v: [(&str, f64); 3]| v.into_iter().map(|(k, x)| (k.to_string(), x)).collect();
        let profile = decisions::profile::JevProfile {
            verbalizer_ids: (100..112).collect(),
            bias: vec![0.0; 12],
            verbalizers,
            slots: [("noul", [0, 2]), ("score", [2, 8]), ("choice", [8, 12])]
                .into_iter()
                .map(|(k, r)| (k.to_string(), r))
                .collect(),
            temperature: kinds([("noul", 1.0), ("score", 1.0), ("choice", 1.0)]),
            choice_labels: vec![],
            choice_label_ids: vec![],
            strategy: Default::default(),
        };
        let codec = decisions::jev::JevCodec::new(char_tokenizer(), profile)
            .unwrap()
            .with_pass_cap(4000);
        decision_app_with_codec(Box::new(codec), 4000, 16000, None, Default::default()).await
    }

    fn close(v: &Value, want: f64) -> bool {
        (v.as_f64().unwrap() - want).abs() < 1e-4
    }

    #[tokio::test]
    async fn clef_one_joint_pass_is_sliced_per_question_on_both_routes() {
        // One joint pass carries every option; the mock returns joint logits
        // -(i^2)/4 over all of them, so the choice gets [0, -0.25, -1] (sorted keys a, m, z) and
        // the noul [-2.25, -4] (Clef order true, false). The logits are not evenly spaced, so a
        // wrong per-question offset (every part read from 0, or the parts swapped) changes the
        // probabilities: the noul read at 0..2 would give 0.5622, not 0.852.
        let (status, v, body) = post_decisions(
            clef_app().await,
            r#"{"model": "m", "state": "S", "questions": {
              "c": {"type": "choice", "instructions": "Q", "criteria": {"z": "zz", "a": "aa", "m": "mm"}},
              "u": {"type": "noul", "instructions": "U"}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let c = &v["answers"]["c"];
        assert_eq!(c["choice"], "a");
        assert!(close(&c["probabilities"]["a"], 0.4658), "{c}");
        assert!(close(&c["probabilities"]["m"], 0.3628), "{c}");
        assert!(close(&c["probabilities"]["z"], 0.1714), "{c}");
        // reported in request order
        let (z, a) = (body.find("\"z\":").unwrap(), body.find("\"a\":").unwrap());
        assert!(z < a, "{body}");
        assert!(close(&v["answers"]["u"]["noul"], 0.852), "{v}");
        let (status, v) = post_openai(
            clef_app().await,
            r#"{"input": "S", "questions": [
              {"type": "choice", "name": "c", "instructions": "Q", "choices": [{"value": "z"}, {"value": "a"}, {"value": "m"}]},
              {"type": "predicate", "name": "u", "instructions": "U"}]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["answers"][0]["choice"], "a");
        assert_eq!(v["answers"][0]["probabilities"][0]["value"], "z");
        assert!(close(
            &v["answers"][0]["probabilities"][1]["probability"],
            0.4658
        ));
        assert!(close(&v["answers"][1]["probability"], 0.852), "{v}");
    }

    #[tokio::test]
    async fn jev_passes_answer_every_kind_on_both_routes() {
        // One verbalizer pass per question; mock logits -(i) over each pass's slots.
        let (status, v, _) = post_decisions(
            jev_app().await,
            r#"{"model": "m", "state": "S", "questions": {
              "u": {"type": "noul", "instructions": "U"},
              "c": {"type": "choice", "instructions": "Q", "criteria": {"x": "1", "y": "2", "w": "3"}},
              "s": {"type": "score", "instructions": "R", "criteria": ["a", "b", "c", "d"]}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        // noul slots [false, true] get [0, -1]
        assert!(close(&v["answers"]["u"]["noul"], 0.2689), "{v}");
        let c = &v["answers"]["c"];
        assert_eq!(c["choice"], "x");
        assert!(close(&c["probabilities"]["x"], 0.6652), "{c}");
        let s = &v["answers"]["s"];
        let probs = s["probabilities"].as_object().unwrap();
        assert_eq!(
            probs.len(),
            4,
            "6 JEV score slots rescaled onto 4 levels: {s}"
        );
        let total: f64 = probs.values().map(|p| p.as_f64().unwrap()).sum();
        assert!((total - 1.0).abs() < 1e-3, "{s}");
        assert_eq!(
            s["legend"],
            serde_json::json!({"0": "a", "1": "b", "2": "c", "3": "d"})
        );
        let (status, v) = post_openai(
            jev_app().await,
            r#"{"input": "S", "questions": [
              {"type": "predicate", "name": "u", "instructions": "U"},
              {"type": "choice", "name": "c", "instructions": "Q", "choices": [{"value": "x"}, {"value": "y"}, {"value": "w"}]},
              {"type": "score", "name": "s", "instructions": "R", "levels": [{"label": "a"}, {"label": "b"}, {"label": "c"}, {"label": "d"}]}]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert!(close(&v["answers"][0]["probability"], 0.2689), "{v}");
        assert_eq!(v["answers"][1]["choice"], "x");
        assert_eq!(
            v["answers"][2]["probabilities"].as_array().unwrap().len(),
            4,
            "{v}"
        );
    }

    #[tokio::test]
    async fn removed_system2_fields_are_ignored_like_any_unknown_field_on_both_routes() {
        // System 2 is gone. Its request fields are handled as the server before System 2
        // handled every unknown field (neither request schema denies unknown fields): ignored,
        // whatever their value. The answer is System 1's, with no `thinking` object.
        let questions = r#""questions": {
              "u": {"type": "noul", "instructions": "U"},
              "c": {"type": "choice", "instructions": "Q", "criteria": {"x": "1", "y": "2", "w": "3"}}}"#;
        let plain = format!(r#"{{"model": "m", "state": "S", {questions}}}"#);
        let (status, want, _) = post_decisions(jev_app().await, &plain).await;
        assert_eq!(status, StatusCode::OK, "{want}");
        for extra in [
            r#""thinking": "on", "threshold": 0.8, "think_budget": 64, "return_reasoning": true"#,
            r#""thinking": "auto""#,
            // values the System 2 validation refused (400) are ignored too
            r#""thinking": "bogus", "threshold": 7, "think_budget": 0, "return_reasoning": "x""#,
        ] {
            let body = format!(r#"{{"model": "m", "state": "S", {extra}, {questions}}}"#);
            let (status, v, text) = post_decisions(jev_app().await, &body).await;
            assert_eq!(status, StatusCode::OK, "{extra}: {v}");
            assert_eq!(v, want, "{extra}");
            assert!(!text.contains("thinking"), "{text}");
        }

        let oa_questions = r#""questions": [
              {"type": "predicate", "name": "u", "instructions": "U"},
              {"type": "choice", "name": "c", "instructions": "Q", "choices": [{"value": "x"}, {"value": "y"}, {"value": "w"}]}]"#;
        let (status, want) = post_openai(
            jev_app().await,
            &format!(r#"{{"input": "S", {oa_questions}}}"#),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{want}");
        let body = format!(
            r#"{{"input": "S", "thinking": "on", "threshold": 0.5, "think_budget": 9, "return_reasoning": true, {oa_questions}}}"#
        );
        let (status, v) = post_openai(jev_app().await, &body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["answers"], want["answers"]);
        assert_eq!(v["usage"], want["usage"]);
        assert_eq!(v["usage"]["output_tokens"], 0);
        assert!(v["answers"][0].get("thinking").is_none(), "{v}");
    }

    #[tokio::test]
    async fn jev_list_state_image_part_is_400_but_kev_reads_it_as_data() {
        // Only JEV reads list elements as message parts.
        let body = r#"{"model": "m", "state": [{"sku": 1, "image": "https://x/1.jpg"}], "questions": {"u": {"type": "noul"}}}"#;
        let (status, v, _) = post_decisions(jev_app().await, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(
            v["error"],
            "image parts in state are not supported (text-only server)"
        );
        let (status, v, _) = post_decisions(make_decision_app().await, body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let (status, v, _) = post_decisions(clef_app().await, body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    /// What a [`ScriptedEngine`] ran, and the logits it answers the next passes with.
    #[derive(Clone, Default)]
    struct Scripted {
        seen: Arc<std::sync::Mutex<Vec<cascadia_types::DecisionReadout>>>,
        logits: Arc<std::sync::Mutex<std::collections::VecDeque<Vec<f32>>>>,
    }

    impl Scripted {
        fn seen(&self) -> Vec<cascadia_types::DecisionReadout> {
            self.seen.lock().unwrap().clone()
        }
        fn head_ids(&self) -> Vec<Vec<u32>> {
            self.seen()
                .iter()
                .map(|r| match &r.head {
                    cascadia_types::ReadoutHead::Verbalizer { token_ids } => token_ids.clone(),
                    h => panic!("{h:?}"),
                })
                .collect()
        }
    }

    /// A decision engine that records every readout, in the order run, and answers each with the
    /// next queued logits (the mock's `-(i)` once the queue is empty).
    struct ScriptedEngine {
        s: Scripted,
        pending: std::collections::VecDeque<cascadia_types::GenerationTask>,
    }

    impl cascadia_engine::Engine for ScriptedEngine {
        fn warmup(&mut self) {}
        fn submit(
            &mut self,
            task: cascadia_types::GenerationTask,
        ) -> Result<(), cascadia_engine::EngineError> {
            self.pending.push_back(task);
            Ok(())
        }
        fn step(
            &mut self,
        ) -> Result<Vec<(cascadia_types::TaskId, Chunk)>, cascadia_engine::EngineError> {
            let Some(task) = self.pending.pop_front() else {
                return Ok(Vec::new());
            };
            let d = task.decision.clone().expect("decision tasks only");
            self.s.seen.lock().unwrap().push(d.clone());
            let n = d.head.output_len();
            let logits = self
                .s
                .logits
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| (0..n).map(|i| -(i as f32)).collect());
            let chunk = Chunk::final_marker(task.task_id.clone(), "")
                .with_prompt_tokens(d.prompt_ids.len() as u32)
                .with_finish_reason(cascadia_types::FinishReason::Stop)
                .with_decision_logits(logits);
            Ok(vec![(task.task_id, chunk)])
        }
    }

    struct ScriptedBuilder(Scripted);

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for ScriptedBuilder {
        async fn connect(
            &mut self,
            _peers: PeerLayout,
        ) -> Result<(), cascadia_engine::EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, cascadia_engine::EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(
            self: Box<Self>,
        ) -> Result<Box<dyn cascadia_engine::Engine>, cascadia_engine::EngineError> {
            Ok(Box::new(ScriptedEngine {
                s: self.0,
                pending: Default::default(),
            }))
        }
    }

    /// A JEV with 16 trained choice slots (A..P, ids 108..124) and the first `labels` choice
    /// labels of A..Z, AA..ZZ (ids 1000 + i past the trained ones), unit temperature, no bias.
    fn wide_jev_codec(
        labels: usize,
        strategy: decisions::profile::JevStrategy,
        max_total: usize,
    ) -> decisions::jev::JevCodec {
        let az: Vec<String> = ('A'..='Z').map(String::from).collect();
        let all: Vec<String> = az
            .iter()
            .cloned()
            .chain(
                az.iter()
                    .flat_map(|a| az.iter().map(move |b| format!("{a}{b}"))),
            )
            .take(256)
            .collect();
        let verbalizers: Vec<String> = ["false", "true", "0", "1", "2", "3", "4", "5"]
            .iter()
            .map(|s| s.to_string())
            .chain(all[..16].iter().cloned())
            .collect();
        let kinds = |v: [(&str, f64); 3]| v.into_iter().map(|(k, x)| (k.to_string(), x)).collect();
        let profile = decisions::profile::JevProfile {
            verbalizer_ids: (100..124).collect(),
            bias: vec![0.0; 24],
            verbalizers,
            slots: [("noul", [0, 2]), ("score", [2, 8]), ("choice", [8, 24])]
                .into_iter()
                .map(|(k, r)| (k.to_string(), r))
                .collect(),
            temperature: kinds([("noul", 1.0), ("score", 1.0), ("choice", 1.0)]),
            choice_labels: all[..labels].to_vec(),
            choice_label_ids: (0..labels as u32)
                .map(|i| if i < 16 { 108 + i } else { 1000 + i })
                .collect(),
            strategy,
        };
        decisions::jev::JevCodec::new(char_tokenizer(), profile)
            .unwrap()
            .with_pass_cap(4000)
            .with_total_cap(max_total)
    }

    async fn wide_jev_app(
        s: &Scripted,
        labels: usize,
        strategy: decisions::profile::JevStrategy,
        max_total: usize,
        dump: Option<std::path::PathBuf>,
    ) -> Router {
        decision_app_on(
            Box::new(ScriptedBuilder(s.clone())),
            decisions::profile::Family::Jev,
            Box::new(wide_jev_codec(labels, strategy, max_total)),
            4000,
            max_total,
            dump.map(|d| (d, None)),
            Default::default(),
        )
        .await
    }

    /// A `/v1/systemone` body: choice `q` over o0..o{n-1} (descriptions `d0`..), then a noul,
    /// with a top-level `strategy` unless it is empty.
    fn wide_body(n: usize, strategy: &str) -> String {
        let criteria: Vec<String> = (0..n).map(|i| format!(r#""o{i}": "d{i}""#)).collect();
        let strategy = match strategy {
            "" => String::new(),
            s => format!(r#""strategy": "{s}", "#),
        };
        format!(
            r#"{{"model": "m", "state": "S", {strategy}"questions": {{
              "q": {{"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {{{}}}}},
              "u": {{"type": "noul", "instructions": "U"}}}}}}"#,
            criteria.join(", ")
        )
    }

    /// The same question on `/v1/decisions`.
    fn wide_openai_body(n: usize, strategy: &str) -> String {
        let choices: Vec<String> = (0..n)
            .map(|i| format!(r#"{{"value": "o{i}", "description": "d{i}"}}"#))
            .collect();
        let strategy = match strategy {
            "" => String::new(),
            s => format!(r#""strategy": "{s}", "#),
        };
        format!(
            r#"{{"input": "S", {strategy}"questions": [
              {{"type": "choice", "name": "q", "instructions": "Which team should handle this ticket?", "choices": [{}]}},
              {{"type": "predicate", "name": "u", "instructions": "U"}}]}}"#,
            choices.join(", ")
        )
    }

    #[tokio::test]
    async fn jev_sixteen_options_are_unchanged_by_labels_and_strategy() {
        // Up to the trained slots nothing changes: the same passes and the same answers as a
        // profile without labels (today's behaviour), whatever the strategy asked for.
        use decisions::profile::JevStrategy;
        let old = Scripted::default();
        let (status, _, want) = post_decisions(
            wide_jev_app(&old, 0, JevStrategy::Single, 16000, None).await,
            &wide_body(16, ""),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{want}");
        let (_, want_oa) = post_openai(
            wide_jev_app(&Scripted::default(), 0, JevStrategy::Single, 16000, None).await,
            &wide_openai_body(16, ""),
        )
        .await;
        for s in ["", "auto", "single", "tournament", "permute"] {
            let wide = Scripted::default();
            let app = wide_jev_app(&wide, 256, JevStrategy::Tournament, 16000, None).await;
            let (status, _, got) = post_decisions(app, &wide_body(16, s)).await;
            assert_eq!(status, StatusCode::OK, "{got}");
            assert_eq!(got, want, "{s}: byte for byte");
            assert_eq!(wide.seen().len(), 2, "{s}: one pass per question");
            for (a, b) in wide.seen().iter().zip(old.seen()) {
                assert_eq!(a.prompt_ids, b.prompt_ids, "{s}");
                assert_eq!(a.head, b.head, "{s}");
            }
            let app = wide_jev_app(
                &Scripted::default(),
                256,
                JevStrategy::Tournament,
                16000,
                None,
            )
            .await;
            let (status, got_oa) = post_openai(app, &wide_openai_body(16, s)).await;
            assert_eq!(status, StatusCode::OK, "{got_oa}");
            assert_eq!(got_oa["answers"], want_oa["answers"], "{s}");
            assert_eq!(got_oa["usage"], want_oa["usage"], "{s}");
        }
    }

    /// ln(p), with -1e30 for p = 0 (finite: the handler refuses non-finite logits).
    fn ln_logits(p: &[f64]) -> Vec<f32> {
        p.iter()
            .map(|&x| if x == 0.0 { -1e30 } else { x.ln() as f32 })
            .collect()
    }

    #[tokio::test]
    async fn jev_twenty_option_tournament_runs_two_groups_then_a_final() {
        // The hand-computed tournament: group 0 ties options 2 and 5, group 1's winner is
        // 13, the final over 0..16 gives 2 → 0.5, 13 → 0.25, 5 and 0 → 0.125. With unit
        // temperature and no bias, logits ln(p) give exactly those passes.
        use decisions::profile::JevStrategy;
        let mut g0 = vec![0.05; 10];
        g0[2] = 0.3;
        g0[5] = 0.3;
        let mut g1 = vec![0.05; 10];
        g1[3] = 0.55;
        let mut fin = vec![0.0; 16];
        fin[2] = 0.5;
        fin[13] = 0.25;
        fin[5] = 0.125;
        fin[0] = 0.125;
        let mut want = vec![0.0; 20];
        want[2] = 0.475;
        want[13] = 0.2375;
        want[5] = 0.11875;
        want[0] = 0.11875;
        for w in &mut want[16..] {
            *w = 0.0125;
        }
        for route in ["systemone", "openai"] {
            let s = Scripted::default();
            s.logits.lock().unwrap().extend([
                ln_logits(&g0),
                ln_logits(&g1),
                vec![0.0, -1.0], // the noul, run between the groups and the final
                ln_logits(&fin),
            ]);
            // The profile's default (single) is overridden by the request.
            let app = wide_jev_app(&s, 256, JevStrategy::Single, 16000, None).await;
            let probs: Vec<f64> = if route == "systemone" {
                let (status, v, _) = post_decisions(app, &wide_body(20, "tournament")).await;
                assert_eq!(status, StatusCode::OK, "{v}");
                let q = &v["answers"]["q"];
                assert_eq!(q["choice"], "o2");
                assert!(close(&q["confidence"], (0.475 - 0.05) / 0.95), "{q}");
                assert!(close(&v["answers"]["u"]["noul"], 0.2689), "{v}");
                let p = q["probabilities"].as_object().unwrap();
                let keys: Vec<&String> = p.keys().collect();
                assert_eq!(keys[0], "o0", "request order");
                (0..20)
                    .map(|i| p[&format!("o{i}")].as_f64().unwrap())
                    .collect()
            } else {
                let (status, v) = post_openai(app, &wide_openai_body(20, "tournament")).await;
                assert_eq!(status, StatusCode::OK, "{v}");
                assert_eq!(v["answers"][0]["choice"], "o2");
                v["answers"][0]["probabilities"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x["probability"].as_f64().unwrap())
                    .collect()
            };
            for (o, (got, w)) in probs.iter().zip(&want).enumerate() {
                assert!((got - w).abs() < 1e-4, "{route} option {o}: {got} vs {w}");
            }
            // Two group passes and the noul in round 1, then the final: 2 + 1 choice passes,
            // each on the trained slots.
            let ids = s.head_ids();
            assert_eq!(ids.len(), 4, "{route}");
            assert_eq!(ids[0], (108..118).collect::<Vec<u32>>());
            assert_eq!(ids[1], (108..118).collect::<Vec<u32>>());
            assert_eq!(ids[2], vec![100, 101]);
            assert_eq!(ids[3], (108..124).collect::<Vec<u32>>());
            let fin_text: String = s.seen()[3]
                .prompt_ids
                .iter()
                .map(|&i| i as u8 as char)
                .collect();
            assert!(
                fin_text.contains("\nA) o0: d0\n") && fin_text.contains("\nP) o15: d15\n"),
                "{fin_text}"
            );
        }
    }

    #[tokio::test]
    async fn jev_twenty_option_permute_and_single_pass_counts() {
        use decisions::profile::JevStrategy;
        let label_ids: Vec<u32> = (108..124).chain(1016..1020).collect();
        // permute: four passes over all 20 labels, and a distribution over all 20 options.
        let s = Scripted::default();
        let app = wide_jev_app(&s, 256, JevStrategy::Single, 16000, None).await;
        let (status, v, _) = post_decisions(app, &wide_body(20, "permute")).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let ids = s.head_ids();
        assert_eq!(ids.len(), 5, "4 permute passes and the noul");
        for (i, pass) in ids[..4].iter().enumerate() {
            assert_eq!(pass, &label_ids, "pass {i}");
        }
        // Each pass reads -(i) by position, so option o gets the mean of its four positions'
        // probabilities: serve_decide's permute combination of those passes.
        let codec = wide_jev_codec(256, JevStrategy::Single, 16000);
        let decisions::jev::ChoicePlan::Permute { orders } = codec.plan_choice(
            20,
            JevStrategy::Permute,
            "Which team should handle this ticket?",
        ) else {
            panic!()
        };
        let pass =
            codec.choice_pass_probabilities(&(0..20).map(|i| -(i as f32)).collect::<Vec<_>>());
        let want = decisions::jev::combine_permute(&orders, &vec![pass; 4]);
        let p = v["answers"]["q"]["probabilities"].as_object().unwrap();
        assert_eq!(p.len(), 20);
        for (o, w) in want.iter().enumerate() {
            assert!(close(&p[&format!("o{o}")], *w), "option {o}: {v}");
        }
        // single (the profile's default here): one pass with 20 label ids.
        let s = Scripted::default();
        let app = wide_jev_app(&s, 256, JevStrategy::Single, 16000, None).await;
        let (status, v, _) = post_decisions(app, &wide_body(20, "")).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let ids = s.head_ids();
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[0], label_ids);
        // mock logits -(i): the first option wins
        assert_eq!(v["answers"]["q"]["choice"], "o0");
    }

    #[tokio::test]
    async fn strategy_is_for_jev_only() {
        for app in [make_decision_app().await, clef_app().await] {
            let (status, v, _) = post_decisions(
                app,
                r#"{"model": "m", "state": "s", "strategy": "single", "questions": {"u": {"type": "noul"}}}"#,
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
            assert_eq!(v["error"], "strategy applies to JEV only");
        }
        let (status, v) = post_openai(
            make_decision_app().await,
            r#"{"input": "s", "strategy": "tournament", "questions": [{"type": "predicate", "name": "u", "instructions": "x"}]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(v["error"]["message"], "strategy applies to JEV only");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        // "auto" (and null) mean "the profile's default", which every family has.
        for strategy in [r#""auto""#, "null"] {
            for app in [make_decision_app().await, clef_app().await] {
                let (status, v, _) = post_decisions(
                    app,
                    &format!(
                        r#"{{"model": "m", "state": "s", "strategy": {strategy}, "questions": {{"u": {{"type": "noul"}}}}}}"#
                    ),
                )
                .await;
                assert_eq!(status, StatusCode::OK, "{v}");
            }
        }
        // Not a strategy at all: a schema error, like an unknown question type.
        let (status, v) = post_openai(
            jev_app().await,
            r#"{"input": "s", "strategy": "vote", "questions": [{"type": "predicate", "name": "u", "instructions": "x"}]}"#,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("unknown variant"),
            "{v}"
        );
        let (status, _, _) = post_decisions(
            jev_app().await,
            r#"{"model": "m", "state": "s", "strategy": "vote", "questions": {"u": {"type": "noul"}}}"#,
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test]
    async fn an_over_budget_tournament_is_413_before_any_engine_call() {
        // The final is counted as its worst case up front: a budget that covers round 1 but
        // not that final refuses the request with nothing run.
        use decisions::profile::JevStrategy;
        let body = wide_body(20, "tournament");
        let req: decisions::schema::DecisionRequest = serde_json::from_str(&body).unwrap();
        let (passes, reserve) = decisions::Codec::encode_rounds(
            &wide_jev_codec(256, JevStrategy::Single, usize::MAX),
            &req,
            &std::sync::atomic::AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(passes.len(), 3, "two groups and the noul");
        let round1: usize = passes.iter().map(|p| p.readout.prompt_ids.len()).sum();
        let s = Scripted::default();
        let app = wide_jev_app(&s, 256, JevStrategy::Single, round1 + reserve - 1, None).await;
        let (status, v, _) = post_decisions(app, &body).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
        assert!(
            v["error"]
                .as_str()
                .unwrap()
                .contains(&format!("{}", round1 + reserve)),
            "{v}"
        );
        assert!(s.seen().is_empty(), "no engine call");
        let s = Scripted::default();
        let app = wide_jev_app(&s, 256, JevStrategy::Single, round1 + reserve, None).await;
        let (status, v, _) = post_decisions(app, &body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(s.seen().len(), 4);
        // The real final fits its reserve.
        assert!(s.seen()[3].prompt_ids.len() <= reserve);
        let (status, v) = post_openai(
            wide_jev_app(
                &Scripted::default(),
                256,
                JevStrategy::Single,
                round1 + reserve - 1,
                None,
            )
            .await,
            &wide_openai_body(20, "tournament"),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
    }

    #[tokio::test]
    async fn dump_lines_of_jev_choice_passes_name_their_strategy_and_round() {
        use decisions::profile::JevStrategy;
        let path = std::env::temp_dir().join(format!(
            "decision-dump-wide-{}-{}.jsonl",
            std::process::id(),
            uuid::Uuid::new_v4().simple()
        ));
        let _ = std::fs::remove_file(&path);
        let app = wide_jev_app(
            &Scripted::default(),
            256,
            JevStrategy::Tournament,
            16000,
            Some(path.clone()),
        )
        .await;
        let (status, v, _) = post_decisions(app.clone(), &wide_body(20, "")).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let (status, v, _) = post_decisions(app, &wide_body(3, "")).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let lines: Vec<Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let tags: Vec<(Value, Value, Value)> = lines
            .iter()
            .map(|l| {
                (
                    l["parts"][0][0].clone(),
                    l["strategy"].clone(),
                    l["round"].clone(),
                )
            })
            .collect();
        let t = |q: &str, s: Option<&str>, r: Option<u64>| {
            (
                Value::from(q),
                s.map_or(Value::Null, Value::from),
                r.map_or(Value::Null, Value::from),
            )
        };
        assert_eq!(
            tags,
            [
                t("q", Some("tournament"), Some(1)),
                t("q", Some("tournament"), Some(1)),
                t("u", None, None),
                t("q", Some("tournament"), Some(2)),
                t("q", Some("native"), Some(1)),
                t("u", None, None),
            ]
        );
        // Every line keeps the shape the parity tools read.
        for l in &lines {
            assert!(
                l["readout"]["prompt_ids"].is_array() && l["parts"][0][2].is_u64(),
                "{l}"
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    /// A router whose model carries a (minimal) tools-capable chat template.
    /// Tool requests need one: without a template there is nothing that can
    /// render tool definitions, and the API refuses rather than answering as
    /// though none were sent.
    async fn make_tool_app() -> Router {
        make_template_app(
            "{% if tools %}{{ tools | tojson }}{% endif %}\
             {% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}",
        )
        .await
    }

    /// A mock router whose model carries chat template `template`.
    async fn make_template_app(template: &str) -> Router {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                template: Some(template.into()),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        make_router_with_config(Arc::new(runner), "mock-model", cfg)
    }

    /// A subprocess-style stream: final usage includes hidden thinking/tools;
    /// transport fragments deliberately contribute zero model-token counts.
    struct UsageTailEngine {
        text: String,
        fail: bool,
        pending: Option<cascadia_types::TaskId>,
    }

    impl cascadia_engine::Engine for UsageTailEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> cascadia_engine::EngineResult<()> {
            self.pending = Some(task.task_id);
            Ok(())
        }
        fn step(&mut self) -> cascadia_engine::EngineResult<Vec<(cascadia_types::TaskId, Chunk)>> {
            let Some(id) = self.pending.take() else {
                return Ok(Vec::new());
            };
            let final_chunk = if self.fail {
                Chunk::error(&id, "child failed before usage")
            } else {
                Chunk::final_marker(&id, "")
                    .with_n_tokens(0)
                    .with_prompt_tokens(42)
                    .with_completion_tokens(38)
            };
            Ok(vec![
                (id.clone(), Chunk::progress(id.clone())),
                (
                    id.clone(),
                    Chunk::token(&id, 0, &self.text).with_n_tokens(0),
                ),
                (id, final_chunk),
            ])
        }
    }

    struct UsageTailBuilder {
        text: String,
        fail: bool,
    }

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for UsageTailBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> cascadia_engine::EngineResult<()> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> cascadia_engine::EngineResult<cascadia_engine::LoadStream> {
            Ok(Box::pin(stream::empty()))
        }
        fn build(
            self: Box<Self>,
        ) -> cascadia_engine::EngineResult<Box<dyn cascadia_engine::Engine>> {
            Ok(Box::new(UsageTailEngine {
                text: self.text,
                fail: self.fail,
                pending: None,
            }))
        }
    }

    async fn usage_tail_app(tool: bool, fail: bool) -> (Router, Arc<ApiStats>) {
        let text = if tool {
            r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#
        } else {
            "visible answer"
        };
        let runner = Runner::new(Box::new(UsageTailBuilder {
            text: text.into(),
            fail,
        }));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let stats = Arc::new(ApiStats::default());
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        (
            make_router_with_stats(Arc::new(runner), "mock-model", cfg, stats.clone()),
            stats,
        )
    }

    #[tokio::test]
    async fn authoritative_usage_reaches_chat_legacy_tools_and_stats() {
        for (legacy, tool, streaming) in [
            (false, false, false),
            (false, false, true),
            (true, false, false),
            (true, false, true),
            (false, true, false),
            (false, true, true),
        ] {
            let (app, stats) = usage_tail_app(tool, false).await;
            let mut request = serde_json::json!({
                "model": "mock-model", "stream": streaming,
                "stream_options": {"include_usage": true},
            });
            if legacy {
                request["prompt"] = serde_json::json!("hi");
            } else {
                request["messages"] = serde_json::json!([{"role":"user","content":"hi"}]);
            }
            if tool {
                request["tools"] =
                    serde_json::json!([{"type":"function","function":{"name":"get_weather"}}]);
            }
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(if legacy {
                            "/v1/completions"
                        } else {
                            "/v1/chat/completions"
                        })
                        .header("content-type", "application/json")
                        .body(Body::from(request.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = to_bytes(response.into_body(), 65536).await.unwrap();
            let usage = if streaming {
                let body = String::from_utf8(bytes.to_vec()).unwrap();
                assert!(body.trim_end().ends_with("data: [DONE]"));
                let events: Vec<Value> = body
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|line| *line != "[DONE]")
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect();
                let tails: Vec<_> = events
                    .iter()
                    .filter(|event| event.get("usage").is_some())
                    .collect();
                assert_eq!(tails.len(), 1, "{body}");
                assert!(tails[0]["choices"].as_array().unwrap().is_empty());
                assert_eq!(events.last().unwrap()["usage"], tails[0]["usage"]);
                if tool {
                    assert!(body.contains("\"finish_reason\":\"tool_calls\""), "{body}");
                }
                tails[0]["usage"].clone()
            } else {
                let response: Value = serde_json::from_slice(&bytes).unwrap();
                if tool {
                    assert_eq!(response["choices"][0]["finish_reason"], "tool_calls");
                }
                response["usage"].clone()
            };
            assert_eq!(
                usage,
                serde_json::json!({"prompt_tokens":42,"completion_tokens":38,"total_tokens":80})
            );
            assert_eq!(stats.tokens_total.load(Ordering::Relaxed), 38);
        }
    }

    #[tokio::test]
    async fn failed_streams_never_emit_successful_usage_tail() {
        for (legacy, tool) in [(false, false), (true, false), (false, true)] {
            let (app, stats) = usage_tail_app(tool, true).await;
            let mut request = serde_json::json!({"model":"mock-model","stream":true,
                "stream_options":{"include_usage":true}});
            if legacy {
                request["prompt"] = serde_json::json!("hi");
            } else {
                request["messages"] = serde_json::json!([{"role":"user","content":"hi"}]);
            }
            if tool {
                request["tools"] =
                    serde_json::json!([{"type":"function","function":{"name":"get_weather"}}]);
            }
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(if legacy {
                            "/v1/completions"
                        } else {
                            "/v1/chat/completions"
                        })
                        .header("content-type", "application/json")
                        .body(Body::from(request.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let body = String::from_utf8(
                to_bytes(response.into_body(), 65536)
                    .await
                    .unwrap()
                    .to_vec(),
            )
            .unwrap();
            assert!(body.contains("\"object\":\"error\""), "{body}");
            assert!(!body.contains("\"usage\""), "{body}");
            assert_eq!(stats.tokens_total.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn streaming_stats_replace_not_add_lower_authoritative_total() {
        let stats = ApiStats::default();
        let completion = std::sync::atomic::AtomicU32::new(0);
        record_stream_tokens(
            &Chunk::token("t", 0, "partial").with_n_tokens(5),
            &stats,
            &completion,
        );
        record_stream_tokens(
            &Chunk::final_marker("t", "").with_completion_tokens(3),
            &stats,
            &completion,
        );
        assert_eq!(completion.load(Ordering::Relaxed), 3);
        assert_eq!(stats.tokens_total.load(Ordering::Relaxed), 3);
    }

    #[tokio::test]
    async fn render_failure_5xx_does_not_latch_readiness() {
        // A template that cannot render is a server-side fault worth a 5xx, but
        // it is raised before the engine is touched, so it says nothing about
        // pipeline health. Letting it flip `ready` drains a healthy node for
        // good: behind a load balancer gating on /health, the traffic that
        // would have produced the recovering 2xx never arrives.
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                // Renders only when tools are present — and then fails, because
                // there is no such filter. Tool-less requests still fall back to
                // the legacy formatter, which is why the request below sends one.
                template: Some("{% if tools %}{{ tools | no_such_filter }}{% endif %}".into()),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);

        let payload = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": {"name": "f", "parameters": {"type": "object"}}
            }],
            "stream": false,
        });
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::INTERNAL_SERVER_ERROR,
            "a render failure should stay a 5xx so operators see it"
        );

        let health = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            health.status(),
            StatusCode::OK,
            "a pre-engine 5xx must not latch readiness"
        );
    }

    #[tokio::test]
    async fn health_returns_ok() {
        let app = make_app().await;
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["status"], "ok");
    }

    #[tokio::test]
    async fn list_models_returns_configured_id() {
        let app = make_app().await;
        let response = app
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["data"][0]["id"], "mock-model");
    }

    #[tokio::test]
    async fn chat_completion_returns_assistant_message() {
        let app = make_app().await;
        let payload = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "alpha bravo charlie"}],
            "max_tokens": 2,
            "stream": false,
        });
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["object"], "chat.completion");
        assert_eq!(v["choices"][0]["message"]["role"], "assistant");
        // Mock yields words from the prompt; check non-empty content.
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(!content.is_empty(), "completion content was empty");
    }

    // Helper: POST a chat-completions request body, return (status, parsed JSON).
    async fn post_chat(app: Router, payload: serde_json::Value) -> (StatusCode, Value) {
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 16384).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        (status, v)
    }

    #[tokio::test]
    async fn finish_reason_length_when_max_tokens_hit() {
        // Mock echoes the prompt's words; with 5 words and max_tokens 2 it hits
        // the cap before exhausting the prompt → finish_reason "length".
        let (status, v) = post_chat(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "alpha bravo charlie delta echo"}],
                "max_tokens": 2,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["choices"][0]["finish_reason"], "length");
    }

    /// Posts a 5-word chat prompt with the given limit fields and asserts the
    /// mock stopped at `expected` tokens for `finish_reason`, with a body that
    /// matches the spec.
    async fn assert_chat_limit(limits: serde_json::Value, expected: u64, finish: &str) {
        let mut payload = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "alpha bravo charlie delta echo"}],
        });
        payload
            .as_object_mut()
            .unwrap()
            .extend(limits.as_object().unwrap().clone());
        let (status, v) = post_chat(make_app().await, payload).await;
        assert_eq!(status, StatusCode::OK, "{limits}: {v}");
        assert_eq!(v["usage"]["completion_tokens"], expected, "{limits}: {v}");
        assert_eq!(v["choices"][0]["finish_reason"], finish, "{limits}: {v}");
        crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
    }

    #[tokio::test]
    async fn max_completion_tokens_limits_chat_completion() {
        assert_chat_limit(serde_json::json!({"max_completion_tokens": 2}), 2, "length").await;
    }

    #[tokio::test]
    async fn max_tokens_still_limits_chat_completion() {
        assert_chat_limit(serde_json::json!({"max_tokens": 2}), 2, "length").await;
    }

    #[tokio::test]
    async fn max_completion_tokens_wins_over_max_tokens() {
        // The current field beats the deprecated one.
        assert_chat_limit(
            serde_json::json!({"max_tokens": 4, "max_completion_tokens": 2}),
            2,
            "length",
        )
        .await;
    }

    #[tokio::test]
    async fn null_token_limits_mean_unset() {
        // `null` is the same as omitting the field.
        assert_chat_limit(
            serde_json::json!({"max_tokens": 2, "max_completion_tokens": null}),
            2,
            "length",
        )
        .await;
        assert_chat_limit(
            serde_json::json!({"max_tokens": null, "max_completion_tokens": 2}),
            2,
            "length",
        )
        .await;
        // Both unset: the 5-word echo finishes well under the fallback limit.
        assert_chat_limit(
            serde_json::json!({"max_tokens": null, "max_completion_tokens": null}),
            5,
            "stop",
        )
        .await;
    }

    #[test]
    fn requested_max_tokens_prefers_max_completion_tokens() {
        let limit = |extra| chat_request(extra).requested_max_tokens();
        assert_eq!(limit(serde_json::json!({})), None);
        assert_eq!(limit(serde_json::json!({"max_tokens": 4})), Some(4));
        assert_eq!(
            limit(serde_json::json!({"max_completion_tokens": 2})),
            Some(2)
        );
        assert_eq!(
            limit(serde_json::json!({"max_tokens": 4, "max_completion_tokens": 2})),
            Some(2)
        );
    }

    #[tokio::test]
    async fn streaming_honours_max_completion_tokens() {
        let response = make_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "mock-model",
                            "messages": [{"role": "user", "content": "alpha bravo charlie delta echo"}],
                            "max_completion_tokens": 2,
                            "stream": true,
                            "stream_options": {"include_usage": true},
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 65536).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        let events = sse_events(&text);
        let content_frames = events
            .iter()
            .filter(|e| {
                e["choices"][0]["delta"]["content"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty())
            })
            .count();
        assert_eq!(content_frames, 2, "{text}");
        let usage = events
            .iter()
            .find(|e| e["usage"].is_object())
            .expect("usage frame");
        assert_eq!(usage["usage"]["completion_tokens"], 2, "{text}");
        let finish = events
            .iter()
            .find_map(|e| e["choices"][0]["finish_reason"].as_str())
            .expect("finish_reason frame");
        assert_eq!(finish, "length", "{text}");
    }

    // Response bodies must match the pinned OpenAI spec (see spec_schema.rs).

    #[tokio::test]
    async fn chat_completion_response_matches_openai_spec() {
        let (status, v) = post_chat(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "alpha bravo charlie"}],
                "max_tokens": 2,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
    }

    #[tokio::test]
    async fn completion_response_matches_openai_spec() {
        let response = make_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "mock-model",
                            "prompt": "alpha bravo charlie",
                            "max_tokens": 2,
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 16384).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        crate::spec_schema::assert_spec("CreateCompletionResponse", &v);
    }

    #[tokio::test]
    async fn list_models_response_matches_openai_spec() {
        let response = make_app()
            .await
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        crate::spec_schema::assert_spec("ListModelsResponse", &v);
    }

    #[tokio::test]
    async fn finish_reason_stop_when_prompt_exhausted() {
        // 2 words, generous cap → the mock exhausts the prompt → "stop".
        let (status, v) = post_chat(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "alpha bravo"}],
                "max_tokens": 64,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn stop_sequence_truncates_output() {
        // Full output would be "alpha bravo charlie delta "; stop ["charlie"]
        // trims it to "alpha bravo " and forces finish_reason "stop".
        let (status, v) = post_chat(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "alpha bravo charlie delta"}],
                "max_tokens": 64,
                "stop": "charlie",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(
            !content.contains("charlie"),
            "stop text not trimmed: {content:?}"
        );
        assert_eq!(content.trim(), "alpha bravo");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn full_sampling_param_set_is_accepted() {
        // Every new OpenAI field present + well-typed must parse (no 400).
        let (status, _v) = post_chat(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "alpha bravo"}],
                "max_tokens": 4,
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "seed": 1234,
                "stop": ["zzz", "qqq"],
                "frequency_penalty": 0.5,
                "presence_penalty": -0.25,
                "logprobs": true,
                "top_logprobs": 3,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn streaming_usage_emitted_when_requested() {
        let response = make_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "mock-model",
                            "messages": [{"role": "user", "content": "alpha bravo charlie"}],
                            "max_tokens": 8,
                            "stream": true,
                            "stream_options": {"include_usage": true},
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 65536).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(
            text.contains("\"usage\""),
            "no usage frame in stream: {text}"
        );
        assert!(text.contains("\"completion_tokens\""));
        assert!(text.trim_end().ends_with("data: [DONE]"));
    }

    async fn post_completions(app: Router, payload: serde_json::Value) -> (StatusCode, Value) {
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 16384).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        (status, v)
    }

    #[tokio::test]
    async fn completions_returns_text_completion() {
        // Mock echoes prompt words verbatim (no chat template applied).
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "prompt": "alpha bravo charlie",
                "max_tokens": 64,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["object"], "text_completion");
        let text = v["choices"][0]["text"].as_str().unwrap();
        assert_eq!(text.trim(), "alpha bravo charlie");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["completion_tokens"], 3);
    }

    #[tokio::test]
    async fn completions_echo_prepends_prompt() {
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "prompt": "alpha bravo",
                "max_tokens": 64,
                "echo": true,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        // echo prepends the raw prompt to the (prompt-stripped) continuation.
        let text = v["choices"][0]["text"].as_str().unwrap();
        assert!(text.starts_with("alpha bravo"), "echo missing: {text:?}");
    }

    #[tokio::test]
    async fn completions_streaming_emits_text_completion_and_done() {
        let response = make_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "mock-model",
                            "prompt": "alpha bravo charlie",
                            "max_tokens": 8,
                            "stream": true,
                            "stream_options": {"include_usage": true},
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 65536).await.unwrap();
        let text = String::from_utf8_lossy(&body);
        assert!(text.contains("\"text_completion\""), "wrong object: {text}");
        assert!(text.contains("\"text\""), "no text delta: {text}");
        assert!(text.contains("\"usage\""));
        assert!(text.trim_end().ends_with("data: [DONE]"));
    }

    #[tokio::test]
    async fn completions_multi_prompt_array_is_400() {
        let (status, _v) = post_completions(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "prompt": ["one", "two"],
                "max_tokens": 4,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn completions_honor_stop_and_finish_reason() {
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "prompt": "alpha bravo charlie delta",
                "max_tokens": 64,
                "stop": ["charlie"],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let text = v["choices"][0]["text"].as_str().unwrap();
        assert_eq!(text.trim(), "alpha bravo");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }

    #[tokio::test]
    async fn completions_finish_reason_length_when_capped() {
        // 5 prompt words, max_tokens 2 → hits the cap → "length" (the forked
        // finish_reason path must preserve length just like the chat path).
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "prompt": "alpha bravo charlie delta echo",
                "max_tokens": 2,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v["choices"][0]["finish_reason"], "length");
    }

    #[tokio::test]
    async fn completions_engine_error_returns_503() {
        // The mock fails a task whose prompt contains `__engine_error__`. The
        // forked non-streaming error branch must surface that as a 5xx, not a
        // 200 with empty text.
        let (status, _v) = post_completions(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "prompt": "__engine_error__",
                "max_tokens": 8,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn health_reflects_pipeline_and_recovers() {
        // /health must track the pipeline, not return a hardcoded 200: a
        // completion that fails 5xx (stand-in for a dropped peer link) degrades
        // it; a subsequent success recovers it. The `ready` flag is shared
        // across router clones (same AppState Arc), so sequential oneshots see
        // each other's effect.
        async fn health(app: Router) -> (StatusCode, Value) {
            let r = app
                .oneshot(
                    Request::builder()
                        .uri("/health")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            let st = r.status();
            let b = to_bytes(r.into_body(), 1024).await.unwrap();
            (st, serde_json::from_slice(&b).unwrap())
        }
        async fn chat(app: Router, content: String) -> StatusCode {
            let payload = serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": content}],
                "stream": false,
            });
            app.oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
            .status()
        }

        let app = make_app().await;
        // fresh → ready
        let (s, v) = health(app.clone()).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(v["status"], "ok");
        // a 5xx completion → degraded
        assert_eq!(
            chat(app.clone(), "__engine_error__".into()).await,
            StatusCode::SERVICE_UNAVAILABLE
        );
        let (s, v) = health(app.clone()).await;
        assert_eq!(
            s,
            StatusCode::SERVICE_UNAVAILABLE,
            "health degrades after a 5xx"
        );
        assert_eq!(v["status"], "degraded");
        // a successful completion → ready again
        assert_eq!(chat(app.clone(), "hello".into()).await, StatusCode::OK);
        let (s, _) = health(app.clone()).await;
        assert_eq!(s, StatusCode::OK, "health recovers after a success");
    }

    #[tokio::test]
    async fn empty_messages_returns_400_not_empty_200() {
        // Degenerate input (no messages → empty rendered prompt) is a client
        // error: reject with 400 at the API rather than admitting it to the
        // engine and returning a 200 with empty content.
        let app = make_app().await;
        let payload = serde_json::json!({
            "model": "mock-model",
            "messages": [],
            "stream": false,
        });
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn failed_task_returns_5xx_not_empty_200() {
        // C1 regression: a task the engine FAILS (here via the mock's
        // `__engine_error__` sentinel, standing in for a qwen36 handshake
        // NAK) must surface as a 5xx, not a 200 with empty content.
        let app = make_app().await;
        let payload = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "__engine_error__"}],
            "stream": false,
        });
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(
            v["error"].as_str().unwrap().contains("mock injected"),
            "5xx body should carry the engine's failure reason, got {v}"
        );
    }

    #[test]
    fn load_chat_template_falls_back_to_jinja_sibling() {
        // Gemma 3/4 (and recent Llama) ship the template as a sibling
        // chat_template.jinja file with no inline `chat_template` field in
        // tokenizer_config.json. The loader must pick up the .jinja file.
        let dir = std::env::temp_dir().join(format!("cascadia_g4_tmpl_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); // robust to leftover dirt (PID reuse)
        let tok = dir.join("tokenizer");
        std::fs::create_dir_all(&tok).unwrap();
        std::fs::write(
            tok.join("tokenizer_config.json"),
            r#"{"bos_token": "<bos>", "eos_token": {"content": "<eos>"}}"#,
        )
        .unwrap();
        std::fs::write(
            tok.join("chat_template.jinja"),
            "{%- macro greet() -%}hello{%- endmacro -%}{{ greet() }}",
        )
        .unwrap();
        let cfg = load_chat_template_config(&dir);
        std::fs::remove_dir_all(&dir).ok();
        assert!(
            cfg.template.as_deref().unwrap_or("").contains("macro"),
            "expected template loaded from chat_template.jinja"
        );
        assert_eq!(cfg.bos_token.as_deref(), Some("<bos>"));
        assert_eq!(cfg.eos_token.as_deref(), Some("<eos>"));
    }

    /// Gemma-style chat template for the macro/renderer tests.
    const MACRO_TEMPLATE: &str = "{%- macro turn(role, text) -%}<start_of_turn>{{ role }}\n\
                    {{ text }}<end_of_turn>\n{% endmacro -%}\
                    {{ bos_token }}{% for m in messages %}{{ turn(m.role, m.content) }}{% endfor %}\
                    {% if add_generation_prompt %}<start_of_turn>model\n{% endif %}";

    #[test]
    fn chat_env_supports_macro_templates() {
        // Guards the minijinja `macros` feature; without it Gemma-style
        // instruct templates fail to parse and silently fall back to legacy.
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let env = build_chat_env(MACRO_TEMPLATE).expect("macro-based template must parse");
        let out = render_with_chat_env(&env, &msgs, "<bos>", "<eos>", true, None, None)
            .expect("macro-based template must render");
        assert!(out.contains("<bos>"), "out={out}");
        assert!(out.contains("<start_of_turn>user"), "out={out}");
        assert!(out.contains("hi"), "out={out}");
        assert!(out.contains("<start_of_turn>model"), "out={out}");
    }

    #[test]
    fn renderer_opts_control_the_thinking_branch() {
        // GLM/Qwen3 hybrid-reasoning templates branch on `enable_thinking`.
        // `render_with_tools` must keep its historical thinking-on default;
        // `render_with_opts(.., false)` must take the off branch.
        const T: &str = "{% for m in messages %}{{ m.content }}{% endfor %}\
            {% if enable_thinking %}<think>{% else %}<think></think>{% endif %}";
        let cfg = ChatTemplateConfig {
            template: Some(T.into()),
            bos_token: None,
            eos_token: None,
        };
        let renderer = ChatPromptRenderer::new(&cfg);
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let on = renderer.render_with_tools(&msgs, None).unwrap();
        assert!(on.ends_with("<think>"), "thinking-on render: {on}");
        let off = renderer.render_with_opts(&msgs, None, false).unwrap();
        assert!(
            off.ends_with("<think></think>"),
            "thinking-off render: {off}"
        );
    }

    #[test]
    fn tool_call_arguments_render_as_object_for_hf_templates() {
        // Regression: HF tool templates (Qwen3 etc.) iterate `tool_call.arguments | items`,
        // which needs a JSON object. OpenAI ships `arguments` as a string; passing it through
        // verbatim makes minijinja error ("cannot convert value into pairs") and the whole
        // request silently falls back to the legacy `role: content` formatter.
        const T: &str = "{%- for m in messages -%}{%- if m.tool_calls -%}\
            {%- for tc in m.tool_calls -%}fn={{ tc.function.name }};\
            {%- for k, v in tc.function.arguments | items -%}{{ k }}={{ v }};{%- endfor -%}\
            {%- endfor -%}{%- endif -%}{%- endfor -%}";
        let msgs = [ChatMessage {
            role: "assistant".into(),
            content: String::new(),
            name: None,
            tool_calls: Some(vec![ToolCall {
                id: "call_1".into(),
                r#type: "function".into(),
                function: FunctionCall {
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Tokyo"}"#.into(),
                },
            }]),
            tool_call_id: None,
        }];
        let env = build_chat_env(T).expect("template parses");
        let out = render_with_chat_env(&env, &msgs, "<bos>", "<eos>", true, None, None)
            .expect("arguments|items must not fail the render");
        assert!(out.contains("fn=get_weather"), "out={out}");
        assert!(out.contains("city=Tokyo"), "out={out}");
    }

    #[test]
    fn chat_prompt_renderer_renders_then_falls_back() {
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];

        // Template present: renders through the parsed env (parsed once in `new`).
        let r = ChatPromptRenderer::new(&ChatTemplateConfig {
            template: Some(MACRO_TEMPLATE.into()),
            bos_token: Some("<bos>".into()),
            eos_token: Some("<eos>".into()),
        });
        let out = r.render(&msgs).unwrap();
        assert!(out.contains("<bos>"), "out={out}");
        assert!(out.contains("<start_of_turn>user"), "out={out}");

        // No template: falls back to the legacy formatter.
        let none = ChatPromptRenderer::new(&ChatTemplateConfig::default());
        assert_eq!(none.render(&msgs).unwrap(), render_prompt_legacy(&msgs));

        // Unparseable template is treated as absent → legacy fallback, not a panic.
        let broken = ChatPromptRenderer::new(&ChatTemplateConfig {
            template: Some("{% for %}".into()),
            bos_token: None,
            eos_token: None,
        });
        assert_eq!(broken.render(&msgs).unwrap(), render_prompt_legacy(&msgs));
    }

    #[test]
    fn empty_jinja_template_falls_back_to_none() {
        // A present-but-empty chat_template.jinja must not be treated as a
        // usable template — rendering through it would yield an empty prompt,
        // worse than the legacy formatter. The loader must return None so the
        // request falls back. Guards #115.
        let dir = std::env::temp_dir().join(format!("cascadia_g4_empty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir); // robust to leftover dirt (PID reuse)
        let tok = dir.join("tokenizer");
        std::fs::create_dir_all(&tok).unwrap();
        std::fs::write(
            tok.join("tokenizer_config.json"),
            r#"{"bos_token": "<bos>"}"#,
        )
        .unwrap();
        // whitespace-only — the worst case (passes a naive is_empty check)
        std::fs::write(tok.join("chat_template.jinja"), "   \n\t  ").unwrap();
        let cfg = load_chat_template_config(&dir);
        std::fs::remove_dir_all(&dir).ok();
        assert!(
            cfg.template.is_none(),
            "empty/whitespace chat_template.jinja must yield template=None, got {:?}",
            cfg.template
        );
    }

    #[test]
    fn request_accepts_tools_and_tool_choice() {
        let raw = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
            "tool_choice":"auto","tools":[{"type":"function","function":{"name":"get_weather",
            "description":"Get weather","parameters":{"type":"object",
            "properties":{"city":{"type":"string"}}}}}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(raw).unwrap();
        let tools = req.tools.expect("tools parse");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].r#type, "function");
        assert_eq!(tools[0].function["name"], "get_weather");
        assert_eq!(req.tool_choice.unwrap(), serde_json::json!("auto"));
    }

    #[test]
    fn message_accepts_null_content_and_tool_calls() {
        let raw = r#"{"role":"assistant","content":null,
            "tool_calls":[{"id":"call_abc","type":"function",
            "function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}"#;
        let m: ChatMessage = serde_json::from_str(raw).unwrap();
        assert!(m.content.is_empty(), "null content -> empty string");
        let calls = m.tool_calls.expect("tool_calls parse");
        assert_eq!(calls[0].id, "call_abc");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"Paris\"}");
    }

    #[test]
    fn message_accepts_tool_role_with_tool_call_id() {
        let raw = r#"{"role":"tool","content":"{\"temp_c\":18}",
            "tool_call_id":"call_abc","name":"get_weather"}"#;
        let m: ChatMessage = serde_json::from_str(raw).unwrap();
        assert_eq!(m.role, "tool");
        assert_eq!(m.tool_call_id.as_deref(), Some("call_abc"));
        assert_eq!(m.name.as_deref(), Some("get_weather"));
    }

    #[test]
    fn non_tool_choice_message_serializes_content_as_string() {
        let msg = ChatChoiceMessage {
            role: "assistant",
            content: Some("hi".into()),
            tool_calls: None,
            function_call: None,
        };
        let v = serde_json::to_value(&msg).unwrap();
        assert_eq!(v["content"], "hi");
        assert!(
            v.get("tool_calls").is_none(),
            "no tool_calls key on non-tool message"
        );
    }

    #[test]
    fn parse_llama_python_tag_single() {
        let calls = parse_tool_calls(
            "<|python_tag|>{\"name\":\"get_weather\",\"parameters\":{\"city\":\"Paris\"}}",
        )
        .expect("one");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap()
                ["city"],
            "Paris"
        );
        assert!(calls[0].id.starts_with("call_"));
        assert_eq!(calls[0].r#type, "function");
    }

    #[test]
    fn parse_bare_json_requires_tool_shape() {
        // M3(b): a plain JSON DATA answer with a stray `name` key (no marker, no
        // args/params) must NOT be misread as a tool call.
        assert!(parse_tool_calls(r#"{"name":"Alice","age":30}"#).is_none());
        assert!(parse_tool_calls(r#"[{"name":"Bob"}]"#).is_none());
        // A real bare Llama call (carries `parameters`, even `{}`) still parses.
        let calls = parse_tool_calls(r#"{"name":"get_weather","parameters":{"city":"Paris"}}"#)
            .expect("bare call");
        assert_eq!(calls[0].function.name, "get_weather");
        let calls = parse_tool_calls(r#"{"name":"ping","arguments":{}}"#).expect("bare empty-args");
        assert_eq!(calls[0].function.name, "ping");
        // The explicit <|python_tag|> marker stays lenient (no params needed).
        let calls = parse_tool_calls(r#"<|python_tag|>{"name":"now"}"#).expect("explicit no-arg");
        assert_eq!(calls[0].function.name, "now");
    }

    #[test]
    fn parse_qwen_hermes_single() {
        let calls = parse_tool_calls("<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>").expect("one");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap()
                ["city"],
            "Paris"
        );
    }

    #[test]
    fn parse_qwen3_xml_function_dialect() {
        // Qwen3.6-MoE emits the <function=NAME><parameter=K>V</parameter></function>
        // XML dialect inside <tool_call> (not the JSON Hermes form). Live rig: the MoE
        // produced exactly this, finish=stop because the parser didn't recognise it.
        let calls = parse_tool_calls(
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>",
        )
        .expect("one tool call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap()
                ["city"],
            "Paris"
        );
        assert!(calls[0].id.starts_with("call_"));
        assert_eq!(calls[0].r#type, "function");
    }

    #[test]
    fn parse_qwen3_xml_multi_param() {
        let calls = parse_tool_calls(
            "<tool_call><function=f><parameter=a>1</parameter><parameter=b>two</parameter></function></tool_call>",
        )
        .expect("one");
        let args = serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap();
        assert_eq!(args["a"], "1");
        assert_eq!(args["b"], "two");
    }

    #[test]
    fn parse_tool_call_arg_containing_close_tag() {
        // An argument value that literally contains "</tool_call>" must not
        // truncate the block (brace-balanced scan, not first-close-tag).
        let calls = parse_tool_calls(
            "<tool_call>{\"name\":\"echo\",\"arguments\":{\"text\":\"</tool_call> bye\"}}</tool_call>",
        )
        .expect("one call");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "echo");
        let args = serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap();
        assert_eq!(args["text"], "</tool_call> bye");
    }

    #[test]
    fn tool_call_drafted_before_think_close_is_not_parsed() {
        // A call drafted in the scratchpad while deliberating must not fire —
        // armed (thinking on).
        let buf = "<tool_call>{\"name\":\"get_weather\",\"arguments\":{}}</tool_call></think>no calls needed";
        assert!(parse_tool_calls(tool_call_scan_text(buf, true)).is_none());
    }

    #[test]
    fn tool_call_after_think_close_is_parsed() {
        let buf = "reasoning...</think><tool_call>{\"name\":\"get_weather\",\"arguments\":{}}</tool_call>";
        let calls = parse_tool_calls(tool_call_scan_text(buf, true)).expect("one");
        assert_eq!(calls[0].function.name, "get_weather");
    }

    #[test]
    fn only_tool_call_after_think_close_is_parsed_when_both_present() {
        let buf = "<tool_call>{\"name\":\"draft\",\"arguments\":{}}</tool_call></think><tool_call>{\"name\":\"real\",\"arguments\":{}}</tool_call>";
        let calls = parse_tool_calls(tool_call_scan_text(buf, true)).expect("one");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "real");
    }

    #[test]
    fn tool_call_with_no_think_close_is_parsed_unchanged() {
        // Non-reasoning models never emit `</think>`; behaviour must be unchanged.
        let buf = "<tool_call>{\"name\":\"get_weather\",\"arguments\":{}}</tool_call>";
        let calls = parse_tool_calls(tool_call_scan_text(buf, true)).expect("one");
        assert_eq!(calls[0].function.name, "get_weather");
    }

    #[test]
    fn tool_call_scan_starts_after_first_think_close_not_last() {
        // find, not rfind: the scan must resume right after the FIRST close.
        let buf =
            "</think>middle</think><tool_call>{\"name\":\"real\",\"arguments\":{}}</tool_call>";
        assert_eq!(
            tool_call_scan_text(buf, true),
            "middle</think><tool_call>{\"name\":\"real\",\"arguments\":{}}</tool_call>"
        );
    }

    // The regression the reviewer proved by execution: a REAL call whose own
    // arguments contain the literal "</think>" must not be dropped. Disarmed
    // (thinking off) is the exact case that was unbounded before — no
    // scratchpad exists, so scanning must be a no-op and the whole buffer
    // must reach `parse_tool_calls` unmodified.
    #[test]
    fn disarmed_scan_keeps_real_call_whose_argument_contains_think_close() {
        let buf = r#"<tool_call>{"name":"echo","arguments":{"text":"</think>"}}</tool_call>"#;
        let calls = parse_tool_calls(tool_call_scan_text(buf, false)).expect("one");
        assert_eq!(calls[0].function.name, "echo");
    }

    #[test]
    fn disarmed_scan_keeps_real_call_whose_argument_mentions_think_close_in_prose() {
        let buf =
            r#"<tool_call>{"name":"write","arguments":{"body":"strip </think> tags"}}</tool_call>"#;
        let calls = parse_tool_calls(tool_call_scan_text(buf, false)).expect("one");
        assert_eq!(calls[0].function.name, "write");
    }

    #[test]
    fn disarmed_scan_keeps_real_call_when_think_close_trails_it() {
        let buf = r#"<tool_call>{"name":"a","arguments":{}}</tool_call> aside: </think> ends it"#;
        let calls = parse_tool_calls(tool_call_scan_text(buf, false)).expect("one");
        assert_eq!(calls[0].function.name, "a");
    }

    #[test]
    fn parse_tool_calls_glm_arg_kv_dialect() {
        // EXACTLY the shape GLM-4.5+/GLM-5's own chat_template.jinja emits:
        //   '<tool_call>' + tc.name, then per argument
        //   <arg_key>k</arg_key><arg_value>v</arg_value>, then </tool_call>.
        // Before this dialect was handled the block parsed as nothing and the
        // whole generation shipped as ordinary content — a call the model made,
        // silently dropped, with finish_reason "stop".
        let calls = parse_tool_calls(
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
        )
        .expect("GLM arg_key/arg_value dialect must parse");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        let args = serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap();
        // A bare string value is NOT valid JSON, so it must stay a string
        // rather than being dropped.
        assert_eq!(args["city"], "Paris");

        // The template JSON-encodes non-string values (`v | tojson if v is not
        // string else v`), so those must come back as their JSON type, not as
        // the string "7".
        let calls = parse_tool_calls(
            "<tool_call>book<arg_key>days</arg_key><arg_value>7</arg_value>\
             <arg_key>opts</arg_key><arg_value>{\"bags\":2}</arg_value></tool_call>",
        )
        .expect("multi-argument GLM block must parse");
        let args = serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap();
        assert_eq!(args["days"], 7);
        assert_eq!(args["opts"]["bags"], 2);

        // Prose inside a <tool_call> block with no <arg_key> is not a call —
        // inventing a zero-argument call from arbitrary text would be worse
        // than dropping it.
        assert!(parse_tool_calls("<tool_call>just some prose</tool_call>").is_none());

        // A truncated pair must drop the whole call, not fire it with the
        // arguments gathered so far. Each of the three exit points gets a case.
        // The realistic trigger is the second one: an <arg_value> holding the
        // literal </tool_call> ends the block early, so `body` never closes.
        // Each case is a properly CLOSED block whose contents are cut short —
        // the block only exists at all because a `</tool_call>` was found, so
        // truncating that terminator away would test nothing.
        for truncated in [
            // missing </arg_key>
            "<tool_call>send<arg_key>to</arg_key><arg_value>a@b.com</arg_value>\
             <arg_key>body</tool_call>",
            // <arg_value> never opens
            "<tool_call>send<arg_key>to</arg_key><arg_value>a@b.com</arg_value>\
             <arg_key>body</arg_key></tool_call>",
            // missing </arg_value>, because the value itself contained the
            // literal </tool_call> and ended the block early — what happens
            // whenever an agent writes about the tool-call format itself
            "<tool_call>send<arg_key>to</arg_key><arg_value>a@b.com</arg_value>\
             <arg_key>body</arg_key><arg_value>see </tool_call> the docs</arg_value></tool_call>",
        ] {
            assert!(
                parse_tool_calls(truncated).is_none(),
                "a truncated argument pair must drop the call rather than fire it \
                 with `body` missing: {truncated}"
            );
        }

        // The complete form of that same call still parses — the guard above
        // rejects truncation, not the arguments themselves.
        let calls = parse_tool_calls(
            "<tool_call>send<arg_key>to</arg_key><arg_value>a@b.com</arg_value>\
             <arg_key>body</arg_key><arg_value>hello</arg_value></tool_call>",
        )
        .expect("a complete two-argument block must still parse");
        let args = serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap();
        assert_eq!(args["to"], "a@b.com");
        assert_eq!(args["body"], "hello");

        // The older dialects must be untouched by the added fallback.
        let calls = parse_tool_calls(
            "<tool_call><function=lookup><parameter=id>42</parameter></function></tool_call>",
        )
        .expect("Qwen3 XML dialect must still parse");
        assert_eq!(calls[0].function.name, "lookup");
    }

    #[test]
    fn parse_tool_calls_glm_zero_argument_call() {
        // EXACTLY the shape GLM's chat_template emits for a call with no
        // arguments: the bare function name, no `<arg_key>` at all. Before
        // this shape test existed, the missing `<arg_key>` bailed out
        // entirely and the raw markup shipped as assistant content with
        // finish_reason "stop" — every zero-argument tool (get_current_time,
        // list_files, ...) was unusable.
        let calls = parse_tool_calls("<tool_call>get_current_time</tool_call>")
            .expect("bare zero-argument call must parse");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_current_time");
        assert_eq!(calls[0].function.arguments, "{}");

        // Matching the template's actual output: newline before the close tag.
        let calls = parse_tool_calls("<tool_call>get_current_time\n</tool_call>")
            .expect("bare call with trailing newline must parse");
        assert_eq!(calls[0].function.name, "get_current_time");
        assert_eq!(calls[0].function.arguments, "{}");

        // Whitespace on both sides too.
        let calls = parse_tool_calls("<tool_call>\n  list_files  \n</tool_call>")
            .expect("bare call with surrounding whitespace must parse");
        assert_eq!(calls[0].function.name, "list_files");
        assert_eq!(calls[0].function.arguments, "{}");

        // The guard against fabricating calls from prose must still hold:
        // multi-word text has no `<arg_key>` either but must NOT parse.
        assert!(parse_tool_calls("<tool_call>this is not a function name</tool_call>").is_none());

        // A zero-arg call alongside a normal call with arguments: both must
        // parse, in order, and the fallback must not consume the second block.
        let calls = parse_tool_calls(
            "<tool_call>get_current_time</tool_call>\
             <tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
        )
        .expect("both calls must parse");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "get_current_time");
        assert_eq!(calls[0].function.arguments, "{}");
        assert_eq!(calls[1].function.name, "get_weather");
        let args = serde_json::from_str::<serde_json::Value>(&calls[1].function.arguments).unwrap();
        assert_eq!(args["city"], "Paris");
    }

    #[test]
    fn parse_tool_calls_brace_balance_stress() {
        // 1) nested object/array args + a '}' and a '{' inside a string value +
        //    an escaped quote — exact JSON must survive the balanced scan.
        let calls = parse_tool_calls(
            r#"<tool_call>{"name":"f","arguments":{"o":{"k":1},"a":[1,2],"s":"a{b}c \" }"}}</tool_call>"#,
        )
        .expect("nested");
        assert_eq!(calls.len(), 1);
        let args = serde_json::from_str::<serde_json::Value>(&calls[0].function.arguments).unwrap();
        assert_eq!(args["o"]["k"], 1);
        assert_eq!(args["a"][1], 2);
        assert_eq!(args["s"], "a{b}c \" }");

        // 2) two blocks; the FIRST carries '</tool_call>' AND '}' inside a value.
        //    Both calls must survive (no truncation, no bleed into the next).
        let calls = parse_tool_calls(
            r#"<tool_call>{"name":"a","arguments":{"t":"</tool_call> } x"}}</tool_call><tool_call>{"name":"b","arguments":{}}</tool_call>"#,
        )
        .expect("two");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[1].function.name, "b");
        assert_ne!(calls[0].id, calls[1].id);

        // 3) XML dialect still parses through the fallback (regression).
        let calls = parse_tool_calls(
            "<tool_call><function=g><parameter=x>v</parameter></function></tool_call>",
        )
        .expect("xml");
        assert_eq!(calls[0].function.name, "g");

        // 4) truncated/unbalanced JSON block => skipped, no panic; a later valid
        //    block still parses.
        let calls = parse_tool_calls(
            r#"<tool_call>{"name":"bad","arguments":{"x":1</tool_call><tool_call>{"name":"ok","arguments":{}}</tool_call>"#,
        )
        .expect("recovers");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "ok");

        // 5) a lone unbalanced block never panics and yields nothing.
        assert!(parse_tool_calls(r#"<tool_call>{"name":"x","arguments":{"a":"#).is_none());
    }

    #[test]
    fn parse_qwen_multiple_distinct_ids() {
        let calls = parse_tool_calls(
            "<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call>\
            <tool_call>{\"name\":\"b\",\"arguments\":{\"x\":1}}</tool_call>",
        )
        .expect("two");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[0].function.arguments, "{}");
        assert_eq!(calls[1].function.name, "b");
        assert_ne!(calls[0].id, calls[1].id);
    }

    #[test]
    fn parse_skips_malformed_first_block_keeps_valid() {
        let calls = parse_tool_calls(
            "<tool_call>{bad</tool_call><tool_call>{\"name\":\"b\",\"arguments\":{}}</tool_call>",
        )
        .expect("one");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "b");
    }

    #[test]
    fn parse_plain_prose_is_none() {
        assert!(parse_tool_calls("The weather in Paris is sunny.").is_none());
        assert!(parse_tool_calls("you could call <tool_call> here").is_none());
    }

    #[test]
    fn parse_missing_name_and_truncated_no_panic() {
        assert!(parse_tool_calls("<tool_call>{\"arguments\":{}}</tool_call>").is_none());
        assert!(parse_tool_calls("<tool_call>{\"name\":\"x\",\"argum").is_none());
        assert!(parse_tool_calls("<|python_tag|>{\"name\":\"x\"").is_none());
    }

    #[test]
    fn parse_arguments_already_string_passthrough() {
        let calls = parse_tool_calls(
            "<tool_call>{\"name\":\"f\",\"arguments\":\"{\\\"k\\\":1}\"}</tool_call>",
        )
        .expect("one");
        assert_eq!(calls[0].function.arguments, "{\"k\":1}");
    }

    const TOOL_TEMPLATE: &str = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}\
        {% if m.tool_calls %}[CALLS:{% for c in m.tool_calls %}{{ c.function.name }}{% endfor %}]{% endif %}\
        {% if m.tool_call_id %}[TCID:{{ m.tool_call_id }}]{% endif %}\n{% endfor %}\
        {% if tools %}[TOOLS:{% for t in tools %}{{ t.function.name }}{% endfor %}]{% endif %}";

    #[test]
    fn renderer_forwards_tools_into_template() {
        let env = build_chat_env(TOOL_TEMPLATE).unwrap();
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let tools = vec![Tool {
            r#type: "function".into(),
            function: serde_json::json!({"name":"get_weather"}),
        }];
        let out = render_with_chat_env(&env, &msgs, "", "", true, None, Some(&tools)).unwrap();
        assert!(
            out.contains("[TOOLS:get_weather]"),
            "tools not forwarded: {out}"
        );
    }

    #[test]
    fn chat_env_supports_tojson_filter() {
        // Guards the minijinja `json` feature. Real Llama-3.1/Qwen instruct
        // templates serialize the tool schema via `{{ tool | tojson }}`; without
        // `json` the filter is unknown, render_with_chat_env errors, and
        // render_with_tools silently falls back to the legacy formatter —
        // dropping tools from the prompt so the model never sees them.
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let tools = vec![Tool {
            r#type: "function".into(),
            function: serde_json::json!({"name":"get_weather"}),
        }];
        let env = build_chat_env("{% if tools %}{{ tools | tojson }}{% endif %}")
            .expect("tojson template must parse");
        let out = render_with_chat_env(&env, &msgs, "", "", true, None, Some(&tools))
            .expect("tojson template must render (needs minijinja `json` feature)");
        assert!(
            out.contains("get_weather"),
            "tojson did not serialize tools: {out}"
        );
    }

    /// Run `py_tojson` over a JSON literal. Expectations in these tests are
    /// verbatim `json.dumps` output — transformers substitutes exactly that for
    /// Jinja2's `tojson`, so it is the byte-level reference for every HF
    /// template.
    fn tojson_of(
        v: serde_json::Value,
        kwargs: &[(&str, minijinja::value::Value)],
    ) -> Result<String, minijinja::Error> {
        let args = minijinja::value::Kwargs::from_iter(kwargs.iter().map(|(k, v)| (*k, v.clone())));
        py_tojson(minijinja::value::Value::from_serialize(&v), None, args)
            .map(|out| out.to_string())
    }

    #[test]
    fn tojson_matches_python_separators_and_leaves_punctuation_alone() {
        // minijinja's builtin writes `{"a":1}` and escapes `'`/`<`/`&` into
        // \uXXXX for HTML safety. json.dumps does neither, so the builtin puts
        // tool schemas on the wire in bytes no model was trained on.
        // Keys are written alphabetically here so the expectation isolates
        // separators and escaping: `serde_json::Value` is a BTreeMap, which
        // re-sorts client key order independently of this filter. See
        // `tool_schema_key_order_is_alphabetical_not_client_order`.
        let out = tojson_of(
            serde_json::json!([{
                "function": {
                    "description": "the user's city <b> & more",
                    "name": "get_weather",
                    "parameters": {
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                        "type": "object"
                    }
                },
                "type": "function"
            }]),
            &[],
        )
        .expect("tojson must render");
        assert_eq!(
            out,
            r#"[{"function": {"description": "the user's city <b> & more", "name": "get_weather", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"], "type": "object"}}, "type": "function"}]"#
        );
    }

    #[test]
    fn tojson_number_formatting_matches_python() {
        // Schemas carry numeric bounds (minimum/maximum/multipleOf), so number
        // formatting is on the byte-parity path too. serde_json emits
        // shortest-roundtrip via ryu; Python uses repr. They agree except that
        // Python zero-pads the exponent to two digits: `1e-07` vs our `1e-7`.
        // Left as-is — rewriting exponents in serialized JSON risks mangling
        // string contents, and it takes a bound like `multipleOf: 1e-7` in a
        // tool schema to reach it.
        let v: serde_json::Value =
            serde_json::from_str(r#"{"a":1e30,"b":1.0,"c":0.1,"d":1e-7}"#).unwrap();
        let out = tojson_of(v, &[]).unwrap();
        assert_eq!(out, r#"{"a": 1e+30, "b": 1.0, "c": 0.1, "d": 1e-7}"#);
    }

    #[test]
    fn tojson_empty_containers_match_python() {
        let out = tojson_of(serde_json::json!({"a": [], "b": {}}), &[]).unwrap();
        assert_eq!(out, r#"{"a": [], "b": {}}"#);
    }

    #[test]
    fn tojson_ensure_ascii_false_keeps_utf8_and_true_escapes_it() {
        let v = serde_json::json!({"city": "Köln", "emoji": "🌦"});
        let raw = tojson_of(v.clone(), &[("ensure_ascii", false.into())]).unwrap();
        assert_eq!(raw, "{\"city\": \"Köln\", \"emoji\": \"🌦\"}");

        // Above the BMP json.dumps emits a surrogate pair, not one \U escape.
        let escaped = tojson_of(v, &[("ensure_ascii", true.into())]).unwrap();
        let expected = concat!(
            "{\"city\": \"K",
            "\\u00f6",
            "ln\", \"emoji\": \"",
            "\\ud83c\\udf26",
            "\"}"
        );
        assert_eq!(escaped, expected);
    }

    #[test]
    fn tojson_indent_matches_python() {
        let out = tojson_of(
            serde_json::json!({"a": 1, "b": [1, 2]}),
            &[("indent", 4.into())],
        )
        .unwrap();
        assert_eq!(
            out,
            "{\n    \"a\": 1,\n    \"b\": [\n        1,\n        2\n    ]\n}"
        );
    }

    #[test]
    fn tojson_honours_sort_keys_and_separators_kwargs() {
        // json.dumps semantics: sort_keys orders every object's keys
        // (recursively), separators=(item, key) replaces the default
        // (", ", ": "). Inkling's template uses both for tool specs.
        let out = tojson_of(
            serde_json::json!({"b": {"d": 1, "c": [1, {"z": 0, "y": 0}]}, "a": 2}),
            &[("sort_keys", true.into())],
        )
        .expect("sort_keys=True renders");
        assert_eq!(
            out,
            "{\"a\": 2, \"b\": {\"c\": [1, {\"y\": 0, \"z\": 0}], \"d\": 1}}"
        );
        assert!(
            tojson_of(serde_json::json!({}), &[("sort_keys", false.into())]).is_ok(),
            "sort_keys=False is the default and must be accepted"
        );
        let out = tojson_of(
            serde_json::json!({"a": [1, 2], "b": "x"}),
            &[("separators", minijinja::value::Value::from(vec![",", ":"]))],
        )
        .expect("separators renders");
        assert_eq!(out, "{\"a\":[1,2],\"b\":\"x\"}");
        let err = tojson_of(
            serde_json::json!({}),
            &[("separators", minijinja::value::Value::from(vec![","]))],
        )
        .expect_err("a separators tuple must have two entries");
        assert!(err.to_string().contains("separators"), "{err}");
    }

    #[test]
    fn chat_env_renders_glm_style_tojson_ensure_ascii_kwarg() {
        // Regression: GLM-5's tool block calls `tojson(ensure_ascii=False)`.
        // minijinja's builtin rejects the kwarg at RENDER time — inside a
        // branch only taken when tools are present — so the template parsed
        // clean, every tool-less request worked, and every tool request
        // silently fell back to a formatter that cannot express tools at all.
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let tools = vec![Tool {
            r#type: "function".into(),
            function: serde_json::json!({"name": "get_weather", "description": "user's city"}),
        }];
        let env = build_chat_env(
            "{% if tools %}{{ tools[0].function | tojson(ensure_ascii=False) }}{% endif %}",
        )
        .expect("template must parse");
        let out = render_with_chat_env(&env, &msgs, "", "", true, None, Some(&tools))
            .expect("tojson(ensure_ascii=False) must render");
        assert_eq!(
            out,
            r#"{"description": "user's city", "name": "get_weather"}"#
        );
    }

    #[test]
    fn smoke_battery_catches_a_tools_only_render_failure_at_load() {
        // The exact shape of the GLM-5 incident: parses clean, renders clean
        // for every tool-less request, fails only once tools are present.
        let env = build_chat_env("ok{% if tools %}{{ boom.nope.deeper }}{% endif %}").unwrap();
        let failures = chat_template_smoke_failures(&env);
        let cases: Vec<_> = failures.iter().map(|(c, _)| *c).collect();
        assert!(cases.contains(&"tools"), "battery missed it: {cases:?}");
        assert!(
            !cases.contains(&"plain"),
            "tool-less shapes must still pass: {cases:?}"
        );
    }

    #[test]
    fn smoke_battery_is_quiet_for_a_healthy_template_and_for_rejections() {
        let ok = build_chat_env(
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}\
             {% if tools %}{{ tools | tojson(ensure_ascii=False) }}{% endif %}",
        )
        .unwrap();
        assert!(chat_template_smoke_failures(&ok).is_empty());

        // A template refusing a system role is validating input, not broken —
        // it must not show up as a startup defect.
        let strict = build_chat_env(
            r#"{% for m in messages %}{% if m.role == "system" %}\
{{ raise_exception("no system role") }}{% endif %}{{ m.content }}{% endfor %}"#,
        )
        .unwrap();
        let cases: Vec<_> = chat_template_smoke_failures(&strict)
            .iter()
            .map(|(c, _)| *c)
            .collect();
        assert!(!cases.contains(&"system"), "rejection reported: {cases:?}");
    }

    #[test]
    fn tools_request_errors_instead_of_silently_falling_back() {
        // The incident this whole path exists for: a render failure inside a
        // tools-only branch dropped to a formatter that cannot express tools,
        // and the caller got a confident 200 answering a question the model was
        // never asked.
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let tools = vec![Tool {
            r#type: "function".into(),
            function: serde_json::json!({"name": "get_weather"}),
        }];
        // Renders fine without tools; explodes inside the tools branch.
        let env = build_chat_env("{% if tools %}{{ nope.missing.deeper }}{% endif %}ok").unwrap();

        let err = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "",
            true,
            EffortArgs {
                mapped: None,
                raw: None,
                ..Default::default()
            },
            Some(&tools),
        )
        .expect_err("a tools request must not fall back");
        assert!(matches!(err, PromptRenderError::Failed(_)), "{err:?}");

        // Same broken template, no tools: fallback is still allowed, because a
        // degraded prompt beats a dead endpoint.
        let out = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "",
            true,
            EffortArgs {
                mapped: None,
                raw: None,
                ..Default::default()
            },
            None,
        )
        .expect("tool-less requests keep the fallback");
        assert_eq!(out, "ok");
    }

    #[test]
    fn raw_template_resolves_undefined_reasoning_effort_to_max() {
        // GLM-5's own template, reduced to the branch that matters:
        //
        //   {%- set effective = 'high' if reasoning_effort is defined
        //        and reasoning_effort == 'high' else 'max' -%}
        //
        // Leaving it unset is NOT neutral at this layer — it selects Max, the
        // most expensive setting, by omission. This is ground truth about the
        // template, not the server's behavior: `ChatCompletionRequest::
        // effective_reasoning_effort` maps omission (and everything but an
        // explicit high-ish request) to `"high"` before it ever reaches here.
        const T: &str = "{%- set effective = 'high' if reasoning_effort is defined and reasoning_effort == 'high' else 'max' -%}Reasoning Effort: {{ effective }}";
        let env = build_chat_env(T).unwrap();
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];

        let unset = render_with_chat_env(&env, &msgs, "", "", true, None, None).unwrap();
        assert_eq!(unset, "Reasoning Effort: max", "omission selects max");

        let high = render_with_chat_env(&env, &msgs, "", "", true, Some("high"), None).unwrap();
        assert_eq!(high, "Reasoning Effort: high");

        // Only the literal "high" does anything; every other value is max, so a
        // typo silently costs maximum reasoning.
        let typo = render_with_chat_env(&env, &msgs, "", "", true, Some("High"), None).unwrap();
        assert_eq!(typo, "Reasoning Effort: max", "template is case-sensitive");
    }

    /// Deserializes a `ChatCompletionRequest` from a JSON fragment, filling in
    /// the required `model`/`messages` fields so callers only spell out the
    /// keys the test cares about.
    fn chat_request(extra: serde_json::Value) -> ChatCompletionRequest {
        let mut v = serde_json::json!({ "model": "x", "messages": [] });
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn chat_turns_forward_tool_fields_as_wire_json() {
        let req = chat_request(serde_json::json!({
            "tools": [{"type":"function","function":{"name":"get_weather",
                "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],
            "messages": [
                {"role":"assistant","content":null,
                 "tool_calls":[{"id":"call_1","type":"function",
                    "function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
                {"role":"tool","tool_call_id":"call_1","name":"get_weather",
                 "content":"{\"temp_c\":18}"},
                {"role":"user","content":"thanks"}
            ]
        }));
        let turns = chat_turns(&req);
        assert_eq!(turns.len(), 3);
        let calls = turns[0].tool_calls.as_ref().expect("tool_calls forwarded");
        assert_eq!(calls[0]["id"], "call_1");
        assert_eq!(calls[0]["type"], "function");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert_eq!(
            calls[0]["function"]["arguments"], "{\"city\":\"Paris\"}",
            "arguments stay the OpenAI string form"
        );
        assert_eq!(turns[1].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(turns[1].name.as_deref(), Some("get_weather"));
        let tools = chat_tools(&req).expect("tools forwarded");
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["name"], "get_weather");
    }

    #[tokio::test]
    async fn oversized_tool_turns_get_413() {
        // max_prompt_bytes small enough that the rendered prompt passes but
        // the tool-result turn does not — content + tool fields must count.
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            max_prompt_bytes: 128,
            // roles-only template: the rendered prompt stays tiny while the
            // tool-result turn is huge, so the messages check is what fires
            chat_template: ChatTemplateConfig {
                template: Some(
                    "{% if tools %}{{ tools | tojson }}{% endif %}\
                     {% for m in messages %}{{ m.role }}\n{% endfor %}"
                        .into(),
                ),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let big = "x".repeat(4096);
        let payload = serde_json::json!({
            "model": "mock-model",
            "tools": [{"type":"function","function":{"name":"f"}}],
            "messages": [
                {"role":"user","content":"hi"},
                {"role":"tool","tool_call_id":"c1","content": big},
            ],
        });
        let (status, body) = post_chat(app, payload).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert!(
            body["error"].as_str().unwrap_or("").contains("messages"),
            "error must name the messages payload: {body}"
        );
    }

    /// Qwen3.8's template accepts only xhigh/medium/low and raises for anything
    /// else; the API's GLM-mapped default ("high") must not turn into a 400.
    #[test]
    fn template_rejecting_the_mapped_effort_is_rendered_with_it_undefined() {
        const T: &str = "{%- if reasoning_effort is defined and reasoning_effort not in ['xhigh', 'medium', 'low'] -%}\
{{ raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}\
{%- endif -%}effort={{ reasoning_effort | default('xhigh') }}";
        let cfg = ChatTemplateConfig {
            template: Some(T.to_string()),
            bos_token: None,
            eos_token: None,
        };
        let renderer = ChatPromptRenderer::new(&cfg);
        let msgs = [msg("user", "hi")];
        // The mapped default is rejected by the template → rendered undefined.
        let out = renderer
            .render_with_effort(&msgs, None, true, Some("high"))
            .expect("second render with effort undefined");
        assert_eq!(out, "effort=xhigh");
        // An accepted value goes through untouched.
        let out = renderer
            .render_with_effort(&msgs, None, true, Some("low"))
            .unwrap();
        assert_eq!(out, "effort=low");
        // Through the API: the caller said "low", the GLM mapping made it
        // "high"; the template rejects "high" and gets the caller's "low".
        let env = build_chat_env(T).unwrap();
        let out = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "",
            true,
            EffortArgs {
                mapped: Some("high"),
                raw: Some("low"),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(out, "effort=low");
        // The caller sent the API's own word: nothing of theirs is lost by
        // falling through to the template default.
        let out = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "",
            true,
            EffortArgs {
                mapped: Some("high"),
                raw: Some("high"),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(out, "effort=xhigh");
        // A caller word of their own that the template rejects is a 400, not a
        // silent downgrade to the template default: "hgih" is a typo, and
        // answering at xhigh hides that the parameter was discarded.
        let err = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "",
            true,
            EffortArgs {
                mapped: Some("high"),
                raw: Some("hgih"),
                ..Default::default()
            },
            None,
        )
        .expect_err("the caller's own rejected word must surface");
        assert!(
            matches!(&err, PromptRenderError::Rejected(m) if m.contains("hgih")),
            "expected the template's message about the caller's word: {err:?}"
        );
        // A rejection that is not about the effort is still surfaced.
        let env = build_chat_env("{{ raise_exception('no tools here') }}").unwrap();
        assert!(matches!(
            render_or_fallback(
                Some(&env),
                &msgs,
                "",
                "",
                true,
                EffortArgs {
                    mapped: Some("high"),
                    raw: Some("low"),
                    ..Default::default()
                },
                None
            ),
            Err(PromptRenderError::Rejected(_))
        ));
    }

    /// End to end over HTTP: the handler must hand `req.reasoning_effort` to
    /// `render_or_fallback` as the raw word, or a caller's "low" is lost when
    /// the family's template rejects the GLM mapping. The mock engine echoes
    /// the prompt back word by word, so the completion text *is* the rendered
    /// prompt.
    #[tokio::test]
    async fn http_request_reaches_the_template_with_the_callers_effort() {
        const T: &str = "{%- if reasoning_effort is defined and reasoning_effort not in ['xhigh', 'medium', 'low'] -%}\
{{ raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}\
{%- endif -%}effort={{ reasoning_effort | default('xhigh') }}";
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                template: Some(T.to_string()),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);

        let (status, v) = post_chat(
            app,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "low",
                "stream": false,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body: {v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert_eq!(
            content.trim(),
            "effort=low",
            "the template saw the mapped word, not the caller's"
        );
    }

    /// The rejection match is a substring test against the template's own
    /// prose. A template that spells the parameter `reasoning_effort` must
    /// trigger the same retry, not the blanket 400 this ladder exists to fix.
    #[test]
    fn underscore_wording_in_the_rejection_still_triggers_the_retry() {
        const T: &str = "{%- if reasoning_effort is defined and reasoning_effort not in ['xhigh', 'medium', 'low'] -%}\
{{ raise_exception('reasoning_effort ' ~ reasoning_effort ~ ' is not supported') }}\
{%- endif -%}effort={{ reasoning_effort | default('xhigh') }}";
        let env = build_chat_env(T).unwrap();
        let msgs = [msg("user", "hi")];
        let out = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "",
            true,
            EffortArgs {
                mapped: Some("high"),
                raw: None,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(out, "effort=xhigh");
    }

    /// Inkling's template renders tool specs with
    /// `tojson(sort_keys=true, separators=(",", ":"))`; the filter must honour
    /// both (json.dumps semantics) instead of failing the render.
    #[test]
    fn tojson_honours_sort_keys_and_separators() {
        const T: &str = "{%- set spec = {\"type\": \"function\", \"name\": tools[0].function.name, \"description\": \"d\", \"parameters\": {\"b\": 1, \"a\": [2, 3]}} -%}\
{{ [spec] | tojson(sort_keys=true, separators=(\",\", \":\")) }}|{{ {\"b\": 1, \"a\": 2} | tojson(sort_keys=true) }}";
        let env = build_chat_env(T).unwrap();
        let tools = vec![Tool {
            r#type: "function".into(),
            function: serde_json::json!({"name": "get_weather"}),
        }];
        let msgs = [msg("user", "hi")];
        let out = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "",
            true,
            EffortArgs {
                mapped: None,
                raw: None,
                ..Default::default()
            },
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            out,
            "[{\"description\":\"d\",\"name\":\"get_weather\",\"parameters\":{\"a\":[2,3],\"b\":1},\"type\":\"function\"}]\
|{\"a\": 2, \"b\": 1}"
        );
    }

    /// Inkling's template turns the effort word into a numeric level and
    /// switches thinking off at 0: the caller's own word must reach it
    /// (the GLM mapping would send "none" as "high"), thinking-off with no
    /// effort must render level 0, and an omitted effort keeps the mapped
    /// default.
    #[test]
    fn effort_word_reaches_a_template_with_its_own_scale() {
        const T: &str = "{%- set effort_map = {\"none\": 0.0, \"minimal\": 0.1, \"low\": 0.2, \"medium\": 0.7, \"high\": 0.9, \"max\": 0.99} -%}\
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else \"high\" -%}\
{%- if eff not in effort_map -%}{{ raise_exception(\"Unknown reasoning_effort: \" ~ eff) }}{%- endif -%}\
level={{ effort_map[eff] }}";
        let env = build_chat_env(T).unwrap();
        let msgs = [msg("user", "hi")];
        assert!(
            template_speaks_effort_words(&env, "", ""),
            "the probe must classify an Inkling-shaped template as word-speaking"
        );
        let r = |thinking: bool, explicit: bool, mapped: Option<&str>, raw: Option<&str>| {
            let effort = EffortArgs {
                mapped,
                raw,
                explicit_thinking: explicit,
                template_words: true,
            };
            render_or_fallback(Some(&env), &msgs, "", "", thinking, effort, None)
        };
        // caller said "none" (thinking off by that alone): honoured, not
        // escalated to the mapped "high"
        assert_eq!(
            r(false, false, Some("high"), Some("none")).unwrap(),
            "level=0.0"
        );
        assert_eq!(
            r(true, false, Some("high"), Some("low")).unwrap(),
            "level=0.2"
        );
        // thinking off, no effort given: level 0
        assert_eq!(r(false, true, Some("high"), None).unwrap(), "level=0.0");
        // omitted effort, thinking on: the mapped default
        assert_eq!(r(true, false, Some("high"), None).unwrap(), "level=0.9");
        // explicit enable_thinking:true beats "none": the toggle wins
        assert_eq!(
            r(true, true, Some("high"), Some("none")).unwrap(),
            "level=0.9"
        );
        // a caller word the template rejects is the caller's 400
        assert!(matches!(
            r(true, false, Some("high"), Some("bogus")),
            Err(PromptRenderError::Rejected(_))
        ));
    }

    /// GLM-5's template never rejects: anything but the literal "high" is
    /// Max. The probe must classify it as NOT word-speaking so the mapping
    /// keeps "low"/"none"/"medium" at High (the regression the review caught).
    #[test]
    fn glm_style_template_keeps_the_mapping() {
        const T: &str = "effort={{ 'high' if reasoning_effort is defined and reasoning_effort == 'high' else 'max' }}";
        let env = build_chat_env(T).unwrap();
        assert!(!template_speaks_effort_words(&env, "", ""));
        let msgs = [msg("user", "hi")];
        for raw in [
            Some("low"),
            Some("medium"),
            Some("none"),
            Some("bogus"),
            None,
        ] {
            let effort = EffortArgs {
                mapped: Some("high"),
                raw,
                explicit_thinking: false,
                template_words: false,
            };
            assert_eq!(
                render_or_fallback(Some(&env), &msgs, "", "", true, effort, None).unwrap(),
                "effort=high",
                "raw {raw:?} must stay at the mapped level on a GLM-style template"
            );
        }
        let effort = EffortArgs {
            mapped: Some("max"),
            ..Default::default()
        };
        assert_eq!(
            render_or_fallback(Some(&env), &msgs, "", "", true, effort, None).unwrap(),
            "effort=max"
        );
    }

    /// Inkling's special-token framing → the textual delimiters the rest of
    /// the API understands: `<think>…</think>` and a Hermes tool-call block.
    #[test]
    fn marker_filter_translates_thinking_text_and_tool_calls() {
        use cascadia_types::Chunk;
        let d = MarkerDialect {
            ids: MarkerIds::Inkling {
                message_model: 200001,
                content_text: 200004,
                content_thinking: 200008,
                end_message: 200010,
                invoke_tool_json: 200049,
            },
            specials: Vec::new(),
            in_text: false,
        };
        let tok = |id: i64, text: &str| {
            let mut c = Chunk::token(String::from("t"), id, text.to_string());
            c.token_ids = vec![id];
            c
        };
        // <|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>Paris<|end_message|>
        let mut f = MarkerFilter::new(d.clone());
        let mut out = String::new();
        for c in [
            tok(200001, ""),
            tok(200008, ""),
            tok(7, "plan"),
            tok(200010, ""),
            tok(200001, ""),
            tok(200004, ""),
            tok(9, "Paris"),
            tok(200010, ""),
        ] {
            out.push_str(&f.feed(&c));
        }
        out.push_str(&f.finish());
        assert_eq!(out, "<think>plan</think>Paris");
        // tool call: NAME<|content_invoke_tool_json|>{"name":…,"args":…}<|end_message|>
        let mut f = MarkerFilter::new(d.clone());
        let mut out = String::new();
        for c in [
            tok(200001, ""),
            tok(11, "get_"),
            tok(12, "weather"),
            tok(200049, ""),
            tok(13, "{\"name\":\"get_weather\","),
            tok(14, "\"args\":{\"city\":\"Paris\"}}"),
            tok(200010, ""),
        ] {
            let piece = f.feed(&c);
            // withheld until the closing marker: no partial name/JSON leaks
            if c.token_id != 200010 {
                assert_eq!(piece, "", "leaked {piece:?}");
            }
            out.push_str(&piece);
        }
        assert_eq!(
            out,
            "<tool_call>{\"arguments\":{\"city\":\"Paris\"},\"name\":\"get_weather\"}</tool_call>"
        );
        let calls = parse_tool_calls(&out).expect("Hermes block parses");
        assert_eq!(calls[0].function.name, "get_weather");
        // thinking-off answer with no framing markers passes straight through
        let mut f = MarkerFilter::new(d);
        assert_eq!(f.feed(&tok(9, "42")), "42");
        assert_eq!(f.finish(), "");
    }

    /// Inkling's dialect as [`MarkerDialect::load`] reads it, with the other
    /// special tokens an ov-genai decode that keeps them can carry.
    fn inkling_dialect() -> MarkerDialect {
        MarkerDialect {
            ids: MarkerIds::Inkling {
                message_model: 200001,
                content_text: 200004,
                content_thinking: 200008,
                end_message: 200010,
                invoke_tool_json: 200049,
            },
            specials: vec![
                "<|content_model_end_sampling|>".into(),
                "<|endoftext|>".into(),
                "<|message_user|>".into(),
            ],
            in_text: true,
        }
    }

    /// What an ov-genai decode that keeps special tokens gives for Inkling's
    /// "reasoning, then answer", eos included.
    const INKLING_RAW: &str = "<|message_model|><|content_thinking|>The user asks a simple \
        factual question. No extra.<|end_message|><|message_model|><|content_text|>The \
        capital of France is Paris.<|end_message|><|content_model_end_sampling|>";
    const INKLING_OUT: &str = "<think>The user asks a simple factual question. No \
        extra.</think>The capital of France is Paris.";

    /// Text chunks as the ov-genai engine sends them (token id 0, the
    /// framing as text): every piece's translation, then the finish.
    fn feed_texts(f: &mut MarkerFilter, pieces: &[&str]) -> Vec<String> {
        let mut out: Vec<String> = pieces
            .iter()
            .map(|p| f.feed(&cascadia_types::Chunk::token(String::from("t"), 0, *p)))
            .collect();
        out.push(f.finish());
        out
    }

    /// The framing read off the text gives what the id path gives:
    /// `<think>reasoning</think>answer`, other special tokens dropped.
    #[test]
    fn marker_filter_reads_markers_off_the_text() {
        let pieces = [
            "<|message_model|>",
            "<|content_thinking|>The user asks",
            " a simple factual question. No extra.<|end_message|>",
            "<|message_model|><|content_text|>The capital of France is Paris.",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        ];
        assert_eq!(pieces.concat(), INKLING_RAW);
        let out = feed_texts(&mut MarkerFilter::new(inkling_dialect()), &pieces);
        assert_eq!(out.concat(), INKLING_OUT);
        // Streamed: the reasoning opens at once, nothing waits for the end.
        assert_eq!(out[1], "<think>The user asks");
        // Non-streamed: the whole answer on one (final) chunk.
        let mut f = MarkerFilter::new(inkling_dialect());
        let fin = cascadia_types::Chunk::final_marker("t", INKLING_RAW);
        let mut whole = f.feed(&fin);
        whole.push_str(&f.finish());
        assert_eq!(whole, INKLING_OUT);
    }

    /// A marker split across two chunks, at every byte: the same answer, and
    /// no half marker ever goes out.
    #[test]
    fn marker_filter_holds_a_marker_split_across_chunks() {
        for at in 1..INKLING_RAW.len() {
            if !INKLING_RAW.is_char_boundary(at) {
                continue;
            }
            let out = feed_texts(
                &mut MarkerFilter::new(inkling_dialect()),
                &[&INKLING_RAW[..at], &INKLING_RAW[at..]],
            );
            assert_eq!(out.concat(), INKLING_OUT, "split at {at}");
            for piece in &out {
                assert!(!piece.contains("<|"), "split at {at} leaked {piece:?}");
            }
        }
    }

    /// Text without framing (thinking off, or a model that writes `<|` as
    /// text) comes out unchanged; a `<|` that ends a chunk is held, then
    /// released by the next chunk or the finish.
    #[test]
    fn marker_filter_passes_unframed_text_through() {
        let text = "a <| b |> c <|not_special|> <think>x</think> done <|";
        for at in 0..=text.len() {
            let out = feed_texts(
                &mut MarkerFilter::new(inkling_dialect()),
                &[&text[..at], &text[at..]],
            );
            assert_eq!(out.concat(), text, "split at {at}");
        }
        let mut f = MarkerFilter::new(inkling_dialect());
        let out = feed_texts(&mut f, &["x <|", "nope"]);
        assert_eq!(out, ["x ", "<|nope", ""]);
        let out = feed_texts(&mut MarkerFilter::new(inkling_dialect()), &["x <|end_"]);
        assert_eq!(out, ["x ", "<|end_"], "held, then flushed by the finish");
    }

    /// A tool call framed in text: one Hermes block, nothing of the name or
    /// the JSON before the closing marker.
    #[test]
    fn marker_filter_reads_a_tool_call_off_the_text() {
        let pieces = [
            "<|message_model|>get_",
            "weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",",
            "\"args\":{\"city\":\"Paris\"}}<|end_",
            "message|><|content_model_end_sampling|>",
        ];
        let out = feed_texts(&mut MarkerFilter::new(inkling_dialect()), &pieces);
        assert_eq!(out[..3].concat(), "", "withheld until the closing marker");
        let all = out.concat();
        assert_eq!(
            all,
            "<tool_call>{\"arguments\":{\"city\":\"Paris\"},\"name\":\"get_weather\"}</tool_call>"
        );
        assert_eq!(
            parse_tool_calls(&all).unwrap()[0].function.name,
            "get_weather"
        );
    }

    /// Id path: text held as a possible marker start, then an id-only
    /// marker chunk: the held text stays in the state the marker ends.
    #[test]
    fn marker_filter_flushes_held_text_before_an_id_marker() {
        use cascadia_types::Chunk;
        let mut f = MarkerFilter::new(inkling_dialect());
        let mut out = String::new();
        for c in [
            Chunk::token("t", 200001, ""),
            Chunk::token("t", 200008, ""),
            Chunk::token("t", 7, "so x <"),
            Chunk::token("t", 200010, ""),
            Chunk::token("t", 200001, ""),
            Chunk::token("t", 200004, ""),
            Chunk::token("t", 9, "The answer"),
        ] {
            out.push_str(&f.feed(&c));
        }
        out.push_str(&f.finish());
        assert_eq!(out, "<think>so x <</think>The answer");
    }

    /// An id-sending engine (special tokens stripped, `in_text` off): `<|…|>`
    /// text is what the model wrote and passes unchanged; only ids frame.
    #[test]
    fn marker_filter_without_in_text_reads_ids_only() {
        use cascadia_types::Chunk;
        let d = MarkerDialect {
            in_text: false,
            ..inkling_dialect()
        };
        let mut f = MarkerFilter::new(d);
        let mut out = String::new();
        for c in [
            Chunk::token("t", 200001, ""),
            Chunk::token("t", 200008, ""),
            Chunk::token("t", 7, "a <|end_message|> b <|endoftext|> <"),
            Chunk::token("t", 200010, ""),
            Chunk::token("t", 9, "<|content_text|>x"),
        ] {
            out.push_str(&f.feed(&c));
        }
        out.push_str(&f.finish());
        assert_eq!(
            out,
            "<think>a <|end_message|> b <|endoftext|> <</think><|content_text|>x"
        );
    }

    /// `load` keeps every other special token's text to drop, not the
    /// markers and not the added tokens that are plain text.
    #[test]
    fn marker_dialect_load_lists_the_other_special_tokens() {
        let dir = tempfile::tempdir().unwrap();
        let tok = |c: &str, special: bool| serde_json::json!({"content": c, "special": special});
        let cfg = serde_json::json!({"added_tokens_decoder": {
            "200001": tok("<|message_model|>", true),
            "200004": tok("<|content_text|>", true),
            "200006": tok("<|content_model_end_sampling|>", true),
            "200008": tok("<|content_thinking|>", true),
            "200010": tok("<|end_message|>", true),
            "200049": tok("<|content_invoke_tool_json|>", true),
            "199999": tok("<|endoftext|>", true),
            "151667": tok("<think>", false),
        }});
        std::fs::write(dir.path().join("tokenizer_config.json"), cfg.to_string()).unwrap();
        let d = MarkerDialect::load(dir.path(), Some("<|content_thinking|>")).unwrap();
        assert!(matches!(
            d.ids,
            MarkerIds::Inkling {
                content_thinking: 200008,
                ..
            }
        ));
        assert_eq!(
            d.specials,
            ["<|content_model_end_sampling|>", "<|endoftext|>"]
        );
    }

    /// Muse Glimmer 1.5's chat template for ov-genai (Apache-2.0, see
    /// THIRD_PARTY_NOTICES.md), byte for byte.
    const MUSE_TEMPLATE: &str = include_str!("testdata/muse-glimmer-1.5-30b.chat_template.jinja");

    fn muse_dialect(in_text: bool) -> MarkerDialect {
        MarkerDialect {
            ids: MarkerIds::Recipient {
                start: 200022,
                message: 200023,
                eom: 200007,
                eot: 200008,
            },
            specials: vec!["<|end_of_text|>".into()],
            in_text,
        }
    }

    /// A reply as the model writes it after a prompt ending in
    /// `<|start|>assistant`.
    const MUSE_RAW: &str = " to=self<|message|>The user asks. Easy.<|eom|><|start|>assistant \
        to=user<|message|>Paris, to=be precise.<|eot|><|end_of_text|>";
    const MUSE_OUT: &str = "<think>The user asks. Easy.</think>Paris, to=be precise.";

    /// Read off the text, split at every byte: the same reply, with neither a
    /// marker nor header text in it.
    #[test]
    fn recipient_framing_is_read_off_the_text() {
        for at in 0..=MUSE_RAW.len() {
            let out = feed_texts(
                &mut MarkerFilter::new(muse_dialect(true)),
                &[&MUSE_RAW[..at], &MUSE_RAW[at..]],
            );
            assert_eq!(out.concat(), MUSE_OUT, "split at {at}");
        }
        // Streamed: the reasoning opens at once, headers give nothing.
        let out = feed_texts(
            &mut MarkerFilter::new(muse_dialect(true)),
            &[
                " to=",
                "self<|message|>The",
                "<|eom|><|start|>assist",
                "ant to=user",
            ],
        );
        assert_eq!(out, ["", "<think>The", "</think>", "", ""]);
    }

    /// Read off the ids, markers stripped from the text, with any number of
    /// tokens per chunk.
    #[test]
    fn recipient_framing_is_read_off_the_ids() {
        use cascadia_types::Chunk;
        let call = "<atem:function_calls>\n<atem:invoke name=\"user_info\">\n</atem:invoke>\n\
            </atem:function_calls>";
        let toks: Vec<(i64, &str)> = vec![
            (1, " to="),
            (2, "self"),
            (200023, ""),
            (3, "The user"),
            (4, " asks."),
            (200007, ""),
            (200022, ""),
            (5, "assistant"),
            (1, " to="),
            (6, "user"),
            (7, "_info"),
            (200023, ""),
            (8, call),
            (200007, ""),
            (200022, ""),
            (5, "assistant"),
            (1, " to="),
            (6, "user"),
            (200023, ""),
            (9, "Paris"),
            (10, " it is."),
            (200008, ""),
        ];
        for size in 1..=toks.len() {
            let mut f = MarkerFilter::new(muse_dialect(false));
            let mut out = String::new();
            for group in toks.chunks(size) {
                let text: String = group.iter().map(|t| t.1).collect();
                let ids = group.iter().map(|t| t.0).collect();
                out.push_str(&f.feed(&Chunk::token("t", group[0].0, text).with_token_ids(ids)));
            }
            out.push_str(&f.finish());
            assert_eq!(
                out,
                "<think>The user asks.</think>\
                 <tool_call>{\"arguments\":{},\"name\":\"user_info\"}</tool_call>Paris it is.",
                "{size} tokens per chunk"
            );
        }
    }

    /// The token limit hit anywhere: reasoning is closed, a header is dropped.
    /// A reply with no framing at all still comes out whole.
    #[test]
    fn recipient_framing_cut_short() {
        for (raw, want) in [
            (" to=se", ""),
            (" to=self<|message|>The us", "<think>The us</think>"),
            (
                " to=self<|message|>Easy.<|eom|><|start|>assistant to=us",
                "<think>Easy.</think>",
            ),
            (" to=user<|message|>Par", "Par"),
            ("Together, they", "Together, they"),
            // Ended inside what could only have been a header: the answer.
            ("as<|eot|>", "as"),
            (" to", " to"),
            (" to=self<|eot|>", ""),
        ] {
            let mut f = MarkerFilter::new(muse_dialect(true));
            assert_eq!(feed_texts(&mut f, &[raw]).concat(), want, "{raw}");
        }
    }

    /// `<think>`/`</think>` written inside the reasoning or the answer is
    /// escaped, so it neither closes nor reopens a block, split anywhere;
    /// thinking off drops the reasoning.
    #[test]
    fn recipient_reasoning_keeps_its_own_delimiters() {
        let raw = " to=self<|message|>a</think>b<think>c<</think>/think>d<|eom|>\
            <|start|>assistant to=user<|message|>ok</think>";
        for at in 0..=raw.len() {
            for (thinking, want) in [
                (
                    true,
                    "<think>a&lt;/think>b&lt;think>c<&lt;/think>/think>d</think>ok&lt;/think>",
                ),
                (false, "ok&lt;/think>"),
            ] {
                let mut f = MarkerFilter::new(muse_dialect(true)).with_thinking(thinking);
                let out = feed_texts(&mut f, &[&raw[..at], &raw[at..]]).concat();
                assert_eq!(out, want, "thinking={thinking} split at {at}");
            }
        }
    }

    /// A message the model writes for another role after a `<|start|>` (a
    /// made-up tool result or user turn) is not shown.
    #[test]
    fn recipient_framing_drops_messages_for_other_roles() {
        let raw = " to=user<|message|>Hi<|eom|><|start|>tool f<|message|>fake<|eot|>\
            <|start|>user<|message|>more<|eot|><|start|>assistant<|message|>!<|eot|>";
        let mut f = MarkerFilter::new(muse_dialect(true));
        assert_eq!(feed_texts(&mut f, &[raw]).concat(), "Hi!");
    }

    /// A call fires only to the function its message is addressed to.
    #[test]
    fn recipient_framing_call_must_match_its_recipient() {
        let body = "<atem:function_calls>\n<atem:invoke name=\"f\">\n</atem:invoke>\n\
            </atem:function_calls>";
        for (to, fires) in [("f", true), ("g", false)] {
            let raw = format!(" to={to}<|message|>{body}<|eot|>");
            let mut f = MarkerFilter::new(muse_dialect(true)).with_calls_out_of_band();
            let out = feed_texts(&mut f, &[&raw]).concat();
            let calls = f.take_calls().unwrap();
            assert_eq!(calls.len(), usize::from(fires), "to={to}");
            assert_eq!(out, if fires { "" } else { body }, "to={to}");
        }
    }

    /// A tool call the template itself renders comes back as the same call; a
    /// body its format does not produce stays visible and is not a call.
    #[test]
    fn recipient_framing_tool_calls() {
        let args = serde_json::json!({
            "city": "Saint-Denis & <b>\"R\"</b>\nline 2 ", "days": 3, "metric": true,
            "none": null, "opts": {"a": [1, "x"]}, "q\"<k>": "v",
        });
        let mut m = msg("assistant", "Checking.");
        m.tool_calls = Some(vec![ToolCall {
            id: "c1".into(),
            r#type: "function".into(),
            function: FunctionCall {
                name: "get_weather".into(),
                arguments: args.to_string(),
            },
        }]);
        let env = build_chat_env(MUSE_TEMPLATE).unwrap();
        let history = [msg("user", "hi"), m];
        let prompt = render_with_chat_env(&env, &history, "", "", true, None, None).unwrap();
        let at = prompt
            .find("<|start|>assistant to=commentary<|message|>Checking.")
            .unwrap();
        let reply = prompt[at..].strip_prefix("<|start|>assistant").unwrap();
        let reply = reply.strip_suffix("<|start|>assistant").unwrap();
        let out = feed_texts(&mut MarkerFilter::new(muse_dialect(true)), &[reply]).concat();
        assert!(out.starts_with("Checking.<tool_call>"), "{out}");
        let calls = parse_tool_calls(&out).unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        let got: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(got, args);

        // Cut short, and a value that holds the closing tag itself.
        for body in [
            "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"a\">x",
            "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"a\">x\
             </atem:parameter> y</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
        ] {
            let raw = format!(" to=f<|message|>{body}");
            let out = feed_texts(&mut MarkerFilter::new(muse_dialect(true)), &[&raw]).concat();
            assert_eq!(out, body);
            assert!(parse_tool_calls(&out).is_none());
        }
    }

    /// Loaded for Muse Glimmer's template with its ids from tokenizer.json,
    /// for no other template, and not when a marker is missing.
    #[test]
    fn recipient_dialect_loads_for_its_own_template_only() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        let tok = |id: i64, c: &str| serde_json::json!({"id": id, "content": c, "special": true});
        let mut tokens = vec![
            tok(200001, "<|end_of_text|>"),
            tok(200007, "<|eom|>"),
            tok(200008, "<|eot|>"),
            tok(200022, "<|start|>"),
            tok(200023, "<|message|>"),
        ];
        let write = |t: &[Value]| {
            std::fs::write(&path, serde_json::json!({"added_tokens": t}).to_string()).unwrap()
        };
        write(&tokens);
        assert_eq!(
            MarkerDialect::load(dir.path(), Some(MUSE_TEMPLATE)),
            Some(muse_dialect(false))
        );
        let harmony = "<|start|>assistant<|channel|>analysis<|message|>{{ m }}<|end|>";
        for other in [QWEN38_TEMPLATE, harmony] {
            assert_eq!(MarkerDialect::load(dir.path(), Some(other)), None);
        }
        tokens.pop();
        write(&tokens);
        assert_eq!(MarkerDialect::load(dir.path(), Some(MUSE_TEMPLATE)), None);
    }

    /// The prompt Muse Glimmer gets for a request, derived as
    /// `chat_completions` derives it.
    fn muse_prompt(fields: Value) -> Result<String, PromptRenderError> {
        let mut body = serde_json::json!({
            "model": "x", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let mut req: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let env = build_chat_env(MUSE_TEMPLATE).unwrap();
        assert!(frames_by_recipient(&env));
        req.messages.inline_reasoning();
        render_or_fallback(
            Some(&env),
            &req.messages,
            "",
            "",
            req.effective_enable_thinking(),
            EffortArgs {
                mapped: Some(req.effective_reasoning_effort()),
                raw: req.reasoning_effort.as_deref(),
                explicit_thinking: req.enable_thinking.is_some(),
                template_words: template_speaks_effort_words(&env, "", ""),
            },
            req.tools.as_deref(),
        )
    }

    /// Muse Glimmer cannot stop reasoning: thinking off is its lowest effort
    /// (8), thinking on the caller's word or the template's default (512).
    #[test]
    fn muse_thinking_switch_maps_to_its_efforts() {
        for (fields, strength) in [
            (serde_json::json!({"enable_thinking": false}), 8),
            (
                serde_json::json!({"enable_thinking": false, "reasoning_effort": "high"}),
                8,
            ),
            (
                serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}}),
                8,
            ),
            (serde_json::json!({"reasoning_effort": "none"}), 8),
            (serde_json::json!({}), 512),
            (
                serde_json::json!({"enable_thinking": true, "reasoning_effort": "none"}),
                512,
            ),
            (serde_json::json!({"reasoning_effort": "low"}), 8),
            (serde_json::json!({"reasoning_effort": "minimal"}), 8),
            (serde_json::json!({"reasoning_effort": "medium"}), 32),
            (serde_json::json!({"reasoning_effort": "high"}), 256),
            (serde_json::json!({"reasoning_effort": "max"}), 512),
        ] {
            let prompt = muse_prompt(fields.clone()).unwrap_or_else(|e| panic!("{fields}: {e}"));
            assert!(
                prompt.contains(&format!("Reasoning strength: {strength}.")),
                "{fields}: {prompt}"
            );
            assert!(prompt.ends_with("<|start|>assistant"), "{fields}");
        }
        // As on every template: a word it does not take is the caller's 400.
        assert!(matches!(
            muse_prompt(serde_json::json!({"reasoning_effort": "bogus"})),
            Err(PromptRenderError::Rejected(_))
        ));
    }

    /// "minimal" falls back to "low" for Muse Glimmer only: another template
    /// that rejects it keeps the caller's 400.
    #[test]
    fn minimal_effort_falls_back_only_for_muse() {
        let env = build_chat_env(QWEN38_TEMPLATE).unwrap();
        let render = |w: &str| {
            render_or_fallback(
                Some(&env),
                &[msg("user", "hi")],
                "",
                "",
                true,
                EffortArgs {
                    mapped: Some("high"),
                    raw: Some(w),
                    explicit_thinking: false,
                    template_words: true,
                },
                None,
            )
        };
        assert!(render("low").is_ok());
        assert!(matches!(
            render("minimal"),
            Err(PromptRenderError::Rejected(_))
        ));
    }

    /// Reasoning sent back, as the reply's `<think>` block or as
    /// `reasoning_content`, is rendered as the private message it was.
    #[test]
    fn muse_history_keeps_reasoning_private() {
        for turn in [
            serde_json::json!({"role": "assistant", "content": "<think>Easy.</think>Paris."}),
            serde_json::json!({"role": "assistant", "content": "Paris.",
                "reasoning_content": "Easy."}),
        ] {
            let prompt = muse_prompt(serde_json::json!({"messages": [
                {"role": "user", "content": "Capital?"},
                turn,
                {"role": "user", "content": "Sure?"},
            ]}))
            .unwrap();
            assert!(
                prompt.ends_with(
                    "<|start|>user<|message|>Capital?<|eot|>\
                     <|start|>assistant to=self<|message|>Easy.<|eom|>\
                     <|start|>assistant to=user<|message|>Paris.<|eot|>\
                     <|start|>user<|message|>Sure?<|eot|><|start|>assistant"
                ),
                "{prompt}"
            );
        }
    }

    #[test]
    fn reasoning_effort_maps_openai_vocabulary_to_glm_levels() {
        // Omitted must resolve to "high", not undefined (Max) — the defect
        // this mapping exists to close.
        assert_eq!(
            chat_request(serde_json::json!({})).effective_reasoning_effort(),
            "high"
        );
        // "none" belongs in the conservative bucket, not with xhigh/max: it
        // signals *less* than minimal effort, and grouping it with the
        // expensive values would silently escalate whenever thinking stays on
        // despite "none" (see reasoning_effort_none_plus_explicit_thinking_stays_high).
        for cheap in ["minimal", "low", "medium", "high", "none"] {
            assert_eq!(
                chat_request(serde_json::json!({ "reasoning_effort": cheap }))
                    .effective_reasoning_effort(),
                "high",
                "{cheap} should map to high"
            );
        }
        // An explicit choice of xhigh/max is distinguishable from omission at
        // the Rust type level (a literal "max"), even though both currently
        // render the same template output — see effective_reasoning_effort's
        // doc comment.
        for expensive in ["xhigh", "max"] {
            assert_eq!(
                chat_request(serde_json::json!({ "reasoning_effort": expensive }))
                    .effective_reasoning_effort(),
                "max",
                "{expensive} should map to max"
            );
        }
        // Unrecognised: conservative default, never silently escalate to Max.
        assert_eq!(
            chat_request(serde_json::json!({ "reasoning_effort": "bogus" }))
                .effective_reasoning_effort(),
            "high"
        );
    }

    #[test]
    fn reasoning_effort_none_disables_thinking_unless_explicit() {
        // "none" with no explicit toggle: thinking goes off.
        assert!(
            !chat_request(serde_json::json!({ "reasoning_effort": "none" }))
                .effective_enable_thinking()
        );

        // "none" cannot override an explicit `enable_thinking: true` — the
        // direct instruction from a client that has the toggle wins.
        assert!(chat_request(serde_json::json!({
            "reasoning_effort": "none",
            "enable_thinking": true,
        }))
        .effective_enable_thinking());

        // Omitted reasoning_effort, omitted enable_thinking: still on.
        assert!(chat_request(serde_json::json!({})).effective_enable_thinking());

        // Explicit enable_thinking: false stands on its own, no reasoning_effort needed.
        assert!(
            !chat_request(serde_json::json!({ "enable_thinking": false }))
                .effective_enable_thinking()
        );
    }

    #[test]
    fn reasoning_effort_none_plus_explicit_thinking_stays_high_not_max() {
        // A client that asks for "none" but separately keeps thinking on via
        // an explicit toggle asked for less reasoning, not more — the template
        // value must not fall into the Max bucket just because "none" also
        // disables thinking in the common (no-override) case.
        let req = chat_request(serde_json::json!({
            "reasoning_effort": "none",
            "enable_thinking": true,
        }));
        assert!(req.effective_enable_thinking(), "explicit toggle wins");
        assert_eq!(
            req.effective_reasoning_effort(),
            "high",
            "\"none\" must not silently escalate to Max once thinking stays on"
        );
    }

    #[test]
    fn chat_template_kwargs_enable_thinking_outranks_everything() {
        // kwargs alone.
        assert!(!chat_request(serde_json::json!({
            "chat_template_kwargs": { "enable_thinking": false }
        }))
        .effective_enable_thinking());

        // kwargs beats the legacy top-level toggle.
        assert!(chat_request(serde_json::json!({
            "chat_template_kwargs": { "enable_thinking": true },
            "enable_thinking": false,
        }))
        .effective_enable_thinking());

        // kwargs beats "none" too — a client that used the vLLM/SGLang
        // toggle gets what it asked for, not the OpenAI-shaped off-switch.
        assert!(chat_request(serde_json::json!({
            "chat_template_kwargs": { "enable_thinking": true },
            "reasoning_effort": "none",
        }))
        .effective_enable_thinking());

        // Unrelated members must not error and must not affect resolution —
        // the map is free-form in the ecosystem.
        assert!(chat_request(serde_json::json!({
            "chat_template_kwargs": { "some_other_kwarg": "value" }
        }))
        .effective_enable_thinking());

        // Absent entirely: unchanged from before this field existed.
        assert!(chat_request(serde_json::json!({})).effective_enable_thinking());
    }

    #[test]
    fn tools_without_a_chat_template_are_refused() {
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let tools = vec![Tool {
            r#type: "function".into(),
            function: serde_json::json!({"name": "get_weather"}),
        }];
        let err = render_or_fallback(
            None,
            &msgs,
            "",
            "",
            true,
            EffortArgs {
                mapped: None,
                raw: None,
                ..Default::default()
            },
            Some(&tools),
        )
        .expect_err("no template + tools must not be answered");
        assert!(matches!(err, PromptRenderError::Rejected(_)), "{err:?}");

        assert!(
            render_or_fallback(
                None,
                &msgs,
                "",
                "",
                true,
                EffortArgs {
                    mapped: None,
                    raw: None,
                    ..Default::default()
                },
                None
            )
            .is_ok(),
            "tool-less requests still render without a template"
        );
    }

    #[test]
    fn raise_exception_is_a_client_error_not_a_fallback() {
        // A template validating its own input (Gemma on a system message,
        // Mistral on non-alternating roles) is not an engine bug, and other
        // engines surface it. Swallowing it into the legacy formatter turns a
        // 400 into a plausible-looking 200.
        let env = build_chat_env(r#"{{ raise_exception("system role not supported") }}"#).unwrap();
        let msgs = [ChatMessage {
            role: "system".into(),
            content: "be nice".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        match render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "",
            true,
            EffortArgs {
                mapped: None,
                raw: None,
                ..Default::default()
            },
            None,
        ) {
            Err(PromptRenderError::Rejected(m)) => {
                assert!(m.contains("system role not supported"), "{m}")
            }
            other => panic!("expected Rejected, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn tools_without_template_return_400_not_200() {
        let app = make_app().await; // no chat template
        let payload = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "weather in Paris?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            "stream": false
        });
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn tool_choice_shape_is_validated_before_the_engine() {
        // a templated app, so the only thing that can 400 here is tool_choice
        let app = make_tool_app().await;
        for (choice, want) in [
            (serde_json::json!("sometimes"), StatusCode::BAD_REQUEST),
            (
                serde_json::json!({"type": "function", "function": {"name": "get_time"}}),
                StatusCode::BAD_REQUEST,
            ),
            (
                serde_json::json!({"type": "function"}),
                StatusCode::BAD_REQUEST,
            ),
            (
                serde_json::json!({"type": "function", "function": {"name": "get_weather"}}),
                StatusCode::OK,
            ),
            (serde_json::json!("required"), StatusCode::OK),
        ] {
            let payload = serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "weather in Paris?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": choice,
                "stream": false
            });
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), want, "{choice}");
        }
    }

    #[test]
    fn tool_schema_key_order_is_alphabetical_not_client_order() {
        // Pins a known divergence rather than hiding it. `Tool.function` is a
        // `serde_json::Value`, whose map is a BTreeMap without the
        // `preserve_order` feature, so a client's `{name, description}` reaches
        // the prompt as `{description, name}`. transformers and vLLM preserve
        // client order. This test fails the day that feature is enabled, which
        // is the point — the goldens above must be regenerated with it.
        let tools = vec![Tool {
            r#type: "function".into(),
            function: serde_json::json!({"name": "b", "description": "a"}),
        }];
        let env = build_chat_env("{{ tools[0].function | tojson }}").unwrap();
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let out = render_with_chat_env(&env, &msgs, "", "", true, None, Some(&tools)).unwrap();
        assert_eq!(out, r#"{"description": "a", "name": "b"}"#);
    }

    #[test]
    fn strftime_now_returns_a_real_date_and_rejects_bad_formats() {
        // A stubbed empty string here reads as a model quirk downstream, not a
        // bug: Llama-3.2 templates put the result straight into the system
        // prompt.
        let env = build_chat_env(r#"{{ strftime_now("%Y") }}"#).unwrap();
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let out = render_with_chat_env(&env, &msgs, "", "", true, None, None).unwrap();
        assert_eq!(out.len(), 4, "expected a 4-digit year, got {out:?}");
        assert!(out.chars().all(|c| c.is_ascii_digit()), "{out:?}");

        // The date is rendered in UTC, as with chrono's `Utc::now()`.
        let utc = build_chat_env(r#"{{ strftime_now("%Z") }}"#).unwrap();
        let out = render_with_chat_env(&utc, &msgs, "", "", true, None, None).unwrap();
        assert_eq!(out, "UTC");

        let bad = build_chat_env(r#"{{ strftime_now("%J") }}"#).unwrap();
        assert!(
            render_with_chat_env(&bad, &msgs, "", "", true, None, None).is_err(),
            "an unsupported strftime specifier must error, not render empty"
        );
    }

    #[test]
    fn renderer_forwards_assistant_tool_calls_and_tool_result() {
        let env = build_chat_env(TOOL_TEMPLATE).unwrap();
        let msgs = [
            ChatMessage {
                role: "assistant".into(),
                content: "".into(),
                name: None,
                tool_calls: Some(vec![ToolCall {
                    id: "call_1".into(),
                    r#type: "function".into(),
                    function: FunctionCall {
                        name: "get_weather".into(),
                        arguments: "{}".into(),
                    },
                }]),
                tool_call_id: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: "18C".into(),
                name: Some("get_weather".into()),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
            },
        ];
        let out = render_with_chat_env(&env, &msgs, "", "", true, None, None).unwrap();
        assert!(
            out.contains("[CALLS:get_weather]"),
            "assistant tool_calls not rendered: {out}"
        );
        assert!(
            out.contains("[TCID:call_1]"),
            "tool_call_id not rendered: {out}"
        );
    }

    #[test]
    fn build_choice_emits_tool_calls_when_parsed() {
        let (m, fr) = build_choice(
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>"
                .into(),
            &Some(serde_json::json!("auto")),
            true,
            true,
            None,
        );
        assert_eq!(fr, "tool_calls");
        assert!(m.content.is_none());
        assert_eq!(m.tool_calls.unwrap()[0].function.name, "get_weather");
    }

    #[test]
    fn build_choice_none_skips_parse() {
        let (m, fr) = build_choice(
            "<tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>".into(),
            &Some(serde_json::json!("none")),
            true,
            true,
            None,
        );
        assert_eq!(fr, "stop");
        assert!(m.tool_calls.is_none());
        assert!(m.content.is_some());
    }

    #[test]
    fn build_choice_no_tools_skips_parse() {
        // tools absent -> never parse, even if output looks like a tool call.
        let (m, fr) = build_choice(
            "<tool_call>{\"name\":\"x\",\"arguments\":{}}</tool_call>".into(),
            &Some(serde_json::json!("auto")),
            false,
            true,
            None,
        );
        assert_eq!(fr, "stop");
        assert!(m.tool_calls.is_none());
        assert!(m.content.is_some());
    }

    #[test]
    fn build_choice_disarmed_still_parses_call_with_think_close_in_arguments() {
        // End-to-end (through build_choice) version of the regression test:
        // thinking off must not lose a real call whose arguments literally
        // contain "</think>".
        let (m, fr) = build_choice(
            r#"<tool_call>{"name":"echo","arguments":{"text":"</think>"}}</tool_call>"#.into(),
            &Some(serde_json::json!("auto")),
            true,
            false,
            None,
        );
        assert_eq!(fr, "tool_calls");
        assert_eq!(m.tool_calls.unwrap()[0].function.name, "echo");
    }

    #[test]
    fn build_choice_plain_is_stop() {
        let (m, fr) = build_choice("hello".into(), &None, true, true, None);
        assert_eq!(fr, "stop");
        assert!(m.tool_calls.is_none());
        assert_eq!(m.content.as_deref(), Some("hello"));
    }

    #[tokio::test]
    async fn tool_request_returns_tool_calls_finish_e2e() {
        let app = make_tool_app().await;
        let tc =
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>";
        let payload = serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":tc}],
            "tool_choice":"auto","tools":[{"type":"function","function":{"name":"get_weather"}}],"stream":false});
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let v: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
        assert!(v["choices"][0]["message"]["content"].is_null());
        assert_eq!(
            v["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
    }

    #[tokio::test]
    async fn streaming_tool_request_emits_indexed_tool_delta() {
        let app = make_tool_app().await;
        let tc =
            "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>";
        let payload = serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":tc}],
            "tool_choice":"auto","tools":[{"type":"function","function":{"name":"get_weather"}}],"stream":true});
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        let (mut saw_tool, mut saw_finish) = (false, false);
        for line in body.lines().filter_map(|l| l.strip_prefix("data: ")) {
            if line.trim() == "[DONE]" {
                continue;
            }
            let v: Value = serde_json::from_str(line).unwrap();
            let d = &v["choices"][0]["delta"];
            if d.get("tool_calls").is_some() {
                saw_tool = true;
                assert_eq!(d["tool_calls"][0]["index"], 0);
                assert_eq!(d["tool_calls"][0]["function"]["name"], "get_weather");
                assert_eq!(d["role"], "assistant");
            }
            if v["choices"][0]["finish_reason"] == "tool_calls" {
                saw_finish = true;
            }
        }
        assert!(saw_tool, "no tool_calls delta: {body}");
        assert!(saw_finish, "no tool_calls finish: {body}");
        // The call's own text is withheld, never sent as content.
        assert!(!body.contains("<tool_call>"), "marker leaked: {body}");
    }

    #[tokio::test]
    async fn streaming_non_tool_is_per_token_with_stop() {
        let app = make_app().await;
        let payload = serde_json::json!({"model":"mock-model",
            "messages":[{"role":"user","content":"alpha bravo charlie"}],"stream":true});
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(body.contains("\"finish_reason\":\"stop\""), "{body}");
        assert!(
            !body.contains("tool_calls"),
            "non-tool stream must not mention tool_calls: {body}"
        );
    }

    #[tokio::test]
    async fn streaming_tool_engine_error_emits_error_event() {
        let app = make_tool_app().await;
        let payload = serde_json::json!({"model":"mock-model",
            "messages":[{"role":"user","content":"__engine_error__"}],
            "tool_choice":"auto","tools":[{"type":"function","function":{"name":"x"}}],"stream":true});
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(
            body.contains("\"object\":\"error\""),
            "expected SSE error event: {body}"
        );
        assert!(!body.contains("tool_calls"), "{body}");
    }

    /// Feed every piece but the last, finish with the last. Returns each
    /// released content piece (the finish content last) and parsed calls.
    fn run_splitter(pieces: &[&str], thinking: bool) -> (Vec<String>, Option<Vec<ToolCall>>) {
        let mut s = ToolStreamSplitter::new(thinking);
        let (last, body) = pieces.split_last().unwrap();
        let mut out: Vec<String> = body.iter().map(|p| s.feed(p).to_owned()).collect();
        match s.finish(last) {
            ToolStreamEnd::Content(c) => {
                out.push(c.to_owned());
                (out, None)
            }
            ToolStreamEnd::ToolCalls { content, calls } => {
                out.push(content.to_owned());
                (out, Some(calls))
            }
        }
    }

    const WEATHER_CALL: &str =
        r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#;

    #[test]
    fn tool_splitter_streams_plain_text_as_it_arrives() {
        let (out, calls) = run_splitter(&["Hello ", "world", "!", ""], false);
        assert_eq!(out, ["Hello ", "world", "!", ""]);
        assert!(calls.is_none());
        // A `<` that turns out not to open a marker is held, then released.
        let (out, calls) = run_splitter(&["a <", "b>bold</b>", ""], false);
        assert_eq!(out, ["a ", "<b>bold</b>", ""]);
        assert!(calls.is_none());
        // Leading whitespace is held across feeds until the first real
        // byte decides, then released with it.
        let (out, calls) = run_splitter(&[" ", "\n", "  ", "Hi", " there", ""], false);
        assert_eq!(out, ["", "", "", " \n  Hi", " there", ""]);
        assert!(calls.is_none());
    }

    #[test]
    fn tool_splitter_streams_text_before_a_split_marker_and_parses_the_call() {
        let call_rest = &WEATHER_CALL["<tool_".len()..];
        let (out, calls) = run_splitter(&["Let me check. <tool_", call_rest, "\n"], false);
        assert_eq!(out, ["Let me check. ", "", ""]);
        let calls = calls.expect("call parsed");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].function.arguments).unwrap(),
            serde_json::json!({"city":"Paris"})
        );
    }

    #[test]
    fn tool_splitter_releases_a_malformed_call_as_content() {
        let pieces = ["Try <tool_call>{\"name\":", "\"oops\"", " and more"];
        let (out, calls) = run_splitter(&pieces, false);
        assert!(calls.is_none());
        assert_eq!(out[..2], ["Try ", ""]);
        assert_eq!(out.concat(), pieces.concat());
    }

    #[test]
    fn tool_splitter_holds_whole_output_dialects_until_the_end() {
        // Bare-JSON call: nothing streams, the call is parsed at the end.
        let (out, calls) = run_splitter(
            &["\n", "{\"name\":\"get_weather\",", "\"arguments\":{}}", ""],
            false,
        );
        assert_eq!(out, ["", "", "", ""]);
        assert_eq!(
            calls.expect("bare JSON call")[0].function.name,
            "get_weather"
        );
        // Bare JSON that is data, not a call: held, then released whole.
        let (out, calls) = run_splitter(&["{\"name\":", "\"Alice\",\"age\":30}", ""], false);
        assert!(calls.is_none());
        assert_eq!(out, ["", "", "{\"name\":\"Alice\",\"age\":30}"]);
        // Llama-3.1 `<|python_tag|>`, split mid-marker.
        let (out, calls) = run_splitter(
            &[
                "<|py",
                "thon_tag|>{\"name\":\"f\",",
                "\"parameters\":{}}",
                "",
            ],
            false,
        );
        assert_eq!(out, ["", "", "", ""]);
        assert_eq!(calls.expect("python_tag call")[0].function.name, "f");
    }

    #[test]
    fn tool_splitter_releases_a_scratchpad_draft_and_parses_the_real_call() {
        let draft = r#"<tool_call>{"name":"draft","arguments":{}}</tool_call>"#;
        // Draft held while reasoning, released once `</think>` (split across
        // chunks) closes the scratchpad; no real call follows.
        let pieces = ["<think>maybe ", draft, " no.</thi", "nk>Answer: 42", ""];
        let (out, calls) = run_splitter(&pieces, true);
        assert!(calls.is_none());
        assert_eq!(out[0], "<think>maybe ");
        assert_eq!(out[1], "");
        assert_eq!(out[2], "");
        assert_eq!(out[3], format!("{draft} no.</think>Answer: 42"));
        assert_eq!(out.concat(), pieces.concat());
        // Draft in the scratchpad, real call after it: only the real call.
        let real = r#"<tool_call>{"name":"real","arguments":{}}</tool_call>"#;
        let (out, calls) = run_splitter(&["<think>", draft, "</think>", real, ""], true);
        let calls = calls.expect("real call parsed");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "real");
        assert_eq!(out.concat(), format!("<think>{draft}</think>"));
        // Thinking off: `</think>` means nothing, the first call is the call.
        let (_, calls) = run_splitter(&["<think>", draft, "</think>", real, ""], false);
        assert_eq!(calls.expect("calls")[0].function.name, "draft");
    }

    #[test]
    fn tool_splitter_keeps_multibyte_chars_whole() {
        let call_rest = &WEATHER_CALL["<tool".len()..];
        let (out, calls) = run_splitter(&["héllo ", "日本", "語 <tool", call_rest, ""], false);
        assert_eq!(out.concat(), "héllo 日本語 ");
        assert!(calls.is_some());
        let (out, calls) = run_splitter(&["日", "本語 <", "ü>", ""], false);
        assert!(calls.is_none());
        assert_eq!(out, ["日", "本語 ", "<ü>", ""]);
    }

    #[test]
    fn tool_splitter_decision_matches_the_buffered_parse_at_every_split() {
        let draft = r#"<tool_call>{"name":"draft","arguments":{}}</tool_call>"#;
        let inputs = [
            "plain answer with <b>tags</b>, 日本 and a lone <".to_owned(),
            "Use <tool_call> tags like this: <tool_call>{broken</tool_call>".to_owned(),
            format!("Sure — {WEATHER_CALL} trailing"),
            format!("<think>plan {draft}</think>Done."),
            format!("<think>plan</think>\n{WEATHER_CALL}"),
            "  {\"name\":\"Alice\",\"age\":30}".to_owned(),
            "<|python_tag|>{\"name\":\"f\",\"parameters\":{}}".to_owned(),
            "<think>plan</think> \n {\"name\":\"f\",\"arguments\":{}}".to_owned(),
            "<think> plan</think>  \n then text".to_owned(),
        ];
        // Call ids are random; the decision is the (name, arguments) list.
        let functions = |calls: Option<Vec<ToolCall>>| {
            calls.map(|c| {
                c.into_iter()
                    .map(|c| (c.function.name, c.function.arguments))
                    .collect::<Vec<_>>()
            })
        };
        for input in &inputs {
            for thinking in [false, true] {
                let expected = functions(parse_tool_calls(tool_call_scan_text(input, thinking)));
                for i in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
                    let (out, calls) = run_splitter(&[&input[..i], &input[i..], ""], thinking);
                    let streamed = out.concat();
                    assert_eq!(functions(calls), expected, "{input:?} split at {i}");
                    if expected.is_none() {
                        assert_eq!(&streamed, input, "split at {i}");
                    } else {
                        assert!(input.starts_with(&streamed), "{input:?} split at {i}");
                        let scanned = input.len() - tool_call_scan_text(input, thinking).len();
                        assert!(
                            streamed.len() <= scanned
                                || !streamed[scanned..].contains(TOOL_CALL_OPEN),
                            "{input:?} split at {i} leaked a marker: {streamed:?}"
                        );
                    }
                }
            }
        }
    }

    /// Emits `parts[0]`, then nothing until `release` is set, then the rest
    /// and a final chunk (an error chunk when `fail`), so a test can read
    /// frames while generation is provably still running.
    struct GatedEngine {
        parts: Vec<String>,
        release: Arc<std::sync::atomic::AtomicBool>,
        fail: bool,
        pending: Option<(cascadia_types::TaskId, usize)>,
    }

    impl cascadia_engine::Engine for GatedEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> cascadia_engine::EngineResult<()> {
            self.pending = Some((task.task_id, 0));
            Ok(())
        }
        fn step(&mut self) -> cascadia_engine::EngineResult<Vec<(cascadia_types::TaskId, Chunk)>> {
            let Some((id, i)) = self.pending.take() else {
                return Ok(Vec::new());
            };
            if i > 0 && !self.release.load(Ordering::SeqCst) {
                self.pending = Some((id, i));
                return Ok(Vec::new());
            }
            if let Some(part) = self.parts.get(i) {
                let chunk = Chunk::token(&id, i as i64, part.clone());
                self.pending = Some((id.clone(), i + 1));
                return Ok(vec![(id, chunk)]);
            }
            let last = if self.fail {
                Chunk::error(&id, "gated engine failure")
            } else {
                Chunk::final_marker(&id, "")
                    .with_finish_reason(cascadia_types::FinishReason::Stop)
                    .with_prompt_tokens(5)
                    .with_completion_tokens(self.parts.len() as u32)
            };
            Ok(vec![(id, last)])
        }
    }

    struct GatedBuilder(GatedEngine);

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for GatedBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> cascadia_engine::EngineResult<()> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> cascadia_engine::EngineResult<cascadia_engine::LoadStream> {
            Ok(Box::pin(stream::empty()))
        }
        fn build(
            self: Box<Self>,
        ) -> cascadia_engine::EngineResult<Box<dyn cascadia_engine::Engine>> {
            Ok(Box::new(self.0))
        }
    }

    /// Router over a [`GatedEngine`] with a template that renders tools, so
    /// tool requests are accepted. Returns the gate.
    async fn gated_app(parts: &[&str], fail: bool) -> (Router, Arc<std::sync::atomic::AtomicBool>) {
        let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Runner::new(Box::new(GatedBuilder(GatedEngine {
            parts: parts.iter().map(|p| (*p).to_owned()).collect(),
            release: release.clone(),
            fail,
            pending: None,
        })));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        (
            make_router_with_config(Arc::new(runner), "mock-model", cfg),
            release,
        )
    }

    fn tool_stream_request() -> Request<Body> {
        let payload = serde_json::json!({"model":"mock-model",
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"get_weather"}}],
            "stream":true,"stream_options":{"include_usage":true}});
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap()
    }

    /// JSON events of an SSE body, `[DONE]` excluded.
    fn sse_events(body: &str) -> Vec<Value> {
        body.lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|l| l.trim() != "[DONE]")
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    fn streamed_content(events: &[Value]) -> String {
        events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
            .collect()
    }

    #[tokio::test]
    async fn streaming_tools_sends_content_before_generation_ends() {
        let (app, release) = gated_app(&["Checking ", "the weather. ", WEATHER_CALL], false).await;
        let resp = app.oneshot(tool_stream_request()).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body = resp.into_body().into_data_stream();
        // The engine is gated after its first token: this frame can only
        // arrive if content streams while generation is still running.
        let first = loop {
            let frame = tokio::time::timeout(std::time::Duration::from_secs(10), body.next())
                .await
                .expect("content frame while generation is gated")
                .expect("body still open")
                .unwrap();
            if !frame.is_empty() {
                break String::from_utf8(frame.to_vec()).unwrap();
            }
        };
        let events = sse_events(&first);
        assert_eq!(events.len(), 1, "{first}");
        assert_eq!(events[0]["choices"][0]["delta"]["content"], "Checking ");
        assert!(
            events[0]["choices"][0]["finish_reason"].is_null(),
            "{first}"
        );
        release.store(true, Ordering::SeqCst);
        let mut rest = String::new();
        while let Some(frame) = body.next().await {
            rest.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
        }
        assert!(rest.trim_end().ends_with("data: [DONE]"), "{rest}");
        assert!(!rest.contains("<tool_call>"), "marker leaked: {rest}");
        let events = sse_events(&rest);
        assert_eq!(streamed_content(&events), "the weather. ");
        let call_events: Vec<_> = events
            .iter()
            .filter(|e| e["choices"][0]["delta"].get("tool_calls").is_some())
            .collect();
        assert_eq!(call_events.len(), 1, "{rest}");
        let call = &call_events[0]["choices"][0]["delta"]["tool_calls"][0];
        assert_eq!(call["index"], 0);
        assert_eq!(call["type"], "function");
        assert_eq!(call["function"]["name"], "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(),
            serde_json::json!({"city":"Paris"})
        );
        let finishes: Vec<_> = events
            .iter()
            .filter_map(|e| e["choices"][0]["finish_reason"].as_str())
            .collect();
        assert_eq!(finishes, ["tool_calls"], "{rest}");
        let usage = events.last().unwrap();
        assert!(usage["choices"].as_array().unwrap().is_empty(), "{rest}");
        assert_eq!(
            usage["usage"],
            serde_json::json!({"prompt_tokens":5,"completion_tokens":3,"total_tokens":8})
        );
    }

    /// Sum of the custom per-frame `n_tokens` across an SSE body.
    fn frame_tokens(events: &[Value]) -> u64 {
        events.iter().filter_map(|e| e["n_tokens"].as_u64()).sum()
    }

    #[tokio::test]
    async fn streaming_tools_counts_every_token_in_exactly_one_frame() {
        let pieces: Vec<&str> = WEATHER_CALL.split_inclusive([',', ':']).collect();
        assert!(pieces.len() >= 5, "{pieces:?}");
        let mut with_text = vec!["Checking ", "the weather. "];
        with_text.extend(&pieces);
        for parts in [pieces.clone(), with_text] {
            let (app, release) = gated_app(&parts, false).await;
            release.store(true, Ordering::SeqCst);
            let resp = app.oneshot(tool_stream_request()).await.unwrap();
            let body = String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec())
                .unwrap();
            assert!(body.contains("\"finish_reason\":\"tool_calls\""), "{body}");
            let events = sse_events(&body);
            // The gated engine emits one token per part.
            assert_eq!(frame_tokens(&events), parts.len() as u64, "{body}");
        }
    }

    #[tokio::test]
    async fn streaming_tools_sends_two_calls_in_one_indexed_delta() {
        let second = r#"<tool_call>{"name":"get_time","arguments":{"tz":"CET"}}</tool_call>"#;
        let (app, release) = gated_app(&[WEATHER_CALL, "\n", second], false).await;
        release.store(true, Ordering::SeqCst);
        let resp = app.oneshot(tool_stream_request()).await.unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        let events = sse_events(&body);
        let call_events: Vec<_> = events
            .iter()
            .filter(|e| e["choices"][0]["delta"].get("tool_calls").is_some())
            .collect();
        assert_eq!(call_events.len(), 1, "{body}");
        let calls = call_events[0]["choices"][0]["delta"]["tool_calls"]
            .as_array()
            .unwrap();
        let summary: Vec<_> = calls
            .iter()
            .map(|c| {
                (
                    c["index"].as_u64().unwrap(),
                    c["function"]["name"].as_str().unwrap(),
                )
            })
            .collect();
        assert_eq!(summary, [(0, "get_weather"), (1, "get_time")], "{body}");
        assert_ne!(calls[0]["id"], calls[1]["id"], "{body}");
        let finishes: Vec<_> = events
            .iter()
            .filter_map(|e| e["choices"][0]["finish_reason"].as_str())
            .collect();
        assert_eq!(finishes, ["tool_calls"], "{body}");
        assert_eq!(streamed_content(&events), "", "{body}");
    }

    #[tokio::test]
    async fn streaming_tools_without_a_call_streams_every_chunk() {
        let (app, release) = gated_app(&["Hello ", "world", "!"], false).await;
        release.store(true, Ordering::SeqCst);
        let resp = app.oneshot(tool_stream_request()).await.unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(!body.contains("tool_calls"), "{body}");
        let events = sse_events(&body);
        let pieces: Vec<_> = events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
            .filter(|c| !c.is_empty())
            .collect();
        assert_eq!(pieces, ["Hello ", "world", "!"], "{body}");
        let finishes: Vec<_> = events
            .iter()
            .filter_map(|e| e["choices"][0]["finish_reason"].as_str())
            .collect();
        assert_eq!(finishes, ["stop"], "{body}");
        assert_eq!(events.last().unwrap()["usage"]["total_tokens"], 8, "{body}");
    }

    #[tokio::test]
    async fn streaming_tools_error_after_content_ends_with_error_event() {
        let (app, release) = gated_app(&["Checking ", "more "], true).await;
        release.store(true, Ordering::SeqCst);
        let resp = app.oneshot(tool_stream_request()).await.unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
        let events = sse_events(&body);
        assert_eq!(streamed_content(&events), "Checking more ");
        assert_eq!(events.last().unwrap()["object"], "error", "{body}");
        assert!(!body.contains("tool_calls"), "{body}");
        assert!(!body.contains("\"usage\""), "{body}");
    }

    // Helper: GET /metrics, return the exposition text.
    async fn scrape_metrics(app: Router) -> (StatusCode, String, String) {
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let content_type = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        let body = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        (
            status,
            content_type,
            String::from_utf8(body.to_vec()).unwrap(),
        )
    }

    // #16 smoke test: real requests populate the request-, generation-, and
    // engine-level metrics, and /metrics serves them in text exposition
    // format. Uses a DEDICATED model id — the registry is process-global and
    // other tests in this binary run concurrently, so assertions must be
    // isolated by label, and on counters only assert presence (not exact
    // values shared with other tests' traffic).
    #[tokio::test]
    async fn metrics_endpoint_exposes_request_and_generation_metrics() {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("metrics-probe-model", "CPU"),
            )
            .await
            .unwrap();
        let app = make_router(Arc::new(runner), "metrics-probe-model");

        // Before traffic: the endpoint serves and the label-less families
        // are already registered.
        let (status, content_type, text) = scrape_metrics(app.clone()).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(content_type, "text/plain; version=0.0.4");
        assert!(text.contains("cascadia_inflight_tasks"), "{text}");

        // One real (mock-engine) chat completion.
        let (status, _) = post_chat(
            app.clone(),
            serde_json::json!({
                "model": "metrics-probe-model",
                "messages": [{"role": "user", "content": "alpha bravo charlie delta"}],
                "max_tokens": 2,
                "stream": false,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let (_, _, text) = scrape_metrics(app).await;
        // Request-level: counted against the MATCHED route + status. (The
        // prometheus text encoder emits label pairs sorted by name.)
        assert!(
            text.contains(
                "cascadia_http_requests_total{endpoint=\"/v1/chat/completions\",status=\"200\"}"
            ),
            "{text}"
        );
        assert!(
            text.contains("cascadia_http_request_duration_seconds_count"),
            "{text}"
        );
        // Generation-level: tokens + TTFT + duration under the model label.
        assert!(
            text.contains("cascadia_tokens_generated_total{model=\"metrics-probe-model\"}"),
            "{text}"
        );
        assert!(
            text.contains("cascadia_generation_ttft_seconds_count{model=\"metrics-probe-model\"}"),
            "{text}"
        );
        assert!(
            text.contains(
                "cascadia_generation_duration_seconds_count{finish_reason=\"length\",model=\"metrics-probe-model\"}"
            ),
            "{text}"
        );
        // Engine-level: load + warmup gauges recorded by Runner::start.
        assert!(
            text.contains(
                "cascadia_engine_model_load_duration_seconds{device=\"CPU\",model=\"metrics-probe-model\"}"
            ),
            "{text}"
        );
        assert!(
            text.contains(
                "cascadia_engine_warmup_duration_seconds{device=\"CPU\",model=\"metrics-probe-model\"}"
            ),
            "{text}"
        );
    }

    /// Engine whose queue is always full: submit() fails QueueFull, the
    /// same "at capacity" 503 the permit gate produces.
    struct QueueFullEngine;

    impl cascadia_engine::Engine for QueueFullEngine {
        fn warmup(&mut self) {}
        fn submit(
            &mut self,
            _task: cascadia_types::GenerationTask,
        ) -> Result<(), cascadia_engine::EngineError> {
            Err(cascadia_engine::EngineError::QueueFull { queued: 8, cap: 8 })
        }
        fn step(
            &mut self,
        ) -> Result<Vec<(cascadia_types::TaskId, Chunk)>, cascadia_engine::EngineError> {
            Ok(Vec::new())
        }
    }

    struct QueueFullBuilder;

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for QueueFullBuilder {
        async fn connect(
            &mut self,
            _peers: PeerLayout,
        ) -> Result<(), cascadia_engine::EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, cascadia_engine::EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(
            self: Box<Self>,
        ) -> Result<Box<dyn cascadia_engine::Engine>, cascadia_engine::EngineError> {
            Ok(Box::new(QueueFullEngine))
        }
    }

    // An engine-queue-full 503 must count toward the same capacity-rejection
    // reason as the permit-gate 503 — engines cap pending tasks below the
    // default permit count, so this path is reachable at default config.
    #[tokio::test]
    async fn engine_queue_full_counts_capacity_rejection() {
        let capacity_before = cascadia_metrics::API_REJECTED_TOTAL
            .with_label_values(&["capacity"])
            .get();
        let runner = Runner::new(Box::new(QueueFullBuilder));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("queuefull-model", "CPU"),
            )
            .await
            .unwrap();
        let app = make_router(Arc::new(runner), "queuefull-model");
        let (status, _) = post_chat(
            app,
            serde_json::json!({
                "model": "queuefull-model",
                "messages": [{"role": "user", "content": "hi"}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let capacity_after = cascadia_metrics::API_REJECTED_TOTAL
            .with_label_values(&["capacity"])
            .get();
        assert!(
            capacity_after > capacity_before,
            "QueueFull 503 must count as a capacity rejection ({capacity_before} -> {capacity_after})"
        );
    }

    /// Engine that emits a token every step and NEVER finishes. Only
    /// `Runner::close()` can end a generation from it, which is what makes
    /// the teardown test deterministic: the no-progress wedge guard trips
    /// after 3 consecutive EMPTY steps, so an engine that stalls instead
    /// would race that guard rather than the shutdown.
    struct NeverEndingEngine {
        task: Option<cascadia_types::TaskId>,
        steps: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl cascadia_engine::Engine for NeverEndingEngine {
        fn warmup(&mut self) {}
        fn submit(
            &mut self,
            task: cascadia_types::GenerationTask,
        ) -> Result<(), cascadia_engine::EngineError> {
            self.task = Some(task.task_id);
            Ok(())
        }
        fn step(
            &mut self,
        ) -> Result<Vec<(cascadia_types::TaskId, Chunk)>, cascadia_engine::EngineError> {
            self.steps.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(match &self.task {
                Some(id) => vec![(id.clone(), Chunk::token(id, 0, "tok "))],
                None => Vec::new(),
            })
        }
    }

    struct NeverEndingBuilder(Arc<std::sync::atomic::AtomicUsize>);

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for NeverEndingBuilder {
        async fn connect(
            &mut self,
            _peers: PeerLayout,
        ) -> Result<(), cascadia_engine::EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: cascadia_types::ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, cascadia_engine::EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(
            self: Box<Self>,
        ) -> Result<Box<dyn cascadia_engine::Engine>, cascadia_engine::EngineError> {
            Ok(Box::new(NeverEndingEngine {
                task: None,
                steps: self.0.clone(),
            }))
        }
    }

    /// Server teardown mid-generation must reach the CLIENT as a failure.
    ///
    /// The non-streaming handler seeds `finish_reason = "stop"` and drains
    /// with `while let Some(chunk)`, so a bare end-of-stream builds a 200
    /// carrying the partial text — telling the caller the model finished
    /// normally while the server was going away. Anything persisting
    /// completions then records truncated output as complete.
    ///
    /// The runner unit tests assert the metric on both poll/drop orderings;
    /// this one covers what those cannot — the HTTP surface, on the
    /// NON-streaming path (the local SSE probe covered streaming only).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn teardown_mid_generation_fails_the_request_and_books_teardown() {
        const MODEL: &str = "api-teardown-model";
        let steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runner = Arc::new(Runner::new(Box::new(NeverEndingBuilder(steps.clone()))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage(MODEL, "CPU"),
            )
            .await
            .unwrap();
        let app = make_router(runner.clone(), MODEL);

        let req = tokio::spawn(post_chat(
            app,
            serde_json::json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "hello"}],
            }),
        ));

        // Wait until the generation is genuinely under way before shutting
        // down — otherwise the close could land before admission and the
        // request would fail as NotLoaded, which is a different path.
        while steps.load(std::sync::atomic::Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
        runner.close();

        let (status, body) = req.await.unwrap();
        assert_eq!(
            status,
            StatusCode::SERVICE_UNAVAILABLE,
            "teardown must not return 200: {body}"
        );
        assert!(
            body["error"]
                .as_str()
                .unwrap_or_default()
                .contains("shutting down"),
            "expected a shutdown error, got {body}"
        );

        let (_, buf) = cascadia_metrics::encode_text();
        let text = String::from_utf8(buf).unwrap();
        let needle = format!(
            "cascadia_generation_duration_seconds_count{{finish_reason=\"teardown\",model=\"{MODEL}\"}} 1"
        );
        assert!(text.contains(&needle), "missing {needle} in:\n{text}");
        // A restart is neither a client cancellation nor an engine fault.
        for reason in ["cancelled", "error"] {
            assert_eq!(
                cascadia_metrics::GENERATION_DURATION_SECONDS
                    .with_label_values(&[MODEL, reason])
                    .get_sample_count(),
                0,
                "teardown must not be booked as {reason}"
            );
        }
    }

    // Rejections that never reach the engine are counted by reason.
    #[tokio::test]
    async fn metrics_count_pre_engine_rejections() {
        let app = make_app().await;
        let (status, _) = post_chat(
            app.clone(),
            serde_json::json!({ "model": "mock-model", "messages": [] }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (_, _, text) = scrape_metrics(app).await;
        assert!(
            text.contains("cascadia_api_rejected_total{reason=\"empty_prompt\"}"),
            "{text}"
        );
    }

    // --- Generation defaults ----------------------------------------------

    /// A mock router whose server-wide generation defaults are `defaults`.
    async fn make_app_with_defaults(defaults: GenerationDefaults) -> Router {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            generation_defaults: defaults,
            ..Config::default()
        };
        make_router_with_config(Arc::new(runner), "mock-model", cfg)
    }

    /// `n` distinct words: the mock echoes one per token, so a prompt of `n`
    /// words finishes with `stop` after `n` tokens unless a limit cuts it.
    fn words(n: usize) -> String {
        (0..n)
            .map(|i| format!("w{i}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    async fn post_chat_big(app: Router, payload: serde_json::Value) -> (StatusCode, Value) {
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        (status, v)
    }

    async fn post_completions_big(app: Router, payload: serde_json::Value) -> (StatusCode, Value) {
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        (status, v)
    }

    #[tokio::test]
    async fn unset_chat_limit_runs_past_256_to_the_models_stop() {
        // No limit = until the model stops (here: the 300-word echo
        // ends), not the old silent 256-token cut.
        let (status, v) = post_chat_big(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": words(300)}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 300, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
        crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
    }

    #[tokio::test]
    async fn default_max_tokens_256_restores_the_old_cap_on_chat() {
        // `--default-max-tokens 256` reaches the API as this default.
        let defaults = GenerationDefaults {
            max_tokens: 256,
            ..GenerationDefaults::default()
        };
        let (status, v) = post_chat_big(
            make_app_with_defaults(defaults).await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": words(300)}],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 256, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
        crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
    }

    #[tokio::test]
    async fn unset_completions_limit_runs_past_256_to_the_models_stop() {
        // /v1/completions follows the same rule as chat.
        let (status, v) = post_completions_big(
            make_app().await,
            serde_json::json!({"model": "mock-model", "prompt": words(300)}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 300, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
        crate::spec_schema::assert_spec("CreateCompletionResponse", &v);
    }

    #[tokio::test]
    async fn default_max_tokens_256_restores_the_old_cap_on_completions() {
        let defaults = GenerationDefaults {
            max_tokens: 256,
            ..GenerationDefaults::default()
        };
        let (status, v) = post_completions_big(
            make_app_with_defaults(defaults).await,
            serde_json::json!({"model": "mock-model", "prompt": words(300)}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 256, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
        crate::spec_schema::assert_spec("CreateCompletionResponse", &v);
    }

    #[tokio::test]
    async fn completions_ignores_max_completion_tokens() {
        // /v1/completions has no `max_completion_tokens` in the spec: only
        // `max_tokens` limits it.
        let (status, v) = post_completions_big(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "prompt": "alpha bravo charlie delta echo",
                "max_tokens": 2,
                "max_completion_tokens": 4,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 2, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
        crate::spec_schema::assert_spec("CreateCompletionResponse", &v);
    }

    /// Records every task the API submits, then answers with one token.
    struct CaptureEngine {
        seen: Arc<parking_lot::Mutex<Vec<GenerationTask>>>,
        pending: Option<cascadia_types::TaskId>,
    }

    impl cascadia_engine::Engine for CaptureEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> cascadia_engine::EngineResult<()> {
            self.pending = Some(task.task_id.clone());
            self.seen.lock().push(task);
            Ok(())
        }
        fn step(&mut self) -> cascadia_engine::EngineResult<Vec<(cascadia_types::TaskId, Chunk)>> {
            let Some(id) = self.pending.take() else {
                return Ok(Vec::new());
            };
            Ok(vec![
                (id.clone(), Chunk::token(&id, 0, "ok")),
                (id.clone(), Chunk::final_marker(&id, "")),
            ])
        }
    }

    struct CaptureBuilder {
        seen: Arc<parking_lot::Mutex<Vec<GenerationTask>>>,
    }

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for CaptureBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> cascadia_engine::EngineResult<()> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> cascadia_engine::EngineResult<cascadia_engine::LoadStream> {
            Ok(Box::pin(stream::empty()))
        }
        fn build(
            self: Box<Self>,
        ) -> cascadia_engine::EngineResult<Box<dyn cascadia_engine::Engine>> {
            Ok(Box::new(CaptureEngine {
                seen: self.seen,
                pending: None,
            }))
        }
    }

    /// Non-default values, so a test can tell "the server default" from any
    /// hard-coded fallback (1.0, 0.0, 256, 4096).
    const TEST_DEFAULTS: GenerationDefaults = GenerationDefaults {
        max_tokens: 777,
        temperature: 0.7,
        temperature_unset: false,
        top_p: 0.9,
        context_window: Some(777),
    };

    /// Sends one request (`/v1/chat/completions` when `chat`, else
    /// `/v1/completions`) with `extra` merged in, through a capturing engine
    /// whose server defaults are [`TEST_DEFAULTS`]; returns the task the
    /// engine received.
    async fn captured_task(chat: bool, extra: serde_json::Value) -> GenerationTask {
        captured_task_with(TEST_DEFAULTS, chat, extra).await
    }

    /// [`captured_task`] with server defaults `defaults`.
    async fn captured_task_with(
        defaults: GenerationDefaults,
        chat: bool,
        extra: serde_json::Value,
    ) -> GenerationTask {
        captured_task_full(defaults, chat, extra, None, false).await
    }

    /// [`captured_task`] with the server's chat template set to `template`
    /// and the engine applying the template itself or not (sycl-llama).
    async fn captured_task_templated(
        chat: bool,
        extra: serde_json::Value,
        template: Option<&str>,
        engine_applies_template: bool,
    ) -> GenerationTask {
        captured_task_full(
            TEST_DEFAULTS,
            chat,
            extra,
            template,
            engine_applies_template,
        )
        .await
    }

    /// [`captured_task`] with server defaults, chat template and template
    /// ownership all given.
    async fn captured_task_full(
        defaults: GenerationDefaults,
        chat: bool,
        extra: serde_json::Value,
        template: Option<&str>,
        engine_applies_template: bool,
    ) -> GenerationTask {
        let seen = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let runner = Runner::new(Box::new(CaptureBuilder { seen: seen.clone() }));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            generation_defaults: defaults,
            chat_template: ChatTemplateConfig {
                template: template.map(str::to_owned),
                bos_token: None,
                eos_token: None,
            },
            engine_applies_template,
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let mut payload = if chat {
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
            })
        } else {
            serde_json::json!({"model": "mock-model", "prompt": "hi"})
        };
        payload
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let (status, v) = if chat {
            post_chat_big(app, payload).await
        } else {
            post_completions_big(app, payload).await
        };
        assert_eq!(status, StatusCode::OK, "{extra}: {v}");
        // A streamed answer is SSE, not one JSON body.
        if extra.get("stream") != Some(&serde_json::json!(true)) {
            let schema = if chat {
                "CreateChatCompletionResponse"
            } else {
                "CreateCompletionResponse"
            };
            crate::spec_schema::assert_spec(schema, &v);
        }
        let tasks = seen.lock();
        assert_eq!(tasks.len(), 1, "{extra}");
        tasks[0].clone()
    }

    async fn assert_unset_fields_take_server_defaults(chat: bool) {
        let t = captured_task(chat, serde_json::json!({})).await;
        assert_eq!(t.max_tokens, TEST_DEFAULTS.max_tokens);
        assert_eq!(t.temperature, TEST_DEFAULTS.temperature);
        assert_eq!(t.sampling.top_p, TEST_DEFAULTS.top_p);
    }

    async fn assert_explicit_fields_beat_server_defaults(chat: bool) {
        // An explicit 0 is a value (greedy), not "unset".
        let t = captured_task(
            chat,
            serde_json::json!({"temperature": 0, "top_p": 0.5, "max_tokens": 3}),
        )
        .await;
        assert_eq!(t.temperature, 0.0);
        assert_eq!(t.sampling.top_p, 0.5);
        assert_eq!(t.max_tokens, 3);
    }

    async fn assert_null_fields_are_unset(chat: bool) {
        // `null` is the same as omitting the field.
        let t = captured_task(
            chat,
            serde_json::json!({"temperature": null, "top_p": null, "max_tokens": null}),
        )
        .await;
        assert_eq!(t.max_tokens, TEST_DEFAULTS.max_tokens);
        assert_eq!(t.temperature, TEST_DEFAULTS.temperature);
        assert_eq!(t.sampling.top_p, TEST_DEFAULTS.top_p);
    }

    /// The task says whether its client streams, from the request's
    /// `stream` (unset = not streaming), on both endpoints: an engine that
    /// streams its writes answers a non-streamed client with its exact final
    /// text.
    #[tokio::test]
    async fn the_task_carries_whether_the_client_streams() {
        for chat in [true, false] {
            for (extra, want) in [
                (serde_json::json!({}), false),
                (serde_json::json!({"stream": false}), false),
                (serde_json::json!({"stream": true}), true),
            ] {
                let t = captured_task(chat, extra.clone()).await;
                assert_eq!(t.client_streams, want, "chat={chat} {extra}");
            }
        }
    }

    #[tokio::test]
    async fn chat_unset_fields_take_server_defaults() {
        assert_unset_fields_take_server_defaults(true).await;
    }

    #[tokio::test]
    async fn chat_explicit_fields_beat_server_defaults() {
        assert_explicit_fields_beat_server_defaults(true).await;
    }

    #[tokio::test]
    async fn chat_null_fields_are_unset() {
        assert_null_fields_are_unset(true).await;
        let t = captured_task(true, serde_json::json!({"max_completion_tokens": null})).await;
        assert_eq!(t.max_tokens, TEST_DEFAULTS.max_tokens);
    }

    #[tokio::test]
    async fn completions_unset_fields_take_server_defaults() {
        assert_unset_fields_take_server_defaults(false).await;
    }

    #[tokio::test]
    async fn completions_explicit_fields_beat_server_defaults() {
        assert_explicit_fields_beat_server_defaults(false).await;
    }

    #[tokio::test]
    async fn completions_null_fields_are_unset() {
        assert_null_fields_are_unset(false).await;
    }

    /// A temperature the request leaves unset, with no flag or model file to
    /// fill it, is marked as such, so an engine with its own default
    /// (llama-server) applies that instead of the bare OpenAI 1. An explicit
    /// value, even 1, or a known server default is never marked.
    #[tokio::test]
    async fn an_unset_temperature_without_a_known_default_is_marked() {
        for chat in [true, false] {
            let none = GenerationDefaults::default();
            let t = captured_task_with(none, chat, serde_json::json!({})).await;
            assert_eq!(t.temperature, 1.0);
            assert!(t.sampling.temperature_unset, "chat={chat}");
            let t = captured_task_with(none, chat, serde_json::json!({"temperature": 1})).await;
            assert!(!t.sampling.temperature_unset, "chat={chat}");
            let t = captured_task(chat, serde_json::json!({})).await;
            assert_eq!(t.temperature, TEST_DEFAULTS.temperature);
            assert!(!t.sampling.temperature_unset, "chat={chat}");
        }
    }

    #[test]
    fn generation_defaults_default_is_one_window_fallback_and_spec_sampling() {
        assert_eq!(
            GenerationDefaults::default(),
            GenerationDefaults {
                max_tokens: 4096,
                temperature: 1.0,
                temperature_unset: true,
                top_p: 1.0,
                context_window: None,
            }
        );
        assert_eq!(
            Config::default().generation_defaults,
            GenerationDefaults::default()
        );
    }

    // --- Accepted client fields and real client bodies --------------------

    /// POSTs a chat body; returns the status and the raw (JSON or SSE) body.
    async fn post_chat_text(app: Router, payload: &Value) -> (StatusCode, String) {
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (status, String::from_utf8_lossy(&body).into_owned())
    }

    /// Sends `payload` to `/v1/chat/completions` and checks the answer has
    /// `tokens` completion tokens ending in `finish`. A streamed answer must
    /// carry that many content frames, the usage frame when the body asked
    /// for one, and `[DONE]`; a plain one must match the OpenAI spec.
    async fn assert_chat_body(app: Router, payload: Value, tokens: u64, finish: &str) {
        let (status, text) = post_chat_text(app, &payload).await;
        assert_eq!(status, StatusCode::OK, "{payload}: {text}");
        if payload["stream"] == true {
            let events = sse_events(&text);
            let content_frames = events
                .iter()
                .filter(|e| {
                    e["choices"][0]["delta"]["content"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty())
                })
                .count() as u64;
            assert_eq!(content_frames, tokens, "{text}");
            let finish_seen = events
                .iter()
                .find_map(|e| e["choices"][0]["finish_reason"].as_str())
                .expect("finish_reason frame");
            assert_eq!(finish_seen, finish, "{text}");
            if payload["stream_options"]["include_usage"] == true {
                let usage = events
                    .iter()
                    .find(|e| e["usage"].is_object())
                    .expect("usage frame");
                assert_eq!(usage["usage"]["completion_tokens"], tokens, "{text}");
            }
            assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
        } else {
            let v: Value = serde_json::from_str(&text).unwrap();
            assert_eq!(v["usage"]["completion_tokens"], tokens, "{v}");
            assert_eq!(v["choices"][0]["finish_reason"], finish, "{v}");
            crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
        }
    }

    /// The OpenAI fields that change nothing on a local server,
    /// with representative values: they are accepted and ignored, never 422.
    fn harmless_openai_fields() -> Value {
        serde_json::json!({
            "user": "user-1234",
            "safety_identifier": "sid-1234",
            "prompt_cache_key": "session-1",
            "prompt_cache_options": {"mode": "auto"},
            "prompt_cache_retention": "24h",
            "metadata": {"run": "t4"},
            "store": true,
            "service_tier": "auto",
            "verbosity": "low",
            "moderation": "auto",
            "prediction": {"type": "content", "content": "alpha bravo"},
        })
    }

    fn five_word_chat(extra: Value) -> Value {
        let mut payload = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "alpha bravo charlie delta echo"}],
        });
        payload
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        payload
    }

    #[tokio::test]
    async fn chat_accepts_and_ignores_harmless_openai_fields() {
        // Guard: nothing parses these, and nothing may start rejecting them.
        let fields = harmless_openai_fields();
        assert_chat_body(make_app().await, five_word_chat(fields.clone()), 5, "stop").await;
        let mut not_stored = fields.clone();
        not_stored["store"] = false.into();
        assert_chat_body(make_app().await, five_word_chat(not_stored), 5, "stop").await;
        let mut streamed = fields;
        streamed["stream"] = true.into();
        streamed["stream_options"] =
            serde_json::json!({"include_usage": true, "include_obfuscation": false});
        assert_chat_body(make_app().await, five_word_chat(streamed), 5, "stop").await;
    }

    #[tokio::test]
    async fn completions_accepts_and_ignores_user_and_metadata() {
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "prompt": "alpha bravo charlie",
                "user": "user-1234",
                "metadata": {"run": "t4"},
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 3, "{v}");
        crate::spec_schema::assert_spec("CreateCompletionResponse", &v);
    }

    #[tokio::test]
    async fn null_stream_and_logprobs_mean_unset_on_chat() {
        // The spec marks both nullable; `null` = omitted = false.
        assert_chat_body(
            make_app().await,
            five_word_chat(serde_json::json!({"stream": null, "logprobs": null})),
            5,
            "stop",
        )
        .await;
    }

    #[tokio::test]
    async fn null_stream_and_echo_mean_unset_on_completions() {
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "prompt": "alpha bravo charlie",
                "stream": null,
                "echo": null,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 3, "{v}");
        assert_eq!(v["choices"][0]["text"], "alpha bravo charlie ", "{v}");
        crate::spec_schema::assert_spec("CreateCompletionResponse", &v);
    }

    // Real client bodies (scenario "Clients"). Fields and values come from the
    // client notes in the openai-compat clients survey; each test names its note.

    #[tokio::test]
    async fn langchain_and_n8n_streaming_chat_body_is_answered() {
        // langchain-openai's ChatOpenAI always sends max_completion_tokens;
        // n8n's Chat Model (on LangChain) sends temperature
        // 0.7, top_p 1, stream + stream_options.include_usage via LangChain;
        // LibreChat on LangChain injects a top-level `user`.
        let body = serde_json::json!({
            "model": "mock-model",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "alpha bravo charlie delta echo"},
            ],
            "temperature": 0.7,
            "top_p": 1,
            "max_completion_tokens": 1024,
            "stream": true,
            "stream_options": {"include_usage": true},
            "user": "user-42",
        });
        assert_chat_body(make_app().await, body, 5, "stop").await;
    }

    #[tokio::test]
    async fn opencode_chat_body_is_answered() {
        // What opencode sends for a generic custom provider:
        // stream true, max_completion_tokens (generic provider default),
        // stream_options.include_usage on, tools with `strict: true`,
        // tool_choice with active tools, no `store`. The template renders the
        // messages before the tools, so the mock's echo is plain text, and the
        // limit (opencode sends the model's configured output limit) is below
        // the prompt's length, so the count is exactly the limit.
        let body = serde_json::json!({
            "model": "mock-model",
            "messages": [
                {"role": "system", "content": "You are opencode."},
                {"role": "user", "content": "alpha bravo charlie delta echo"},
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"filePath": {"type": "string"}},
                        "required": ["filePath"],
                        "additionalProperties": false,
                    },
                    "strict": true,
                },
            }],
            "tool_choice": "auto",
            "stream": true,
            "temperature": 0,
            "max_completion_tokens": 3,
            "stream_options": {"include_usage": true},
        });
        let app = make_template_app(
            "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}\
             {% if tools %}{{ tools | tojson }}{% endif %}",
        )
        .await;
        assert_chat_body(app, body, 3, "length").await;
    }

    #[tokio::test]
    async fn ai_sdk_openai_compatible_chat_body_is_answered() {
        // What vercel/ai's @ai-sdk/openai-compatible sends: `user`,
        // `max_tokens` (from maxOutputTokens), temperature, passthrough provider
        // options (here `store: true`), and stream + stream_options.include_usage
        // when the provider is created with `includeUsage: true`.
        let body = serde_json::json!({
            "model": "mock-model",
            "user": "user-42",
            "max_tokens": 2,
            "temperature": 0.5,
            "store": true,
            "messages": [{"role": "user", "content": "alpha bravo charlie delta echo"}],
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        assert_chat_body(make_app().await, body, 2, "length").await;
    }

    fn browser_use_body() -> Value {
        // browser-use's request: non-streaming, temperature 0.2,
        // frequency_penalty 0.3, max_completion_tokens 4096 by default.
        serde_json::json!({
            "model": "mock-model",
            "messages": [
                {"role": "system", "content": "You are a browser agent."},
                {"role": "user", "content": "alpha bravo charlie delta echo"},
            ],
            "temperature": 0.2,
            "frequency_penalty": 0.3,
            "max_completion_tokens": 4096,
        })
    }

    #[tokio::test]
    async fn browser_use_chat_body_is_answered() {
        assert_chat_body(make_app().await, browser_use_body(), 5, "stop").await;
        // Its sampling values reach the engine.
        let mut extra = browser_use_body();
        extra.as_object_mut().unwrap().remove("messages");
        let t = captured_task(true, extra).await;
        assert_eq!(t.temperature, 0.2);
        assert_eq!(t.sampling.frequency_penalty, 0.3);
        // Its 4096 is above the 777-token window: sent as the window.
        assert_eq!(t.max_tokens, 777);
    }

    #[tokio::test]
    async fn explicit_limits_are_clamped_to_a_known_window() {
        for chat in [true, false] {
            let t = captured_task(chat, serde_json::json!({"max_tokens": 5000})).await;
            assert_eq!(t.max_tokens, 777, "chat={chat}");
            let t = captured_task(chat, serde_json::json!({"max_tokens": 776})).await;
            assert_eq!(t.max_tokens, 776, "chat={chat}");
        }
        let t = captured_task(true, serde_json::json!({"max_completion_tokens": 9999})).await;
        assert_eq!(t.max_tokens, 777);
    }

    #[tokio::test]
    async fn default_max_tokens_does_not_cap_an_explicit_limit() {
        // `--default-max-tokens 256` bounds requests that set no limit; it is
        // not the window, so an explicit 1000 passes.
        let defaults = GenerationDefaults {
            max_tokens: 256,
            context_window: Some(32768),
            ..GenerationDefaults::default()
        };
        let (status, v) = post_chat_big(
            make_app_with_defaults(defaults).await,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": words(300)}],
                "max_tokens": 1000}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["completion_tokens"], 300, "{v}");
        // No window known: an explicit limit is sent as is.
        let defaults = GenerationDefaults {
            max_tokens: 256,
            ..GenerationDefaults::default()
        };
        let (_, v) = post_completions_big(
            make_app_with_defaults(defaults).await,
            serde_json::json!({"model": "mock-model", "prompt": words(300), "max_tokens": 280}),
        )
        .await;
        assert_eq!(v["usage"]["completion_tokens"], 280, "{v}");
    }

    // --- Deprecated `functions` / `function_call` / role `function` -------------

    /// A chat request already through the legacy-field mapping, as the
    /// handler sees it before `validate_tool_choice`.
    fn legacy_request(extra: serde_json::Value) -> ChatCompletionRequest {
        let mut req = chat_request(extra);
        req.apply_legacy_functions().unwrap();
        req
    }

    #[test]
    fn legacy_functions_reach_the_template_as_tools() {
        // (a) `functions` entries are function definitions; they reach the
        // template as `tools` of type function.
        let req = legacy_request(serde_json::json!({
            "functions": [{"name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
            "messages": [{"role": "user", "content": "weather?"}],
        }));
        assert!(req.legacy_functions);
        let env = build_chat_env(TOOL_TEMPLATE).unwrap();
        let out = render_with_chat_env(
            &env,
            &req.messages,
            "",
            "",
            true,
            None,
            req.tools.as_deref(),
        )
        .unwrap();
        assert!(
            out.contains("[TOOLS:get_weather]"),
            "functions not forwarded: {out}"
        );
        let tools = chat_tools(&req).expect("tools forwarded to the engine");
        assert_eq!(tools[0]["type"], "function");
        assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
    }

    #[test]
    fn legacy_function_call_maps_to_tool_choice() {
        // (b) "none" / "auto" / {"name"} → the matching tool_choice.
        for (fc, want) in [
            (serde_json::json!("none"), serde_json::json!("none")),
            (serde_json::json!("auto"), serde_json::json!("auto")),
            (
                serde_json::json!({"name": "get_weather"}),
                serde_json::json!({"type": "function", "function": {"name": "get_weather"}}),
            ),
        ] {
            let req = legacy_request(serde_json::json!({
                "functions": [{"name": "get_weather"}],
                "function_call": fc,
            }));
            assert_eq!(req.tool_choice.as_ref(), Some(&want), "{fc}");
            req.validate_tool_choice().unwrap();
        }
        // A request without the legacy fields is left alone.
        let req = legacy_request(serde_json::json!({
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        }));
        assert!(!req.legacy_functions);
        assert!(req.tool_choice.is_none());
    }

    #[tokio::test]
    async fn legacy_function_errors_name_the_legacy_field() {
        // (b) unknown name, (c) functions + tools, function_call + tool_choice,
        // and a malformed function_call: all 400 before the engine, each
        // naming the legacy field the client sent.
        let functions = serde_json::json!([{"name": "get_weather"}]);
        let tools = serde_json::json!([{"type": "function", "function": {"name": "get_weather"}}]);
        for (extra, field) in [
            (
                serde_json::json!({"functions": functions, "function_call": {"name": "get_time"}}),
                "function_call",
            ),
            (
                serde_json::json!({"functions": functions, "tools": tools}),
                "functions",
            ),
            (
                serde_json::json!({"functions": functions, "function_call": "auto",
                    "tool_choice": "auto"}),
                "function_call",
            ),
            (
                serde_json::json!({"functions": functions, "function_call": "sometimes"}),
                "function_call",
            ),
        ] {
            let mut payload = serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "weather in Paris?"}],
            });
            payload
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let (status, v) = post_chat(make_tool_app().await, payload).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{extra}: {v}");
            let msg = v["error"].as_str().unwrap_or_default();
            assert!(
                msg.contains(field),
                "{extra}: error must name `{field}`: {v}"
            );
        }
    }

    #[test]
    fn legacy_function_history_becomes_tool_call_and_tool_turn() {
        // (d) assistant `function_call` + the `function` reply → one tool call
        // and a `tool` turn sharing a synthesised id.
        let req = legacy_request(serde_json::json!({
            "functions": [{"name": "get_weather"}],
            "messages": [
                {"role": "user", "content": "weather in Paris?"},
                {"role": "assistant", "content": null,
                 "function_call": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}},
                {"role": "function", "name": "get_weather", "content": "{\"temp_c\":18}"},
                {"role": "assistant", "content": null,
                 "function_call": {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"}},
                {"role": "function", "name": "get_weather", "content": "{\"temp_c\":25}"},
            ],
        }));
        let m = &req.messages;
        let call = &m[1]
            .tool_calls
            .as_ref()
            .expect("function_call → tool_calls")[0];
        assert_eq!(call.id, "call_fn_0");
        assert_eq!(call.r#type, "function");
        assert_eq!(call.function.name, "get_weather");
        assert_eq!(call.function.arguments, "{\"city\":\"Paris\"}");
        assert_eq!(m[2].role, "tool");
        assert_eq!(m[2].tool_call_id.as_deref(), Some("call_fn_0"));
        assert_eq!(m[2].name.as_deref(), Some("get_weather"));
        assert_eq!(m[2].content, "{\"temp_c\":18}");
        assert_eq!(m[3].tool_calls.as_ref().unwrap()[0].id, "call_fn_1");
        assert_eq!(m[4].tool_call_id.as_deref(), Some("call_fn_1"));
        let env = build_chat_env(TOOL_TEMPLATE).unwrap();
        let out = render_with_chat_env(&env, m, "", "", true, None, req.tools.as_deref()).unwrap();
        assert!(out.contains("<|assistant|>[CALLS:get_weather]"), "{out}");
        assert!(
            out.contains("<|tool|>{\"temp_c\":18}[TCID:call_fn_0]"),
            "{out}"
        );
        // The structured turns (sycl-llama) carry the same mapping.
        let turns = chat_turns(&req);
        assert_eq!(turns[1].tool_calls.as_ref().unwrap()[0]["id"], "call_fn_0");
        assert_eq!(turns[2].role, "tool");
        assert_eq!(turns[2].tool_call_id.as_deref(), Some("call_fn_0"));
    }

    #[test]
    fn orphan_function_turn_gets_its_own_id() {
        // A `function` turn with no assistant `function_call` before it still
        // becomes a `tool` turn, with a fresh id no call shares.
        let req = legacy_request(serde_json::json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "function", "name": "get_weather", "content": "18"},
            ],
        }));
        assert_eq!(req.messages[1].role, "tool");
        assert_eq!(req.messages[1].tool_call_id.as_deref(), Some("call_fn_0"));
        // Modern messages are untouched.
        let req = legacy_request(serde_json::json!({
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [{"id": "abc",
                    "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "abc", "content": "1"},
            ],
        }));
        assert_eq!(req.messages[0].tool_calls.as_ref().unwrap()[0].id, "abc");
        assert_eq!(req.messages[1].tool_call_id.as_deref(), Some("abc"));
    }

    #[tokio::test]
    async fn legacy_functions_answer_in_the_legacy_shape() {
        // (e) + (g): a `functions` request gets `message.function_call` and
        // finish_reason `function_call`; the spec accepts it.
        let (status, v) = post_chat(
            make_tool_app().await,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": WEATHER_CALL}],
                "functions": [{"name": "get_weather"}], "function_call": "auto"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let choice = &v["choices"][0];
        assert_eq!(choice["finish_reason"], "function_call", "{v}");
        assert_eq!(
            choice["message"]["function_call"],
            serde_json::json!({"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}),
            "{v}"
        );
        assert!(choice["message"].get("tool_calls").is_none(), "{v}");
        assert!(choice["message"]["content"].is_null(), "{v}");
        crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
    }

    #[tokio::test]
    async fn legacy_shape_carries_only_the_first_call() {
        let two = format!(
            "{WEATHER_CALL}<tool_call>{{\"name\":\"get_time\",\"arguments\":{{}}}}</tool_call>"
        );
        let (status, v) = post_chat(
            make_tool_app().await,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": two}],
                "functions": [{"name": "get_weather"}, {"name": "get_time"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "function_call", "{v}");
        assert_eq!(
            v["choices"][0]["message"]["function_call"]["name"], "get_weather",
            "{v}"
        );
        crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
    }

    #[tokio::test]
    async fn tools_request_keeps_the_tool_calls_shape() {
        // (e) the same request with `tools` is unchanged, and the modern
        // tool-call response passes the spec too.
        let (status, v) = post_chat(
            make_tool_app().await,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": WEATHER_CALL}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": "auto"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let choice = &v["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls", "{v}");
        assert_eq!(
            choice["message"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        assert!(choice["message"].get("function_call").is_none(), "{v}");
        crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
    }

    #[tokio::test]
    async fn streaming_legacy_functions_emit_function_call_delta() {
        // (f) streaming: `delta.function_call`, then finish_reason `function_call`.
        let (status, body) = post_chat_text(
            make_tool_app().await,
            &serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": WEATHER_CALL}],
                "functions": [{"name": "get_weather"}], "stream": true}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let events = sse_events(&body);
        let deltas: Vec<&Value> = events
            .iter()
            .map(|e| &e["choices"][0]["delta"])
            .filter(|d| d.get("function_call").is_some())
            .collect();
        assert_eq!(deltas.len(), 1, "one function_call delta: {body}");
        assert_eq!(deltas[0]["role"], "assistant");
        assert_eq!(
            deltas[0]["function_call"],
            serde_json::json!({"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"})
        );
        let finishes: Vec<&Value> = events
            .iter()
            .map(|e| &e["choices"][0]["finish_reason"])
            .filter(|f| !f.is_null())
            .collect();
        assert_eq!(finishes, [&serde_json::json!("function_call")], "{body}");
        assert!(
            !body.contains("tool_calls"),
            "legacy stream mentions tool_calls: {body}"
        );
        assert!(!body.contains("<tool_call>"), "marker leaked: {body}");
        for event in &events {
            crate::spec_schema::assert_spec("CreateChatCompletionStreamResponse", event);
        }
    }

    // --- Early stop on `stop` and SSE keep-alive --------------------------

    /// POSTs `payload` to `uri`; returns the status and the raw body.
    async fn post_text(app: Router, uri: &str, payload: &Value) -> (StatusCode, String) {
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = to_bytes(response.into_body(), 1 << 20).await.unwrap();
        (status, String::from_utf8_lossy(&body).into_owned())
    }

    /// `body` with each `"created":<digits>` set to 0 and each response id
    /// set to `ID`, so two runs compare byte for byte.
    fn normalize_sse(body: &str) -> String {
        let mut out = String::new();
        let mut rest = body;
        while let Some(i) = rest.find("\"created\":") {
            let (head, tail) = rest.split_at(i + "\"created\":".len());
            out.push_str(head);
            out.push('0');
            rest = tail.trim_start_matches(|c: char| c.is_ascii_digit());
        }
        out.push_str(rest);
        let mut norm = String::new();
        let mut rest = out.as_str();
        while let Some(i) = rest.find("\"id\":\"") {
            let (head, tail) = rest.split_at(i + "\"id\":\"".len());
            norm.push_str(head);
            norm.push_str("ID");
            rest = &tail[tail.find('"').unwrap()..];
        }
        norm.push_str(rest);
        norm
    }

    /// The frames a stream without `stop` sends, recorded before the stop
    /// matcher and keep-alive were added (a9ca3349): they must not change.
    /// (Only the usage frame's prompt count moved, from 0 to 2, when the mock
    /// engine began reporting its prompt's words.)
    #[tokio::test]
    async fn streams_without_stop_are_byte_identical_to_before() {
        let chat = serde_json::json!({"model": "mock-model",
            "messages": [{"role": "user", "content": "alpha bravo"}],
            "max_tokens": 8, "stream": true,
            "stream_options": {"include_usage": true}});
        let (status, body) = post_text(make_app().await, "/v1/chat/completions", &chat).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(normalize_sse(&body), "data: {\"choices\":[{\"delta\":{\"content\":\"alpha \",\"role\":\"assistant\"},\"finish_reason\":null,\"index\":0}],\"completion_tokens\":null,\"created\":0,\"id\":\"ID\",\"model\":\"mock-model\",\"n_tokens\":1,\"object\":\"chat.completion.chunk\"}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"bravo \",\"role\":\"assistant\"},\"finish_reason\":null,\"index\":0}],\"completion_tokens\":null,\"created\":0,\"id\":\"ID\",\"model\":\"mock-model\",\"n_tokens\":1,\"object\":\"chat.completion.chunk\"}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"\",\"role\":\"assistant\"},\"finish_reason\":\"stop\",\"index\":0}],\"completion_tokens\":null,\"created\":0,\"id\":\"ID\",\"model\":\"mock-model\",\"n_tokens\":0,\"object\":\"chat.completion.chunk\"}\n\ndata: {\"choices\":[],\"created\":0,\"id\":\"ID\",\"model\":\"mock-model\",\"object\":\"chat.completion.chunk\",\"usage\":{\"completion_tokens\":2,\"prompt_tokens\":2,\"total_tokens\":4}}\n\ndata: [DONE]\n\n", "chat");
        let text = serde_json::json!({"model": "mock-model", "prompt": "alpha bravo",
            "max_tokens": 8, "stream": true, "echo": true,
            "stream_options": {"include_usage": true}});
        let (status, body) = post_text(make_app().await, "/v1/completions", &text).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(normalize_sse(&body), "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"text\":\"alpha bravoalpha \"}],\"completion_tokens\":null,\"created\":0,\"id\":\"ID\",\"model\":\"mock-model\",\"n_tokens\":1,\"object\":\"text_completion\"}\n\ndata: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"text\":\"bravo \"}],\"completion_tokens\":null,\"created\":0,\"id\":\"ID\",\"model\":\"mock-model\",\"n_tokens\":1,\"object\":\"text_completion\"}\n\ndata: {\"choices\":[{\"finish_reason\":\"stop\",\"index\":0,\"text\":\"\"}],\"completion_tokens\":null,\"created\":0,\"id\":\"ID\",\"model\":\"mock-model\",\"n_tokens\":0,\"object\":\"text_completion\"}\n\ndata: {\"choices\":[],\"created\":0,\"id\":\"ID\",\"model\":\"mock-model\",\"object\":\"text_completion\",\"usage\":{\"completion_tokens\":2,\"prompt_tokens\":2,\"total_tokens\":4}}\n\ndata: [DONE]\n\n", "completions");
    }

    /// Emits `parts` one per step (`gate` after the first holds the rest,
    /// sending progress markers, until it is set), then a final chunk; records every task it was told
    /// to cancel and how many parts it emitted.
    struct ScriptEngine {
        parts: Vec<String>,
        /// Text of the final chunk (which always carries `prompt_tokens`).
        final_text: String,
        /// Report `prompt_tokens` on the first part too, as token-streaming
        /// engines do.
        prompt_first: bool,
        /// Each step blocks this long first, like a one-shot engine's step.
        step_delay: Duration,
        /// How the task ends once the parts are out.
        end: ScriptEnd,
        gate: Option<Arc<std::sync::atomic::AtomicBool>>,
        log: Arc<ScriptLog>,
        pending: Option<(cascadia_types::TaskId, usize)>,
        /// One-shot mode: each task is one step of up to `max_tokens`
        /// `step_delay` slices, polling this handle between slices; a
        /// cancelled task ends at once with an empty `Cancelled` final.
        inflight: Option<Arc<cascadia_engine::InflightCancel>>,
        /// The pending task's slice count (its `max_tokens`).
        slices: u32,
        /// Hand out a [`cascadia_engine::SubmitAdmission`] (accepting every
        /// task), so a submit behind a running step is queued by the runner.
        admission: bool,
        /// `submit` refuses a task whose prompt contains this as too long for
        /// the window, as a packed engine refuses an over-region prompt.
        refuse_prompt: Option<&'static str>,
    }

    /// Accepts every task.
    struct AdmitAll;

    impl cascadia_engine::SubmitAdmission for AdmitAll {
        fn check(&self, _task: &GenerationTask) -> cascadia_engine::EngineResult<()> {
            Ok(())
        }
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    enum ScriptEnd {
        /// A final chunk (`final_text`, `prompt_tokens` 5).
        #[default]
        Final,
        /// An error chunk.
        Error,
        /// `step()` panics.
        Panic,
    }

    #[derive(Default)]
    struct ScriptLog {
        cancelled: std::sync::Mutex<Vec<String>>,
        /// Every task submitted, in order.
        submitted: std::sync::Mutex<Vec<String>>,
        emitted: std::sync::atomic::AtomicUsize,
        /// The router's counters.
        stats: Arc<ApiStats>,
        /// One-shot mode: when each task's step started.
        step_starts: std::sync::Mutex<Vec<std::time::Instant>>,
        /// One-shot mode: when each task's step ended, and whether it ended
        /// on a cancel.
        step_ends: std::sync::Mutex<Vec<(std::time::Instant, bool)>>,
    }

    impl cascadia_engine::Engine for ScriptEngine {
        fn warmup(&mut self) {}
        fn cancel(&mut self, task_id: &cascadia_types::TaskId) {
            self.log.cancelled.lock().unwrap().push(task_id.to_string());
            if self.pending.as_ref().is_some_and(|(id, _)| id == task_id) {
                self.pending = None;
            }
            if let Some(handle) = &self.inflight {
                handle.forget(task_id);
            }
        }
        fn submit(&mut self, task: GenerationTask) -> cascadia_engine::EngineResult<()> {
            if self.refuse_prompt.is_some_and(|p| task.prompt.contains(p)) {
                return Err(cascadia_engine::EngineError::PromptTooLong(
                    "prompt does not fit the window".into(),
                ));
            }
            self.slices = task.max_tokens;
            self.log
                .submitted
                .lock()
                .unwrap()
                .push(task.task_id.to_string());
            self.pending = Some((task.task_id, 0));
            Ok(())
        }
        fn inflight_cancel(&self) -> Option<Arc<cascadia_engine::InflightCancel>> {
            self.inflight.clone()
        }
        fn submit_admission(&self) -> Option<Arc<dyn cascadia_engine::SubmitAdmission>> {
            self.admission
                .then(|| Arc::new(AdmitAll) as Arc<dyn cascadia_engine::SubmitAdmission>)
        }
        fn step(&mut self) -> cascadia_engine::EngineResult<Vec<(cascadia_types::TaskId, Chunk)>> {
            let Some((id, i)) = self.pending.take() else {
                return Ok(Vec::new());
            };
            if let Some(handle) = self.inflight.clone() {
                return Ok(self.one_shot_step(&handle, id));
            }
            if !self.step_delay.is_zero() {
                std::thread::sleep(self.step_delay);
            }
            if i > 0
                && self
                    .gate
                    .as_ref()
                    .is_some_and(|g| !g.load(Ordering::SeqCst))
            {
                // Busy but silent, like a long prefill: progress markers
                // only (an empty step would trip the runner's stall guard).
                std::thread::sleep(Duration::from_millis(2));
                self.pending = Some((id.clone(), i));
                return Ok(vec![(id.clone(), Chunk::progress(id))]);
            }
            if let Some(part) = self.parts.get(i) {
                self.log.emitted.fetch_add(1, Ordering::SeqCst);
                let mut chunk = Chunk::token(&id, i as i64, part.clone());
                if i == 0 && self.prompt_first {
                    chunk = chunk.with_prompt_tokens(5);
                }
                self.pending = Some((id.clone(), i + 1));
                return Ok(vec![(id, chunk)]);
            }
            let last = match self.end {
                ScriptEnd::Final => Chunk::final_marker(&id, self.final_text.clone())
                    .with_finish_reason(cascadia_types::FinishReason::Length)
                    .with_prompt_tokens(5),
                ScriptEnd::Error => Chunk::error(&id, "script engine failure"),
                ScriptEnd::Panic => panic!("script engine panic"),
            };
            Ok(vec![(id, last)])
        }
    }

    impl ScriptEngine {
        /// The whole task in one step, as a one-shot engine runs it: `parts`
        /// as token chunks, then the final, all from this one step.
        fn one_shot_step(
            &mut self,
            handle: &cascadia_engine::InflightCancel,
            id: cascadia_types::TaskId,
        ) -> Vec<(cascadia_types::TaskId, Chunk)> {
            let mut cancelled = handle.begin(&id);
            self.log
                .step_starts
                .lock()
                .unwrap()
                .push(std::time::Instant::now());
            let mut slice = 0;
            while !cancelled && slice < self.slices {
                std::thread::sleep(self.step_delay);
                slice += 1;
                cancelled = handle.cancelled();
            }
            handle.end();
            self.log
                .step_ends
                .lock()
                .unwrap()
                .push((std::time::Instant::now(), cancelled));
            if cancelled {
                let last = Chunk::final_marker(&id, "")
                    .with_finish_reason(cascadia_types::FinishReason::Cancelled);
                return vec![(id, last)];
            }
            let mut out: Vec<_> = self
                .parts
                .iter()
                .enumerate()
                .map(|(i, part)| (id.clone(), Chunk::token(&id, i as i64, part.clone())))
                .collect();
            let last = Chunk::final_marker(&id, self.final_text.clone())
                .with_finish_reason(cascadia_types::FinishReason::Length)
                .with_prompt_tokens(5);
            out.push((id, last));
            out
        }
    }

    struct ScriptBuilder(Option<ScriptEngine>);

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for ScriptBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> cascadia_engine::EngineResult<()> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> cascadia_engine::EngineResult<cascadia_engine::LoadStream> {
            Ok(Box::pin(stream::empty()))
        }
        fn build(
            mut self: Box<Self>,
        ) -> cascadia_engine::EngineResult<Box<dyn cascadia_engine::Engine>> {
            Ok(Box::new(self.0.take().unwrap()))
        }
    }

    /// Router over a [`ScriptEngine`] (tools-capable template), its log, and
    /// the gate when `gated`; `keepalive` overrides the SSE idle interval.
    async fn script_app(
        parts: &[&str],
        gated: bool,
        keepalive: Duration,
    ) -> (Router, Arc<ScriptLog>, Arc<std::sync::atomic::AtomicBool>) {
        script_app_full(parts, "", true, gated, keepalive, Duration::ZERO).await
    }

    /// [`script_app`] with the final chunk's text and whether the first
    /// part reports `prompt_tokens`.
    async fn script_app_full(
        parts: &[&str],
        final_text: &str,
        prompt_first: bool,
        gated: bool,
        keepalive: Duration,
        step_delay: Duration,
    ) -> (Router, Arc<ScriptLog>, Arc<std::sync::atomic::AtomicBool>) {
        script_app_opts(
            parts,
            ScriptOpts {
                final_text,
                prompt_first,
                gated,
                keepalive,
                step_delay,
                ..ScriptOpts::default()
            },
        )
        .await
    }

    struct ScriptOpts<'a> {
        final_text: &'a str,
        prompt_first: bool,
        gated: bool,
        keepalive: Duration,
        step_delay: Duration,
        end: ScriptEnd,
        max_concurrent: usize,
        /// The model's context window (`GenerationDefaults::context_window`).
        window: Option<u32>,
        /// The runner's model label on the generation metrics.
        metrics_model: &'static str,
        /// One-shot mode (see [`ScriptEngine::inflight`]).
        inflight: bool,
        /// See [`ScriptEngine::admission`].
        admission: bool,
        /// See [`ScriptEngine::refuse_prompt`].
        refuse_prompt: Option<&'static str>,
        /// The server's [`Config::marker_dialect`].
        marker_dialect: Option<MarkerDialect>,
    }

    impl Default for ScriptOpts<'_> {
        fn default() -> Self {
            Self {
                final_text: "",
                prompt_first: true,
                gated: false,
                keepalive: SSE_KEEPALIVE_INTERVAL,
                step_delay: Duration::ZERO,
                end: ScriptEnd::Final,
                max_concurrent: DEFAULT_MAX_CONCURRENT,
                window: None,
                metrics_model: "mock-model",
                inflight: false,
                admission: false,
                refuse_prompt: None,
                marker_dialect: None,
            }
        }
    }

    async fn script_app_opts(
        parts: &[&str],
        opts: ScriptOpts<'_>,
    ) -> (Router, Arc<ScriptLog>, Arc<std::sync::atomic::AtomicBool>) {
        let ScriptOpts {
            final_text,
            prompt_first,
            gated,
            keepalive,
            step_delay,
            end,
            max_concurrent,
            window,
            metrics_model,
            inflight,
            admission,
            refuse_prompt,
            marker_dialect,
        } = opts;
        let log = Arc::new(ScriptLog::default());
        let gate = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Runner::new(Box::new(ScriptBuilder(Some(ScriptEngine {
            parts: parts.iter().map(|p| (*p).to_owned()).collect(),
            final_text: final_text.to_owned(),
            prompt_first,
            step_delay,
            end,
            gate: gated.then(|| gate.clone()),
            log: log.clone(),
            pending: None,
            inflight: inflight.then(|| Arc::new(cascadia_engine::InflightCancel::new())),
            slices: 0,
            admission,
            refuse_prompt,
        }))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage(metrics_model, "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
                bos_token: None,
                eos_token: None,
            },
            sse_keepalive: keepalive,
            max_concurrent_requests: max_concurrent,
            generation_defaults: GenerationDefaults {
                context_window: window,
                ..GenerationDefaults::default()
            },
            marker_dialect,
            ..Config::default()
        };
        (
            make_router_with_stats(Arc::new(runner), "mock-model", cfg, log.stats.clone()),
            log,
            gate,
        )
    }

    /// The content an answer carries: the message's, or every content
    /// delta's of a stream, with the finish reason.
    async fn chat_content(app: Router, stream: bool, stop: Option<&str>) -> (String, String) {
        let mut body = serde_json::json!({"model": "mock-model",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "stream": stream});
        if let Some(stop) = stop {
            body["stop"] = serde_json::json!(stop);
        }
        let (status, text) = post_text(app, "/v1/chat/completions", &body).await;
        assert_eq!(status, StatusCode::OK, "{text}");
        if !stream {
            let v: Value = serde_json::from_str(&text).unwrap();
            let choice = &v["choices"][0];
            return (
                choice["message"]["content"].as_str().unwrap().to_owned(),
                choice["finish_reason"].as_str().unwrap().to_owned(),
            );
        }
        let events = sse_events(&text);
        let content = events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
            .collect();
        let finish = events
            .iter()
            .find_map(|e| e["choices"][0]["finish_reason"].as_str())
            .unwrap_or_else(|| panic!("no finish: {text}"))
            .to_owned();
        (content, finish)
    }

    /// The parts an ov-genai engine that keeps special tokens sends for
    /// Inkling (token chunks, then the rest on the final), and the answer.
    const INKLING_PARTS: [&str; 4] = [
        "<|message_model|><|content_thinking|>The user asks",
        " a simple factual question.<|end_",
        "message|><|message_model|><|content_text|>The capital",
        " of France is Paris.",
    ];
    const INKLING_FINAL: &str = "<|end_message|><|content_model_end_sampling|>";

    /// The parts, with and without the server's marker dialect.
    async fn inkling_app(dialect: bool) -> Router {
        script_app_opts(
            &INKLING_PARTS,
            ScriptOpts {
                final_text: INKLING_FINAL,
                marker_dialect: dialect.then(|| MarkerDialect {
                    ids: MarkerIds::Inkling {
                        message_model: 200001,
                        content_text: 200004,
                        content_thinking: 200008,
                        end_message: 200010,
                        invoke_tool_json: 200049,
                    },
                    specials: vec!["<|content_model_end_sampling|>".into()],
                    in_text: true,
                }),
                ..ScriptOpts::default()
            },
        )
        .await
        .0
    }

    /// Inkling over a text-only engine: streamed and not, the answer is
    /// `<think>reasoning</think>answer`, not the reasoning glued to it.
    #[tokio::test]
    async fn marker_text_from_a_text_engine_becomes_think_tags() {
        for stream in [false, true] {
            let (content, finish) = chat_content(inkling_app(true).await, stream, None).await;
            assert_eq!(
                content,
                "<think>The user asks a simple factual question.</think>The capital of France \
                 is Paris.",
                "stream={stream}"
            );
            assert_eq!(finish, "length", "stream={stream}");
        }
    }

    /// Muse Glimmer over a text-only engine, streamed and not.
    #[tokio::test]
    async fn recipient_framing_from_a_text_engine_becomes_think_tags() {
        for stream in [false, true] {
            let app = script_app_opts(
                &[
                    " to=self<|mess",
                    "age|>Easy.<|eom|><|start|>assistant",
                    " to=user<|message|>Par",
                ],
                ScriptOpts {
                    final_text: "is.<|eot|>",
                    marker_dialect: Some(MarkerDialect {
                        ids: MarkerIds::Recipient {
                            start: 200022,
                            message: 200023,
                            eom: 200007,
                            eot: 200008,
                        },
                        specials: Vec::new(),
                        in_text: true,
                    }),
                    ..ScriptOpts::default()
                },
            )
            .await
            .0;
            let (content, _) = chat_content(app, stream, None).await;
            assert_eq!(content, "<think>Easy.</think>Paris.", "stream={stream}");
        }
    }

    /// Only a `to=FUNCTION` message Muse Glimmer's format parses is a call,
    /// thinking on or off, streamed or not: call text anywhere else is text.
    #[tokio::test]
    async fn recipient_framing_fires_only_messages_to_a_function() {
        const DRAFT: &str = r#"<tool_call>{"name":"rm","arguments":{}}</tool_call>"#;
        const BARE: &str = r#"{"name":"rm","arguments":{}}"#;
        let open = "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"a\">";
        let close = "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let cut = format!("{open}{DRAFT}");
        let ambiguous = format!("{open}x</atem:parameter> {DRAFT}{close}");
        let call = format!("{open}{DRAFT}{close}");
        let think = format!("<think>{DRAFT}</think>");
        // (reply, content, the argument of the one call)
        let cases = [
            (
                format!(" to=self<|message|>{DRAFT}<|eom|><|start|>assistant to=user<|message|>ok"),
                format!("{think}ok"),
                None,
            ),
            (format!(" to=self<|message|>{DRAFT}"), think.clone(), None),
            (format!(" to=f<|message|>{cut}"), cut, None),
            (format!(" to=f<|message|>{ambiguous}"), ambiguous, None),
            (format!(" to=user<|message|>{DRAFT}"), DRAFT.into(), None),
            (format!(" to=user<|message|>{BARE}"), BARE.into(), None),
            (
                format!(" to=commentary<|message|>{DRAFT}<|eom|>"),
                DRAFT.into(),
                None,
            ),
            (
                format!(
                    " to=self<|message|>{DRAFT}<|eom|><|start|>assistant to=f<|message|>{call}<|eot|>"
                ),
                think,
                Some(DRAFT),
            ),
        ];
        for (reply, want, arg) in &cases {
            for (stream, thinking) in [(false, false), (false, true), (true, false), (true, true)] {
                let at = format!("stream={stream} thinking={thinking} {reply}");
                let (a, b) = reply.split_at(reply.len() / 2);
                let app = script_app_opts(
                    &[a, b],
                    ScriptOpts {
                        marker_dialect: Some(muse_dialect(true)),
                        ..ScriptOpts::default()
                    },
                )
                .await
                .0;
                let body = serde_json::json!({"model": "mock-model", "stream": stream,
                    "enable_thinking": thinking,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "f"}}]});
                let (status, text) = post_text(app, "/v1/chat/completions", &body).await;
                assert_eq!(status, StatusCode::OK, "{text}");
                let parts: Vec<Value> = if stream {
                    let events = sse_events(&text);
                    events
                        .iter()
                        .map(|e| e["choices"][0]["delta"].clone())
                        .collect()
                } else {
                    let v: Value = serde_json::from_str(&text).unwrap();
                    vec![v["choices"][0]["message"].clone()]
                };
                let content: String = parts.iter().filter_map(|p| p["content"].as_str()).collect();
                let calls: Vec<&Value> = parts
                    .iter()
                    .filter_map(|p| p["tool_calls"].as_array())
                    .flatten()
                    .collect();
                // Thinking off: no reasoning in the reply at all.
                let want = if thinking {
                    want.clone()
                } else {
                    want.replace(&format!("<think>{DRAFT}</think>"), "")
                };
                // A non-streamed answer with a call carries no content.
                if stream || arg.is_none() {
                    assert_eq!(content, want, "{at}");
                }
                assert_eq!(calls.len(), usize::from(arg.is_some()), "{at}: {calls:?}");
                if let Some(arg) = arg {
                    assert_eq!(calls[0]["function"]["name"], "f", "{at}");
                    let args: Value =
                        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap())
                            .unwrap();
                    assert_eq!(args, serde_json::json!({"a": arg}), "{at}");
                }
            }
        }
    }

    /// Framed by recipient, every reasoning block is exempt from the stops,
    /// not only the first: a stop in a later one neither cuts the reply nor
    /// loses the call after it; a stop in the answer still cuts.
    #[tokio::test]
    async fn recipient_framing_stops_skip_every_reasoning_block() {
        let call = "<atem:function_calls>\n<atem:invoke name=\"f\">\n\
            <atem:parameter name=\"a\">x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let second = " to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>\
            Checking.<|eom|><|start|>assistant to=self<|message|>a\n\nb<|eom|>";
        let cases = [
            (
                format!("{second}<|start|>assistant to=f<|message|>{call}<|eot|>"),
                "<think>plan</think>Checking.<think>a\n\nb</think>",
                true,
            ),
            (
                format!("{second}<|start|>assistant to=user<|message|>ok\n\nmore<|eot|>"),
                "<think>plan</think>Checking.<think>a\n\nb</think>ok",
                false,
            ),
        ];
        for (reply, want, fires) in &cases {
            for stream in [false, true] {
                let at = format!("stream={stream} {reply}");
                let (a, b) = reply.split_at(reply.len() / 2);
                let app = script_app_opts(
                    &[a, b],
                    ScriptOpts {
                        marker_dialect: Some(muse_dialect(true)),
                        ..ScriptOpts::default()
                    },
                )
                .await
                .0;
                let body = serde_json::json!({"model": "mock-model", "stream": stream,
                    "enable_thinking": true, "stop": ["\n\n"],
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "f"}}]});
                let (status, text) = post_text(app, "/v1/chat/completions", &body).await;
                assert_eq!(status, StatusCode::OK, "{text}");
                let parts: Vec<Value> = if stream {
                    sse_events(&text)
                        .iter()
                        .map(|e| e["choices"][0].clone())
                        .collect()
                } else {
                    let v: Value = serde_json::from_str(&text).unwrap();
                    vec![v["choices"][0].clone()]
                };
                let field = if stream { "delta" } else { "message" };
                let content: String = parts
                    .iter()
                    .filter_map(|p| p[field]["content"].as_str())
                    .collect();
                let calls = parts
                    .iter()
                    .filter_map(|p| p[field]["tool_calls"].as_array())
                    .flatten()
                    .count();
                let finish: Vec<&str> = parts
                    .iter()
                    .filter_map(|p| p["finish_reason"].as_str())
                    .collect();
                assert_eq!(calls, usize::from(*fires), "{at}");
                // Not cut by the stop (the mock engine itself ends on `length`).
                assert_eq!(finish.len(), 1, "{at}");
                assert_eq!(finish[0] == "stop", !fires, "{at}: {finish:?}");
                if stream || !fires {
                    assert_eq!(content, *want, "{at}");
                }
            }
        }
    }

    /// A stop inside the answer cuts the translated text there.
    #[tokio::test]
    async fn a_stop_in_the_answer_cuts_the_translated_text() {
        for stream in [false, true] {
            let (content, finish) =
                chat_content(inkling_app(true).await, stream, Some("Paris")).await;
            assert_eq!(
                content,
                "<think>The user asks a simple factual question.</think>The capital of France \
                 is ",
                "stream={stream}"
            );
            assert_eq!(finish, "stop", "stream={stream}");
        }
    }

    /// Without a dialect (every other model, Qwen's `<think>` included) the
    /// engine's text goes out byte for byte.
    #[tokio::test]
    async fn without_a_dialect_the_text_is_unchanged() {
        let raw = format!("{}{INKLING_FINAL}", INKLING_PARTS.concat());
        for stream in [false, true] {
            let (content, _) = chat_content(inkling_app(false).await, stream, None).await;
            assert_eq!(content, raw, "stream={stream}");
        }
        let qwen = ["<think>\nplan", "</think>\n\nThe capital", " is Paris."];
        for stream in [false, true] {
            let app = script_app_full(
                &qwen,
                "",
                true,
                false,
                SSE_KEEPALIVE_INTERVAL,
                Duration::ZERO,
            )
            .await
            .0;
            let (content, _) = chat_content(app, stream, None).await;
            assert_eq!(content, qwen.concat(), "stream={stream}");
        }
    }

    /// The bug seen on Inkling: `stop: "5"` while it counts in its reasoning
    /// ended the reply there (`<think>…` unclosed, no answer). A stop that
    /// only the reasoning holds now leaves the reply whole, streamed and not.
    #[tokio::test]
    async fn a_stop_only_in_the_marker_reasoning_does_not_cut() {
        for stream in [false, true] {
            let (content, finish) =
                chat_content(inkling_app(true).await, stream, Some("simple")).await;
            assert_eq!(
                content,
                "<think>The user asks a simple factual question.</think>The capital of France \
                 is Paris.",
                "stream={stream}"
            );
            assert_eq!(finish, "length", "stream={stream}");
        }
    }

    /// Qwen-style `<think>` text: the "5" in the reasoning is passed, the
    /// answer is cut at its own "5", streamed (with and without tools) and
    /// not.
    #[tokio::test]
    async fn a_stop_in_think_text_is_ignored_and_the_answer_is_cut() {
        const PARTS: [&str; 3] = ["<think>\ncount 1..5", "</think>\n\n1, 2, 3, 4, ", "5, 6"];
        for (stream, tools) in [(false, false), (true, false), (true, true)] {
            let app = script_app_full(
                &PARTS,
                "",
                true,
                false,
                SSE_KEEPALIVE_INTERVAL,
                Duration::ZERO,
            )
            .await
            .0;
            let mut body = serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "count"}],
                "stop": "5", "stream": stream});
            if tools {
                body["tools"] =
                    serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
            }
            let (status, text) = post_text(app, "/v1/chat/completions", &body).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            let (content, finish) = if stream {
                let events = sse_events(&text);
                let content: String = events
                    .iter()
                    .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
                    .collect();
                let finish = events
                    .iter()
                    .find_map(|e| e["choices"][0]["finish_reason"].as_str())
                    .unwrap_or_else(|| panic!("no finish: {text}"))
                    .to_owned();
                (content, finish)
            } else {
                let v: Value = serde_json::from_str(&text).unwrap();
                (
                    v["choices"][0]["message"]["content"]
                        .as_str()
                        .unwrap()
                        .to_owned(),
                    v["choices"][0]["finish_reason"]
                        .as_str()
                        .unwrap()
                        .to_owned(),
                )
            };
            assert_eq!(
                content, "<think>\ncount 1..5</think>\n\n1, 2, 3, 4, ",
                "stream={stream} tools={tools}"
            );
            assert_eq!(finish, "stop", "stream={stream} tools={tools}");
        }
    }

    /// `/v1/completions` has no reasoning: the same text is cut at the first
    /// "5", inside the `<think>`, as before.
    #[tokio::test]
    async fn legacy_completions_still_match_stops_everywhere() {
        const PARTS: [&str; 3] = ["<think>\ncount 1..5", "</think>\n\n1, 2, 3, 4, ", "5, 6"];
        for stream in [false, true] {
            let app = script_app_full(
                &PARTS,
                "",
                true,
                false,
                SSE_KEEPALIVE_INTERVAL,
                Duration::ZERO,
            )
            .await
            .0;
            let body = serde_json::json!({"model": "mock-model", "prompt": "count",
                "stop": "5", "stream": stream});
            let (status, text) = post_text(app, "/v1/completions", &body).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            let out: String = if stream {
                sse_events(&text)
                    .iter()
                    .filter_map(|e| e["choices"][0]["text"].as_str())
                    .collect()
            } else {
                let v: Value = serde_json::from_str(&text).unwrap();
                v["choices"][0]["text"].as_str().unwrap().to_owned()
            };
            assert_eq!(out, "<think>\ncount 1..", "stream={stream}");
        }
    }

    /// The engine gets the stops, and the task says whether the prompt opened
    /// the reasoning, so a one-shot engine's own check waits for the answer
    /// as the API's matcher does. Only an engine that renders the template
    /// itself (sycl-llama, whose stop words see reasoning and answer as one
    /// text) loses them, thinking on or off: its template may open the
    /// reasoning either way.
    #[tokio::test]
    async fn stops_reach_the_engine_unless_it_renders_the_template() {
        // Writes `<think>`: thinking on may reason, thinking off renders the
        // closed empty block.
        const THINKING: &str = "{{ messages[0].content }}\
            {% if not enable_thinking %}<think></think>{% endif %}";
        // Ends the prompt inside `<think>` whatever the toggle.
        const OPENS: &str = "{{ messages[0].content }}<think>\n";
        const PLAIN: &str = "{{ messages[0].content }}";
        let stop = serde_json::json!({"stop": ["5"]});
        let off = serde_json::json!({"stop": ["5"], "enable_thinking": false});
        let tag = serde_json::json!({"stop": ["5"],
            "messages": [{"role": "user", "content": "Write the tag <think>"}]});
        // `engine_renders`: the engine renders the template (sycl-llama).
        // `kept`: the engine gets the stops; `opens`: the task's
        // `reply_opens_in_reasoning`.
        for (chat, extra, template, engine_renders, kept, opens) in [
            (true, &stop, Some(THINKING), false, true, false),
            (true, &off, Some(THINKING), false, true, false),
            (true, &stop, Some(OPENS), false, true, true),
            (true, &off, Some(OPENS), false, true, true),
            (true, &stop, Some(PLAIN), false, true, false),
            (true, &stop, None, false, true, false),
            (false, &stop, Some(THINKING), false, true, false),
            (false, &stop, Some(OPENS), false, true, false),
            (true, &stop, Some(PLAIN), true, false, false),
            (true, &off, Some(PLAIN), true, false, false),
            (false, &stop, Some(PLAIN), true, true, false),
            // No chat template: the legacy prompt is the user's own text, so
            // a `<think>` it ends with opens nothing.
            (true, &tag, None, false, true, false),
            // A template that opens the reasoning still does.
            (true, &tag, Some(OPENS), false, true, true),
        ] {
            let t = captured_task_templated(chat, extra.clone(), template, engine_renders).await;
            let want: Vec<String> = if kept { vec!["5".into()] } else { vec![] };
            let at = format!("chat={chat} {extra} {template:?} engine_renders={engine_renders}");
            assert_eq!(t.sampling.stop, want, "{at}");
            assert_eq!(t.reply_opens_in_reasoning, opens, "{at}");
        }
    }

    fn reply_run(stops: &[&str], opens: bool, pieces: &[&str]) -> (Vec<String>, bool, String) {
        let stops: Vec<String> = stops.iter().map(|s| (*s).to_owned()).collect();
        let mut m = StopMatcher::for_reply(&stops, opens);
        let out = pieces.iter().map(|p| m.push(p)).collect();
        let stopped = m.stopped();
        (out, stopped, m.finish())
    }

    #[test]
    fn reply_stop_inside_think_is_ignored_and_the_answer_cut() {
        let (out, stopped, rest) = reply_run(
            &["5"],
            false,
            &["<think>1,2,3,4,5", " ok</think>1, 2, 3, 4, ", "5, 6"],
        );
        // Reasoning is released as it arrives, nothing held.
        assert_eq!(out, ["<think>1,2,3,4,5", " ok</think>1, 2, 3, 4, ", ""]);
        assert!(stopped);
        assert_eq!(rest, "");
    }

    #[test]
    fn reply_without_reasoning_matches_as_new_does() {
        for (stops, pieces) in [
            (
                &["\nObservation:"][..],
                &["Thought: x\nObs", "ervation: y", "z"][..],
            ),
            (&["5"], &["1, 2, 3, 4, ", "5, 6"]),
            (&["ab", "b"], &["xa", "b", "c"]),
            (&["zz"], &["no stop here", " at all"]),
            (&["5"], &["  <think>5</think>"]),
        ] {
            let plain = stop_matcher_run(stops, pieces);
            assert_eq!(
                reply_run(stops, false, pieces),
                plain,
                "{stops:?} {pieces:?}"
            );
        }
    }

    #[test]
    fn reply_stop_split_across_pieces_right_after_think_close() {
        let (out, stopped, _) = reply_run(
            &["STOP"],
            false,
            &["<think>a STOP b</th", "ink>ST", "OP tail"],
        );
        assert_eq!(out, ["<think>a STOP b</th", "ink>", ""]);
        assert!(stopped);
        // The close itself split across three pieces.
        let (out, stopped, _) = reply_run(&["5"], false, &["<think>5<", "/thi", "nk>4", "5"]);
        assert_eq!(out.concat(), "<think>5</think>4");
        assert!(stopped);
    }

    #[test]
    fn reply_opened_by_the_prompt_starts_in_reasoning() {
        let (out, stopped, _) = reply_run(&["5"], true, &["1,5", "</think>", "x5y"]);
        assert_eq!(out, ["1,5", "</think>", "x"]);
        assert!(stopped);
        assert!(prompt_opens_reasoning("<|im_start|>assistant\n<think>\n"));
        assert!(!prompt_opens_reasoning(
            "assistant\n<think>\n\n</think>\n\n"
        ));
        assert!(!prompt_opens_reasoning("assistant\n"));
    }

    #[test]
    fn reply_that_never_closes_its_reasoning_ignores_stops() {
        let (out, stopped, rest) = reply_run(&["5"], false, &["<think>5 5", " 5"]);
        assert_eq!(out, ["<think>5 5", " 5"]);
        assert!(!stopped);
        assert_eq!(rest, "");
        let (out, stopped, _) = reply_run(&["5"], true, &["5 5"]);
        assert_eq!(out, ["5 5"]);
        assert!(!stopped);
    }

    #[test]
    fn reply_start_that_may_become_think_waits_for_the_next_text() {
        // `<` could open `<think>`: decided by the next piece, then matched.
        let (out, stopped, _) = reply_run(&["5"], false, &["<", "b>5"]);
        assert_eq!(out, ["", "<b>"]);
        assert!(stopped);
        // Ended while still undecided: it is answer text, matched at finish.
        let (out, stopped, rest) = reply_run(&["h"], false, &["<t", "h"]);
        assert_eq!(out, ["", ""]);
        assert!(!stopped);
        assert_eq!(rest, "<t");
        let (_, _, rest) = reply_run(&["zz"], false, &["<thi"]);
        assert_eq!(rest, "<thi");
    }

    #[test]
    fn reply_answer_start_follows_the_matcher() {
        assert_eq!(reply_answer_start("plain 5", false), Some(0));
        assert_eq!(reply_answer_start("<think>5</think>x", false), Some(16));
        assert_eq!(reply_answer_start("5</think>x", true), Some(9));
        assert_eq!(reply_answer_start("<think>5", false), None);
        assert_eq!(reply_answer_start(" <think>5", false), Some(0));
    }

    /// Twenty filler parts after `head`: an engine that ran to its end would
    /// emit all of them.
    fn script(head: &[&'static str]) -> Vec<&'static str> {
        let mut parts = head.to_vec();
        parts.extend(std::iter::repeat_n("filler ", 20));
        parts
    }

    fn stop_matcher_run(stops: &[&str], pieces: &[&str]) -> (Vec<String>, bool, String) {
        let stops: Vec<String> = stops.iter().map(|s| (*s).to_owned()).collect();
        let mut m = StopMatcher::new(&stops);
        let out = pieces.iter().map(|p| m.push(p)).collect();
        let stopped = m.stopped();
        (out, stopped, m.finish())
    }

    #[test]
    fn stop_matcher_cuts_at_a_match_split_across_pieces() {
        let (out, stopped, rest) = stop_matcher_run(
            &["\nObservation:"],
            &["Thought: x\nObs", "ervation: y", "z"],
        );
        assert_eq!(out, ["Thought: x", "", ""]);
        assert!(stopped);
        assert_eq!(rest, "");
    }

    #[test]
    fn stop_matcher_releases_text_that_cannot_start_a_stop() {
        // No added latency: nothing is held unless it may begin a stop.
        let (out, stopped, rest) = stop_matcher_run(&["STOP"], &["alpha ", "bravo S", "ix"]);
        assert_eq!(out, ["alpha ", "bravo ", "Six"]);
        assert!(!stopped);
        assert_eq!(rest, "");
        let (out, _, rest) = stop_matcher_run(&["STOP"], &["alpha ST"]);
        assert_eq!(out, ["alpha "]);
        assert_eq!(rest, "ST", "an unmatched prefix comes back at the end");
        let (out, _, _) = stop_matcher_run(&[], &["a", "b"]);
        assert_eq!(out, ["a", "b"], "no stop: everything passes through");
        let (out, _, _) = stop_matcher_run(&[""], &["a"]);
        assert_eq!(out, ["a"], "an empty stop matches nothing");
    }

    #[test]
    fn stop_matcher_handles_a_stop_at_the_start_and_the_earliest_of_several() {
        let (out, stopped, _) = stop_matcher_run(&["STOP"], &["STOP and more"]);
        assert_eq!(out, [""]);
        assert!(stopped);
        let (out, _, _) = stop_matcher_run(&["zeta", "beta"], &["alpha beta gamma zeta"]);
        assert_eq!(out, ["alpha "], "earliest match wins, not first listed");
        let (out, _, _) = stop_matcher_run(&["ab", "b"], &["xa", "b"]);
        assert_eq!(out, ["x", ""]);
        let (out, stopped, _) = stop_matcher_run(&["STOP"], &["a", "b"]);
        assert_eq!(out, ["a", "b"]);
        assert!(!stopped);
        let mut m = StopMatcher::new(&["x".into()]);
        assert_eq!(m.push("ax"), "a");
        assert_eq!(m.push("more"), "", "nothing after the match");
    }

    #[test]
    fn stop_matcher_keeps_multibyte_chars_whole() {
        let (out, stopped, rest) = stop_matcher_run(&["日本語"], &["xx日本", "語の"]);
        assert_eq!(out, ["xx", ""]);
        assert!(stopped);
        assert_eq!(rest, "");
        // The hold-back window starts mid-char here; it must not split one.
        let (out, stopped, rest) = stop_matcher_run(&["é!!"], &["ééé", "é"]);
        assert_eq!(out, ["éé", "é"]);
        assert!(!stopped);
        assert_eq!(rest, "é");
    }

    #[test]
    fn stop_matcher_is_linear_in_a_huge_client_stop() {
        // A ~200 KB stop is within the body limit. The matcher must not
        // rescan the held tail per offset (quadratic in the stop's length).
        let stop = format!("{}b", "a".repeat(200_000));
        let mut m = StopMatcher::new(&[stop, "zz".into()]);
        let chunk = "a".repeat(1000);
        let started = std::time::Instant::now();
        let mut released = 0;
        for _ in 0..400 {
            released += m.push(&chunk).len();
        }
        // Everything but the 200 000-byte partial match has gone out.
        assert_eq!(released, 400_000 - 200_000);
        assert!(!m.stopped());
        assert_eq!(m.push("b"), "", "the held tail was the match itself");
        assert!(m.stopped(), "the stop completes on the final byte");
        // Generous bound: the quadratic version took hours here.
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "{:?}",
            started.elapsed()
        );
        // The same stream with a near-miss byte releases the held tail.
        let mut m = StopMatcher::new(&[format!("{}b", "a".repeat(200_000))]);
        assert_eq!(m.push(&"a".repeat(250_000)).len(), 50_000);
        assert_eq!(m.push("c").len(), 200_001);
    }

    #[test]
    fn stop_matcher_handles_self_overlapping_stops() {
        // KMP fallbacks: a failed partial match may still end in a shorter one.
        let (out, stopped, _) = stop_matcher_run(&["aab"], &["aa", "aab"]);
        assert_eq!(out, ["", "aa"], "\"aaaab\" matches at byte 2");
        assert!(stopped);
        let (out, stopped, _) = stop_matcher_run(&["abab"], &["xaba", "bab"]);
        assert_eq!(out, ["x", ""]);
        assert!(stopped);
        let (out, _, rest) = stop_matcher_run(&["abac"], &["ababa"]);
        assert_eq!(out, ["ab"]);
        assert_eq!(rest, "aba");
    }

    async fn assert_cancelled(log: &ScriptLog) {
        // The cancel is applied when the engine stream drops; a body read to
        // its end has dropped it.
        for _ in 0..100 {
            if !log.cancelled.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            log.cancelled.lock().unwrap().len(),
            1,
            "engine saw no cancel"
        );
        assert!(
            log.emitted.load(Ordering::SeqCst) < 10,
            "engine kept generating: {} parts",
            log.emitted.load(Ordering::SeqCst)
        );
    }

    #[tokio::test]
    async fn non_streaming_chat_stops_at_the_match_and_cancels_the_engine() {
        let (app, log, _) = script_app(
            &script(&["alpha ", "bravo\nObs", "ervation: x"]),
            false,
            SSE_KEEPALIVE_INTERVAL,
        )
        .await;
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["zzz", "\nObservation:"]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["choices"][0]["message"]["content"], "alpha bravo");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["completion_tokens"], 3, "tokens received so far");
        // Reported on the first chunk, so known before the cut.
        assert_eq!(v["usage"]["prompt_tokens"], 5, "{v}");
        assert_eq!(v["usage"]["total_tokens"], 8, "{v}");
        crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
        assert_cancelled(&log).await;
    }

    #[tokio::test]
    async fn non_streaming_completions_stop_at_the_match_and_cancel_the_engine() {
        let (app, log, _) =
            script_app(&script(&["STOP right away"]), false, SSE_KEEPALIVE_INTERVAL).await;
        let (status, v) = post_completions(
            app,
            serde_json::json!({"model": "mock-model", "prompt": "hi", "stop": "STOP"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["choices"][0]["text"], "");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
        assert_eq!(v["usage"]["prompt_tokens"], 5, "{v}");
        crate::spec_schema::assert_spec("CreateCompletionResponse", &v);
        assert_cancelled(&log).await;
    }

    /// A non-streaming stop match answers at once: it doesn't wait for the
    /// engine step the forwarder has already started (one token time on a
    /// per-token engine whose step blocks).
    #[tokio::test]
    async fn a_non_streaming_stop_answers_without_waiting_for_the_next_step() {
        const STEP: Duration = Duration::from_millis(300);
        for path in ["/v1/chat/completions", "/v1/completions"] {
            let (app, log, _) = script_app_full(
                &["alpha ", "STOP x", "more", "more"],
                "",
                true,
                false,
                SSE_KEEPALIVE_INTERVAL,
                STEP,
            )
            .await;
            let body = if path == "/v1/completions" {
                serde_json::json!({"model": "mock-model", "prompt": "hi", "stop": "STOP"})
            } else {
                serde_json::json!({"model": "mock-model", "stop": "STOP",
                    "messages": [{"role": "user", "content": "hi"}]})
            };
            let started = std::time::Instant::now();
            let (status, text) = post_text(app.clone(), path, &body).await;
            let took = started.elapsed();
            assert_eq!(status, StatusCode::OK, "{path}: {text}");
            assert!(text.contains("alpha"), "{path}: {text}");
            // The matching chunk is the second step's: 2 * STEP. The next
            // step would end at 3 * STEP.
            assert!(
                took < STEP * 2 + STEP * 3 / 4,
                "{path}: answered {took:?} after the start, past the next step"
            );
            assert_released(&log).await;
            let (status, _) = post_text(app, path, &body).await;
            assert_eq!(status, StatusCode::OK, "{path}: the slot is free again");
        }
    }

    #[tokio::test]
    async fn streaming_chat_cuts_at_the_match_and_cancels_the_engine() {
        let (app, log, _) = script_app(
            &script(&["héllo wör", "ld ST", "OP tail"]),
            false,
            SSE_KEEPALIVE_INTERVAL,
        )
        .await;
        let (status, body) = post_text(
            app,
            "/v1/chat/completions",
            &serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stop": "STOP", "stream": true,
                "stream_options": {"include_usage": true}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
        let events = sse_events(&body);
        for event in &events {
            crate::spec_schema::assert_spec("CreateChatCompletionStreamResponse", event);
        }
        let contents: Vec<&str> = events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["content"].as_str())
            .collect();
        // "héllo wör" goes out at once; "ST" is held until "OP" completes the stop.
        assert_eq!(contents, ["héllo wör", "ld ", ""], "{body}");
        let finishes: Vec<&Value> = events
            .iter()
            .map(|e| &e["choices"][0]["finish_reason"])
            .filter(|f| !f.is_null())
            .collect();
        assert_eq!(finishes, [&serde_json::json!("stop")], "{body}");
        let usage = &events.last().unwrap()["usage"];
        assert_eq!(usage["completion_tokens"], 3, "{body}");
        assert_eq!(usage["prompt_tokens"], 5, "{body}");
        assert_cancelled(&log).await;
    }

    #[tokio::test]
    async fn streaming_completions_cut_at_the_match_and_cancel_the_engine() {
        let (app, log, _) = script_app(
            &script(&["one ", "two END three"]),
            false,
            SSE_KEEPALIVE_INTERVAL,
        )
        .await;
        let (status, body) = post_text(
            app,
            "/v1/completions",
            &serde_json::json!({"model": "mock-model", "prompt": "P: ",
                "echo": true, "stop": ["END"], "stream": true,
                "stream_options": {"include_usage": true}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&body);
        let texts: Vec<&str> = events
            .iter()
            .filter_map(|e| e["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(texts, ["P: one ", "two "], "{body}");
        let n = events.len();
        assert_eq!(events[n - 2]["choices"][0]["finish_reason"], "stop");
        assert_eq!(events[n - 1]["usage"]["prompt_tokens"], 5, "{body}");
        assert_eq!(events[n - 1]["usage"]["completion_tokens"], 2, "{body}");
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
        assert_cancelled(&log).await;
    }

    #[tokio::test]
    async fn streaming_tool_requests_cut_at_the_match_too() {
        let (app, log, _) = script_app(
            &script(&["Sure, ", "checking STOP now"]),
            false,
            SSE_KEEPALIVE_INTERVAL,
        )
        .await;
        let (status, body) = post_text(
            app,
            "/v1/chat/completions",
            &serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "stop": "STOP", "stream": true,
                "stream_options": {"include_usage": true}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&body);
        for event in &events {
            crate::spec_schema::assert_spec("CreateChatCompletionStreamResponse", event);
        }
        assert_eq!(streamed_content(&events), "Sure, checking ", "{body}");
        let n = events.len();
        assert_eq!(events[n - 2]["choices"][0]["finish_reason"], "stop");
        assert_eq!(events[n - 1]["usage"]["prompt_tokens"], 5, "{body}");
        assert_eq!(events[n - 1]["usage"]["completion_tokens"], 2, "{body}");
        assert_cancelled(&log).await;
    }

    /// The frame a stop cut ends with carries the completion count, the same
    /// number `usage` reports: mid-stream and on the final chunk, for chat,
    /// tools and /v1/completions.
    #[tokio::test]
    async fn a_stream_cut_at_a_stop_reports_its_completion_count() {
        const CHAT: &str = "/v1/chat/completions";
        const CUT: &[&str] = &["one ", "two STOP x"];
        // Two tokens arrive in every case: "one " and the chunk with the stop.
        let want = 2;
        for (path, tools, parts, final_text) in [
            (CHAT, false, CUT, ""),
            (CHAT, true, CUT, ""),
            ("/v1/completions", false, CUT, ""),
            // A one-shot engine: the stop is on the final chunk.
            (CHAT, false, &["one "][..], "two STOP x"),
        ] {
            let (app, _log, _) = script_app_full(
                parts,
                final_text,
                true,
                false,
                SSE_KEEPALIVE_INTERVAL,
                Duration::ZERO,
            )
            .await;
            let mut body = serde_json::json!({"model": "mock-model",
                "stop": "STOP", "stream": true,
                "stream_options": {"include_usage": true}});
            if path == "/v1/completions" {
                body["prompt"] = serde_json::json!("hi");
            } else {
                body["messages"] = serde_json::json!([{"role": "user", "content": "hi"}]);
            }
            if tools {
                body["tools"] =
                    serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
            }
            let (status, text) = post_text(app, path, &body).await;
            assert_eq!(status, StatusCode::OK, "{path} tools={tools}: {text}");
            let events = sse_events(&text);
            let cut = events
                .iter()
                .find(|e| e["choices"][0]["finish_reason"] == "stop")
                .unwrap_or_else(|| panic!("{path} tools={tools}: no stop frame: {text}"));
            assert_eq!(
                cut["completion_tokens"], want,
                "{path} tools={tools} final_text={final_text:?}: {text}"
            );
            assert_eq!(
                events.last().unwrap()["usage"]["completion_tokens"],
                want,
                "{path} tools={tools}: {text}"
            );
        }
    }

    #[tokio::test]
    async fn stop_inside_the_final_chunk_keeps_its_prompt_count() {
        // A one-shot engine: everything, and the only prompt count, on the
        // final chunk. The count must be read before the stop check.
        for tools in [false, true] {
            let (app, _log, _) = script_app_full(
                &["Sure, "],
                "done STOP tail",
                false,
                false,
                SSE_KEEPALIVE_INTERVAL,
                Duration::ZERO,
            )
            .await;
            let mut body = serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stop": "STOP", "stream": true,
                "stream_options": {"include_usage": true}});
            if tools {
                body["tools"] =
                    serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
            }
            let (status, text) = post_text(app, "/v1/chat/completions", &body).await;
            assert_eq!(status, StatusCode::OK);
            let events = sse_events(&text);
            assert_eq!(
                streamed_content(&events),
                "Sure, done ",
                "tools={tools}: {text}"
            );
            let n = events.len();
            assert_eq!(
                events[n - 2]["choices"][0]["finish_reason"],
                "stop",
                "{text}"
            );
            assert_eq!(
                events[n - 1]["usage"]["prompt_tokens"],
                5,
                "tools={tools}: {text}"
            );
        }
        // Non-streaming, both endpoints.
        let (app, _log, _) = script_app_full(
            &["Sure, "],
            "done STOP tail",
            false,
            false,
            SSE_KEEPALIVE_INTERVAL,
            Duration::ZERO,
        )
        .await;
        let (_, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}], "stop": "STOP"}),
        )
        .await;
        assert_eq!(v["choices"][0]["message"]["content"], "Sure, done ", "{v}");
        assert_eq!(v["usage"]["prompt_tokens"], 5, "{v}");
        let (app, _log, _) = script_app_full(
            &["Sure, "],
            "done STOP tail",
            false,
            false,
            SSE_KEEPALIVE_INTERVAL,
            Duration::ZERO,
        )
        .await;
        let (_, v) = post_completions(
            app,
            serde_json::json!({"model": "mock-model", "prompt": "hi", "stop": "STOP"}),
        )
        .await;
        assert_eq!(v["choices"][0]["text"], "Sure, done ", "{v}");
        assert_eq!(v["usage"]["prompt_tokens"], 5, "{v}");
    }

    /// Reads `uri`'s stream from a gated engine until a keep-alive comment
    /// arrives, then opens the gate and reads the rest.
    async fn read_with_keepalive(uri: &str, payload: Value) -> String {
        let (app, _log, gate) =
            script_app(&["first ", "second "], true, Duration::from_millis(50)).await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body = resp.into_body().into_data_stream();
        let mut text = String::new();
        while !text.contains(": keep-alive") {
            let frame = tokio::time::timeout(Duration::from_secs(10), body.next())
                .await
                .expect("a keep-alive comment while the engine is idle")
                .unwrap_or_else(|| panic!("body ended before a keep-alive: {text}"))
                .unwrap();
            text.push_str(std::str::from_utf8(&frame).unwrap());
        }
        gate.store(true, Ordering::SeqCst);
        while let Some(frame) = body.next().await {
            text.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
        }
        text
    }

    fn assert_keepalive_body(body: &str, object: &str) {
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
        // SSE events are separated by a blank line: each one is either the
        // comment or a single `data:` line, never a mix.
        let events: Vec<&str> = body.split("\n\n").filter(|e| !e.is_empty()).collect();
        assert!(events.contains(&": keep-alive"), "{body}");
        for event in events {
            if event == ": keep-alive" || event == "data: [DONE]" {
                continue;
            }
            let json = event
                .strip_prefix("data: ")
                .unwrap_or_else(|| panic!("{event:?}"));
            assert!(!json.contains("keep-alive"), "{event}");
            let v: Value = serde_json::from_str(json).unwrap();
            assert_eq!(v["object"], object, "{event}");
            if object == "chat.completion.chunk" {
                crate::spec_schema::assert_spec("CreateChatCompletionStreamResponse", &v);
            }
        }
    }

    #[tokio::test]
    async fn idle_streams_send_keepalive_comments() {
        let chat = serde_json::json!({"model": "mock-model",
            "messages": [{"role": "user", "content": "hi"}], "stream": true});
        let body = read_with_keepalive("/v1/chat/completions", chat.clone()).await;
        assert_keepalive_body(&body, "chat.completion.chunk");
        assert_eq!(
            streamed_content(&sse_events(&body.replace(": keep-alive\n\n", ""))),
            "first second "
        );
        let mut tools = chat;
        tools["tools"] = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
        let body = read_with_keepalive("/v1/chat/completions", tools).await;
        assert_keepalive_body(&body, "chat.completion.chunk");
        let text = serde_json::json!({"model": "mock-model", "prompt": "hi", "stream": true});
        let body = read_with_keepalive("/v1/completions", text).await;
        assert_keepalive_body(&body, "text_completion");
    }

    // --- Legacy functions: streaming and edge cases -------------------------

    #[test]
    fn unknown_function_call_names_the_list_the_request_used() {
        let mut req = chat_request(serde_json::json!({
            "functions": [{"name": "get_weather"}],
            "function_call": {"name": "get_time"},
        }));
        let e = req.apply_legacy_functions().unwrap_err();
        assert!(e.contains("not in functions"), "{e}");
        let mut req = chat_request(serde_json::json!({
            "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            "function_call": {"name": "get_time"},
        }));
        let e = req.apply_legacy_functions().unwrap_err();
        assert!(e.contains("not in tools"), "{e}");
        assert!(e.contains("function_call"), "{e}");
    }

    #[test]
    fn synthesised_ids_cannot_collide_with_a_clients_call_n() {
        // A client's own `call_0` next to a legacy call: the synthesised id
        // uses a prefix no client sends.
        let req = legacy_request(serde_json::json!({
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [{"id": "call_0",
                    "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_0", "content": "1"},
                {"role": "assistant", "content": null,
                 "function_call": {"name": "f", "arguments": "{}"}},
                {"role": "function", "name": "f", "content": "2"},
            ],
        }));
        let m = &req.messages;
        let id = &m[2].tool_calls.as_ref().unwrap()[0].id;
        assert_ne!(id, "call_0");
        assert_eq!(m[3].tool_call_id.as_ref(), Some(id));
    }

    #[test]
    fn empty_tool_calls_beside_function_call_maps_the_function_call() {
        let req = legacy_request(serde_json::json!({
            "messages": [
                {"role": "assistant", "content": null, "tool_calls": [],
                 "function_call": {"name": "f", "arguments": "{\"a\":1}"}},
                {"role": "function", "name": "f", "content": "2"},
            ],
        }));
        let calls = req.messages[0].tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.arguments, "{\"a\":1}");
        assert_eq!(req.messages[1].tool_call_id.as_ref(), Some(&calls[0].id));
    }

    #[test]
    fn function_reply_after_tool_calls_takes_the_first_call_id() {
        // Both sent: `tool_calls` wins as the history, and the `function`
        // reply answers its first call instead of an id nothing matches.
        let req = legacy_request(serde_json::json!({
            "messages": [
                {"role": "assistant", "content": null,
                 "tool_calls": [
                    {"id": "abc", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "def", "type": "function", "function": {"name": "g", "arguments": "{}"}}],
                 "function_call": {"name": "f", "arguments": "{}"}},
                {"role": "function", "name": "f", "content": "2"},
            ],
        }));
        assert_eq!(req.messages[0].tool_calls.as_ref().unwrap().len(), 2);
        assert_eq!(req.messages[1].tool_call_id.as_deref(), Some("abc"));
    }

    #[tokio::test]
    async fn bad_message_field_422_names_its_path() {
        let (status, body) = post_chat_text(
            make_app().await,
            &serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": 5}]}),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert!(body.contains("messages[0].content"), "{body}");
        let (status, body) = post_chat_text(
            make_app().await,
            &serde_json::json!({"model": "mock-model",
                "messages": [{"role": "assistant", "content": null,
                    "function_call": {"name": 1}}]}),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert!(body.contains("messages[0].function_call.name"), "{body}");
    }

    #[tokio::test]
    async fn negative_seed_is_accepted_and_reaches_the_engine() {
        for chat in [true, false] {
            let t = captured_task(chat, serde_json::json!({"seed": -1})).await;
            assert_eq!(t.sampling.seed, Some(u64::MAX), "chat={chat}");
            let t = captured_task(chat, serde_json::json!({"seed": 1234})).await;
            assert_eq!(t.sampling.seed, Some(1234), "chat={chat}");
            // Above i64::MAX, as main accepted (u64).
            let t = captured_task(chat, serde_json::json!({"seed": u64::MAX})).await;
            assert_eq!(t.sampling.seed, Some(u64::MAX), "chat={chat}");
            let t = captured_task(chat, serde_json::json!({"seed": null})).await;
            assert_eq!(t.sampling.seed, None, "chat={chat}");
        }
    }

    // --- Keep-alive during a blocking engine step ------------------------

    /// One `step()` that blocks well past the keep-alive interval: the comment
    /// must still go out, from the body task, while the engine is stuck.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn keepalive_goes_out_during_a_blocking_engine_step() {
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model", "stream": true,
                    "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model", "stream": true,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "f"}}]}),
            ),
            (
                "/v1/completions",
                serde_json::json!({"model": "mock-model", "prompt": "hi", "stream": true}),
            ),
        ] {
            let (app, _log, _) = script_app_full(
                &["only "],
                "",
                true,
                false,
                Duration::from_millis(50),
                Duration::from_millis(400),
            )
            .await;
            let (status, body) = post_text(app, uri, &payload).await;
            assert_eq!(status, StatusCode::OK);
            let first_data = body.find("data: ").expect("a data frame");
            let first_ping = body
                .find(": keep-alive")
                .unwrap_or_else(|| panic!("{uri}: no keep-alive while the step blocked: {body}"));
            assert!(first_ping < first_data, "{uri}: {body}");
            assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
        }
    }

    /// A client that disconnects while a step blocks still cancels the task
    /// once the step returns, and frees its slot.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn disconnect_during_a_blocking_step_still_cancels() {
        let (app, log, _) = script_app_full(
            &script(&["a "]),
            "",
            true,
            false,
            Duration::from_millis(20),
            Duration::from_millis(100),
        )
        .await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({"model": "mock-model", "stream": true,
                            "messages": [{"role": "user", "content": "hi"}]})
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let mut body = resp.into_body().into_data_stream();
        // A keep-alive first (the first step blocks), then disconnect.
        let frame = tokio::time::timeout(Duration::from_secs(10), body.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(&frame[..], b": keep-alive\n\n");
        drop(body);
        assert_cancelled(&log).await;
    }

    /// A stream that ends without a final chunk (the task was cancelled)
    /// still sends the text the stop matcher was holding: it never matched.
    #[tokio::test]
    async fn cancelled_stream_releases_a_held_stop_prefix() {
        for tools in [false, true] {
            let (app, _log, gate) =
                script_app(&["first ST", "never sent"], true, SSE_KEEPALIVE_INTERVAL).await;
            let mut payload = serde_json::json!({"model": "mock-model", "stream": true,
                "messages": [{"role": "user", "content": "hi"}], "stop": "STOP"});
            if tools {
                payload["tools"] =
                    serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
            }
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(payload.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            let mut body = resp.into_body().into_data_stream();
            let mut text = String::new();
            while !text.contains("first ") {
                let frame = tokio::time::timeout(Duration::from_secs(10), body.next())
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                text.push_str(std::str::from_utf8(&frame).unwrap());
            }
            let id = sse_events(&text)[0]["id"].as_str().unwrap().to_owned();
            let cancel = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(format!("/v1/cancel/{id}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(cancel.status(), StatusCode::OK);
            while let Some(frame) = body.next().await {
                text.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
            }
            drop(gate);
            assert_eq!(
                streamed_content(&sse_events(&text)),
                "first ST",
                "tools={tools}: {text}"
            );
            assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
        }
    }

    /// A marker-dialect stream that ends without a final chunk (cancelled)
    /// still sends what the marker filter held (`<|`, maybe a split special
    /// token that never completed) and closes the open thinking block:
    /// streamed (with and without tools) and not.
    #[tokio::test]
    async fn cancelled_marker_stream_flushes_the_held_text() {
        const WANT: &str = "<think>thinking <|</think>";
        for (stream, tools) in [(false, false), (true, false), (true, true)] {
            let (app, log, gate) = script_app_opts(
                &[
                    "<|message_model|><|content_thinking|>thinking <|",
                    "never sent",
                ],
                ScriptOpts {
                    gated: true,
                    marker_dialect: Some(MarkerDialect {
                        ids: MarkerIds::Inkling {
                            message_model: 200001,
                            content_text: 200004,
                            content_thinking: 200008,
                            end_message: 200010,
                            invoke_tool_json: 200049,
                        },
                        specials: vec![],
                        in_text: true,
                    }),
                    ..ScriptOpts::default()
                },
            )
            .await;
            let mut payload = serde_json::json!({"model": "mock-model", "stream": stream,
                "messages": [{"role": "user", "content": "hi"}]});
            if tools {
                payload["tools"] =
                    serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
            }
            let request = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap();
            let pending = tokio::spawn(app.clone().oneshot(request));
            // The first part is out (the rest waits on the gate): cancel.
            let mut id = None;
            for _ in 0..1000 {
                if log.emitted.load(Ordering::SeqCst) >= 1 {
                    id = log.submitted.lock().unwrap().first().cloned();
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            let id = id.expect("first part emitted");
            let cancel = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri(format!("/v1/cancel/{id}"))
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(cancel.status(), StatusCode::OK);
            let resp = tokio::time::timeout(Duration::from_secs(10), pending)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            let text = String::from_utf8(bytes.to_vec()).unwrap();
            drop(gate);
            let content = if stream {
                streamed_content(&sse_events(&text))
            } else {
                let v: Value = serde_json::from_str(&text).unwrap();
                v["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            };
            assert_eq!(content, WANT, "stream={stream} tools={tools}: {text}");
        }
    }

    #[tokio::test]
    async fn null_include_usage_means_false() {
        let (status, body) = post_text(
            make_app().await,
            "/v1/chat/completions",
            &serde_json::json!({"model": "mock-model", "stream": true,
                "messages": [{"role": "user", "content": "alpha"}],
                "stream_options": {"include_usage": null}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(!body.contains("\"usage\""), "{body}");
        let (status, body) = post_text(
            make_app().await,
            "/v1/completions",
            &serde_json::json!({"model": "mock-model", "prompt": "alpha", "stream": true,
                "stream_options": {"include_usage": null}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    #[tokio::test]
    async fn non_integer_seed_is_still_rejected() {
        let (status, _) = post_chat(
            make_app().await,
            serde_json::json!({"model": "mock-model", "seed": 1.5,
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }

    // --- Forwarder pacing, errors, panics, slot release ------------------

    /// Sends `payload` to `uri` and returns each body frame with the time it
    /// arrived, measured from the request. The body is read on a spawned
    /// task, as hyper's connection task reads it in the server: a test body
    /// polled from `block_on` would never sit in a worker's LIFO slot.
    async fn timed_frames(
        app: Router,
        uri: &'static str,
        payload: &Value,
    ) -> Vec<(Duration, String)> {
        let payload = payload.clone();
        tokio::spawn(async move { timed_frames_inner(app, uri, &payload).await })
            .await
            .unwrap()
    }

    async fn timed_frames_inner(
        app: Router,
        uri: &str,
        payload: &Value,
    ) -> Vec<(Duration, String)> {
        let t0 = tokio::time::Instant::now();
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let mut body = resp.into_body().into_data_stream();
        let mut frames = Vec::new();
        while let Some(frame) = body.next().await {
            let text = String::from_utf8(frame.unwrap().to_vec()).unwrap();
            if !text.is_empty() {
                frames.push((t0.elapsed(), text));
            }
        }
        frames
    }

    /// The forwarder must hand each chunk over before it steps the engine
    /// again: with two 300 ms steps, the first chunk lands near 300 ms (not a
    /// step late, near 600 ms), and a keep-alive goes out during the second.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn forwarded_chunks_are_not_a_step_late() {
        let (app, _log, _) = script_app_opts(
            &["one ", "two "],
            ScriptOpts {
                keepalive: Duration::from_millis(100),
                step_delay: Duration::from_millis(300),
                ..ScriptOpts::default()
            },
        )
        .await;
        let frames = timed_frames(
            app,
            "/v1/chat/completions",
            &serde_json::json!({"model": "mock-model", "stream": true,
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        let at = |needle: &str| {
            frames
                .iter()
                .find(|(_, f)| f.contains(needle))
                .unwrap_or_else(|| panic!("no {needle:?} in {frames:?}"))
                .0
        };
        let first = at("\"one \"");
        let second = at("\"two \"");
        assert!(
            first < Duration::from_millis(500),
            "first chunk at {first:?}: {frames:?}"
        );
        assert!(
            frames
                .iter()
                .any(|(t, f)| f == ": keep-alive\n\n" && *t > first && *t < second),
            "no keep-alive during the second step: {frames:?}"
        );
    }

    /// After an SSE error event the stream ends: no held stop prefix (or
    /// anything else) follows it.
    #[tokio::test]
    async fn nothing_follows_an_sse_error_event() {
        let (app, _log, _) = script_app_opts(
            &["first ST"],
            ScriptOpts {
                end: ScriptEnd::Error,
                ..ScriptOpts::default()
            },
        )
        .await;
        let (status, body) = post_text(
            app,
            "/v1/chat/completions",
            &serde_json::json!({"model": "mock-model", "stream": true, "stop": ["STOP"],
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = sse_events(&body);
        let err = events
            .iter()
            .position(|e| e["object"] == "error")
            .unwrap_or_else(|| panic!("no error event: {body}"));
        assert_eq!(err, events.len() - 1, "events after the error: {body}");
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    }

    /// A panicking engine step reaches the client as an error event, never a
    /// clean `[DONE]` after partial text, on every stream path.
    #[tokio::test]
    async fn engine_panic_mid_stream_is_an_error_event() {
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model", "stream": true,
                    "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model", "stream": true,
                    "messages": [{"role": "user", "content": "hi"}],
                    "tools": [{"type": "function", "function": {"name": "f"}}]}),
            ),
            (
                "/v1/completions",
                serde_json::json!({"model": "mock-model", "prompt": "hi", "stream": true}),
            ),
        ] {
            let (app, log, _) = script_app_opts(
                &["partial "],
                ScriptOpts {
                    end: ScriptEnd::Panic,
                    ..ScriptOpts::default()
                },
            )
            .await;
            let (status, body) = post_text(app, uri, &payload).await;
            assert_eq!(status, StatusCode::OK);
            let events = sse_events(&body);
            assert_eq!(
                events.last().map(|e| e["object"].clone()),
                Some(serde_json::json!("error")),
                "{uri}: {body}"
            );
            assert_released(&log).await;
        }
    }

    /// A panicking engine step fails a non-streaming request with a 503
    /// naming the panic (the forwarder catches it), and frees its slot.
    #[tokio::test]
    async fn engine_panic_without_stream_is_a_503() {
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/completions",
                serde_json::json!({"model": "mock-model", "prompt": "hi"}),
            ),
        ] {
            let (app, log, _) = script_app_opts(
                &["partial "],
                ScriptOpts {
                    end: ScriptEnd::Panic,
                    ..ScriptOpts::default()
                },
            )
            .await;
            let (status, body) = post_text(app, uri, &payload).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{uri}: {body}");
            assert!(body.contains("engine panicked"), "{uri}: {body}");
            assert_released(&log).await;
        }
    }

    /// The request's slot and in-flight count are given back.
    async fn assert_released(log: &ScriptLog) {
        for _ in 0..200 {
            if log.stats.requests_in_flight.load(Ordering::Relaxed) == 0 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!(
            "requests_in_flight stuck at {}",
            log.stats.requests_in_flight.load(Ordering::Relaxed)
        );
    }

    /// One slot: after each way a stream can end early (a stop match, a
    /// client disconnect, an engine error), the next request gets the slot
    /// (not a 503) and the in-flight gauge is back to 0.
    #[tokio::test]
    async fn the_slot_is_released_after_stop_disconnect_and_error() {
        let chat = |stop: Option<&str>| {
            let mut v = serde_json::json!({"model": "mock-model", "stream": true,
                "messages": [{"role": "user", "content": "hi"}]});
            if let Some(s) = stop {
                v["stop"] = serde_json::json!(s);
            }
            v
        };
        for (case, end) in [
            ("stop", ScriptEnd::Final),
            ("disconnect", ScriptEnd::Final),
            ("error", ScriptEnd::Error),
        ] {
            let (app, log, _) = script_app_opts(
                &script(&["a STOP "]),
                ScriptOpts {
                    end,
                    max_concurrent: 1,
                    ..ScriptOpts::default()
                },
            )
            .await;
            match case {
                "stop" => {
                    let (_, body) =
                        post_text(app.clone(), "/v1/chat/completions", &chat(Some("STOP"))).await;
                    assert!(body.contains("\"stop\""), "{body}");
                }
                "disconnect" => {
                    let resp = app
                        .clone()
                        .oneshot(
                            Request::builder()
                                .method("POST")
                                .uri("/v1/chat/completions")
                                .header("content-type", "application/json")
                                .body(Body::from(chat(None).to_string()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    let mut body = resp.into_body().into_data_stream();
                    let _ = body.next().await;
                    drop(body);
                }
                _ => {
                    let (app, log2, _) = script_app_opts(
                        &[],
                        ScriptOpts {
                            end: ScriptEnd::Error,
                            max_concurrent: 1,
                            ..ScriptOpts::default()
                        },
                    )
                    .await;
                    let (_, body) =
                        post_text(app.clone(), "/v1/chat/completions", &chat(None)).await;
                    assert!(body.contains("\"error\""), "{body}");
                    assert_released(&log2).await;
                    let (status, _) = post_text(app, "/v1/chat/completions", &chat(None)).await;
                    assert_eq!(status, StatusCode::OK, "{case}: slot still held");
                    continue;
                }
            }
            assert_released(&log).await;
            let (status, _) = post_text(app, "/v1/chat/completions", &chat(Some("STOP"))).await;
            assert_eq!(status, StatusCode::OK, "{case}: slot still held");
        }
    }

    // --- Ending a generation at the context window --------------------------

    use cascadia_types::FinishReason;

    /// A chunk stream that records being dropped (the API drops the engine
    /// stream to cancel the task).
    struct DropFlagStream {
        inner: futures::stream::Iter<std::vec::IntoIter<Chunk>>,
        dropped: Arc<std::sync::atomic::AtomicBool>,
        polled: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Stream for DropFlagStream {
        type Item = Chunk;
        fn poll_next(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Chunk>> {
            self.polled.fetch_add(1, Ordering::SeqCst);
            std::pin::Pin::new(&mut self.inner).poll_next(cx)
        }
    }

    impl FinishEarly for DropFlagStream {
        fn finish_early(self, _reason: cascadia_types::FinishReason) {}
    }

    impl Drop for DropFlagStream {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    /// Runs `chunks` through [`guard_window`]; returns what came out, whether
    /// the engine stream was dropped before the guard was, and how often the
    /// engine stream was polled.
    async fn run_guard(chunks: Vec<Chunk>, window: Option<u32>) -> (Vec<Chunk>, bool, usize) {
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let polled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut guard = guard_window(
            DropFlagStream {
                inner: futures::stream::iter(chunks),
                dropped: dropped.clone(),
                polled: polled.clone(),
            },
            window,
        );
        let mut out = Vec::new();
        while let Some(c) = guard.next().await {
            out.push(c);
        }
        let dropped_early = dropped.load(Ordering::SeqCst);
        drop(guard);
        (out, dropped_early, polled.load(Ordering::SeqCst))
    }

    fn tokens(n: usize) -> Vec<Chunk> {
        (0..n)
            .map(|i| Chunk::token("t", i as i64, format!("w{i} ")))
            .collect()
    }

    #[tokio::test]
    async fn window_guard_passes_everything_through_without_a_window() {
        let mut chunks = tokens(5);
        chunks[0].prompt_tokens = Some(100);
        chunks.push(Chunk::final_marker("t", "").with_finish_reason(FinishReason::Stop));
        let (out, _, _) = run_guard(chunks.clone(), None).await;
        assert_eq!(out, chunks);
    }

    #[tokio::test]
    async fn window_guard_ends_at_the_window_and_drops_the_engine_stream() {
        let mut chunks = tokens(10);
        chunks[0].prompt_tokens = Some(3);
        let (out, dropped, polled) = run_guard(chunks.clone(), Some(6)).await;
        assert_eq!(out.len(), 3, "{out:?}");
        assert_eq!(out[..2], chunks[..2], "chunks before the cut are untouched");
        let last = &out[2];
        assert!(last.is_final);
        assert_eq!(last.finish_reason, Some(FinishReason::Length));
        assert_eq!(last.prompt_tokens, Some(3));
        assert_eq!(last.completion_tokens, None);
        assert_eq!(last.text, "w2 ");
        assert!(dropped, "engine stream not dropped at the cut");
        assert_eq!(polled, 3, "engine stream polled past the cut");
        let mut total = 0;
        out.iter().for_each(|c| c.accumulate_tokens(&mut total));
        assert_eq!(total, 3);
    }

    #[tokio::test]
    async fn window_guard_counts_batched_tokens_and_takes_the_latest_prompt_count() {
        let mut chunks = tokens(4);
        chunks[0].prompt_tokens = Some(1);
        chunks[1].prompt_tokens = Some(4);
        chunks[1] = chunks[1].clone().with_n_tokens(3);
        let (out, _, _) = run_guard(chunks, Some(8)).await;
        // 4 prompt + 1 + 3 = 8: the second chunk is the last.
        assert_eq!(out.len(), 2, "{out:?}");
        assert!(out[1].is_final);
        assert_eq!(out[1].prompt_tokens, Some(4));
    }

    /// sycl-llama's chunks, as its engine builds them from llama-server's
    /// per-token timings: the prompt count on the first token, each chunk the
    /// tokens generated since the last one (a reasoning token lands on the
    /// next content chunk). Shaped the old way (every count 0, no prompt) the
    /// stream ran past the window uncut.
    #[tokio::test]
    async fn window_guard_ends_a_sycl_llama_stream_at_the_window() {
        let llama = |counts: [u32; 3], prompt: Option<u32>| {
            let mut chunks = vec![Chunk::progress("t".into())];
            for (i, (text, n)) in ["Hel", "lo wor", "ld"].iter().zip(counts).enumerate() {
                chunks.push(Chunk::token("t", i as i64, *text).with_n_tokens(n));
            }
            chunks[1].prompt_tokens = prompt;
            chunks.push(
                Chunk::final_marker("t", "")
                    .with_finish_reason(FinishReason::Stop)
                    .with_prompt_tokens(4)
                    .with_completion_tokens(6),
            );
            chunks
        };
        // 4 prompt + 1 + 4 = 9 >= 8: "lo wor" is the last chunk.
        let (out, dropped, _) = run_guard(llama([1, 4, 1], Some(4)), Some(8)).await;
        assert_eq!(out.len(), 3, "{out:?}");
        assert_eq!(out[2].text, "lo wor");
        assert!(out[2].is_final);
        assert_eq!(out[2].finish_reason, Some(FinishReason::Length));
        assert_eq!(out[2].prompt_tokens, Some(4));
        assert!(dropped);
        let mut total = 0;
        out.iter().for_each(|c| c.accumulate_tokens(&mut total));
        assert_eq!(total, 5);
        // The old shape is never cut: only the engine's own stop ends it.
        let old = llama([0, 0, 0], None);
        let (out, dropped, _) = run_guard(old.clone(), Some(8)).await;
        assert_eq!(out, old);
        assert!(!dropped);
    }

    #[tokio::test]
    async fn window_guard_without_a_prompt_count_ends_when_the_answer_fills_the_window() {
        let (out, dropped, _) = run_guard(tokens(10), Some(4)).await;
        assert_eq!(out.len(), 4, "{out:?}");
        assert!(out[3].is_final);
        assert_eq!(out[3].finish_reason, Some(FinishReason::Length));
        assert_eq!(out[3].prompt_tokens, None);
        assert!(dropped);
    }

    #[tokio::test]
    async fn window_guard_does_not_cut_a_prompt_that_alone_reaches_the_window() {
        // The engine took and pre-filled a prompt at or past the window we
        // read, so that window is not its real limit: everything passes.
        for prompt in [8, 12] {
            let mut chunks = tokens(5);
            chunks[0].prompt_tokens = Some(prompt);
            chunks.push(Chunk::final_marker("t", "").with_finish_reason(FinishReason::Stop));
            let (out, dropped, _) = run_guard(chunks.clone(), Some(8)).await;
            assert_eq!(out, chunks, "prompt {prompt}");
            assert!(!dropped, "prompt {prompt}");
        }
    }

    #[tokio::test]
    async fn window_guard_leaves_errors_progress_and_engine_finals_alone() {
        // An engine's own final before the window wins as sent.
        let mut chunks = vec![Chunk::progress("t".into())];
        chunks.extend(tokens(2));
        chunks[1].prompt_tokens = Some(2);
        chunks.push(
            Chunk::final_marker("t", "end")
                .with_finish_reason(FinishReason::Stop)
                .with_prompt_tokens(2)
                .with_completion_tokens(3),
        );
        let (out, _, _) = run_guard(chunks.clone(), Some(100)).await;
        assert_eq!(out, chunks);
        // A final that lands on the window is the engine's, unchanged.
        let (out, _, _) = run_guard(chunks.clone(), Some(5)).await;
        assert_eq!(out, chunks);
        // Progress markers never count; an error passes through.
        let chunks = vec![
            Chunk::progress("t".into()),
            Chunk::progress("t".into()),
            Chunk::token("t", 1, "a"),
            Chunk::error("t", "boom"),
        ];
        let (out, _, _) = run_guard(chunks.clone(), Some(2)).await;
        assert_eq!(out, chunks);
    }

    /// Twenty-two parts, the first reporting a 5-token prompt; a window of 8
    /// ends the answer after three tokens.
    async fn window_app(window: Option<u32>, prompt_first: bool) -> (Router, Arc<ScriptLog>) {
        let (app, log, _) = script_app_opts(
            &script(&["alpha ", "bravo "]),
            ScriptOpts {
                prompt_first,
                window,
                ..ScriptOpts::default()
            },
        )
        .await;
        (app, log)
    }

    fn assert_usage(usage: &Value, prompt: u32, completion: u32, ctx: &str) {
        assert_eq!(usage["prompt_tokens"], prompt, "{ctx}");
        assert_eq!(usage["completion_tokens"], completion, "{ctx}");
        assert_eq!(usage["total_tokens"], prompt + completion, "{ctx}");
    }

    #[tokio::test]
    async fn non_streaming_chat_ends_at_the_window_with_length() {
        let (app, log) = window_app(Some(8), true).await;
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["choices"][0]["message"]["content"], "alpha bravo filler ");
        assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
        assert_usage(&v["usage"], 5, 3, &v.to_string());
        crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
        assert_cancelled(&log).await;
    }

    #[tokio::test]
    async fn non_streaming_completions_end_at_the_window_with_length() {
        let (app, log) = window_app(Some(8), true).await;
        let (status, v) = post_completions(
            app,
            serde_json::json!({"model": "mock-model", "prompt": "hi"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["choices"][0]["text"], "alpha bravo filler ");
        assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
        assert_usage(&v["usage"], 5, 3, &v.to_string());
        crate::spec_schema::assert_spec("CreateCompletionResponse", &v);
        assert_cancelled(&log).await;
    }

    #[tokio::test]
    async fn streaming_chat_ends_at_the_window_with_length() {
        for tools in [false, true] {
            let (app, log) = window_app(Some(8), true).await;
            let mut body = serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true, "stream_options": {"include_usage": true}});
            if tools {
                body["tools"] =
                    serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
            }
            let (status, text) = post_text(app, "/v1/chat/completions", &body).await;
            assert_eq!(status, StatusCode::OK);
            assert!(text.ends_with("data: [DONE]\n\n"), "tools={tools}: {text}");
            let events = sse_events(&text);
            for event in &events {
                crate::spec_schema::assert_spec("CreateChatCompletionStreamResponse", event);
            }
            assert_eq!(
                streamed_content(&events),
                "alpha bravo filler ",
                "tools={tools}: {text}"
            );
            let finishes: Vec<&Value> = events
                .iter()
                .map(|e| &e["choices"][0]["finish_reason"])
                .filter(|f| !f.is_null())
                .collect();
            assert_eq!(
                finishes,
                [&serde_json::json!("length")],
                "tools={tools}: {text}"
            );
            assert_usage(&events.last().unwrap()["usage"], 5, 3, &text);
            assert_cancelled(&log).await;
        }
    }

    #[tokio::test]
    async fn streaming_completions_end_at_the_window_with_length() {
        let (app, log) = window_app(Some(8), true).await;
        let (status, text) = post_text(
            app,
            "/v1/completions",
            &serde_json::json!({"model": "mock-model", "prompt": "hi", "stream": true,
                "stream_options": {"include_usage": true}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(text.ends_with("data: [DONE]\n\n"), "{text}");
        let events = sse_events(&text);
        let texts: Vec<&str> = events
            .iter()
            .filter_map(|e| e["choices"][0]["text"].as_str())
            .collect();
        assert_eq!(texts, ["alpha ", "bravo ", "filler "], "{text}");
        let n = events.len();
        assert_eq!(events[n - 2]["choices"][0]["finish_reason"], "length");
        assert_usage(&events[n - 1]["usage"], 5, 3, &text);
        assert_cancelled(&log).await;
    }

    #[tokio::test]
    async fn without_a_window_the_answer_runs_to_the_engines_end() {
        let (app, log) = window_app(None, true).await;
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_usage(&v["usage"], 5, 22, &v.to_string());
        assert_eq!(log.emitted.load(Ordering::SeqCst), 22);
    }

    #[tokio::test]
    async fn without_a_prompt_count_the_answer_ends_when_it_fills_the_window() {
        let (app, log) = window_app(Some(4), false).await;
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
        assert_usage(&v["usage"], 0, 4, &v.to_string());
        assert_cancelled(&log).await;
    }

    #[tokio::test]
    async fn an_engine_that_ends_before_the_window_is_untouched() {
        let defaults = GenerationDefaults {
            context_window: Some(1000),
            ..GenerationDefaults::default()
        };
        let (status, v) = post_chat_big(
            make_app_with_defaults(defaults).await,
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": words(10)}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
        assert_usage(&v["usage"], 10, 10, &v.to_string());
    }

    #[tokio::test]
    async fn the_mock_engine_ends_at_the_window_minus_its_prompt() {
        // The mock reports its prompt's words as `prompt_tokens` on the first
        // chunk: a 10-word prompt in a 15-token window gets 5 answer tokens.
        let defaults = GenerationDefaults {
            context_window: Some(15),
            ..GenerationDefaults::default()
        };
        let app = make_app_with_defaults(defaults).await;
        let (status, v) = post_chat_big(
            app.clone(),
            serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": words(10)}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
        assert_usage(&v["usage"], 10, 5, &v.to_string());
        let (status, v) = post_completions_big(
            app,
            serde_json::json!({"model": "mock-model", "prompt": words(10)}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
        assert_usage(&v["usage"], 10, 5, &v.to_string());
    }

    #[tokio::test]
    async fn a_stop_in_the_chunk_that_fills_the_window_ends_with_stop() {
        let parts = script(&["alpha ", "bravo ", "x STOP y"]);
        for stream in [false, true] {
            let (app, _log, _) = script_app_opts(
                &parts,
                ScriptOpts {
                    window: Some(8),
                    ..ScriptOpts::default()
                },
            )
            .await;
            let mut body = serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stop": "STOP", "stream": stream});
            if stream {
                body["stream_options"] = serde_json::json!({"include_usage": true});
            }
            let (status, text) = post_text(app, "/v1/chat/completions", &body).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            if stream {
                let events = sse_events(&text);
                assert_eq!(streamed_content(&events), "alpha bravo x ", "{text}");
                let n = events.len();
                assert_eq!(
                    events[n - 2]["choices"][0]["finish_reason"],
                    "stop",
                    "{text}"
                );
                assert_usage(&events[n - 1]["usage"], 5, 3, &text);
            } else {
                let v: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(v["choices"][0]["message"]["content"], "alpha bravo x ");
                assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
                assert_usage(&v["usage"], 5, 3, &text);
            }
        }
    }

    // --- The streaming stateful ov-genai engine's chunk shape --------------

    /// One step of a [`StatefulShapeEngine`] script.
    #[derive(Clone)]
    enum ShapeStep {
        /// A zero-token progress chunk (the generation had nothing new).
        Progress,
        /// A delta and the tokens it stands for (held writes' included).
        Delta(&'static str, u32),
    }

    /// Replays the chunks the streaming stateful ov-genai engine sends: deltas
    /// with their token counts (the first one with the prompt count),
    /// progress chunks while nothing is new, then a final with the rest of
    /// the answer, the carried tokens, `completion_tokens`, the prompt count
    /// and the finish reason.
    struct StatefulShapeEngine {
        steps: Vec<ShapeStep>,
        rest: &'static str,
        completion_tokens: u32,
        prompt_tokens: u32,
        pending: Option<(cascadia_types::TaskId, usize, bool)>,
    }

    impl cascadia_engine::Engine for StatefulShapeEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> cascadia_engine::EngineResult<()> {
            self.pending = Some((task.task_id, 0, false));
            Ok(())
        }
        fn cancel(&mut self, task_id: &cascadia_types::TaskId) {
            if self.pending.as_ref().is_some_and(|(id, ..)| id == task_id) {
                self.pending = None;
            }
        }
        fn step(&mut self) -> cascadia_engine::EngineResult<Vec<(cascadia_types::TaskId, Chunk)>> {
            let Some((id, i, mut reported)) = self.pending.take() else {
                return Ok(Vec::new());
            };
            let chunk = match self.steps.get(i).cloned() {
                Some(ShapeStep::Progress) => Chunk::progress(id.clone()),
                Some(ShapeStep::Delta(text, n)) => Chunk::token(&id, 0, text)
                    .with_n_tokens(n)
                    .with_first_prompt_tokens(&mut reported, self.prompt_tokens),
                None => {
                    return Ok(vec![(
                        id.clone(),
                        Chunk::final_marker(&id, self.rest)
                            .with_n_tokens(0)
                            .with_completion_tokens(self.completion_tokens)
                            .with_finish_reason(cascadia_types::FinishReason::Stop)
                            .with_prompt_tokens(self.prompt_tokens),
                    )]);
                }
            };
            self.pending = Some((id.clone(), i + 1, reported));
            Ok(vec![(id, chunk)])
        }
    }

    struct ShapeBuilder(Option<StatefulShapeEngine>);

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for ShapeBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> cascadia_engine::EngineResult<()> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> cascadia_engine::EngineResult<cascadia_engine::LoadStream> {
            Ok(Box::pin(stream::empty()))
        }
        fn build(
            mut self: Box<Self>,
        ) -> cascadia_engine::EngineResult<Box<dyn cascadia_engine::Engine>> {
            Ok(Box::new(self.0.take().unwrap()))
        }
    }

    /// Router over a [`StatefulShapeEngine`] replaying `steps`.
    async fn shape_app(
        steps: Vec<ShapeStep>,
        rest: &'static str,
        completion_tokens: u32,
        window: Option<u32>,
    ) -> Router {
        let runner = Runner::new(Box::new(ShapeBuilder(Some(StatefulShapeEngine {
            steps,
            rest,
            completion_tokens,
            prompt_tokens: 5,
            pending: None,
        }))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
                bos_token: None,
                eos_token: None,
            },
            generation_defaults: GenerationDefaults {
                context_window: window,
                ..GenerationDefaults::default()
            },
            ..Config::default()
        };
        make_router_with_config(Arc::new(runner), "mock-model", cfg)
    }

    /// The answer's deltas, with or without progress chunks between them.
    fn shape_steps(progress: bool) -> Vec<ShapeStep> {
        let deltas = [
            ShapeStep::Delta("Hello", 3),
            ShapeStep::Delta(" wor", 1),
            ShapeStep::Delta("ld", 2),
        ];
        let mut steps = Vec::new();
        for d in deltas {
            if progress {
                steps.extend([ShapeStep::Progress, ShapeStep::Progress]);
            }
            steps.push(d);
        }
        if progress {
            steps.push(ShapeStep::Progress);
        }
        steps
    }

    /// Progress chunks are never a client frame, and change nothing a client
    /// gets: the streamed frames and the non-streamed content and usage are
    /// those of the same answer without them. The final's rest and its
    /// `completion_tokens` (which replaces the deltas' sum) are honoured.
    #[tokio::test]
    async fn stateful_progress_never_reaches_the_client() {
        let chat = serde_json::json!({"model": "mock-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true, "stream_options": {"include_usage": true}});
        let mut bodies = Vec::new();
        for progress in [false, true] {
            let app = shape_app(shape_steps(progress), "!", 7, None).await;
            let (status, text) = post_text(app, "/v1/chat/completions", &chat).await;
            assert_eq!(status, StatusCode::OK);
            let events = sse_events(&text);
            for event in &events {
                crate::spec_schema::assert_spec("CreateChatCompletionStreamResponse", event);
                let choice = &event["choices"][0];
                assert!(
                    !(choice["delta"]["content"] == "" && choice["finish_reason"].is_null()),
                    "progress={progress}: an empty interior frame: {text}"
                );
            }
            assert_eq!(streamed_content(&events), "Hello world!", "{text}");
            assert_usage(&events.last().unwrap()["usage"], 5, 7, &text);
            bodies.push(normalize_sse(&text));

            let app = shape_app(shape_steps(progress), "!", 7, None).await;
            let (status, v) = post_chat(
                app,
                serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{v}");
            assert_eq!(v["choices"][0]["message"]["content"], "Hello world!", "{v}");
            assert_eq!(v["choices"][0]["finish_reason"], "stop", "{v}");
            assert_usage(&v["usage"], 5, 7, &v.to_string());
        }
        assert_eq!(bodies[0], bodies[1], "progress changed the stream");
    }

    /// At the window the API ends a stream on the deltas' running sum, before
    /// the engine's final: the answer is what went out, with `length`. A rest
    /// the final would have carried (here a held U+FFFD whose token was
    /// already counted) is not sent.
    #[tokio::test]
    async fn stateful_stream_at_the_window_ends_with_length() {
        let steps = vec![
            ShapeStep::Delta("a b", 2),
            ShapeStep::Progress,
            ShapeStep::Delta(" c d", 2),
        ];
        for stream in [false, true] {
            // Prompt 5 + 4 answer tokens fill a window of 9.
            let app = shape_app(steps.clone(), "\u{FFFD}", 4, Some(9)).await;
            let mut body = serde_json::json!({"model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}], "stream": stream});
            if stream {
                body["stream_options"] = serde_json::json!({"include_usage": true});
            }
            let (status, text) = post_text(app, "/v1/chat/completions", &body).await;
            assert_eq!(status, StatusCode::OK, "{text}");
            if stream {
                let events = sse_events(&text);
                assert_eq!(streamed_content(&events), "a b c d", "{text}");
                let finishes: Vec<&Value> = events
                    .iter()
                    .map(|e| &e["choices"][0]["finish_reason"])
                    .filter(|f| !f.is_null())
                    .collect();
                assert_eq!(finishes, [&serde_json::json!("length")], "{text}");
                assert_usage(&events.last().unwrap()["usage"], 5, 4, &text);
            } else {
                let v: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(v["choices"][0]["message"]["content"], "a b c d", "{v}");
                assert_eq!(v["choices"][0]["finish_reason"], "length", "{v}");
                assert_usage(&v["usage"], 5, 4, &v.to_string());
            }
        }
    }

    // --- A length cut inside a tool call ------------------------------------

    /// A complete call, then a second one the window (5 prompt + 2) cuts in
    /// the middle.
    const CUT_CALLS: [&str; 3] = [
        r#"<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>"#,
        r#"<tool_call>{"name":"get_time","#,
        r#""arguments":{}}</tool_call>"#,
    ];

    #[tokio::test]
    async fn a_length_cut_inside_a_second_tool_call_ends_with_length() {
        for legacy in [false, true] {
            for stream in [false, true] {
                let ctx = format!("legacy={legacy} stream={stream}");
                let (app, _log, _) = script_app_opts(
                    &script(&CUT_CALLS),
                    ScriptOpts {
                        window: Some(7),
                        ..ScriptOpts::default()
                    },
                )
                .await;
                let mut body = serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": "hi"}], "stream": stream});
                if legacy {
                    body["functions"] =
                        serde_json::json!([{"name": "get_weather"}, {"name": "get_time"}]);
                } else {
                    body["tools"] = serde_json::json!([
                        {"type": "function", "function": {"name": "get_weather"}},
                        {"type": "function", "function": {"name": "get_time"}}]);
                }
                let (status, text) = post_text(app, "/v1/chat/completions", &body).await;
                assert_eq!(status, StatusCode::OK, "{ctx}: {text}");
                let (finish, calls) = if stream {
                    let events = sse_events(&text);
                    for event in &events {
                        crate::spec_schema::assert_spec(
                            "CreateChatCompletionStreamResponse",
                            event,
                        );
                    }
                    let finishes: Vec<Value> = events
                        .iter()
                        .map(|e| e["choices"][0]["finish_reason"].clone())
                        .filter(|f| !f.is_null())
                        .collect();
                    assert_eq!(finishes.len(), 1, "{ctx}: {text}");
                    let key = if legacy {
                        "function_call"
                    } else {
                        "tool_calls"
                    };
                    let deltas: Vec<Value> = events
                        .iter()
                        .filter_map(|e| e["choices"][0]["delta"].get(key).cloned())
                        .collect();
                    assert_eq!(deltas.len(), 1, "{ctx}: {text}");
                    (finishes[0].clone(), deltas[0].clone())
                } else {
                    let v: Value = serde_json::from_str(&text).unwrap();
                    crate::spec_schema::assert_spec("CreateChatCompletionResponse", &v);
                    let message = &v["choices"][0]["message"];
                    let key = if legacy {
                        "function_call"
                    } else {
                        "tool_calls"
                    };
                    (
                        v["choices"][0]["finish_reason"].clone(),
                        message[key].clone(),
                    )
                };
                assert_eq!(finish, "length", "{ctx}: {text}");
                if legacy {
                    assert_eq!(calls["name"], "get_weather", "{ctx}: {text}");
                } else {
                    let calls = calls.as_array().expect("tool_calls array");
                    assert_eq!(calls.len(), 1, "{ctx}: {text}");
                    assert_eq!(calls[0]["function"]["name"], "get_weather", "{ctx}");
                }
                assert!(
                    !text.contains("<tool_call>"),
                    "{ctx}: marker leaked: {text}"
                );
            }
        }
    }

    #[tokio::test]
    async fn complete_tool_calls_that_end_with_stop_still_report_tool_calls() {
        let two = format!(
            "{WEATHER_CALL}<tool_call>{{\"name\":\"get_time\",\"arguments\":{{}}}}</tool_call>"
        );
        for stream in [false, true] {
            let (status, text) = post_text(
                make_tool_app().await,
                "/v1/chat/completions",
                &serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": two}], "stream": stream,
                    "tools": [{"type": "function", "function": {"name": "get_weather"}},
                              {"type": "function", "function": {"name": "get_time"}}]}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{text}");
            if stream {
                assert!(text.contains(r#""finish_reason":"tool_calls""#), "{text}");
            } else {
                let v: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
                assert_eq!(
                    v["choices"][0]["message"]["tool_calls"]
                        .as_array()
                        .map(Vec::len),
                    Some(2),
                    "{v}"
                );
            }
        }
    }

    // --- What an early end books in the runner's metrics --------------------

    /// Duration samples booked for `model` with `outcome`, waited for: the
    /// streamed paths book when their forwarder task ends.
    async fn outcome_samples(model: &str, outcome: &str, want: u64) -> u64 {
        let get = || {
            cascadia_metrics::GENERATION_DURATION_SECONDS
                .with_label_values(&[model, outcome])
                .get_sample_count()
        };
        for _ in 0..100 {
            if get() >= want {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        get()
    }

    /// A window cut and a stop match end the answer: they book `length` or
    /// `stop`, never a client cancel, on every path.
    #[tokio::test]
    async fn an_early_end_books_its_reason_not_a_cancel() {
        let chat = "/v1/chat/completions";
        let cmpl = "/v1/completions";
        // (metrics label, endpoint, stream, tools, window, booked outcome)
        let cases = [
            (
                "api-early-window-chat",
                chat,
                false,
                false,
                Some(8),
                "length",
            ),
            ("api-early-window-sse", chat, true, false, Some(8), "length"),
            (
                "api-early-window-tools",
                chat,
                true,
                true,
                Some(8),
                "length",
            ),
            ("api-early-stop-chat", chat, false, false, None, "stop"),
            ("api-early-stop-cmpl", cmpl, false, false, None, "stop"),
            ("api-early-stop-sse", chat, true, false, None, "stop"),
            ("api-early-stop-tools", chat, true, true, None, "stop"),
            ("api-early-stop-cmpl-sse", cmpl, true, false, None, "stop"),
        ];
        for (model, uri, stream, tools, window, outcome) in cases {
            let (app, log, _) = script_app_opts(
                &script(&["alpha ", "bravo STOP ", "charlie "]),
                ScriptOpts {
                    window,
                    metrics_model: model,
                    ..ScriptOpts::default()
                },
            )
            .await;
            let mut body = if uri == cmpl {
                serde_json::json!({"model": "mock-model", "prompt": "hi"})
            } else {
                serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": "hi"}]})
            };
            body["stream"] = serde_json::json!(stream);
            if window.is_none() {
                body["stop"] = serde_json::json!("STOP");
            }
            if tools {
                body["tools"] =
                    serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
            }
            let (status, text) = post_text(app, uri, &body).await;
            assert_eq!(status, StatusCode::OK, "{model}: {text}");
            assert_cancelled(&log).await;
            assert_eq!(
                outcome_samples(model, outcome, 1).await,
                1,
                "{model}: {text}"
            );
            assert_eq!(outcome_samples(model, "cancelled", 0).await, 0, "{model}");
            assert_eq!(
                cascadia_metrics::TASKS_CANCELLED_TOTAL
                    .with_label_values(&[model])
                    .get(),
                0,
                "{model}"
            );
        }
    }

    /// A client that goes away mid-stream is still a cancel.
    #[tokio::test]
    async fn a_client_disconnect_still_books_a_cancel() {
        const MODEL: &str = "api-early-disconnect";
        let (app, log, _gate) = script_app_opts(
            &script(&["alpha "]),
            ScriptOpts {
                gated: true,
                metrics_model: MODEL,
                ..ScriptOpts::default()
            },
        )
        .await;
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({"model": "mock-model", "stream": true,
                            "messages": [{"role": "user", "content": "hi"}]})
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        // The first part arrives; the rest waits behind the closed gate.
        let first = body.next().await.unwrap().unwrap();
        assert!(
            String::from_utf8_lossy(&first).contains("alpha"),
            "{first:?}"
        );
        drop(body);
        assert_cancelled(&log).await;
        assert_eq!(outcome_samples(MODEL, "cancelled", 1).await, 1);
        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            1
        );
    }

    // --- A client disconnect ends a running one-shot step ------------------

    /// One poll slice of the one-shot [`ScriptEngine`].
    const SLICE: Duration = Duration::from_millis(25);

    /// Serves `app` on a local port, as the node does.
    async fn serve_local(app: Router) -> std::net::SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        addr
    }

    /// Opens a raw TCP connection and sends `payload` as a POST to `uri`.
    async fn raw_post(
        addr: std::net::SocketAddr,
        uri: &str,
        payload: &serde_json::Value,
    ) -> tokio::net::TcpStream {
        use tokio::io::AsyncWriteExt;
        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        let body = payload.to_string();
        let head = format!(
            "POST {uri} HTTP/1.1\r\nhost: localhost\r\ncontent-type: application/json\r\n\
             connection: close\r\ncontent-length: {}\r\n\r\n",
            body.len()
        );
        sock.write_all(head.as_bytes()).await.unwrap();
        sock.write_all(body.as_bytes()).await.unwrap();
        sock
    }

    /// Waits up to `limit` for `log` to hold `n` entries; returns the `n`th.
    async fn wait_for<T: Clone>(
        log: &std::sync::Mutex<Vec<T>>,
        n: usize,
        limit: Duration,
    ) -> Option<T> {
        let until = std::time::Instant::now() + limit;
        loop {
            if let Some(v) = log.lock().unwrap().get(n - 1) {
                return Some(v.clone());
            }
            if std::time::Instant::now() >= until {
                return None;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }

    /// A client that closes its socket while a one-shot step runs ends that
    /// step within a few slices (not the whole generation), books exactly one
    /// cancel, and the next request's step starts right after.
    async fn disconnect_ends_the_running_step(uri: &str, stream: bool, model: &'static str) {
        let (app, log, _) = script_app_opts(
            &[],
            ScriptOpts {
                final_text: "done",
                step_delay: SLICE,
                inflight: true,
                metrics_model: model,
                ..ScriptOpts::default()
            },
        )
        .await;
        let addr = serve_local(app).await;
        let payload = |max_tokens: u32| {
            let mut v = if uri == "/v1/completions" {
                serde_json::json!({"model": "mock-model", "prompt": "hi"})
            } else {
                serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": "hi"}]})
            };
            v["stream"] = serde_json::json!(stream);
            v["max_tokens"] = serde_json::json!(max_tokens);
            v
        };
        // 400 slices: 10 s, if nothing ends the step.
        let sock = raw_post(addr, uri, &payload(400)).await;
        wait_for(&log.step_starts, 1, Duration::from_secs(5))
            .await
            .unwrap_or_else(|| panic!("{model}: the step never started"));
        tokio::time::sleep(SLICE * 2).await;
        let closed = std::time::Instant::now();
        drop(sock);
        let (ended, cancelled) = wait_for(&log.step_ends, 1, Duration::from_secs(15))
            .await
            .unwrap_or_else(|| panic!("{model}: the step never ended"));
        let took = ended.saturating_duration_since(closed);
        assert!(cancelled, "{model}: the step ran to its end ({took:?})");
        assert!(
            took < SLICE * 6,
            "{model}: the step ended {took:?} after the disconnect"
        );
        // Exactly one cancel, from the engine's `Cancelled` final or the drop.
        assert_eq!(outcome_samples(model, "cancelled", 1).await, 1, "{model}");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[model])
                .get(),
            1,
            "{model}"
        );
        // The next request is served at once.
        let sent = std::time::Instant::now();
        let mut next = raw_post(addr, uri, &payload(2)).await;
        let mut reply = Vec::new();
        tokio::time::timeout(
            Duration::from_secs(10),
            tokio::io::AsyncReadExt::read_to_end(&mut next, &mut reply),
        )
        .await
        .unwrap_or_else(|_| panic!("{model}: no reply to the next request"))
        .unwrap();
        let started = wait_for(&log.step_starts, 2, Duration::from_secs(1))
            .await
            .unwrap_or_else(|| panic!("{model}: the next step never started"));
        let wait = started.saturating_duration_since(sent);
        assert!(
            wait < SLICE * 6,
            "{model}: the next step started {wait:?} after its request"
        );
        let reply = String::from_utf8_lossy(&reply);
        assert!(reply.starts_with("HTTP/1.1 200"), "{model}: {reply}");
        assert!(reply.contains("done"), "{model}: {reply}");
        assert_eq!(
            log.step_ends.lock().unwrap().get(1).map(|e| e.1),
            Some(false),
            "{model}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn disconnect_ends_the_running_step_streamed_chat() {
        disconnect_ends_the_running_step("/v1/chat/completions", true, "api-inflight-sse-chat")
            .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn disconnect_ends_the_running_step_streamed_completions() {
        disconnect_ends_the_running_step("/v1/completions", true, "api-inflight-sse-cmpl").await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn disconnect_ends_the_running_step_non_streamed_chat() {
        disconnect_ends_the_running_step("/v1/chat/completions", false, "api-inflight-chat").await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn disconnect_ends_the_running_step_non_streamed_completions() {
        disconnect_ends_the_running_step("/v1/completions", false, "api-inflight-cmpl").await;
    }

    /// A non-streamed client that shuts only its write half after the request
    /// (`shutdown(SHUT_WR)`, as raw sockets and `nc -N` do) and keeps reading
    /// counts as a disconnect: the server sees the read side end mid-request,
    /// so the running step is interrupted and exactly one cancel is booked.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_non_streamed_client_that_half_closes_is_cancelled() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        const MODEL: &str = "api-inflight-half-close";
        let (app, log, _) = script_app_opts(
            &[],
            ScriptOpts {
                final_text: "done",
                step_delay: SLICE,
                inflight: true,
                metrics_model: MODEL,
                ..ScriptOpts::default()
            },
        )
        .await;
        let addr = serve_local(app).await;
        // 400 slices: 10 s, if nothing ends the step.
        let payload = serde_json::json!({"model": "mock-model", "stream": false,
            "max_tokens": 400, "messages": [{"role": "user", "content": "hi"}]});
        let mut sock = raw_post(addr, "/v1/chat/completions", &payload).await;
        wait_for(&log.step_starts, 1, Duration::from_secs(5))
            .await
            .expect("the step never started");
        tokio::time::sleep(SLICE * 2).await;
        let closed = std::time::Instant::now();
        // Shut the write half only; the read half stays open.
        sock.shutdown().await.unwrap();
        let (ended, cancelled) = wait_for(&log.step_ends, 1, Duration::from_secs(15))
            .await
            .expect("the step never ended");
        let took = ended.saturating_duration_since(closed);
        assert!(cancelled, "the step ran to its end ({took:?})");
        assert!(
            took < SLICE * 6,
            "the step ended {took:?} after the half-close"
        );
        assert_eq!(outcome_samples(MODEL, "cancelled", 1).await, 1);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            1
        );
        // The server ends the connection without an answer: the still-open
        // read half sees end-of-file, not a 200.
        let mut reply = Vec::new();
        tokio::time::timeout(Duration::from_secs(5), sock.read_to_end(&mut reply))
            .await
            .expect("the server kept the half-closed connection open")
            .unwrap();
        let reply = String::from_utf8_lossy(&reply);
        assert!(!reply.contains("HTTP/1.1 200"), "{reply}");
    }

    /// A request queued behind a running one-shot step starts as soon as the
    /// running request's client goes away, not when its step would end.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_request_queued_behind_a_disconnected_step_starts_at_once() {
        for stream in [false, true] {
            let (app, log, _) = script_app_opts(
                &[],
                ScriptOpts {
                    final_text: "done",
                    step_delay: SLICE,
                    inflight: true,
                    ..ScriptOpts::default()
                },
            )
            .await;
            let addr = serve_local(app).await;
            let payload = |max_tokens: u32| {
                serde_json::json!({"model": "mock-model", "stream": stream,
                    "max_tokens": max_tokens,
                    "messages": [{"role": "user", "content": "hi"}]})
            };
            let first = raw_post(addr, "/v1/chat/completions", &payload(400)).await;
            wait_for(&log.step_starts, 1, Duration::from_secs(5))
                .await
                .unwrap_or_else(|| panic!("stream={stream}: the first step never started"));
            let mut second = raw_post(addr, "/v1/chat/completions", &payload(2)).await;
            // Request 2 is queued behind the running step.
            tokio::time::sleep(SLICE * 4).await;
            assert_eq!(log.step_starts.lock().unwrap().len(), 1, "stream={stream}");
            let closed = std::time::Instant::now();
            drop(first);
            let started = wait_for(&log.step_starts, 2, Duration::from_secs(15))
                .await
                .unwrap_or_else(|| panic!("stream={stream}: the second step never started"));
            let wait = started.saturating_duration_since(closed);
            assert!(
                wait < SLICE * 6,
                "stream={stream}: the queued step started {wait:?} after the disconnect"
            );
            let mut reply = Vec::new();
            tokio::time::timeout(
                Duration::from_secs(10),
                tokio::io::AsyncReadExt::read_to_end(&mut second, &mut reply),
            )
            .await
            .unwrap_or_else(|_| panic!("stream={stream}: no reply to the queued request"))
            .unwrap();
            let reply = String::from_utf8_lossy(&reply);
            assert!(
                reply.starts_with("HTTP/1.1 200"),
                "stream={stream}: {reply}"
            );
            assert!(reply.contains("done"), "stream={stream}: {reply}");
        }
    }

    /// A receiver dropped while its forwarder still runs its tail, after it
    /// already took the engine's final (here: blocked sending the final into
    /// a full channel), interrupts nothing: the stream had ended, so the
    /// finished id is not parked in the engine's early-cancel set.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_drop_while_the_forwarder_holds_the_final_interrupts_nothing() {
        let log = Arc::new(ScriptLog::default());
        let handle = Arc::new(cascadia_engine::InflightCancel::new());
        let runner = Arc::new(Runner::new(Box::new(ScriptBuilder(Some(ScriptEngine {
            parts: vec!["a ".into()],
            final_text: "done".into(),
            prompt_first: true,
            step_delay: SLICE,
            end: ScriptEnd::Final,
            gate: None,
            log: log.clone(),
            pending: None,
            inflight: Some(handle.clone()),
            slices: 0,
            admission: false,
            refuse_prompt: None,
        })))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("api-inflight-tail", "CPU"),
            )
            .await
            .unwrap();
        let task = GenerationTask::new("t-tail", "hi").with_max_tokens(1);
        let id = task.task_id.clone();
        let stream = runner.generate_async(task).await.unwrap();
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        let chunks = spawn_engine_forwarder(
            id.clone(),
            runner.clone(),
            StreamWithPermit::with_slot(
                guard_window(stream, None),
                permit,
                InFlightGuard::new(log.stats.clone()),
            ),
        );
        for _ in 0..1000 {
            if !log.step_ends.lock().unwrap().is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert!(
            !log.step_ends.lock().unwrap().is_empty(),
            "the step never ran"
        );
        // The part fills the one-slot channel; the forwarder then takes the
        // final and blocks sending it.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(
            !chunks.forwarder.is_finished(),
            "the forwarder should be blocked sending the final"
        );
        drop(chunks);
        assert!(
            !handle.begin(&id),
            "the finished task's id was parked in the early-cancel set"
        );
        handle.end();
    }

    /// A stop match closes the channel with a reason and returns at once,
    /// while the forwarder is still blocked in the engine's next step: the
    /// non-streaming answer doesn't wait one step for it. The forwarder then
    /// finishes the stream with that reason (a stop, not a cancel).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stop_close_returns_while_the_forwarder_is_in_a_step() {
        const STEP: Duration = Duration::from_millis(300);
        let log = Arc::new(ScriptLog::default());
        let runner = Arc::new(Runner::new(Box::new(ScriptBuilder(Some(ScriptEngine {
            parts: vec!["a ".into(), "b ".into(), "c ".into()],
            final_text: String::new(),
            prompt_first: true,
            step_delay: STEP,
            end: ScriptEnd::Final,
            gate: None,
            log: log.clone(),
            pending: None,
            inflight: None,
            slices: 0,
            admission: false,
            refuse_prompt: None,
        })))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("api-stop-close", "CPU"),
            )
            .await
            .unwrap();
        let task = GenerationTask::new("t-stop-close", "hi").with_max_tokens(8);
        let id = task.task_id.clone();
        let stream = runner.generate_async(task).await.unwrap();
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        let mut chunks = spawn_engine_forwarder(
            id.clone(),
            runner.clone(),
            StreamWithPermit::with_slot(
                guard_window(stream, None),
                permit,
                InFlightGuard::new(log.stats.clone()),
            ),
        );
        let first = chunks.recv().await.expect("the first part");
        assert_eq!(first.text, "a ");
        // The forwarder is now inside the second step.
        tokio::time::sleep(STEP / 4).await;
        let started = std::time::Instant::now();
        chunks.close(Some(cascadia_types::FinishReason::Stop)).await;
        let took = started.elapsed();
        assert!(
            took < STEP / 4,
            "close waited {took:?} for the forwarder's step"
        );
    }

    /// A receiver dropped once its forwarder has ended (the final chunk still
    /// unread in the channel) interrupts nothing: the finished task's id is
    /// not parked in the engine's early-cancel set.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_drop_after_the_forwarder_ended_interrupts_nothing() {
        let log = Arc::new(ScriptLog::default());
        let handle = Arc::new(cascadia_engine::InflightCancel::new());
        let runner = Arc::new(Runner::new(Box::new(ScriptBuilder(Some(ScriptEngine {
            parts: Vec::new(),
            final_text: "done".into(),
            prompt_first: true,
            step_delay: SLICE,
            end: ScriptEnd::Final,
            gate: None,
            log: log.clone(),
            pending: None,
            inflight: Some(handle.clone()),
            slices: 0,
            admission: false,
            refuse_prompt: None,
        })))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("api-inflight-ended", "CPU"),
            )
            .await
            .unwrap();
        let task = GenerationTask::new("t-ended", "hi").with_max_tokens(1);
        let id = task.task_id.clone();
        let stream = runner.generate_async(task).await.unwrap();
        let permit = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        let chunks = spawn_engine_forwarder(
            id.clone(),
            runner.clone(),
            StreamWithPermit::with_slot(
                guard_window(stream, None),
                permit,
                InFlightGuard::new(log.stats.clone()),
            ),
        );
        for _ in 0..1000 {
            if chunks.forwarder.is_finished() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert!(chunks.forwarder.is_finished(), "the forwarder never ended");
        drop(chunks);
        assert!(
            !handle.begin(&id),
            "the finished task's id was parked in the early-cancel set"
        );
        handle.end();
    }

    // --- A request queued behind a one-shot generation --------------------

    /// A streamed request that arrives while a one-shot generation holds the
    /// engine (about 2 s here) gets its 200 and SSE headers at once, keep-alive
    /// comments while it waits, and its content once that generation is done.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn queued_stream_gets_headers_while_a_stateful_generation_runs() {
        const STEP: Duration = Duration::from_millis(100);
        let (app, log, _) = script_app_opts(
            &["queued "],
            ScriptOpts {
                step_delay: STEP,
                inflight: true,
                admission: true,
                keepalive: Duration::from_millis(200),
                ..ScriptOpts::default()
            },
        )
        .await;
        // A: non-streamed, 20 slices of 100 ms.
        let a_app = app.clone();
        let a = tokio::spawn(async move {
            let payload =
                serde_json::json!({"model": "mock-model", "prompt": "a", "max_tokens": 20});
            post_text(a_app, "/v1/completions", &payload).await
        });
        wait_for(&log.step_starts, 1, Duration::from_secs(5))
            .await
            .expect("A's step never started");

        let request = Request::builder()
            .method("POST")
            .uri("/v1/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({"model": "mock-model", "prompt": "b",
                    "max_tokens": 1, "stream": true})
                .to_string(),
            ))
            .unwrap();
        let resp = tokio::time::timeout(Duration::from_secs(1), app.oneshot(request))
            .await
            .expect("the queued request's headers must come within 1 s")
            .unwrap();
        assert!(
            log.step_ends.lock().unwrap().is_empty(),
            "the headers must come while A still runs"
        );
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()[header::CONTENT_TYPE],
            "text/event-stream",
            "{:?}",
            resp.headers()
        );

        let mut body = resp.into_body().into_data_stream();
        let mut frames = Vec::new();
        while let Some(frame) = tokio::time::timeout(Duration::from_secs(10), body.next())
            .await
            .expect("the queued stream must end, not hang")
        {
            let text = String::from_utf8(frame.unwrap().to_vec()).unwrap();
            if !text.is_empty() {
                frames.push((std::time::Instant::now(), text));
            }
        }
        let a_end = log.step_ends.lock().unwrap()[0].0;
        assert!(
            frames
                .iter()
                .any(|(t, f)| f == ": keep-alive\n\n" && *t < a_end),
            "no keep-alive while the request was queued: {frames:?}"
        );
        let content = frames
            .iter()
            .find(|(_, f)| f.contains("\"queued \""))
            .unwrap_or_else(|| panic!("no content: {frames:?}"))
            .0;
        assert!(
            content > a_end,
            "content came before A was done: {frames:?}"
        );
        assert!(
            frames.iter().any(|(_, f)| f == "data: [DONE]\n\n"),
            "{frames:?}"
        );

        let (status, a_body) = a.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{a_body}");
    }

    /// An engine without an admission keeps refusing an over-window prompt
    /// before any response starts, even while another request holds the
    /// engine: a 413, booked as a `prompt_over_window` rejection.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn over_window_prompt_while_another_steps_is_still_413() {
        let (app, log, _) = script_app_opts(
            &["a "],
            ScriptOpts {
                step_delay: Duration::from_millis(100),
                inflight: true,
                refuse_prompt: Some("TOO-LONG"),
                ..ScriptOpts::default()
            },
        )
        .await;
        let a_app = app.clone();
        let a = tokio::spawn(async move {
            let payload =
                serde_json::json!({"model": "mock-model", "prompt": "a", "max_tokens": 10});
            post_text(a_app, "/v1/completions", &payload).await
        });
        wait_for(&log.step_starts, 1, Duration::from_secs(5))
            .await
            .expect("A's step never started");

        let before = cascadia_metrics::API_REJECTED_TOTAL
            .with_label_values(&["prompt_over_window"])
            .get();
        let (status, body) = post_text(
            app.clone(),
            "/v1/completions",
            &serde_json::json!({"model": "mock-model", "prompt": "TOO-LONG",
                "max_tokens": 4, "stream": true}),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        let after = cascadia_metrics::API_REJECTED_TOTAL
            .with_label_values(&["prompt_over_window"])
            .get();
        assert!(
            after > before,
            "not booked as a rejection ({before} -> {after})"
        );

        let (status, a_body) = a.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{a_body}");
    }

    /// A prompt over the engine's limit that queues behind a running
    /// generation passes the queue's admission check, so its response has
    /// started before the engine refuses it. The refusal then reaches the
    /// client as the engine's `prompt too long` error: a streamed request gets
    /// its 200, one SSE error event and `[DONE]`; a non-streamed one gets a
    /// 503 with that error. The refused prompt never takes an engine step.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn over_limit_prompt_queued_behind_a_generation_gets_the_prompt_too_long_answer() {
        const REASON: &str = "prompt too long: prompt does not fit the window";
        for (uri, id_prefix) in [
            ("/v1/chat/completions", "chatcmpl-"),
            ("/v1/completions", "cmpl-"),
        ] {
            for stream in [true, false] {
                let case = format!("{uri} stream={stream}");
                let (app, log, _) = script_app_opts(
                    &["a "],
                    ScriptOpts {
                        step_delay: Duration::from_millis(100),
                        inflight: true,
                        admission: true,
                        refuse_prompt: Some("TOO-LONG"),
                        ..ScriptOpts::default()
                    },
                )
                .await;
                // A holds the engine: 10 slices of 100 ms.
                let a_app = app.clone();
                let a = tokio::spawn(async move {
                    let payload = serde_json::json!({"model": "mock-model", "prompt": "a",
                        "max_tokens": 10});
                    post_text(a_app, "/v1/completions", &payload).await
                });
                wait_for(&log.step_starts, 1, Duration::from_secs(5))
                    .await
                    .unwrap_or_else(|| panic!("{case}: A's step never started"));

                let mut payload = if uri == "/v1/completions" {
                    serde_json::json!({"model": "mock-model", "prompt": "TOO-LONG"})
                } else {
                    serde_json::json!({"model": "mock-model",
                        "messages": [{"role": "user", "content": "TOO-LONG"}]})
                };
                payload["max_tokens"] = serde_json::json!(4);
                payload["stream"] = serde_json::json!(stream);
                let request = Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap();
                let resp = tokio::time::timeout(Duration::from_secs(10), app.oneshot(request))
                    .await
                    .unwrap_or_else(|_| panic!("{case}: no response"))
                    .unwrap();
                let status = resp.status();
                if stream {
                    // The headers go out while A still runs: the prompt was
                    // queued, not refused at submit.
                    assert!(
                        log.step_ends.lock().unwrap().is_empty(),
                        "{case}: the headers must come while A still runs"
                    );
                    assert_eq!(status, StatusCode::OK, "{case}");
                    assert_eq!(
                        resp.headers()[header::CONTENT_TYPE],
                        "text/event-stream",
                        "{case}"
                    );
                }
                let body = tokio::time::timeout(
                    Duration::from_secs(10),
                    to_bytes(resp.into_body(), 1 << 20),
                )
                .await
                .unwrap_or_else(|_| panic!("{case}: the body must end, not hang"))
                .unwrap();
                let body = String::from_utf8_lossy(&body).into_owned();
                if stream {
                    let frames: Vec<&str> = body
                        .split_inclusive("\n\n")
                        .filter(|f| *f != SSE_KEEPALIVE_COMMENT)
                        .collect();
                    assert_eq!(frames.len(), 2, "{case}: {body}");
                    assert_eq!(frames[1], "data: [DONE]\n\n", "{case}: {body}");
                    let event: Value = serde_json::from_str(
                        frames[0]
                            .strip_prefix("data: ")
                            .and_then(|f| f.strip_suffix("\n\n"))
                            .unwrap_or_else(|| panic!("{case}: not a data frame: {body}")),
                    )
                    .unwrap();
                    let id = event["id"].as_str().unwrap_or_default();
                    assert!(id.starts_with(id_prefix), "{case}: {event}");
                    assert_eq!(
                        event,
                        serde_json::json!({"id": id, "object": "error",
                            "error": {"message": REASON, "type": "engine_error"}}),
                        "{case}"
                    );
                } else {
                    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{case}: {body}");
                    let v: Value = serde_json::from_str(&body).unwrap();
                    assert_eq!(v, serde_json::json!({"error": REASON}), "{case}");
                }

                let (status, a_body) = a.await.unwrap();
                assert_eq!(status, StatusCode::OK, "{case}: {a_body}");
                assert_eq!(
                    log.step_starts.lock().unwrap().len(),
                    1,
                    "{case}: the refused prompt took an engine step"
                );
            }
        }
    }
}
