//! OpenAI-compatible HTTP server.
//!
//! Mirrors the subset of `cascadia/api/server.py` needed for parity with PR
//! #2's e2e bench: `/health`, `/v1/models`, `/v1/chat/completions`
//! (non-streaming + SSE streaming). Tools, logprobs, /events, /state,
//! Ollama dialect deferred — see Phase 5 follow-up.

pub mod decisions;

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::SystemTime;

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
use reasoning::{ReasoningCounter, ReasoningFormat, ReasoningSplit, Seg};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tracing::{info, warn};
use uuid::Uuid;

pub mod reasoning;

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
    /// The engine applies the model's chat template itself (sycl-llama: the
    /// llama-server child renders the GGUF template on the structured turns
    /// the task carries). Render here is a placeholder so the empty-prompt
    /// guard stays honest; tools flow through GenerationTask, so the
    /// no-template refusal does not apply.
    pub engine_applies_template: bool,
    /// The engine wraps a prompt the API did not template in the model's own
    /// template (ov-genai). After a request-time render error the API sends
    /// the legacy text, but the model still sees a templated prompt, so the
    /// load-time probe says whether it opened `<think>` (see [`opens_think`]).
    pub engine_templates_raw_prompts: bool,
    /// The chat template distinguishes OpenAI's `reasoning_effort` words
    /// (probed at load: "low" and "medium" render differently). When true the
    /// caller's own word reaches the template; when false the GLM high/max
    /// mapping applies. See [`EffortArgs`].
    pub effort_words: bool,
    /// How a reply carries a thinking model's reasoning (`--reasoning-format`).
    pub reasoning_format: ReasoningFormat,
    /// The chat template's generation prompt opens `<think>` with thinking on
    /// (probed at load, see [`template_opens_think`]). Stands in for the
    /// prompt when the engine renders it itself (see [`opens_think`]).
    pub template_opens_think: bool,
    /// The same, rendered with no `enable_thinking` and no `tools` key (see
    /// [`template_opens_think_unswitched`]): how an engine that applies the
    /// template itself without that switch (ov-genai) renders it. Stands in
    /// after a render-error fallback on such an engine.
    pub template_opens_think_unswitched: bool,
    /// Special-token message framing to translate back into text delimiters
    /// (Inkling). See [`MarkerDialect`].
    pub marker_dialect: Option<MarkerDialect>,
    /// Pipeline readiness for `/health`. Starts `true`; a completion that fails
    /// with a 5xx (e.g. the distributed pipeline dropped a peer link) flips it
    /// `false`, a success flips it back `true` — so `/health` reflects the real
    /// state of the chain instead of always returning 200 while requests 503.
    pub ready: Arc<std::sync::atomic::AtomicBool>,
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
    /// See [`AppState::engine_applies_template`]. Set by the CLI for sycl-llama.
    pub engine_applies_template: bool,
    /// See [`AppState::engine_templates_raw_prompts`]. Set by the CLI for ov-genai.
    pub engine_templates_raw_prompts: bool,
    /// See [`AppState::reasoning_format`]. Set by the CLI's `--reasoning-format`.
    pub reasoning_format: ReasoningFormat,
    /// See [`MarkerDialect`]; the CLI loads it with [`MarkerDialect::load`].
    pub marker_dialect: Option<MarkerDialect>,
    /// See [`AppState::decisions`]; the CLI loads it with [`decisions::DecisionService::load`].
    pub decisions: Option<Arc<decisions::DecisionService>>,
    /// See [`AppState::decision_dump`]. Startup only (the CLI's `--decision-dump`), never an env var.
    pub decision_dump: Option<std::path::PathBuf>,
    /// Stop writing the dump once a request's lines would take it past this many bytes; no later
    /// request is written either (`None`: unlimited).
    pub decision_dump_max_bytes: Option<u64>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_concurrent_requests: DEFAULT_MAX_CONCURRENT,
            max_concurrent_decisions: DEFAULT_MAX_CONCURRENT_DECISIONS,
            max_prompt_bytes: DEFAULT_MAX_PROMPT_BYTES,
            chat_template: ChatTemplateConfig::default(),
            engine_applies_template: false,
            engine_templates_raw_prompts: false,
            reasoning_format: ReasoningFormat::default(),
            marker_dialect: None,
            decisions: None,
            decision_dump: None,
            decision_dump_max_bytes: None,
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarkerDialect {
    pub message_model: i64,
    pub content_text: i64,
    pub content_thinking: i64,
    pub end_message: i64,
    pub invoke_tool_json: i64,
}

impl MarkerDialect {
    /// Read the marker ids from `<tok_dir>/tokenizer_config.json`
    /// (`added_tokens_decoder`) when `template` frames its output with
    /// `<|content_thinking|>`; `None` for every other template.
    pub fn load(tok_dir: &std::path::Path, template: Option<&str>) -> Option<Self> {
        if !template?.contains("<|content_thinking|>") {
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
        let d = Self {
            message_model: need("<|message_model|>")?,
            content_text: need("<|content_text|>")?,
            content_thinking: need("<|content_thinking|>")?,
            end_message: need("<|end_message|>")?,
            invoke_tool_json: need("<|content_invoke_tool_json|>")?,
        };
        info!(
            ?d,
            "chat template frames output with special tokens; translating markers"
        );
        Some(d)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MarkerMode {
    Idle,
    /// After `<|message_model|>`: text until the content-type marker (a tool
    /// call's name lives here).
    Header,
    Thinking,
    Text,
    /// After `<|content_invoke_tool_json|>`: the call's JSON until `<|end_message|>`.
    Tool,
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
}

impl MarkerFilter {
    pub fn new(d: MarkerDialect) -> Self {
        Self {
            d,
            mode: MarkerMode::Idle,
            header: String::new(),
            tool_json: String::new(),
        }
    }

    fn on_marker(&mut self, id: i64, out: &mut String) -> bool {
        let d = &self.d;
        if id == d.message_model {
            self.mode = MarkerMode::Header;
            self.header.clear();
        } else if id == d.content_thinking {
            out.push_str("<think>");
            self.mode = MarkerMode::Thinking;
        } else if id == d.content_text {
            // Header text before a text body is not a name; keep it.
            out.push_str(&std::mem::take(&mut self.header));
            self.mode = MarkerMode::Text;
        } else if id == d.invoke_tool_json {
            self.mode = MarkerMode::Tool;
            self.tool_json.clear();
        } else if id == d.end_message {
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

    /// `NAME<|content_invoke_tool_json|>{"name":…,"args":…}` → the Hermes
    /// block `parse_tool_calls` already understands.
    fn tool_call_block(&mut self) -> String {
        let name_hdr = std::mem::take(&mut self.header);
        let raw = std::mem::take(&mut self.tool_json);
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
    /// after all of them.
    pub fn feed(&mut self, chunk: &cascadia_types::Chunk) -> String {
        let mut out = String::new();
        let ids: Vec<i64> = if chunk.token_ids.is_empty() {
            vec![chunk.token_id]
        } else {
            chunk.token_ids.clone()
        };
        let mut all_markers = !ids.is_empty();
        for id in ids {
            if !self.on_marker(id, &mut out) {
                all_markers = false;
            }
        }
        if all_markers && chunk.text.is_empty() {
            return out;
        }
        match self.mode {
            MarkerMode::Header => self.header.push_str(&chunk.text),
            MarkerMode::Tool => self.tool_json.push_str(&chunk.text),
            _ => out.push_str(&chunk.text),
        }
        out
    }

    /// Flush anything still withheld (the stream ended mid-header / mid-call).
    pub fn finish(&mut self) -> String {
        let mut out = std::mem::take(&mut self.header);
        if self.mode == MarkerMode::Tool && !self.tool_json.is_empty() {
            out.push_str(&self.tool_call_block());
        } else if self.mode == MarkerMode::Thinking {
            out.push_str("</think>");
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
        engine_applies_template: cfg.engine_applies_template,
        engine_templates_raw_prompts: cfg.engine_templates_raw_prompts,
        effort_words: false,
        reasoning_format: cfg.reasoning_format,
        template_opens_think: false,
        template_opens_think_unswitched: false,
        marker_dialect: cfg.marker_dialect.clone(),
        ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        decisions: cfg.decisions.clone(),
        decision_dump,
    };
    let state = AppState {
        effort_words: state
            .chat_env
            .as_deref()
            .map(|env| template_speaks_effort_words(env, &state.bos_token, &state.eos_token))
            .unwrap_or(false),
        template_opens_think: state
            .chat_env
            .as_deref()
            .is_some_and(|env| template_opens_think(env, &state.bos_token, &state.eos_token)),
        template_opens_think_unswitched: state.chat_env.as_deref().is_some_and(|env| {
            template_opens_think_unswitched(env, &state.bos_token, &state.eos_token)
        }),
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
#[serde(from = "RawChatMessage")]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub name: Option<String>,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub tool_call_id: Option<String>,
    /// Reasoning a client replays from an earlier assistant turn, read from
    /// `reasoning_content`, else from `reasoning` when that is a string.
    /// Templates (Qwen3, GLM) render it in place of splitting `content`.
    pub reasoning_content: Option<String>,
}

/// Wire form of [`ChatMessage`]. Both reasoning keys are read loosely so an
/// odd shape (OpenRouter's `reasoning` object, a null) is ignored rather
/// than rejected.
#[derive(Deserialize)]
#[serde(rename = "ChatMessage", expecting = "struct ChatMessage")]
struct RawChatMessage {
    role: String,
    #[serde(default, deserialize_with = "de_null_content")]
    content: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    reasoning_content: Option<serde_json::Value>,
    #[serde(default)]
    reasoning: Option<serde_json::Value>,
}

impl From<RawChatMessage> for ChatMessage {
    fn from(raw: RawChatMessage) -> Self {
        fn text(v: Option<serde_json::Value>) -> Option<String> {
            match v {
                Some(serde_json::Value::String(s)) if !s.trim().is_empty() => Some(s),
                _ => None,
            }
        }
        let reasoning_content = text(raw.reasoning_content).or_else(|| text(raw.reasoning));
        Self {
            role: raw.role,
            content: raw.content,
            name: raw.name,
            tool_calls: raw.tool_calls,
            tool_call_id: raw.tool_call_id,
            reasoning_content,
        }
    }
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

/// null/missing content -> "" (assistant tool-call turns send content: null).
fn de_null_content<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    Ok(Option::<String>::deserialize(d)?.unwrap_or_default())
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
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Deserialize, Debug)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// OpenAI `logprobs` (bool). When true, per-token logprobs are returned
    /// (engine-permitting).
    #[serde(default)]
    pub logprobs: bool,
    /// OpenAI `top_logprobs` (0..=20): how many alternatives per position.
    #[serde(default)]
    pub top_logprobs: Option<u32>,
    #[serde(default)]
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
    /// than `enable_thinking` and `preserve_thinking` are accepted and
    /// ignored, never forwarded to the template.
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// The `reasoning` object other vendors' clients send (OpenRouter shape):
    /// `{"effort": "...", "enabled": bool, "exclude": bool}`. `effort` stands
    /// in for a missing top-level `reasoning_effort`; `enabled` is an on/off
    /// switch; `exclude` and anything else are accepted and ignored. Kept as
    /// raw JSON so an odd shape is ignored rather than rejected.
    #[serde(default)]
    pub reasoning: Option<serde_json::Value>,
    /// The `thinking` object Anthropic-shaped clients send:
    /// `{"type": "enabled" | "disabled", "budget_tokens": N}`. Only `type`
    /// is read; other values and members are accepted and ignored.
    #[serde(default)]
    pub thinking: Option<serde_json::Value>,
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
}

/// `chat_template_kwargs` as sent by vLLM/SGLang-shaped clients. Only
/// `enable_thinking` and `preserve_thinking` are consumed; unknown members
/// deserialize to nothing and are silently dropped rather than erroring.
#[derive(Deserialize, Debug, Default)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    /// Passed to the template as `preserve_thinking` when sent (Qwen3.6's
    /// template keeps replayed reasoning on earlier turns when it is set).
    /// Read leniently: a JSON bool is used, any other shape is ignored
    /// rather than rejecting the request.
    #[serde(default, deserialize_with = "lenient_bool")]
    pub preserve_thinking: Option<bool>,
}

/// `Some(b)` for a JSON bool, `None` for any other value.
fn lenient_bool<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(serde_json::Value::deserialize(deserializer)?.as_bool())
}

impl ChatCompletionRequest {
    /// `chat_template_kwargs.preserve_thinking`, when sent.
    fn preserve_thinking(&self) -> Option<bool> {
        self.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.preserve_thinking)
    }

    /// Build the engine-facing `SamplingParams`, applying OpenAI defaults
    /// (top_p=1.0, penalties=0.0) when a field is omitted.
    fn sampling_params(&self) -> cascadia_types::SamplingParams {
        cascadia_types::SamplingParams {
            top_p: self.top_p.unwrap_or(1.0),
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

    /// The caller's effort word: top-level `reasoning_effort`, else
    /// `reasoning.effort` when it is a string. The top-level field is
    /// OpenAI's own, so it wins when a client sends both.
    fn requested_effort(&self) -> Option<&str> {
        self.reasoning_effort.as_deref().or_else(|| {
            self.reasoning
                .as_ref()
                .and_then(|r| r.get("effort"))
                .and_then(|e| e.as_str())
        })
    }

    /// The first explicit on/off switch the caller sent, highest precedence
    /// first: `chat_template_kwargs.enable_thinking` (the vLLM/SGLang
    /// convention), the legacy top-level `enable_thinking`, `thinking.type`
    /// (`"enabled"`/`"disabled"`; any other value is ignored), then
    /// `reasoning.enabled` (a bool). `None` when the caller sent none.
    fn thinking_switch(&self) -> Option<bool> {
        let thinking_type = || match self
            .thinking
            .as_ref()
            .and_then(|t| t.get("type"))
            .and_then(|t| t.as_str())
        {
            Some("enabled") => Some(true),
            Some("disabled") => Some(false),
            _ => None,
        };
        let reasoning_enabled = || {
            self.reasoning
                .as_ref()
                .and_then(|r| r.get("enabled"))
                .and_then(|e| e.as_bool())
        };
        self.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.enable_thinking)
            .or(self.enable_thinking)
            .or_else(thinking_type)
            .or_else(reasoning_enabled)
    }

    /// Resolves `enable_thinking`: an explicit switch
    /// ([`thinking_switch`](Self::thinking_switch)) wins, then an effort of
    /// `"none"` ([`requested_effort`](Self::requested_effort)) turns thinking
    /// off; omission of all of them means on. Every explicit switch must beat
    /// `"none"`: `"none"` exists to give clients *without* a toggle an
    /// off-switch, and must never override a client that used one.
    fn effective_enable_thinking(&self) -> bool {
        self.thinking_switch()
            .unwrap_or_else(|| self.requested_effort() != Some("none"))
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
        match self.requested_effort() {
            Some("xhigh") | Some("max") => "max",
            _ => "high",
        }
    }
}

fn default_max_tokens() -> u32 {
    256
}

#[derive(Serialize)]
struct ChatChoiceMessage {
    role: &'static str,
    /// `Option` so a tool-call turn emits `content: null` (OpenAI shape).
    content: Option<String>,
    /// The model's reasoning (the text inside `<think>…</think>`), split
    /// out of `content`. Omitted when there is none.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCall>>,
}

/// OpenAI chat `logprobs` object: one entry per generated token under
/// `content`. Present only when the request set `logprobs: true` AND the
/// engine emitted per-token logprobs.
#[derive(Serialize)]
struct ChatLogprobs {
    content: Vec<cascadia_types::TokenLogprobs>,
}

#[derive(Serialize)]
struct ChatChoice {
    index: u32,
    message: ChatChoiceMessage,
    finish_reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<ChatLogprobs>,
}

#[derive(Serialize)]
struct Usage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
    /// Present only when the reasoning split was armed (thinking on).
    #[serde(skip_serializing_if = "Option::is_none")]
    completion_tokens_details: Option<CompletionTokensDetails>,
}

/// OpenAI `usage.completion_tokens_details`.
#[derive(Serialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompletionTokensDetails {
    /// Completion tokens spent inside `<think>…</think>`.
    pub reasoning_tokens: u32,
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
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub temperature: f32,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub logprobs: Option<u32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// Prepend the prompt to the returned text (OpenAI `echo`).
    #[serde(default)]
    pub echo: bool,
}

impl CompletionRequest {
    fn sampling_params(&self) -> cascadia_types::SamplingParams {
        cascadia_types::SamplingParams {
            top_p: self.top_p.unwrap_or(1.0),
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
    // converting to the legacy schema is the follow-up. The field is omitted
    // entirely when empty, so a legacy client sees no malformed object today.
    #[serde(skip_serializing_if = "Option::is_none")]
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
            reasoning_content: None,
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

/// Whether the API will render prompts through this chat template: one is
/// present and builds. The same build [`make_router_with_config`] runs, so an
/// engine that can apply the template itself (ov-genai) can be told up front
/// whether the API will have done it.
pub fn chat_template_builds(cfg: &ChatTemplateConfig) -> bool {
    cfg.template
        .as_deref()
        .is_some_and(|src| build_chat_env(src).is_ok())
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
    let src = sanitize_numeric_dot_index(template_src);

    // add_template_owned (not add_template) so the Environment owns the source
    // and is 'static — it can then live in AppState behind an Arc.
    env.add_template_owned("chat", src.into_owned())
        .map_err(|e| format!("template parse: {e}"))?;
    Ok(env)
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
    render_with_chat_env_kwargs(
        env,
        messages,
        bos_token,
        eos_token,
        Some(enable_thinking),
        reasoning_effort,
        None,
        tools,
    )
}

/// [`render_with_chat_env`] with the caller's `preserve_thinking`, which the
/// template sees only when set. `enable_thinking` likewise reaches the
/// template only when set (`None`: undefined, as an engine that applies the
/// template without that switch renders it).
#[allow(clippy::too_many_arguments)]
fn render_with_chat_env_kwargs(
    env: &minijinja::Environment<'static>,
    messages: &[ChatMessage],
    bos_token: &str,
    eos_token: &str,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: Option<bool>,
    tools: Option<&[Tool]>,
) -> Result<String, PromptRenderError> {
    render_chat_context(
        env,
        messages,
        bos_token,
        eos_token,
        enable_thinking,
        reasoning_effort,
        preserve_thinking,
        tools,
        true,
    )
}

/// [`render_with_chat_env_kwargs`], with `define_tools` saying whether the
/// template sees a `tools` key at all. The API always sets it (`none` without
/// tools); `false` leaves it undefined, as OpenVINO GenAI does when a request
/// sends no tools.
#[allow(clippy::too_many_arguments)]
fn render_chat_context(
    env: &minijinja::Environment<'static>,
    messages: &[ChatMessage],
    bos_token: &str,
    eos_token: &str,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
    preserve_thinking: Option<bool>,
    tools: Option<&[Tool]>,
    define_tools: bool,
) -> Result<String, PromptRenderError> {
    use minijinja::context;
    use minijinja::value::Value;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| PromptRenderError::Failed(format!("template lookup: {e}")))?;
    let messages_value: Vec<Value> = messages
        .iter()
        .map(|m| {
            let mut obj = serde_json::json!({ "role": m.role, "content": m.content });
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
            // Replayed reasoning on assistant turns only, as `chat_turns`
            // forwards it to an engine's own template.
            if let Some(r) = m
                .reasoning_content
                .as_ref()
                .filter(|_| m.role == "assistant")
            {
                obj["reasoning_content"] = serde_json::json!(r);
            }
            Value::from_serialize(obj)
        })
        .collect();
    let tools_value: Option<Vec<Value>> =
        tools.map(|ts| ts.iter().map(Value::from_serialize).collect());
    let ctx = context! {
        messages => messages_value,
        add_generation_prompt => true,
        bos_token => bos_token,
        eos_token => eos_token,
    };
    let ctx = if define_tools {
        context! { tools => tools_value, ..ctx }
    } else {
        ctx
    };
    let ctx = match enable_thinking {
        Some(on) => context! { enable_thinking => on, ..ctx },
        None => ctx,
    };
    // `reasoning_effort` is added only when Some: a `None` value renders as
    // Jinja `none`, which `is defined` / `default()` treat as a caller's choice.
    // Left out entirely, the template's own default applies (GLM-5 resolves
    // undefined to 'max'; Qwen3.8 to 'xhigh').
    let ctx = match reasoning_effort {
        Some(effort) => context! { reasoning_effort => effort, ..ctx },
        None => ctx,
    };
    // Likewise only when sent, so the template's own default applies.
    let ctx = match preserve_thinking {
        Some(preserve) => context! { preserve_thinking => preserve, ..ctx },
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
    /// The caller sent an explicit thinking switch (`enable_thinking`,
    /// `chat_template_kwargs.enable_thinking`, `thinking.type` or
    /// `reasoning.enabled`); a switch beats an effort word that would turn
    /// thinking off.
    pub explicit_thinking: bool,
    /// The template distinguishes the OpenAI words (see
    /// [`template_speaks_effort_words`]).
    pub template_words: bool,
    /// The caller's `chat_template_kwargs.preserve_thinking`, rendered as the
    /// template's `preserve_thinking` when set. Rides with the effort, the
    /// other per-request template input.
    pub preserve_thinking: Option<bool>,
    /// Thinking is on only because the caller sent no switch (no
    /// `explicit_thinking`, no `reasoning_effort: "none"`): the template then
    /// sees `enable_thinking` undefined and applies its own default, as an
    /// engine's own apply of the template does. Gemma 4's defaults off;
    /// Qwen3, Qwen3.5/3.6, GLM-5 and MiniMax-M2 think when it is undefined.
    /// `false` (the default, and every embedded caller's) passes the value.
    pub template_default_thinking: bool,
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
        reasoning_content: None,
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

/// Does `env`'s generation prompt open `<think>` with thinking on? Probed once
/// at load by rendering one user message (no tools): R1-distill and
/// Qwen3.5-style templates end the prompt in `<think>\n`, so the model's reply
/// starts inside reasoning. A render error is a `false` with a warning, like
/// the effort probe.
pub fn template_opens_think(env: &minijinja::Environment<'static>, bos: &str, eos: &str) -> bool {
    probe_opens_think(env, bos, eos, Some(true))
}

/// The `<think>` probe both [`template_opens_think`] and
/// [`template_opens_think_unswitched`] run. With `enable_thinking` set it
/// renders the API's own context (`tools` set to `none`); with it `None` it
/// renders the context GenAI gives a raw prompt: no `enable_thinking` and no
/// `tools` key.
fn probe_opens_think(
    env: &minijinja::Environment<'static>,
    bos: &str,
    eos: &str,
    enable_thinking: Option<bool>,
) -> bool {
    let msgs = [ChatMessage {
        role: "user".into(),
        content: "probe".into(),
        name: None,
        tool_calls: None,
        tool_call_id: None,
        reasoning_content: None,
    }];
    let define_tools = enable_thinking.is_some();
    match render_chat_context(
        env,
        &msgs,
        bos,
        eos,
        enable_thinking,
        None,
        None,
        None,
        define_tools,
    ) {
        Ok(prompt) => prompt.trim_end().ends_with("<think>"),
        Err(e) => {
            warn!(
                error = %e,
                enable_thinking = ?enable_thinking,
                "<think> probe could not render the chat template; assuming the generation prompt does not open reasoning"
            );
            false
        }
    }
}

/// [`template_opens_think`] rendered as ov-genai renders the template itself
/// for a raw prompt: no `enable_thinking` key (it passes no such switch) and
/// no `tools` key (it sets `tools` only when a request sends some). A
/// template that opens `<think>` only when the switch is set does not open it
/// here; an R1-style one that always opens it does.
pub fn template_opens_think_unswitched(
    env: &minijinja::Environment<'static>,
    bos: &str,
    eos: &str,
) -> bool {
    probe_opens_think(env, bos, eos, None)
}

/// Did this request's generation prompt open `<think>`? When the API's chat
/// template rendered the prompt (`templated`) it is read off `task.prompt`
/// (per request, so a template whose generation prompt depends on the effort
/// word is right); when the engine renders it (sycl-llama) `task.prompt` is a
/// placeholder and the load-time `probe` stands in. With no template, or after
/// a render error fell back to the legacy formatter, the prompt is the user's
/// own text, which may end in `<think>` without opening anything: not opened.
/// Unless the engine wraps that text in the model's own template
/// (`engine_templates_raw_prompts`, ov-genai): then `unswitched_probe` stands
/// in, the template probed with `enable_thinking` undefined as that engine
/// renders it (false when no template loaded).
///
/// Always false when `task.reasoning_as_text` is set: the engine folds its
/// separate reasoning back in as `<think>…</think>` text and sends its own
/// `<think>` first, so starting inside reasoning would put a literal `<think>`
/// into the returned reasoning. That fold, not the probe, is what splits
/// sycl-llama's reasoning: its API side loads no chat template (the GGUF one
/// is rendered by llama-server), so its probe is always false.
pub(crate) fn opens_think(
    engine_applies_template: bool,
    engine_templates_raw_prompts: bool,
    probe: bool,
    unswitched_probe: bool,
    templated: bool,
    task: &GenerationTask,
) -> bool {
    if task.reasoning_as_text {
        return false;
    }
    if engine_applies_template {
        probe
    } else if !templated && engine_templates_raw_prompts {
        unswitched_probe
    } else {
        templated && task.prompt.trim_end().ends_with("<think>")
    }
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
    render_or_fallback_templated(
        env,
        messages,
        bos_token,
        eos_token,
        enable_thinking,
        effort,
        tools,
    )
    .map(|(prompt, _)| prompt)
}

/// [`render_or_fallback`], also telling whether the chat template rendered
/// the prompt (`false`: no template, or the legacy fallback after a render
/// error, so the prompt is the user's own text).
fn render_or_fallback_templated(
    env: Option<&minijinja::Environment<'static>>,
    messages: &[ChatMessage],
    bos_token: &str,
    eos_token: &str,
    enable_thinking: bool,
    effort: EffortArgs<'_>,
    tools: Option<&[Tool]>,
) -> Result<(String, bool), PromptRenderError> {
    let has_tools = tools.is_some_and(|t| !t.is_empty());
    let Some(env) = env else {
        if has_tools {
            // vLLM likewise refuses tool use without a chat template rather
            // than answering as if no tools had been sent.
            return Err(PromptRenderError::Rejected(
                "this model has no chat template, so tool definitions cannot be rendered".into(),
            ));
        }
        return Ok((render_prompt_legacy(messages), false));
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
    let EffortArgs {
        mapped,
        raw,
        explicit_thinking,
        template_words,
        preserve_thinking,
        template_default_thinking,
    } = effort;
    // Undefined only while thinking is on by omission: an off (a switch or
    // `reasoning_effort: "none"`) always reaches the template.
    let template_thinking =
        (!(template_default_thinking && enable_thinking)).then_some(enable_thinking);
    fn push<'a>(order: &mut Vec<Option<&'a str>>, w: Option<&'a str>) {
        if !order.contains(&w) {
            order.push(w);
        }
    }
    let mut order: Vec<Option<&str>> = Vec::with_capacity(4);
    if template_words {
        match raw {
            Some("none") if enable_thinking && explicit_thinking => push(&mut order, mapped),
            Some(r) => push(&mut order, Some(r)),
            None if !enable_thinking => push(&mut order, Some("none")),
            None => push(&mut order, mapped),
        }
        push(&mut order, mapped);
    } else {
        push(&mut order, mapped);
        if let Some(r) = raw {
            push(&mut order, Some(r));
        }
    }
    push(&mut order, None);
    // The caller's own word, when it is not also the API's.
    let callers = raw.filter(|r| Some(*r) != mapped);
    let mut first = Err(PromptRenderError::Failed("no render attempted".into()));
    for (i, candidate) in order.iter().enumerate() {
        first = render_with_chat_env_kwargs(
            env,
            messages,
            bos_token,
            eos_token,
            template_thinking,
            *candidate,
            preserve_thinking,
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
        Ok(s) => Ok((s, true)),
        // A raise_exception is the template validating its own input; other
        // engines surface it rather than papering over it.
        Err(e @ PromptRenderError::Rejected(_)) => Err(e),
        Err(e @ PromptRenderError::Failed(_)) if has_tools => Err(e),
        Err(e) => {
            tracing::error!(
                error = %e,
                "chat_template render failed; falling back to legacy formatter — prompt will lack role markers"
            );
            Ok((render_prompt_legacy(messages), false))
        }
    }
}

/// The prompt, and whether the API's chat template rendered it (see
/// [`opens_think`]).
fn render_prompt(
    state: &AppState,
    messages: &[ChatMessage],
    enable_thinking: bool,
    effort: EffortArgs<'_>,
    tools: Option<&[Tool]>,
) -> Result<(String, bool), PromptRenderError> {
    if state.engine_applies_template {
        // the child renders the GGUF chat template on the forwarded turns;
        // the prompt is a fallback and must simply be non-empty
        return Ok((render_prompt_legacy(messages), false));
    }
    // Every other engine, ov-genai included, gets the prompt rendered here
    // through the model's template, thinking on or off; ov-genai then skips
    // its own apply. With no template loaded this is the legacy last-user
    // text, which ov-genai wraps in its own template.
    render_or_fallback_templated(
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

/// Decide the response message + finish_reason from accumulated text.
/// `tool_choice == Some("none")` skips parsing (always "stop").
fn build_choice(
    buf: String,
    tool_choice: &Option<serde_json::Value>,
    tools_present: bool,
    enable_thinking: bool,
) -> (ChatChoiceMessage, &'static str) {
    let parse_enabled =
        tools_present && tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
    if parse_enabled {
        if let Some(calls) = parse_tool_calls(tool_call_scan_text(&buf, enable_thinking)) {
            return (
                ChatChoiceMessage {
                    role: "assistant",
                    content: None,
                    reasoning_content: None,
                    tool_calls: Some(calls),
                },
                "tool_calls",
            );
        }
    }
    (
        ChatChoiceMessage {
            role: "assistant",
            content: Some(buf),
            reasoning_content: None,
            tool_calls: None,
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
        self.render_with_kwargs(messages, tools, enable_thinking, reasoning_effort, None)
    }

    /// As [`render_with_effort`](Self::render_with_effort) but also passing the
    /// request's `chat_template_kwargs.preserve_thinking`, for callers that
    /// render outside the server (an embedded shard backend). `Some(b)` lands in
    /// the template's `preserve_thinking` variable (Qwen3.6 keeps earlier turns'
    /// reasoning in the prompt when it is true); `None` leaves it undefined,
    /// which is exactly `render_with_effort`.
    pub fn render_with_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[Tool]>,
        enable_thinking: bool,
        reasoning_effort: Option<&str>,
        preserve_thinking: Option<bool>,
    ) -> Result<String, PromptRenderError> {
        render_or_fallback(
            self.env.as_deref(),
            messages,
            &self.bos_token,
            &self.eos_token,
            enable_thinking,
            EffortArgs {
                mapped: reasoning_effort,
                preserve_thinking,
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
            // Templates read replayed reasoning on assistant turns only; an
            // engine that applies its own template need not accept it elsewhere.
            reasoning_content: if m.role == "assistant" {
                m.reasoning_content.clone()
            } else {
                None
            },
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
    Json(req): Json<ChatCompletionRequest>,
) -> axum::response::Response {
    let task_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    if let Err(e) = req.validate_tool_choice() {
        count_rejected("invalid_request");
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": e })),
        )
            .into_response();
    }
    let enable_thinking = req.effective_enable_thinking();
    // effective_reasoning_effort() hardcodes GLM's high/max vocabulary and is
    // applied to every model this server serves, not just GLM-5. A template
    // with its own scale (Qwen3.8: xhigh/medium/low) rejects the mapped word;
    // render_or_fallback then retries with the caller's own word, so a
    // client's "low" reaches such a template unescalated — or, when the caller
    // sent nothing of their own, with the effort undefined (the template's
    // default). A caller word the template also rejects is a 400.
    let (prompt, templated) = match render_prompt(
        &state,
        &req.messages,
        enable_thinking,
        EffortArgs {
            mapped: Some(req.effective_reasoning_effort()),
            raw: req.requested_effort(),
            explicit_thinking: req.thinking_switch().is_some(),
            template_words: state.effort_words,
            preserve_thinking: req.preserve_thinking(),
            template_default_thinking: req.thinking_switch().is_none(),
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
                + m.reasoning_content.as_ref().map_or(0, String::len)
        })
        .sum();
    if messages_bytes > state.max_prompt_bytes {
        count_rejected("prompt_too_large");
        return (
            StatusCode::PAYLOAD_TOO_LARGE,
            Json(serde_json::json!({
                "error": format!(
                    "messages are {messages_bytes} bytes (content, tool fields and \
                     replayed reasoning); \
                     max allowed is {} (max_prompt_bytes)",
                    state.max_prompt_bytes,
                )
            })),
        )
            .into_response();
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
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        logprobs: req.logprobs_count(),
        sampling: req.sampling_params(),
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
        // An engine that renders the template itself (sycl-llama) gets the
        // model's reasoning back on a separate channel; with thinking on it
        // returns it as `<think>…</think>` text for the reasoning split (or,
        // under `--reasoning-format none`, for the client to read in content).
        reasoning_as_text: enable_thinking && state.engine_applies_template,
        // For an engine that renders the template itself (llama-server's
        // `chat_template_kwargs`).
        preserve_thinking: req.preserve_thinking(),
        // On only by omission: an engine rendering the template itself
        // (sycl-llama) then leaves enable_thinking to the template's default,
        // as render_or_fallback_templated does for the API's own render.
        template_default_thinking: enable_thinking && req.thinking_switch().is_none(),
        // Whether the chat template rendered this prompt: false for the
        // legacy text (no template, one that failed to build, or a render
        // error), so an engine that can apply the template (ov-genai) does.
        prompt_pretemplated: Some(templated),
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

    // Does the reply start inside reasoning? Streamed or not, the split
    // starts from the same answer.
    let opened = opens_think(
        state.engine_applies_template,
        state.engine_templates_raw_prompts,
        state.template_opens_think,
        state.template_opens_think_unswitched,
        templated,
        &task,
    );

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
            opened,
            permit,
            inflight,
            include_usage,
            tool_choice,
            tools_present,
        )
        .await
        .into_response();
    }

    // Non-streaming: collect full output. Hold the permit + in-flight guard
    // until the task completes; drop frees the slot.
    let _permit = permit;
    let _inflight = inflight;
    // Counts the tokens spent on reasoning; the returned text is split again
    // below, after stop-string trimming.
    let mut counter = ReasoningCounter::new(enable_thinking, opened);
    let mut chunk_stream = match state.runner.generate_async(task.clone()).await {
        Ok(s) => s,
        Err(err) => return engine_error_response(err),
    };
    let mut marker = state.marker_dialect.clone().map(MarkerFilter::new);
    let mut buf = String::new();
    let mut completion_tokens: u32 = 0;
    let mut prompt_tokens: u32 = 0;
    // OpenAI `finish_reason`: `length` when the engine hit max_tokens, else
    // `stop`. Engines that don't distinguish leave it None → "stop".
    let mut finish_reason: &'static str = "stop";
    let mut logprobs_content: Vec<cascadia_types::TokenLogprobs> = Vec::new();
    while let Some(chunk) = chunk_stream.next().await {
        // A failed task carries `error` on its final chunk. Without this
        // branch the empty text below would build a normal 200 with empty
        // content — indistinguishable from "the model said nothing". Fail
        // loud with a 5xx instead (e.g. a sharded chain poisoned by a
        // handshake/manifest mismatch).
        if let Some(reason) = &chunk.error {
            warn!(task = %task_id, reason = %reason, "engine failed task; returning 503");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": reason })),
            )
                .into_response();
        }
        // Count every chunk, but replace the running sum when the final
        // carries authoritative usage (including hidden thinking/tools).
        let piece = match marker.as_mut() {
            Some(f) => {
                let mut piece = f.feed(&chunk);
                if chunk.is_final {
                    piece.push_str(&f.finish());
                }
                piece
            }
            None => chunk.text.clone(),
        };
        counter.feed(&piece, chunk.token_count());
        if chunk.is_final {
            counter.finish();
        }
        buf.push_str(&piece);
        chunk.accumulate_tokens(&mut completion_tokens);
        if let Some(lp) = &chunk.logprobs {
            logprobs_content.push(lp.clone());
        }
        if chunk.is_final {
            prompt_tokens = chunk.prompt_tokens.unwrap_or(0);
            if let Some(fr) = chunk.finish_reason {
                finish_reason = fr.as_openai_str();
            }
        }
    }
    state
        .stats
        .tokens_total
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);

    // Honor `stop` sequences by trimming the assembled text at the earliest
    // match. The engines don't early-stop on strings yet (an engine-side
    // follow-up would also save compute), so this enforces the OpenAI output
    // contract at the API boundary and forces finish_reason = "stop".
    let stops = req.sampling_params().stop;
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

    let tools_present = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let (message, choice_finish) =
        if counter.armed() && state.reasoning_format == ReasoningFormat::ReasoningContent {
            // Split the trimmed text (a stop cut inside reasoning is honoured)
            // and scan only the answer for tool calls, so a call drafted while
            // reasoning is never executed.
            let mut split = ReasoningSplit::new(true, opened);
            let (mut reasoning, mut answer) = (String::new(), String::new());
            for seg in split.feed(&buf).into_iter().chain(split.finish()) {
                match seg {
                    Seg::Reasoning(t) => reasoning.push_str(&t),
                    Seg::Answer(t) => answer.push_str(&t),
                }
            }
            // Once the split consumed a `</think>`, the answer holds no reasoning.
            // When it never did (no `<think>` opened, e.g. a bare `</think>` from
            // a template that opened the block unseen), keep the scan's own rule
            // of reading only past the first `</think>`.
            let (mut message, finish) = build_choice(
                answer,
                &req.tool_choice,
                tools_present,
                !split.consumed_close(),
            );
            message.reasoning_content = (!reasoning.is_empty()).then_some(reasoning);
            (message, finish)
        } else {
            build_choice(buf, &req.tool_choice, tools_present, enable_thinking)
        };
    let completion_tokens_details = counter.saw_reasoning().then(|| CompletionTokensDetails {
        reasoning_tokens: counter.reasoning_tokens(completion_tokens),
    });
    // A parsed tool call overrides the streamed length/stop detection;
    // otherwise keep `finish_reason` (e.g. "length" when max_tokens hit).
    if choice_finish == "tool_calls" {
        finish_reason = "tool_calls";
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
            completion_tokens_details,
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
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        logprobs: req.logprobs_count(),
        sampling: req.sampling_params(),
        enable_thinking: false,
        trust_remote_code: false,
        // H.1b: hardcoded server-side; see the note on the chat endpoint's task above.
        tenant: String::new(),
        // Never client-settable; see the chat endpoint's note.
        resume_token_ids: None,
        decision: None,
        reasoning_as_text: false,
        preserve_thinking: None,
        template_default_thinking: false,
        // A raw prompt: the engine keeps its own setting.
        prompt_pretemplated: None,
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

    let _permit = permit;
    let _inflight = inflight;
    let mut chunk_stream = match state.runner.generate_async(task).await {
        Ok(s) => s,
        Err(err) => return engine_error_response(err),
    };
    let mut marker = state.marker_dialect.clone().map(MarkerFilter::new);
    let mut buf = String::new();
    let mut completion_tokens: u32 = 0;
    let mut prompt_tokens: u32 = 0;
    let mut finish_reason: &'static str = "stop";
    let mut logprobs_content: Vec<cascadia_types::TokenLogprobs> = Vec::new();
    while let Some(chunk) = chunk_stream.next().await {
        if let Some(reason) = &chunk.error {
            warn!(task = %task_id, reason = %reason, "engine failed task; returning 503");
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({ "error": reason })),
            )
                .into_response();
        }
        match marker.as_mut() {
            Some(f) => {
                buf.push_str(&f.feed(&chunk));
                if chunk.is_final {
                    buf.push_str(&f.finish());
                }
            }
            None => buf.push_str(&chunk.text),
        }
        chunk.accumulate_tokens(&mut completion_tokens);
        if let Some(lp) = &chunk.logprobs {
            logprobs_content.push(lp.clone());
        }
        if chunk.is_final {
            prompt_tokens = chunk.prompt_tokens.unwrap_or(0);
            if let Some(fr) = chunk.finish_reason {
                finish_reason = fr.as_openai_str();
            }
        }
    }
    state
        .stats
        .tokens_total
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);

    // Stop-sequence truncation (same as the chat path).
    let stops = req.sampling_params().stop;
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
            completion_tokens_details: None,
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
    let chunk_stream = match state.runner.generate_async(task).await {
        Ok(s) => s,
        Err(err) => {
            warn!(error = %err, "completions-stream: generate failed");
            return engine_error_response(err);
        }
    };
    let stats = state.stats.clone();
    let usage_completion = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let usage_prompt = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let usage_finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let final_finished = usage_finished.clone();
    let final_completion = usage_completion.clone();
    let final_prompt = usage_prompt.clone();
    let usage_model = model.clone();
    let usage_task_id = task_id.clone();
    // First-frame flag for `echo` (prepend the prompt once).
    let echo_pending = Arc::new(std::sync::Mutex::new(echo_prefix));
    let permit_carrier = StreamWithPermit {
        inner: chunk_stream,
        _permit: permit,
        _inflight: inflight,
    };
    let body_stream = permit_carrier
        .then(move |chunk| {
            let model = model.clone();
            let task_id = task_id.clone();
            let stats = stats.clone();
            let usage_completion = usage_completion.clone();
            let usage_prompt = usage_prompt.clone();
            let usage_finished = usage_finished.clone();
            let echo_pending = echo_pending.clone();
            async move {
                // A progress marker (a long prompt still going down the
                // pipeline, one window per engine step): nothing to send,
                // nothing to count; the connection stays open.
                if chunk.is_progress() {
                    return Ok::<Bytes, std::convert::Infallible>(Bytes::new());
                }
                if chunk.error.is_none() {
                    record_stream_tokens(&chunk, &stats, &usage_completion);
                    if chunk.is_final {
                        usage_prompt.store(chunk.prompt_tokens.unwrap_or(0), Ordering::Relaxed);
                        usage_finished.store(chunk.finish_reason != Some(cascadia_types::FinishReason::Cancelled), Ordering::Relaxed);
                    }
                }
                if let Some(reason) = &chunk.error {
                    warn!(task = %task_id, reason = %reason, "engine failed task mid-stream; emitting SSE error");
                    let payload = serde_json::json!({
                        "id": task_id,
                        "object": "error",
                        "error": { "message": reason, "type": "engine_error" },
                    });
                    tokio::task::yield_now().await;
                    return Ok::<Bytes, std::convert::Infallible>(Bytes::from(format!("data: {payload}\n\n")));
                }
                // Prepend the echo prefix to the first content frame, once.
                let mut text = chunk.text.clone();
                if let Some(prefix) = echo_pending.lock().unwrap().take() {
                    text = format!("{prefix}{text}");
                }
                let payload = serde_json::json!({
                    "id": task_id,
                    "object": "text_completion",
                    "created": now_unix(),
                    "model": model,
                    "n_tokens": chunk.token_count(),
                    "completion_tokens": chunk.completion_tokens,
                    "choices": [{
                        "index": 0,
                        "text": text,
                        "finish_reason": if chunk.is_final {
                            Some(chunk.finish_reason.map(|f| f.as_openai_str()).unwrap_or("stop"))
                        } else {
                            None
                        },
                    }],
                });
                let line = format!("data: {payload}\n\n");
                tokio::task::yield_now().await;
                Ok::<Bytes, std::convert::Infallible>(Bytes::from(line))
            }
        })
        .chain(stream::once(async move {
            let mut out = String::new();
            if include_usage && final_finished.load(Ordering::Relaxed) {
                let prompt = final_prompt.load(Ordering::Relaxed);
                let completion = final_completion.load(Ordering::Relaxed);
                let usage = serde_json::json!({
                    "id": usage_task_id,
                    "object": "text_completion",
                    "created": now_unix(),
                    "model": usage_model,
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
            Ok::<Bytes, std::convert::Infallible>(Bytes::from(out))
        }));

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(body_stream))
        .unwrap()
        .into_response()
}

// Streaming carries the usage handles (inflight/include_usage) and the tool
// gate (tool_choice/tools_present) alongside the task plumbing. `opened`: the
// prompt opened `<think>` (see `opens_think`).
#[allow(clippy::too_many_arguments)]
async fn stream_completion(
    state: AppState,
    model: String,
    task: GenerationTask,
    opened: bool,
    permit: tokio::sync::OwnedSemaphorePermit,
    inflight: InFlightGuard,
    include_usage: bool,
    tool_choice: Option<serde_json::Value>,
    tools_present: bool,
) -> axum::response::Response {
    let task_id = task.task_id.clone();
    // Captured before `task` moves into `generate` below — arms the tool-call
    // scan the same way the non-streaming path does (see `tool_call_scan_text`).
    let enable_thinking = task.enable_thinking;
    let _ = SystemTime::now();
    // Reasoning split, as on the non-streaming path: counted whenever thinking
    // is on, sent as `reasoning_content` unless `--reasoning-format none`.
    let counter = ReasoningCounter::new(enable_thinking, opened);
    let split_out = enable_thinking && state.reasoning_format == ReasoningFormat::ReasoningContent;

    let chunk_stream = match state.runner.generate_async(task).await {
        Ok(s) => s,
        Err(err) => {
            warn!(error = %err, "ov-stream: generate failed");
            return engine_error_response(err);
        }
    };
    // Tools present and not disabled: content streams as the splitter
    // releases it; whether the reply is a tool call is decided at the final
    // chunk, on the same text and parse as the non-streaming path.
    let tools_active =
        tools_present && tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
    if tools_active {
        let tool_stream = ToolStream {
            chunks: StreamWithPermit {
                inner: chunk_stream,
                _permit: permit,
                _inflight: inflight,
            },
            marker: state.marker_dialect.clone().map(MarkerFilter::new),
            // Split: built at the first answer text (see `next_frame`).
            splitter: (!split_out).then(|| ToolStreamSplitter::new(enable_thinking)),
            counter,
            split_out,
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
        let body = stream::unfold(tool_stream, |mut s| async move {
            let frame = s.next_frame().await?;
            Some((Ok::<Bytes, std::convert::Infallible>(frame), s))
        });
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", "no")
            .body(Body::from_stream(body))
            .unwrap()
            .into_response();
    }
    // Clone the counter handle for per-chunk token accounting in the
    // formatter closure below.
    let stats = state.stats.clone();
    // Per-request token tallies for the OpenAI `stream_options.include_usage`
    // final chunk (the global `stats.tokens_total` is cross-request). The
    // `final_*` handles are read by the trailing usage frame after the body
    // stream drains; the per-chunk closure gets the originals.
    let usage_completion = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let usage_prompt = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let usage_finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let final_finished = usage_finished.clone();
    let final_completion = usage_completion.clone();
    let final_prompt = usage_prompt.clone();
    let usage_model = model.clone();
    let usage_task_id = task_id.clone();
    // Move the permit + in-flight guard into the stream so they're released
    // only when the body is dropped (client disconnect or final chunk).
    let permit_carrier = StreamWithPermit {
        inner: chunk_stream,
        _permit: permit,
        _inflight: inflight,
    };
    // Format each chunk as a raw SSE frame `data: <json>\n\n` and send
    // it as a one-byte-shy-of-MTU frame via `Body::from_stream`.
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
    // per-token chunk on the wire as a separate ~220 B packet).
    let text_state = Arc::new(std::sync::Mutex::new(StreamText {
        marker: state.marker_dialect.clone().map(MarkerFilter::new),
        counter,
        settled: false,
        held_tokens: 0,
    }));
    let final_text_state = text_state.clone();
    let body_stream = permit_carrier
        .then(move |chunk| {
            let model = model.clone();
            let task_id = task_id.clone();
            let stats = stats.clone();
            let usage_completion = usage_completion.clone();
            let usage_prompt = usage_prompt.clone();
            let usage_finished = usage_finished.clone();
            let text_state = text_state.clone();
            async move {
                // Publish real per-chunk counts live; authoritative-only
                // engines reconcile their full model count at completion.
                if chunk.is_progress() {
                    return Ok::<Bytes, std::convert::Infallible>(Bytes::new());
                }
                if chunk.error.is_none() {
                    record_stream_tokens(&chunk, &stats, &usage_completion);
                    if chunk.is_final {
                        usage_prompt
                            .store(chunk.prompt_tokens.unwrap_or(0), Ordering::Relaxed);
                        usage_finished.store(chunk.finish_reason != Some(cascadia_types::FinishReason::Cancelled), Ordering::Relaxed);
                    }
                }
                // A failed task carries `error` on its final chunk. The 200
                // headers are already on the wire by the time the body
                // streams, so unlike the non-streaming path we cannot
                // downgrade to a 5xx here. Surface the failure as an explicit
                // SSE error event instead of a silent empty delta + [DONE].
                if let Some(reason) = &chunk.error {
                    warn!(task = %task_id, reason = %reason, "engine failed task mid-stream; emitting SSE error");
                    // Nothing held is sent after the error event.
                    text_state.lock().unwrap().settled = true;
                    let payload = serde_json::json!({
                        "id": task_id,
                        "object": "error",
                        "error": { "message": reason, "type": "engine_error" },
                    });
                    tokio::task::yield_now().await;
                    return Ok::<Bytes, std::convert::Infallible>(Bytes::from(format!("data: {payload}\n\n")));
                }
                // Custom (non-OpenAI) `n_tokens` field: how many model
                // tokens this chunk carries. Spec-decode emits 1..=K+1
                // tokens per chunk; downstream tok/s would be wrong if
                // it counted chunks. Standard clients ignore unknown
                // fields; our orchestrator reads it.
                // Special-token framing (Inkling) → textual delimiters, same
                // translation as the non-streaming path; withheld text (a
                // tool call's name/JSON) surfaces on the closing marker.
                let (reasoning, text, n_tokens) = {
                    let mut text_state = text_state.lock().unwrap();
                    let (reasoning, text) = text_state.route(&chunk, split_out);
                    // While the split holds text back (a partial tag), a
                    // step that releases nothing sends no frame: an empty
                    // `content` frame would sit in the middle of the
                    // reasoning. Its tokens ride the next frame.
                    text_state.held_tokens += chunk.token_count();
                    if split_out && !chunk.is_final && reasoning.is_empty() && text.is_empty() {
                        return Ok::<Bytes, std::convert::Infallible>(Bytes::new());
                    }
                    let n_tokens = std::mem::take(&mut text_state.held_tokens);
                    (reasoning, text, n_tokens)
                };
                let finish_reason = chunk
                    .is_final
                    .then(|| chunk.finish_reason.map(|f| f.as_openai_str()).unwrap_or("stop"));
                let line = content_frame(
                    &task_id,
                    &model,
                    &reasoning,
                    &text,
                    n_tokens,
                    chunk.completion_tokens,
                    finish_reason,
                );
                // Yield between chunks so the body-sink task can drain
                // this frame to TCP. cascadia_runner::ChunkStream::poll_next
                // calls engine.step() inside a parking_lot::Mutex, which
                // blocks the tokio worker for ~80 ms per chunk without
                // yielding. Without an explicit yield here, tokio's
                // cooperative scheduling lets this task hog its worker
                // for ~1 s at a time, and the per-chunk body writes
                // accumulate in Hyper's buffer and flush as one ~3500 B
                // burst — visible in the demo as 16 tokens at once
                // every ~1 s. Yielding here lets the body sink run
                // between chunks so each frame goes to TCP individually.
                tokio::task::yield_now().await;
                Ok::<Bytes, std::convert::Infallible>(Bytes::from(line))
            }
        })
        .chain(stream::once(async move {
            // OpenAI: when stream_options.include_usage is set, emit one final
            // chunk with empty `choices` carrying `usage`, just before [DONE].
            // Combined into a single HTTP frame with [DONE] (SSE events are
            // delimited by \n\n regardless of HTTP chunk boundaries).
            let mut out = String::new();
            // Ended without a final chunk (cancelled): send what the split
            // still holds instead of dropping it, as the tool stream does.
            let (reasoning, text, n_tokens) = {
                let mut text_state = final_text_state.lock().unwrap();
                let (reasoning, text) = text_state.settle(split_out);
                (reasoning, text, std::mem::take(&mut text_state.held_tokens))
            };
            if !reasoning.is_empty() || !text.is_empty() {
                out.push_str(&content_frame(
                    &usage_task_id,
                    &usage_model,
                    &reasoning,
                    &text,
                    n_tokens,
                    None,
                    None,
                ));
            }
            if include_usage && final_finished.load(Ordering::Relaxed) {
                let prompt = final_prompt.load(Ordering::Relaxed);
                let completion = final_completion.load(Ordering::Relaxed);
                let mut usage = serde_json::json!({
                    "id": usage_task_id,
                    "object": "chat.completion.chunk",
                    "created": now_unix(),
                    "model": usage_model,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt,
                        "completion_tokens": completion,
                        "total_tokens": prompt + completion,
                    },
                });
                add_reasoning_details(
                    &mut usage["usage"],
                    &final_text_state.lock().unwrap().counter,
                    completion,
                );
                out.push_str(&format!("data: {usage}\n\n"));
            }
            out.push_str("data: [DONE]\n\n");
            Ok::<Bytes, std::convert::Infallible>(Bytes::from(out))
        }));

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(body_stream))
        .unwrap()
        .into_response()
}

/// Wraps a [`cascadia_runner::ChunkStream`] so it carries its concurrency
/// permit and the permit is released when the stream is dropped (which
/// happens on client disconnect — axum drops the SSE response).
struct StreamWithPermit {
    inner: cascadia_runner::ChunkStream,
    _permit: tokio::sync::OwnedSemaphorePermit,
    /// Decrements `requests_in_flight` when the stream body is dropped.
    _inflight: InFlightGuard,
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

/// Body state of a tools-active chat stream. Owns the permit + in-flight
/// guard through `chunks`, so dropping the body (client disconnect) releases
/// both and cancels the engine task, exactly like the plain stream.
struct ToolStream {
    chunks: StreamWithPermit,
    marker: Option<MarkerFilter>,
    /// Fed the answer text only. With the reasoning split it is built at the
    /// first answer text, once the split knows whether it consumed a
    /// `</think>` (same scan rule as the non-streaming path).
    splitter: Option<ToolStreamSplitter>,
    counter: ReasoningCounter,
    /// Reasoning goes out as `reasoning_content` (thinking on, format not
    /// `none`); otherwise the counter only counts.
    split_out: bool,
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
            let Some(chunk) = self.chunks.next().await else {
                // Ended without a final chunk (cancelled): settle what is
                // held instead of dropping it.
                self.phase = ToolStreamPhase::Tail;
                let (reasoning, answer) = self.route("", 0, true);
                return Some(self.close_choice(&reasoning, &answer, None, "stop"));
            };
            // Progress chunks carry nothing to send or count.
            if chunk.is_progress() {
                continue;
            }
            // The 200 headers are already on the wire: surface the failure
            // as an SSE error event. No tool_calls or usage follow it.
            if let Some(reason) = &chunk.error {
                warn!(task = %self.task_id, reason = %reason, "engine failed tool task mid-stream; SSE error");
                self.phase = ToolStreamPhase::Tail;
                let payload = serde_json::json!({
                    "id": self.task_id,
                    "object": "error",
                    "error": { "message": reason, "type": "engine_error" },
                });
                tokio::task::yield_now().await;
                return Some(Bytes::from(format!("data: {payload}\n\n")));
            }
            record_stream_tokens(&chunk, &self.stats, &self.completion);
            self.held_tokens += chunk.token_count();
            let translated = self.marker.as_mut().map(|f| {
                let mut t = f.feed(&chunk);
                if chunk.is_final {
                    t.push_str(&f.finish());
                }
                t
            });
            let text = translated.as_deref().unwrap_or(&chunk.text);
            let (reasoning, answer) = self.route(text, chunk.token_count(), chunk.is_final);
            let frame = if chunk.is_final {
                self.prompt_tokens = chunk.prompt_tokens.unwrap_or(0);
                self.finished =
                    chunk.finish_reason != Some(cascadia_types::FinishReason::Cancelled);
                self.phase = ToolStreamPhase::Tail;
                let reason = chunk
                    .finish_reason
                    .map(|f| f.as_openai_str())
                    .unwrap_or("stop");
                Some(self.close_choice(&reasoning, &answer, chunk.completion_tokens, reason))
            } else {
                let content = if answer.is_empty() {
                    ""
                } else {
                    let thinking = !self.counter.consumed_close();
                    self.splitter
                        .get_or_insert_with(|| ToolStreamSplitter::new(thinking))
                        .feed(&answer)
                };
                if content.is_empty() && reasoning.is_empty() {
                    None
                } else {
                    let n_tokens = std::mem::take(&mut self.held_tokens);
                    Some(Bytes::from(content_frame(
                        &self.task_id,
                        &self.model,
                        &reasoning,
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

    /// Route one chunk's text: `(reasoning, answer)`, or with no split to
    /// send, no reasoning and the whole text. `last` settles the split.
    fn route(&mut self, text: &str, tokens: u32, last: bool) -> (String, String) {
        let (mut reasoning, mut answer) = self.counter.feed(text, tokens);
        if last {
            let (r, a) = self.counter.finish();
            reasoning.push_str(&r);
            answer.push_str(&a);
        }
        if self.split_out {
            (reasoning, answer)
        } else {
            (String::new(), text.to_owned())
        }
    }

    /// Close the choice: the rest as content with the engine's
    /// finish_reason, or the still-releasable content, one indexed
    /// tool_calls delta, and a `tool_calls` finish. `reasoning` (the split's
    /// last reasoning text) rides the first frame.
    fn close_choice(
        &mut self,
        reasoning: &str,
        text: &str,
        completion_tokens: Option<u32>,
        finish_reason: &str,
    ) -> Bytes {
        let n_tokens = std::mem::take(&mut self.held_tokens);
        let (task_id, model) = (&self.task_id, &self.model);
        let thinking = !self.counter.consumed_close();
        let splitter = self
            .splitter
            .get_or_insert_with(|| ToolStreamSplitter::new(thinking));
        let out = match splitter.finish(text) {
            ToolStreamEnd::Content(content) => content_frame(
                task_id,
                model,
                reasoning,
                content,
                n_tokens,
                completion_tokens,
                Some(finish_reason),
            ),
            ToolStreamEnd::ToolCalls { content, calls } => {
                // The held tokens are the call's: they ride the tool_calls
                // delta, so each model token is counted in exactly one frame.
                let mut out = String::new();
                if !content.is_empty() || !reasoning.is_empty() {
                    out.push_str(&content_frame(
                        task_id, model, reasoning, content, 0, None, None,
                    ));
                }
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
                let delta = serde_json::json!({
                    "id": task_id, "object": "chat.completion.chunk",
                    "created": now_unix(), "model": model,
                    "n_tokens": n_tokens, "completion_tokens": completion_tokens,
                    "choices": [{ "index": 0,
                        "delta": { "role": "assistant", "tool_calls": tool_calls },
                        "finish_reason": serde_json::Value::Null }],
                });
                let finish = serde_json::json!({
                    "id": task_id, "object": "chat.completion.chunk",
                    "created": now_unix(), "model": model,
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }],
                });
                out.push_str(&format!("data: {delta}\n\ndata: {finish}\n\n"));
                out
            }
        };
        Bytes::from(out)
    }

    /// OpenAI `include_usage` frame (successful completions only) + `[DONE]`.
    fn tail(&self) -> Bytes {
        let mut out = String::new();
        if self.include_usage && self.finished {
            let completion = self.completion.load(Ordering::Relaxed);
            let mut usage = serde_json::json!({
                "id": self.task_id, "object": "chat.completion.chunk",
                "created": now_unix(), "model": self.model, "choices": [],
                "usage": {
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": completion,
                    "total_tokens": self.prompt_tokens + completion,
                },
            });
            add_reasoning_details(&mut usage["usage"], &self.counter, completion);
            out.push_str(&format!("data: {usage}\n\n"));
        }
        out.push_str("data: [DONE]\n\n");
        Bytes::from(out)
    }
}

/// Text state of a plain chat stream: the marker translation and the
/// reasoning split, shared by the per-chunk formatter and the usage frame.
struct StreamText {
    marker: Option<MarkerFilter>,
    counter: ReasoningCounter,
    /// A final chunk (or an error) arrived: nothing is held any more.
    settled: bool,
    /// Model tokens of skipped steps, not yet reported in a frame's
    /// `n_tokens`.
    held_tokens: u32,
}

impl StreamText {
    /// One chunk's `(reasoning, content)`: split when `split_out`, else no
    /// reasoning and the whole translated text (still counted).
    fn route(&mut self, chunk: &cascadia_types::Chunk, split_out: bool) -> (String, String) {
        self.settled |= chunk.is_final;
        let text = match self.marker.as_mut() {
            Some(f) => {
                let mut t = f.feed(chunk);
                if chunk.is_final {
                    t.push_str(&f.finish());
                }
                t
            }
            None => chunk.text.clone(),
        };
        let (mut reasoning, mut answer) = self.counter.feed(&text, chunk.token_count());
        if chunk.is_final {
            let (r, a) = self.counter.finish();
            reasoning.push_str(&r);
            answer.push_str(&a);
        }
        if split_out {
            (reasoning, answer)
        } else {
            (String::new(), text)
        }
    }

    /// The text still held when the stream ended without a final chunk,
    /// routed like [`StreamText::route`]; empty once settled.
    fn settle(&mut self, split_out: bool) -> (String, String) {
        if std::mem::replace(&mut self.settled, true) {
            return (String::new(), String::new());
        }
        let text = self
            .marker
            .as_mut()
            .map(MarkerFilter::finish)
            .unwrap_or_default();
        let (mut reasoning, mut answer) = self.counter.feed(&text, 0);
        let (r, a) = self.counter.finish();
        reasoning.push_str(&r);
        answer.push_str(&a);
        if split_out {
            (reasoning, answer)
        } else {
            (String::new(), text)
        }
    }
}

/// A stream frame's delta: `reasoning_content` only when there is some,
/// `content` when there is some or no reasoning (so a frame without
/// reasoning keeps its shape, empty `content` included).
fn stream_delta(reasoning: &str, content: &str) -> serde_json::Value {
    let mut delta = serde_json::json!({ "role": "assistant" });
    if !reasoning.is_empty() {
        delta["reasoning_content"] = reasoning.into();
    }
    if !content.is_empty() || reasoning.is_empty() {
        delta["content"] = content.into();
    }
    delta
}

/// Add `completion_tokens_details` to a stream's usage object when the
/// reply had a reasoning block.
fn add_reasoning_details(
    usage: &mut serde_json::Value,
    counter: &ReasoningCounter,
    completion: u32,
) {
    if counter.saw_reasoning() {
        usage["completion_tokens_details"] = serde_json::json!(CompletionTokensDetails {
            reasoning_tokens: counter.reasoning_tokens(completion),
        });
    }
}

/// One chunk's `chat.completion.chunk` frames, in the plain stream's shape.
///
/// Reasoning and content never share a delta: some clients (AnythingLLM)
/// drop a frame's content once they see `reasoning_content`, and close
/// their reasoning block only on a frame with content and no reasoning.
/// With both, a reasoning-only frame (`n_tokens` 0, no finish) goes first
/// and the content frame carries the tokens and the finish, so per-frame
/// token sums are unchanged.
///
/// A reasoning frame never carries `finish_reason` either: AnythingLLM
/// skips every reasoning frame before its finish check, so a stream that
/// finished on one would never complete. Reasoning with a finish and no
/// content goes out as a reasoning-only frame, then an empty-content
/// closing frame with the tokens and the finish.
fn content_frame(
    task_id: &str,
    model: &str,
    reasoning: &str,
    content: &str,
    n_tokens: u32,
    completion_tokens: Option<u32>,
    finish_reason: Option<&str>,
) -> String {
    if !reasoning.is_empty() && (!content.is_empty() || finish_reason.is_some()) {
        let mut out = content_frame(task_id, model, reasoning, "", 0, None, None);
        out.push_str(&content_frame(
            task_id,
            model,
            "",
            content,
            n_tokens,
            completion_tokens,
            finish_reason,
        ));
        return out;
    }
    let payload = serde_json::json!({
        "id": task_id,
        "object": "chat.completion.chunk",
        "created": now_unix(),
        "model": model,
        "n_tokens": n_tokens,
        "completion_tokens": completion_tokens,
        "choices": [{
            "index": 0,
            "delta": stream_delta(reasoning, content),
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
            reasoning_content: None,
        }
    }

    fn msg_with_reasoning(role: &str, content: &str, reasoning: &str) -> ChatMessage {
        ChatMessage {
            reasoning_content: Some(reasoning.into()),
            ..msg(role, content)
        }
    }

    /// Render `msgs` through `tpl` with the production chat env, surfacing any
    /// render error instead of falling back to the legacy formatter.
    fn render_test_template(tpl: &str, msgs: &[ChatMessage]) -> String {
        let env = build_chat_env(tpl).expect("template parses");
        render_with_chat_env(&env, msgs, "", "", true, None, None).expect("template renders")
    }

    /// Qwen3-8B's chat template, as shipped in its `tokenizer_config.json`.
    const QWEN3_TEMPLATE: &str = include_str!("../tests/fixtures/qwen3-8b-chat-template.jinja");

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

    /// An embedded caller (one that holds a [`ChatPromptRenderer`], not the
    /// server's `AppState`) can hand the template `preserve_thinking`: set, the
    /// template sees that value; unset, it stays undefined and the render is
    /// [`ChatPromptRenderer::render_with_effort`]'s.
    #[test]
    fn renderer_passes_preserve_thinking_to_the_template() {
        let cfg = ChatTemplateConfig {
            template: Some(
                "{% for m in messages %}{{ m.content }}{% endfor %}\
                 |{% if preserve_thinking is defined %}{{ preserve_thinking }}\
                 {% else %}undefined{% endif %}"
                    .into(),
            ),
            bos_token: None,
            eos_token: None,
        };
        let r = ChatPromptRenderer::new(&cfg);
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        let with = |p| r.render_with_kwargs(&msgs, None, true, None, p).unwrap();
        assert_eq!(with(Some(true)), "hi|true");
        assert_eq!(with(Some(false)), "hi|false");
        assert_eq!(with(None), "hi|undefined");
        assert_eq!(
            with(None),
            r.render_with_effort(&msgs, None, true, None).unwrap()
        );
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
        let mut runner = Runner::new(Box::new(MockBuilder::new()));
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
        let mut runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                template: Some(
                    "{% if tools %}{{ tools | tojson }}{% endif %}\
                     {% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
                        .into(),
                ),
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
                // A reply that reasons adds `completion_tokens_details`; this test is
                // about the totals.
                request["enable_thinking"] = serde_json::json!(false);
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
        let mut runner = Runner::new(Box::new(MockBuilder::new()));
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
            reasoning_content: None,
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
            reasoning_content: None,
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
            reasoning_content: None,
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
            reasoning_content: None,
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
            reasoning_content: None,
            tool_calls: None,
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
            reasoning_content: None,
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
            reasoning_content: None,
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
            reasoning_content: None,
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
            reasoning_content: None,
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
            reasoning_content: None,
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

    /// A one-user-message request with `extra` merged into its body.
    fn with_extra(extra: serde_json::Value) -> ChatCompletionRequest {
        let mut v = serde_json::json!({ "messages": [{"role": "user", "content": "hi"}] });
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        chat_request(v)
    }

    #[test]
    fn vendor_switches_turn_thinking_off_and_on() {
        use serde_json::json;
        let off = [
            json!({"thinking": {"type": "disabled"}}),
            json!({"reasoning": {"enabled": false}}),
            json!({"reasoning": {"effort": "none"}}),
        ];
        for extra in off {
            assert!(
                !with_extra(extra.clone()).effective_enable_thinking(),
                "{extra}"
            );
        }
        let on = [
            json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
            json!({"reasoning": {"enabled": true, "effort": "none"}}),
        ];
        for extra in on {
            assert!(
                with_extra(extra.clone()).effective_enable_thinking(),
                "{extra}"
            );
        }
    }

    #[test]
    fn explicit_toggles_outrank_vendor_switches() {
        use serde_json::json;
        assert!(
            with_extra(json!({"enable_thinking": true, "thinking": {"type": "disabled"}}))
                .effective_enable_thinking()
        );
        assert!(!with_extra(json!({
            "chat_template_kwargs": {"enable_thinking": false},
            "reasoning": {"enabled": true}
        }))
        .effective_enable_thinking());
    }

    #[test]
    fn reasoning_effort_object_reaches_the_effort_mapping_and_top_level_wins() {
        use serde_json::json;
        assert_eq!(
            with_extra(json!({"reasoning": {"effort": "max"}})).effective_reasoning_effort(),
            "max"
        );
        assert_eq!(
            with_extra(json!({"reasoning_effort": "low", "reasoning": {"effort": "max"}}))
                .effective_reasoning_effort(),
            "high"
        );
    }

    #[test]
    fn odd_vendor_shapes_are_ignored_not_rejected() {
        use serde_json::json;
        for extra in [
            json!({"reasoning": "high"}),
            json!({"thinking": true}),
            json!({"thinking": {"type": "adaptive"}}),
            json!({"reasoning": {"effort": 7}}),
            json!({"reasoning": {"exclude": true}, "thinking": {"type": "enabled", "budget_tokens": 1024}}),
        ] {
            assert!(
                with_extra(extra.clone()).effective_enable_thinking(),
                "{extra}"
            );
        }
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

    #[test]
    fn replayed_reasoning_is_accepted_under_both_names() {
        let r = chat_request(
            serde_json::json!({"messages":[{"role":"user","content":"q"},
            {"role":"assistant","content":"a","reasoning_content":"r1"},
            {"role":"assistant","content":"b","reasoning":"r2"},
            {"role":"assistant","content":"c","reasoning_content":"r3","reasoning":"other"},
            {"role":"assistant","content":"d","reasoning":{"summary":[]}}]}),
        );
        let got: Vec<_> = r
            .messages
            .iter()
            .map(|m| m.reasoning_content.clone())
            .collect();
        assert_eq!(
            got,
            vec![
                None,
                Some("r1".into()),
                Some("r2".into()),
                Some("r3".into()),
                None
            ]
        );
    }

    #[test]
    fn null_or_blank_replayed_reasoning_is_none() {
        let r = chat_request(serde_json::json!({"messages":[
            {"role":"assistant","content":"a","reasoning_content":null},
            {"role":"assistant","content":"b","reasoning_content":""},
            {"role":"assistant","content":"c","reasoning_content":"  \n"},
            {"role":"assistant","content":"d","reasoning":null},
            {"role":"assistant","content":"e","reasoning":""},
            {"role":"assistant","content":"f","reasoning_content":42},
            {"role":"assistant","content":"g","reasoning_content":"","reasoning":"fallback"}]}));
        let got: Vec<_> = r
            .messages
            .iter()
            .map(|m| m.reasoning_content.clone())
            .collect();
        assert_eq!(
            got,
            vec![None, None, None, None, None, None, Some("fallback".into())]
        );
    }

    #[test]
    fn template_sees_reasoning_content_on_assistant_turns() {
        // Qwen3's history branch: `{% if message.reasoning_content is string %}` renders it.
        let tpl = "{% for m in messages %}{% if m.reasoning_content is string %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}|{% endfor %}";
        let out = render_test_template(
            tpl,
            &[
                msg("user", "q"),
                msg_with_reasoning("assistant", "a", "why"),
            ],
        );
        assert_eq!(out, "q|<think>why</think>a|");
    }

    #[test]
    fn absent_reasoning_content_is_undefined_to_the_template() {
        let tpl = "{% for m in messages %}{{ m.reasoning_content is defined }}|{% endfor %}";
        let out = render_test_template(tpl, &[msg("assistant", "a")]);
        assert_eq!(out, "false|");
    }

    #[test]
    fn qwen3_renders_replayed_reasoning_inside_the_current_tool_loop() {
        let call = ToolCall {
            id: "call_1".into(),
            r#type: "function".into(),
            function: FunctionCall {
                name: "get_weather".into(),
                arguments: "{\"city\":\"Paris\"}".into(),
            },
        };
        let assistant = |reasoning: Option<&str>| ChatMessage {
            tool_calls: Some(vec![call.clone()]),
            reasoning_content: reasoning.map(str::to_owned),
            ..msg("assistant", "")
        };
        let tool = ChatMessage {
            tool_call_id: Some("call_1".into()),
            ..msg("tool", "18C")
        };
        let with = render_test_template(
            QWEN3_TEMPLATE,
            &[
                msg("user", "weather in Paris?"),
                assistant(Some("I should call the tool.")),
                tool.clone(),
            ],
        );
        assert!(
            with.contains(
                "<|im_start|>assistant\n<think>\nI should call the tool.\n</think>\n\n\
                 <tool_call>\n{\"name\": \"get_weather\""
            ),
            "replayed reasoning missing from the tool loop: {with}"
        );
        let without = render_test_template(
            QWEN3_TEMPLATE,
            &[msg("user", "weather in Paris?"), assistant(None), tool],
        );
        assert!(
            !without.contains("<think>"),
            "no reasoning sent, none rendered: {without}"
        );
    }

    /// A malformed message names the public type, as before the loose
    /// reasoning reader was added.
    #[test]
    fn malformed_message_error_names_chat_message() {
        let err = serde_json::from_value::<ChatMessage>(serde_json::json!(5)).unwrap_err();
        assert!(err.to_string().contains("struct ChatMessage"), "{err}");
    }

    /// The other half of the template's rule: reasoning replayed on an
    /// assistant turn before the last user message is dropped from the prompt.
    #[test]
    fn qwen3_drops_replayed_reasoning_before_the_last_user_message() {
        let earlier = ChatMessage {
            reasoning_content: Some("OLD-REASONING".into()),
            ..msg("assistant", "4")
        };
        let out = render_test_template(
            QWEN3_TEMPLATE,
            &[msg("user", "2+2?"), earlier, msg("user", "and 3+3?")],
        );
        assert!(!out.contains("OLD-REASONING"), "{out}");
        assert!(out.contains("<|im_start|>assistant\n4<|im_end|>"), "{out}");
    }

    #[test]
    fn reasoning_on_a_user_turn_leaves_its_render_unchanged() {
        let plain = render_test_template(QWEN3_TEMPLATE, &[msg("user", "q")]);
        let with = render_test_template(QWEN3_TEMPLATE, &[msg_with_reasoning("user", "q", "r")]);
        assert_eq!(plain, with);
    }

    /// Replayed reasoning reaches the template on assistant turns only, as
    /// it reaches an engine's own template (`chat_turns`).
    #[test]
    fn template_sees_replayed_reasoning_on_assistant_turns_only() {
        let t = "{% for m in messages %}{{ m.role }}={% if m.reasoning_content is defined %}\
                 {{ m.reasoning_content }}{% else %}-{% endif %};{% endfor %}";
        let out = render_test_template(
            t,
            &[
                msg_with_reasoning("system", "s", "rs"),
                msg_with_reasoning("user", "q", "ru"),
                msg_with_reasoning("assistant", "a", "ra"),
                msg_with_reasoning("tool", "t", "rt"),
            ],
        );
        assert_eq!(out, "system=-;user=-;assistant=ra;tool=-;");
    }

    #[tokio::test]
    async fn reasoning_on_a_user_turn_is_accepted() {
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
                template: Some(QWEN3_TEMPLATE.into()),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let payload = serde_json::json!({
            "model": "mock-model",
            "max_tokens": 4,
            "messages": [{"role":"user","content":"hi","reasoning_content":"stray"}],
        });
        let (status, body) = post_chat(app, payload).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    #[test]
    fn chat_turns_forward_replayed_reasoning() {
        let req = chat_request(serde_json::json!({"messages":[
            {"role":"user","content":"q"},
            {"role":"assistant","content":"a","reasoning_content":"why"}]}));
        let turns = chat_turns(&req);
        assert_eq!(turns[0].reasoning_content, None);
        assert_eq!(turns[1].reasoning_content.as_deref(), Some("why"));
    }

    /// Only an assistant turn's reasoning reaches an engine that applies its
    /// own template (llama-server): templates read it on assistant turns only,
    /// and a server need not accept it anywhere else.
    #[test]
    fn chat_turns_forward_replayed_reasoning_on_assistant_turns_only() {
        let req = chat_request(serde_json::json!({"messages":[
            {"role":"system","content":"s","reasoning_content":"r0"},
            {"role":"user","content":"q","reasoning_content":"r1"},
            {"role":"assistant","content":"a","reasoning_content":"r2"},
            {"role":"tool","tool_call_id":"c","content":"t","reasoning_content":"r3"}]}));
        let got: Vec<_> = chat_turns(&req)
            .into_iter()
            .map(|t| t.reasoning_content)
            .collect();
        assert_eq!(got, vec![None, None, Some("r2".into()), None]);
    }

    #[tokio::test]
    async fn replayed_reasoning_counts_toward_the_prompt_byte_limit() {
        // Roles-only template keeps the rendered prompt tiny; only the
        // replayed reasoning pushes the messages over the limit.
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
            chat_template: ChatTemplateConfig {
                template: Some("{% for m in messages %}{{ m.role }}\n{% endfor %}".into()),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let payload = serde_json::json!({
            "model": "mock-model",
            "messages": [
                {"role":"user","content":"hi"},
                {"role":"assistant","content":"a","reasoning_content": "x".repeat(4096)},
                {"role":"user","content":"more"},
            ],
        });
        let (status, body) = post_chat(app, payload).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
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

    /// End to end over HTTP: the `reasoning` and `thinking` objects other
    /// vendors' clients send reach the template — `reasoning.effort` as the
    /// caller's word, `thinking.type: "disabled"` as thinking off. The mock
    /// engine echoes the prompt, so the completion text is the rendered prompt.
    #[tokio::test]
    async fn http_vendor_reasoning_and_thinking_objects_reach_the_template() {
        const T: &str = "effort={{ reasoning_effort | default('unset') }} \
{%- if enable_thinking is not defined %} thinking=default\
{%- elif enable_thinking %} thinking=on{% else %} thinking=off{% endif %}";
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
            app.clone(),
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning": {"effort": "max", "exclude": true},
                "stream": false,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body: {v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        // No switch: `enable_thinking` stays undefined (the template's default).
        assert_eq!(content.trim(), "effort=max thinking=default");

        let (status, v) = post_chat(
            app.clone(),
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "disabled", "budget_tokens": 1024},
                "stream": false,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body: {v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(
            content.trim().ends_with("thinking=off"),
            "thinking.type disabled must render the thinking-off branch: {content}"
        );

        // An explicit on-switch of any kind beats "none" on a template that
        // speaks effort words: thinking stays on and the template gets the
        // mapped word, not the off word.
        for switch in [
            serde_json::json!({"thinking": {"type": "enabled"}}),
            serde_json::json!({"chat_template_kwargs": {"enable_thinking": true}}),
            serde_json::json!({"reasoning": {"enabled": true}}),
        ] {
            let mut body = serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none",
                "stream": false,
            });
            body.as_object_mut()
                .unwrap()
                .extend(switch.as_object().unwrap().clone());
            let (status, v) = post_chat(app.clone(), body).await;
            assert_eq!(status, StatusCode::OK, "body: {v}");
            let content = v["choices"][0]["message"]["content"].as_str().unwrap();
            assert_eq!(
                content.trim(),
                "effort=high thinking=on",
                "switch: {switch}"
            );
        }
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
                ..Default::default()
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

    /// A template whose generation prompt ends in `<think>\n` (R1-distill,
    /// Qwen3.5-style) starts the reply inside reasoning: the probe says so.
    #[test]
    fn think_probe_sees_a_generation_prompt_that_opens_think() {
        const T: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}\
{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}";
        let env = build_chat_env(T).unwrap();
        assert!(template_opens_think(&env, "", ""));
    }

    /// Probed without `enable_thinking`, an R1-style template still opens
    /// `<think>`; one that opens it only on the switch does not.
    #[test]
    fn unswitched_think_probe_follows_the_template_default() {
        let always = build_chat_env(OPENS_THINK_TEMPLATE).unwrap();
        assert!(template_opens_think(&always, "", ""));
        assert!(template_opens_think_unswitched(&always, "", ""));
        let switched = build_chat_env(SWITCHED_THINK_TEMPLATE).unwrap();
        assert!(template_opens_think(&switched, "", ""));
        assert!(!template_opens_think_unswitched(&switched, "", ""));
        let qwen3 = build_chat_env(QWEN3_TEMPLATE).unwrap();
        assert!(!template_opens_think_unswitched(&qwen3, "", ""));
    }

    /// The unswitched probe leaves `tools` undefined, as GenAI renders a raw
    /// prompt (it sets `tools` only when a request sends some), so a template
    /// that opens `<think>` only when `tools is defined` does not open it
    /// there. The switched probe keeps the API's own context, where `tools`
    /// is always set (`none` without tools).
    #[test]
    fn unswitched_think_probe_leaves_tools_undefined() {
        let env = build_chat_env(
            "{% for m in messages %}{{ m.content }}{% endfor %}\
             {% if add_generation_prompt %}{% if tools is defined %}<think>\n{% endif %}{% endif %}",
        )
        .unwrap();
        assert!(!template_opens_think_unswitched(&env, "", ""));
        assert!(template_opens_think(&env, "", ""));
    }

    /// Qwen3-8B's generation prompt stops at `<|im_start|>assistant\n`: the
    /// model writes `<think>` itself, so the probe says no.
    #[test]
    fn think_probe_is_false_when_the_model_opens_the_tag() {
        let env = build_chat_env(QWEN3_TEMPLATE).unwrap();
        assert!(!template_opens_think(&env, "", ""));
    }

    /// Where the opened `<think>` is read from: the API's own render, or the
    /// load-time probe when the engine renders the prompt itself; never when
    /// the engine sends its reasoning as `<think>…</think>` text.
    #[test]
    fn opens_think_reads_the_prompt_or_the_probe() {
        let opened = GenerationTask::new("t", "<|im_start|>assistant\n<think>\n");
        let closed = GenerationTask::new("t", "<|im_start|>assistant\n");
        // API rendered the prompt (ov-genai included, thinking on or off):
        // read it, ignore the probe.
        assert!(opens_think(false, false, false, false, true, &opened));
        assert!(!opens_think(false, false, true, true, true, &closed));
        // The engine renders (sycl-llama): the probe stands in.
        assert!(opens_think(true, false, true, true, true, &closed));
        assert!(!opens_think(true, false, false, false, true, &opened));
        // ...the probe rendered with thinking on, never the unswitched one,
        // even when the engine would also wrap a raw prompt.
        assert!(opens_think(true, false, true, false, false, &closed));
        assert!(!opens_think(true, false, false, true, false, &opened));
        assert!(opens_think(true, true, true, false, false, &closed));
        assert!(!opens_think(true, true, false, true, false, &opened));
        // Reasoning folded in as text: the engine sends its own `<think>`.
        let folded = |prompt: &str| GenerationTask {
            reasoning_as_text: true,
            ..GenerationTask::new("t", prompt)
        };
        assert!(!opens_think(
            true,
            false,
            true,
            true,
            true,
            &folded("<think>\n")
        ));
        assert!(!opens_think(
            false,
            false,
            true,
            true,
            true,
            &folded("<think>\n")
        ));
        // No template rendered the prompt (none loaded, or the legacy
        // fallback after a render error): the user's own text, never opened.
        assert!(!opens_think(false, false, false, false, false, &opened));
        assert!(!opens_think(false, false, true, true, false, &opened));
        // The engine wraps untemplated text in the model's template
        // (ov-genai): the probe without the thinking switch decides; a
        // templated prompt is still read.
        assert!(opens_think(false, true, false, true, false, &closed));
        assert!(!opens_think(false, true, true, false, false, &opened));
        assert!(opens_think(false, true, true, true, false, &closed));
        assert!(!opens_think(false, true, false, false, false, &opened));
        assert!(!opens_think(false, true, true, true, true, &closed));
        assert!(opens_think(false, true, false, false, true, &opened));
        // The engine renders: the probe still decides.
        assert!(opens_think(true, false, true, true, false, &closed));
    }

    /// Records every task it is handed and answers each with a bare final.
    struct TaskCaptureEngine {
        seen: Arc<std::sync::Mutex<Vec<GenerationTask>>>,
        pending: Option<cascadia_types::TaskId>,
    }

    impl cascadia_engine::Engine for TaskCaptureEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> cascadia_engine::EngineResult<()> {
            self.pending = Some(task.task_id.clone());
            self.seen.lock().unwrap().push(task);
            Ok(())
        }
        fn step(&mut self) -> cascadia_engine::EngineResult<Vec<(cascadia_types::TaskId, Chunk)>> {
            let Some(id) = self.pending.take() else {
                return Ok(Vec::new());
            };
            Ok(vec![(
                id.clone(),
                Chunk::final_marker(&id, "").with_finish_reason(cascadia_types::FinishReason::Stop),
            )])
        }
    }

    struct TaskCaptureBuilder(Arc<std::sync::Mutex<Vec<GenerationTask>>>);

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for TaskCaptureBuilder {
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
            Ok(Box::new(TaskCaptureEngine {
                seen: self.0,
                pending: None,
            }))
        }
    }

    /// A chat request asks the engine for its reasoning as `<think>` text
    /// only when thinking is on and the engine renders the template itself
    /// (sycl-llama, whose llama-server returns reasoning on its own channel).
    #[tokio::test]
    async fn chat_task_asks_for_reasoning_as_text_only_with_thinking_on_an_engine_template() {
        for (engine_applies_template, thinking, want) in [
            (true, true, true),
            (true, false, false),
            (false, true, false),
            (false, false, false),
        ] {
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let runner = Runner::new(Box::new(TaskCaptureBuilder(seen.clone())));
            runner
                .start(
                    PeerLayout::single_stage(),
                    ShardSpec::single_stage("mock-model", "CPU"),
                )
                .await
                .unwrap();
            let cfg = Config {
                engine_applies_template,
                ..Config::default()
            };
            let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
            let request = serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": thinking},
            });
            let response = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(request.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let seen = seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].enable_thinking, thinking);
            assert_eq!(
                seen[0].reasoning_as_text, want,
                "engine_applies_template: {engine_applies_template}, thinking: {thinking}"
            );
        }
    }

    /// `chat_template_kwargs.preserve_thinking` rides the task to an engine
    /// that renders the template itself.
    #[tokio::test]
    async fn chat_task_carries_preserve_thinking() {
        for (kwargs, want) in [
            (serde_json::json!({"preserve_thinking": true}), Some(true)),
            (serde_json::json!({"preserve_thinking": false}), Some(false)),
            (serde_json::json!({"other": 1}), None),
        ] {
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let runner = Runner::new(Box::new(TaskCaptureBuilder(seen.clone())));
            runner
                .start(
                    PeerLayout::single_stage(),
                    ShardSpec::single_stage("mock-model", "CPU"),
                )
                .await
                .unwrap();
            let cfg = Config {
                engine_applies_template: true,
                ..Config::default()
            };
            let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
            let (status, body) = post_chat(
                app,
                serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}],
                       "chat_template_kwargs": kwargs}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let seen = seen.lock().unwrap();
            assert_eq!(seen[0].preserve_thinking, want, "{kwargs}");
        }
    }

    /// The task says whether thinking is on only because no switch was sent
    /// (`template_default_thinking`), so an engine rendering the template
    /// itself (sycl-llama) can leave `enable_thinking` to the template.
    /// `enable_thinking` itself is unchanged: on by omission, as before.
    #[tokio::test]
    async fn chat_task_marks_thinking_left_to_the_template() {
        for (extra, thinking, by_default) in [
            (serde_json::json!({}), true, true),
            (serde_json::json!({"reasoning_effort": "high"}), true, true),
            (
                serde_json::json!({"reasoning_effort": "none"}),
                false,
                false,
            ),
            (
                serde_json::json!({"chat_template_kwargs": {"enable_thinking": true}}),
                true,
                false,
            ),
            (
                serde_json::json!({"chat_template_kwargs": {"enable_thinking": false}}),
                false,
                false,
            ),
            (
                serde_json::json!({"thinking": {"type": "disabled"}}),
                false,
                false,
            ),
            (
                serde_json::json!({"enable_thinking": true, "reasoning_effort": "none"}),
                true,
                false,
            ),
        ] {
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let runner = Runner::new(Box::new(TaskCaptureBuilder(seen.clone())));
            runner
                .start(
                    PeerLayout::single_stage(),
                    ShardSpec::single_stage("mock-model", "CPU"),
                )
                .await
                .unwrap();
            let cfg = Config {
                engine_applies_template: true,
                ..Config::default()
            };
            let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
            let mut payload = serde_json::json!({"model":"mock-model",
                "messages":[{"role":"user","content":"hi"}]});
            for (k, v) in extra.as_object().unwrap() {
                payload[k] = v.clone();
            }
            let (status, body) = post_chat(app, payload).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let seen = seen.lock().unwrap();
            assert_eq!(
                (seen[0].enable_thinking, seen[0].template_default_thinking),
                (thinking, by_default),
                "{extra}"
            );
        }
    }

    /// The prompt the engine is handed for `payload`, with the reply status.
    async fn submitted_prompt(
        cfg: Config,
        payload: serde_json::Value,
    ) -> (StatusCode, Value, String) {
        let (status, body, task) = submitted_task(cfg, payload).await;
        (status, body, task.map(|t| t.prompt).unwrap_or_default())
    }

    /// The task the engine is handed for `payload`, with the reply status.
    async fn submitted_task(
        cfg: Config,
        payload: serde_json::Value,
    ) -> (StatusCode, Value, Option<GenerationTask>) {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let runner = Runner::new(Box::new(TaskCaptureBuilder(seen.clone())));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let (status, body) = post_chat(app, payload).await;
        let task = seen.lock().unwrap().first().cloned();
        (status, body, task)
    }

    /// The API config the CLI builds for ov-genai: the model's chat template
    /// when one sits beside the model, nothing engine-specific otherwise.
    fn ov_genai_config(template: Option<&str>) -> Config {
        Config {
            chat_template: ChatTemplateConfig {
                template: template.map(str::to_owned),
                bos_token: None,
                eos_token: None,
            },
            engine_templates_raw_prompts: true,
            ..Config::default()
        }
    }

    /// A Qwen3 tool loop with a system prompt and an earlier exchange.
    fn qwen3_tool_loop_messages() -> serde_json::Value {
        serde_json::json!([
            {"role":"system","content":"You are terse."},
            {"role":"user","content":"EARLIER-QUESTION"},
            {"role":"assistant","content":"EARLIER-ANSWER"},
            {"role":"user","content":"weather in Paris?"},
            {"role":"assistant","content":"","reasoning_content":"I should call the tool.",
             "tool_calls":[{"id":"call_1","type":"function",
                "function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"18C"}
        ])
    }

    /// With the model's template loaded and thinking on (the default), the
    /// system prompt, the history and the reasoning replayed inside the
    /// current tool loop all reach the prompt ov-genai is handed.
    #[tokio::test]
    async fn ov_genai_thinking_on_renders_system_history_and_replayed_reasoning() {
        let (status, body, prompt) = submitted_prompt(
            ov_genai_config(Some(QWEN3_TEMPLATE)),
            serde_json::json!({"model":"mock-model","messages": qwen3_tool_loop_messages()}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(
            prompt.starts_with("<|im_start|>system\nYou are terse.<|im_end|>"),
            "{prompt}"
        );
        assert!(
            prompt.contains("<|im_start|>user\nEARLIER-QUESTION<|im_end|>"),
            "{prompt}"
        );
        assert!(
            prompt.contains("<|im_start|>assistant\nEARLIER-ANSWER<|im_end|>"),
            "{prompt}"
        );
        assert!(
            prompt.contains(
                "<|im_start|>assistant\n<think>\nI should call the tool.\n</think>\n\n<tool_call>"
            ),
            "{prompt}"
        );
        assert!(prompt.ends_with("<|im_start|>assistant\n"), "{prompt}");
    }

    /// Tools reach the template with thinking on, instead of a 500.
    #[tokio::test]
    async fn ov_genai_thinking_on_renders_tools() {
        let (status, body, prompt) = submitted_prompt(
            ov_genai_config(Some(QWEN3_TEMPLATE)),
            serde_json::json!({"model":"mock-model",
                "messages":[{"role":"user","content":"weather in Paris?"}],
                "tools":[{"type":"function","function":{"name":"get_weather",
                    "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(prompt.contains("<tools>"), "{prompt}");
        assert!(prompt.contains("\"get_weather\""), "{prompt}");
    }

    /// Thinking off renders as before: the template, with its empty think block.
    #[tokio::test]
    async fn ov_genai_thinking_off_render_is_unchanged() {
        let messages = qwen3_tool_loop_messages();
        let (status, body, prompt) = submitted_prompt(
            ov_genai_config(Some(QWEN3_TEMPLATE)),
            serde_json::json!({"model":"mock-model","messages": messages,
                "chat_template_kwargs":{"enable_thinking":false}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let msgs: Vec<ChatMessage> = serde_json::from_value(messages).unwrap();
        let env = build_chat_env(QWEN3_TEMPLATE).unwrap();
        let want = render_with_chat_env(&env, &msgs, "", "", false, None, None).unwrap();
        assert_eq!(prompt, want);
        assert!(prompt.ends_with("<think>\n\n</think>\n\n"), "{prompt}");
    }

    /// No template beside the model: the last user message, as before, for
    /// ov-genai to wrap in its own template (thinking on or off).
    #[tokio::test]
    async fn ov_genai_without_a_template_sends_the_last_user_message() {
        for thinking in [true, false] {
            let (status, body, prompt) = submitted_prompt(
                ov_genai_config(None),
                serde_json::json!({"model":"mock-model","messages": qwen3_tool_loop_messages(),
                    "chat_template_kwargs":{"enable_thinking": thinking}}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(prompt, "weather in Paris?", "thinking: {thinking}");
        }
    }

    /// A prompt the model's template rendered is flagged as such, so
    /// ov-genai skips its own apply for it.
    #[tokio::test]
    async fn a_template_rendered_prompt_is_flagged_pretemplated() {
        for thinking in [true, false] {
            let (status, body, task) = submitted_task(
                ov_genai_config(Some(QWEN3_TEMPLATE)),
                serde_json::json!({"model":"mock-model","messages": qwen3_tool_loop_messages(),
                    "chat_template_kwargs":{"enable_thinking": thinking}}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let task = task.unwrap();
            assert!(
                task.prompt.starts_with("<|im_start|>system"),
                "{}",
                task.prompt
            );
            assert_eq!(task.prompt_pretemplated, Some(true), "thinking: {thinking}");
        }
    }

    /// A Gemma-4-style template (written for this test): thinking defaults
    /// off when `enable_thinking` is undefined, and turning it on writes a
    /// marker into the prompt.
    const DEFAULT_OFF_TEMPLATE: &str =
        "{%- set enable_thinking = enable_thinking | default(false) -%}\
        {%- if enable_thinking %}THINKING-ON\n{% endif -%}\
        {%- for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}model:";

    /// A request with no thinking switch leaves `enable_thinking` undefined,
    /// so a template whose own default is off (Gemma 4) renders thinking off,
    /// on ov-genai and on an engine that only takes the API's prompt. An
    /// explicit switch still reaches the template, and `reasoning_effort:
    /// "none"` still turns it off.
    #[tokio::test]
    async fn a_request_without_a_thinking_switch_keeps_the_templates_default() {
        let msgs = serde_json::json!([{"role":"user","content":"hi"}]);
        for (engine, cfg) in [
            ("ov-genai", ov_genai_config(Some(DEFAULT_OFF_TEMPLATE))),
            (
                "api-rendered",
                Config {
                    chat_template: ChatTemplateConfig {
                        template: Some(DEFAULT_OFF_TEMPLATE.to_owned()),
                        bos_token: None,
                        eos_token: None,
                    },
                    ..Config::default()
                },
            ),
        ] {
            for (case, extra, marker) in [
                ("no switch", serde_json::json!({}), false),
                (
                    "effort none",
                    serde_json::json!({"reasoning_effort":"none"}),
                    false,
                ),
                (
                    "effort high",
                    serde_json::json!({"reasoning_effort":"high"}),
                    false,
                ),
                (
                    "kwargs on",
                    serde_json::json!({"chat_template_kwargs":{"enable_thinking":true}}),
                    true,
                ),
                (
                    "top-level on",
                    serde_json::json!({"enable_thinking":true}),
                    true,
                ),
                (
                    "kwargs off",
                    serde_json::json!({"chat_template_kwargs":{"enable_thinking":false}}),
                    false,
                ),
            ] {
                let mut body = serde_json::json!({"model":"mock-model","messages": msgs});
                body.as_object_mut()
                    .unwrap()
                    .extend(extra.as_object().unwrap().clone());
                let (status, resp, prompt) = submitted_prompt(cfg.clone(), body).await;
                assert_eq!(status, StatusCode::OK, "{engine} {case}: {resp}");
                assert_eq!(
                    prompt.contains("THINKING-ON"),
                    marker,
                    "{engine} {case}: {prompt}"
                );
                assert!(prompt.ends_with("model:"), "{engine} {case}: {prompt}");
            }
        }
    }

    /// Qwen3's template treats an undefined `enable_thinking` as on, so a
    /// request with no switch still opens `<think>`.
    #[tokio::test]
    async fn a_request_without_a_thinking_switch_still_thinks_on_qwen3() {
        let (status, body, prompt) = submitted_prompt(
            ov_genai_config(Some(QWEN3_TEMPLATE)),
            serde_json::json!({"model":"mock-model",
                "messages":[{"role":"user","content":"hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(prompt.ends_with("<|im_start|>assistant\n"), "{prompt}");
        assert!(!prompt.contains("</think>"), "{prompt}");
    }

    /// The legacy last-user text is flagged as not templated: with no
    /// template, with one that fails to parse at startup, and after a render
    /// error at request time, so ov-genai applies its own template to it.
    #[tokio::test]
    async fn legacy_text_is_flagged_not_pretemplated() {
        for (case, template) in [
            ("no template", None),
            ("fails to parse", Some("{% for m in %}")),
            ("fails to render", Some("{{ nope.missing.deeper }}")),
        ] {
            let (status, body, task) = submitted_task(
                ov_genai_config(template),
                serde_json::json!({"model":"mock-model","messages": qwen3_tool_loop_messages()}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{case}: {body}");
            let task = task.unwrap();
            assert_eq!(task.prompt, "weather in Paris?", "{case}");
            assert_eq!(task.prompt_pretemplated, Some(false), "{case}");
        }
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
                ..Default::default()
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
            message_model: 200001,
            content_text: 200004,
            content_thinking: 200008,
            end_message: 200010,
            invoke_tool_json: 200049,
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
            reasoning_content: None,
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
            reasoning_content: None,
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
            reasoning_content: None,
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
            reasoning_content: None,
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
                reasoning_content: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: "18C".into(),
                name: Some("get_weather".into()),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                reasoning_content: None,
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
        );
        assert_eq!(fr, "tool_calls");
        assert_eq!(m.tool_calls.unwrap()[0].function.name, "echo");
    }

    #[test]
    fn build_choice_plain_is_stop() {
        let (m, fr) = build_choice("hello".into(), &None, true, true);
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
        /// The last part rides on the final chunk instead of its own token.
        last_on_final: bool,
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
            let held_back = usize::from(self.last_on_final && !self.fail);
            if let Some(part) = self.parts[..self.parts.len() - held_back].get(i) {
                let chunk = Chunk::token(&id, i as i64, part.clone());
                self.pending = Some((id.clone(), i + 1));
                return Ok(vec![(id, chunk)]);
            }
            let last = if self.fail {
                Chunk::error(&id, "gated engine failure")
            } else {
                let text = if held_back == 1 {
                    self.parts.last().cloned().unwrap_or_default()
                } else {
                    String::new()
                };
                Chunk::final_marker(&id, text)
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
        gated_app_with_config(
            parts,
            fail,
            Config {
                chat_template: ChatTemplateConfig {
                    template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
                    bos_token: None,
                    eos_token: None,
                },
                ..Config::default()
            },
        )
        .await
    }

    /// [`gated_app`] with the caller's config (its template, reasoning format).
    async fn gated_app_with_config(
        parts: &[&str],
        fail: bool,
        cfg: Config,
    ) -> (Router, Arc<std::sync::atomic::AtomicBool>) {
        let (app, release, _) = start_gated(parts, fail, false, cfg).await;
        (app, release)
    }

    /// Router, gate and runner over a [`GatedEngine`].
    async fn start_gated(
        parts: &[&str],
        fail: bool,
        last_on_final: bool,
        cfg: Config,
    ) -> (Router, Arc<std::sync::atomic::AtomicBool>, Arc<Runner>) {
        let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Arc::new(Runner::new(Box::new(GatedBuilder(GatedEngine {
            parts: parts.iter().map(|p| (*p).to_owned()).collect(),
            release: release.clone(),
            fail,
            last_on_final,
            pending: None,
        }))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        (
            make_router_with_config(runner.clone(), "mock-model", cfg),
            release,
            runner,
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
        // Thinking is on by default, but the reply never reasoned: no details.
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

    // --- Reasoning split on non-streamed chat replies ----------------------

    /// A router over the mock engine with `--reasoning-format none`.
    async fn make_app_reasoning_none() -> Router {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            reasoning_format: ReasoningFormat::None,
            ..Config::default()
        };
        make_router_with_config(Arc::new(runner), "mock-model", cfg)
    }

    /// `chat_template_kwargs.preserve_thinking` reaches the template as
    /// `preserve_thinking` when sent, stays undefined otherwise, and reaches
    /// the engine's task.
    #[tokio::test]
    async fn chat_template_kwargs_preserve_thinking_reaches_the_template() {
        for (kwargs, want) in [
            (serde_json::json!({"preserve_thinking": true}), "|true|true"),
            (
                serde_json::json!({"preserve_thinking": false}),
                "|false|true",
            ),
            (serde_json::json!({}), "|undefined|false"),
            // A non-boolean value is ignored, never rejected.
            (
                serde_json::json!({"preserve_thinking": "true"}),
                "|undefined|false",
            ),
            (
                serde_json::json!({"preserve_thinking": 1}),
                "|undefined|false",
            ),
            (
                serde_json::json!({"preserve_thinking": {"on": true}}),
                "|undefined|false",
            ),
            (
                serde_json::json!({"preserve_thinking": null}),
                "|undefined|false",
            ),
        ] {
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
                    template: Some(
                        "{% for m in messages %}{{ m.content }}{% endfor %}\
                         |{% if preserve_thinking is defined %}{{ preserve_thinking }}\
                         {% else %}undefined{% endif %}|{{ preserve_thinking is defined }}"
                            .into(),
                    ),
                    bos_token: None,
                    eos_token: None,
                },
                ..Config::default()
            };
            let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
            let (status, body) = post_chat(
                app,
                serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}],
                       "enable_thinking": false, "chat_template_kwargs": kwargs}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let content = body["choices"][0]["message"]["content"].as_str().unwrap();
            assert!(
                content.trim_end().ends_with(want),
                "{content:?} for {kwargs}"
            );
        }
    }

    #[tokio::test]
    async fn thinking_reply_returns_reasoning_content_and_reasoning_tokens() {
        let (status, body) = post_chat(
            make_app().await,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"<think> plan </think> answer"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        // The mock appends a space per word.
        assert_eq!(m["content"], "answer ");
        // The bytes between the tags, verbatim.
        assert_eq!(m["reasoning_content"], " plan ");
        // "<think> ", "plan ", "</think> "
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
    }

    #[tokio::test]
    async fn thinking_off_reply_is_unchanged_and_has_no_details() {
        let (status, body) = post_chat(
            make_app().await,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"<think> plan </think> answer"}],
                   "enable_thinking": false}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        assert_eq!(m["content"], "<think> plan </think> answer ");
        assert!(m.get("reasoning_content").is_none(), "{body}");
        assert!(
            body["usage"].get("completion_tokens_details").is_none(),
            "{body}"
        );
    }

    #[tokio::test]
    async fn reasoning_format_none_keeps_think_in_content_but_counts() {
        let (status, body) = post_chat(
            make_app_reasoning_none().await,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"<think> plan </think> answer"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        assert_eq!(m["content"], "<think> plan </think> answer ");
        assert!(m.get("reasoning_content").is_none(), "{body}");
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
    }

    #[tokio::test]
    async fn tool_call_after_reasoning_is_parsed_and_draft_inside_reasoning_is_not() {
        let draft = r#"<tool_call>{"name":"draft","arguments":{}}</tool_call>"#;
        let (app, release) =
            gated_app(&["<think>plan ", draft, "</think>", WEATHER_CALL], false).await;
        release.store(true, Ordering::SeqCst);
        let (status, body) = post_chat(
            app,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}],
                   "tools":[{"type":"function","function":{"name":"get_weather"}}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let choice = &body["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls", "{body}");
        let calls = choice["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(calls.len(), 1, "{body}");
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert!(choice["message"]["content"].is_null(), "{body}");
        assert_eq!(
            choice["message"]["reasoning_content"],
            format!("plan {draft}")
        );
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
    }

    /// A reply with a bare `</think>` (the block was opened where the API
    /// could not see it) is not split, and a call drafted before that close
    /// still never runs: the scan reads only past the first `</think>`, as it
    /// did before reasoning was split out.
    #[tokio::test]
    async fn bare_close_tag_keeps_a_drafted_call_out_of_tool_calls() {
        let draft = r#"<tool_call>{"name":"draft","arguments":{}}</tool_call>"#;
        let (app, release) = gated_app(&["plan ", draft, "</think>", WEATHER_CALL], false).await;
        release.store(true, Ordering::SeqCst);
        let (status, body) = post_chat(
            app,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}],
                   "tools":[{"type":"function","function":{"name":"get_weather"}}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let calls = body["choices"][0]["message"]["tool_calls"]
            .as_array()
            .unwrap();
        assert_eq!(calls.len(), 1, "{body}");
        assert_eq!(calls[0]["function"]["name"], "get_weather", "{body}");
    }

    /// A stop string that matches inside the reasoning cuts the reply there:
    /// the answer is empty and the reasoning ends at the cut.
    #[tokio::test]
    async fn stop_cut_inside_reasoning_ends_the_reasoning_there() {
        let (status, body) = post_chat(
            make_app().await,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"<think> plan more </think> answer"}],
                   "stop": ["more"]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let message = &body["choices"][0]["message"];
        assert_eq!(message["content"], "", "{body}");
        assert_eq!(message["reasoning_content"], " plan ", "{body}");
        assert_eq!(body["choices"][0]["finish_reason"], "stop", "{body}");
    }

    #[tokio::test]
    async fn length_cut_inside_reasoning_returns_reasoning_and_empty_content() {
        let (status, body) = post_chat(
            make_app().await,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"<think> a b c d </think> answer"}],
                   "max_tokens": 3}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let choice = &body["choices"][0];
        assert_eq!(choice["finish_reason"], "length", "{body}");
        assert_eq!(choice["message"]["content"], "");
        assert_eq!(choice["message"]["reasoning_content"], " a b ");
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            3
        );
    }

    #[tokio::test]
    async fn template_opened_think_starts_the_reply_inside_reasoning() {
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                template: Some(
                    "{% for m in messages %}{{ m.content }}{% endfor %}\
                     {% if add_generation_prompt %}<think>\n{% endif %}"
                        .into(),
                ),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        let (app, release) = gated_app_with_config(&["plan</think>", "answer"], false, cfg).await;
        release.store(true, Ordering::SeqCst);
        let (status, body) = post_chat(
            app,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        assert_eq!(m["reasoning_content"], "plan");
        assert_eq!(m["content"], "answer");
        assert_eq!(
            body["usage"]["completion_tokens_details"]["reasoning_tokens"],
            1
        );
    }

    /// An R1-style template whose generation prompt opens `<think>`; a
    /// message containing `BOOM` makes it fail at request time.
    const OPENS_THINK_TEMPLATE: &str = "{% for m in messages %}\
        {% if 'BOOM' in m.content %}{{ nope.missing.deeper }}{% endif %}\
        {{ m.content }}{% endfor %}{% if add_generation_prompt %}<think>\n{% endif %}";

    /// On ov-genai with thinking on, a template that opens `<think>` starts
    /// the reply inside reasoning: the split arms and the reasoning reaches
    /// `reasoning_content`.
    #[tokio::test]
    async fn ov_genai_thinking_on_template_opened_think_splits_reasoning() {
        let cfg = ov_genai_config(Some(OPENS_THINK_TEMPLATE));
        let (app, release) = gated_app_with_config(&["plan</think>", "answer"], false, cfg).await;
        release.store(true, Ordering::SeqCst);
        let (status, body) = post_chat(
            app,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        assert_eq!(m["reasoning_content"], "plan", "{body}");
        assert_eq!(m["content"], "answer", "{body}");
    }

    /// A request-time render error sends ov-genai the legacy text, which it
    /// wraps in the model's own template: one that opens `<think>` still
    /// starts the reply inside reasoning, so the load-time probe decides. An
    /// engine that sends the legacy text as is does not.
    #[tokio::test]
    async fn render_error_on_ov_genai_falls_back_to_the_probe() {
        let request = serde_json::json!({"model":"mock-model",
            "messages":[{"role":"user","content":"BOOM"}]});
        let cfg = ov_genai_config(Some(OPENS_THINK_TEMPLATE));
        let (app, release) = gated_app_with_config(&["plan</think>", "answer"], false, cfg).await;
        release.store(true, Ordering::SeqCst);
        let (status, body) = post_chat(app, request.clone()).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        assert_eq!(m["reasoning_content"], "plan", "ov-genai: {body}");
        assert_eq!(m["content"], "answer", "ov-genai: {body}");

        let cfg = Config {
            engine_templates_raw_prompts: false,
            ..ov_genai_config(Some(OPENS_THINK_TEMPLATE))
        };
        let (app, release) = gated_app_with_config(&["plan</think>", "answer"], false, cfg).await;
        release.store(true, Ordering::SeqCst);
        let (status, body) = post_chat(app, request).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        assert!(m.get("reasoning_content").is_none(), "raw engine: {body}");
    }

    /// A template that opens `<think>` only when `enable_thinking` is set; a
    /// message containing `BOOM` makes it fail at request time.
    const SWITCHED_THINK_TEMPLATE: &str = "{% for m in messages %}\
        {% if 'BOOM' in m.content %}{{ nope.missing.deeper }}{% endif %}\
        {{ m.content }}{% endfor %}\
        {% if add_generation_prompt and enable_thinking %}<think>\n{% endif %}";

    /// ov-genai applies its own template with `enable_thinking` undefined, so
    /// after a render-error fallback a template that opens `<think>` only on
    /// that switch does not open it: the reply is all answer, not reasoning.
    /// The API's own render of a request with no switch leaves it undefined
    /// too, so it agrees; only an explicit switch opens `<think>`.
    #[tokio::test]
    async fn render_error_on_ov_genai_probes_without_the_thinking_switch() {
        let cfg = ov_genai_config(Some(SWITCHED_THINK_TEMPLATE));
        let (app, release) = gated_app_with_config(&["plan</think>", "answer"], false, cfg).await;
        release.store(true, Ordering::SeqCst);
        let (status, body) = post_chat(
            app,
            serde_json::json!({"model":"mock-model",
                "messages":[{"role":"user","content":"BOOM"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        assert!(m.get("reasoning_content").is_none(), "{body}");

        // Rendered by the API with no switch, the template keeps its own
        // default as well: it does not open `<think>`.
        let cfg = ov_genai_config(Some(SWITCHED_THINK_TEMPLATE));
        let (app, release) = gated_app_with_config(&["plan</think>", "answer"], false, cfg).await;
        release.store(true, Ordering::SeqCst);
        let (status, body) = post_chat(
            app,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        assert!(m.get("reasoning_content").is_none(), "no switch: {body}");

        // Rendered by the API with thinking switched on, the same template opens it.
        let cfg = ov_genai_config(Some(SWITCHED_THINK_TEMPLATE));
        let (app, release) = gated_app_with_config(&["plan</think>", "answer"], false, cfg).await;
        release.store(true, Ordering::SeqCst);
        let (status, body) = post_chat(
            app,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}],
                "chat_template_kwargs":{"enable_thinking":true}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            body["choices"][0]["message"]["reasoning_content"], "plan",
            "{body}"
        );
    }

    /// `/v1/completions` sends a raw prompt: it leaves the task's
    /// pretemplated flag unset, so the engine keeps its own setting.
    #[tokio::test]
    async fn completions_leave_prompt_pretemplated_unset() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let runner = Runner::new(Box::new(TaskCaptureBuilder(seen.clone())));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let app = make_router_with_config(
            Arc::new(runner),
            "mock-model",
            ov_genai_config(Some(QWEN3_TEMPLATE)),
        );
        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({"model":"mock-model","prompt":"hello"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let seen = seen.lock().unwrap();
        assert_eq!(seen[0].prompt, "hello");
        assert_eq!(seen[0].prompt_pretemplated, None);
    }

    /// A template that opened `<think>`, and a model that writes it again:
    /// the repeated tag is not reasoning text, streamed or not.
    #[tokio::test]
    async fn repeated_start_tag_after_a_template_opened_think_is_skipped() {
        let cfg = || Config {
            chat_template: ChatTemplateConfig {
                template: Some(
                    "{% for m in messages %}{{ m.content }}{% endfor %}\
                     {% if add_generation_prompt %}<think>\n{% endif %}"
                        .into(),
                ),
                bos_token: None,
                eos_token: None,
            },
            ..Config::default()
        };
        for parts in [
            &["<think>\n", "plan", "</think>", "answer"][..],
            &["<thi", "nk>\n", "plan", "</think>", "answer"][..],
        ] {
            let (app, release) = gated_app_with_config(parts, false, cfg()).await;
            release.store(true, Ordering::SeqCst);
            let (status, body) = post_chat(
                app,
                serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}]}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let m = &body["choices"][0]["message"];
            assert_eq!(m["reasoning_content"], "\nplan", "{parts:?}");
            assert_eq!(m["content"], "answer", "{parts:?}");

            let (app, release) = gated_app_with_config(parts, false, cfg()).await;
            release.store(true, Ordering::SeqCst);
            let body = post_stream(app, plain_stream_body(None, false)).await;
            let events = sse_events(&body);
            assert_eq!(streamed_reasoning(&events), "\nplan", "{body}");
            assert_eq!(streamed_content(&events), "answer", "{body}");
            assert_eq!(frame_tokens(&events), parts.len() as u64, "{body}");
        }
    }

    #[tokio::test]
    async fn thinking_on_reply_without_think_has_no_details() {
        for app in [make_app().await, make_app_reasoning_none().await] {
            let (status, body) = post_chat(
                app,
                serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hello world"}]}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let m = &body["choices"][0]["message"];
            assert_eq!(m["content"], "hello world ");
            assert!(m.get("reasoning_content").is_none(), "{body}");
            assert!(
                body["usage"].get("completion_tokens_details").is_none(),
                "{body}"
            );
        }
    }

    /// A streamed reply that never reasoned carries no details either, in
    /// both formats.
    #[tokio::test]
    async fn thinking_on_stream_without_think_has_no_details() {
        for app in [
            gated_app_released(&["hello ", "world"]).await,
            gated_app_reasoning_none(&["hello ", "world"]).await,
        ] {
            let body = post_stream(app, plain_stream_body(None, true)).await;
            let events = sse_events(&body);
            let usage = &events.last().unwrap()["usage"];
            assert!(usage["completion_tokens"].as_u64().is_some(), "{body}");
            assert!(usage.get("completion_tokens_details").is_none(), "{body}");
        }
    }

    /// With no template (or one that fails to render), the prompt is the
    /// user's own text: a message ending in `<think>` must not start the
    /// reply inside reasoning.
    #[tokio::test]
    async fn untemplated_prompt_ending_in_think_is_not_an_opened_block() {
        let broken = || {
            let cfg = Config {
                chat_template: ChatTemplateConfig {
                    template: Some("{{ nope.missing.deeper }}".into()),
                    bos_token: None,
                    eos_token: None,
                },
                ..Config::default()
            };
            async move {
                let runner = Runner::new(Box::new(MockBuilder::new()));
                runner
                    .start(
                        PeerLayout::single_stage(),
                        ShardSpec::single_stage("mock-model", "CPU"),
                    )
                    .await
                    .unwrap();
                make_router_with_config(Arc::new(runner), "mock-model", cfg)
            }
        };
        let request = serde_json::json!({"model":"mock-model",
            "messages":[{"role":"user","content":"What does the tag <think>"}]});
        for app in [make_app().await, broken().await] {
            let (status, body) = post_chat(app, request.clone()).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            let m = &body["choices"][0]["message"];
            assert_eq!(m["content"], "What does the tag <think> ", "{body}");
            assert!(m.get("reasoning_content").is_none(), "{body}");
        }
        for app in [make_app().await, broken().await] {
            let mut payload = request.clone();
            payload["stream"] = true.into();
            let body = post_stream(app, payload).await;
            let events = sse_events(&body);
            assert_eq!(
                streamed_content(&events),
                "What does the tag <think> ",
                "{body}"
            );
            assert_eq!(streamed_reasoning(&events), "", "{body}");
        }
    }

    /// Inkling's special-token thinking framing reaches the split as
    /// `<think>…</think>` text and separates like any other model's.
    #[test]
    fn marker_filter_thinking_splits_into_reasoning_and_answer() {
        let d = MarkerDialect {
            message_model: 200001,
            content_text: 200004,
            content_thinking: 200008,
            end_message: 200010,
            invoke_tool_json: 200049,
        };
        let tok = |id: i64, text: &str| {
            let mut c = Chunk::token(String::from("t"), id, text.to_string());
            c.token_ids = vec![id];
            c
        };
        let mut f = MarkerFilter::new(d);
        let mut counter = reasoning::ReasoningCounter::new(true, false);
        let (mut reasoning, mut answer) = (String::new(), String::new());
        for c in [
            tok(200001, ""),
            tok(200008, ""),
            tok(7, "plan"),
            tok(8, " more"),
            tok(200010, ""),
            tok(200001, ""),
            tok(200004, ""),
            tok(9, "Paris"),
            tok(200010, ""),
        ] {
            let (r, a) = counter.feed(&f.feed(&c), 1);
            reasoning.push_str(&r);
            answer.push_str(&a);
        }
        let (r, a) = counter.feed(&f.finish(), 0);
        reasoning.push_str(&r);
        answer.push_str(&a);
        let (r, a) = counter.finish();
        reasoning.push_str(&r);
        answer.push_str(&a);
        assert_eq!(reasoning, "plan more");
        assert_eq!(answer, "Paris");
        assert!(counter.consumed_close());
        // Reasoning: the two marker tokens that open it (released with
        // `<think>`), "plan", " more" and the closing marker = 5 of 9; the
        // answer's two opening markers ride with "Paris", the last marker
        // ends on the answer side.
        assert_eq!(counter.reasoning_tokens(9), 5);
    }

    // --- Reasoning split on streamed chat replies ---------------------------

    /// Engine chunks that split `<think>` and `</think>` across chunks.
    const SPLIT_TAG_PARTS: [&str; 5] = ["<thi", "nk>pl", "an</th", "ink>\n\nans", "wer"];

    /// A gated router (released) with `--reasoning-format none`.
    async fn gated_app_reasoning_none(parts: &[&str]) -> Router {
        let (app, release) = gated_app_with_config(
            parts,
            false,
            Config {
                chat_template: ChatTemplateConfig {
                    template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
                    bos_token: None,
                    eos_token: None,
                },
                reasoning_format: ReasoningFormat::None,
                ..Config::default()
            },
        )
        .await;
        release.store(true, Ordering::SeqCst);
        app
    }

    /// A released gated router with the default reasoning format.
    async fn gated_app_released(parts: &[&str]) -> Router {
        let (app, release) = gated_app(parts, false).await;
        release.store(true, Ordering::SeqCst);
        app
    }

    /// POST a streamed chat request; the raw SSE body.
    async fn post_stream(app: Router, payload: Value) -> String {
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
        String::from_utf8(to_bytes(resp.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap()
    }

    /// SSE events without the per-request `id`, `created` and tool call ids.
    fn pinned_events(body: &str) -> Vec<Value> {
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
        let mut events = sse_events(body);
        for e in &mut events {
            let obj = e.as_object_mut().unwrap();
            obj.remove("id");
            obj.remove("created");
            if let Some(calls) = e
                .pointer_mut("/choices/0/delta/tool_calls")
                .and_then(Value::as_array_mut)
            {
                for c in calls {
                    c.as_object_mut().unwrap().remove("id");
                }
            }
        }
        events
    }

    fn plain_stream_body(thinking: Option<bool>, include_usage: bool) -> Value {
        let mut body = serde_json::json!({"model":"mock-model",
            "messages":[{"role":"user","content":"hi"}],
            "stream":true,"stream_options":{"include_usage":include_usage}});
        if let Some(t) = thinking {
            body["enable_thinking"] = t.into();
        }
        body
    }

    fn tool_stream_body(thinking: Option<bool>, include_usage: bool) -> Value {
        let mut body = plain_stream_body(thinking, include_usage);
        body["tools"] = serde_json::json!([{"type":"function","function":{"name":"get_weather"}}]);
        body
    }

    const DRAFT_CALL: &str = r#"<tool_call>{"name":"draft","arguments":{}}</tool_call>"#;

    fn draft_then_call_parts() -> [&'static str; 4] {
        ["<think>plan ", DRAFT_CALL, "</think>", WEATHER_CALL]
    }

    /// One frame per non-blank line.
    fn expected_frames(lines: &str) -> Vec<Value> {
        lines
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// Thinking off: the frames carry the text as it was generated, tags
    /// included, with no reasoning field and no usage details.
    #[tokio::test]
    async fn thinking_off_stream_frames_are_unchanged() {
        let body = post_stream(
            gated_app_released(&SPLIT_TAG_PARTS).await,
            plain_stream_body(Some(false), true),
        )
        .await;
        let expected = expected_frames(
            r##"
            {"choices":[{"delta":{"content":"<thi","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"nk>pl","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"an</th","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"ink>\n\nans","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"wer","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"","role":"assistant"},"finish_reason":"stop","index":0}],"completion_tokens":5,"model":"mock-model","n_tokens":0,"object":"chat.completion.chunk"}
            {"choices":[],"model":"mock-model","object":"chat.completion.chunk","usage":{"completion_tokens":5,"prompt_tokens":5,"total_tokens":10}}
            "##,
        );
        assert_eq!(pinned_events(&body), expected, "{body}");
    }

    /// `--reasoning-format none`: the frames carry `<think>` in content, as
    /// they did before reasoning was split out.
    #[tokio::test]
    async fn reasoning_format_none_stream_frames_are_unchanged() {
        let body = post_stream(
            gated_app_reasoning_none(&SPLIT_TAG_PARTS).await,
            plain_stream_body(None, false),
        )
        .await;
        let expected = expected_frames(
            r##"
            {"choices":[{"delta":{"content":"<thi","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"nk>pl","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"an</th","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"ink>\n\nans","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"wer","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"","role":"assistant"},"finish_reason":"stop","index":0}],"completion_tokens":5,"model":"mock-model","n_tokens":0,"object":"chat.completion.chunk"}
            "##,
        );
        assert_eq!(pinned_events(&body), expected, "{body}");
    }

    /// Thinking off with tools: no scratchpad, so every call in the text is
    /// returned, the drafted one included.
    #[tokio::test]
    async fn thinking_off_tool_stream_frames_are_unchanged() {
        let body = post_stream(
            gated_app_released(&draft_then_call_parts()).await,
            tool_stream_body(Some(false), true),
        )
        .await;
        let expected = expected_frames(
            r##"
            {"choices":[{"delta":{"content":"<think>plan ","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"role":"assistant","tool_calls":[{"function":{"arguments":"{}","name":"draft"},"index":0,"type":"function"},{"function":{"arguments":"{\"city\":\"Paris\"}","name":"get_weather"},"index":1,"type":"function"}]},"finish_reason":null,"index":0}],"completion_tokens":4,"model":"mock-model","n_tokens":3,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{},"finish_reason":"tool_calls","index":0}],"model":"mock-model","object":"chat.completion.chunk"}
            {"choices":[],"model":"mock-model","object":"chat.completion.chunk","usage":{"completion_tokens":4,"prompt_tokens":5,"total_tokens":9}}
            "##,
        );
        assert_eq!(pinned_events(&body), expected, "{body}");
    }

    /// `--reasoning-format none` with tools: the reasoning streams as content
    /// and only the call after `</think>` is returned.
    #[tokio::test]
    async fn reasoning_format_none_tool_stream_frames_are_unchanged() {
        let body = post_stream(
            gated_app_reasoning_none(&draft_then_call_parts()).await,
            tool_stream_body(None, false),
        )
        .await;
        let expected = expected_frames(
            r##"
            {"choices":[{"delta":{"content":"<think>plan ","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"content":"<tool_call>{\"name\":\"draft\",\"arguments\":{}}</tool_call></think>","role":"assistant"},"finish_reason":null,"index":0}],"completion_tokens":null,"model":"mock-model","n_tokens":2,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{"role":"assistant","tool_calls":[{"function":{"arguments":"{\"city\":\"Paris\"}","name":"get_weather"},"index":0,"type":"function"}]},"finish_reason":null,"index":0}],"completion_tokens":4,"model":"mock-model","n_tokens":1,"object":"chat.completion.chunk"}
            {"choices":[{"delta":{},"finish_reason":"tool_calls","index":0}],"model":"mock-model","object":"chat.completion.chunk"}
            "##,
        );
        assert_eq!(pinned_events(&body), expected, "{body}");
    }

    fn streamed_reasoning(events: &[Value]) -> String {
        events
            .iter()
            .filter_map(|e| e["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect()
    }

    /// The `tool_calls` deltas of a stream.
    fn streamed_tool_calls(events: &[Value]) -> Vec<Value> {
        events
            .iter()
            .filter_map(|e| e.pointer("/choices/0/delta/tool_calls"))
            .cloned()
            .collect()
    }

    fn finish_reasons(events: &[Value]) -> Vec<String> {
        events
            .iter()
            .filter_map(|e| e.pointer("/choices/0/finish_reason")?.as_str())
            .map(str::to_owned)
            .collect()
    }

    #[tokio::test]
    async fn stream_splits_tags_across_chunks_into_reasoning_content() {
        let body = post_stream(
            gated_app_released(&SPLIT_TAG_PARTS).await,
            plain_stream_body(None, false),
        )
        .await;
        let events = sse_events(&body);
        assert_eq!(streamed_reasoning(&events), "plan", "{body}");
        // The answer's leading whitespace after `</think>` is dropped.
        assert_eq!(streamed_content(&events), "answer", "{body}");
        let last_reasoning = events
            .iter()
            .rposition(|e| e["choices"][0]["delta"].get("reasoning_content").is_some())
            .expect("a reasoning frame");
        for e in &events[..=last_reasoning] {
            let content = e["choices"][0]["delta"]["content"].as_str().unwrap_or("");
            assert!(content.is_empty(), "content inside reasoning: {body}");
        }
        // A frame carries `reasoning_content` only when it has some.
        for e in &events {
            if let Some(r) = e["choices"][0]["delta"].get("reasoning_content") {
                assert!(!r.as_str().unwrap().is_empty(), "{body}");
            }
        }
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    }

    /// No frame carries both `reasoning_content` and `finish_reason`
    /// (AnythingLLM skips any reasoning frame before its finish check, so it
    /// would never finish); the last choice frame carries `finish`.
    fn assert_finish_not_on_reasoning(body: &str, finish: &str) {
        let events = sse_events(body);
        for e in &events {
            let choice = &e["choices"][0];
            assert!(
                choice["delta"].get("reasoning_content").is_none()
                    || choice["finish_reason"].is_null(),
                "reasoning frame with a finish: {body}"
            );
        }
        let last = events
            .iter()
            .rev()
            .find(|e| !e["choices"].as_array().unwrap().is_empty())
            .unwrap();
        assert_eq!(last["choices"][0]["finish_reason"], finish, "{body}");
        assert_eq!(finish_reasons(&events), [finish], "{body}");
    }

    /// A stream cut by `max_tokens` inside the reasoning ends on a closing
    /// frame, and `n_tokens` still sums to the reply's tokens.
    #[tokio::test]
    async fn length_cut_inside_reasoning_never_finishes_on_a_reasoning_frame() {
        let mut payload = plain_stream_body(None, false);
        payload["messages"] =
            serde_json::json!([{"role":"user","content":"<think> a b c d </think> answer"}]);
        payload["max_tokens"] = 3.into();
        let body = post_stream(make_app().await, payload).await;
        assert_finish_not_on_reasoning(&body, "length");
        let events = sse_events(&body);
        assert_eq!(streamed_reasoning(&events), " a b ", "{body}");
        assert_eq!(frame_tokens(&events), 3, "{body}");
    }

    /// A stream whose final chunk carries reasoning text closes the same
    /// way, plain and with tools.
    #[tokio::test]
    async fn final_chunk_inside_reasoning_never_finishes_on_a_reasoning_frame() {
        for tools in [false, true] {
            let (app, release, _) = start_gated(
                &["<think>a ", "b"],
                false,
                true,
                Config {
                    chat_template: ChatTemplateConfig {
                        template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
                        bos_token: None,
                        eos_token: None,
                    },
                    ..Config::default()
                },
            )
            .await;
            release.store(true, Ordering::SeqCst);
            let payload = if tools {
                tool_stream_body(None, false)
            } else {
                plain_stream_body(None, false)
            };
            let body = post_stream(app, payload).await;
            assert_finish_not_on_reasoning(&body, "stop");
            let events = sse_events(&body);
            assert_eq!(streamed_reasoning(&events), "a b", "{body}");
            // one per part, the last on the final chunk
            assert_eq!(frame_tokens(&events), 2, "{body}");
        }
    }

    /// A chunk that releases nothing while reasoning (the split holds a
    /// partial `</think>`) sends no empty frame; its tokens ride the next one.
    #[tokio::test]
    async fn held_chunk_inside_reasoning_sends_no_empty_frame() {
        let body = post_stream(
            gated_app_released(&["<think>a", "<", "/think>b"]).await,
            plain_stream_body(None, false),
        )
        .await;
        let events = sse_events(&body);
        let answer = events
            .iter()
            .position(|e| e["choices"][0]["delta"]["content"] == "b")
            .unwrap_or_else(|| panic!("no answer frame: {body}"));
        for e in &events[..answer] {
            let delta = &e["choices"][0]["delta"];
            assert!(
                delta.get("reasoning_content").is_some(),
                "frame without reasoning inside the reasoning: {body}"
            );
        }
        assert_eq!(streamed_reasoning(&events), "a", "{body}");
        assert_eq!(streamed_content(&events), "b", "{body}");
        assert_eq!(frame_tokens(&events), 3, "{body}");
    }

    #[tokio::test]
    async fn stream_usage_chunk_counts_reasoning_tokens_before_done() {
        let body = post_stream(
            gated_app_released(&SPLIT_TAG_PARTS).await,
            plain_stream_body(None, true),
        )
        .await;
        let events = sse_events(&body);
        let usage = &events.last().unwrap()["usage"];
        let completion = usage["completion_tokens"].as_u64().unwrap();
        let reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap_or_else(|| panic!("no reasoning_tokens: {body}"));
        assert!(reasoning > 0 && reasoning <= completion, "{body}");
        let usage_line = body
            .lines()
            .filter(|l| l.starts_with("data: "))
            .rev()
            .nth(1)
            .unwrap();
        assert!(usage_line.contains("\"usage\""), "{body}");
        assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
    }

    /// `--reasoning-format none` leaves the frames alone but still counts
    /// the reasoning tokens in the usage chunk.
    #[tokio::test]
    async fn reasoning_format_none_stream_usage_counts_reasoning_tokens() {
        let body = post_stream(
            gated_app_reasoning_none(&SPLIT_TAG_PARTS).await,
            plain_stream_body(None, true),
        )
        .await;
        let events = sse_events(&body);
        assert_eq!(
            streamed_content(&events),
            SPLIT_TAG_PARTS.concat(),
            "{body}"
        );
        assert_eq!(streamed_reasoning(&events), "", "{body}");
        let usage = &events.last().unwrap()["usage"];
        let reasoning = usage["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap_or_else(|| panic!("no reasoning_tokens: {body}"));
        assert!(reasoning > 0, "{body}");
    }

    #[tokio::test]
    async fn tool_stream_sends_reasoning_and_only_the_answers_call() {
        let body = post_stream(
            gated_app_released(&draft_then_call_parts()).await,
            tool_stream_body(None, true),
        )
        .await;
        let events = sse_events(&body);
        assert_eq!(
            streamed_reasoning(&events),
            format!("plan {DRAFT_CALL}"),
            "{body}"
        );
        assert_eq!(streamed_content(&events), "", "{body}");
        let calls = streamed_tool_calls(&events);
        assert_eq!(calls.len(), 1, "{body}");
        let calls = calls[0].as_array().unwrap();
        assert_eq!(calls.len(), 1, "{body}");
        assert_eq!(calls[0]["function"]["name"], "get_weather", "{body}");
        assert_eq!(finish_reasons(&events), ["tool_calls"], "{body}");
        let usage = &events.last().unwrap()["usage"];
        assert!(
            usage["completion_tokens_details"]["reasoning_tokens"].as_u64() > Some(0),
            "{body}"
        );

        // The same chunks, not streamed, return the same call.
        let (status, reply) = post_chat(
            gated_app_released(&draft_then_call_parts()).await,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}],
                   "tools":[{"type":"function","function":{"name":"get_weather"}}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{reply}");
        let replied = reply["choices"][0]["message"]["tool_calls"]
            .as_array()
            .unwrap();
        assert_eq!(replied.len(), 1, "{reply}");
        assert_eq!(replied[0]["function"], calls[0]["function"], "{reply}");
        assert_eq!(
            reply["choices"][0]["message"]["reasoning_content"],
            streamed_reasoning(&events)
        );
    }

    /// Mirror of the non-streamed bare `</think>` case: a call drafted before
    /// a close the API never saw opened is not returned.
    #[tokio::test]
    async fn tool_stream_bare_close_tag_keeps_a_drafted_call_out() {
        let parts = ["plan ", DRAFT_CALL, "</think>", WEATHER_CALL];
        let body = post_stream(
            gated_app_released(&parts).await,
            tool_stream_body(None, false),
        )
        .await;
        let events = sse_events(&body);
        let calls = streamed_tool_calls(&events);
        assert_eq!(calls.len(), 1, "{body}");
        let calls = calls[0].as_array().unwrap();
        assert_eq!(calls.len(), 1, "{body}");
        assert_eq!(calls[0]["function"]["name"], "get_weather", "{body}");
        assert_eq!(finish_reasons(&events), ["tool_calls"], "{body}");
    }

    #[tokio::test]
    async fn stream_length_cut_inside_reasoning_sends_reasoning_only() {
        let body = post_stream(
            make_app().await,
            serde_json::json!({"model":"mock-model","stream":true,"max_tokens":3,
                   "messages":[{"role":"user","content":"<think> a b c d </think> answer"}]}),
        )
        .await;
        let events = sse_events(&body);
        assert_eq!(streamed_reasoning(&events), " a b ", "{body}");
        assert_eq!(streamed_content(&events), "", "{body}");
        assert_eq!(finish_reasons(&events), ["length"], "{body}");
    }

    /// The split is per stream: two streams at once keep their own reasoning.
    #[tokio::test]
    async fn concurrent_streams_keep_their_own_reasoning() {
        let app = make_app().await;
        let req = |text: &str| {
            serde_json::json!({"model":"mock-model","stream":true,
                "messages":[{"role":"user","content":text}]})
        };
        let (a, b) = tokio::join!(
            post_stream(app.clone(), req("<think> alpha </think> one")),
            post_stream(app.clone(), req("<think> beta gamma </think> two"))
        );
        let (a, b) = (sse_events(&a), sse_events(&b));
        assert_eq!(streamed_reasoning(&a), " alpha ");
        assert_eq!(streamed_content(&a), "one ");
        assert_eq!(streamed_reasoning(&b), " beta gamma ");
        assert_eq!(streamed_content(&b), "two ");
    }

    /// A released gated router (default reasoning format) whose last part
    /// arrives on the final chunk when `last_on_final`.
    async fn gated_app_final_text(parts: &[&str], last_on_final: bool) -> Router {
        let (app, release, _) = start_gated(
            parts,
            false,
            last_on_final,
            Config {
                chat_template: ChatTemplateConfig {
                    template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
                    bos_token: None,
                    eos_token: None,
                },
                ..Config::default()
            },
        )
        .await;
        release.store(true, Ordering::SeqCst);
        app
    }

    /// No delta carries both `reasoning_content` and `content`: a client
    /// that drops a frame's content once it sees reasoning (or keeps one
    /// open reasoning block until a content-only frame) loses nothing.
    fn assert_kinds_apart(events: &[Value], body: &str) {
        for e in events {
            let delta = &e["choices"][0]["delta"];
            assert!(
                delta.get("reasoning_content").is_none() || delta.get("content").is_none(),
                "reasoning and content in one delta: {body}"
            );
        }
    }

    /// The choice frame whose content holds `text`.
    fn content_frame_with<'a>(events: &'a [Value], text: &str) -> &'a Value {
        events
            .iter()
            .find(|e| {
                e["choices"][0]["delta"]["content"]
                    .as_str()
                    .is_some_and(|c| c.contains(text))
            })
            .unwrap_or_else(|| panic!("no content frame with {text:?}"))
    }

    #[tokio::test]
    async fn stream_sends_reasoning_and_answer_of_one_chunk_in_separate_frames() {
        let cases: [(&[&str], bool, &str, &str, &str); 3] = [
            (
                &["<think>pl", "an</think>Hello", " world"],
                false,
                "plan",
                "Hello world",
                "Hello",
            ),
            (&["<think>x</think>Hi"], false, "x", "Hi", "Hi"),
            (&["<think>x</think>Hi"], true, "x", "Hi", "Hi"),
        ];
        for (parts, last_on_final, reasoning, content, marker) in cases {
            for tools in [false, true] {
                let payload = if tools {
                    tool_stream_body(None, true)
                } else {
                    plain_stream_body(None, true)
                };
                let body =
                    post_stream(gated_app_final_text(parts, last_on_final).await, payload).await;
                let events = sse_events(&body);
                // One token per part, each counted in exactly one frame.
                assert_eq!(frame_tokens(&events), parts.len() as u64, "{body}");
                assert_kinds_apart(&events, &body);
                assert_eq!(streamed_reasoning(&events), reasoning, "{body}");
                assert_eq!(streamed_content(&events), content, "{body}");
                let frame = content_frame_with(&events, marker);
                assert!(
                    frame["choices"][0]["delta"]
                        .get("reasoning_content")
                        .is_none(),
                    "{body}"
                );
                assert_eq!(finish_reasons(&events), ["stop"], "{body}");
                let choices: Vec<&Value> = events
                    .iter()
                    .filter(|e| !e["choices"].as_array().unwrap().is_empty())
                    .collect();
                assert_eq!(
                    choices.last().unwrap()["choices"][0]["finish_reason"],
                    "stop",
                    "{body}"
                );
            }
        }
    }

    /// Reasoning, answer text and a call on one final chunk: the reasoning
    /// and the text go out in separate frames ahead of the call.
    #[tokio::test]
    async fn tool_stream_sends_final_reasoning_and_text_apart_before_the_call() {
        let last = format!("<think>plan</think>Checking. {WEATHER_CALL}");
        let parts = [last.as_str()];
        let body = post_stream(
            gated_app_final_text(&parts, true).await,
            tool_stream_body(None, true),
        )
        .await;
        let events = sse_events(&body);
        assert_eq!(frame_tokens(&events), 1, "{body}");
        assert_kinds_apart(&events, &body);
        assert_eq!(streamed_reasoning(&events), "plan", "{body}");
        assert_eq!(streamed_content(&events), "Checking. ", "{body}");
        let frame = content_frame_with(&events, "Checking.");
        assert!(
            frame["choices"][0]["delta"]
                .get("reasoning_content")
                .is_none(),
            "{body}"
        );
        let calls = streamed_tool_calls(&events);
        assert_eq!(calls.len(), 1, "{body}");
        assert_eq!(calls[0][0]["function"]["name"], "get_weather", "{body}");
        assert_eq!(finish_reasons(&events), ["tool_calls"], "{body}");
    }

    /// A plain stream that ends without a final chunk (cancelled) sends the
    /// text the split still held, as the tool stream does.
    #[tokio::test]
    async fn stream_ending_without_a_final_chunk_sends_the_held_text() {
        let (app, _release, runner) = start_gated(
            &["<think>a</thi", "nk>never"],
            false,
            false,
            Config {
                chat_template: ChatTemplateConfig {
                    template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()),
                    bos_token: None,
                    eos_token: None,
                },
                ..Config::default()
            },
        )
        .await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(plain_stream_body(None, true).to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let mut stream = resp.into_body().into_data_stream();
        let first = loop {
            let frame = tokio::time::timeout(std::time::Duration::from_secs(10), stream.next())
                .await
                .expect("first frame while generation is gated")
                .expect("body still open")
                .unwrap();
            if !frame.is_empty() {
                break String::from_utf8(frame.to_vec()).unwrap();
            }
        };
        let events = sse_events(&first);
        assert_eq!(streamed_reasoning(&events), "a", "{first}");
        let task_id = events[0]["id"].as_str().unwrap().to_owned();
        runner.cancel(&task_id);
        let mut rest = String::new();
        while let Some(frame) = stream.next().await {
            rest.push_str(std::str::from_utf8(&frame.unwrap()).unwrap());
        }
        assert!(rest.ends_with("data: [DONE]\n\n"), "{rest}");
        let all = format!("{first}{rest}");
        let events = sse_events(&all);
        assert_eq!(streamed_reasoning(&events), "a</thi", "{all}");
        assert_eq!(streamed_content(&events), "", "{all}");
    }

    /// Engine chunks of a Qwen3 `/no_think` reply: an empty reasoning block.
    const NO_THINK_PARTS: [&str; 5] = ["<think>", "\n\n", "</think>", "\n\n", "Hi"];

    /// A reply's reasoning and content, non-streamed and streamed (plain and
    /// with tools), with the usage details each carried. Streamed frames must
    /// carry every part's token.
    async fn reasoning_three_ways(parts: &[&str]) -> Vec<(Option<String>, String, Value)> {
        let mut out = Vec::new();
        let (status, body) = post_chat(
            gated_app_released(parts).await,
            serde_json::json!({"model":"mock-model","messages":[{"role":"user","content":"hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let m = &body["choices"][0]["message"];
        out.push((
            m["reasoning_content"].as_str().map(str::to_owned),
            m["content"].as_str().unwrap().to_owned(),
            body["usage"]["completion_tokens_details"].clone(),
        ));
        for payload in [plain_stream_body(None, true), tool_stream_body(None, true)] {
            let body = post_stream(gated_app_released(parts).await, payload).await;
            let events = sse_events(&body);
            assert_eq!(frame_tokens(&events), parts.len() as u64, "{body}");
            let has_reasoning = events
                .iter()
                .any(|e| e["choices"][0]["delta"].get("reasoning_content").is_some());
            let usage = events
                .iter()
                .find_map(|e| e.get("usage"))
                .unwrap_or_else(|| panic!("no usage frame: {body}"));
            out.push((
                has_reasoning.then(|| streamed_reasoning(&events)),
                streamed_content(&events),
                usage["completion_tokens_details"].clone(),
            ));
        }
        out
    }

    /// Whitespace-only reasoning (a `/no_think` reply) is not reasoning: no
    /// `reasoning_content` anywhere, but the details stay, since a reasoning
    /// block was seen.
    #[tokio::test]
    async fn whitespace_only_reasoning_is_not_reasoning() {
        for (reasoning, content, details) in reasoning_three_ways(&NO_THINK_PARTS).await {
            assert_eq!(reasoning, None);
            assert_eq!(content, "Hi");
            assert!(details.is_object(), "{details}");
        }
    }

    /// Normal reasoning keeps its bytes verbatim, newlines included.
    #[tokio::test]
    async fn reasoning_keeps_its_leading_and_trailing_newlines() {
        let parts = ["<think>", "\nplan\n", "</think>", "answer"];
        for (reasoning, content, details) in reasoning_three_ways(&parts).await {
            assert_eq!(reasoning.as_deref(), Some("\nplan\n"));
            assert_eq!(content, "answer");
            assert!(details.is_object(), "{details}");
        }
    }

    /// Leading whitespace in reasoning is held, then released with the first
    /// text, not sent as its own frame.
    #[tokio::test]
    async fn leading_reasoning_whitespace_goes_out_with_the_first_text() {
        let body = post_stream(
            gated_app_released(&["<think>", "\n", "\n", "plan", "</think>", "a"]).await,
            plain_stream_body(None, false),
        )
        .await;
        let events = sse_events(&body);
        let first = events
            .iter()
            .find_map(|e| e["choices"][0]["delta"]["reasoning_content"].as_str())
            .unwrap_or_else(|| panic!("no reasoning: {body}"));
        assert_eq!(first, "\n\nplan", "{body}");
        assert_eq!(frame_tokens(&events), 6, "{body}");
    }
}
