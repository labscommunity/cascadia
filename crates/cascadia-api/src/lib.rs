//! OpenAI-compatible HTTP server.
//!
//! Mirrors the subset of `cascadia/api/server.py` needed for parity with PR
//! #2's e2e bench: `/health`, `/v1/models`, `/v1/chat/completions`
//! (non-streaming + SSE streaming), plus `/v1/responses` (see `responses`). Tools, logprobs, /events, /state,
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

pub mod errors;
mod media;
pub use media::{
    check_request_pixels, image_url_bytes, is_remote, source_size, FetchPolicy, MediaConfig, Remote,
};
pub mod media_setup;
mod video;
pub use media_setup::{attach_ffmpeg, media_setup, MediaEngine, MediaSetup};
pub use video::{video_url_bytes, Ffmpeg};
mod responses;
pub mod validate;
pub use responses::{ReasoningParam, ResponsesRequest};

/// Tokens a chunk contributes to the cumulative counter. The convention
/// (engine `n_tokens` authoritative, else one per non-empty chunk — #55)
/// lives on [`cascadia_types::Chunk::token_count`] so the API's `usage`,
/// the dashboard counters, and the runner's Prometheus metrics can never
/// drift apart; this alias keeps the historical call sites and tests.
fn chunk_token_count(chunk: &cascadia_types::Chunk) -> u32 {
    chunk.token_count()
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

/// An error response in the OpenAI shape:
/// `{"error":{"message","type","param","code"}}`. The SDKs read
/// `error.message`; a bare `{"error":"..."}` string surfaces as a generic
/// failure with the reason lost. `type` follows OpenAI's split: a 4xx is the
/// caller's (`invalid_request_error`), a 5xx is ours (`server_error`).
fn api_error(status: StatusCode, message: impl Into<String>, code: Option<&str>) -> Response {
    api_error_for(status, message, None, code)
}

/// [`api_error`] naming the request field at fault in `param`, as OpenAI
/// does for a refused parameter (`"tools"`, `"input[0].content[1]"`).
fn api_error_for(
    status: StatusCode,
    message: impl Into<String>,
    param: Option<&str>,
    code: Option<&str>,
) -> Response {
    let body = errors::error_body(status, &message.into(), param, code);
    (status, Json(body)).into_response()
}

/// A non-streamed chat or completion that ended without finishing: its task
/// was cancelled (`/v1/cancel`, which ends the stream with no final chunk,
/// or the engine's own `Cancelled` end). Its partial text is not an answer,
/// so it is not sent as a 200 with `finish_reason: "stop"`; a 400 is not
/// retried by the OpenAI SDKs (408, 409, 429 and 5xx are) and says nothing
/// about the pipeline's readiness. `/v1/responses` answers the same end as
/// `status: "cancelled"`.
fn cancelled_response() -> Response {
    api_error_for(
        StatusCode::BAD_REQUEST,
        "The request was cancelled before it finished.",
        None,
        Some("request_cancelled"),
    )
}

/// The task ended without finishing (see [`cancelled_response`]): no final
/// chunk, or a final chunk that ends `Cancelled`.
fn ended_cancelled(end: Option<cascadia_types::FinishReason>) -> bool {
    matches!(end, None | Some(cascadia_types::FinishReason::Cancelled))
}

/// `Json<T>` whose rejections (bad JSON, wrong field types, unsupported
/// content parts) come back as an OpenAI-shaped error instead of axum's
/// plain-text 400/415/422.
struct OpenAiJson<T>(T);

#[axum::async_trait]
impl<S, T> axum::extract::FromRequest<S> for OpenAiJson<T>
where
    Json<T>: axum::extract::FromRequest<S, Rejection = axum::extract::rejection::JsonRejection>,
    S: Send + Sync,
    AppState: axum::extract::FromRef<S>,
{
    type Rejection = Response;

    async fn from_request(req: axum::extract::Request, state: &S) -> Result<Self, Self::Rejection> {
        match Json::<T>::from_request(req, state).await {
            Ok(Json(v)) => Ok(Self(v)),
            Err(rej) => {
                count_rejected("malformed_body");
                // A body over the limit keeps its 413; everything else is
                // the caller's malformed request.
                if rej.status() == StatusCode::PAYLOAD_TOO_LARGE {
                    // axum's own text ("length limit exceeded") names no
                    // cause. Images (and videos) are the usual one, and a
                    // server whose model takes none grants them no allowance.
                    let video = <AppState as axum::extract::FromRef<S>>::from_ref(state)
                        .media
                        .as_deref()
                        .is_some_and(|m| m.max_videos > 0);
                    let msg = if video {
                        "request body is larger than this server accepts; if it carries \
                         images or videos, send fewer or smaller images or a shorter video \
                         (the operator sets the video allowance with `--api-max-video-mb`)"
                    } else {
                        "request body is larger than this server accepts; if it carries \
                         images, check that the model accepts image input \
                         (`input_modalities` in `/v1/models`) and send fewer or smaller images"
                    };
                    return Err(api_error(StatusCode::PAYLOAD_TOO_LARGE, msg, None));
                }
                Err(api_error(
                    StatusCode::BAD_REQUEST,
                    rejection_message(&rej),
                    None,
                ))
            }
        }
    }
}

/// The caller-facing reason for a body that did not parse: serde's message
/// with its JSON path (`messages[0]: missing field ...`), without axum's
/// "Failed to deserialize the JSON body into the target type" wrapper or the
/// `at line N column M` position, which OpenAI's errors do not carry either.
fn rejection_message(rej: &axum::extract::rejection::JsonRejection) -> String {
    use axum::extract::rejection::JsonRejection;
    use std::error::Error as _;
    let inner = match rej {
        JsonRejection::JsonDataError(e) => e.source().map(|s| s.to_string()),
        JsonRejection::JsonSyntaxError(e) => e
            .source()
            .map(|s| format!("request body is not valid JSON: {s}")),
        JsonRejection::MissingJsonContentType(_) => {
            Some("request must have `Content-Type: application/json`".into())
        }
        _ => None,
    };
    let msg = inner.unwrap_or_else(|| rej.body_text());
    strip_json_position(&msg).to_string()
}

/// `"... at line 1 column 139"` -> `"..."`.
fn strip_json_position(msg: &str) -> &str {
    if let Some(at) = msg.rfind(" at line ") {
        let tail = &msg[at + " at line ".len()..];
        let mut it = tail.splitn(3, ' ');
        if let (Some(line), Some("column"), Some(col)) = (it.next(), it.next(), it.next()) {
            if line.parse::<u64>().is_ok() && col.parse::<u64>().is_ok() {
                return &msg[..at];
            }
        }
    }
    msg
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
    /// ov-genai: when the template refuses a tool-less request
    /// (`raise_exception`, e.g. Gemma-2 on a system turn, Mistral on
    /// non-alternating roles), render it again on the last user turn alone
    /// and serve that, logging the refusal — the single-turn prompt ov-genai
    /// served before the API rendered its template. Other engines, tool
    /// requests and a refused single turn keep the 400.
    pub single_turn_on_template_reject: bool,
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
    /// It publishes the `readiness` cause and is written only while that
    /// cause's lock is held.
    pub ready: Arc<std::sync::atomic::AtomicBool>,
    /// Decision models (`decision.json` next to the weights): serves `/v1/systemone`. `None` for a
    /// plain chat model, which answers decision routes with 501.
    pub decisions: Option<Arc<decisions::DecisionService>>,
    /// `--decision-dump FILE`, opened once at startup (0600, no symlinks): one JSON line per
    /// decision pass. Records request-derived token ids.
    pub decision_dump: Option<Arc<DecisionDump>>,
    /// See [`Config::media`].
    pub media: Option<Arc<MediaConfig>>,
    /// See [`Config::no_media_reason`].
    pub no_media_reason: Option<Arc<str>>,
    /// Bytes of a chat request's text (everything but its image URLs), when
    /// the body limit was raised for images: [`Config::max_body_bytes`]. A
    /// text-only body may then be as large as the image allowance, and its
    /// text is scanned and templated before the prompt cap applies, so it is
    /// held to the limit a text-only server has. `None` without images.
    pub max_text_bytes: Option<usize>,
    /// Image decodes running at once, across all requests. Each can hold a
    /// full-size source image, so this bounds the API's decode memory to
    /// about this many times the largest accepted image.
    pub decode_permits: Arc<Semaphore>,
    /// See [`Config::stall_after`].
    pub stall_after: std::time::Duration,
    /// See [`Config::in_call_bound`].
    pub in_call_bound: Option<std::time::Duration>,
    /// Why the server is unready, if it is; `ready` publishes it. See
    /// [`ReadinessState`].
    pub(crate) readiness: Arc<std::sync::Mutex<ReadinessState>>,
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

/// See [`AppState::decode_permits`].
const MAX_CONCURRENT_DECODES: usize = 2;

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
    /// See [`AppState::single_turn_on_template_reject`]. Set by the CLI for ov-genai.
    pub single_turn_on_template_reject: bool,
    /// See [`MarkerDialect`]; the CLI loads it with [`MarkerDialect::load`].
    pub marker_dialect: Option<MarkerDialect>,
    /// See [`AppState::decisions`]; the CLI loads it with [`decisions::DecisionService::load`].
    pub decisions: Option<Arc<decisions::DecisionService>>,
    /// See [`AppState::decision_dump`]. Startup only (the CLI's `--decision-dump`), never an env var.
    pub decision_dump: Option<std::path::PathBuf>,
    /// Stop writing the dump once a request's lines would take it past this many bytes; no later
    /// request is written either (`None`: unlimited).
    pub decision_dump_max_bytes: Option<u64>,
    /// Image input settings; `None` (the default) when the served model takes
    /// no images, so every `image_url` part is a 400. Raises the body limit of
    /// the routes that carry images (`/v1/chat/completions`, `/v1/responses`)
    /// by [`MediaConfig::max_request_image_bytes`]; their text stays held to
    /// `max_body_bytes` (see [`AppState::max_text_bytes`]).
    pub media: Option<MediaConfig>,
    /// Why a model with a vision encoder still takes no images (no `media`),
    /// appended to the 400 that refuses them, so the caller learns what
    /// serves them instead (Pixtral on ov-genai).
    pub no_media_reason: Option<String>,
    /// How long a media route's body may take to arrive once it holds an
    /// in-flight slot (see `gate_media_body`): past it the slot is freed and
    /// the request answered `408`. 30 s carries the largest allowed body
    /// (about 69 MB) at under 20 Mbit/s.
    pub media_body_timeout: std::time::Duration,
    /// How long the engine may step without real output, with requests in
    /// flight, before a capacity 503 marks the server unready; it also sets
    /// the floor of [`Config::in_call_bound`] (see [`STALL_SECS`] and
    /// [`track_pipeline_health`]).
    /// [`STALL_SECS`] by default.
    pub stall_after: std::time::Duration,
    /// How long one engine call on a pipeline stage may go with no bytes from
    /// another stage, counted from its start or its last bytes (whichever is
    /// later), before it counts as stuck. `None` (the default): the longer of
    /// [`IN_CALL_FACTOR`] ×
    /// `stall_after` and the transport's wait for a prefill's reply
    /// ([`cascadia_runner::prefill_reply_wait`]), read at each check.
    pub in_call_bound: Option<std::time::Duration>,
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
            single_turn_on_template_reject: false,
            marker_dialect: None,
            decisions: None,
            decision_dump: None,
            decision_dump_max_bytes: None,
            media: None,
            no_media_reason: None,
            media_body_timeout: std::time::Duration::from_secs(30),
            stall_after: std::time::Duration::from_secs(STALL_SECS),
            in_call_bound: None,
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
        // Processor exports (LLaVA-NeXT-Video) keep the template only in
        // chat_template.json, as `{"chat_template": "..."}`; transformers
        // reads it from there too.
        .or_else(|| {
            std::fs::read(tok_dir.join("chat_template.json"))
                .ok()
                .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                .and_then(|j| j.get("chat_template")?.as_str().map(str::to_owned))
        })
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
        single_turn_on_template_reject: cfg.single_turn_on_template_reject,
        effort_words: false,
        marker_dialect: cfg.marker_dialect.clone(),
        ready: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        decisions: cfg.decisions.clone(),
        decision_dump,
        media: cfg.media.clone().map(Arc::new),
        no_media_reason: cfg.no_media_reason.as_deref().map(Arc::from),
        max_text_bytes: cfg.media.as_ref().map(|_| cfg.max_body_bytes),
        decode_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_DECODES)),
        stall_after: cfg.stall_after,
        in_call_bound: cfg.in_call_bound,
        readiness: Arc::new(std::sync::Mutex::new(ReadinessState::Ready)),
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
    // The routes that carry images get the image allowance on top of the
    // text limit; every other route keeps the text limit alone.
    // A server that decodes videos adds their allowance too.
    let image_body_bytes = cfg
        .max_body_bytes
        .saturating_add(cfg.media.as_ref().map_or(0, |m| {
            // Frame lists need no ffmpeg, so the room is there whenever a
            // request may carry a video.
            media::base64_len(m.max_request_image_bytes).saturating_add(if m.max_videos > 0 {
                media::base64_len(m.max_request_video_bytes)
            } else {
                0
            })
        }));
    let image_body_limit = DefaultBodyLimit::max(image_body_bytes);
    // The raised limit lets each such body be tens of MB, read and parsed
    // before the handler's in-flight gate: bound how many are in flight
    // before any is read (see `gate_media_body`).
    let media_gate = axum::middleware::from_fn_with_state(
        cfg.media.as_ref().map(|_| MediaGate {
            slots: Arc::new(Semaphore::new(cfg.max_concurrent_requests)),
            max_body_bytes: image_body_bytes,
            body_timeout: cfg.media_body_timeout,
        }),
        gate_media_body,
    );
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route(
            "/v1/chat/completions",
            post(chat_completions)
                .layer(image_body_limit)
                .layer(media_gate.clone()),
        )
        .route("/v1/completions", post(completions))
        .route("/v1/decisions", post(decisions::openai::decide))
        .route("/v1/systemone", post(decisions::handler::decide))
        .route(
            "/v1/responses",
            post(responses::create_response)
                .layer(image_body_limit)
                .layer(media_gate),
        )
        .route("/v1/cancel/:task_id", post(cancel))
        .with_state(state)
        // Flip `ready` from each completion's final status so /health tracks the
        // pipeline (a peer-link drop fails generation with a 5xx before streaming
        // starts, so the response status is authoritative for that case). A
        // stream's 200 is not a success here: the stream notes its own outcome
        // when it finishes or fails (`note_stream_chunk`).
        .layer(axum::middleware::from_fn_with_state(
            mw_state,
            track_pipeline_health,
        ))
        // Cap the JSON body so an attacker can't OOM the server with
        // a multi-GB request. Apply at router level so it applies to
        // every route; the image routes' own layer (inner, so it wins)
        // raises theirs.
        .layer(DefaultBodyLimit::max(cfg.max_body_bytes))
        // Request count + latency per matched route (#16), so it observes
        // rejections from the inner layers too.
        .layer(axum::middleware::from_fn(track_http_metrics))
        // Outermost: unknown routes, wrong methods and plain-text rejections
        // under /v1/ answer in the OpenAI error shape. A server that merges
        // this router with another must apply it again after the merge.
        .layer(axum::middleware::from_fn(errors::openai_error_bodies))
}

/// See [`gate_media_body`].
#[derive(Clone)]
struct MediaGate {
    /// [`Config::max_concurrent_requests`] slots.
    slots: Arc<Semaphore>,
    /// The media routes' body limit; reading stops one byte past it.
    max_body_bytes: usize,
    /// See [`Config::media_body_timeout`].
    body_timeout: std::time::Duration,
}

/// Request middleware on the routes whose body limit images raise: a slot
/// out of [`Config::max_concurrent_requests`], taken before the body is
/// read and held until the handler returns (by then the body is dropped; a
/// stream's generation holds the in-flight permit instead). Without
/// it, any number of callers could each have a body of the full media
/// allowance buffered and parsed before the in-flight gate refused them.
/// No slot is the in-flight gate's capacity 503, the body never read. A
/// server without images (`None`) passes every request through.
///
/// The body is read here, by [`Config::media_body_timeout`]: a client that
/// sends its headers and then trickles (or stalls) would otherwise hold its
/// slot for as long as it likes, and a few such clients every slot. Past the
/// deadline the slot is freed and the request gets a `408`. Reading stops
/// one byte past the route's limit; the handler's body limit then answers
/// with its usual `413`.
async fn gate_media_body(
    State(gate): State<Option<MediaGate>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let Some(gate) = gate else {
        return next.run(req).await;
    };
    let Ok(permit) = gate.slots.try_acquire_owned() else {
        count_rejected("capacity");
        return capacity_refusal();
    };
    let (parts, body) = req.into_parts();
    let read = async {
        let mut buf = bytes::BytesMut::new();
        let mut chunks = body.into_data_stream();
        while let Some(chunk) = chunks.next().await {
            buf.extend_from_slice(&chunk?);
            if buf.len() > gate.max_body_bytes {
                break;
            }
        }
        Ok::<_, axum::Error>(buf.freeze())
    };
    let body = match tokio::time::timeout(gate.body_timeout, read).await {
        Ok(Ok(body)) => body,
        Ok(Err(_)) => {
            count_rejected("malformed_body");
            return api_error(
                StatusCode::BAD_REQUEST,
                "could not read the request body",
                None,
            );
        }
        Err(_) => {
            count_rejected("malformed_body");
            return api_error(
                StatusCode::REQUEST_TIMEOUT,
                format!(
                    "the request body did not arrive within {} s",
                    gate.body_timeout.as_secs_f32()
                ),
                None,
            );
        }
    };
    let resp = next
        .run(axum::extract::Request::from_parts(parts, Body::from(body)))
        .await;
    drop(permit);
    resp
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

/// Marks a 503 that refused a request for want of capacity (the in-flight
/// gate, or the engine's full queue). Also tagged [`PreEngineFailure`]; this
/// marker lets [`track_pipeline_health`] still mark a stalled server unready
/// (see [`STALL_SECS`]).
#[derive(Clone, Copy)]
struct CapacityRefusal;

/// Default [`Config::stall_after`]. With requests in flight on a multi-stage
/// pipeline, the pipeline is stalled, and a capacity 503 marks the server
/// unready, when the engine keeps stepping (calls shorter than
/// [`cascadia_runner::STEP_GAP`]) but has produced no real output (a token or
/// a final, not a progress marker or an error) for longer than this, or when
/// one engine call (a step, or a task's submit) has had no bytes from another
/// stage for the in-call bound ([`in_call_bound_ms`]: at least
/// [`IN_CALL_FACTOR`] × this) since its start or its last bytes. A busy
/// server returns from its steps with output; a wedged pipeline (a peer that
/// stopped answering) sits in one call, or fails every step, while it holds
/// every slot; a failed step's error also reaches its stream, which marks the
/// server unready on its own. The engine steps only while a stream is read, so clients that open
/// streams and never read them leave it idle, never stalled.
pub const STALL_SECS: u64 = 60;
/// How many stall bounds one engine call on a stage of a pipeline may take,
/// at least, before it counts as stalled. The transport waits up to ten
/// receive timeouts for a prefill's reply (`cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR`),
/// and a first stage's own prefill of a long prompt can take minutes, so a
/// call shorter than this is the pipeline working, not a wedged one. When the
/// transport's wait is longer (a raised `CASCADIA_ACTIVATION_TIMEOUT_SECS`),
/// that wait is the bound instead ([`in_call_bound_ms`]).
pub const IN_CALL_FACTOR: u32 = 10;

/// How long one engine call on a pipeline stage may go without bytes from
/// another stage before it counts as stuck, in ms: the longer of
/// [`IN_CALL_FACTOR`] × `stall_after` and `prefill_wait`, the transport's own
/// wait for one prefill reply. It bounds one reply's wait, so it is measured
/// from the call's start or the last bytes that arrived during it, whichever
/// is later ([`stall_evidence`]): a call that chains many bounded waits (a
/// chunked prefill) stays busy as long as each reply arrives.
fn in_call_bound_ms(stall_after: std::time::Duration, prefill_wait: std::time::Duration) -> u64 {
    let ms = |d: std::time::Duration| u64::try_from(d.as_millis()).unwrap_or(u64::MAX);
    ms(stall_after)
        .saturating_mul(u64::from(IN_CALL_FACTOR))
        .max(ms(prefill_wait))
}

/// The 503 for a request past the in-flight cap: `Retry-After` tells the
/// client when to come back, and [`PreEngineFailure`] keeps it out of
/// readiness. A busy node is not a broken one, and since a streamed request's
/// 200 goes out when its stream starts, a capacity 503 that latched `/health`
/// might never see the 2xx that clears it.
fn capacity_refusal() -> Response {
    let mut resp = api_error(
        StatusCode::SERVICE_UNAVAILABLE,
        "engine at capacity; retry after current requests complete",
        None,
    );
    resp.extensions_mut().insert(PreEngineFailure);
    resp.extensions_mut().insert(CapacityRefusal);
    errors::with_retry_after(resp, errors::RETRY_AFTER_SECS)
}

/// Whether the engine counts as stepping, and since when it has stepped
/// without real output, are judged on this window: a call that ended within
/// it (or one still running) means a stream is driving the engine.
fn stepping_window_ms(bound_ms: u64) -> u64 {
    u64::try_from(cascadia_runner::STEP_GAP.as_millis())
        .unwrap_or(u64::MAX)
        .min(bound_ms / 2)
}

/// The stall rule on one reading of the engine's activity (all in
/// [`cascadia_runner::monotonic_ms`]): `Some(evidence)` when the pipeline is
/// stalled, where `evidence` is the time the stall is measured from (the
/// stuck call's start or the last bytes it heard from another stage, or the
/// start of the output-less stretch); `None`
/// otherwise. A stretch without output starts at the later of the last real
/// output and the start of the current run of steps, so time spent idle
/// before a burst never counts.
///
/// A stage is stuck when it has been in one engine call with no bytes from
/// another stage for `in_call_ms` ([`in_call_bound_ms`]), the longest a single
/// reply may take: measured from the later of the call's start and
/// [`cascadia_runner::EngineActivity::last_link_progress_ms`]. A long call that
/// keeps hearing from another stage (a chunked prefill gets one reply per
/// chunk, sparse-moe syncs every 256 prompt tokens) is slow, not stuck; one
/// whose peer went silent is caught one full bound after the last byte. While
/// a call runs longer than a step's gap the stretch-without-output rule
/// doesn't count it either.
///
/// Only a stage of a multi-stage pipeline can stall this way: its calls wait
/// on peers. On a single-stage server ([`cascadia_runner::EngineActivity::pipelined`]
/// false) a long call is the engine's own work (a whole answer in one call,
/// as stateful `ov-genai` and single-stage `sparse-moe` run it, or a long
/// prefill), so a capacity 503 there is a busy server, never a stalled one.
fn stall_evidence(
    a: &cascadia_runner::EngineActivity,
    now: u64,
    bound_ms: u64,
    in_call_ms: u64,
) -> Option<u64> {
    if !a.pipelined {
        return None;
    }
    if let Some(since) = a.busy_since_ms {
        let in_call = now.saturating_sub(since);
        // Bytes from another stage during the call show it is still
        // answering; bytes from before the call say nothing about it.
        let heard = since.max(a.last_link_progress_ms);
        if now.saturating_sub(heard) > in_call_ms {
            return Some(heard);
        }
        // One call longer than a step's gap is the stage working on one
        // thing (a prefill, or a wait the transport still bounds), not a run
        // of steps that keep returning without output.
        if in_call > stepping_window_ms(bound_ms) {
            return None;
        }
    }
    let stepping = a.busy_since_ms.is_some()
        || (a.last_step_end_ms != 0
            && now.saturating_sub(a.last_step_end_ms) <= stepping_window_ms(bound_ms));
    if !stepping {
        return None;
    }
    let quiet_since = a.last_output_ms.max(a.stepping_since_ms);
    (now.saturating_sub(quiet_since) > bound_ms).then_some(quiet_since)
}

/// Requests are in flight and the engine is stalled ([`stall_evidence`]).
fn pipeline_stalled(state: &AppState) -> Option<u64> {
    if state.stats.requests_in_flight.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let bound = u64::try_from(state.stall_after.as_millis()).unwrap_or(u64::MAX);
    let in_call = match state.in_call_bound {
        Some(d) => u64::try_from(d.as_millis()).unwrap_or(u64::MAX),
        None => in_call_bound_ms(state.stall_after, cascadia_runner::prefill_reply_wait()),
    };
    stall_evidence(
        &state.runner.activity(),
        cascadia_runner::monotonic_ms(),
        bound,
        in_call,
    )
}

/// Why the server is unready, if it is. Every change to it, and to
/// [`AppState::ready`] which publishes it, happens under one lock
/// ([`Health`]), so readiness changes form a sequence: no interleaving of a
/// pipeline 5xx, a success, a stall and a `/health` heal can leave `ready`
/// disagreeing with the cause, or let a heal undo a 5xx before its time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ReadinessState {
    /// Ready.
    #[default]
    Ready,
    /// A completion failed with a 5xx that points at the pipeline, most
    /// recently at `since_ms` ([`cascadia_runner::monotonic_ms`]). A success
    /// clears it; so does `/health` once nothing is in flight and
    /// [`Config::stall_after`] has passed since the failure
    /// ([`heal_unready`]), as no request is left to report the pipeline
    /// either way.
    Pipeline { since_ms: u64 },
    /// A capacity 503 met a stalled pipeline ([`pipeline_stalled`]);
    /// `evidence_ms` is the time the stall is measured from
    /// ([`cascadia_runner::monotonic_ms`]). `/health` clears it once the
    /// engine has produced real output after it or no request is in flight,
    /// and a success clears it too.
    Stall { evidence_ms: u64 },
}

/// The readiness of [`AppState`], borrowed together: the cause
/// ([`AppState::readiness`]) and the published `ready` flag, written only
/// while the cause's lock is held.
struct Health<'a> {
    ready: &'a std::sync::atomic::AtomicBool,
    cause: &'a std::sync::Mutex<ReadinessState>,
}

impl<'a> Health<'a> {
    fn of(state: &'a AppState) -> Self {
        Self {
            ready: &state.ready,
            cause: &state.readiness,
        }
    }

    /// Runs `change` on the cause under its lock and publishes the result
    /// to `ready` before the lock is released. A lock poisoned by a panic
    /// elsewhere still holds a valid cause, so it is used as it is.
    fn transition(&self, change: impl FnOnce(ReadinessState) -> ReadinessState) {
        let mut cause = self
            .cause
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *cause = change(*cause);
        self.ready
            .store(*cause == ReadinessState::Ready, Ordering::SeqCst);
    }
}

/// A capacity 503 met a stalled pipeline: unready from a stall measured
/// from `evidence`. A pipeline 5xx's unready state stays that kind, with its
/// own heal ([`heal_unready`]). An existing stall keeps the
/// newer evidence: requests measure it before taking the lock, so an older
/// reading can arrive last, and output older than the newer reading must
/// not clear the mark.
fn note_stall(h: &Health, evidence: u64) {
    h.transition(|cause| match cause {
        ReadinessState::Pipeline { .. } => cause,
        ReadinessState::Ready => ReadinessState::Stall {
            evidence_ms: evidence,
        },
        ReadinessState::Stall { evidence_ms } => ReadinessState::Stall {
            evidence_ms: evidence_ms.max(evidence),
        },
    });
}

/// A completion returned 2xx: ready, whatever the cause was.
fn note_success(h: &Health) {
    h.transition(|_| ReadinessState::Ready);
}

/// A completion failed with a 5xx that points at the pipeline, at `now_ms`
/// ([`cascadia_runner::monotonic_ms`]): unready, whatever the cause was,
/// until a success or [`heal_unready`].
fn note_failure(h: &Health, now_ms: u64) {
    h.transition(|_| ReadinessState::Pipeline { since_ms: now_ms });
}

/// Readiness from one chunk of a streamed completion. Its 200 went out when
/// the stream started, so [`track_pipeline_health`] cannot read the outcome
/// from the status: the stream notes it here. An engine error that
/// [`classify_chunk_error`] puts on the pipeline (a 5xx) is a failure, as it
/// is for a non-streamed answer; a real final chunk is the success. A
/// client-fault error, a final chunk that ends `Cancelled` (the stream did
/// not finish, as the usage frame and the Responses end read it), and every
/// other chunk change nothing, so a stream the client abandons before its
/// end leaves readiness as it was.
fn note_stream_chunk(state: &AppState, chunk: &cascadia_types::Chunk) {
    match &chunk.error {
        Some(reason) => {
            if classify_chunk_error(reason, "").0.is_server_error() {
                note_failure(&Health::of(state), cascadia_runner::monotonic_ms());
            }
        }
        None if chunk.is_final
            && chunk.finish_reason != Some(cascadia_types::FinishReason::Cancelled) =>
        {
            note_success(&Health::of(state))
        }
        None => {}
    }
}

/// `/health`'s heal, at `now_ms` with the stall bound `bound_ms` (both in
/// [`cascadia_runner::monotonic_ms`]).
///
/// Unready from a stall, and either the engine has produced real output
/// after the stall's evidence time (the pipeline is moving again) or nothing
/// is in flight (the stall rule needs work in flight to see a stall; if the
/// pipeline is still broken, the next capacity 503 under load marks it
/// again). A drained server whose clients have given up their streams would
/// otherwise stay unready with nothing left to step.
///
/// Unready from a pipeline 5xx (a non-streamed failure, or a stream that
/// ended with the pipeline's own failure), nothing in flight, and more than
/// `bound_ms` since the last such failure: ready again. A load balancer or a
/// readiness probe that gates traffic on `/health` would otherwise never send
/// the success that clears it, so one peer blip would drain the node for
/// good. If the pipeline is still broken, the next request fails and marks
/// it again; while requests are in flight they report it themselves.
///
/// `observe` reads the last real output time and the requests in flight; it
/// runs under the lock, so both are read after any mark it could clear was
/// noted.
fn heal_unready(h: &Health, now_ms: u64, bound_ms: u64, observe: impl FnOnce() -> (u64, u64)) {
    h.transition(|cause| match cause {
        ReadinessState::Stall { evidence_ms } => {
            let (last_output_ms, in_flight) = observe();
            if last_output_ms > evidence_ms || in_flight == 0 {
                ReadinessState::Ready
            } else {
                cause
            }
        }
        ReadinessState::Pipeline { since_ms } => {
            let (_, in_flight) = observe();
            if in_flight == 0 && now_ms.saturating_sub(since_ms) > bound_ms {
                ReadinessState::Ready
            } else {
                cause
            }
        }
        ReadinessState::Ready => cause,
    });
}

/// Response middleware: for completion routes, flip `AppState.ready` from the
/// response status (5xx → not ready, 2xx → ready) so `/health` reflects whether
/// the pipeline is actually serving. Non-completion routes don't touch it.
/// A stream's 200 is sent before generation runs, so it is not a success
/// here: the stream notes its own outcome ([`note_stream_chunk`]).
/// 5xx responses tagged [`PreEngineFailure`] are excluded — they say nothing
/// about the pipeline — except a [`CapacityRefusal`] while the pipeline is
/// stalled ([`pipeline_stalled`]): a wedged step holds every slot, so every
/// new request is a capacity 503 and nothing else would ever mark it unready.
/// Such a mark is noted as [`ReadinessState::Stall`] so `/health` can
/// clear it when the engine moves again or nothing is left in flight, with
/// no completion to send a 2xx.
async fn track_pipeline_health(
    axum::extract::State(state): axum::extract::State<AppState>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let is_completion = matches!(
        req.uri().path(),
        "/v1/chat/completions" | "/v1/completions" | "/v1/responses"
    );
    let resp = next.run(req).await;
    if is_completion {
        let s = resp.status();
        let ext = resp.extensions();
        if s.is_server_error() && ext.get::<PreEngineFailure>().is_none() {
            note_failure(&Health::of(&state), cascadia_runner::monotonic_ms());
        } else if s.is_server_error() && ext.get::<CapacityRefusal>().is_some() {
            if let Some(evidence) = pipeline_stalled(&state) {
                note_stall(&Health::of(&state), evidence);
            }
        } else if s.is_success() && !is_event_stream(&resp) {
            note_success(&Health::of(&state));
        }
    }
    resp
}

/// The response is an SSE stream (`Content-Type: text/event-stream`).
fn is_event_stream(resp: &axum::response::Response) -> bool {
    resp.headers()
        .get(header::CONTENT_TYPE)
        .is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream"))
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

async fn health(
    axum::extract::State(state): axum::extract::State<AppState>,
) -> (StatusCode, Json<HealthResponse>) {
    use std::sync::atomic::Ordering;
    // Unready from a stall, and the engine has produced output since or
    // nothing is in flight any more; or from a pipeline 5xx, with nothing in
    // flight for longer than the stall bound since.
    let bound = u64::try_from(state.stall_after.as_millis()).unwrap_or(u64::MAX);
    heal_unready(
        &Health::of(&state),
        cascadia_runner::monotonic_ms(),
        bound,
        || {
            (
                state.runner.last_output_ms(),
                state.stats.requests_in_flight.load(Ordering::Relaxed),
            )
        },
    );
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
    /// Additive to OpenAI's model object (the SDKs keep unknown fields):
    /// which input kinds `/v1/chat/completions` and `/v1/responses` accept,
    /// in OpenRouter's `input_modalities` vocabulary. `["text", "image"]`
    /// when image parts are served (plus `"video"` when ffmpeg was found
    /// too), `["text"]` otherwise.
    input_modalities: Vec<&'static str>,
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
            input_modalities: match state.media.as_deref() {
                Some(m) if m.accepts_video() => vec!["text", "image", "video"],
                Some(_) => vec!["text", "image"],
                None => vec!["text"],
            },
        }],
    })
}

#[derive(Deserialize, Debug, Clone)]
#[serde(try_from = "RawChatMessage")]
pub struct ChatMessage {
    pub role: String,
    /// The message's text: the string form as sent, or the array form's text
    /// parts back to back, as HF's templates concatenate a content array. A
    /// message with images is rebuilt from its text parts and image tags
    /// back to back, and a server whose template trims each text part
    /// (`MediaConfig::trim_text_parts`) rebuilds text-only arrays the same way.
    pub content: String,
    pub name: Option<String>,
    pub tool_calls: Option<Vec<ToolCall>>,
    pub tool_call_id: Option<String>,
    /// Every content part in order when `content` was an array (empty for
    /// the string form). The image path rebuilds the text from these so each
    /// image's placeholder lands where the caller put the image.
    pub parts: Vec<ContentPart>,
}

/// One OpenAI content part the server accepts.
#[derive(Debug, Clone, PartialEq)]
pub enum ContentPart {
    Text(String),
    ImageUrl {
        url: String,
        detail: Option<String>,
    },
    /// The `video_url` extension (vLLM, SGLang, OpenRouter): served as its
    /// sampled frames, each one image.
    VideoUrl {
        url: String,
        detail: Option<String>,
    },
    /// A `video_url` whose `url` is an array (OVMS's form): the video's
    /// frames, already extracted, each an image URL as `image_url` takes.
    /// Served as a decoded video is, without ffmpeg; `fps` (else the
    /// server's `video_fps`) spaces their times.
    VideoFrames {
        urls: Vec<String>,
        detail: Option<String>,
        fps: Option<f64>,
    },
}

impl ContentPart {
    fn is_video(&self) -> bool {
        matches!(self, Self::VideoUrl { .. } | Self::VideoFrames { .. })
    }
}

#[derive(Deserialize)]
struct RawChatMessage {
    role: String,
    #[serde(default)]
    content: Option<serde_json::Value>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    tool_call_id: Option<String>,
}

impl TryFrom<RawChatMessage> for ChatMessage {
    type Error = String;

    fn try_from(raw: RawChatMessage) -> Result<Self, String> {
        // Templates print the role raw (`'<start_of_turn>' + role`), so an
        // arbitrary one is caller text in the prompt's framing. OpenAI's
        // deprecated `function` role (a function's result, named by `name`)
        // is still in the SDKs' types; it renders as the `tool` turn it was
        // replaced by, which every template knows.
        let role = match raw.role.as_str() {
            "user" | "assistant" | "system" | "developer" | "tool" => raw.role,
            "function" => "tool".to_owned(),
            other => {
                return Err(format!(
                    "role `{other}` is not supported; use `user`, `assistant`, `system`, \
                     `developer` or `tool`"
                ))
            }
        };
        let (content, parts) = parse_content(raw.content)?;
        Ok(Self {
            role,
            content,
            name: raw.name,
            tool_calls: raw.tool_calls,
            tool_call_id: raw.tool_call_id,
            parts,
        })
    }
}

impl ChatMessage {
    /// The image parts, in order.
    pub fn images(&self) -> impl Iterator<Item = (&str, Option<&str>)> {
        self.parts.iter().filter_map(|p| match p {
            ContentPart::ImageUrl { url, detail } => Some((url.as_str(), detail.as_deref())),
            _ => None,
        })
    }

    /// The video file parts, in order (frame lists are not files).
    pub fn videos(&self) -> impl Iterator<Item = (&str, Option<&str>)> {
        self.parts.iter().filter_map(|p| match p {
            ContentPart::VideoUrl { url, detail } => Some((url.as_str(), detail.as_deref())),
            _ => None,
        })
    }

    /// Video parts of either kind, files and frame lists: what
    /// `--api-max-videos` counts.
    pub fn video_count(&self) -> usize {
        self.parts.iter().filter(|p| p.is_video()).count()
    }

    /// Whether any part is an image or a video.
    pub fn has_media(&self) -> bool {
        self.parts
            .iter()
            .any(|p| !matches!(p, ContentPart::Text(_)))
    }
}

/// OpenAI tool spec (request input). `function` is opaque JSON (name,
/// description, parameters schema) forwarded verbatim to the chat template.
/// Absent `function` reads as `null` so a tool of another `type` (OpenAI's
/// `custom` has none) reaches the refusal that names `tools`; a `function`
/// tool without one is refused there too.
#[derive(Deserialize, Serialize, Debug, Clone)]
pub struct Tool {
    pub r#type: String,
    #[serde(default)]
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

/// OpenAI `content` is a string, null, or an array of typed parts.
/// null/missing -> "" (assistant tool-call turns send content: null). The
/// array's `text` parts join back to back into the one string the chat
/// template sees, as HF's templates write a content array (a "\n" between
/// them put a token the caller never sent into the prompt); every part is
/// kept in order in `parts` for the image path and per-part trimming. Any other part type is rejected by name: silently dropping it would
/// have the model answer about input it never saw.
fn parse_content(value: Option<serde_json::Value>) -> Result<(String, Vec<ContentPart>), String> {
    let parts = match value {
        None | Some(serde_json::Value::Null) => return Ok((String::new(), Vec::new())),
        Some(serde_json::Value::String(s)) => return Ok((s, Vec::new())),
        Some(serde_json::Value::Array(parts)) => parts,
        Some(_) => {
            return Err("`content` must be a string, null, or an array of content parts".into())
        }
    };
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let kind = part.get("type").and_then(|t| t.as_str()).unwrap_or("");
        match kind {
            "text" => match part.get("text").and_then(|t| t.as_str()) {
                Some(text) => out.push(ContentPart::Text(text.to_owned())),
                None => return Err("content part of type `text` needs a string `text`".into()),
            },
            "video_url" if part[kind]["url"].is_array() => out.push(parse_frame_list(&part[kind])?),
            // `image_url` (and `video_url`) is an object `{url, detail}`;
            // some clients send the bare URL string. A file's `fps` is
            // ignored: the server samples it at its own rate.
            "image_url" | "video_url" => {
                let (url, detail) = match part.get(kind) {
                    Some(serde_json::Value::String(u)) => (Some(u.as_str()), None),
                    Some(obj) => (
                        obj.get("url").and_then(|u| u.as_str()),
                        obj.get("detail").and_then(|d| d.as_str()),
                    ),
                    None => (None, None),
                };
                let Some(url) = url else {
                    return Err(format!("content part of type `{kind}` needs `{kind}.url`"));
                };
                let (url, detail) = (url.to_owned(), detail.map(str::to_owned));
                out.push(if kind == "image_url" {
                    ContentPart::ImageUrl { url, detail }
                } else {
                    ContentPart::VideoUrl { url, detail }
                });
            }
            "" => return Err("content part is missing its `type`".into()),
            other => {
                return Err(format!(
                    "content part type `{other}` is not supported; only `text`, \
                     `image_url` and `video_url` parts are accepted"
                ))
            }
        }
    }
    let text = out
        .iter()
        .filter_map(|p| match p {
            ContentPart::Text(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<String>();
    Ok((text, out))
}

/// A `video_url` object whose `url` is an array: OVMS's frame list, a
/// non-empty array of image URL strings, with an optional `detail` and our
/// `fps` (a number in (0, [`video::MAX_FPS`]]).
fn parse_frame_list(obj: &serde_json::Value) -> Result<ContentPart, String> {
    let list = obj["url"].as_array().expect("checked by the caller");
    if list.is_empty() {
        return Err("`video_url.url` must be a non-empty array of frame image URLs".into());
    }
    let urls = list
        .iter()
        .enumerate()
        .map(|(k, u)| {
            u.as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("`video_url.url[{k}]` must be a string (an image URL)"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let fps = match obj.get("fps") {
        None | Some(serde_json::Value::Null) => None,
        Some(f) => match f.as_f64() {
            Some(f) if f > 0.0 && f <= video::MAX_FPS => Some(f),
            _ => {
                return Err(format!(
                    "`video_url.fps` must be a number above 0 and at most {}",
                    video::MAX_FPS
                ))
            }
        },
    };
    Ok(ContentPart::VideoFrames {
        urls,
        detail: obj
            .get("detail")
            .and_then(|d| d.as_str())
            .map(str::to_owned),
        fps,
    })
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
    /// OpenAI newer alias (`integer | null`); takes precedence over `max_tokens` when present.
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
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
    /// than `enable_thinking` are accepted and ignored, never forwarded to
    /// the template.
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    pub tools: Option<Vec<Tool>>,
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    /// OpenAI `n`: only absent or 1; one choice is returned.
    #[serde(default)]
    pub n: Option<u32>,
    /// Only `null` or `{}`: the engines take no per-token bias.
    #[serde(default)]
    pub logit_bias: Option<serde_json::Value>,
    /// Only text: `["text"]`, `[]` or absent.
    #[serde(default)]
    pub modalities: Option<serde_json::Value>,
    /// Only `null`: no audio output.
    #[serde(default)]
    pub audio: Option<serde_json::Value>,
    /// Only `null`: no web search.
    #[serde(default)]
    pub web_search_options: Option<serde_json::Value>,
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

    pub fn effective_max_tokens(&self) -> u32 {
        self.max_completion_tokens.unwrap_or(self.max_tokens)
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
    pub max_completion_tokens: Option<u32>,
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
    /// OpenAI `n`: only absent or 1; one choice is returned.
    #[serde(default)]
    pub n: Option<u32>,
    /// Only `null` or `{}`: the engines take no per-token bias.
    #[serde(default)]
    pub logit_bias: Option<serde_json::Value>,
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
            parts: Vec::new(),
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

/// Return `true` iff `template_src` compiles cleanly in `cascadia-api`'s
/// `minijinja` environment so callers (e.g. `ov-genai`) only skip engine-side
/// templating when the API will actually render the template.
pub fn chat_template_is_parseable(template_src: &str) -> bool {
    build_chat_env(template_src).is_ok()
}

fn build_chat_env(template_src: &str) -> Result<minijinja::Environment<'static>, String> {
    // Jinja2 (what HF renders with) normalises \r\n and lone \r to \n in the
    // whole source, string literals included. A template written on Windows
    // (optimum-cli there writes chat_template.jinja with CRLF) otherwise keeps
    // a \r per line: Ministral-3's default system prompt cost 51 tokens more
    // than HF's count.
    let template_src = &template_src.replace("\r\n", "\n").replace('\r', "\n");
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
    // Also strip HF Transformers 5.x training-only `{% generation %}` /
    // `{% endgeneration %}` delimiters (used by Qwen4's chat_template.jinja and the LLaVA
    // templates for assistant-token loss masks; pure no-ops at inference time that minijinja
    // otherwise rejects as unknown tags).
    let src = sanitize_numeric_dot_index(template_src);
    let src = strip_generation_tags(&src);

    // add_template_owned (not add_template) so the Environment owns the source
    // and is 'static — it can then live in AppState behind an Arc.
    env.add_template_owned("chat", src.into_owned())
        .map_err(|e| format!("template parse: {e}"))?;
    Ok(env)
}

/// Remove HF Transformers `{% generation %}` / `{%- generation -%}` /
/// `{% endgeneration %}` / `{%- endgeneration -%}` SFT loss-mask tags so
/// `minijinja` can parse templates that carry them (e.g. Qwen4), while
/// preserving Jinja2's compile-time `-` whitespace stripping on the tag edges.
fn strip_generation_tags(src: &str) -> std::borrow::Cow<'_, str> {
    if !src.contains("generation") {
        return std::borrow::Cow::Borrowed(src);
    }
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    let mut changed = false;
    while let Some(start) = rest.find("{%") {
        let after = &rest[start + 2..];
        let Some(end_rel) = after.find("%}") else {
            break;
        };
        let raw_inner = &after[..end_rel];
        let (left_trim, body) = match raw_inner.strip_prefix('-') {
            Some(b) => (true, b),
            None => (false, raw_inner),
        };
        let (right_trim, body) = match body.strip_suffix('-') {
            Some(b) => (true, b),
            None => (false, body),
        };
        let kw = body.trim();
        if kw == "generation" || kw == "endgeneration" {
            out.push_str(&rest[..start]);
            if left_trim {
                while out.ends_with(char::is_whitespace) {
                    out.pop();
                }
            }
            rest = &after[end_rel + 2..];
            if right_trim {
                rest = rest.trim_start();
            }
            changed = true;
        } else {
            let advance = start + 2 + end_rel + 2;
            out.push_str(&rest[..advance]);
            rest = &rest[advance..];
        }
    }
    if !changed {
        return std::borrow::Cow::Borrowed(src);
    }
    out.push_str(rest);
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
    render_chat_env_as(
        env,
        messages,
        bos_token,
        eos_token,
        enable_thinking,
        reasoning_effort,
        tools,
        false,
    )
}

/// [`render_with_chat_env`], with each message's content handed to the
/// template as one `{"type": "text", "text": …}` part when `content_parts`:
/// the LLaVA templates read only typed parts (`selectattr('type', 'equalto',
/// 'text')`), so a plain string renders an empty turn. Image placeholders are
/// already inside the text, so no image part is needed.
#[allow(clippy::too_many_arguments)]
fn render_chat_env_as(
    env: &minijinja::Environment<'static>,
    messages: &[ChatMessage],
    bos_token: &str,
    eos_token: &str,
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
    tools: Option<&[Tool]>,
    content_parts: bool,
) -> Result<String, PromptRenderError> {
    use minijinja::context;
    use minijinja::value::Value;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| PromptRenderError::Failed(format!("template lookup: {e}")))?;
    let messages_value: Vec<Value> = messages
        .iter()
        .map(|m| {
            let content = if content_parts {
                serde_json::json!([{ "type": "text", "text": m.content }])
            } else {
                serde_json::json!(m.content)
            };
            let mut obj = serde_json::json!({ "role": m.role, "content": content });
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
        parts: Vec::new(),
    }];
    let render =
        |w: &str| render_with_chat_env(env, &msgs, bos_token, eos_token, true, Some(w), None);
    match (render("low"), render("medium")) {
        (Ok(a), Ok(b)) => a != b,
        // Some templates (e.g. Qwen4) support ("low", "high", "xhigh", "off")
        // without "medium". Probe ("low", "high") before giving up.
        (Ok(a), Err(_)) => match render("high") {
            Ok(b) => a != b,
            Err(e) => {
                warn!(
                    error = %e,
                    "reasoning_effort probe could not render the chat template; assuming GLM-style high/max mapping (effort words will not reach the template)"
                );
                false
            }
        },
        // A probe render that errors is indeterminate, not "identical" — a
        // template that genuinely speaks the effort words but throws on the
        // bare probe input (e.g. it requires a system turn) would otherwise be
        // silently mapped GLM-style, escalating a thinking-off/low request.
        // Fall back to the mapping but leave a trace so the mis-detection is
        // visible.
        (Err(e), _) => {
            warn!(
                error = %e,
                "reasoning_effort probe could not render the chat template; assuming GLM-style high/max mapping (effort words will not reach the template)"
            );
            false
        }
    }
}

/// Whether a render dropped every user message's text (each non-empty one
/// is missing from it): the sign of a template that reads only typed parts.
fn user_text_lost(messages: &[ChatMessage], rendered: &str) -> bool {
    let mut users = messages
        .iter()
        .filter(|m| m.role == "user")
        .map(|m| m.content.trim())
        .filter(|c| !c.is_empty())
        .peekable();
    users.peek().is_some() && users.all(|c| !rendered.contains(c))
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
    let mut order: Vec<Option<&str>> = Vec::with_capacity(4);
    if template_words {
        match raw {
            Some("none") if enable_thinking && explicit_thinking => push(&mut order, mapped),
            Some("none") => {
                // OpenAI's thinking off-switch is `"none"`, while some templates
                // (e.g. Qwen4) accept `"off"` and raise on `"none"`. Try `"none"`
                // first for templates that accept it, then `"off"` and `None`
                // (where `enable_thinking == false` already selects off).
                push(&mut order, Some("none"));
                push(&mut order, Some("off"));
            }
            Some(r) => push(&mut order, Some(r)),
            None if !enable_thinking => {
                push(&mut order, Some("none"));
                push(&mut order, Some("off"));
            }
            None => push(&mut order, mapped),
        }
        if enable_thinking || raw != Some("none") {
            push(&mut order, mapped);
        }
    } else {
        push(&mut order, mapped);
        if let Some(r) = raw {
            push(&mut order, Some(r));
        }
    }
    push(&mut order, None);
    // The caller's own word, when it is not also the API's — except OpenAI's
    // standard `"none"` off-switch when thinking is disabled, which may map to
    // `"off"` or `None` on templates whose off-word is `"off"` (e.g. Qwen4).
    let callers = raw.filter(|r| Some(*r) != mapped && !(*r == "none" && !enable_thinking));
    let mut first = Err(PromptRenderError::Failed("no render attempted".into()));
    let mut used = None;
    for (i, candidate) in order.iter().enumerate() {
        used = *candidate;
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
    // A template that reads only typed content parts renders every message
    // empty from plain strings; render it again with the text as one part.
    if let Ok(s) = &first {
        if user_text_lost(messages, s) {
            if let Ok(p) = render_chat_env_as(
                env,
                messages,
                bos_token,
                eos_token,
                enable_thinking,
                used,
                tools,
                true,
            ) {
                if !user_text_lost(messages, &p) {
                    first = Ok(p);
                }
            }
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

/// A chat request's images, decoded, and its messages with each image part
/// replaced by that image's placeholder ([`prepare_media_with`]). Render
/// `messages` with the model's chat template, check the rendered prompt with
/// [`PreparedMedia::check_placeholders`], and send `inputs` as the task's
/// media with `prompt_rendered` set.
pub struct PreparedMedia {
    /// The request's messages, each media part replaced by its placeholder.
    pub messages: Vec<ChatMessage>,
    /// Decoded media, in placeholder order: the task's `media`.
    pub inputs: Vec<cascadia_types::MediaInput>,
    /// The config the request was prepared with.
    pub cfg: Arc<MediaConfig>,
    /// How many of `inputs` are video frames (served as images).
    pub frames: usize,
    /// How many of `inputs` are native videos ([`MediaConfig::native_video`]).
    pub videos: usize,
}

impl PreparedMedia {
    /// Every image must reach the rendered prompt exactly once. A template
    /// (or the no-template fallback, which keeps only the last user message)
    /// that drops a message would otherwise leave GenAI with more images than
    /// tags, and the model would never see the dropped ones.
    ///
    /// Reserved text is checked here too, on the whole rendered prompt: the
    /// per-message check sees text parts joined with "\n", but an image
    /// message's parts reach the prompt back to back, so a tag split across
    /// two parts would only appear here (as would one in tool-call arguments
    /// or tool definitions). Each reserved string may occur only as often as
    /// the placeholders themselves carry it.
    pub fn check_placeholders(&self, prompt: &str) -> Result<(), String> {
        let n = self.inputs.len() - self.videos;
        if let Err(found) = self.cfg.placeholders_complete(prompt, n) {
            let sent = if self.frames > 0 {
                format!("{n} images (video frames included)")
            } else {
                format!("{n} images")
            };
            return Err(format!(
                "{sent} were sent but the rendered prompt carries {found} image \
                 placeholders; this model's prompt format dropped the messages holding the rest"
            ));
        }
        if let Err(found) = self.cfg.video_placeholders_complete(prompt, self.videos) {
            return Err(format!(
                "{} videos were sent but the rendered prompt carries {found} video \
                 placeholders; this model's prompt format dropped the messages holding the rest",
                self.videos
            ));
        }
        if let Some(tag) = self
            .cfg
            .reserved_beyond_placeholders(prompt, n, self.videos)
        {
            return Err(format!(
                "message text must not contain `{tag}`: it is reserved for {} placeholders",
                reserved_for(tag)
            ));
        }
        Ok(())
    }
}

/// What a reserved tag marks, for the 400 that refuses it: `video` for a
/// video tag (`<ov_genai_video_`, `<|video_pad|>`, ...), else `image`.
fn reserved_for(tag: &str) -> &'static str {
    if tag.contains("video") {
        "video"
    } else {
        "image"
    }
}

/// On a server that takes images, refuse a model's image-tag text (`<|image|>`,
/// `[IMG]`, ...) in any caller text that reaches the prompt, images attached
/// or not: the engine reads it as an image slot whatever the request carries,
/// and a tag with no image behind it fails the batch it rides in (on packed
/// slots, every tenant's). `what` names the caller's field in the 400, which
/// is returned. A server without image input has no reserved text.
fn refuse_reserved_text<'a>(
    state: &AppState,
    what: &str,
    texts: impl IntoIterator<Item = &'a str>,
) -> Option<Response> {
    let cfg = state.media.as_deref()?;
    let tag = texts.into_iter().find_map(|t| cfg.reserved_in(t))?;
    count_rejected("invalid_media");
    Some(api_error(
        StatusCode::BAD_REQUEST,
        format!(
            "{what} must not contain `{tag}`: it is reserved for {} placeholders",
            reserved_for(tag)
        ),
        None,
    ))
}

/// Caller-written strings of a chat request, scanned first so the 400 names
/// the field: message text, names, tool-call ids, names and arguments, tool
/// definitions, and the raw `reasoning_effort` word. Not the guard itself: a
/// template decodes JSON escapes in `arguments`, so the rendered prompt is
/// checked too (see `admit_chat`).
/// Bytes of a chat request's text: everything a caller sent but its image
/// URLs (message text, names, tool calls, tool definitions, stops and the
/// other strings), counted without copying.
fn chat_text_bytes(req: &ChatCompletionRequest) -> usize {
    struct Count(usize);
    impl std::io::Write for Count {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0 += b.len();
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let json_len = |v: &serde_json::Value| {
        let mut c = Count(0);
        serde_json::to_writer(&mut c, v).map_or(0, |_| c.0)
    };
    let opt = |s: &Option<String>| s.as_ref().map_or(0, String::len);
    let mut n = req.model.len() + opt(&req.reasoning_effort);
    for m in &req.messages {
        n += m.role.len() + m.content.len() + opt(&m.name) + opt(&m.tool_call_id);
        for c in m.tool_calls.iter().flatten() {
            n += c.id.len() + c.r#type.len() + c.function.name.len() + c.function.arguments.len();
        }
    }
    for t in req.tools.iter().flatten() {
        n += t.r#type.len() + json_len(&t.function);
    }
    n += req.tool_choice.as_ref().map_or(0, json_len);
    n += match &req.stop {
        Some(StopSpec::Single(s)) => s.len(),
        Some(StopSpec::Multiple(v)) => v.iter().map(String::len).sum(),
        None => 0,
    };
    n
}

fn chat_caller_text(req: &ChatCompletionRequest) -> Vec<std::borrow::Cow<'_, str>> {
    use std::borrow::Cow;
    let mut out: Vec<Cow<'_, str>> = Vec::new();
    for m in &req.messages {
        out.push(Cow::Borrowed(&m.content));
        out.extend(m.name.as_deref().map(Cow::Borrowed));
        out.extend(m.tool_call_id.as_deref().map(Cow::Borrowed));
        for c in m.tool_calls.iter().flatten() {
            out.push(Cow::Borrowed(&c.id));
            out.push(Cow::Borrowed(&c.function.name));
            out.push(Cow::Borrowed(&c.function.arguments));
        }
    }
    for t in req.tools.iter().flatten() {
        out.push(Cow::Owned(t.function.to_string()));
    }
    out.extend(req.reasoning_effort.as_deref().map(Cow::Borrowed));
    out
}

/// Why [`prepare_media_with`] refused a request's media.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MediaError {
    /// The request's fault (bad, oversized, too many or misplaced media): a
    /// 400; retrying it unchanged cannot succeed.
    Invalid(String),
    /// No decode slot came free within the config's `decode_wait`: a 503 with
    /// `Retry-After`; retry later.
    Busy(String),
    /// A decoder or ffmpeg failure on this server: a 500.
    Internal(String),
    /// A remote (`http(s)://`) image or video URL on a config with
    /// [`MediaConfig::allow_remote_urls`] off: a 400, kept apart from
    /// [`MediaError::Invalid`] so a gateway can name its own setting.
    RemoteDisabled(String),
}

impl MediaError {
    /// The HTTP status for this refusal: 400, 503 or 500.
    pub fn http_status(&self) -> u16 {
        match self {
            MediaError::Invalid(_) | MediaError::RemoteDisabled(_) => 400,
            MediaError::Busy(_) => 503,
            MediaError::Internal(_) => 500,
        }
    }

    /// The refusal's message, for the error body.
    pub fn message(&self) -> &str {
        match self {
            MediaError::Invalid(m)
            | MediaError::Busy(m)
            | MediaError::Internal(m)
            | MediaError::RemoteDisabled(m) => m,
        }
    }
}

impl std::fmt::Display for MediaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for MediaError {}

/// The server's media path: [`prepare_media_with`] on this server's config,
/// its refusals as HTTP responses (and rejection metrics), and the 400 that
/// names why a model without image input refuses one.
async fn prepare_media(
    state: &AppState,
    messages: &[ChatMessage],
) -> Result<Option<PreparedMedia>, Response> {
    let count: usize = messages.iter().map(|m| m.images().count()).sum();
    let videos: usize = messages.iter().map(ChatMessage::video_count).sum();
    if count == 0 && videos == 0 {
        return Ok(None);
    }
    let Some(cfg) = state.media.clone() else {
        let why = state
            .no_media_reason
            .as_deref()
            .map(|r| format!(": {r}"))
            .unwrap_or_default();
        count_rejected("invalid_media");
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            if count > 0 {
                format!(
                    "model `{}` does not accept image input (`image_url` content parts){why}",
                    state.model_id
                )
            } else {
                format!(
                    "model `{}` does not accept image input, which video input is served as \
                     (`video_url` content parts){why}",
                    state.model_id
                )
            },
            None,
        ));
    };
    prepare_media_with(cfg, &state.decode_permits, messages)
        .await
        .map_err(media_error_response)
}

/// A [`MediaError`] as the server answers it: the 400 and the capacity 503
/// (with `Retry-After`) counted as rejections, and the pre-engine refusals
/// kept out of readiness (see `PreEngineFailure`).
fn media_error_response(err: MediaError) -> Response {
    match err {
        MediaError::Invalid(msg) | MediaError::RemoteDisabled(msg) => {
            count_rejected("invalid_media");
            api_error(StatusCode::BAD_REQUEST, msg, None)
        }
        MediaError::Busy(msg) => {
            count_rejected("capacity");
            let mut resp = api_error(StatusCode::SERVICE_UNAVAILABLE, msg, None);
            resp.extensions_mut().insert(PreEngineFailure);
            errors::with_retry_after(resp, errors::RETRY_AFTER_SECS)
        }
        MediaError::Internal(msg) => {
            let mut resp = api_error(StatusCode::INTERNAL_SERVER_ERROR, msg, None);
            resp.extensions_mut().insert(PreEngineFailure);
            resp
        }
    }
}

/// Validate and decode a chat request's `image_url` and `video_url` parts
/// against `cfg`, for a caller that serves a model itself (cascadia-api's
/// server calls it through its own wrapper). `Ok(None)` for a text-only
/// request. Media is accepted in `user` messages only. Remote URLs are fetched
/// only when `cfg.allow_remote_urls`. One permit of `decode_slots` is held
/// while the request's images and videos decode, waited for at most
/// `cfg.decode_wait` ([`MediaError::Busy`] past it). Image decoding runs on
/// the blocking pool: a large JPEG takes tens of milliseconds and would stall
/// every connection on this worker. A video is decoded by an ffmpeg subprocess
/// (see [`video`]) into frames that are served as images, each behind a
/// `Frame k (t s): ` label, as if the caller had sent them that way; on an
/// engine that takes video natively ([`MediaConfig::native_video`]) the
/// frames are one video item behind the video tag instead. Each
/// [`MediaInput`](cascadia_types::MediaInput) carries the SHA-256 of its
/// decoded pixels, which the engines' image caches and warm-resume key on.
pub async fn prepare_media_with(
    cfg: Arc<MediaConfig>,
    decode_slots: &Arc<Semaphore>,
    messages: &[ChatMessage],
) -> Result<Option<PreparedMedia>, MediaError> {
    let reject = MediaError::Invalid;
    let count: usize = messages.iter().map(|m| m.images().count()).sum();
    let videos: usize = messages.iter().map(ChatMessage::video_count).sum();
    if count == 0 && videos == 0 {
        return Ok(None);
    }
    check_media_parts(&cfg, messages, count, videos, true)?;
    let GatheredMedia {
        images: image_bytes,
        videos: video_inputs,
        frame_lists,
        ..
    } = gather_media_bytes(&cfg, messages).await?;
    let messages = messages.to_vec();
    let decode_cfg = Arc::clone(&cfg);
    // One slot for the whole request, its videos included: ffmpeg runs
    // under it, before the images decode.
    let decode_permit = acquire_decode_slot(Arc::clone(decode_slots), cfg.decode_wait).await?;
    // One deadline over all of the request's videos, as the fetches have.
    let deadline = tokio::time::Instant::now() + cfg.video_decode_timeout;
    let mut video_frames = Vec::with_capacity(video_inputs.len());
    for (j, (bytes, detail)) in file_video_indices(&messages).into_iter().zip(video_inputs) {
        match video::decode_video(bytes, detail.as_deref(), &cfg, deadline).await {
            Ok(frames) => video_frames.push(frames),
            Err(video::VideoError::Invalid(msg)) => {
                return Err(reject(format!("video {j}: {msg}")))
            }
            Err(video::VideoError::Internal(msg)) => return Err(MediaError::Internal(msg)),
        }
    }
    let frames: usize = video_frames.iter().map(Vec::len).sum::<usize>()
        + frame_lists.iter().map(Vec::len).sum::<usize>();
    // Each video's plan caps its frames, and the counts were checked above.
    debug_assert!(count + frames <= cfg.max_images + cfg.max_videos * cfg.max_video_frames);
    let several_videos = videos > 1;
    // A native video is one item behind its own tag; otherwise its frames
    // are images.
    let (frames, native_videos) = if cfg.native_video {
        (0, videos)
    } else {
        (frames, 0)
    };
    let decoded = tokio::task::spawn_blocking(move || {
        let _decode_permit = decode_permit;
        let mut image_bytes = image_bytes.into_iter();
        let mut video_frames = video_frames.into_iter();
        let mut frame_lists = frame_lists.into_iter();
        // A video's frames: a file's from ffmpeg above, a frame list's
        // decoded here as images, then served alike.
        let deadline = deadline.into_std();
        let mut next_frames = |part: &ContentPart, j: usize| match part {
            ContentPart::VideoFrames { detail, fps, .. } => {
                let images = frame_lists.next().expect("bytes for every frame list");
                let fps = fps.unwrap_or(decode_cfg.video_fps);
                video::frames_from_images(&images, detail.as_deref(), fps, &decode_cfg, deadline)
                    .map_err(|e| format!("video {j}: {e}"))
            }
            _ => Ok(video_frames.next().expect("frames for every video file")),
        };
        let mut video_index = 0;
        // Images (video frames included) and native videos number their
        // tags apart, as GenAI matches them.
        let mut image_index = 0;
        let mut inputs = Vec::with_capacity(count + frames + native_videos);
        let mut out = Vec::with_capacity(messages.len());
        for mut m in messages {
            if m.parts.is_empty() {
                out.push(m);
                continue;
            }
            let mut pieces = Vec::with_capacity(m.parts.len());
            for part in std::mem::take(&mut m.parts) {
                match part {
                    ContentPart::Text(t) => pieces.push((false, decode_cfg.text_part(t))),
                    ContentPart::ImageUrl { detail, .. } => {
                        let i = image_index;
                        image_index += 1;
                        let bytes = image_bytes.next().expect("one byte buffer per image");
                        let input =
                            media::decode_image_bytes(&bytes, detail.as_deref(), &decode_cfg)
                                .map_err(|e| format!("image {i}: {e}"))?;
                        inputs.push(input);
                        pieces.push((true, decode_cfg.placeholder(i)));
                    }
                    // The whole video behind its own tag: the engine (GenAI)
                    // encodes its frames together, with their times.
                    v @ (ContentPart::VideoUrl { .. } | ContentPart::VideoFrames { .. })
                        if decode_cfg.native_video =>
                    {
                        let j = video_index;
                        let frames = next_frames(&v, j)?;
                        video_index += 1;
                        let input = video::video_input(frames)
                            .ok_or_else(|| format!("video {j}: its frames differ in size"))?;
                        let min = decode_cfg.video_min_side;
                        if input.width.min(input.height) < min {
                            return Err(format!(
                                "video {j}: its frames are {}x{} after scaling; this model's \
                                 video encoder needs at least {min} pixels a side (send a \
                                 larger video, `detail` other than \"low\", or its frames as \
                                 `image_url` parts)",
                                input.width, input.height
                            ));
                        }
                        inputs.push(input);
                        pieces.push((true, decode_cfg.video_tag(j)));
                    }
                    // Each frame as the caller would have sent it: a text
                    // part naming it, then the image. A model that writes
                    // its images first gets one line naming every frame
                    // instead (the labels would all land after the images).
                    v @ (ContentPart::VideoUrl { .. } | ContentPart::VideoFrames { .. }) => {
                        let frames = next_frames(&v, video_index)?;
                        let video_no = several_videos.then_some(video_index + 1);
                        video_index += 1;
                        if decode_cfg.images_first {
                            let secs: Vec<f64> = frames.iter().map(|f| f.secs).collect();
                            let note = video::frames_note(video_no, &secs);
                            pieces.push((false, decode_cfg.text_part(note)));
                            for frame in frames {
                                pieces.push((true, decode_cfg.placeholder(image_index)));
                                image_index += 1;
                                inputs.push(frame.input);
                            }
                            continue;
                        }
                        for (k, frame) in frames.into_iter().enumerate() {
                            // The label goes with its frame (`join_parts`).
                            let label = video::frame_label(video_no, k + 1, frame.secs);
                            pieces.push((true, decode_cfg.text_part(label)));
                            pieces.push((true, decode_cfg.placeholder(image_index)));
                            image_index += 1;
                            inputs.push(frame.input);
                        }
                    }
                }
            }
            // Back to back, as the model's own template writes a content
            // array (see `MediaConfig::trim_text_parts`, `images_first`).
            m.content = decode_cfg.join_parts(pieces);
            out.push(m);
        }
        Ok::<_, String>((out, inputs))
    })
    .await;
    match decoded {
        Ok(Ok((messages, inputs))) => Ok(Some(PreparedMedia {
            messages,
            inputs,
            cfg,
            frames,
            videos: native_videos,
        })),
        Ok(Err(msg)) => Err(reject(msg)),
        Err(join_err) => Err(decode_task_error(join_err)),
    }
}

/// The count and placement checks [`prepare_media_with`] and
/// [`fetch_request_media`] share. `need_ffmpeg`: whether this node decodes
/// video (an entry node that only fetches does not).
fn check_media_parts(
    cfg: &MediaConfig,
    messages: &[ChatMessage],
    count: usize,
    videos: usize,
    need_ffmpeg: bool,
) -> Result<(), MediaError> {
    let reject = MediaError::Invalid;
    if let Some(m) = messages.iter().find(|m| m.role != "user" && m.has_media()) {
        let kind = if m.images().next().is_some() {
            "image_url"
        } else {
            "video_url"
        };
        return Err(reject(format!(
            "`{kind}` parts are only accepted in `user` messages, not `{}`",
            m.role
        )));
    }
    if count > cfg.max_images {
        return Err(reject(format!(
            "{count} images in one request; the limit is {}",
            cfg.max_images
        )));
    }
    // Frame lists are decoded as images; only video files need ffmpeg.
    let files = messages.iter().map(|m| m.videos().count()).sum::<usize>();
    if files > 0 && need_ffmpeg && cfg.ffmpeg.is_none() {
        return Err(reject(video::NEEDS_FFMPEG.into()));
    }
    if videos > 0 && cfg.max_videos == 0 {
        return Err(reject(
            "video input is turned off on this server; send the video's frames as \
             `image_url` parts instead"
                .into(),
        ));
    }
    if videos > cfg.max_videos {
        return Err(reject(format!(
            "{videos} videos in one request; the limit is {}",
            cfg.max_videos
        )));
    }
    for (j, part) in video_parts(messages) {
        let ContentPart::VideoFrames { urls, fps, .. } = part else {
            continue;
        };
        let n = urls.len();
        // The parser checks these too; a caller that builds its parts
        // itself (a gateway's own parser) is checked here.
        if n == 0 {
            return Err(reject(format!(
                "video {j}: a frame list needs at least one frame"
            )));
        }
        if fps.is_some_and(|f| !(f > 0.0 && f <= video::MAX_FPS)) {
            return Err(reject(format!(
                "video {j}: `fps` must be above 0 and at most {}",
                video::MAX_FPS
            )));
        }
        // Refused, not thinned, as OVMS refuses past its cap.
        if n > cfg.max_video_frames {
            return Err(reject(format!(
                "video {j}: {n} frames; the limit is {} (`--api-max-video-frames`)",
                cfg.max_video_frames
            )));
        }
        // The span bounds the frame times, which Qwen turns into positions.
        let fps = fps.unwrap_or(cfg.video_fps);
        let secs = n as f64 / fps;
        if secs > cfg.max_video_seconds {
            return Err(reject(format!(
                "video {j}: {n} frames at {fps} fps span {secs:.1} s; the limit is {} s",
                cfg.max_video_seconds
            )));
        }
    }
    Ok(())
}

/// The request's video parts, files and frame lists, each with its index
/// among them: the `video {j}` every video error names.
fn video_parts(messages: &[ChatMessage]) -> impl Iterator<Item = (usize, &ContentPart)> {
    messages
        .iter()
        .flat_map(|m| &m.parts)
        .filter(|p| p.is_video())
        .enumerate()
}

/// The index among all videos ([`video_parts`]) of each video file, in order.
fn file_video_indices(messages: &[ChatMessage]) -> Vec<usize> {
    video_parts(messages)
        .filter(|(_, p)| matches!(p, ContentPart::VideoUrl { .. }))
        .map(|(j, _)| j)
        .collect()
}

/// A request's media as bytes, in request order: each image's encoded bytes
/// and each video's bytes with its `detail`, and which of them were fetched.
struct GatheredMedia {
    images: Vec<Vec<u8>>,
    videos: Vec<(Vec<u8>, Option<String>)>,
    /// Each frame list's encoded frames, in request order.
    frame_lists: Vec<Vec<Vec<u8>>>,
    remote_images: Vec<bool>,
    remote_videos: Vec<bool>,
    remote_frames: Vec<Vec<bool>>,
}

/// Fetch a request's remote media under `cfg.fetch_policy` (its byte budgets
/// and one deadline over every fetch), read the `data:` ones, and check what
/// can be checked without decoding: each image's header size, the request's
/// source pixels, the videos' byte total.
async fn gather_media_bytes(
    cfg: &Arc<MediaConfig>,
    messages: &[ChatMessage],
) -> Result<GatheredMedia, MediaError> {
    let reject = MediaError::Invalid;
    let count: usize = messages.iter().map(|m| m.images().count()).sum();
    let videos: usize = messages.iter().map(ChatMessage::video_count).sum();
    // Each video file's and frame list's index among the request's videos,
    // as errors name it; each list with its frame URLs and `detail`.
    let files = file_video_indices(messages);
    let lists: Vec<(usize, Vec<String>, Option<String>)> = video_parts(messages)
        .filter_map(|(j, p)| match p {
            ContentPart::VideoFrames { urls, detail, .. } => {
                Some((j, urls.clone(), detail.clone()))
            }
            _ => None,
        })
        .collect();
    // A remote URL on a config that fetches none is its own refusal, so a
    // caller can name the setting; any other non-`data:` URL is `Invalid`
    // below, from the `data:` decoders.
    if !cfg.allow_remote_urls {
        for (j, urls, _) in &lists {
            if let Some(k) = urls.iter().position(|u| media::is_remote(u)) {
                return Err(MediaError::RemoteDisabled(format!(
                    "video {j} frame {k}: {}",
                    media::DATA_ONLY_IMAGES
                )));
            }
        }
        if let Some(i) = messages
            .iter()
            .flat_map(|m| m.images())
            .position(|(url, _)| media::is_remote(url))
        {
            return Err(MediaError::RemoteDisabled(format!(
                "image {i}: {}",
                media::DATA_ONLY_IMAGES
            )));
        }
        if let Some(j) = messages
            .iter()
            .flat_map(|m| m.videos())
            .position(|(url, _)| media::is_remote(url))
        {
            return Err(MediaError::RemoteDisabled(format!(
                "video {}: {}",
                files[j],
                video::DATA_ONLY_VIDEOS
            )));
        }
    }
    let remote = |url: &str| cfg.allow_remote_urls && media::is_remote(url);
    let remote_images: Vec<bool> = messages
        .iter()
        .flat_map(|m| m.images())
        .map(|(url, _)| remote(url))
        .collect();
    let remote_videos: Vec<bool> = messages
        .iter()
        .flat_map(|m| m.videos())
        .map(|(url, _)| remote(url))
        .collect();
    let remote_frames: Vec<Vec<bool>> = lists
        .iter()
        .map(|(_, urls, _)| urls.iter().map(|u| remote(u)).collect())
        .collect();
    // Remote images are fetched first, outside the decode slot (a fetch
    // waits on the network, not the CPU), sharing one byte budget per request.
    // One deadline over all of them: each fetch has its own, but eight
    // images back to back would still hold the permit for eight of those.
    // Remote videos the same way, on a budget of their own.
    let fetch_all = async {
        let mut fetched: Vec<Option<Vec<u8>>> = Vec::with_capacity(count);
        let mut budget = cfg.max_request_image_bytes;
        for (i, (url, _)) in messages.iter().flat_map(|m| m.images()).enumerate() {
            if !(cfg.allow_remote_urls && media::is_remote(url)) {
                fetched.push(None);
                continue;
            }
            let bytes = media::fetch_image(url, budget, cfg.fetch_policy)
                .await
                .map_err(|e| format!("image {i}: {e}"))?;
            budget -= bytes.len();
            fetched.push(Some(bytes));
        }
        let mut fetched_videos: Vec<Option<Vec<u8>>> = Vec::with_capacity(videos);
        let mut budget = cfg.max_request_video_bytes;
        for (&j, (url, _)) in files.iter().zip(messages.iter().flat_map(|m| m.videos())) {
            if !(cfg.allow_remote_urls && media::is_remote(url)) {
                fetched_videos.push(None);
                continue;
            }
            let bytes = media::fetch_remote(url, budget, cfg.fetch_policy, media::Remote::Video)
                .await
                .map_err(|e| format!("video {j}: {e}"))?;
            budget -= bytes.len();
            fetched_videos.push(Some(bytes));
        }
        // A frame list's frames are images on the video budget.
        let mut fetched_frames: Vec<Vec<Option<Vec<u8>>>> = Vec::with_capacity(lists.len());
        for (j, urls, _) in &lists {
            let mut frames = Vec::with_capacity(urls.len());
            for (k, url) in urls.iter().enumerate() {
                if !(cfg.allow_remote_urls && media::is_remote(url)) {
                    frames.push(None);
                    continue;
                }
                let bytes = media::fetch_image(url, budget, cfg.fetch_policy)
                    .await
                    .map_err(|e| format!("video {j} frame {k}: {e}"))?;
                budget -= bytes.len();
                frames.push(Some(bytes));
            }
            fetched_frames.push(frames);
        }
        Ok::<_, String>((fetched, fetched_videos, fetched_frames))
    };
    let (fetched, fetched_videos, fetched_frames) =
        match tokio::time::timeout(cfg.fetch_policy.per_request, fetch_all).await {
            Ok(Ok(f)) => f,
            Ok(Err(msg)) => return Err(reject(msg)),
            Err(_) => {
                return Err(reject(format!(
                    "fetching this request's {} took longer than {} s",
                    if videos == 0 { "images" } else { "media" },
                    cfg.fetch_policy.per_request.as_secs_f32()
                )))
            }
        };
    // Every image's bytes and declared size, outside the decode slot: base64
    // and a header read are cheap next to a decode, and the request's total
    // source pixels are refused here before any image is decoded. Videos'
    // bytes too, held to their own byte budget.
    let header_cfg = Arc::clone(cfg);
    let urls: Vec<(String, Option<String>)> = messages
        .iter()
        .flat_map(|m| m.images())
        .map(|(u, d)| (u.to_owned(), d.map(str::to_owned)))
        .collect();
    let video_urls: Vec<(String, Option<String>)> = messages
        .iter()
        .flat_map(|m| m.videos())
        .map(|(u, d)| (u.to_owned(), d.map(str::to_owned)))
        .collect();
    let sized = tokio::task::spawn_blocking(move || {
        let mut bytes = Vec::with_capacity(urls.len());
        let mut sizes = Vec::with_capacity(urls.len());
        for (i, ((url, detail), fetched)) in urls.iter().zip(fetched).enumerate() {
            let b = match fetched {
                Some(b) => b,
                None => media::image_url_bytes(url, detail.as_deref(), &header_cfg)
                    .map_err(|e| format!("image {i}: {e}"))?,
            };
            sizes.push(media::source_size(&b, &header_cfg).map_err(|e| format!("image {i}: {e}"))?);
            bytes.push(b);
        }
        media::check_request_pixels(&sizes, &header_cfg)?;
        // A frame list's frames as images, each under a video's frame-size
        // bound, all one size (as OVMS requires, and a native video needs),
        // their bytes in the videos'. Their pixels are a video's, not in the
        // images' total: a list is served wherever the file it came from is.
        let over_video_bytes = || {
            format!(
                "this request's videos are over the {}-byte limit",
                header_cfg.max_request_video_bytes
            )
        };
        let mut video_bytes = 0;
        let mut frame_lists = Vec::with_capacity(lists.len());
        for ((j, urls, detail), fetched) in lists.into_iter().zip(fetched_frames) {
            video::check_detail(detail.as_deref()).map_err(|e| format!("video {j}: {e}"))?;
            let mut frames = Vec::with_capacity(urls.len());
            let mut first = None;
            for (k, (url, fetched)) in urls.iter().zip(fetched).enumerate() {
                let at = |e: String| format!("video {j} frame {k}: {e}");
                let b = match fetched {
                    Some(b) => b,
                    None => media::image_url_bytes(url, None, &header_cfg).map_err(at)?,
                };
                let (w, h) = media::source_size(&b, &header_cfg).map_err(at)?;
                if u64::from(w) * u64::from(h) > header_cfg.max_video_source_pixels {
                    return Err(at(format!(
                        "the frame is {w}x{h}; a video frame may be at most {} pixels",
                        header_cfg.max_video_source_pixels
                    )));
                }
                match first {
                    None => first = Some((w, h)),
                    Some((w0, h0)) if (w0, h0) != (w, h) => {
                        return Err(at(format!(
                            "the frame is {w}x{h} but frame 0 is {w0}x{h0}; every frame of a \
                             video must be the same size"
                        )))
                    }
                    Some(_) => {}
                }
                video_bytes += b.len();
                if video_bytes > header_cfg.max_request_video_bytes {
                    return Err(over_video_bytes());
                }
                frames.push(b);
            }
            frame_lists.push(frames);
        }
        let mut videos = Vec::with_capacity(video_urls.len());
        for (j, ((url, detail), fetched)) in files
            .into_iter()
            .zip(video_urls.into_iter().zip(fetched_videos))
        {
            let b = match fetched {
                Some(b) => b,
                None => video::video_url_bytes(&url, detail.as_deref(), &header_cfg)
                    .map_err(|e| format!("video {j}: {e}"))?,
            };
            video_bytes += b.len();
            if video_bytes > header_cfg.max_request_video_bytes {
                return Err(over_video_bytes());
            }
            videos.push((b, detail));
        }
        Ok::<_, String>((bytes, videos, frame_lists))
    })
    .await;
    let (images, videos, frame_lists) = match sized {
        Ok(Ok(b)) => b,
        Ok(Err(msg)) => return Err(reject(msg)),
        Err(join_err) => return Err(decode_task_error(join_err)),
    };
    Ok(GatheredMedia {
        images,
        videos,
        frame_lists,
        remote_images,
        remote_videos,
        remote_frames,
    })
}

/// Fetch a chat request's remote `image_url` / `video_url` parts the way this
/// server would, for a gateway's entry node that forwards the request to the
/// node that serves the model. Every check that needs no decoding runs here,
/// as [`prepare_media_with`] runs it: media only in `user` messages, the image
/// and video counts, the SSRF guard on each fetch (public `https` addresses
/// only, redirects re-checked, content type, size read-capped), one byte
/// budget per request for images and one for videos, one deadline
/// ([`FetchPolicy::per_request`](media::FetchPolicy::per_request)) over all
/// of a request's fetches, each image's header size and the request's source
/// pixels; a fetched video must start like a container this server decodes.
///
/// Returns the messages with every fetched URL replaced by a base64 `data:`
/// URL (`detail` kept), so the serving node needs no outbound access;
/// `data:` parts are left as sent. Errors never contain a URL: they name the
/// part (`image 2: ...`) and the reason. A remote URL with
/// [`MediaConfig::allow_remote_urls`] off is [`MediaError::RemoteDisabled`];
/// every other refusal is [`MediaError::Invalid`]. ffmpeg is not needed
/// here; the serving node decodes.
pub async fn fetch_request_media(
    cfg: Arc<MediaConfig>,
    messages: &[ChatMessage],
) -> Result<Vec<ChatMessage>, MediaError> {
    let count: usize = messages.iter().map(|m| m.images().count()).sum();
    let videos: usize = messages.iter().map(ChatMessage::video_count).sum();
    if count == 0 && videos == 0 {
        return Ok(messages.to_vec());
    }
    check_media_parts(&cfg, messages, count, videos, false)?;
    let gathered = gather_media_bytes(&cfg, messages).await?;
    let mut images = gathered.images.into_iter().zip(gathered.remote_images);
    let mut fetched_videos = gathered.videos.into_iter().zip(gathered.remote_videos);
    let mut frame_lists = gathered.frame_lists.into_iter().zip(gathered.remote_frames);
    let mut video_index = 0;
    // `source_size` accepted the bytes, so their format is known.
    let image_mime = |bytes: &[u8]| {
        image::guess_format(bytes)
            .map(|f| f.to_mime_type())
            .unwrap_or("image/png")
    };
    let mut out = messages.to_vec();
    for part in out.iter_mut().flat_map(|m| m.parts.iter_mut()) {
        match part {
            ContentPart::ImageUrl { url, .. } => {
                let (bytes, remote) = images.next().expect("one entry per image part");
                if remote {
                    *url = data_url(image_mime(&bytes), &bytes);
                }
            }
            ContentPart::VideoUrl { url, .. } => {
                let ((bytes, _), remote) = fetched_videos.next().expect("one entry per video part");
                let j = video_index;
                video_index += 1;
                if remote {
                    let container = video::Container::sniff(&bytes).ok_or_else(|| {
                        MediaError::Invalid(format!(
                            "video {j}: the data is not a video this server decodes; {}",
                            video::SUPPORTED
                        ))
                    })?;
                    *url = data_url(container.mime(), &bytes);
                }
            }
            ContentPart::VideoFrames { urls, .. } => {
                video_index += 1;
                let (frames, remote) = frame_lists.next().expect("one entry per frame list");
                for ((url, bytes), remote) in urls.iter_mut().zip(frames).zip(remote) {
                    if remote {
                        *url = data_url(image_mime(&bytes), &bytes);
                    }
                }
            }
            ContentPart::Text(_) => {}
        }
    }
    Ok(out)
}

/// A base64 `data:` URL for `bytes`.
fn data_url(mime: &str, bytes: &[u8]) -> String {
    use base64::Engine as _;
    format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn decode_task_error(join_err: tokio::task::JoinError) -> MediaError {
    tracing::error!(error = %join_err, "image decode task failed");
    // A decoder fault on one upload says nothing about the pipeline: the
    // server keeps it out of readiness (see `PreEngineFailure`).
    MediaError::Internal("image decoding failed".into())
}

/// A decode slot, waited for at most `wait`. The caller holds an in-flight
/// permit meanwhile, so an unbounded wait behind another request's large
/// images would pin it; past `wait` the request gets the capacity 503 (with
/// `Retry-After`), kept out of readiness like any pre-engine refusal.
async fn acquire_decode_slot(
    permits: Arc<Semaphore>,
    wait: std::time::Duration,
) -> Result<tokio::sync::OwnedSemaphorePermit, MediaError> {
    match tokio::time::timeout(wait, permits.acquire_owned()).await {
        Ok(p) => Ok(p.expect("decode semaphore is never closed")),
        Err(_) => Err(MediaError::Busy(
            "image decoding at capacity; retry after current requests complete".into(),
        )),
    }
}

/// A text-only request's messages as the template sees them: on a server
/// whose template trims each text part (`MediaConfig::trim_text_parts`), an
/// array's text parts are rebuilt trimmed, as the image path rebuilds them.
fn text_messages<'a>(
    state: &AppState,
    messages: &'a [ChatMessage],
) -> std::borrow::Cow<'a, [ChatMessage]> {
    use std::borrow::Cow;
    match state.media.as_deref() {
        Some(cfg) if cfg.trim_text_parts && messages.iter().any(|m| !m.parts.is_empty()) => {
            Cow::Owned(
                messages
                    .iter()
                    .map(|m| {
                        let mut m = m.clone();
                        if !m.parts.is_empty() {
                            let pieces = std::mem::take(&mut m.parts)
                                .into_iter()
                                .filter_map(|p| match p {
                                    ContentPart::Text(t) => Some((false, cfg.text_part(t))),
                                    _ => None,
                                })
                                .collect();
                            m.content = cfg.join_parts(pieces);
                        }
                        m
                    })
                    .collect(),
            )
        }
        _ => Cow::Borrowed(messages),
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
    let effort = EffortArgs {
        template_words: state.effort_words,
        ..effort
    };
    let render = |msgs: &[ChatMessage]| {
        render_or_fallback(
            state.chat_env.as_deref(),
            msgs,
            &state.bos_token,
            &state.eos_token,
            enable_thinking,
            effort,
            tools,
        )
    };
    match render(messages) {
        Err(PromptRenderError::Rejected(why))
            if state.single_turn_on_template_reject && !tools.is_some_and(|t| !t.is_empty()) =>
        {
            // The turn render_prompt_legacy picks: the last user message, else
            // the last message.
            let last = messages
                .iter()
                .rev()
                .find(|m| m.role == "user")
                .or_else(|| messages.last());
            match last.map(|m| render(std::slice::from_ref(m))) {
                Some(Ok(prompt)) => {
                    warn!(
                        refusal = %why,
                        "chat template refused the request; serving the last user turn alone \
                         (earlier turns and the system prompt are dropped)"
                    );
                    Ok(prompt)
                }
                // The single turn is refused too: the original refusal is the
                // caller's 400.
                _ => Err(PromptRenderError::Rejected(why)),
            }
        }
        other => other,
    }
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

/// A chat request past every pre-engine check: the task to submit, and the
/// request slot and in-flight guard it holds until generation ends.
struct AdmittedChat {
    task: GenerationTask,
    permit: tokio::sync::OwnedSemaphorePermit,
    inflight: InFlightGuard,
}

/// Everything `/v1/chat/completions` does before the engine: images, the
/// chat template, the prompt checks and the request gate. Shared with
/// `/v1/responses`, which maps its request onto a chat request first, so
/// both endpoints refuse and admit the same requests. `empty_hint` names the
/// caller's field in the empty-prompt 400.
async fn admit_chat(
    state: &AppState,
    req: &ChatCompletionRequest,
    task_id: String,
    empty_hint: &str,
) -> Result<AdmittedChat, Response> {
    // Ranges and refused fields first, so a streaming request gets its 400
    // as JSON rather than a 200 stream.
    if let Err(e) = validate::check_chat(req) {
        count_rejected("invalid_request");
        return Err(api_error_for(
            StatusCode::BAD_REQUEST,
            e.message,
            Some(&e.param),
            None,
        ));
    }
    // First, before any scan or render: the body limit was raised for
    // images, so the text alone is held to the text limit here.
    if let Some(max) = state.max_text_bytes {
        let n = chat_text_bytes(req);
        if n > max {
            count_rejected("prompt_too_large");
            return Err(api_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "request text (everything but image URLs) is {n} bytes; max allowed \
                     is {max} (max_body_bytes)"
                ),
                None,
            ));
        }
    }
    // The tools themselves before the choice that names one of them, so a
    // malformed tool is reported as `tools`.
    // Only function tools exist; any other `type` is text the template
    // would print as is.
    let bad_call = req.messages.iter().position(|m| {
        m.tool_calls
            .iter()
            .flatten()
            .any(|c| c.r#type != "function")
    });
    let bad_param = if req.tools.iter().flatten().any(|t| t.r#type != "function") {
        Some("tools".to_owned())
    } else {
        bad_call.map(|i| format!("messages[{i}].tool_calls"))
    };
    if let Some(param) = bad_param {
        count_rejected("malformed_body");
        return Err(api_error_for(
            StatusCode::BAD_REQUEST,
            "only `function` tools and tool calls are supported (`type` must be `function`)",
            Some(&param),
            None,
        ));
    }
    if let Some((i, t)) = req
        .tools
        .iter()
        .flatten()
        .enumerate()
        .find(|(_, t)| !t.function.is_object())
    {
        count_rejected("malformed_body");
        let message = if t.function.is_null() {
            format!("tools[{i}]: missing field `function`")
        } else {
            format!("tools[{i}]: `function` must be an object")
        };
        return Err(api_error_for(
            StatusCode::BAD_REQUEST,
            message,
            Some("tools"),
            None,
        ));
    }
    if let Err(e) = req.validate_tool_choice() {
        count_rejected("invalid_request");
        return Err(api_error_for(
            StatusCode::BAD_REQUEST,
            e,
            Some("tool_choice"),
            None,
        ));
    }
    let enable_thinking = req.effective_enable_thinking();
    // effective_reasoning_effort() hardcodes GLM's high/max vocabulary and is
    // applied to every model this server serves, not just GLM-5. A template
    // with its own scale (Qwen3.8: xhigh/medium/low) rejects the mapped word;
    // render_or_fallback then retries with the caller's own word, so a
    // client's "low" reaches such a template unescalated — or, when the caller
    // sent nothing of their own, with the effort undefined (the template's
    // default). A caller word the template also rejects is a 400.
    // An image request takes its in-flight permit BEFORE decoding: decoding
    // is the expensive part (a source image may hold ~150 MB of RGB), and
    // doing it ahead of the gate let any number of concurrent requests decode
    // at once. Text requests keep the gate where it was, after rendering.
    let early_permit = if req.messages.iter().any(ChatMessage::has_media) {
        match state.permits.clone().try_acquire_owned() {
            Ok(p) => Some(p),
            Err(_) => {
                count_rejected("capacity");
                return Err(capacity_refusal());
            }
        }
    } else {
        None
    };
    if let Some(resp) = refuse_reserved_text(
        state,
        "message text",
        chat_caller_text(req).iter().map(|t| t.as_ref()),
    ) {
        return Err(resp);
    }
    let media = prepare_media(state, &req.messages).await?;
    let effort = EffortArgs {
        mapped: Some(req.effective_reasoning_effort()),
        raw: req.reasoning_effort.as_deref(),
        explicit_thinking: req.enable_thinking.is_some(),
        template_words: state.effort_words,
    };
    let rendered = match &media {
        // Image requests always render here, thinking or not, so each
        // placeholder sits inside its own message; the engine is told not to
        // template again (`prompt_rendered`).
        Some(m) => render_or_fallback(
            state.chat_env.as_deref(),
            &m.messages,
            &state.bos_token,
            &state.eos_token,
            enable_thinking,
            effort,
            req.tools.as_deref(),
        ),
        None => render_prompt(
            state,
            &text_messages(state, &req.messages),
            enable_thinking,
            effort,
            req.tools.as_deref(),
        ),
    };
    let prompt = match rendered {
        Ok(p) => p,
        // A tools request that cannot be templated must not return a 200: the
        // model would answer without ever seeing the tools, and the caller
        // cannot tell that from "the model chose not to call one".
        Err(e @ PromptRenderError::Rejected(_)) => {
            return Err(api_error(StatusCode::BAD_REQUEST, e.to_string(), None));
        }
        Err(e @ PromptRenderError::Failed(_)) => {
            tracing::error!(error = %e, "chat_template render failed for a request that needs it");
            // Stays a 5xx: a template that cannot render is a server-side fault
            // an operator needs to see, not the caller's mistake. But it is
            // raised before the engine is involved, so it must not latch
            // readiness — see `PreEngineFailure`.
            let mut resp = api_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string(), None);
            resp.extensions_mut().insert(PreEngineFailure);
            return Err(resp);
        }
    };
    // Degenerate input (no messages, or a render that collapses to nothing)
    // is a client error. Reject here with 400 rather than admitting an empty
    // prompt to the engine, which would generate nothing and return a 200
    // with empty content — indistinguishable from a real failure.
    if prompt.trim().is_empty() {
        count_rejected("empty_prompt");
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            format!("no prompt content: {empty_hint}"),
            None,
        ));
    }
    if prompt.len() > state.max_prompt_bytes {
        count_rejected("prompt_too_large");
        return Err(api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "prompt is {} bytes; max allowed is {} (max_prompt_bytes)",
                prompt.len(),
                state.max_prompt_bytes,
            ),
            None,
        ));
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
        return Err(api_error_for(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "messages are {messages_bytes} bytes (content + tool fields); \
                 max allowed is {} (max_prompt_bytes)",
                state.max_prompt_bytes,
            ),
            Some("messages"),
            None,
        ));
    }
    if let Some(m) = &media {
        if let Err(msg) = m.check_placeholders(&prompt) {
            count_rejected("invalid_media");
            return Err(api_error(StatusCode::BAD_REQUEST, msg, None));
        }
    } else if let Some(tag) = state
        .media
        .as_deref()
        .and_then(|cfg| cfg.reserved_beyond_placeholders(&prompt, 0, 0))
    {
        // The per-field scan above only names the field; this is the check
        // that holds. The template decodes tool-call `arguments` (JSON
        // escapes included) and prints roles, ids and tool types raw, so the
        // rendered prompt is the one place a tag can be counted. With no
        // image attached, any reserved text in it is the caller's.
        count_rejected("invalid_media");
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            format!(
                "request text must not contain `{tag}`: it is reserved for {} placeholders",
                reserved_for(tag)
            ),
            None,
        ));
    }
    let prompt_rendered = media.is_some() && state.chat_env.is_some();
    let media = media.map(|m| m.inputs).unwrap_or_default();
    let task = GenerationTask {
        task_id,
        prompt,
        // Structured turns for engines that forward the conversation to a
        // downstream chat server applying its own template (sycl-llama:
        // llama-server renders the GGUF chat template). Other engines ignore
        // the field and keep consuming `prompt`.
        messages: chat_turns(&req),
        tools: chat_tools(&req),
        tool_choice: req.tool_choice.clone(),
        max_tokens: req.effective_max_tokens(),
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
        media,
        prompt_rendered,
    };

    // Acquire a request slot before touching the engine. Contended streams
    // no longer block a tokio worker (#122: they park on a failed `try_lock`,
    // and submits go out via `spawn_blocking`), so this gate is not what
    // keeps the runtime alive — it bounds the two resources that are still
    // finite: the engine's own queue/slot depth, and the blocking pool the
    // submits land on. Backpressure is 503; clients should retry with
    // backoff.
    let permit = match early_permit {
        Some(p) => p,
        None => match state.permits.clone().try_acquire_owned() {
            Ok(p) => p,
            Err(_) => {
                count_rejected("capacity");
                return Err(capacity_refusal());
            }
        },
    };

    // Past the gate = an admitted request. Bump the cumulative counter and
    // hold an in-flight guard for the request's lifetime (the guard's Drop
    // decrements the gauge on any exit path).
    state.stats.requests_total.fetch_add(1, Ordering::Relaxed);
    let inflight = InFlightGuard::new(state.stats.clone());

    Ok(AdmittedChat {
        task,
        permit,
        inflight,
    })
}

/// A non-streaming generation, collected.
struct Collected {
    text: String,
    prompt_tokens: u32,
    completion_tokens: u32,
    /// OpenAI `finish_reason`: `stop` or `length`.
    finish_reason: &'static str,
    logprobs: Vec<cascadia_types::TokenLogprobs>,
    /// The engine's own reason from the final chunk (`Stop` when it gave
    /// none); `None` when the stream ended without one, as a cancelled task's
    /// does. `finish_reason` folds `Cancelled` into `stop`; this keeps it.
    end: Option<cascadia_types::FinishReason>,
}

/// Run an admitted task to completion. Holds the permit + in-flight guard
/// until the task completes; drop frees the slot.
async fn collect_generation(
    state: &AppState,
    AdmittedChat {
        task,
        permit,
        inflight,
    }: AdmittedChat,
    stops: &[String],
    prompt_param: &str,
) -> Result<Collected, Response> {
    let _permit = permit;
    let _inflight = inflight;
    let task_id = task.task_id.clone();
    let mut chunk_stream = match state.runner.generate_async(task).await {
        Ok(s) => s,
        Err(err) => return Err(engine_error_response(err, prompt_param)),
    };
    let mut marker = state.marker_dialect.clone().map(MarkerFilter::new);
    let mut buf = String::new();
    let mut completion_tokens: u32 = 0;
    let mut prompt_tokens: u32 = 0;
    // OpenAI `finish_reason`: `length` when the engine hit max_tokens, else
    // `stop`. Engines that don't distinguish leave it None → "stop".
    let mut finish_reason: &'static str = "stop";
    let mut logprobs_content: Vec<cascadia_types::TokenLogprobs> = Vec::new();
    let mut end = None;
    while let Some(chunk) = chunk_stream.next().await {
        // A failed task carries `error` on its final chunk. Without this
        // branch the empty text below would build a normal 200 with empty
        // content — indistinguishable from "the model said nothing". Fail
        // loud instead: a 400 when the request is at fault (a prompt over the
        // window), else a 5xx (e.g. a sharded chain poisoned by a
        // handshake/manifest mismatch).
        if let Some(reason) = &chunk.error {
            let (status, message, param, code) = classify_chunk_error(reason, prompt_param);
            warn!(task = %task_id, reason = %reason, status = status.as_u16(), "engine failed task");
            return Err(api_error_for(status, message, param, code));
        }
        // Count every chunk, but replace the running sum when the final
        // carries authoritative usage (including hidden thinking/tools).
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
            end = Some(
                chunk
                    .finish_reason
                    .unwrap_or(cascadia_types::FinishReason::Stop),
            );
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

    Ok(Collected {
        text: buf,
        prompt_tokens,
        completion_tokens,
        finish_reason,
        logprobs: logprobs_content,
        end,
    })
}

async fn chat_completions(
    State(state): State<AppState>,
    OpenAiJson(req): OpenAiJson<ChatCompletionRequest>,
) -> axum::response::Response {
    let task_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
    let admitted = match admit_chat(
        &state,
        &req,
        task_id.clone(),
        "`messages` is empty or rendered to an empty prompt",
    )
    .await
    {
        Ok(a) => a,
        Err(resp) => return resp,
    };
    let enable_thinking = admitted.task.enable_thinking;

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
            admitted.task,
            admitted.permit,
            admitted.inflight,
            include_usage,
            tool_choice,
            tools_present,
        )
        .await
        .into_response();
    }

    let Collected {
        text: buf,
        prompt_tokens,
        completion_tokens,
        mut finish_reason,
        logprobs: logprobs_content,
        end,
    } = match collect_generation(&state, admitted, &req.sampling_params().stop, "messages").await {
        Ok(c) => c,
        Err(resp) => return resp,
    };
    if ended_cancelled(end) {
        return cancelled_response();
    }
    let (message, choice_finish) = build_choice(
        buf,
        &req.tool_choice,
        req.tools.as_ref().is_some_and(|t| !t.is_empty()),
        enable_thinking,
    );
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
        },
    })
    .into_response()
}

/// OpenAI-compatible legacy `/v1/completions`. A raw-`prompt` sibling of
/// `/v1/chat/completions` — no chat-template render, returns `text` instead
/// of a `message`. Reuses the same sampling/finish_reason/usage path.
async fn completions(
    State(state): State<AppState>,
    OpenAiJson(req): OpenAiJson<CompletionRequest>,
) -> axum::response::Response {
    if let Err(e) = validate::check_completion(&req) {
        count_rejected("invalid_request");
        return api_error_for(StatusCode::BAD_REQUEST, e.message, Some(&e.param), None);
    }
    // The raw prompt reaches the engine as is, so an image tag in it is
    // refused here exactly as in chat text (both forms, before the array
    // form's own 400).
    let prompts = match &req.prompt {
        PromptSpec::Single(s) => std::slice::from_ref(s),
        PromptSpec::Multiple(v) => v.as_slice(),
    };
    if let Some(resp) = refuse_reserved_text(&state, "`prompt`", prompts.iter().map(String::as_str))
    {
        return resp;
    }
    // Multi-prompt batching needs cross-task batching infra the engines don't
    // have yet (one task per step). Reject the array form with a clean 400.
    let prompt = match &req.prompt {
        PromptSpec::Single(s) => s.clone(),
        PromptSpec::Multiple(_) => {
            count_rejected("multi_prompt");
            return api_error(
                StatusCode::BAD_REQUEST,
                "multi-prompt batching not yet supported; submit one prompt per request",
                None,
            );
        }
    };
    let task_id = format!("cmpl-{}", Uuid::new_v4().simple());
    if prompt.trim().is_empty() {
        count_rejected("empty_prompt");
        return api_error(
            StatusCode::BAD_REQUEST,
            "no prompt content: `prompt` is empty",
            None,
        );
    }
    if prompt.len() > state.max_prompt_bytes {
        count_rejected("prompt_too_large");
        return api_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!(
                "prompt is {} bytes; max allowed is {} (max_prompt_bytes)",
                prompt.len(),
                state.max_prompt_bytes,
            ),
            None,
        );
    }
    let task = GenerationTask {
        task_id: task_id.clone(),
        // Raw prompt — the legacy endpoint does NOT apply a chat template.
        prompt: prompt.clone(),
        // Prompt-only: no structured turns on the /v1/completions path.
        messages: Vec::new(),
        tools: None,
        tool_choice: None,
        max_tokens: req.max_completion_tokens.unwrap_or(req.max_tokens),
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
        media: Vec::new(),
        prompt_rendered: false,
    };

    let permit = match state.permits.clone().try_acquire_owned() {
        Ok(p) => p,
        Err(_) => {
            count_rejected("capacity");
            return capacity_refusal();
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
        Err(err) => return engine_error_response(err, "prompt"),
    };
    let mut marker = state.marker_dialect.clone().map(MarkerFilter::new);
    let mut buf = String::new();
    let mut completion_tokens: u32 = 0;
    let mut prompt_tokens: u32 = 0;
    let mut finish_reason: &'static str = "stop";
    let mut logprobs_content: Vec<cascadia_types::TokenLogprobs> = Vec::new();
    let mut end = None;
    while let Some(chunk) = chunk_stream.next().await {
        if let Some(reason) = &chunk.error {
            let (status, message, param, code) = classify_chunk_error(reason, "prompt");
            warn!(task = %task_id, reason = %reason, status = status.as_u16(), "engine failed task");
            return api_error_for(status, message, param, code);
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
            end = Some(
                chunk
                    .finish_reason
                    .unwrap_or(cascadia_types::FinishReason::Stop),
            );
        }
    }
    state
        .stats
        .tokens_total
        .fetch_add(completion_tokens as u64, Ordering::Relaxed);
    if ended_cancelled(end) {
        return cancelled_response();
    }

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
            return engine_error_response(err, "prompt");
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
    let health = state.clone();
    let body_stream = permit_carrier
        .then(move |chunk| {
            note_stream_chunk(&health, &chunk);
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
                    let frame = sse_error_frame(&task_id, reason, "prompt");
                    tokio::task::yield_now().await;
                    return Ok::<Bytes, std::convert::Infallible>(frame);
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
// gate (tool_choice/tools_present) alongside the task plumbing.
#[allow(clippy::too_many_arguments)]
async fn stream_completion(
    state: AppState,
    model: String,
    task: GenerationTask,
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

    let chunk_stream = match state.runner.generate_async(task).await {
        Ok(s) => s,
        Err(err) => {
            warn!(error = %err, "ov-stream: generate failed");
            return engine_error_response(err, "messages");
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
            health: state.clone(),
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
    let marker: Arc<std::sync::Mutex<Option<MarkerFilter>>> = Arc::new(std::sync::Mutex::new(
        state.marker_dialect.clone().map(MarkerFilter::new),
    ));
    let health = state.clone();
    let body_stream = permit_carrier
        .then(move |chunk| {
            note_stream_chunk(&health, &chunk);
            let model = model.clone();
            let task_id = task_id.clone();
            let stats = stats.clone();
            let usage_completion = usage_completion.clone();
            let usage_prompt = usage_prompt.clone();
            let usage_finished = usage_finished.clone();
            let marker = marker.clone();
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
                    let frame = sse_error_frame(&task_id, reason, "messages");
                    tokio::task::yield_now().await;
                    return Ok::<Bytes, std::convert::Infallible>(frame);
                }
                // Custom (non-OpenAI) `n_tokens` field: how many model
                // tokens this chunk carries. Spec-decode emits 1..=K+1
                // tokens per chunk; downstream tok/s would be wrong if
                // it counted chunks. Standard clients ignore unknown
                // fields; our orchestrator reads it.
                // Special-token framing (Inkling) → textual delimiters, same
                // translation as the non-streaming path; withheld text (a
                // tool call's name/JSON) surfaces on the closing marker.
                let text = {
                    let mut guard = marker.lock().unwrap();
                    match guard.as_mut() {
                        Some(f) => {
                            let mut t = f.feed(&chunk);
                            if chunk.is_final {
                                t.push_str(&f.finish());
                            }
                            t
                        }
                        None => chunk.text.clone(),
                    }
                };
                let payload = serde_json::json!({
                    "id": task_id,
                    "object": "chat.completion.chunk",
                    "created": now_unix(),
                    "model": model,
                    "n_tokens": chunk.token_count(),
                    "completion_tokens": chunk.completion_tokens,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": text,
                        },
                        "finish_reason": if chunk.is_final {
                            Some(chunk.finish_reason.map(|f| f.as_openai_str()).unwrap_or("stop"))
                        } else {
                            None
                        },
                    }],
                });
                let line = format!("data: {payload}\n\n");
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
            if include_usage && final_finished.load(Ordering::Relaxed) {
                let prompt = final_prompt.load(Ordering::Relaxed);
                let completion = final_completion.load(Ordering::Relaxed);
                let usage = serde_json::json!({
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
    /// For readiness: the stream notes how it ended ([`note_stream_chunk`]).
    health: AppState,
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
                return Some(self.close_choice("", None, "stop"));
            };
            // Progress chunks carry nothing to send or count.
            if chunk.is_progress() {
                continue;
            }
            note_stream_chunk(&self.health, &chunk);
            // The 200 headers are already on the wire: surface the failure
            // as an SSE error event. No tool_calls or usage follow it.
            if let Some(reason) = &chunk.error {
                warn!(task = %self.task_id, reason = %reason, "engine failed tool task mid-stream; SSE error");
                self.phase = ToolStreamPhase::Tail;
                let frame = sse_error_frame(&self.task_id, reason, "messages");
                tokio::task::yield_now().await;
                return Some(frame);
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
            let frame = if chunk.is_final {
                self.prompt_tokens = chunk.prompt_tokens.unwrap_or(0);
                self.finished =
                    chunk.finish_reason != Some(cascadia_types::FinishReason::Cancelled);
                self.phase = ToolStreamPhase::Tail;
                let reason = chunk
                    .finish_reason
                    .map(|f| f.as_openai_str())
                    .unwrap_or("stop");
                Some(self.close_choice(text, chunk.completion_tokens, reason))
            } else {
                let content = self.splitter.feed(text);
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
    /// tool_calls delta, and a `tool_calls` finish.
    fn close_choice(
        &mut self,
        text: &str,
        completion_tokens: Option<u32>,
        finish_reason: &str,
    ) -> Bytes {
        let n_tokens = std::mem::take(&mut self.held_tokens);
        let (task_id, model) = (&self.task_id, &self.model);
        let out = match self.splitter.finish(text) {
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
            let usage = serde_json::json!({
                "id": self.task_id, "object": "chat.completion.chunk",
                "created": now_unix(), "model": self.model, "choices": [],
                "usage": {
                    "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": completion,
                    "total_tokens": self.prompt_tokens + completion,
                },
            });
            out.push_str(&format!("data: {usage}\n\n"));
        }
        out.push_str("data: [DONE]\n\n");
        Bytes::from(out)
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

/// `prompt_param` is the request field that carries the prompt
/// (`messages`, `prompt`, `input`): OpenAI names it in `param` when the
/// prompt does not fit the context.
fn engine_error_response(
    err: cascadia_engine::EngineError,
    prompt_param: &str,
) -> axum::response::Response {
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
    // Every variant reaching here is a request rejected before generation
    // started, which is what this metric counts. The reasons and statuses are
    // one exhaustive table in cascadia-engine (`EngineError::rejection_reason`
    // / `http_status`), shared with every other caller that fronts an engine,
    // so a new variant fails to compile until it is classified.
    count_rejected(err.rejection_reason());
    let status =
        StatusCode::from_u16(err.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    // OpenAI's shape for a prompt over the model's window: 400,
    // `invalid_request_error`, `context_length_exceeded`, and `param` naming
    // the prompt field. SDKs and agents key truncate-and-retry off the code,
    // and client libraries off OpenAI's wording of the message, so the
    // engine's text follows that wording in parentheses.
    if let EngineError::PromptTooLong(detail) = &err {
        let (tokens, window) = errors::prompt_counts(detail);
        return api_error_for(
            status,
            errors::context_length_message(prompt_param, window, tokens, detail),
            Some(prompt_param),
            Some("context_length_exceeded"),
        );
    }
    let mut resp = api_error(status, err.to_string(), None);
    // A full queue is the engine at capacity, like the in-flight gate: keep it
    // out of readiness. Not loaded or not connected means the pipeline really
    // is down, so those 503s still flip `/health`.
    if matches!(err, EngineError::QueueFull { .. }) {
        resp.extensions_mut().insert(PreEngineFailure);
        resp.extensions_mut().insert(CapacityRefusal);
    }
    // The 503s here (queue full, engine not loaded or not connected) are all
    // "come back shortly"; `with_retry_after` leaves every other status bare.
    errors::with_retry_after(resp, errors::RETRY_AFTER_SECS)
}

/// The SSE event for an engine error that arrives once a stream's 200 is on
/// the wire: `{"id","object":"error","error":{...}}`, the error object
/// classified as [`classify_chunk_error`] does for a non-streamed answer.
/// `prompt_param` is the request field that carries the prompt.
fn sse_error_frame(task_id: &str, reason: &str, prompt_param: &str) -> Bytes {
    let (status, message, param, code) = classify_chunk_error(reason, prompt_param);
    let mut payload = errors::error_body(status, &message, param, code);
    payload["id"] = serde_json::Value::from(task_id);
    payload["object"] = serde_json::Value::from("error");
    Bytes::from(format!("data: {payload}\n\n"))
}

/// How an engine error that arrives mid-generation (a chunk's `error` text)
/// is answered: `(status, message, param, code)`.
///
/// The text may carry a `task <id>: ` attribution and then a
/// `backend error: ` wrapper (as `cascadia_engine::is_client_error_reason`
/// reads it); behind them, a prompt over the window is a 400
/// `context_length_exceeded` naming `prompt_param` and worded as
/// [`engine_error_response`] words the typed refusal (OpenVINO GenAI's own
/// NPU prompt cap, [`errors::genai_npu_prompt_cap`], is one too), and the other
/// client-fault refusals (`unsupported input: `, `invalid_request: `,
/// `invalid configuration: `) are a 400 with the text as it came, the status
/// `EngineError::http_status` gives those variants. Anything else is the
/// pipeline's failure: a 503 with the text.
fn classify_chunk_error<'p>(
    reason: &str,
    prompt_param: &'p str,
) -> (StatusCode, String, Option<&'p str>, Option<&'static str>) {
    let mut r = reason;
    if let Some(rest) = r.strip_prefix("task ") {
        r = rest.split_once(": ").map_or(r, |(_, after)| after);
    }
    if let Some(rest) = r.strip_prefix("backend error: ") {
        r = rest;
    }
    if let Some(detail) = r.strip_prefix("prompt too long: ") {
        let (tokens, window) = errors::prompt_counts(detail);
        return (
            StatusCode::BAD_REQUEST,
            errors::context_length_message(prompt_param, window, tokens, detail),
            Some(prompt_param),
            Some("context_length_exceeded"),
        );
    }
    if let Some((tokens, window)) = errors::genai_npu_prompt_cap(r) {
        return (
            StatusCode::BAD_REQUEST,
            errors::context_length_message(prompt_param, window, tokens, r),
            Some(prompt_param),
            Some("context_length_exceeded"),
        );
    }
    let client_fault = [
        "unsupported input: ",
        cascadia_engine::CLIENT_ERROR_PREFIX,
        "invalid configuration: ",
    ]
    .iter()
    .any(|p| r.starts_with(p));
    let status = if client_fault {
        StatusCode::BAD_REQUEST
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (status, reason.to_owned(), None, None)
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
    /// OpenAI answers it with a 400, not a 413 (that is for byte limits).
    #[test]
    fn prompt_too_long_maps_to_400_not_503() {
        let r = engine_error_response(
            cascadia_engine::EngineError::PromptTooLong(
                "prompt is 207 tokens but this worker's per-slot KV region holds 127".into(),
            ),
            "messages",
        );
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    }

    /// An engine that is not up yet is a "come back later" 503 like a full
    /// queue, so it carries `Retry-After`; a 500 or a 400 does not.
    #[test]
    fn engine_not_loaded_503_carries_retry_after() {
        use cascadia_engine::EngineError;
        for err in [EngineError::NotLoaded, EngineError::NotConnected] {
            let r = engine_error_response(err, "messages");
            assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(r.headers()[header::RETRY_AFTER], "1");
            // The pipeline really is down: readiness must flip.
            assert!(r.extensions().get::<PreEngineFailure>().is_none());
            assert!(r.extensions().get::<CapacityRefusal>().is_none());
        }
        // A full queue is a capacity refusal, like the in-flight gate's 503.
        for r in [
            engine_error_response(EngineError::QueueFull { queued: 8, cap: 8 }, "messages"),
            capacity_refusal(),
        ] {
            assert!(r.extensions().get::<PreEngineFailure>().is_some());
            assert!(r.extensions().get::<CapacityRefusal>().is_some());
        }
        for (err, status) in [
            (
                EngineError::Backend("x".into()),
                StatusCode::INTERNAL_SERVER_ERROR,
            ),
            (
                EngineError::PromptTooLong("x".into()),
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let r = engine_error_response(err, "messages");
            assert_eq!(r.status(), status);
            assert!(r.headers().get(header::RETRY_AFTER).is_none(), "{status}");
        }
    }

    /// Over-window is OpenAI's `context_length_exceeded`, with `param`
    /// naming the prompt field; clients key truncate-and-retry off that
    /// code, not off the message text.
    #[tokio::test]
    async fn prompt_too_long_carries_context_length_exceeded() {
        let r = engine_error_response(
            cascadia_engine::EngineError::PromptTooLong("x".into()),
            "messages",
        );
        let body = to_bytes(r.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert_eq!(v["error"]["param"], "messages");
        // No window in the engine's text: OpenAI's no-window form, with the
        // engine's own text after it.
        assert_eq!(
            v["error"]["message"],
            "This model's maximum context length is exceeded: your messages exceeded the \
             available context size. Please reduce the length of the messages. (x)"
        );
    }

    /// Client libraries spot context overflow by these: LiteLLM matches
    /// "this model's maximum context length is", crewAI and pydantic-ai
    /// "maximum context length", Cline a 400 with `context_length_exceeded`.
    #[tokio::test]
    async fn over_window_message_matches_client_detectors() {
        // One engine text per message form: over the window, at it, no
        // count, no window, neither.
        for detail in [
            "prompt is 9000 tokens; the model's window is 8192",
            "prompt is 8192 tokens; the model's window is 8192",
            "the model's window is 8192",
            "prompt is at least 5875 tokens",
            "3 images do not fit the context",
        ] {
            let r = engine_error_response(
                cascadia_engine::EngineError::PromptTooLong(detail.into()),
                "messages",
            );
            assert_eq!(r.status(), StatusCode::BAD_REQUEST);
            let body = to_bytes(r.into_body(), 4096).await.unwrap();
            let v: Value = serde_json::from_slice(&body).unwrap();
            let m = v["error"]["message"].as_str().unwrap().to_lowercase();
            assert!(m.contains("this model's maximum context length is"), "{m}");
            assert!(m.contains("maximum context length"), "{m}");
            assert_eq!(v["error"]["code"], "context_length_exceeded");
        }
    }

    /// The engines that word their window "accepts at most" (ov-genai's
    /// batch cap, a pipeline stage's model window) and "context budget is"
    /// (sparse-moe) get the 400 that states the window and the prompt's
    /// tokens, not the unknown-window form.
    #[tokio::test]
    async fn every_window_wording_states_the_window_in_the_400() {
        for detail in [
            "prompt is 9000 tokens but this model accepts at most 8192",
            "prompt is 9000 tokens but this model's context budget is 8192",
        ] {
            let r = engine_error_response(
                cascadia_engine::EngineError::PromptTooLong(detail.into()),
                "messages",
            );
            assert_eq!(r.status(), StatusCode::BAD_REQUEST);
            let v: Value =
                serde_json::from_slice(&to_bytes(r.into_body(), 4096).await.unwrap()).unwrap();
            assert_eq!(
                v["error"]["message"],
                format!(
                    "This model's maximum context length is 8192 tokens. However, your messages \
                     resulted in 9000 tokens. Please reduce the length of the messages. ({detail})"
                ),
            );
        }
    }

    /// Only the window refusal carries `param` and a code; every other
    /// engine error keeps both null.
    #[tokio::test]
    async fn other_engine_errors_carry_no_context_code() {
        let r = engine_error_response(
            cascadia_engine::EngineError::UnsupportedInput("img".into()),
            "messages",
        );
        let v: Value =
            serde_json::from_slice(&to_bytes(r.into_body(), 4096).await.unwrap()).unwrap();
        assert!(v["error"]["code"].is_null(), "{v}");
        assert!(v["error"]["param"].is_null(), "{v}");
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
            (
                EngineError::UnsupportedInput("img".into()),
                "invalid_request",
            ),
        ];
        for (err, reason) in cases {
            let before = cascadia_metrics::API_REJECTED_TOTAL
                .with_label_values(&[reason])
                .get();
            let status = engine_error_response(err, "messages").status();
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
    /// and `prompt_too_long_maps_to_400_not_503` drives the same arm on
    /// another test thread, so an `== before + 1` assertion races it. That
    /// this is NOT also booked as `capacity` needs no assertion — the two
    /// live in exclusive arms of one `match`.
    #[test]
    fn prompt_over_window_counts_its_own_rejection_reason() {
        let before = cascadia_metrics::API_REJECTED_TOTAL
            .with_label_values(&["prompt_over_window"])
            .get();
        let r = engine_error_response(
            cascadia_engine::EngineError::PromptTooLong(
                "prompt is 207 tokens but this worker's per-slot KV region holds 127".into(),
            ),
            "messages",
        );
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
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
            parts: Vec::new(),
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

    pub(crate) async fn make_app() -> Router {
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
        assert_eq!(
            v["data"][0]["input_modalities"],
            serde_json::json!(["text"])
        );
    }

    /// Clients discover image support from `/v1/models` before sending one.
    #[tokio::test]
    async fn list_models_advertises_image_input_on_vlm() {
        let response = make_image_app()
            .await
            .oneshot(
                Request::builder()
                    .uri("/v1/models")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let v: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 1024).await.unwrap()).unwrap();
        assert_eq!(
            v["data"][0]["input_modalities"],
            serde_json::json!(["text", "image"])
        );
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
    pub(crate) async fn post_chat(app: Router, payload: serde_json::Value) -> (StatusCode, Value) {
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

    /// A value outside OpenAI's range, or a field OpenAI defines that this
    /// server cannot honour, is a 400 naming the field in `param` — on a
    /// streaming request too, before any 200 stream starts. The in-range
    /// and no-op forms are served.
    #[tokio::test]
    async fn out_of_range_and_unsupported_fields_name_their_param() {
        let app = make_tool_app().await;
        let refused = [
            (serde_json::json!({"temperature": -0.1}), "temperature"),
            (serde_json::json!({"temperature": 2.5}), "temperature"),
            (serde_json::json!({"top_p": 1.5}), "top_p"),
            (
                serde_json::json!({"frequency_penalty": 3}),
                "frequency_penalty",
            ),
            (
                serde_json::json!({"presence_penalty": -3}),
                "presence_penalty",
            ),
            (serde_json::json!({"n": 0}), "n"),
            (serde_json::json!({"n": 2}), "n"),
            (
                serde_json::json!({"logprobs": true, "top_logprobs": 21}),
                "top_logprobs",
            ),
            (
                serde_json::json!({"reasoning_effort": "turbo"}),
                "reasoning_effort",
            ),
            (
                serde_json::json!({"logit_bias": {"50256": -100}}),
                "logit_bias",
            ),
            (
                serde_json::json!({"modalities": ["text", "audio"]}),
                "modalities",
            ),
            (serde_json::json!({"modalities": "text"}), "modalities"),
            (serde_json::json!({"modalities": [1]}), "modalities"),
            (serde_json::json!({"modalities": {}}), "modalities"),
            (
                serde_json::json!({"audio": {"voice": "alloy", "format": "wav"}}),
                "audio",
            ),
            (
                serde_json::json!({"web_search_options": {}}),
                "web_search_options",
            ),
            (
                serde_json::json!({"tools": [{"type": "custom",
                    "custom": {"name": "f"}}]}),
                "tools",
            ),
            (
                serde_json::json!({"tools": [{"type": "function"}]}),
                "tools",
            ),
            // The tool's own fault, not the choice naming it.
            (
                serde_json::json!({"tools": [{"type": "custom", "custom": {"name": "f"}}],
                    "tool_choice": {"type": "function", "function": {"name": "f"}}}),
                "tools",
            ),
            (
                serde_json::json!({"tools": [{"type": "function", "function": null}],
                    "tool_choice": {"type": "function", "function": {"name": "f"}}}),
                "tools",
            ),
            (
                serde_json::json!({"tools": [{"type": "function", "function": "f"}]}),
                "tools",
            ),
            (
                serde_json::json!({"tools": [{"type": "function", "function": ["f"]}]}),
                "tools",
            ),
            (
                serde_json::json!({"tools": [{"type": "function", "function": 3}]}),
                "tools",
            ),
        ];
        for (extra, param) in refused {
            for stream in [false, true] {
                let mut body = serde_json::json!({"model": "mock-model", "stream": stream,
                    "messages": [{"role": "user", "content": "hi"}]});
                body.as_object_mut()
                    .unwrap()
                    .extend(extra.as_object().unwrap().clone());
                let (status, v) = post_chat(app.clone(), body).await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "{extra} stream={stream}: {v}"
                );
                assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
                assert_eq!(v["error"]["param"], param, "{extra}: {v}");
                assert!(!v["error"]["message"].as_str().unwrap().is_empty());
            }
        }

        let nine: Vec<String> = (0..9).map(|i| format!("s{i}")).collect();
        let mut accepted = vec![
            serde_json::json!({"temperature": 0}),
            serde_json::json!({"temperature": 2}),
            serde_json::json!({"top_p": 0}),
            serde_json::json!({"top_p": 1}),
            serde_json::json!({"frequency_penalty": 2, "presence_penalty": -2}),
            serde_json::json!({"frequency_penalty": -2, "presence_penalty": 2}),
            serde_json::json!({"n": 1}),
            serde_json::json!({"n": null}),
            serde_json::json!({"logprobs": true, "top_logprobs": 20}),
            serde_json::json!({"top_logprobs": null}),
            serde_json::json!({"stop": nine}),
            serde_json::json!({"stop": []}),
            serde_json::json!({"logit_bias": {}}),
            serde_json::json!({"logit_bias": null}),
            serde_json::json!({"modalities": ["text"]}),
            serde_json::json!({"modalities": []}),
            serde_json::json!({"modalities": null}),
            serde_json::json!({"audio": null}),
            serde_json::json!({"web_search_options": null}),
            serde_json::json!({"response_format": {"type": "json_object"}}),
            serde_json::json!({"stream_options": {"include_usage": true}}),
        ];
        accepted.extend(
            validate::REASONING_EFFORTS
                .iter()
                .map(|e| serde_json::json!({ "reasoning_effort": e })),
        );
        for extra in accepted {
            let mut body = serde_json::json!({"model": "mock-model", "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let (status, v) = post_chat(app.clone(), body).await;
            assert_eq!(status, StatusCode::OK, "{extra}: {v}");
        }
    }

    /// `/v1/completions` holds its sampling fields to the same ranges.
    #[tokio::test]
    async fn completions_out_of_range_fields_name_their_param() {
        let cases = [
            (serde_json::json!({"temperature": 3}), "temperature"),
            (serde_json::json!({"n": 2}), "n"),
            (
                serde_json::json!({"logit_bias": {"50256": -100}}),
                "logit_bias",
            ),
        ];
        for (extra, param) in cases {
            for stream in [false, true] {
                let mut body = serde_json::json!({"model": "mock-model", "prompt": "hi",
                    "stream": stream});
                body.as_object_mut()
                    .unwrap()
                    .extend(extra.as_object().unwrap().clone());
                let (status, v) = post_completions(make_app().await, body).await;
                assert_eq!(
                    status,
                    StatusCode::BAD_REQUEST,
                    "{extra} stream={stream}: {v}"
                );
                assert_eq!(v["error"]["param"], param, "{extra}: {v}");
            }
        }
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({"model": "mock-model", "prompt": "hi", "max_tokens": 4,
                "temperature": 2, "n": 1, "logit_bias": {}}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({"model": "mock-model", "max_tokens": 64, "stop": "charlie",
                "prompt": "alpha bravo charlie delta"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(
            v["choices"][0]["text"].as_str().unwrap().trim(),
            "alpha bravo"
        );
    }

    /// Nine stop strings, more than OpenAI documents, are served: clients
    /// such as editor autocompletes send that many. Every one reaches the
    /// stop list the API trims at, so the ninth still cuts the output.
    #[tokio::test]
    async fn any_number_of_stop_sequences_all_trim_the_output() {
        let mut nine: Vec<String> = (0..8).map(|i| format!("zz{i}")).collect();
        nine.push("charlie".to_owned());

        let (status, v) = post_chat(
            make_app().await,
            serde_json::json!({"model": "mock-model", "max_tokens": 64, "stop": nine,
                "messages": [{"role": "user", "content": "alpha bravo charlie delta"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert_eq!(content.trim(), "alpha bravo", "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");

        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({"model": "mock-model", "max_tokens": 64, "stop": nine,
                "prompt": "alpha bravo charlie delta"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let text = v["choices"][0]["text"].as_str().unwrap();
        assert_eq!(text.trim(), "alpha bravo", "{v}");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");

        let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [], "stop": nine}))
        .unwrap();
        assert_eq!(req.sampling_params().stop, nine);
    }

    /// End to end: an array-content request is served like the string form.
    #[tokio::test]
    async fn chat_accepts_content_part_array() {
        let (status, v) = post_chat(
            make_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hello there"}]}],
                "max_tokens": 4,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body: {v}");
        assert_eq!(v["object"], "chat.completion");
    }

    /// Every pre-engine error, including a body that fails to parse, comes
    /// back in OpenAI's `{"error":{message,type,param,code}}` shape — the
    /// SDKs read `error.message` and drop anything else.
    #[tokio::test]
    async fn errors_use_openai_shape() {
        let image = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}],
        });
        let empty = serde_json::json!({"model": "mock-model", "messages": []});
        let missing_model = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});
        for (payload, needle) in [
            (image, "image_url"),
            (empty, "no prompt content"),
            (missing_model, "model"),
        ] {
            let (status, v) = post_chat(make_app().await, payload).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "body: {v}");
            let err = &v["error"];
            assert_eq!(err["type"], "invalid_request_error", "body: {v}");
            assert!(err["param"].is_null() && err["code"].is_null(), "body: {v}");
            let msg = err["message"].as_str().unwrap_or_default();
            assert!(msg.contains(needle), "expected {needle:?} in {msg:?}");
        }
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({"model": "mock-model", "prompt": ["one", "two"]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("multi-prompt"));
    }

    /// A body that fails to parse reports serde's reason and JSON path only:
    /// no axum wrapper text, no `at line N column M`.
    #[tokio::test]
    async fn parse_errors_carry_only_the_reason() {
        let cases = [
            (
                r#"{"model":"m","messages":[{"role":"user","content":[{"type":"input_audio"}]}]}"#,
                "messages[0]: content part type `input_audio` is not supported; only `text`, \
                 `image_url` and `video_url` parts are accepted",
            ),
            (r#"{"messages":[]}"#, "missing field `model`"),
        ];
        for (body, want) in cases {
            let response = make_app()
                .await
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/chat/completions")
                        .header("content-type", "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let v: Value =
                serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap())
                    .unwrap();
            assert_eq!(v["error"]["message"], want, "body: {v}");
        }
        let response = make_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from("{not json"))
                    .unwrap(),
            )
            .await
            .unwrap();
        let v: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(
            msg.starts_with("request body is not valid JSON") && !msg.contains(" at line "),
            "{msg}"
        );
    }

    #[test]
    fn strip_json_position_only_strips_a_real_position() {
        assert_eq!(strip_json_position("bad at line 1 column 9"), "bad");
        assert_eq!(strip_json_position("look at line one"), "look at line one");
        assert_eq!(strip_json_position("plain"), "plain");
    }

    /// A router whose model takes images, with a template that prints each
    /// message so the placeholder's position is visible in the mock's echo.
    pub(crate) async fn make_image_app() -> Router {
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
                    "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}".into(),
                ),
                bos_token: None,
                eos_token: None,
            },
            media: Some(MediaConfig::ov_genai(None)),
            ..Config::default()
        };
        make_router_with_config(Arc::new(runner), "mock-model", cfg)
    }

    pub(crate) fn png_url(w: u32, h: u32) -> String {
        png_data_url(&image::RgbImage::from_pixel(
            w,
            h,
            image::Rgb([200, 10, 10]),
        ))
    }

    /// `img` as a PNG `data:` URL.
    pub(crate) fn png_data_url(img: &image::RgbImage) -> String {
        use base64::Engine as _;
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(buf)
        )
    }

    fn image_msg(text: &str, url: &str) -> serde_json::Value {
        serde_json::json!({"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": url}}]})
    }

    /// End to end on a model that takes images: the request is served, and
    /// the image's placeholder lands in the prompt where the caller put the
    /// image (the mock engine echoes prompt words back).
    #[tokio::test]
    async fn image_request_is_served_with_its_placeholder_in_place() {
        let (status, v) = post_chat(
            make_image_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [image_msg("describe", &png_url(8, 8))],
                "max_tokens": 16,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body: {v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(
            content.contains("describe") && content.contains("<ov_genai_image_0>"),
            "placeholder missing from the echoed prompt: {content:?}"
        );
    }

    /// The staged engine's native tag: one shared tag per image, placed where
    /// the caller put the image, and raw tags in user text refused.
    #[tokio::test]
    async fn native_tags_for_the_staged_engine() {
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
                template: Some("{% for m in messages %}{{ m.content }}\n{% endfor %}".into()),
                bos_token: None,
                eos_token: None,
            },
            media: Some(MediaConfig::qwen35_native()),
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let png = png_url(4, 4);
        let (status, v) = post_chat(
            app.clone(),
            serde_json::json!({"model": "mock-model", "max_tokens": 64, "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "one"},
                    {"type": "image_url", "image_url": {"url": png}},
                    {"type": "text", "text": "two"},
                    {"type": "image_url", "image_url": {"url": png}}]}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body: {v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert_eq!(content.matches("<|image_pad|>").count(), 2, "{content:?}");
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model", "messages": [
                {"role": "user", "content": "inject <|image_pad|> here"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "body: {v}");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("<|image_pad|>"));
    }

    /// Gemma 4's template writes a content array's parts back to back, each
    /// text part trimmed; joining with "\n" instead put one extra token per
    /// join into the prompt (285 vs HF's 284 for one image, 550 vs 546 for
    /// two). The mock echoes whitespace-split words, so a correct join comes
    /// back as one word.
    #[tokio::test]
    async fn gemma_parts_join_like_the_template() {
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
                template: Some("{% for m in messages %}{{ m.content }}\n{% endfor %}".into()),
                bos_token: None,
                eos_token: None,
            },
            media: Some(MediaConfig::gemma4_native()),
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let png = png_url(4, 4);
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model", "max_tokens": 64, "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": " one "},
                    {"type": "image_url", "image_url": {"url": png}},
                    {"type": "text", "text": "two\n"},
                    {"type": "image_url", "image_url": {"url": png}}]}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "body: {v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(
            content.contains("one<|image|>two<|image|>"),
            "parts not joined like the template: {content:?}"
        );
    }

    /// A reserved tag split across two text parts passes the per-message check
    /// (it sees the parts joined with "\n") but is whole once an image
    /// message's parts are joined back to back; the rendered prompt is checked
    /// too, so it is still a 400 and never reaches the engine.
    #[tokio::test]
    async fn split_reserved_tag_is_a_400() {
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
                template: Some("{% for m in messages %}{{ m.content }}\n{% endfor %}".into()),
                bos_token: None,
                eos_token: None,
            },
            media: Some(MediaConfig::qwen35_native()),
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model", "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "<|video"},
                    {"type": "text", "text": "_pad|>"},
                    {"type": "image_url", "image_url": {"url": png_url(4, 4)}}]}]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "body: {v}");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("<|video_pad|>"));
    }

    /// A template saved with Windows line endings renders exactly like the
    /// same template with \n, as Jinja2 normalises them.
    #[test]
    fn crlf_templates_render_like_lf() {
        let lf = "{%- set sys = 'line one\nline two' %}[S]{{ sys }}[/S]\n{%- for m in messages %}{{ m.content }}\n{% endfor %}";
        let crlf = lf.replace('\n', "\r\n");
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            parts: Vec::new(),
        }];
        let render = |src: &str| {
            let env = build_chat_env(src).unwrap();
            render_with_chat_env(&env, &msgs, "<s>", "</s>", false, None, None).unwrap()
        };
        let want = render(lf);
        assert!(!want.contains('\r'));
        assert_eq!(render(&crlf), want);
        assert_eq!(render(&lf.replace('\n', "\r")), want);
    }

    /// Everything the image path refuses comes back as an OpenAI-shaped 400
    /// naming the reason.
    /// A model without image input refuses `image_url` parts with an OpenAI
    /// 400 naming the cause, and an engine that still receives media (the
    /// in-engine refusal) maps to the same 400.
    #[tokio::test]
    async fn text_only_models_refuse_images_with_a_400() {
        let (status, v) = post_chat(
            make_app().await,
            serde_json::json!({"model": "mock-model",
                "messages": [image_msg("what is this?", &png_url(4, 4))]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("does not accept image input"), "{msg}");

        let r = engine_error_response(
            cascadia_engine::EngineError::UnsupportedInput(
                "the gemma4 engine does not accept image input (1 image(s) in the request)".into(),
            ),
            "messages",
        );
        assert_eq!(r.status(), StatusCode::BAD_REQUEST);
    }

    /// A VLM export served without images (Pixtral on ov-genai) says why and
    /// what serves them, after the usual refusal.
    #[tokio::test]
    async fn image_refusal_carries_the_no_media_reason() {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            no_media_reason: Some("serve its images with ov-runtime".into()),
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model",
                "messages": [image_msg("what is this?", &png_url(4, 4))]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert_eq!(
            v["error"]["message"],
            "model `mock-model` does not accept image input (`image_url` content parts): \
             serve its images with ov-runtime"
        );
    }

    /// A body over the limit stays a 413, with a message that names the
    /// likely cause instead of axum's "length limit exceeded".
    #[tokio::test]
    async fn oversized_bodies_get_a_readable_openai_413() {
        let big = "A".repeat(DEFAULT_MAX_BODY_BYTES + 1024);
        let response = make_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({"model": "mock-model", "messages": [
                            image_msg("x", &format!("data:image/png;base64,{big}"))]})
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body = to_bytes(response.into_body(), 16384).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("larger than this server accepts"), "{msg}");
        assert!(msg.contains("input_modalities"), "{msg}");
        // A byte limit is not the context window.
        assert!(v["error"]["code"].is_null(), "{v}");
    }

    /// A prompt the engine refuses as over its window is OpenAI's 400
    /// `context_length_exceeded` on every route, streamed or not, with
    /// `param` naming the route's prompt field. A streamed request is
    /// refused at submit, before the stream opens, so it too gets a plain
    /// JSON 400 and not an SSE error frame.
    #[tokio::test]
    async fn over_window_prompts_are_openai_400_on_every_route() {
        let p = "__prompt_too_long__";
        let cases = [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": p}]}),
                "messages",
            ),
            (
                "/v1/completions",
                serde_json::json!({"model": "mock-model", "prompt": p}),
                "prompt",
            ),
            (
                "/v1/responses",
                serde_json::json!({"model": "mock-model", "input": p}),
                "input",
            ),
        ];
        for (uri, body, param) in cases {
            for stream in [false, true] {
                let mut body = body.clone();
                body["stream"] = serde_json::json!(stream);
                let response = make_app()
                    .await
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(uri)
                            .header("content-type", "application/json")
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                let ctx = format!("{uri} stream={stream}");
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{ctx}");
                let ct = response
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                assert!(ct.starts_with("application/json"), "{ctx}: {ct}");
                let v: Value =
                    serde_json::from_slice(&to_bytes(response.into_body(), 16384).await.unwrap())
                        .unwrap();
                assert_eq!(v["error"]["type"], "invalid_request_error", "{ctx}: {v}");
                assert_eq!(v["error"]["code"], "context_length_exceeded", "{ctx}: {v}");
                assert_eq!(v["error"]["param"], param, "{ctx}: {v}");
                let m = v["error"]["message"].as_str().unwrap_or_default();
                let want = format!(
                    "This model's maximum context length is 8192 tokens. However, your \
                     {param} resulted in 9000 tokens."
                );
                assert!(m.starts_with(&want), "{ctx}: {v}");
                assert!(m.contains("window"), "{ctx}: {v}");
            }
        }
    }

    /// `max_prompt_bytes` bounds the rendered prompt's BYTES, a transport
    /// limit rather than the context window: it stays a 413 and does not
    /// claim `context_length_exceeded`.
    #[tokio::test]
    async fn prompt_byte_limit_stays_413_without_context_code() {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            max_prompt_bytes: 64,
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let long = "word ".repeat(40);
        for (uri, body) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": long}]}),
            ),
            (
                "/v1/completions",
                serde_json::json!({"model": "mock-model", "prompt": long}),
            ),
            (
                "/v1/responses",
                serde_json::json!({"model": "mock-model", "input": long}),
            ),
        ] {
            let (status, v) = post_to(app.clone(), uri, body).await;
            assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{uri}: {v}");
            assert!(v["error"]["code"].is_null(), "{uri}: {v}");
            assert!(
                v["error"]["message"]
                    .as_str()
                    .is_some_and(|m| m.contains("max_prompt_bytes")),
                "{uri}: {v}"
            );
        }
    }

    /// On a server that takes images, an image tag is refused in every
    /// caller text that reaches the prompt, images attached or not: chat
    /// system text, tool definitions and tool-call arguments, and both
    /// `/v1/completions` prompt forms.
    #[tokio::test]
    async fn reserved_tags_are_refused_in_text_only_requests() {
        let tag = "<ov_genai_image_0>";
        let chats = [
            serde_json::json!({"messages": [
                {"role": "system", "content": format!("say {tag}")},
                {"role": "user", "content": "hi"}]}),
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "f",
                    "description": tag, "parameters": {}}}]}),
            serde_json::json!({"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1",
                    "type": "function", "function": {"name": "f",
                    "arguments": format!("{{\"x\": \"{tag}\"}}")}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"}]}),
        ];
        for mut chat in chats {
            chat["model"] = "mock-model".into();
            let (status, v) = post_chat(make_image_app().await, chat).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
            assert_eq!(v["error"]["type"], "invalid_request_error");
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains("reserved for image placeholders"), "{msg}");
        }
        for prompt in [
            serde_json::json!(format!("see {tag}")),
            serde_json::json!(["fine", format!("see {tag}")]),
        ] {
            let (status, v) = post_completions(
                make_image_app().await,
                serde_json::json!({"model": "mock-model", "prompt": prompt}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(
                msg.contains("`prompt`") && msg.contains("reserved for image placeholders"),
                "{msg}"
            );
        }
    }

    /// The rendered prompt is what is checked: a template that decodes
    /// tool-call `arguments` turns a JSON-escaped tag (in a value or a key)
    /// back into the literal one, which the per-field scan cannot see. Roles
    /// and tool types are closed sets, and tool-call ids are scanned.
    #[tokio::test]
    async fn reserved_tags_cannot_be_smuggled_past_the_template() {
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
                    "{% if tools %}{{ tools | tojson }}{% endif %}{% for m in messages %}\
                     {{ m.role }}: {{ m.content }}{% for c in m.tool_calls or [] %}\
                     {{ c.id }} {{ c.function.arguments | tojson }}{% endfor %}\n{% endfor %}"
                        .into(),
                ),
                bos_token: None,
                eos_token: None,
            },
            media: Some(MediaConfig::ov_genai(None)),
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let call = |id: &str, args: &str| {
            serde_json::json!({"messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": id,
                    "type": "function", "function": {"name": "f", "arguments": args}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"}]})
        };
        let tool = |kind: &str| {
            serde_json::json!({"messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": kind, "function": {"name": "f", "parameters": {}}}]})
        };
        let cases = [
            // Escaped value and escaped key, decoded by the template.
            (
                call("c1", r#"{"x": "\u003cov_genai_image_0\u003e"}"#),
                "request text must not contain `<ov_genai_image_`",
            ),
            (
                call("c1", r#"{"\u003cov_genai_image_0>": 1}"#),
                "request text must not contain `<ov_genai_image_`",
            ),
            (
                call("<ov_genai_image_0>", "{}"),
                "reserved for image placeholders",
            ),
            (
                serde_json::json!({"messages": [
                    {"role": "user<ov_genai_image_0>", "content": "hi"}]}),
                "role `user<ov_genai_image_0>` is not supported",
            ),
            (tool("<ov_genai_image_0>"), "`type` must be `function`"),
        ];
        for (mut body, needle) in cases {
            body["model"] = "mock-model".into();
            let (status, v) = post_chat(app.clone(), body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
            assert_eq!(v["error"]["type"], "invalid_request_error");
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains(needle), "expected {needle:?} in {msg:?}");
        }
        // The same tool call without a tag is served.
        let mut ok = call("c1", r#"{"x": "plain"}"#);
        ok["model"] = "mock-model".into();
        let (status, v) = post_chat(app, ok).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    /// A text-only server reserves nothing: the same text is served.
    #[tokio::test]
    async fn text_only_servers_do_not_reserve_image_tags() {
        let (status, v) = post_chat(
            make_app().await,
            serde_json::json!({"model": "mock-model", "messages": [
                {"role": "system", "content": "say <ov_genai_image_0>"},
                {"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let (status, v) = post_completions(
            make_app().await,
            serde_json::json!({"model": "mock-model", "prompt": "see <ov_genai_image_0>"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    #[tokio::test]
    async fn image_requests_are_refused_with_openai_400s() {
        let png = png_url(4, 4);
        let nine: Vec<_> = (0..9).map(|_| image_msg("x", &png)).collect();
        let cases = [
            (
                serde_json::json!([image_msg("x", "https://example.com/a.png")]),
                "only `data:`",
            ),
            (
                serde_json::json!([image_msg("x", "data:image/png;base64,aGVsbG8=")]),
                "image 0: unsupported image format",
            ),
            (serde_json::json!(nine), "the limit is 8"),
            (
                serde_json::json!([{"role": "system", "content": [
                    {"type": "image_url", "image_url": {"url": png}}]}]),
                "only accepted in `user` messages",
            ),
            (
                serde_json::json!([{"role": "user", "content": "see <ov_genai_image_0>"}]),
                "reserved for image placeholders",
            ),
        ];
        for (messages, needle) in cases {
            let (status, v) = post_chat(
                make_image_app().await,
                serde_json::json!({"model": "mock-model", "messages": messages}),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "body: {v}");
            assert_eq!(v["error"]["type"], "invalid_request_error");
            let msg = v["error"]["message"].as_str().unwrap_or_default();
            assert!(msg.contains(needle), "expected {needle:?} in {msg:?}");
        }
    }

    /// With remote URLs enabled the image is fetched, decoded and placed like
    /// a `data:` one; with them disabled (the default) the same URL is a 400.
    #[tokio::test]
    async fn remote_image_urls_are_opt_in() {
        let png = {
            let img = image::RgbImage::from_pixel(4, 4, image::Rgb([9, 9, 9]));
            let mut buf = Vec::new();
            img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
                .unwrap();
            buf
        };
        let srv = Router::new().route(
            "/a.png",
            get(move || async move { ([(header::CONTENT_TYPE, "image/png")], png.clone()) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/a.png", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, srv).await.unwrap() });

        let app = |allow: bool| async move {
            let runner = Runner::new(Box::new(MockBuilder::new()));
            runner
                .start(
                    PeerLayout::single_stage(),
                    ShardSpec::single_stage("mock-model", "CPU"),
                )
                .await
                .unwrap();
            let mut media = MediaConfig::ov_genai(None);
            media.allow_remote_urls = allow;
            // Loopback over plain HTTP stands in for a public host here; the
            // production policy refuses both (see media::tests).
            media.fetch_policy = media::FetchPolicy {
                allow_http: true,
                allow_non_public: true,
                ..media::FetchPolicy::PUBLIC_HTTPS
            };
            let cfg = Config {
                chat_template: ChatTemplateConfig {
                    template: Some("{% for m in messages %}{{ m.content }}\n{% endfor %}".into()),
                    bos_token: None,
                    eos_token: None,
                },
                media: Some(media),
                ..Config::default()
            };
            make_router_with_config(Arc::new(runner), "mock-model", cfg)
        };
        let body = serde_json::json!({"model": "mock-model", "max_tokens": 16,
            "messages": [image_msg("look", &url)]});
        let (status, v) = post_chat(app(true).await, body.clone()).await;
        assert_eq!(status, StatusCode::OK, "body: {v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(content.contains("<ov_genai_image_0>"), "{content:?}");
        let (status, v) = post_chat(app(false).await, body).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "body: {v}");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("only `data:`"));
    }

    fn user_msg(parts: serde_json::Value) -> ChatMessage {
        serde_json::from_value(serde_json::json!({"role": "user", "content": parts})).unwrap()
    }

    fn png_bytes() -> Vec<u8> {
        let img = image::RgbImage::from_pixel(4, 4, image::Rgb([9, 9, 9]));
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        buf
    }

    /// A config that fetches from a loopback test server over plain HTTP,
    /// which stands in for a public host (the production policy refuses both).
    fn loopback_fetch_cfg() -> Arc<MediaConfig> {
        let mut media = MediaConfig::ov_genai(None);
        media.allow_remote_urls = true;
        media.fetch_policy = media::FetchPolicy {
            allow_http: true,
            allow_non_public: true,
            ..media::FetchPolicy::PUBLIC_HTTPS
        };
        Arc::new(media)
    }

    /// The entry-node fetch: remote images and videos come back as `data:`
    /// URLs holding the fetched bytes, `data:` parts and text as sent, and
    /// `detail` kept.
    #[tokio::test]
    async fn fetch_request_media_inlines_remote_media() {
        use base64::Engine as _;
        let png = png_bytes();
        let mp4 = b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2mp41".to_vec();
        let (png_srv, mp4_srv) = (png.clone(), mp4.clone());
        let srv = Router::new()
            .route(
                "/a.png",
                get(
                    move || async move { ([(header::CONTENT_TYPE, "image/png")], png_srv.clone()) },
                ),
            )
            .route(
                "/v.mp4",
                get(move || async move {
                    (
                        [(header::CONTENT_TYPE, "application/octet-stream")],
                        mp4_srv.clone(),
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, srv).await.unwrap() });

        let inline = png_url(2, 2);
        // A frame list's remote frames are inlined too (the same size as
        // `a.png`, as a video's frames must be).
        let frame = png_url(4, 4);
        let messages = vec![
            user_msg(serde_json::json!([
                {"type": "text", "text": "compare"},
                {"type": "image_url", "image_url": {"url": format!("{base}/a.png"), "detail": "low"}},
                {"type": "image_url", "image_url": {"url": inline}},
                {"type": "video_url", "video_url": {"url": format!("{base}/v.mp4")}},
                {"type": "video_url", "video_url": {"url": [format!("{base}/a.png"), frame.clone()],
                    "fps": 2}},
            ])),
            serde_json::from_value(serde_json::json!({"role": "assistant", "content": "ok"}))
                .unwrap(),
        ];
        let mut two_videos = (*loopback_fetch_cfg()).clone();
        two_videos.max_videos = 2;
        let out = fetch_request_media(Arc::new(two_videos), &messages)
            .await
            .unwrap();
        assert_eq!(out.len(), 2);
        let b64 = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        assert_eq!(
            out[0].parts,
            vec![
                ContentPart::Text("compare".into()),
                ContentPart::ImageUrl {
                    url: format!("data:image/png;base64,{}", b64(&png)),
                    detail: Some("low".into()),
                },
                ContentPart::ImageUrl {
                    url: inline,
                    detail: None,
                },
                ContentPart::VideoUrl {
                    url: format!("data:video/mp4;base64,{}", b64(&mp4)),
                    detail: None,
                },
                ContentPart::VideoFrames {
                    urls: vec![format!("data:image/png;base64,{}", b64(&png)), frame],
                    detail: None,
                    fps: Some(2.0),
                },
            ]
        );
        assert_eq!(out[1].content, "ok");
        // Text only: returned as sent.
        let text = vec![user_msg(
            serde_json::json!([{"type": "text", "text": "hi"}]),
        )];
        let out = fetch_request_media(loopback_fetch_cfg(), &text)
            .await
            .unwrap();
        assert_eq!(out[0].parts, text[0].parts);
    }

    /// A fetched "video" that is no container this server decodes is refused
    /// at the entry node, as the serving node would refuse it.
    #[tokio::test]
    async fn fetch_request_media_refuses_a_fetched_non_video() {
        let srv = Router::new().route(
            "/v.mp4",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "video/mp4")],
                    b"not a video".to_vec(),
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v.mp4", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, srv).await.unwrap() });
        let messages = vec![user_msg(serde_json::json!([
            {"type": "video_url", "video_url": {"url": url}}]))];
        let err = fetch_request_media(loopback_fetch_cfg(), &messages)
            .await
            .unwrap_err();
        assert!(matches!(err, MediaError::Invalid(_)), "{err:?}");
        assert!(
            err.message()
                .starts_with("video 0: the data is not a video"),
            "{err}"
        );
    }

    /// With remote URLs off, a remote image or video is `RemoteDisabled` (a
    /// 400) on both paths, with the message the server has always sent; a
    /// `data:` request passes.
    #[tokio::test]
    async fn remote_urls_off_is_its_own_refusal() {
        let cfg = Arc::new(MediaConfig::ov_genai(None));
        assert!(!cfg.allow_remote_urls);
        let cases = [
            (
                serde_json::json!([{"type": "image_url",
                    "image_url": {"url": "https://example.com/a.png"}}]),
                "image 0: only `data:` image URLs",
            ),
            (
                serde_json::json!([{"type": "video_url",
                    "video_url": {"url": "https://example.com/v.mp4"}}]),
                "video 0: only `data:` video URLs",
            ),
        ];
        for (parts, want) in cases {
            let messages = vec![user_msg(parts)];
            let err = fetch_request_media(Arc::clone(&cfg), &messages)
                .await
                .unwrap_err();
            assert!(matches!(err, MediaError::RemoteDisabled(_)), "{err:?}");
            assert_eq!(err.http_status(), 400);
            assert!(err.message().starts_with(want), "{err}");
        }
        let slots = Arc::new(Semaphore::new(1));
        let messages = vec![user_msg(serde_json::json!([{"type": "image_url",
            "image_url": {"url": "https://example.com/a.png"}}]))];
        let err = prepare_media_with(Arc::clone(&cfg), &slots, &messages).await;
        assert!(matches!(err, Err(MediaError::RemoteDisabled(_))));
        let ok = vec![user_msg(serde_json::json!([{"type": "image_url",
            "image_url": {"url": png_url(2, 2)}}]))];
        assert!(fetch_request_media(cfg, &ok).await.is_ok());
    }

    /// A refused fetch never echoes its URL: presigned URLs carry
    /// credentials in the query (and sometimes the path or userinfo).
    #[tokio::test]
    async fn fetch_errors_never_contain_the_url() {
        let mut media = MediaConfig::ov_genai(None);
        media.allow_remote_urls = true;
        let cfg = Arc::new(media);
        for url in [
            "https://127.0.0.1/SECRETPATH/a.png?X-Amz-Signature=SECRETSIG",
            "https://10.1.2.3/SECRETPATH/a.png?sig=SECRETSIG",
            "http://example.com/SECRETPATH/a.png?sig=SECRETSIG",
            "https://example.com:8443/SECRETPATH/a.png?sig=SECRETSIG",
            "https://user:SECRETPW@example.com/SECRETPATH/a.png",
            "https://exa mple.com/SECRETPATH/a.png?sig=SECRETSIG",
        ] {
            for parts in [
                serde_json::json!([{"type": "image_url", "image_url": {"url": url}}]),
                serde_json::json!([{"type": "video_url", "video_url": {"url": url}}]),
            ] {
                let err = fetch_request_media(Arc::clone(&cfg), &[user_msg(parts)])
                    .await
                    .unwrap_err();
                let msg = err.message();
                assert!(!msg.contains("SECRET"), "{url} -> {msg}");
                assert!(!msg.contains("a.png"), "{url} -> {msg}");
            }
        }
    }

    /// An image request is admitted (or refused) before any decoding: with
    /// no capacity left, even an undecodable image gets the 503, proving no
    /// decode ran outside the in-flight cap.
    #[tokio::test]
    async fn image_request_takes_its_permit_before_decoding() {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            media: Some(MediaConfig::ov_genai(None)),
            max_concurrent_requests: 0,
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model", "messages": [
                image_msg("x", "data:image/png;base64,aGVsbG8=")]}),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body: {v}");
    }

    /// Every capacity refusal tells the client when to come back: the
    /// in-flight gates on chat, completions and responses, and the image
    /// gate, all answer 503 with `Retry-After: 1`.
    #[tokio::test]
    async fn capacity_gate_503_carries_retry_after() {
        let app = |media: bool| async move {
            let runner = Runner::new(Box::new(MockBuilder::new()));
            runner
                .start(
                    PeerLayout::single_stage(),
                    ShardSpec::single_stage("mock-model", "CPU"),
                )
                .await
                .unwrap();
            let cfg = Config {
                media: media.then(|| MediaConfig::ov_genai(None)),
                max_concurrent_requests: 0,
                ..Config::default()
            };
            make_router_with_config(Arc::new(runner), "mock-model", cfg)
        };
        let text = serde_json::json!({"model": "mock-model",
            "messages": [{"role": "user", "content": "hi"}]});
        let image = serde_json::json!({"model": "mock-model",
            "messages": [image_msg("x", "data:image/png;base64,aGVsbG8=")]});
        let cases = [
            (false, "/v1/chat/completions", text.clone()),
            (
                false,
                "/v1/completions",
                serde_json::json!({"model": "mock-model", "prompt": "hi"}),
            ),
            (
                false,
                "/v1/responses",
                serde_json::json!({"model": "mock-model", "input": "hi"}),
            ),
            (true, "/v1/chat/completions", image),
            (true, "/v1/chat/completions", text),
        ];
        for (media, uri, payload) in cases {
            let resp = app(media)
                .await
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
            assert_eq!(
                resp.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "{uri} media={media}"
            );
            assert_eq!(
                resp.headers()[header::RETRY_AFTER],
                "1",
                "{uri} media={media}"
            );
        }
    }

    /// A capacity 503 says nothing about the pipeline, so it must not mark
    /// the server unready: a streamed request's 200 goes out when its stream
    /// starts, so a busy node would never see the 2xx that heals the flag,
    /// and a load balancer gating on `/health` would drain it for good.
    #[tokio::test]
    async fn capacity_503s_keep_the_server_ready() {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            max_concurrent_requests: 0,
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let cases = [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/completions",
                serde_json::json!({"model": "mock-model", "prompt": "hi"}),
            ),
            (
                "/v1/responses",
                serde_json::json!({"model": "mock-model", "input": "hi"}),
            ),
        ];
        for (uri, payload) in cases {
            let resp = app
                .clone()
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
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}");
            let health = app
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/health")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(health.status(), StatusCode::OK, "{uri}");
        }
    }

    /// Emits a token per step, except that while `stuck` is set its `step`
    /// blocks, as one waiting on a peer that stopped answering does.
    struct StuckEngine {
        stuck: Arc<std::sync::atomic::AtomicBool>,
        pending: Option<(cascadia_types::TaskId, usize)>,
        /// Once unstuck, fail the task for the server's fault (a peer's
        /// token wait timing out) instead of answering.
        fail_after: Arc<std::sync::atomic::AtomicBool>,
        /// The id of the last task submitted, as `/v1/cancel` needs it.
        seen: Arc<std::sync::Mutex<Option<cascadia_types::TaskId>>>,
    }

    impl cascadia_engine::Engine for StuckEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> cascadia_engine::EngineResult<()> {
            *self.seen.lock().unwrap() = Some(task.task_id.clone());
            self.pending = Some((task.task_id, 0));
            Ok(())
        }
        fn step(&mut self) -> cascadia_engine::EngineResult<Vec<(cascadia_types::TaskId, Chunk)>> {
            while self.stuck.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let Some((id, i)) = self.pending.take() else {
                return Ok(Vec::new());
            };
            if self.fail_after.load(Ordering::SeqCst) {
                return Err(cascadia_engine::EngineError::Backend(
                    "timed out after 60s waiting for the downstream token".into(),
                )
                .for_task(id));
            }
            if i < 3 {
                self.pending = Some((id.clone(), i + 1));
                return Ok(vec![(id.clone(), Chunk::token(&id, i as i64, "tok "))]);
            }
            Ok(vec![(
                id.clone(),
                Chunk::final_marker(&id, "").with_finish_reason(cascadia_types::FinishReason::Stop),
            )])
        }
    }

    struct StuckBuilder(Option<StuckEngine>);

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for StuckBuilder {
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

    /// The first stage of a two-stage pipeline (the test builders ignore the
    /// peer): the stall rule applies only to a pipeline with peers.
    fn first_of_two() -> PeerLayout {
        PeerLayout::first_of(cascadia_types::PeerEndpoint::new("127.0.0.1", 9))
    }

    /// A one-slot router over a [`StuckEngine`] whose stall bound is short
    /// enough to pass in a test, as the first stage of a pipeline. Returns
    /// the `stuck` switch (initially off).
    async fn stall_app() -> (Router, Arc<std::sync::atomic::AtomicBool>) {
        stall_app_on(first_of_two()).await
    }

    /// [`stall_app`] on `layout`.
    async fn stall_app_on(layout: PeerLayout) -> (Router, Arc<std::sync::atomic::AtomicBool>) {
        stall_app_with(layout, Some(STALL_TEST_BOUND * IN_CALL_FACTOR)).await
    }

    /// [`stall_app_on`] with `in_call_bound` as given (`None`: the default,
    /// which follows the transport's prefill wait).
    async fn stall_app_with(
        layout: PeerLayout,
        in_call_bound: Option<std::time::Duration>,
    ) -> (Router, Arc<std::sync::atomic::AtomicBool>) {
        stall_app_heard(layout, in_call_bound, || None).await
    }

    /// [`stall_app_with`] whose engine hears from the next stage when `link`
    /// says (the default hears nothing, so the transport's process-global
    /// stamp, moved by other tests' reads, can't reach these tests).
    async fn stall_app_heard(
        layout: PeerLayout,
        in_call_bound: Option<std::time::Duration>,
        link: fn() -> Option<std::time::Instant>,
    ) -> (Router, Arc<std::sync::atomic::AtomicBool>) {
        let stuck = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Runner::new(Box::new(StuckBuilder(Some(StuckEngine {
            stuck: stuck.clone(),
            pending: None,
            fail_after: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            seen: Arc::default(),
        }))))
        .with_link_progress(link);
        runner
            .start(layout, ShardSpec::single_stage("mock-model", "CPU"))
            .await
            .unwrap();
        let cfg = Config {
            max_concurrent_requests: 1,
            stall_after: STALL_TEST_BOUND,
            in_call_bound,
            ..Config::default()
        };
        (
            make_router_with_config(Arc::new(runner), "mock-model", cfg),
            stuck,
        )
    }

    const STALL_TEST_BOUND: std::time::Duration = std::time::Duration::from_millis(50);

    fn stall_chat(stream: bool) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::json!({"model": "mock-model", "max_tokens": 8, "stream": stream,
                    "messages": [{"role": "user", "content": "hi"}]})
                .to_string(),
            ))
            .unwrap()
    }

    async fn stall_health(app: &Router) -> StatusCode {
        app.clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap()
            .status()
    }

    /// A client that opens a stream and never reads it holds the only slot
    /// for as long as it likes, but the engine only steps while a stream is
    /// read, so it is idle, not stalled: capacity 503s past the stall bound
    /// leave the server ready. With nothing in flight they never flip it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn unread_streams_do_not_look_stalled() {
        let (app, _stuck) = stall_app().await;
        let resp = app.clone().oneshot(stall_chat(false)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "nothing in flight");
        let held = app.clone().oneshot(stall_chat(true)).await.unwrap();
        assert_eq!(held.status(), StatusCode::OK);
        tokio::time::sleep(STALL_TEST_BOUND * 4).await;
        let resp = app.clone().oneshot(stall_chat(false)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(stall_health(&app).await, StatusCode::OK, "unread stream");
        drop(held);

        let empty = make_router_with_config(
            Arc::new({
                let r = Runner::new(Box::new(MockBuilder::new()));
                r.start(
                    PeerLayout::single_stage(),
                    ShardSpec::single_stage("mock-model", "CPU"),
                )
                .await
                .unwrap();
                r
            }),
            "mock-model",
            Config {
                max_concurrent_requests: 0,
                stall_after: std::time::Duration::ZERO,
                ..Config::default()
            },
        );
        let resp = empty.clone().oneshot(stall_chat(false)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            stall_health(&empty).await,
            StatusCode::OK,
            "nothing in flight"
        );
    }

    /// An engine stuck inside a step past [`IN_CALL_FACTOR`] × the stall
    /// bound (longer than any healthy cross-stage wait), holding the only
    /// slot: the next capacity 503 marks the server unready. Once the engine
    /// produces again `/health` is ready with no new request; and a stall
    /// mark is also healed by the next 2xx.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stuck_engine_marks_the_server_unready_until_it_moves() {
        let (app, stuck) = stall_app().await;
        let read_tokens = || {
            let app = app.clone();
            tokio::spawn(async move {
                let resp = app.oneshot(stall_chat(true)).await.unwrap();
                to_bytes(resp.into_body(), 1 << 20).await.unwrap()
            })
        };
        // The reader's stream drives a step that blocks.
        stuck.store(true, Ordering::SeqCst);
        let reader = read_tokens();
        tokio::time::sleep(STALL_TEST_BOUND * (IN_CALL_FACTOR + 2)).await;
        let resp = app.clone().oneshot(stall_chat(false)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            stall_health(&app).await,
            StatusCode::SERVICE_UNAVAILABLE,
            "stuck in a step past the bound"
        );
        // The engine moves again: ready, though no completion has returned.
        stuck.store(false, Ordering::SeqCst);
        let body = reader.await.unwrap();
        assert!(String::from_utf8_lossy(&body).contains("tok"));
        assert_eq!(stall_health(&app).await, StatusCode::OK, "engine moved");

        // Stuck again; this time a 2xx heals the mark.
        stuck.store(true, Ordering::SeqCst);
        let reader = read_tokens();
        tokio::time::sleep(STALL_TEST_BOUND * (IN_CALL_FACTOR + 2)).await;
        let resp = app.clone().oneshot(stall_chat(false)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(stall_health(&app).await, StatusCode::SERVICE_UNAVAILABLE);
        stuck.store(false, Ordering::SeqCst);
        reader.await.unwrap();
        let resp = app.clone().oneshot(stall_chat(false)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(stall_health(&app).await, StatusCode::OK, "healed by a 2xx");
    }

    /// A stage in one engine call past the in-call bound that keeps hearing
    /// from the next stage (a long chunked prefill: one reply per chunk) is
    /// busy: a capacity 503 leaves `/health` ready. Once the next stage goes
    /// quiet for the bound, the next capacity 503 marks it unready.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stage_that_keeps_hearing_from_the_next_stage_is_busy_until_it_goes_quiet() {
        static HEARD: parking_lot::Mutex<Option<std::time::Instant>> =
            parking_lot::Mutex::new(None);
        let (app, stuck) = stall_app_heard(
            first_of_two(),
            Some(STALL_TEST_BOUND * IN_CALL_FACTOR),
            || *HEARD.lock(),
        )
        .await;
        stuck.store(true, Ordering::SeqCst);
        let reader = {
            let app = app.clone();
            tokio::spawn(async move {
                let resp = app.oneshot(stall_chat(true)).await.unwrap();
                to_bytes(resp.into_body(), 1 << 20).await.unwrap()
            })
        };
        // The next stage replies every bound, for twice the in-call bound.
        let replying = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let replies = {
            let replying = replying.clone();
            tokio::spawn(async move {
                while replying.load(Ordering::SeqCst) {
                    *HEARD.lock() = Some(std::time::Instant::now());
                    tokio::time::sleep(STALL_TEST_BOUND).await;
                }
            })
        };
        tokio::time::sleep(STALL_TEST_BOUND * (2 * IN_CALL_FACTOR)).await;
        let hearing = app.clone().oneshot(stall_chat(false)).await.unwrap();
        let hearing_health = stall_health(&app).await;

        // The next stage goes quiet past the bound.
        replying.store(false, Ordering::SeqCst);
        replies.await.unwrap();
        tokio::time::sleep(STALL_TEST_BOUND * (IN_CALL_FACTOR + 2)).await;
        let quiet = app.clone().oneshot(stall_chat(false)).await.unwrap();
        let quiet_health = stall_health(&app).await;
        // Unstick before asserting, so a failure can't leave the engine
        // blocked and the test hung.
        stuck.store(false, Ordering::SeqCst);
        let body = reader.await.unwrap();
        assert_eq!(hearing.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(hearing_health, StatusCode::OK, "still hearing");
        assert_eq!(quiet.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            quiet_health,
            StatusCode::SERVICE_UNAVAILABLE,
            "quiet past the bound"
        );
        assert!(String::from_utf8_lossy(&body).contains("tok"));
    }

    /// A stage of a pipeline inside one long call (a first stage's prefill
    /// can take minutes, and the transport waits up to ten receive timeouts
    /// for its reply) is busy, not stalled: a capacity 503 past the stall
    /// bound, but well inside that wait, leaves `/health` ready.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pipeline_stage_in_one_long_call_is_busy_not_stalled() {
        let (app, stuck) = stall_app().await;
        stuck.store(true, Ordering::SeqCst);
        let reader = {
            let app = app.clone();
            tokio::spawn(async move {
                let resp = app.oneshot(stall_chat(true)).await.unwrap();
                to_bytes(resp.into_body(), 1 << 20).await.unwrap()
            })
        };
        tokio::time::sleep(STALL_TEST_BOUND * 4).await;
        let resp = app.clone().oneshot(stall_chat(false)).await.unwrap();
        let health = stall_health(&app).await;
        stuck.store(false, Ordering::SeqCst);
        let body = reader.await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(health, StatusCode::OK, "a long call is not a stall");
        assert!(String::from_utf8_lossy(&body).contains("tok"));
    }

    /// With the default in-call bound, one call on a pipeline stage counts as
    /// stuck only past the transport's own wait for a prefill's reply, not
    /// past IN_CALL_FACTOR × a short stall bound: a call 12 bounds in, every
    /// slot full, is busy. The wait is pinned through the transport's override,
    /// which takes precedence over `CASCADIA_ACTIVATION_TIMEOUT_SECS`, so the
    /// test doesn't depend on the environment. 600 s is the value the default
    /// timeout gives, so other tests in this process see no change.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn by_default_a_call_inside_the_transports_prefill_wait_is_busy() {
        cascadia_transport::set_prefill_reply_timeout_secs(600);
        assert_eq!(
            cascadia_runner::prefill_reply_wait(),
            std::time::Duration::from_secs(600)
        );
        let (app, stuck) = stall_app_with(first_of_two(), None).await;
        stuck.store(true, Ordering::SeqCst);
        let reader = {
            let app = app.clone();
            tokio::spawn(async move {
                let resp = app.oneshot(stall_chat(true)).await.unwrap();
                to_bytes(resp.into_body(), 1 << 20).await.unwrap()
            })
        };
        tokio::time::sleep(STALL_TEST_BOUND * (IN_CALL_FACTOR + 2)).await;
        let resp = app.clone().oneshot(stall_chat(false)).await.unwrap();
        let health = stall_health(&app).await;
        stuck.store(false, Ordering::SeqCst);
        let body = reader.await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(health, StatusCode::OK, "inside the transport's wait");
        assert!(String::from_utf8_lossy(&body).contains("tok"));
    }

    /// A single-stage server has no peer that could hold an engine call:
    /// one call that runs past the bound is the engine's own work (a whole
    /// answer in one call, as stateful `ov-genai` and single-stage
    /// `sparse-moe` run it, or a long prefill), so a capacity 503 meanwhile
    /// leaves the server ready, and the answer still arrives.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_single_stage_engine_in_one_long_call_is_busy_not_stalled() {
        let (app, stuck) = stall_app_on(PeerLayout::single_stage()).await;
        stuck.store(true, Ordering::SeqCst);
        let reader = {
            let app = app.clone();
            tokio::spawn(async move {
                let resp = app.oneshot(stall_chat(true)).await.unwrap();
                to_bytes(resp.into_body(), 1 << 20).await.unwrap()
            })
        };
        tokio::time::sleep(STALL_TEST_BOUND * 4).await;
        let resp = app.clone().oneshot(stall_chat(false)).await.unwrap();
        let health = stall_health(&app).await;
        stuck.store(false, Ordering::SeqCst);
        let body = reader.await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(health, StatusCode::OK, "busy, not stalled");
        assert!(String::from_utf8_lossy(&body).contains("tok"));
        assert_eq!(stall_health(&app).await, StatusCode::OK);
    }

    /// A client that gives up while the engine is inside its step (here
    /// before a peer's token wait times out) does not hide the failure: the
    /// step runs inside the stream's own poll, so the failed step's error
    /// chunk still reaches the readiness note before the stream is dropped,
    /// and `/health` is unready. (Moving engine polling to a separate task
    /// would change that; see the readiness note's call sites.)
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_client_that_gives_up_mid_step_does_not_hide_the_failure() {
        let stuck = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fail_after = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Runner::new(Box::new(StuckBuilder(Some(StuckEngine {
            stuck: stuck.clone(),
            pending: None,
            fail_after: fail_after.clone(),
            seen: Arc::default(),
        }))));
        runner
            .start(first_of_two(), ShardSpec::single_stage("mock-model", "CPU"))
            .await
            .unwrap();
        let app = make_router_with_config(Arc::new(runner), "mock-model", Config::default());
        stuck.store(true, Ordering::SeqCst);
        fail_after.store(true, Ordering::SeqCst);
        let reader = {
            let app = app.clone();
            tokio::spawn(async move {
                let resp = app.oneshot(stall_chat(true)).await.unwrap();
                to_bytes(resp.into_body(), 1 << 20).await
            })
        };
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        // The client gives up while the step is blocked on its peer.
        reader.abort();
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        // The peer wait then times out and fails the step.
        stuck.store(false, Ordering::SeqCst);
        let _ = reader.await;
        assert_eq!(
            stall_health(&app).await,
            StatusCode::SERVICE_UNAVAILABLE,
            "the failed step must reach readiness"
        );
    }

    /// `/v1/cancel/<id>` on a running non-streamed chat: the runner
    /// tombstones the task, its chunk stream ends with no final chunk, and
    /// the waiting request answers the 400 `request_cancelled`, not a 200
    /// with the text so far. Readiness is untouched.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn cancel_by_id_ends_a_running_non_streamed_chat_with_a_400() {
        let stuck = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen: Arc<std::sync::Mutex<Option<cascadia_types::TaskId>>> = Arc::default();
        let runner = Runner::new(Box::new(StuckBuilder(Some(StuckEngine {
            stuck: stuck.clone(),
            pending: None,
            fail_after: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            seen: seen.clone(),
        }))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let app = make_router_with_config(Arc::new(runner), "mock-model", Config::default());
        stuck.store(true, Ordering::SeqCst);
        let waiting = {
            let app = app.clone();
            tokio::spawn(async move { app.oneshot(stall_chat(false)).await.unwrap() })
        };
        let id = loop {
            if let Some(id) = seen.lock().unwrap().clone() {
                break id;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        };
        let cancelled = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/v1/cancel/{id}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(cancelled.status(), StatusCode::OK);
        stuck.store(false, Ordering::SeqCst);
        let resp = waiting.await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(body["error"]["code"], "request_cancelled", "{body}");
        assert_eq!(stall_health(&app).await, StatusCode::OK);
    }

    /// How a [`PhaseEngine`] answers a step.
    const PHASE_TOKENS: u8 = 0;
    /// Every step fails for a task nobody reads, as the steps of a pipeline
    /// whose peer went silent mid-decode do when each token wait times out.
    const PHASE_ERRORS: u8 = 1;
    /// Every step returns only a progress marker.
    const PHASE_PROGRESS: u8 = 2;
    /// Every step refuses a task nobody reads for its own fault (a typed
    /// `PromptTooLong`), as an engine refusing a stream of over-window
    /// requests does.
    const PHASE_REFUSALS: u8 = 3;
    /// Every step ends a task nobody reads with an over-window error chunk.
    const PHASE_REFUSAL_CHUNKS: u8 = 4;
    /// Every step ends a task nobody reads with OpenVINO GenAI's NPU prompt
    /// cap, raised mid-generation.
    const PHASE_NPU_CAP_CHUNKS: u8 = 5;
    /// Every step ends a task nobody reads with a server-fault error chunk.
    const PHASE_SERVER_CHUNKS: u8 = 6;
    /// The next step fails the stream's own task for the server's fault.
    const PHASE_FAIL_OWN: u8 = 7;

    /// Emits three tokens and a final for its task, except that in the
    /// error or progress phase every step (a few ms long) returns no real
    /// output.
    struct PhaseEngine {
        phase: Arc<std::sync::atomic::AtomicU8>,
        pending: Option<(cascadia_types::TaskId, usize)>,
        failures: u64,
    }

    impl cascadia_engine::Engine for PhaseEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> cascadia_engine::EngineResult<()> {
            self.pending = Some((task.task_id, 0));
            Ok(())
        }
        fn step(&mut self) -> cascadia_engine::EngineResult<Vec<(cascadia_types::TaskId, Chunk)>> {
            let Some((id, i)) = self.pending.take() else {
                return Ok(Vec::new());
            };
            match self.phase.load(Ordering::SeqCst) {
                PHASE_ERRORS => {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    self.pending = Some((id, i));
                    self.failures += 1;
                    // A distinct task each time, so the stream being read
                    // keeps stepping rather than closing on a repeat.
                    return Err(
                        cascadia_engine::EngineError::Backend("peer timed out".into()).for_task(
                            cascadia_types::TaskId::from(format!("gone-{}", self.failures)),
                        ),
                    );
                }
                PHASE_PROGRESS => {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    self.pending = Some((id.clone(), i));
                    return Ok(vec![(id.clone(), Chunk::progress(id))]);
                }
                PHASE_FAIL_OWN => {
                    return Err(
                        cascadia_engine::EngineError::Backend("peer timeout".into()).for_task(id)
                    );
                }
                PHASE_REFUSALS => {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    self.pending = Some((id, i));
                    self.failures += 1;
                    return Err(cascadia_engine::EngineError::PromptTooLong(
                        "prompt is 9000 tokens; the model's window is 4096".into(),
                    )
                    .for_task(cascadia_types::TaskId::from(format!(
                        "gone-{}",
                        self.failures
                    ))));
                }
                PHASE_REFUSAL_CHUNKS | PHASE_NPU_CAP_CHUNKS | PHASE_SERVER_CHUNKS => {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    let phase = self.phase.load(Ordering::SeqCst);
                    self.pending = Some((id, i));
                    self.failures += 1;
                    let gone = cascadia_types::TaskId::from(format!("gone-{}", self.failures));
                    let reason = match phase {
                        PHASE_REFUSAL_CHUNKS => {
                            "prompt too long: prompt is 9000 tokens; the model's window is 4096"
                        }
                        PHASE_NPU_CAP_CHUNKS => {
                            "backend error: Stateful LLM pipeline on NPU may only process \
                             prompts or generated texts up to 1024 tokens. 6393 is passed."
                        }
                        _ => "backend error: peer timeout",
                    };
                    return Ok(vec![(gone.clone(), Chunk::error(gone, reason))]);
                }
                _ => {}
            }
            if i < 3 {
                self.pending = Some((id.clone(), i + 1));
                return Ok(vec![(id.clone(), Chunk::token(&id, i as i64, "tok "))]);
            }
            Ok(vec![(
                id.clone(),
                Chunk::final_marker(&id, "").with_finish_reason(cascadia_types::FinishReason::Stop),
            )])
        }
    }

    struct PhaseBuilder(Option<PhaseEngine>);

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for PhaseBuilder {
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

    /// A one-slot router over a [`PhaseEngine`] in `phase`, with the short
    /// test stall bound.
    async fn phase_app(phase: u8) -> (Router, Arc<std::sync::atomic::AtomicU8>) {
        let phase = Arc::new(std::sync::atomic::AtomicU8::new(phase));
        let runner = Runner::new(Box::new(PhaseBuilder(Some(PhaseEngine {
            phase: phase.clone(),
            pending: None,
            failures: 0,
        }))));
        runner
            .start(first_of_two(), ShardSpec::single_stage("mock-model", "CPU"))
            .await
            .unwrap();
        let cfg = Config {
            max_concurrent_requests: 1,
            stall_after: STALL_TEST_BOUND,
            in_call_bound: Some(STALL_TEST_BOUND * IN_CALL_FACTOR),
            ..Config::default()
        };
        (
            make_router_with_config(Arc::new(runner), "mock-model", cfg),
            phase,
        )
    }

    /// The engine keeps stepping in `phase` past the stall bound while a
    /// stream is read; returns the capacity 503's status and `/health` then
    /// (after which real output resumes and the reader's body is returned).
    async fn step_in_phase_past_the_bound(phase: u8) -> (Router, StatusCode, StatusCode, Bytes) {
        let (app, phase_switch) = phase_app(phase).await;
        let reader = {
            let app = app.clone();
            tokio::spawn(async move {
                let resp = app.oneshot(stall_chat(true)).await.unwrap();
                to_bytes(resp.into_body(), 1 << 20).await.unwrap()
            })
        };
        tokio::time::sleep(STALL_TEST_BOUND * 4).await;
        let refused = app
            .clone()
            .oneshot(stall_chat(false))
            .await
            .unwrap()
            .status();
        let health = stall_health(&app).await;
        // Let the reader finish before asserting: a stream left stepping
        // pins a worker, and a failed assertion would hang, not fail.
        phase_switch.store(PHASE_TOKENS, Ordering::SeqCst);
        let body = reader.await.unwrap();
        (app, refused, health, body)
    }

    /// The engine keeps stepping, each step short, but none produces real
    /// output: past the bound a capacity 503 marks the server unready, and
    /// once real output resumes `/health` is ready with no new request.
    async fn stepping_without_output_marks_unready(phase: u8) {
        let (app, refused, health, body) = step_in_phase_past_the_bound(phase).await;
        assert_eq!(refused, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            health,
            StatusCode::SERVICE_UNAVAILABLE,
            "stepping without output past the bound"
        );
        assert!(String::from_utf8_lossy(&body).contains("tok"));
        assert_eq!(stall_health(&app).await, StatusCode::OK, "output resumed");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pipeline_whose_steps_fail_without_output_marks_unready() {
        stepping_without_output_marks_unready(PHASE_ERRORS).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_progress_only_engine_counts_as_no_output() {
        stepping_without_output_marks_unready(PHASE_PROGRESS).await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_pipeline_whose_steps_end_in_server_error_chunks_marks_unready() {
        stepping_without_output_marks_unready(PHASE_SERVER_CHUNKS).await;
    }

    /// An engine refusing every request for the client's own fault is
    /// answering, not stalled: a capacity 503 past the bound leaves the
    /// server ready, whether the refusal is a step's typed error or an
    /// error chunk (an over-window text, or GenAI's NPU prompt cap).
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_engine_refusing_client_faults_is_not_stalled() {
        for phase in [PHASE_REFUSALS, PHASE_REFUSAL_CHUNKS, PHASE_NPU_CAP_CHUNKS] {
            let (_app, refused, health, _body) = step_in_phase_past_the_bound(phase).await;
            assert_eq!(refused, StatusCode::SERVICE_UNAVAILABLE, "phase {phase}");
            assert_eq!(
                health,
                StatusCode::OK,
                "phase {phase}: refusals are answers"
            );
        }
    }

    fn activity(
        busy_since_ms: Option<u64>,
        last_step_end_ms: u64,
        stepping_since_ms: u64,
        last_output_ms: u64,
    ) -> cascadia_runner::EngineActivity {
        cascadia_runner::EngineActivity {
            busy_since_ms,
            last_step_end_ms,
            stepping_since_ms,
            last_output_ms,
            pipelined: true,
            last_link_progress_ms: 0,
        }
    }

    /// A stage that is in one engine call and keeps hearing from the next
    /// stage is slow, not stuck: the in-call bound counts from the later of
    /// the call's start and the last bytes on a link (bound 1000 ms, in-call
    /// 10 000 ms).
    #[test]
    fn link_progress_inside_a_call_keeps_it_from_counting_as_stuck() {
        let b = 1000;
        let heard = |a: cascadia_runner::EngineActivity, at| cascadia_runner::EngineActivity {
            last_link_progress_ms: at,
            ..a
        };
        let call = activity(Some(500), 400, 100, 400);
        let now = 500 + 30 * b;
        // 30 s into the call, the next stage's last reply 5 s ago: busy.
        assert_eq!(
            stall_evidence(&heard(call, now - 5 * b), now, b, 10 * b),
            None
        );
        // Its last reply 10 s + 1 ms ago: stuck, measured from that reply.
        assert_eq!(
            stall_evidence(&heard(call, now - 10 * b - 1), now, b, 10 * b),
            Some(now - 10 * b - 1)
        );
        // Bytes from before the call began don't extend it: the call's start
        // is the evidence.
        assert_eq!(
            stall_evidence(&heard(call, 300), 500 + 10 * b + 1, b, 10 * b),
            Some(500)
        );
        // A single-stage server never counts, whatever its links say.
        let single = cascadia_runner::EngineActivity {
            pipelined: false,
            ..heard(call, 0)
        };
        assert_eq!(stall_evidence(&single, now, b, 10 * b), None);
    }

    /// One call on a stage counts as stuck only past the longer of
    /// IN_CALL_FACTOR × the stall bound and the transport's own wait for a
    /// prefill's reply, which grows with `CASCADIA_ACTIVATION_TIMEOUT_SECS`
    /// (ten 120 s receive timeouts on a rig set to 120 s).
    #[test]
    fn the_in_call_bound_follows_the_transports_prefill_wait() {
        let stall = std::time::Duration::from_secs(60);
        let at = |secs| std::time::Duration::from_secs(secs);
        // The default receive timeout (60 s): ten of them, the same 600 s.
        assert_eq!(in_call_bound_ms(stall, at(600)), 600_000);
        // A rig at 120 s waits up to 1200 s for a prefill's reply.
        assert_eq!(in_call_bound_ms(stall, at(1200)), 1_200_000);
        // A caller's shorter first-token budget never lowers it below
        // IN_CALL_FACTOR × the stall bound.
        assert_eq!(in_call_bound_ms(stall, at(120)), 600_000);
        // A call 11 minutes in, on a stage whose transport waits 20: busy.
        let b = 60_000;
        let call = activity(Some(1000), 900, 100, 900);
        assert_eq!(
            stall_evidence(&call, 1000 + 11 * b, b, in_call_bound_ms(stall, at(1200))),
            None
        );
        // ...and past the transport's wait: stuck since the call began.
        assert_eq!(
            stall_evidence(
                &call,
                1000 + 20 * b + 1,
                b,
                in_call_bound_ms(stall, at(1200))
            ),
            Some(1000)
        );
    }

    /// The rule itself, on a fixed clock (bound 1000 ms).
    #[test]
    fn stall_evidence_follows_the_rule() {
        let b = 1000;
        // One call busy past the bound but not past the longest healthy
        // cross-stage wait (a prefill's reply, IN_CALL_FACTOR × the bound):
        // the stage is computing or waiting on a peer that may still answer.
        assert_eq!(
            stall_evidence(&activity(Some(500), 400, 100, 400), 2000, b, 10 * b),
            None
        );
        // ...and a long call that follows a run of output-less steps is not
        // counted as part of that quiet stretch either.
        assert_eq!(
            stall_evidence(&activity(Some(1000), 900, 100, 100), 2500, b, 10 * b),
            None
        );
        // One call busy past IN_CALL_FACTOR × the bound: evidence is its start.
        assert_eq!(
            stall_evidence(
                &activity(Some(500), 400, 100, 400),
                500 + 10 * b + 1,
                b,
                10 * b
            ),
            Some(500)
        );
        // Busy, but not for long, with output just now: not stalled.
        assert_eq!(
            stall_evidence(&activity(Some(1900), 1890, 100, 1890), 2000, b, 10 * b),
            None
        );
        // Stepping (a step just ended), no output past the bound: evidence
        // is the last output.
        assert_eq!(
            stall_evidence(&activity(None, 1999, 100, 600), 2000, b, 10 * b),
            Some(600)
        );
        // Inside a short call after a run of output-less steps: stalled too.
        assert_eq!(
            stall_evidence(&activity(Some(1990), 1990, 100, 600), 2000, b, 10 * b),
            Some(600)
        );
        // Not stepping (the last call ended long ago, nobody reads): never.
        assert_eq!(
            stall_evidence(&activity(None, 600, 100, 600), 9000, b, 10 * b),
            None
        );
        // Never stepped at all.
        assert_eq!(
            stall_evidence(&activity(None, 0, 0, 0), 9000, b, 10 * b),
            None
        );
        // A single-stage server: neither a call past the bound nor steps
        // without output count, as no peer can hold the engine.
        let single = |a: cascadia_runner::EngineActivity| cascadia_runner::EngineActivity {
            pipelined: false,
            ..a
        };
        assert_eq!(
            stall_evidence(&single(activity(Some(500), 400, 100, 400)), 2000, b, 10 * b),
            None
        );
        assert_eq!(
            stall_evidence(&single(activity(None, 1999, 100, 600)), 2000, b, 10 * b),
            None
        );
        // Idle for long, then a fresh run of steps that has not yet gone a
        // bound without output: the idle time does not count.
        assert_eq!(
            stall_evidence(&activity(None, 9990, 9500, 600), 10_000, b, 10 * b),
            None
        );
        // ...but a fresh run that does go past the bound counts from its start.
        assert_eq!(
            stall_evidence(&activity(None, 10_990, 9500, 600), 11_000, b, 10 * b),
            Some(9500)
        );
    }

    /// A fresh, ready pair of readiness words for the transition tests.
    fn readiness_words() -> (
        std::sync::atomic::AtomicBool,
        std::sync::Mutex<ReadinessState>,
    ) {
        (
            std::sync::atomic::AtomicBool::new(true),
            std::sync::Mutex::new(ReadinessState::Ready),
        )
    }

    /// The cause behind `h`, read under its lock, after checking that the
    /// published `ready` agrees with it.
    fn cause_of(h: &Health) -> ReadinessState {
        let cause = *h.cause.lock().unwrap();
        assert_eq!(
            h.ready.load(Ordering::SeqCst),
            cause == ReadinessState::Ready,
            "`ready` disagrees with {cause:?}"
        );
        cause
    }

    /// `/health`'s heal at time 0 with a bound of 1000 ms: a pipeline 5xx
    /// noted at time 0 is never past the bound here, so only a stall can
    /// clear.
    fn heal_within_bound(h: &Health, observe: impl FnOnce() -> (u64, u64)) {
        heal_unready(h, 0, 1000, observe);
    }

    /// A pipeline 5xx heals through `/health` once nothing is in flight and
    /// more than the bound has passed since the last failure: a node behind
    /// a load balancer that gates on `/health` is not drained for good by
    /// one blip. Not with a request in flight (it reports the pipeline
    /// itself), not at the bound, and a newer failure restarts the wait.
    #[test]
    fn a_pipeline_mark_heals_with_no_traffic_after_the_bound() {
        let (ready, cause) = readiness_words();
        let h = Health {
            ready: &ready,
            cause: &cause,
        };
        let bound = 1000;
        note_failure(&h, 5000);
        heal_unready(&h, 9000, bound, || (0, 1));
        assert_eq!(
            cause_of(&h),
            ReadinessState::Pipeline { since_ms: 5000 },
            "a request in flight"
        );
        heal_unready(&h, 6000, bound, || (0, 0));
        assert_eq!(
            cause_of(&h),
            ReadinessState::Pipeline { since_ms: 5000 },
            "exactly the bound"
        );
        note_failure(&h, 5800);
        heal_unready(&h, 6001, bound, || (0, 0));
        assert_eq!(
            cause_of(&h),
            ReadinessState::Pipeline { since_ms: 5800 },
            "a newer failure restarts the wait"
        );
        heal_unready(&h, 6801, bound, || (0, 0));
        assert_eq!(cause_of(&h), ReadinessState::Ready, "idle past the bound");
        // A stall noted over a pipeline mark keeps the mark and its time.
        note_failure(&h, 7000);
        note_stall(&h, 7500);
        assert_eq!(cause_of(&h), ReadinessState::Pipeline { since_ms: 7000 });
    }

    /// One readiness change, as the middleware and `/health` make them.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Change {
        Failure,
        Stall,
        Success,
        /// `/health` with output long after any stall and nothing in flight:
        /// it clears any stall.
        Heal,
    }

    fn apply(h: &Health, change: Change) {
        match change {
            Change::Failure => note_failure(h, 0),
            Change::Stall => note_stall(h, 1000),
            Change::Success => note_success(h),
            Change::Heal => heal_within_bound(h, || (u64::MAX, 0)),
        }
    }

    /// Every ordering of `changes` (repeats included).
    fn orderings(changes: &[Change]) -> Vec<Vec<Change>> {
        if changes.is_empty() {
            return vec![Vec::new()];
        }
        let mut all = Vec::new();
        for i in 0..changes.len() {
            let mut rest = changes.to_vec();
            let first = rest.remove(i);
            for mut tail in orderings(&rest) {
                tail.insert(0, first);
                all.push(tail);
            }
        }
        all
    }

    /// The mark is stamped with the evidence, not "now", so output in the
    /// very millisecond the mark was made still clears it.
    #[test]
    fn output_in_the_marking_millisecond_clears_the_mark() {
        let (ready, cause) = readiness_words();
        let h = Health {
            ready: &ready,
            cause: &cause,
        };
        let now = 5000;
        let evidence =
            stall_evidence(&activity(None, now - 1, 100, 1000), now, 1000, 10_000).unwrap();
        note_stall(&h, evidence);
        assert_eq!(cause_of(&h), ReadinessState::Stall { evidence_ms: 1000 });
        heal_within_bound(&h, || (now, 1));
        assert_eq!(
            cause_of(&h),
            ReadinessState::Ready,
            "output at {now} must clear the mark"
        );
    }

    /// Two capacity 503s that measured the stall at different times can note
    /// it out of order; the mark keeps the newer evidence, so output that
    /// predates it doesn't clear the mark.
    #[test]
    fn an_older_stall_reading_never_lowers_the_mark() {
        let (ready, cause) = readiness_words();
        let h = Health {
            ready: &ready,
            cause: &cause,
        };
        note_stall(&h, 2000);
        note_stall(&h, 1000);
        assert_eq!(cause_of(&h), ReadinessState::Stall { evidence_ms: 2000 });
        heal_within_bound(&h, || (1500, 1));
        assert_eq!(
            cause_of(&h),
            ReadinessState::Stall { evidence_ms: 2000 },
            "output at 1500 predates the newer stall evidence at 2000"
        );
        heal_within_bound(&h, || (2001, 1));
        assert_eq!(cause_of(&h), ReadinessState::Ready);
    }

    /// Pipeline 5xxs and stall marks in every order: after the first 5xx,
    /// `/health` is 503 at every step, however often it tries to heal within
    /// the bound, until a success.
    #[test]
    fn a_stall_never_turns_a_5xx_into_one_health_heals() {
        use Change::{Failure, Heal, Stall, Success};
        for changes in [
            &[Failure, Stall][..],
            &[Failure, Stall, Stall],
            &[Failure, Failure, Stall],
            &[Failure, Stall, Heal],
            &[Failure, Stall, Stall, Heal],
        ] {
            for order in orderings(changes) {
                let (ready, cause) = readiness_words();
                let h = Health {
                    ready: &ready,
                    cause: &cause,
                };
                let mut failed = false;
                for &change in &order {
                    apply(&h, change);
                    failed |= change == Failure;
                    heal_within_bound(&h, || (u64::MAX, 0));
                    if failed {
                        assert_eq!(
                            cause_of(&h),
                            ReadinessState::Pipeline { since_ms: 0 },
                            "{order:?}"
                        );
                    }
                }
                apply(&h, Success);
                assert_eq!(cause_of(&h), ReadinessState::Ready, "{order:?}");
            }
        }
    }

    /// A heal, a pipeline 5xx and a success in every order, from a stall:
    /// the server ends ready exactly when the success came after the 5xx,
    /// and is never ready between the 5xx and the success.
    #[test]
    fn a_heal_racing_a_5xx_and_a_success_ends_on_the_last_completion() {
        use Change::{Failure, Heal, Success};
        for order in orderings(&[Heal, Failure, Success]) {
            let (ready, cause) = readiness_words();
            let h = Health {
                ready: &ready,
                cause: &cause,
            };
            note_stall(&h, 1000);
            let mut failed = false;
            for &change in &order {
                apply(&h, change);
                match change {
                    Failure => failed = true,
                    Success => failed = false,
                    Heal | Change::Stall => {}
                }
                if failed {
                    assert_eq!(
                        cause_of(&h),
                        ReadinessState::Pipeline { since_ms: 0 },
                        "{order:?}"
                    );
                }
            }
            let success_last = order.iter().rposition(|&c| c == Success)
                > order.iter().rposition(|&c| c == Failure);
            assert_eq!(
                cause_of(&h) == ReadinessState::Ready,
                success_last,
                "{order:?}"
            );
        }
    }

    /// A success clears a stall mark, and a stall after a success marks the
    /// server unready in a way `/health` can heal: neither order strands it
    /// unready with nothing to clear it.
    #[test]
    fn a_stall_mark_racing_a_2xx_is_not_stranded() {
        use Change::{Stall, Success};
        for order in orderings(&[Stall, Success]) {
            let (ready, cause) = readiness_words();
            let h = Health {
                ready: &ready,
                cause: &cause,
            };
            for &change in &order {
                apply(&h, change);
            }
            heal_within_bound(&h, || (u64::MAX, 0));
            assert_eq!(cause_of(&h), ReadinessState::Ready, "{order:?}");
        }
    }

    /// Transitions racing on real threads: whatever the interleaving, a
    /// round of 5xxs and stalls with no success ends unready (within the
    /// bound), and
    /// `ready` always agrees with the cause once the threads are done.
    #[test]
    fn racing_readiness_changes_stay_consistent() {
        let (ready, cause) = readiness_words();
        let h = Health {
            ready: &ready,
            cause: &cause,
        };
        for round in 0..500 {
            note_success(&h);
            let go = std::sync::Barrier::new(3);
            std::thread::scope(|s| {
                s.spawn(|| {
                    go.wait();
                    note_failure(&h, 0);
                });
                s.spawn(|| {
                    go.wait();
                    note_stall(&h, 1000);
                });
                s.spawn(|| {
                    go.wait();
                    heal_within_bound(&h, || (u64::MAX, 0));
                });
            });
            heal_within_bound(&h, || (u64::MAX, 0));
            assert_eq!(
                cause_of(&h),
                ReadinessState::Pipeline { since_ms: 0 },
                "round {round}"
            );
        }
    }

    /// A panic while the readiness lock is held does not take readiness
    /// down with it: the next transitions use the cause as it was left.
    #[test]
    fn a_poisoned_readiness_lock_still_changes_state() {
        let (ready, cause) = readiness_words();
        let h = Health {
            ready: &ready,
            cause: &cause,
        };
        note_failure(&h, 0);
        let _ = std::thread::scope(|s| {
            s.spawn(|| {
                let _held = cause.lock().unwrap();
                panic!("poison the readiness lock");
            })
            .join()
        });
        assert!(cause.is_poisoned());
        heal_within_bound(&h, || (u64::MAX, 0));
        assert!(
            !ready.load(Ordering::SeqCst),
            "a 5xx waits (within the bound)"
        );
        note_success(&h);
        assert!(ready.load(Ordering::SeqCst));
    }

    /// A stall mark with requests still in flight and no output since waits
    /// for output; with nothing left in flight it clears, as no stall can be
    /// observed then. An unready state from a 5xx does not, within the bound.
    #[test]
    fn a_stall_mark_clears_once_nothing_is_in_flight() {
        let (ready, cause) = readiness_words();
        let h = Health {
            ready: &ready,
            cause: &cause,
        };
        note_stall(&h, 1000);
        heal_within_bound(&h, || (500, 1));
        assert!(!ready.load(Ordering::SeqCst), "in flight, no output since");
        heal_within_bound(&h, || (500, 0));
        assert_eq!(cause_of(&h), ReadinessState::Ready, "nothing in flight");
        note_failure(&h, 0);
        heal_within_bound(&h, || (500, 0));
        assert_eq!(
            cause_of(&h),
            ReadinessState::Pipeline { since_ms: 0 },
            "a 5xx waits (within the bound)"
        );
    }

    /// A peer that times out makes every stream fail without output. Once
    /// the streams behind a stall mark have ended and nothing is in flight,
    /// `/health` is ready again with no new request (the next capacity 503
    /// under load marks it again if the pipeline is still broken), when the
    /// client gave them up. A stream that ends with the pipeline's own
    /// failure is a failed completion: it marks the server unready, as a
    /// non-streamed 5xx does, until a success or, with nothing in flight,
    /// until the bound has passed.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_stall_mark_clears_when_the_failed_streams_end() {
        for abandoned in [true, false] {
            let (app, phase_switch) = phase_app(PHASE_ERRORS).await;
            let reader = {
                let app = app.clone();
                tokio::spawn(async move {
                    let resp = app.oneshot(stall_chat(true)).await.unwrap();
                    to_bytes(resp.into_body(), 1 << 20).await.unwrap()
                })
            };
            tokio::time::sleep(STALL_TEST_BOUND * 4).await;
            let refused = app
                .clone()
                .oneshot(stall_chat(false))
                .await
                .unwrap()
                .status();
            let health = stall_health(&app).await;
            assert_eq!(refused, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(health, StatusCode::SERVICE_UNAVAILABLE, "stalled");
            if abandoned {
                // The client gives up its stream.
                reader.abort();
                assert!(reader.await.unwrap_err().is_cancelled());
                assert_eq!(
                    stall_health(&app).await,
                    StatusCode::OK,
                    "nothing in flight"
                );
            } else {
                // The reader's own task now fails too, with no output.
                phase_switch.store(PHASE_FAIL_OWN, Ordering::SeqCst);
                let body = reader.await.unwrap();
                assert!(
                    String::from_utf8_lossy(&body).contains("peer timeout"),
                    "{body:?}"
                );
                assert_eq!(
                    stall_health(&app).await,
                    StatusCode::SERVICE_UNAVAILABLE,
                    "the stream failed in the pipeline"
                );
                // No traffic: past the bound with nothing in flight,
                // `/health` is ready again on its own.
                tokio::time::sleep(STALL_TEST_BOUND * 3).await;
                assert_eq!(
                    stall_health(&app).await,
                    StatusCode::OK,
                    "nothing in flight past the bound"
                );
            }
        }
    }

    /// A short step that returns keeps a busy server ready: the 503 that
    /// meets a slot held by a stream being read, its steps returning, does
    /// not flip `/health`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_busy_server_whose_steps_return_stays_ready() {
        let (app, _stuck) = stall_app().await;
        let held = app.clone().oneshot(stall_chat(true)).await.unwrap();
        let mut body = held.into_body().into_data_stream();
        // Read one frame: the engine stepped and returned.
        assert!(body.next().await.is_some());
        tokio::time::sleep(STALL_TEST_BOUND * 4).await;
        let resp = app.clone().oneshot(stall_chat(false)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(stall_health(&app).await, StatusCode::OK, "busy but moving");
    }

    /// On a server that takes images, the request past the in-flight cap
    /// on a media route is refused before its body is read: a slow upload
    /// holding the only slot leaves the next one a 503 whose body was never
    /// polled. Text routes, and servers without images, are not gated.
    #[tokio::test]
    async fn media_bodies_are_gated_before_they_are_read() {
        use std::sync::atomic::AtomicBool;
        let app = |media: bool| async move {
            let runner = Runner::new(Box::new(MockBuilder::new()));
            runner
                .start(
                    PeerLayout::single_stage(),
                    ShardSpec::single_stage("mock-model", "CPU"),
                )
                .await
                .unwrap();
            let cfg = Config {
                media: media.then(|| MediaConfig::ov_genai(None)),
                max_concurrent_requests: 1,
                ..Config::default()
            };
            make_router_with_config(Arc::new(runner), "mock-model", cfg)
        };
        // A body that sends its first bytes, then never ends.
        let stalled = |polled: Arc<AtomicBool>| {
            let mut sent = false;
            Body::from_stream(futures::stream::poll_fn(move |_| {
                polled.store(true, Ordering::SeqCst);
                if sent {
                    std::task::Poll::Pending
                } else {
                    sent = true;
                    std::task::Poll::Ready(Some(Ok::<_, std::io::Error>(Bytes::from_static(
                        b"{\"model\": \"mock-model\", \"messages\": [",
                    ))))
                }
            }))
        };
        let post = |uri: &str, body: Body| {
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(body)
                .unwrap()
        };
        for uri in ["/v1/chat/completions", "/v1/responses"] {
            let router = app(true).await;
            let first_read = Arc::new(AtomicBool::new(false));
            let first = tokio::spawn(
                router
                    .clone()
                    .oneshot(post(uri, stalled(Arc::clone(&first_read)))),
            );
            while !first_read.load(Ordering::SeqCst) {
                tokio::task::yield_now().await;
            }
            let second_read = Arc::new(AtomicBool::new(false));
            // Ungated, the second request would wait on its body forever.
            let resp = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                router
                    .clone()
                    .oneshot(post(uri, stalled(Arc::clone(&second_read)))),
            )
            .await
            .expect("refused without reading its body")
            .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE, "{uri}");
            assert_eq!(resp.headers()[header::RETRY_AFTER], "1", "{uri}");
            assert!(!second_read.load(Ordering::SeqCst), "{uri}: body was read");
            // A capacity refusal says nothing about the pipeline: `/health`
            // stays ready after it.
            let health = router
                .clone()
                .oneshot(
                    Request::builder()
                        .uri("/health")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(health.status(), StatusCode::OK, "{uri}");
            let body = to_bytes(resp.into_body(), 4096).await.unwrap();
            let v: Value = serde_json::from_slice(&body).unwrap();
            assert!(v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("at capacity"));
            // The text-only route keeps its own gate, after the body.
            let resp = router
                .clone()
                .oneshot(post(
                    "/v1/completions",
                    Body::from(r#"{"model": "mock-model", "prompt": "hi", "max_tokens": 2}"#),
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{uri}");
            // The slot comes back when the stalled request ends.
            first.abort();
            let _ = first.await;
            let (status, v) = post_chat(
                router,
                serde_json::json!({"model": "mock-model", "max_tokens": 2,
                    "messages": [{"role": "user", "content": "hi"}]}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{v}");
        }
        // A client that sends its headers and stalls holds its slot only
        // until the body deadline: then it gets a 408 and the slot is free.
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let router = make_router_with_config(
            Arc::new(runner),
            "mock-model",
            Config {
                media: Some(MediaConfig::ov_genai(None)),
                max_concurrent_requests: 1,
                media_body_timeout: std::time::Duration::from_millis(300),
                ..Config::default()
            },
        );
        let started = std::time::Instant::now();
        let stalled_req = tokio::spawn(router.clone().oneshot(post(
            "/v1/chat/completions",
            stalled(Arc::new(AtomicBool::new(false))),
        )));
        let resp = tokio::time::timeout(std::time::Duration::from_secs(5), stalled_req)
            .await
            .expect("the stalled body is cut off at its deadline")
            .unwrap()
            .unwrap();
        assert_eq!(resp.status(), StatusCode::REQUEST_TIMEOUT);
        assert!(started.elapsed() >= std::time::Duration::from_millis(300));
        let body = to_bytes(resp.into_body(), 4096).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        let (status, v) = post_chat(
            router,
            serde_json::json!({"model": "mock-model", "max_tokens": 2,
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");

        // Without images the body limit is the text one: no early gate.
        let router = app(false).await;
        let first_read = Arc::new(AtomicBool::new(false));
        let first = tokio::spawn(router.clone().oneshot(post(
            "/v1/chat/completions",
            stalled(Arc::clone(&first_read)),
        )));
        while !first_read.load(Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
        let (status, v) = post_chat(
            router,
            serde_json::json!({"model": "mock-model", "max_tokens": 2,
                "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        first.abort();
    }

    /// Without a chat template only the last user message is sent, so an
    /// image in an earlier one would never reach the model. That is a 400,
    /// not an answer that silently ignores the image.
    #[tokio::test]
    async fn image_dropped_by_the_prompt_format_is_a_400() {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            media: Some(MediaConfig::ov_genai(None)),
            ..Config::default()
        };
        let app = make_router_with_config(Arc::new(runner), "mock-model", cfg);
        let (status, v) = post_chat(
            app,
            serde_json::json!({"model": "mock-model", "messages": [
                image_msg("first", &png_url(4, 4)),
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "and now?"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "body: {v}");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("1 images were sent"), "{msg}");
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
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("mock injected"),
            "5xx body should carry the engine's failure reason, got {v}"
        );
        assert_eq!(v["error"]["type"], "server_error", "{v}");
    }

    #[test]
    fn load_chat_template_reads_processor_chat_template_json() {
        // LLaVA-NeXT-Video: no inline field, no .jinja, the template only in
        // the processor's chat_template.json.
        let dir = std::env::temp_dir().join(format!("cascadia_lnv_tmpl_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), r#"{"bos_token": "<s>"}"#).unwrap();
        std::fs::write(
            dir.join("chat_template.json"),
            r#"{"chat_template": "{% for m in messages %}{{ m['role'] }}{% endfor %}"}"#,
        )
        .unwrap();
        let cfg = load_chat_template_config_at(&dir);
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(
            cfg.template.as_deref(),
            Some("{% for m in messages %}{{ m['role'] }}{% endfor %}")
        );
        assert_eq!(cfg.bos_token.as_deref(), Some("<s>"));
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
            parts: Vec::new(),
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
            parts: Vec::new(),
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
            parts: Vec::new(),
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
            parts: Vec::new(),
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

    /// OpenAI SDKs and LangChain send `content` as an array of parts even
    /// for plain text. Text parts join back to back into the one string the
    /// template sees, as HF's templates concatenate a content array.
    #[test]
    fn message_accepts_text_content_parts() {
        let raw = r#"{"role":"user","content":[
            {"type":"text","text":"first "},{"type":"text","text":"second"}]}"#;
        let m: ChatMessage = serde_json::from_str(raw).unwrap();
        assert_eq!(m.content, "first second");
        let raw = r#"{"role":"user","content":[
            {"type":"text","text":"a"},{"type":"text","text":"b"}]}"#;
        let m: ChatMessage = serde_json::from_str(raw).unwrap();
        assert_eq!(m.content, "ab");
        let m: ChatMessage = serde_json::from_str(r#"{"role":"user","content":[]}"#).unwrap();
        assert!(m.content.is_empty());
    }

    /// A part the model cannot see is refused by name, never dropped: a
    /// silently stripped image would get an answer about a picture the model
    /// never saw.
    /// Image parts are kept in order with the text around them; the plain
    /// `content` string stays the text alone, so every text-only path is
    /// unchanged. Both `image_url` shapes (object and bare string) parse.
    #[test]
    fn message_keeps_image_parts_in_order() {
        let raw = r#"{"role":"user","content":[
            {"type":"text","text":"compare"},
            {"type":"image_url","image_url":{"url":"data:a","detail":"low"}},
            {"type":"image_url","image_url":"data:b"}]}"#;
        let m: ChatMessage = serde_json::from_str(raw).unwrap();
        assert_eq!(m.content, "compare");
        assert_eq!(
            m.parts,
            vec![
                ContentPart::Text("compare".into()),
                ContentPart::ImageUrl {
                    url: "data:a".into(),
                    detail: Some("low".into())
                },
                ContentPart::ImageUrl {
                    url: "data:b".into(),
                    detail: None
                },
            ]
        );
        assert_eq!(m.images().count(), 2);
        let text_only: ChatMessage =
            serde_json::from_str(r#"{"role":"user","content":[{"type":"text","text":"hi"}]}"#)
                .unwrap();
        assert_eq!(text_only.parts, vec![ContentPart::Text("hi".into())]);
        let string_form: ChatMessage =
            serde_json::from_str(r#"{"role":"user","content":"hi"}"#).unwrap();
        assert!(string_form.parts.is_empty());
    }

    /// `video_url` parses like `image_url`: an object `{url, detail}` or the
    /// bare URL string, kept in order and out of the text.
    #[test]
    fn message_keeps_video_parts_in_order() {
        let raw = r#"{"role":"user","content":[
            {"type":"video_url","video_url":{"url":"data:v","detail":"low"}},
            {"type":"text","text":"and"},
            {"type":"video_url","video_url":"data:w"}]}"#;
        let m: ChatMessage = serde_json::from_str(raw).unwrap();
        assert_eq!(m.content, "and");
        assert_eq!(
            m.parts,
            vec![
                ContentPart::VideoUrl {
                    url: "data:v".into(),
                    detail: Some("low".into())
                },
                ContentPart::Text("and".into()),
                ContentPart::VideoUrl {
                    url: "data:w".into(),
                    detail: None
                },
            ]
        );
        assert_eq!((m.images().count(), m.videos().count()), (0, 2));
        assert!(m.has_media());
        let err = serde_json::from_str::<ChatMessage>(
            r#"{"role":"user","content":[{"type":"video_url","video_url":{}}]}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("needs `video_url.url`"), "{err}");
    }

    /// OVMS's frame list: `video_url.url` an array of image URL strings
    /// (with our optional `fps`) is a `VideoFrames` part, counted as a video
    /// but not among the files; an empty array, a non-string entry or a bad
    /// `fps` is a 400 at parse time. A video file's `fps` is ignored, as it
    /// always was.
    #[test]
    fn message_takes_a_frame_list_video() {
        let raw = r#"{"role":"user","content":[
            {"type":"video_url","video_url":{"url":["data:a","data:b"],"detail":"low","fps":2}},
            {"type":"video_url","video_url":{"url":["data:c"],"fps":null}}]}"#;
        let m: ChatMessage = serde_json::from_str(raw).unwrap();
        assert_eq!(
            m.parts,
            vec![
                ContentPart::VideoFrames {
                    urls: vec!["data:a".into(), "data:b".into()],
                    detail: Some("low".into()),
                    fps: Some(2.0),
                },
                ContentPart::VideoFrames {
                    urls: vec!["data:c".into()],
                    detail: None,
                    fps: None,
                },
            ]
        );
        assert_eq!((m.videos().count(), m.video_count()), (0, 2));
        assert!(m.has_media());
        let refused = |video_url: &str| {
            serde_json::from_str::<ChatMessage>(&format!(
                r#"{{"role":"user","content":[{{"type":"video_url","video_url":{video_url}}}]}}"#
            ))
            .unwrap_err()
            .to_string()
        };
        assert!(refused(r#"{"url":[]}"#).contains("non-empty array"));
        assert!(refused(r#"{"url":["data:a",3]}"#).contains("`video_url.url[1]` must be a string"));
        for fps in ["0", "-1", "121", "\"2\""] {
            let err = refused(&format!(r#"{{"url":["data:a"],"fps":{fps}}}"#));
            assert!(
                err.contains("`video_url.fps` must be a number"),
                "{fps}: {err}"
            );
        }
        let m: ChatMessage = serde_json::from_str(
            r#"{"role":"user","content":[{"type":"video_url","video_url":{"url":"data:v","fps":2}}]}"#,
        )
        .unwrap();
        assert_eq!(m.videos().collect::<Vec<_>>(), vec![("data:v", None)]);
    }

    /// A caller that builds its `VideoFrames` parts itself, past the parser
    /// (a gateway with its own), still gets the parser's bounds: an empty
    /// list, or an `fps` that is 0, negative, NaN or past 120, is a 400
    /// before anything is decoded.
    #[tokio::test]
    async fn prepare_media_checks_frame_lists_built_without_the_parser() {
        let slots = Arc::new(Semaphore::new(1));
        let with = |urls: Vec<String>, fps: Option<f64>| {
            let mut m = user_msg(serde_json::json!([{"type": "text", "text": "x"}]));
            m.parts.push(ContentPart::VideoFrames {
                urls,
                detail: None,
                fps,
            });
            vec![m]
        };
        let cfg = Arc::new(MediaConfig::ov_genai(None));
        let frame = png_url(8, 8);
        for fps in [0.0, -1.0, f64::NAN, 121.0] {
            let err = prepare_media_with(
                Arc::clone(&cfg),
                &slots,
                &with(vec![frame.clone()], Some(fps)),
            )
            .await
            .err()
            .expect("refused");
            assert_eq!(
                err,
                MediaError::Invalid("video 0: `fps` must be above 0 and at most 120".into()),
                "{fps}"
            );
        }
        let err = prepare_media_with(Arc::clone(&cfg), &slots, &with(Vec::new(), None))
            .await
            .err()
            .expect("refused");
        assert_eq!(
            err,
            MediaError::Invalid("video 0: a frame list needs at least one frame".into())
        );
        let ok = prepare_media_with(cfg, &slots, &with(vec![frame], Some(2.0)))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(ok.inputs.len(), 1);
    }

    #[test]
    fn message_rejects_non_text_content_parts() {
        for (raw, needle) in [
            (
                r#"{"role":"user","content":[{"type":"input_audio","input_audio":{}}]}"#,
                "`input_audio` is not supported",
            ),
            (
                r#"{"role":"user","content":[{"type":"image_url","image_url":{}}]}"#,
                "needs `image_url.url`",
            ),
            (
                r#"{"role":"user","content":[{"text":"no type"}]}"#,
                "missing its `type`",
            ),
            (
                r#"{"role":"user","content":[{"type":"text"}]}"#,
                "needs a string `text`",
            ),
            (
                r#"{"role":"user","content":42}"#,
                "must be a string, null, or an array",
            ),
        ] {
            let err = serde_json::from_str::<ChatMessage>(raw)
                .unwrap_err()
                .to_string();
            assert!(err.contains(needle), "{raw}: {err}");
        }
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
            parts: Vec::new(),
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
            parts: Vec::new(),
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
            parts: Vec::new(),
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

    /// llava-hf/llava-1.5-7b-hf's chat template: `{% generation %}` tags and
    /// typed content parts only. It used to fail to parse (legacy formatter,
    /// no role markers); a plain-string render would leave every turn empty.
    #[test]
    fn llava_parts_template_renders_the_messages() {
        let tmpl = "{% for message in messages %}{% if message['role'] != 'system' %}{{ message['role'].upper() + ': '}}{% endif %}{# Render all images first #}{% for content in message['content'] | selectattr('type', 'equalto', 'image') %}{{ '<image>\n' }}{% endfor %}{# Render all text next #}{% if message['role'] != 'assistant' %}{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}{{ content['text'] + ' '}}{% endfor %}{% else %}{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}{% generation %}{{ content['text'] + ' '}}{% endgeneration %}{% endfor %}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}";
        let env = build_chat_env(tmpl).expect("generation tags are stripped");
        let msg = |role: &str, content: &str| ChatMessage {
            role: role.into(),
            content: content.into(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
            parts: Vec::new(),
        };
        let msgs = vec![
            msg("user", "<ov_genai_image_0>What colour is it?"),
            msg("assistant", "Red."),
            msg("user", "And the shape?"),
        ];
        let out = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "",
            false,
            EffortArgs {
                mapped: None,
                raw: None,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(
            out,
            "USER: <ov_genai_image_0>What colour is it? ASSISTANT: Red. USER: And the shape? ASSISTANT:"
        );
        // A template that reads plain strings keeps the plain-string render.
        let plain =
            build_chat_env("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}")
                .unwrap();
        let out = render_or_fallback(
            Some(&plain),
            &msgs[..1],
            "",
            "",
            false,
            EffortArgs {
                mapped: None,
                raw: None,
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(out, "user: <ov_genai_image_0>What colour is it?\n");
        assert_eq!(
            strip_generation_tags("a{%- generation -%}b{% endgeneration %}c{% if x %}d{% endif %}"),
            "abc{% if x %}d{% endif %}"
        );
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
            parts: Vec::new(),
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
            parts: Vec::new(),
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
            body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("messages"),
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
            parts: Vec::new(),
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
            parts: Vec::new(),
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

    /// A router over the mock engine (which echoes its prompt's words) whose
    /// template raises like Gemma-2's on a system turn — or, with
    /// `always_raise`, on any request.
    async fn make_rejecting_app(single_turn_on_reject: bool, always_raise: bool) -> Router {
        let mut runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let template = if always_raise {
            "{{ raise_exception('Conversation roles must alternate') }}"
        } else {
            "{% if tools %}{{ tools | tojson }}{% endif %}\
             {% for m in messages %}{% if m.role == 'system' %}\
             {{ raise_exception('System role not supported') }}{% endif %}\
             TURN-{{ m.role }} {{ m.content }} {% endfor %}"
        };
        let cfg = Config {
            chat_template: ChatTemplateConfig {
                template: Some(template.into()),
                bos_token: None,
                eos_token: None,
            },
            single_turn_on_template_reject: single_turn_on_reject,
            ..Config::default()
        };
        make_router_with_config(Arc::new(runner), "mock-model", cfg)
    }

    fn system_then_user(tools: bool) -> serde_json::Value {
        let mut v = serde_json::json!({
            "model": "mock-model",
            "messages": [
                {"role": "system", "content": "SYSTEMTEXT be brief"},
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {"role": "user", "content": "LASTUSER capital of France"}
            ],
            "max_tokens": 64,
            "stream": false
        });
        if tools {
            v["tools"] =
                serde_json::json!([{"type": "function", "function": {"name": "get_weather"}}]);
        }
        v
    }

    // ov-genai (flag on): a template refusal falls back to the template on the
    // last user turn alone — what ov-genai served before the API rendered.
    #[tokio::test]
    async fn template_refusal_serves_the_last_user_turn_when_enabled() {
        let (status, v) = post_chat(
            make_rejecting_app(true, false).await,
            system_then_user(false),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(
            content.contains("TURN-user"),
            "rendered through the template: {content}"
        );
        assert!(content.contains("LASTUSER"), "{content}");
        assert!(
            !content.contains("SYSTEMTEXT"),
            "single turn only: {content}"
        );
        assert!(!content.contains("first"), "single turn only: {content}");
    }

    #[tokio::test]
    async fn template_refusal_with_tools_stays_400_when_enabled() {
        let (status, v) = post_chat(
            make_rejecting_app(true, false).await,
            system_then_user(true),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("System role not supported"),
            "{v}"
        );
    }

    #[tokio::test]
    async fn template_refusal_stays_400_for_other_engines() {
        let (status, v) = post_chat(
            make_rejecting_app(false, false).await,
            system_then_user(false),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("System role not supported"),
            "{v}"
        );
    }

    #[tokio::test]
    async fn template_refusal_of_the_single_turn_too_stays_400() {
        let (status, v) = post_chat(
            make_rejecting_app(true, true).await,
            system_then_user(false),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Conversation roles must alternate"),
            "{v}"
        );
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
            let status = resp.status();
            assert_eq!(status, want, "{choice}");
            if status == StatusCode::BAD_REQUEST {
                let body = to_bytes(resp.into_body(), 16384).await.unwrap();
                let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                assert_eq!(v["error"]["type"], "invalid_request_error", "{choice}: {v}");
                assert_eq!(v["error"]["param"], "tool_choice", "{choice}: {v}");
                assert!(v["error"]["message"].is_string(), "{choice}: {v}");
            }
        }
    }

    #[tokio::test]
    async fn tool_choice_errors_use_the_envelope() {
        let tools = serde_json::json!([{"type": "function", "function": {"name": "get_weather"}}]);
        let (status, body) = post_chat(
            make_tool_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "tool_choice": "sometimes",
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(body["error"]["param"], "tool_choice", "{body}");
        assert!(body["error"]["code"].is_null(), "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("sometimes"),
            "{body}"
        );

        // a named function that is not among the declared tools
        let (status, body) = post_chat(
            make_tool_app().await,
            serde_json::json!({
                "model": "mock-model",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": tools,
                "tool_choice": {"type": "function", "function": {"name": "get_time"}},
            }),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(body["error"]["param"], "tool_choice", "{body}");
        assert!(body["error"]["code"].is_null(), "{body}");
    }

    #[tokio::test]
    async fn structured_message_bytes_over_limit_use_the_envelope() {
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
            // roles-only template keeps the rendered prompt under the limit,
            // so the messages-bytes check is the one that refuses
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
        let (status, body) = post_chat(
            app,
            serde_json::json!({
                "model": "mock-model",
                "tools": [{"type":"function","function":{"name":"f"}}],
                "messages": [
                    {"role":"user","content":"hi"},
                    {"role":"tool","tool_call_id":"c1","content": "x".repeat(4096)},
                ],
            }),
        )
        .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert_eq!(body["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(body["error"]["param"], "messages", "{body}");
        assert!(body["error"]["code"].is_null(), "{body}");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("max_prompt_bytes"),
            "{body}"
        );
    }

    #[tokio::test]
    async fn missing_content_type_uses_the_envelope() {
        let payload = serde_json::json!({
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let resp = make_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(resp.into_body(), 16384).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert!(v["error"]["param"].is_null(), "{v}");
        assert!(v["error"]["code"].is_null(), "{v}");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("Content-Type: application/json"),
            "{v}"
        );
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
            parts: Vec::new(),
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
            parts: Vec::new(),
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
                parts: Vec::new(),
            },
            ChatMessage {
                role: "tool".into(),
                content: "18C".into(),
                name: Some("get_weather".into()),
                tool_calls: None,
                tool_call_id: Some("call_1".into()),
                parts: Vec::new(),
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
        let events = sse_events(&body);
        let err = &events.last().unwrap()["error"];
        assert_eq!(
            err,
            &serde_json::json!({
                "message": "mock injected engine failure",
                "type": "server_error",
                "param": null,
                "code": null,
            }),
            "{body}"
        );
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
    /// and a final chunk (an error chunk carrying `fail` when set), so a test
    /// can read frames while generation is provably still running.
    struct GatedEngine {
        parts: Vec<String>,
        release: Arc<std::sync::atomic::AtomicBool>,
        fail: Option<String>,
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
            let last = if let Some(reason) = &self.fail {
                Chunk::error(&id, reason.clone())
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
        gated_app_failing(parts, fail.then_some("gated engine failure")).await
    }

    /// [`gated_app`] whose final chunk, when `fail` is set, is an error chunk
    /// carrying that reason.
    async fn gated_app_failing(
        parts: &[&str],
        fail: Option<&str>,
    ) -> (Router, Arc<std::sync::atomic::AtomicBool>) {
        let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Runner::new(Box::new(GatedBuilder(GatedEngine {
            parts: parts.iter().map(|p| (*p).to_owned()).collect(),
            release: release.clone(),
            fail: fail.map(str::to_owned),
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
        assert_eq!(
            events.last().unwrap()["error"],
            serde_json::json!({
                "message": "gated engine failure",
                "type": "server_error",
                "param": null,
                "code": null,
            }),
            "{body}"
        );
        assert!(!body.contains("tool_calls"), "{body}");
        assert!(!body.contains("\"usage\""), "{body}");
    }

    /// An over-window refusal the engine raises mid-generation, as a step
    /// path reports it: attributed to the task and wrapped as a backend error.
    const MID_GENERATION_TOO_LONG: &str =
        "task t-9: backend error: prompt too long: prompt is 900 \
         tokens; the model's window is 512";

    fn chat_http_request(content: &str, stream: bool) -> Request<Body> {
        let payload = serde_json::json!({"model":"mock-model",
            "messages":[{"role":"user","content":content}],"stream":stream});
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap()
    }

    async fn health_status(app: Router) -> StatusCode {
        app.oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap()
        .status()
    }

    #[tokio::test]
    async fn mid_generation_prompt_too_long_is_context_length_exceeded() {
        let (app, _release) = gated_app_failing(&[], Some(MID_GENERATION_TOO_LONG)).await;
        let resp = app
            .clone()
            .oneshot(chat_http_request("hi", false))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert_eq!(v["error"]["code"], "context_length_exceeded", "{v}");
        assert_eq!(v["error"]["param"], "messages", "{v}");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(
            msg.starts_with(
                "This model's maximum context length is 512 tokens. However, your messages \
                 resulted in 900 tokens."
            ),
            "{msg}"
        );
        assert!(
            msg.ends_with("(prompt is 900 tokens; the model's window is 512)"),
            "{msg}"
        );
        // The caller's fault says nothing about the pipeline.
        assert_eq!(health_status(app).await, StatusCode::OK);
    }

    /// OpenVINO GenAI's NPU prompt cap, raised mid-generation and reported
    /// the way the ov-genai engine's step reports it.
    const MID_GENERATION_NPU_CAP: &str = "task t-9: backend error: Stateful LLM pipeline on NPU \
         may only process prompts or generated texts up to 1024 tokens. 6393 is passed. Set the \
         \"MAX_PROMPT_LEN\" config option to increase the limit.";

    const NPU_CAP_SENTENCE: &str = "This model's maximum context length is 1024 tokens. \
         However, your messages resulted in 6393 tokens.";

    #[test]
    fn classify_reads_the_genai_npu_cap_with_or_without_prefixes() {
        let bare = MID_GENERATION_NPU_CAP
            .strip_prefix("task t-9: backend error: ")
            .unwrap();
        for reason in [
            MID_GENERATION_NPU_CAP,
            bare,
            &format!("backend error: {bare}"),
        ] {
            let (s, m, p, c) = classify_chunk_error(reason, "messages");
            assert_eq!(s, StatusCode::BAD_REQUEST, "{reason}");
            assert_eq!((p, c), (Some("messages"), Some("context_length_exceeded")));
            assert!(m.starts_with(NPU_CAP_SENTENCE), "{m}");
        }
    }

    #[tokio::test]
    async fn mid_generation_genai_npu_cap_is_context_length_exceeded() {
        let (app, _release) = gated_app_failing(&[], Some(MID_GENERATION_NPU_CAP)).await;
        let resp = app
            .clone()
            .oneshot(chat_http_request("hi", false))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error", "{v}");
        assert_eq!(v["error"]["code"], "context_length_exceeded", "{v}");
        assert_eq!(v["error"]["param"], "messages", "{v}");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.starts_with(NPU_CAP_SENTENCE), "{msg}");
        assert_eq!(health_status(app).await, StatusCode::OK);

        // Streamed chat: the error frame.
        let (app, release) = gated_app_failing(&["Hi "], Some(MID_GENERATION_NPU_CAP)).await;
        release.store(true, Ordering::SeqCst);
        let resp = app
            .clone()
            .oneshot(chat_http_request("hi", true))
            .await
            .unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        let events = sse_events(&body);
        let last = events.last().unwrap();
        assert_eq!(last["object"], "error", "{body}");
        assert_eq!(last["error"]["code"], "context_length_exceeded", "{body}");
        assert_eq!(last["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(last["error"]["param"], "messages", "{body}");
        assert_eq!(health_status(app).await, StatusCode::OK);

        // Streamed Responses: response.failed.
        let (app, release) = gated_app_failing(&["Hi "], Some(MID_GENERATION_NPU_CAP)).await;
        release.store(true, Ordering::SeqCst);
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({"model": "mock-model", "input": "hi", "stream": true})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        let data = body
            .split("\n\n")
            .find_map(|f| f.strip_prefix("event: response.failed\ndata: "))
            .unwrap_or_else(|| panic!("no response.failed: {body}"));
        let v: Value = serde_json::from_str(data).unwrap();
        assert_eq!(
            v["response"]["error"]["code"], "context_length_exceeded",
            "{v}"
        );
        let msg = v["response"]["error"]["message"].as_str().unwrap();
        assert!(
            msg.starts_with(
                "This model's maximum context length is 1024 tokens. However, your input \
                 resulted in 6393 tokens."
            ),
            "{msg}"
        );
    }

    #[tokio::test]
    async fn mid_generation_prompt_too_long_on_responses_names_input() {
        let (app, _release) = gated_app_failing(&[], Some(MID_GENERATION_TOO_LONG)).await;
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({"model": "mock-model", "input": "hi"}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let v: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
        assert_eq!(v["error"]["param"], "input", "{v}");
        assert_eq!(v["error"]["code"], "context_length_exceeded", "{v}");
    }

    #[tokio::test]
    async fn mid_generation_prompt_too_long_on_completions_names_prompt() {
        let (app, _release) = gated_app_failing(&[], Some(MID_GENERATION_TOO_LONG)).await;
        let (status, v) = post_completions(
            app,
            serde_json::json!({"model": "mock-model", "prompt": "hi", "max_tokens": 8}),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"]["code"], "context_length_exceeded", "{v}");
        assert_eq!(v["error"]["param"], "prompt", "{v}");
    }

    #[tokio::test]
    async fn streamed_mid_generation_prompt_too_long_frame_is_context_length_exceeded() {
        let (app, release) = gated_app_failing(&["Hi "], Some(MID_GENERATION_TOO_LONG)).await;
        release.store(true, Ordering::SeqCst);
        let resp = app
            .clone()
            .oneshot(chat_http_request("hi", true))
            .await
            .unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
        let events = sse_events(&body);
        let last = events.last().unwrap();
        assert_eq!(last["object"], "error", "{body}");
        assert!(last["id"].is_string(), "{body}");
        assert_eq!(last["error"]["code"], "context_length_exceeded", "{body}");
        assert_eq!(last["error"]["type"], "invalid_request_error", "{body}");
        assert_eq!(last["error"]["param"], "messages", "{body}");
        assert_eq!(health_status(app).await, StatusCode::OK);
    }

    /// A streamed `/v1/responses` failure keeps the spec's `{code, message}`
    /// error, classified as chat's error frame is: an over-window refusal is
    /// `context_length_exceeded` with OpenAI's sentence, another client fault
    /// `invalid_prompt`, anything else `server_error`.
    #[tokio::test]
    async fn streamed_responses_failure_carries_the_classified_code() {
        let cases = [
            (
                "prompt too long: prompt is 900 tokens; the model's window is 512",
                "context_length_exceeded",
                "This model's maximum context length is 512 tokens. However, your input \
                 resulted in 900 tokens.",
            ),
            (
                "unsupported input: a resumed turn cannot carry images",
                "invalid_prompt",
                "unsupported input: a resumed turn cannot carry images",
            ),
            ("peer link dropped", "server_error", "peer link dropped"),
        ];
        for (reason, code, message_start) in cases {
            let (app, release) = gated_app_failing(&["Hi "], Some(reason)).await;
            release.store(true, Ordering::SeqCst);
            let resp = app
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/v1/responses")
                        .header("content-type", "application/json")
                        .body(Body::from(
                            serde_json::json!({"model": "mock-model", "input": "hi",
                                "stream": true})
                            .to_string(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let body = String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec())
                .unwrap();
            let data = body
                .split("\n\n")
                .find_map(|f| f.strip_prefix("event: response.failed\ndata: "))
                .unwrap_or_else(|| panic!("no response.failed: {body}"));
            let v: Value = serde_json::from_str(data).unwrap();
            let err = v["response"]["error"].as_object().unwrap();
            assert_eq!(err.len(), 2, "{reason}: {err:?}");
            assert_eq!(err["code"], code, "{reason}");
            let msg = err["message"].as_str().unwrap();
            assert!(msg.starts_with(message_start), "{reason}: {msg}");
        }
    }

    #[tokio::test]
    async fn streamed_engine_failure_frame_is_server_error() {
        let resp = make_app()
            .await
            .oneshot(chat_http_request("__engine_error__", true))
            .await
            .unwrap();
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
        let events = sse_events(&body);
        let err = events.last().unwrap()["error"].as_object().unwrap().clone();
        assert_eq!(err["type"], "server_error", "{body}");
        assert!(err["param"].is_null() && err["code"].is_null(), "{body}");
        assert!(
            err.contains_key("param") && err.contains_key("code"),
            "{body}"
        );
    }

    #[tokio::test]
    async fn streamed_completions_engine_failure_frame_is_server_error() {
        let payload = serde_json::json!({"model":"mock-model",
            "prompt":"__engine_error__","max_tokens":8,"stream":true});
        let resp = make_app()
            .await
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
        let body =
            String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap();
        assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
        let events = sse_events(&body);
        let last = events.last().unwrap();
        assert_eq!(last["object"], "error", "{body}");
        // The frame carries the stream's id, as its text frames do.
        let id = last["id"].as_str().unwrap();
        assert!(id.starts_with("cmpl-"), "{body}");
        assert!(
            events[..events.len() - 1].iter().all(|e| e["id"] == id),
            "{body}"
        );
        assert_eq!(last["error"]["type"], "server_error", "{body}");
        let err = last["error"].as_object().unwrap();
        assert!(
            err.contains_key("param") && err.contains_key("code"),
            "{body}"
        );
    }

    /// The wording the llama.cpp engine gives a child's over-window refusal
    /// reaches the client as `context_length_exceeded`, with the counts when
    /// the child sent them and the no-window form when it did not.
    #[test]
    fn llama_server_over_window_wording_is_a_context_length_400() {
        let (s, m, p, c) = classify_chunk_error(
            "prompt too long: prompt is 4100 tokens; the model's window is 4096",
            "messages",
        );
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert_eq!((p, c), (Some("messages"), Some("context_length_exceeded")));
        assert!(
            m.starts_with("This model's maximum context length is 4096 tokens. However, your messages resulted in 4100 tokens."),
            "{m}"
        );
        let detail = "the prompt exceeds the model's window";
        assert_eq!(errors::prompt_counts(detail), (None, None));
        let (s, m, _, c) = classify_chunk_error(&format!("prompt too long: {detail}"), "messages");
        assert_eq!(
            (s, c),
            (StatusCode::BAD_REQUEST, Some("context_length_exceeded"))
        );
        assert!(
            m.starts_with(
                "This model's maximum context length is exceeded: your messages exceeded"
            ),
            "{m}"
        );
    }

    #[test]
    fn classify_chunk_error_splits_client_and_server_faults() {
        let (s, m, p, c) = classify_chunk_error(MID_GENERATION_TOO_LONG, "input");
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert_eq!((p, c), (Some("input"), Some("context_length_exceeded")));
        assert!(m.contains("your input resulted in 900 tokens"), "{m}");
        for reason in [
            "unsupported input: a resumed turn cannot carry images",
            "invalid_request: empty prompt after tokenize",
            "task t-1: invalid configuration: bad knob",
            "backend error: invalid_request: empty prompt",
        ] {
            assert_eq!(
                classify_chunk_error(reason, "messages"),
                (StatusCode::BAD_REQUEST, reason.to_owned(), None, None),
                "{reason}"
            );
        }
        for reason in [
            "mock injected engine failure",
            "model not found at /x",
            "peer layout rejected: mismatch",
            "shard rejected: bad",
            "resume_unsupported: no",
            "task t-1: backend error: stage 2 hung up",
        ] {
            assert_eq!(
                classify_chunk_error(reason, "messages"),
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    reason.to_owned(),
                    None,
                    None
                ),
                "{reason}"
            );
        }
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

    /// A burst that the engine's queue refuses (64 concurrent requests, each
    /// a `QueueFull` 503 with `Retry-After`) never flips `/health`: during the
    /// burst and after it, the node stays ready, so a load spike doesn't pull
    /// plain traffic away from it.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_queue_full_burst_keeps_the_server_ready() {
        let runner = Runner::new(Box::new(QueueFullBuilder));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("queuefull-model", "CPU"),
            )
            .await
            .unwrap();
        let app = make_router(Arc::new(runner), "queuefull-model");
        let burst: Vec<_> = (0..64)
            .map(|i| {
                let app = app.clone();
                tokio::spawn(async move {
                    let stream = i % 2 == 0;
                    app.oneshot(
                        Request::builder()
                            .method("POST")
                            .uri("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .body(Body::from(
                                serde_json::json!({"model": "queuefull-model", "stream": stream,
                                    "messages": [{"role": "user", "content": "hi"}]})
                                .to_string(),
                            ))
                            .unwrap(),
                    )
                    .await
                    .unwrap()
                })
            })
            .collect();
        let during = stall_health(&app).await;
        for r in burst {
            let resp = r.await.unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(resp.headers()[header::RETRY_AFTER], "1");
        }
        assert_eq!(during, StatusCode::OK, "during the burst");
        assert_eq!(stall_health(&app).await, StatusCode::OK, "after the burst");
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
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "queuefull-model",
                            "messages": [{"role": "user", "content": "hi"}],
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(resp.headers()[header::RETRY_AFTER], "1");
        // A full queue is the engine at capacity, not down: `/health` stays
        // ready.
        let health = app
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(health.status(), StatusCode::OK);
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
            body["error"]["message"]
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

    #[test]
    fn qwen4_chat_template_strips_generation_tags_and_speaks_effort_words() {
        let qwen4_tpl = r#"{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- set effort = 'off' if enable_thinking == false else (reasoning_effort if reasoning_effort is not none else 'high') -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for message in messages -%}
    {%- if message.role == 'assistant' -%}
        {{- '<|im_start|>assistant\n<think>' -}}
        {%- generation -%}
        {{- '</think>' + message.content + '<|im_end|>' -}}
        {%- endgeneration -%}
        {{- '\n' -}}
    {%- else -%}
        {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' -}}
    {%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%}"#;

        let env =
            build_chat_env(qwen4_tpl).expect("qwen4 template parses after generation-tag strip");
        assert!(
            template_speaks_effort_words(&env, "", "<|im_end|>"),
            "Qwen4 template should be detected as effort-word aware via (low, high) fallback"
        );
        let msgs = [ChatMessage {
            role: "user".into(),
            content: "hi".into(),
            parts: Vec::new(),
            name: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        let rendered_off = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "<|im_end|>",
            false,
            EffortArgs {
                mapped: Some("high"),
                raw: None,
                explicit_thinking: true,
                template_words: true,
            },
            None,
        )
        .expect("thinking-off renders cleanly");
        assert!(rendered_off.contains("Reasoning effort is set to off."));
        assert!(rendered_off.ends_with("<|im_start|>assistant\n<think></think>"));

        let rendered_openai_none = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "<|im_end|>",
            false,
            EffortArgs {
                mapped: Some("high"),
                raw: Some("none"),
                explicit_thinking: false,
                template_words: true,
            },
            None,
        )
        .expect("OpenAI reasoning_effort=none maps cleanly to Qwen4 off");
        assert!(rendered_openai_none.contains("Reasoning effort is set to off."));
        assert!(rendered_openai_none.ends_with("<|im_start|>assistant\n<think></think>"));

        let rendered_low = render_or_fallback(
            Some(&env),
            &msgs,
            "",
            "<|im_end|>",
            true,
            EffortArgs {
                mapped: Some("high"),
                raw: Some("low"),
                explicit_thinking: false,
                template_words: true,
            },
            None,
        )
        .expect("effort=low renders cleanly");
        assert!(rendered_low.contains("Reasoning effort is set to low."));
        assert!(rendered_low.ends_with("<|im_start|>assistant\n<think>"));

        // Whitespace-trimming and safety invariants of `strip_generation_tags`:
        let trimmed = strip_generation_tags("A\n    {%- generation -%}\n    B{% endgeneration %}C");
        assert_eq!(trimmed, "ABC");
        let untrimmed = strip_generation_tags("A {% generation %} B {% endgeneration %} C");
        assert_eq!(untrimmed, "A  B  C");
        let untouched =
            strip_generation_tags("{% if add_generation_prompt %}ok{% endif %}{% unclosed");
        assert_eq!(
            untouched,
            "{% if add_generation_prompt %}ok{% endif %}{% unclosed"
        );
    }

    #[test]
    fn max_completion_tokens_alias_deserializes_on_chat_and_completion_requests() {
        // 1. max_completion_tokens alone
        let chat: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":1024}"#,
        )
        .expect("ChatCompletionRequest accepts max_completion_tokens");
        assert_eq!(chat.effective_max_tokens(), 1024);

        // 2. Both max_tokens and max_completion_tokens present (OpenAI precedence)
        let both: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":128,"max_completion_tokens":2048}"#,
        )
        .expect("ChatCompletionRequest accepts both max_tokens and max_completion_tokens");
        assert_eq!(both.effective_max_tokens(), 2048);

        // 3. Explicit null max_completion_tokens falls back to max_tokens
        let null_val: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"qwen","messages":[{"role":"user","content":"hi"}],"max_tokens":300,"max_completion_tokens":null}"#,
        )
        .expect("ChatCompletionRequest accepts null max_completion_tokens");
        assert_eq!(null_val.effective_max_tokens(), 300);

        let comp: CompletionRequest =
            serde_json::from_str(r#"{"model":"qwen","prompt":"hi","max_completion_tokens":512}"#)
                .expect("CompletionRequest accepts max_completion_tokens");
        assert_eq!(comp.max_completion_tokens.unwrap_or(comp.max_tokens), 512);
    }

    /// An image-capable router with `media` and a template that brackets
    /// each message, so the echo shows how its content was joined.
    async fn media_app(media: MediaConfig, max_body_bytes: usize) -> Router {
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
                    "{% for m in messages %}{{ m.role }}: [{{ m.content }}]\n{% endfor %}".into(),
                ),
                bos_token: None,
                eos_token: None,
            },
            max_body_bytes,
            max_prompt_bytes: max_body_bytes,
            media: Some(media),
            ..Config::default()
        };
        make_router_with_config(Arc::new(runner), "mock-model", cfg)
    }

    async fn post_to(app: Router, uri: &str, payload: serde_json::Value) -> (StatusCode, Value) {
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
        (status, serde_json::from_slice(&body).unwrap_or(Value::Null))
    }

    /// The image allowance raises the body limit for images only: text past
    /// the text limit is a 413 on every route of an image server, while an
    /// image request whose body is over that limit is still served.
    #[tokio::test]
    async fn image_allowance_is_for_image_bytes_only() {
        let limit = 4096;
        let app = media_app(MediaConfig::ov_genai(None), limit).await;
        let long = "word ".repeat(1000);
        let chat = serde_json::json!({"model": "mock-model", "max_tokens": 4,
            "messages": [{"role": "user", "content": long}]});
        let (status, v) = post_to(app.clone(), "/v1/chat/completions", chat).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
        assert!(v["error"]["code"].is_null(), "{v}");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("max_body_bytes"));
        // Text hidden in a tool definition counts too.
        let tools = serde_json::json!({"model": "mock-model", "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f", "description": long}}]});
        let (status, _) = post_to(app.clone(), "/v1/chat/completions", tools).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        let resp = serde_json::json!({"model": "mock-model", "input": long});
        let (status, _) = post_to(app.clone(), "/v1/responses", resp).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        // `/v1/completions` carries no images: the body limit itself holds.
        let cmpl = serde_json::json!({"model": "mock-model", "prompt": long});
        let (status, v) = post_to(app.clone(), "/v1/completions", cmpl).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_ne!(v["error"]["code"], "context_length_exceeded", "{v}");

        // A 300x300 noise PNG is well over 4 KiB of base64.
        let img = image::RgbImage::from_fn(300, 300, |x, y| {
            let v = (x.wrapping_mul(2654435761) ^ y.wrapping_mul(40503)) as u8;
            image::Rgb([v, v.rotate_left(3), v ^ 0x5a])
        });
        let mut buf = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png)
            .unwrap();
        use base64::Engine as _;
        let url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(buf)
        );
        assert!(url.len() > limit);
        let body = serde_json::json!({"model": "mock-model", "max_tokens": 4,
            "messages": [image_msg("describe", &url)]});
        let (status, v) = post_to(app.clone(), "/v1/chat/completions", body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let body = serde_json::json!({"model": "mock-model", "max_output_tokens": 4,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "describe"},
                {"type": "input_image", "image_url": url}]}]});
        let (status, v) = post_to(app, "/v1/responses", body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    /// OpenAI's deprecated `function` role parses and renders as `tool`,
    /// keeping its `name`, so no template prints an unknown role.
    #[tokio::test]
    async fn function_role_renders_as_tool() {
        let m: ChatMessage =
            serde_json::from_str(r#"{"role":"function","name":"get_weather","content":"sunny"}"#)
                .unwrap();
        assert_eq!(m.role, "tool");
        assert_eq!(m.name.as_deref(), Some("get_weather"));
        let (status, v) = post_chat(
            media_app(MediaConfig::ov_genai(None), DEFAULT_MAX_BODY_BYTES).await,
            serde_json::json!({"model": "mock-model", "max_tokens": 32, "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "function", "name": "get_weather", "content": "sunny"}]}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let content = v["choices"][0]["message"]["content"].as_str().unwrap();
        assert!(content.contains("tool:"), "{content:?}");
        assert!(!content.contains("function"), "{content:?}");
        assert!(serde_json::from_str::<ChatMessage>(r#"{"role":"robot","content":"x"}"#).is_err());
    }

    /// `detail: "original"`, in the current SDKs' types, is served as `high`.
    #[tokio::test]
    async fn original_detail_is_accepted() {
        let body = serde_json::json!({"model": "mock-model", "max_tokens": 16,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": png_url(8, 8), "detail": "original"}}]}]});
        let (status, v) = post_chat(make_image_app().await, body).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    /// A request's images are held to a total source-pixel budget, read from
    /// their headers before any decode.
    #[tokio::test]
    async fn request_source_pixels_are_capped_before_decoding() {
        let mut media = MediaConfig::ov_genai(None);
        media.max_request_source_pixels = 100;
        let app = media_app(media, DEFAULT_MAX_BODY_BYTES).await;
        let two = serde_json::json!({"model": "mock-model", "max_tokens": 4,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": png_url(8, 8)}},
                {"type": "image_url", "image_url": {"url": png_url(8, 8)}}]}]});
        let (status, v) = post_chat(app.clone(), two).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("pixels together"));
        let one = serde_json::json!({"model": "mock-model", "max_tokens": 4,
            "messages": [image_msg("x", &png_url(8, 8))]});
        let (status, v) = post_chat(app, one).await;
        assert_eq!(status, StatusCode::OK, "{v}");
    }

    /// A request that cannot get a decode slot in time gets the capacity 503
    /// with `Retry-After`, kept out of readiness, rather than waiting forever.
    #[tokio::test]
    async fn decode_slot_wait_is_bounded() {
        let busy = Arc::new(Semaphore::new(0));
        let err = acquire_decode_slot(busy, std::time::Duration::from_millis(20))
            .await
            .unwrap_err();
        assert!(matches!(err, MediaError::Busy(_)), "{err:?}");
        assert_eq!(err.http_status(), 503);
        let resp = media_error_response(err);
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(resp.headers()[header::RETRY_AFTER], "1");
        assert!(resp.extensions().get::<PreEngineFailure>().is_some());
        let free = Arc::new(Semaphore::new(1));
        assert!(
            acquire_decode_slot(free, std::time::Duration::from_millis(20))
                .await
                .is_ok()
        );
    }

    /// A text-only content array joins back to back like an image message's,
    /// and on a template that trims each part (Gemma) its parts are trimmed.
    #[tokio::test]
    async fn text_only_arrays_join_like_image_messages() {
        let body = serde_json::json!({"model": "mock-model", "max_tokens": 16,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": " a "}, {"type": "text", "text": "b "}]}]});
        let echo = |v: Value| {
            v["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .to_owned()
        };
        let (status, v) = post_chat(
            media_app(MediaConfig::gemma4_native(), DEFAULT_MAX_BODY_BYTES).await,
            body.clone(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert!(echo(v.clone()).contains("[ab]"), "{v}");
        let (status, v) = post_chat(
            media_app(MediaConfig::ov_genai(None), DEFAULT_MAX_BODY_BYTES).await,
            body,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let text = echo(v.clone());
        // The echo splits on whitespace: "[ a b ]" comes back as its words.
        assert!(text.contains("[ a b ]"), "{text:?}");
    }

    async fn send(app: Router, method: &str, uri: &str) -> Response {
        app.oneshot(
            Request::builder()
                .method(method)
                .uri(uri)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap()
    }

    /// The response's envelope, after checking it is served as JSON.
    async fn envelope(resp: Response) -> Value {
        assert_eq!(
            resp.headers()[header::CONTENT_TYPE],
            "application/json",
            "{:?}",
            resp.headers()
        );
        let body = to_bytes(resp.into_body(), 65536).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert!(v["error"]["param"].is_null(), "{v}");
        assert!(v["error"]["code"].is_null(), "{v}");
        v
    }

    fn with_error_bodies(app: Router) -> Router {
        app.layer(axum::middleware::from_fn(errors::openai_error_bodies))
    }

    #[tokio::test]
    async fn unknown_v1_route_is_an_openai_404() {
        let resp = send(make_app().await, "POST", "/v1/embeddings").await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let v = envelope(resp).await;
        assert_eq!(v["error"]["message"], "Invalid URL (POST /v1/embeddings)");
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn wrong_method_is_an_openai_405() {
        let resp = send(make_app().await, "GET", "/v1/chat/completions").await;
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        let allow = resp.headers()[header::ALLOW].to_str().unwrap().to_owned();
        assert!(allow.contains("POST"), "{allow}");
        let v = envelope(resp).await;
        assert_eq!(
            v["error"]["message"],
            "Method GET is not allowed for /v1/chat/completions"
        );
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn default_fallback_merge_is_rewritten() {
        // Merging keeps the second router's (default) fallback, so only a
        // layer applied after the merge covers unknown routes.
        let app = with_error_bodies(
            make_app()
                .await
                .merge(Router::new().route("/api/x", get(|| async { "x" }))),
        );
        let resp = send(app, "GET", "/v1/nope").await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let v = envelope(resp).await;
        assert_eq!(v["error"]["message"], "Invalid URL (GET /v1/nope)");
    }

    #[tokio::test]
    async fn spa_style_fallback_is_rewritten_under_v1() {
        let app = with_error_bodies(
            make_app()
                .await
                .merge(Router::new().fallback(|| async { (StatusCode::NOT_FOUND, "not found") })),
        );
        let resp = send(app.clone(), "GET", "/v1/nope").await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let v = envelope(resp).await;
        assert_eq!(v["error"]["message"], "Invalid URL (GET /v1/nope)");

        let resp = send(app, "GET", "/some/page").await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let body = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert_eq!(&body[..], b"not found");
    }

    /// Any other non-JSON error keeps its body text as the message, or the
    /// status's reason when it has none, and is served as JSON whose length
    /// is the new body's.
    #[tokio::test]
    async fn other_text_errors_keep_their_text() {
        let app = with_error_bodies(
            Router::new()
                .route(
                    "/v1/big",
                    get(|| async { (StatusCode::PAYLOAD_TOO_LARGE, "too big") }),
                )
                .route(
                    "/v1/media",
                    get(|| async { StatusCode::UNSUPPORTED_MEDIA_TYPE }),
                ),
        );
        for (path, status, message) in [
            ("/v1/big", StatusCode::PAYLOAD_TOO_LARGE, "too big"),
            (
                "/v1/media",
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "Unsupported Media Type",
            ),
        ] {
            let resp = send(app.clone(), "GET", path).await;
            assert_eq!(resp.status(), status);
            assert_eq!(resp.headers()[header::CONTENT_TYPE], "application/json");
            let declared = resp
                .headers()
                .get(header::CONTENT_LENGTH)
                .map(|v| v.to_str().unwrap().parse::<u64>().unwrap());
            let hinted = axum::body::HttpBody::size_hint(resp.body()).exact();
            let body = to_bytes(resp.into_body(), 65536).await.unwrap();
            let len = body.len() as u64;
            assert!(
                declared.is_none_or(|n| n == len),
                "{path}: {declared:?} vs {len}"
            );
            assert_eq!(hinted, Some(len), "{path}");
            let v: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(v["error"]["message"], message, "{path}");
            assert_eq!(v["error"]["type"], "invalid_request_error", "{path}");
        }
    }

    #[tokio::test]
    async fn non_v1_and_success_responses_are_untouched() {
        let resp = send(make_app().await, "GET", "/health").await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = to_bytes(resp.into_body(), 1024).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["status"], "ok");
        assert!(v.get("error").is_none(), "{v}");

        let resp = send(make_app().await, "GET", "/metrics").await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.headers()[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/plain"));

        let resp = make_app()
            .await
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        serde_json::json!({
                            "model": "mock-model",
                            "messages": [{"role": "user", "content": "alpha bravo"}],
                            "max_tokens": 4,
                            "stream": true,
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::CONTENT_TYPE], "text/event-stream");
        let body = to_bytes(resp.into_body(), 65536).await.unwrap();
        assert!(String::from_utf8_lossy(&body)
            .trim_end()
            .ends_with("data: [DONE]"));
    }

    /// A pipeline failure as rank 0 reports it when its downstream stage goes
    /// silent: the transport's token wait times out.
    const DOWNSTREAM_TIMEOUT: &str =
        "task t-1: backend error: timed out after 60s waiting for the downstream token";

    /// One task at a time. A prompt carrying `__fail__` streams "Hi " and then
    /// an error chunk with `DOWNSTREAM_TIMEOUT`; one carrying `__refuse__`
    /// streams "Hi " and then an error chunk with a client-fault reason (a
    /// prompt over the window). One carrying `__cancel__` streams "Hi " and
    /// then a final chunk that ends `Cancelled`. Any other prompt streams "Hi "
    /// and then, once `release` is set, a real final chunk.
    struct ReadinessEngine {
        release: Arc<std::sync::atomic::AtomicBool>,
        pending: Option<(cascadia_types::TaskId, Option<&'static str>, usize)>,
    }

    /// The `fail` mark of a `__cancel__` task in [`ReadinessEngine`].
    const CANCELLED_MARK: &str = "__cancelled__";

    impl cascadia_engine::Engine for ReadinessEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> cascadia_engine::EngineResult<()> {
            let fail = if task.prompt.contains("__fail__") {
                Some(DOWNSTREAM_TIMEOUT)
            } else if task.prompt.contains("__refuse__") {
                Some(MID_GENERATION_TOO_LONG)
            } else if task.prompt.contains("__cancel__") {
                Some(CANCELLED_MARK)
            } else {
                None
            };
            self.pending = Some((task.task_id, fail, 0));
            Ok(())
        }
        fn step(&mut self) -> cascadia_engine::EngineResult<Vec<(cascadia_types::TaskId, Chunk)>> {
            let Some((id, fail, i)) = self.pending.take() else {
                return Ok(Vec::new());
            };
            if i == 0 {
                self.pending = Some((id.clone(), fail, 1));
                return Ok(vec![(id.clone(), Chunk::token(&id, 0, "Hi ".to_owned()))]);
            }
            if fail == Some(CANCELLED_MARK) {
                let last = Chunk::final_marker(&id, "")
                    .with_finish_reason(cascadia_types::FinishReason::Cancelled);
                return Ok(vec![(id, last)]);
            }
            if let Some(reason) = fail {
                return Ok(vec![(id.clone(), Chunk::error(&id, reason))]);
            }
            if !self.release.load(Ordering::SeqCst) {
                self.pending = Some((id, fail, i));
                return Ok(Vec::new());
            }
            let last = Chunk::final_marker(&id, "")
                .with_finish_reason(cascadia_types::FinishReason::Stop)
                .with_prompt_tokens(5)
                .with_completion_tokens(1);
            Ok(vec![(id, last)])
        }
    }

    struct ReadinessBuilder(ReadinessEngine);

    #[::async_trait::async_trait]
    impl cascadia_engine::Builder for ReadinessBuilder {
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

    /// Router over a [`ReadinessEngine`]; returns its gate.
    async fn readiness_app() -> (Router, Arc<std::sync::atomic::AtomicBool>) {
        let release = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let runner = Runner::new(Box::new(ReadinessBuilder(ReadinessEngine {
            release: release.clone(),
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

    /// Every streamed completion route: chat, chat with tools (its own
    /// stream), completions and responses.
    const STREAM_ROUTES: [&str; 4] = ["chat", "chat+tools", "completions", "responses"];

    fn stream_request(route: &str, content: &str) -> Request<Body> {
        let (uri, payload) = match route {
            "chat" => (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model", "stream": true,
                    "messages": [{"role": "user", "content": content}]}),
            ),
            "chat+tools" => (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model", "stream": true,
                    "messages": [{"role": "user", "content": content}],
                    "tools": [{"type": "function", "function": {"name": "get_weather"}}]}),
            ),
            "completions" => (
                "/v1/completions",
                serde_json::json!({"model": "mock-model", "stream": true, "prompt": content}),
            ),
            "responses" => (
                "/v1/responses",
                serde_json::json!({"model": "mock-model", "stream": true, "input": content}),
            ),
            other => panic!("unknown route {other}"),
        };
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap()
    }

    /// Sends a streamed request and reads its body to the end.
    async fn drain_stream(app: Router, route: &str, content: &str) -> String {
        let resp = app.oneshot(stream_request(route, content)).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "{route}");
        String::from_utf8(to_bytes(resp.into_body(), 65536).await.unwrap().to_vec()).unwrap()
    }

    /// A stream whose engine fails in the pipeline after the 200 went out
    /// marks the server unready, on every streamed route.
    #[tokio::test]
    async fn streamed_pipeline_failure_marks_unready() {
        for route in STREAM_ROUTES {
            let (app, _release) = readiness_app().await;
            let body = drain_stream(app.clone(), route, "__fail__").await;
            assert!(body.contains("timed out after 60s"), "{route}: {body}");
            assert_eq!(
                health_status(app).await,
                StatusCode::SERVICE_UNAVAILABLE,
                "{route}: a stream that failed in the pipeline must mark the server unready"
            );
        }
    }

    /// A stream that ends with the caller's fault (a prompt over the window)
    /// says nothing about the pipeline: readiness is untouched, whether it
    /// was ready or already marked by a pipeline failure.
    #[tokio::test]
    async fn streamed_client_fault_leaves_readiness_alone() {
        for route in STREAM_ROUTES {
            let (app, _release) = readiness_app().await;
            let body = drain_stream(app.clone(), route, "__refuse__").await;
            assert!(body.contains("context_length_exceeded"), "{route}: {body}");
            assert_eq!(health_status(app.clone()).await, StatusCode::OK, "{route}");
            drain_stream(app.clone(), route, "__fail__").await;
            drain_stream(app.clone(), route, "__refuse__").await;
            assert_eq!(
                health_status(app).await,
                StatusCode::SERVICE_UNAVAILABLE,
                "{route}: a client-fault stream must not clear a pipeline failure"
            );
        }
    }

    /// After a pipeline failure, a stream's 200 headers do not clear the
    /// mark while it runs, nor does a stream the client abandons; one that
    /// finishes with a real final chunk does.
    #[tokio::test]
    async fn finished_stream_clears_a_pipeline_failure_open_one_does_not() {
        for route in STREAM_ROUTES {
            let (app, release) = readiness_app().await;
            drain_stream(app.clone(), route, "__fail__").await;
            assert_eq!(
                health_status(app.clone()).await,
                StatusCode::SERVICE_UNAVAILABLE,
                "{route}"
            );

            // Open, first frame read, not finished: still unready.
            let resp = app
                .clone()
                .oneshot(stream_request(route, "hello"))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "{route}");
            let mut body = resp.into_body().into_data_stream();
            loop {
                let frame = tokio::time::timeout(std::time::Duration::from_secs(10), body.next())
                    .await
                    .expect("a frame while generation is gated")
                    .expect("body still open")
                    .unwrap();
                if !frame.is_empty() {
                    break;
                }
            }
            assert_eq!(
                health_status(app.clone()).await,
                StatusCode::SERVICE_UNAVAILABLE,
                "{route}: an open stream's 200 must not clear a pipeline failure"
            );

            // Abandoned before its final chunk: still unready.
            drop(body);
            assert_eq!(
                health_status(app.clone()).await,
                StatusCode::SERVICE_UNAVAILABLE,
                "{route}: an abandoned stream must not clear a pipeline failure"
            );

            // A stream that finishes: ready again.
            release.store(true, Ordering::SeqCst);
            let body = drain_stream(app.clone(), route, "hello").await;
            assert!(!body.contains("timed out after"), "{route}: {body}");
            assert_eq!(
                health_status(app).await,
                StatusCode::OK,
                "{route}: a finished stream must mark the server ready"
            );
        }
    }

    /// A stream that ends `Cancelled` did not finish: it says nothing about
    /// the pipeline, so it neither clears a pipeline failure nor marks one.
    #[tokio::test]
    async fn cancelled_stream_leaves_readiness_alone() {
        for route in STREAM_ROUTES {
            let (app, _release) = readiness_app().await;
            drain_stream(app.clone(), route, "__cancel__").await;
            assert_eq!(health_status(app.clone()).await, StatusCode::OK, "{route}");
            drain_stream(app.clone(), route, "__fail__").await;
            drain_stream(app.clone(), route, "__cancel__").await;
            assert_eq!(
                health_status(app).await,
                StatusCode::SERVICE_UNAVAILABLE,
                "{route}: a cancelled stream must not clear a pipeline failure"
            );
        }
    }

    /// A non-streamed chat or completion whose task is cancelled before it
    /// finishes (`/v1/cancel`, or the engine's own `Cancelled` end) is not
    /// an answer: a 400 `request_cancelled` (not retried by the SDKs), never
    /// a 200 whose empty content reads as the model's reply. Readiness is
    /// untouched either way.
    #[tokio::test]
    async fn a_cancelled_non_streamed_request_is_not_an_empty_answer() {
        for (uri, payload) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"model": "mock-model",
                    "messages": [{"role": "user", "content": "__cancel__"}]}),
            ),
            (
                "/v1/completions",
                serde_json::json!({"model": "mock-model", "prompt": "__cancel__"}),
            ),
        ] {
            let (app, _release) = readiness_app().await;
            let resp = app
                .clone()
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
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{uri}");
            let body: serde_json::Value =
                serde_json::from_slice(&to_bytes(resp.into_body(), 65536).await.unwrap()).unwrap();
            assert_eq!(body["error"]["code"], "request_cancelled", "{uri}: {body}");
            assert_eq!(body["error"]["type"], "invalid_request_error", "{uri}");
            assert_eq!(health_status(app).await, StatusCode::OK, "{uri}");
        }
    }

    /// A stall mark is not cleared by a new stream's 200 headers: with the
    /// pipeline still producing nothing and that stream open, `/health`
    /// stays unready.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn an_open_stream_does_not_clear_a_stall_mark() {
        let (app, _phase) = phase_app(PHASE_ERRORS).await;
        let reader = {
            let app = app.clone();
            tokio::spawn(async move {
                let resp = app.oneshot(stall_chat(true)).await.unwrap();
                to_bytes(resp.into_body(), 1 << 20).await.unwrap()
            })
        };
        tokio::time::sleep(STALL_TEST_BOUND * 4).await;
        let refused = app
            .clone()
            .oneshot(stall_chat(false))
            .await
            .unwrap()
            .status();
        assert_eq!(refused, StatusCode::SERVICE_UNAVAILABLE);
        // The first client gives up; a new stream takes the freed slot.
        reader.abort();
        assert!(reader.await.unwrap_err().is_cancelled());
        let held = app.clone().oneshot(stall_chat(true)).await.unwrap();
        assert_eq!(held.status(), StatusCode::OK);
        assert_eq!(
            stall_health(&app).await,
            StatusCode::SERVICE_UNAVAILABLE,
            "an open stream's 200 must not clear a stall mark"
        );
        drop(held);
    }
}
