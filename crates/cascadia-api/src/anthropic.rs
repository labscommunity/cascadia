//! The Anthropic Messages API over the same prompt, queue and engine path as
//! `/v1/chat/completions`. [`cascadia_anthropic`] owns the wire format.

use axum::body::Bytes;
use axum::extract::rejection::{BytesRejection, PathRejection};
use axum::extract::{DefaultBodyLimit, Path, Query, RawQuery, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, post};
use axum::Router;
use cascadia_anthropic::{
    model_info, model_list, parse_count, parse_messages, ApiError, Arguments, Body, Capabilities,
    Features, ListQuery, Model, Reasoning, ReplyEvent, Request, SseEncoder, Stop, Thinking,
    ToolChoice, Turn, Usage, Version, PING,
};
use cascadia_types::{Chunk, FinishReason, GenerationTask};
use futures::stream;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tracing::warn;
use uuid::Uuid;

use crate::stream_shape::{number_after, over_window, LiveStream, UNEXPLAINED_END};
use crate::tool_stream::{whole_calls, CallEvent, ToolCallEmitter};
use crate::{
    admit, chat_task, count_rejected, engine_error_status, generate_in_window,
    record_stream_tokens, spawn_engine_forwarder, sse_response, validate_stop, ApiStats, AppState,
    ChatCompletionRequest, ChatMessage, EngineChunks, FunctionCall, KeepAlive, MarkerFilter,
    PreEngineFailure, Refusal, RequestSlot, StopMatcher, StopSpec, StreamNext, StreamWithPermit,
    Tool, ToolCall, ToolStreamEnd, ToolStreamSplitter,
};

pub(crate) const VERSION_HEADER: &str = "anthropic-version";

/// How long a streamed reply waits for its first chunk before the 200 goes
/// out. A prompt an engine refuses only once it reads it (llama-server) is
/// then still a real 400, which clients recover from.
const FIRST_CHUNK_WAIT: Duration = Duration::from_secs(1);

/// How [`cascadia_engine::EngineError::InvalidConfig`] reads in an error chunk.
const INVALID: &str = "invalid configuration: ";

/// The body limit of these routes, from the server's own. Agents send their
/// whole history on every turn, screenshots included, and an image never
/// reaches the prompt; the text alone is held to `max_prompt_bytes`.
fn body_limit(server: usize) -> usize {
    server.saturating_mul(32).min(32 << 20).max(server)
}

pub(crate) fn router(state: AppState, max_body_bytes: usize) -> Router {
    let state = AppState {
        whole_conversation: true,
        ..state
    };
    Router::new()
        .route("/v1/messages", post(messages).fallback(wrong_method))
        .route(
            "/v1/messages/count_tokens",
            post(count_tokens).fallback(wrong_method),
        )
        .route("/v1/messages/*rest", any(not_served))
        .route("/v1/files", any(no_files))
        .route("/v1/files/*rest", any(no_files))
        // A model id may hold slashes.
        .route("/v1/models/*id", any(get_model))
        .layer(DefaultBodyLimit::max(body_limit(max_body_bytes)))
        .with_state(state)
}

/// A failed request, before it is given its id.
struct Failure {
    error: ApiError,
    pre_engine: bool,
}

impl From<ApiError> for Failure {
    fn from(error: ApiError) -> Self {
        Self {
            error,
            pre_engine: true,
        }
    }
}

impl From<Refusal> for Failure {
    fn from(r: Refusal) -> Self {
        // Clients shorten the conversation on these words, not on a 413.
        let error = if r.status == StatusCode::PAYLOAD_TOO_LARGE {
            ApiError::new(400, format!("prompt is too long: {}", r.message))
        } else {
            ApiError::new(r.status.as_u16(), r.message)
        };
        Self {
            error,
            pre_engine: r.pre_engine,
        }
    }
}

impl Failure {
    /// What an engine said when it failed: a prompt over its window is the
    /// caller's to shorten, anything else is this server's fault.
    fn engine(status: StatusCode, reason: &str) -> Self {
        let error = match over_window(reason) {
            Some(counts) => {
                // The wordings the chat path passes on as they are.
                let max = counts.map(|(max, _)| max).or_else(|| {
                    number_after(reason, "accepts at most ")
                        .or_else(|| number_after(reason, "context budget is "))
                });
                let prompt = number_after(reason, "prompt is ");
                ApiError::prompt_too_long(counts.map(|(_, n)| n).or(prompt), max)
            }
            // The engine refused the request itself (a tool schema llama-server
            // cannot compile): sending it again cannot help.
            None if reason.starts_with(INVALID) => {
                return ApiError::new(400, &reason[INVALID.len()..]).into()
            }
            None => ApiError::new(status.as_u16(), reason),
        };
        Self {
            error,
            pre_engine: false,
        }
    }
}

type Reply<T> = Result<T, Failure>;

fn new_request_id() -> String {
    format!("req_{}", Uuid::new_v4().simple())
}

/// Every reply carries its id in `request-id`, as the SDKs report it.
fn respond(request_id: &str, reply: Reply<Response>) -> Response {
    let mut resp = reply.unwrap_or_else(|failure| {
        let status =
            StatusCode::from_u16(failure.error.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let mut resp = json_response(status, failure.error.body(request_id));
        if failure.pre_engine {
            resp.extensions_mut().insert(PreEngineFailure);
        }
        resp
    });
    if let Ok(id) = HeaderValue::from_str(request_id) {
        resp.headers_mut().insert("request-id", id);
    }
    resp
}

fn json_response(status: StatusCode, body: String) -> Response {
    let json = [(header::CONTENT_TYPE, "application/json")];
    (status, json, body).into_response()
}

fn version(headers: &HeaderMap) -> Result<Version, ApiError> {
    let value = headers.get(VERSION_HEADER);
    Version::from_header(value.map(|v| v.to_str().unwrap_or("?")))
}

/// Asks for a JSON `content-type`, as the chat route does: without it any web
/// page could post here from a visitor's browser.
fn read_body(headers: &HeaderMap, body: Result<Bytes, BytesRejection>) -> Result<Bytes, ApiError> {
    let kind = headers.get(header::CONTENT_TYPE);
    let kind = kind.and_then(|v| v.to_str().ok()).unwrap_or_default();
    let kind = kind.split(';').next().unwrap_or_default().trim();
    if !kind.eq_ignore_ascii_case("application/json") {
        return Err(ApiError::new(
            415,
            "content-type: Input should be 'application/json'",
        ));
    }
    body.map_err(|e| ApiError::new(e.status().as_u16(), e.body_text()))
}

async fn wrong_method() -> Response {
    let error = ApiError::new(405, "Method Not Allowed");
    respond(&new_request_id(), Err(error.into()))
}

/// Message batches, and anything else under `/v1/messages/`.
async fn not_served() -> Response {
    let error = ApiError::new(
        404,
        "Not found: this server has no message batches; send each request to /v1/messages",
    );
    respond(&new_request_id(), Err(error.into()))
}

/// The path is OpenAI's too, whose clients keep getting a plain 404.
async fn no_files(headers: HeaderMap) -> Response {
    if !headers.contains_key(VERSION_HEADER) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let error = ApiError::new(
        404,
        "Not found: this server stores no files; put the text in the message",
    );
    respond(&new_request_id(), Err(error.into()))
}

pub(crate) fn list_models(state: &AppState, headers: &HeaderMap, query: RawQuery) -> Response {
    let list = || {
        version(headers)?;
        let uri = format!("/?{}", query.0.unwrap_or_default());
        let query = uri
            .parse()
            .ok()
            .and_then(|uri| Query::<ListQuery>::try_from_uri(&uri).ok())
            .ok_or_else(|| ApiError::new(400, "the query string is malformed"))?;
        let models: Vec<Model> = std::iter::once(&state.model_id)
            .chain(state.model_aliases.iter())
            .map(|id| model(state, id))
            .collect();
        Ok(model_list(&models, &query)?.to_string())
    };
    let reply = list().map(|body| json_response(StatusCode::OK, body));
    respond(&new_request_id(), reply.map_err(|e: ApiError| e.into()))
}

async fn get_model(
    State(state): State<AppState>,
    id: Result<Path<String>, PathRejection>,
    method: Method,
    headers: HeaderMap,
) -> Response {
    if !headers.contains_key(VERSION_HEADER) {
        // OpenAI clients found no such route before.
        return StatusCode::NOT_FOUND.into_response();
    }
    let Ok(Path(id)) = id else {
        let error = ApiError::new(404, "Not Found");
        return respond(&new_request_id(), Err(error.into()));
    };
    if !matches!(method, Method::GET | Method::HEAD) {
        return ([(header::ALLOW, "GET,HEAD")], wrong_method().await).into_response();
    }
    let reply = version(&headers)
        .and_then(|_| check_model(&state, &id))
        .map(|()| json_response(StatusCode::OK, model_info(&model(&state, &id)).to_string()));
    respond(&new_request_id(), reply.map_err(Failure::from))
}

fn model(state: &AppState, id: &str) -> Model {
    let display_name = if id == state.model_id {
        id.to_owned()
    } else {
        format!("{} ({id})", state.model_id)
    };
    Model {
        id: id.to_owned(),
        display_name,
        created_at: "1970-01-01T00:00:00Z".into(),
        window: state.generation_defaults.context_window,
        capabilities: Capabilities {
            thinking: state.thinks,
            effort: state.thinks && state.effort_words,
            ..Capabilities::default()
        },
    }
}

/// Refuses a name this server does not serve: answering as another model
/// would hide a client left on its default `claude-*` name.
fn check_model(state: &AppState, name: &str) -> Result<(), ApiError> {
    if name == state.model_id || state.model_aliases.iter().any(|a| a == name) {
        Ok(())
    } else {
        count_rejected("model_not_found");
        Err(ApiError::model_not_found(name))
    }
}

fn features(state: &AppState) -> Features {
    Features {
        forced_tool_choice: state.forces_tool_calls,
        json_schema: false,
    }
}

/// Refuses more text than the server takes before a template renders it.
fn check_size(state: &AppState, r: &Request) -> Result<(), ApiError> {
    let turns = r.turns.iter().map(|turn| match turn {
        Turn::System(text) | Turn::User(text) | Turn::ToolResult { text, .. } => text.len(),
        Turn::Assistant { text, calls, .. } => {
            text.len() + calls.iter().map(|c| c.input.len()).sum::<usize>()
        }
    });
    let bytes = turns.sum::<usize>() + r.tools.iter().map(|t| t.schema.len()).sum::<usize>();
    if bytes <= state.max_prompt_bytes {
        return Ok(());
    }
    count_rejected("prompt_too_large");
    Err(ApiError::new(
        400,
        format!(
            "prompt is too long: {bytes} bytes of text; max allowed is {} (max_prompt_bytes)",
            state.max_prompt_bytes
        ),
    ))
}

/// The same request in the form the chat path takes.
fn chat_request(state: &AppState, r: Request) -> Result<ChatCompletionRequest, ApiError> {
    let message = |role: &str, content: String| ChatMessage {
        role: role.into(),
        content,
        name: None,
        tool_calls: None,
        tool_call_id: None,
    };
    let messages = r
        .turns
        .into_iter()
        .map(|turn| match turn {
            Turn::System(text) => message("system", text),
            Turn::User(text) => message("user", text),
            Turn::Assistant {
                mut text,
                thinking,
                calls,
            } => {
                // The template decides which turns still show their reasoning.
                if state.reads_past_reasoning && !thinking.is_empty() {
                    text = format!("<think>\n{thinking}\n</think>\n\n{text}");
                }
                let calls: Vec<_> = calls
                    .into_iter()
                    .map(|c| ToolCall {
                        id: c.id,
                        r#type: "function".into(),
                        function: FunctionCall {
                            name: c.name,
                            arguments: c.input,
                        },
                    })
                    .collect();
                ChatMessage {
                    tool_calls: (!calls.is_empty()).then_some(calls),
                    ..message("assistant", text)
                }
            }
            Turn::ToolResult { id, name, text } => ChatMessage {
                name: Some(name),
                tool_call_id: Some(id),
                ..message("tool", text)
            },
        })
        .collect();
    // Tools that may not be called are not shown: a model that sees them can
    // still write a call.
    let shown = if r.tool_choice == ToolChoice::None {
        Vec::new()
    } else {
        r.tools
    };
    let tools: Vec<_> = shown
        .into_iter()
        .map(|t| {
            let mut function = serde_json::json!({
                "name": t.name,
                "parameters": serde_json::from_str::<serde_json::Value>(&t.schema)
                    .unwrap_or_default(),
            });
            if let Some(d) = t.description {
                function["description"] = d.into();
            }
            Tool {
                r#type: "function".into(),
                function,
            }
        })
        .collect();
    let tool_choice = match r.tool_choice {
        ToolChoice::Auto | ToolChoice::None => None,
        ToolChoice::Any => Some("required".into()),
        ToolChoice::Tool(name) => {
            Some(serde_json::json!({"type": "function", "function": {"name": name}}))
        }
    };
    let req = ChatCompletionRequest {
        model: state.model_id.clone(),
        messages,
        max_tokens: Some(r.max_tokens),
        max_completion_tokens: None,
        temperature: r.temperature,
        top_p: r.top_p,
        top_k: r.top_k,
        seed: None,
        stop: (!r.stop_sequences.is_empty()).then_some(StopSpec::Multiple(r.stop_sequences)),
        frequency_penalty: None,
        presence_penalty: None,
        logprobs: false,
        top_logprobs: None,
        stream: r.stream,
        stream_options: None,
        // A model that marks its reasoning some other way (Gemma 4) would
        // write it into the answer.
        enable_thinking: Some(r.thinking != Thinking::Off && state.can_think()),
        // An effort would switch reasoning back on in some templates.
        reasoning_effort: r.effort.filter(|_| r.thinking != Thinking::Off),
        chat_template_kwargs: None,
        tools: (!tools.is_empty()).then_some(tools),
        tool_choice,
        functions: None,
        function_call: None,
        legacy_functions: false,
    };
    validate_stop(req.stop.as_ref()).map_err(|e| ApiError::field("stop_sequences", e))?;
    Ok(req)
}

/// The engine task of `req`. A template that refuses the effort word is asked
/// again without it: the word is a hint, and agents send one to every model.
fn engine_task(
    state: &AppState,
    req: &mut ChatCompletionRequest,
    id: &str,
) -> Result<GenerationTask, Refusal> {
    let task = chat_task(state, req, id.to_owned());
    match task {
        Err(r) if r.status == StatusCode::BAD_REQUEST && req.reasoning_effort.is_some() => {
            req.reasoning_effort = None;
            chat_task(state, req, id.to_owned())
        }
        task => task,
    }
}

async fn count_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let reply = count(&state, &headers, body).await;
    respond(&new_request_id(), reply)
}

async fn count(
    state: &AppState,
    headers: &HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Reply<Response> {
    let request = parse_count(&read_body(headers, body)?, version(headers)?)?;
    check_model(state, &request.model)?;
    check_size(state, &request)?;
    // Clients that get a 404 here estimate the count themselves.
    let cannot = || {
        ApiError::new(
            404,
            "Not found: this engine cannot count a prompt's tokens without running it",
        )
    };
    let counter = state.runner.prompt_counter().ok_or_else(cannot)?;
    let mut req = chat_request(state, request)?;
    let task = engine_task(state, &mut req, &new_request_id())?;
    // llama-server compiles the tools' grammar here too.
    let permit = state
        .count_permits
        .clone()
        .try_acquire_owned()
        .map_err(|_| {
            count_rejected("capacity");
            ApiError::new(
                503,
                "engine at capacity; retry after current requests complete",
            )
        })?;
    let count = move || {
        let _permit = permit;
        counter(&task)
    };
    let tokens = tokio::task::spawn_blocking(count)
        .await
        .map_err(|e| ApiError::new(500, format!("counting failed: {e}")))?
        .map_err(|e| Failure {
            pre_engine: true,
            ..Failure::engine(engine_error_status(&e), &e.to_string())
        })?
        .ok_or_else(cannot)?;
    let body = serde_json::json!({ "input_tokens": tokens }).to_string();
    Ok(json_response(StatusCode::OK, body))
}

async fn messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let request_id = new_request_id();
    let reply = create(state, &headers, body, &request_id).await;
    respond(&request_id, reply)
}

async fn create(
    state: AppState,
    headers: &HeaderMap,
    body: Result<Bytes, BytesRejection>,
    request_id: &str,
) -> Reply<Response> {
    let parsed = read_body(headers, body)
        .and_then(|body| parse_messages(&body, version(headers)?))
        .and_then(|r| r.check(features(&state)).map(|()| r));
    let request = parsed.inspect_err(|_| count_rejected("invalid_request"))?;
    check_model(&state, &request.model)?;
    check_size(&state, &request)?;
    let single_call = request.single_call;
    let max_tokens = request.max_tokens;
    let thinking = request.thinking;
    let arguments = Arguments::new(&request.tools);
    let mut req =
        chat_request(&state, request).inspect_err(|_| count_rejected("invalid_request"))?;
    let id = format!("msg_{}", Uuid::new_v4().simple());
    let mut task = engine_task(&state, &mut req, &id)?;
    let mut answer = Answer::new(&state, &task, thinking, single_call, max_tokens);
    if state.engine_applies_template || state.thinking_applies(task.enable_thinking) {
        // The match is made here only: llama-server does not say which
        // sequence it was, and other engines would also match in the reasoning.
        task.sampling.stop.clear();
    }
    let (permit, inflight) = admit(&state)?;
    let engine_failed =
        |e: cascadia_engine::EngineError| Failure::engine(engine_error_status(&e), &e.to_string());
    // Before the engine takes it: a cancel can arrive while it waits its turn.
    let live = state.live_streams.register(&id);
    let stream = generate_in_window(&state, task)
        .await
        .map_err(engine_failed)?;
    let forward = |s| spawn_engine_forwarder(id.clone(), state.runner.clone(), s);

    if !req.stream {
        let _slot = RequestSlot {
            _permit: permit,
            _inflight: inflight,
        };
        let mut chunks = forward(StreamWithPermit::without_slot(stream));
        let mut body = Body::new(arguments);
        let mut events = Vec::new();
        let (stop, early) = loop {
            let Some(chunk) = chunks.recv().await else {
                if live.cancelled() {
                    let stop = answer.cancelled(&mut events);
                    events.drain(..).for_each(|e| body.push(e));
                    break (stop, None);
                }
                return Err(Failure::engine(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    UNEXPLAINED_END,
                ));
            };
            if let Some(reason) = &chunk.error {
                warn!(task = %id, reason = %reason, "engine failed task");
                let failure = Failure::engine(StatusCode::INTERNAL_SERVER_ERROR, reason);
                chunks.close(None).await;
                return Err(failure);
            }
            let stop = answer.push(&chunk, &state.stats, &mut events);
            events.drain(..).for_each(|e| body.push(e));
            if let Some(stop) = stop {
                break (stop, (!chunk.is_final).then_some(FinishReason::Stop));
            }
        };
        chunks.close(early).await;
        let usage = answer.usage();
        let message = body.finish(&id, &req.model, &stop, usage, Default::default());
        return Ok(json_response(StatusCode::OK, message.to_string()));
    }

    let mut chunks = forward(StreamWithPermit::with_slot(stream, permit, inflight));
    let first = async {
        loop {
            match chunks.recv().await {
                Some(chunk) if chunk.is_progress() => {}
                other => break other,
            }
        }
    };
    let first = tokio::time::timeout(FIRST_CHUNK_WAIT, first).await;
    let first = match first {
        Ok(None) if !live.cancelled() => {
            return Err(Failure::engine(
                StatusCode::INTERNAL_SERVER_ERROR,
                UNEXPLAINED_END,
            ))
        }
        Ok(Some(chunk)) => {
            if let Some(reason) = &chunk.error {
                warn!(task = %id, reason = %reason, "engine failed task");
                return Err(Failure::engine(StatusCode::INTERNAL_SERVER_ERROR, reason));
            }
            Some(chunk)
        }
        Ok(None) | Err(_) => None,
    };
    let mut head = String::new();
    let sse = SseEncoder::new(arguments);
    sse.start(&mut head, &id, &req.model);
    let body = MessageStream {
        head: Some(head),
        first,
        chunks: Some(chunks),
        keepalive: KeepAlive::new(state.sse_keepalive),
        answer,
        sse,
        stats: state.stats.clone(),
        live,
        request_id: request_id.to_owned(),
        id,
    };
    Ok(sse_response(stream::unfold(body, |mut s| async move {
        let frame = s.next_frame().await?;
        s.keepalive.sent();
        Some((bytes::Bytes::from(frame), s))
    })))
}

/// Reads a reply's engine chunks into [`ReplyEvent`]s. The stream and the
/// whole message are both built from these, so they cannot disagree.
struct Answer {
    marker: Option<MarkerFilter>,
    reasoning: Reasoning,
    thinking: Thinking,
    stop: StopMatcher,
    /// `None` when the model was offered no tools.
    calls: Option<(ToolStreamSplitter, ToolCallEmitter)>,
    /// `disable_parallel_tool_use`: only the first call is sent.
    single_call: bool,
    /// The request's own limit, before the context window bounds it.
    max_tokens: u32,
    window: Option<u32>,
    prompt: Option<u32>,
    /// The part of `prompt` the engine read from a cache.
    cached: Option<u32>,
    output: AtomicU32,
}

impl Answer {
    fn new(
        state: &AppState,
        task: &GenerationTask,
        thinking: Thinking,
        single_call: bool,
        max_tokens: u32,
    ) -> Self {
        let calls = task.tools.is_some().then(|| {
            (
                ToolStreamSplitter::new(false).exact(),
                ToolCallEmitter::new(single_call).exact(),
            )
        });
        // llama-server's grammar for a forced call lets the model write up to a
        // `</think>` first, also when the request turned reasoning off.
        let forced = task.tool_choice.is_some()
            && thinking == Thinking::Off
            && state.engine_applies_template;
        let reasoning = if forced {
            Reasoning::before_forced_call()
        } else {
            // Without a template of ours, `prompt` is the user's own text.
            let rendered = state.chat_env.is_some() && !state.engine_applies_template;
            Reasoning::new(rendered && Reasoning::opened_by(&task.prompt))
        };
        Self {
            marker: state.marker_dialect.clone().map(MarkerFilter::new),
            reasoning,
            thinking,
            stop: StopMatcher::new(&task.sampling.stop),
            calls,
            single_call,
            max_tokens,
            window: state.generation_defaults.context_window,
            prompt: None,
            cached: None,
            output: AtomicU32::new(0),
        }
    }

    fn usage(&self) -> Usage {
        Usage {
            prompt: self.prompt.unwrap_or(0),
            output: self.output.load(Ordering::Relaxed),
            cached: self.cached,
        }
    }

    /// Adds what `chunk` lets out to `events`. `Some` ends the reply: the
    /// engine finished, or a stop sequence matched.
    fn push(
        &mut self,
        chunk: &Chunk,
        stats: &ApiStats,
        events: &mut Vec<ReplyEvent>,
    ) -> Option<Stop> {
        if chunk.is_progress() {
            return None;
        }
        record_stream_tokens(chunk, stats, &self.output);
        if let Some(n) = chunk.prompt_tokens {
            self.prompt = Some(n);
        }
        self.cached = chunk.warm_prefix.or(self.cached);
        let translated = self.marker.as_mut().map(|f| {
            let mut t = f.feed(chunk);
            if chunk.is_final {
                t.push_str(&f.finish());
            }
            t
        });
        let mut split = self
            .reasoning
            .push(translated.as_deref().unwrap_or(&chunk.text));
        if chunk.is_final {
            let done = !matches!(chunk.finish_reason, Some(FinishReason::Length));
            let rest = self.reasoning.finish(done);
            split.thinking.push_str(&rest.thinking);
            split.answer.push_str(&rest.answer);
        }
        self.think(split.thinking, events);
        let answer = split.answer;
        let mut text = self.stop.push(&answer);
        if let Some(sequence) = self.stop.matched.take() {
            return Some(self.finish(&text, Stop::Sequence(sequence), events));
        }
        if !chunk.is_final {
            self.text(&text, events);
            return None;
        }
        text.push_str(&self.stop.finish());
        let stop = match chunk.finish_reason {
            Some(FinishReason::Length) => {
                // Not judged by the output count: some engines report fewer
                // tokens than they generated.
                let room = self
                    .window
                    .map(|w| w.saturating_sub(self.prompt.unwrap_or(0)));
                match room {
                    Some(room) if room < self.max_tokens => Stop::ContextWindow,
                    _ => Stop::MaxTokens,
                }
            }
            _ => Stop::EndTurn,
        };
        Some(self.finish(&text, stop, events))
    }

    /// Reasoning the client did not ask for is left out.
    fn think(&self, thinking: String, events: &mut Vec<ReplyEvent>) {
        let Thinking::On { hide } = self.thinking else {
            return;
        };
        if !thinking.is_empty() {
            let shown = if hide { String::new() } else { thinking };
            events.push(ReplyEvent::Thinking(shown));
        }
    }

    fn text(&mut self, text: &str, events: &mut Vec<ReplyEvent>) {
        match &mut self.calls {
            None => push_text(events, text),
            Some((splitter, calls)) => {
                push_text(events, splitter.feed(text));
                push_calls(events, calls.advance(splitter.text(), splitter.scan_from()));
            }
        }
    }

    /// Ends the reply on its last `text`.
    fn finish(&mut self, text: &str, stop: Stop, events: &mut Vec<ReplyEvent>) -> Stop {
        self.text(text, events);
        let Some((splitter, calls)) = &mut self.calls else {
            return stop;
        };
        let called = if calls.started() {
            push_calls(events, calls.finish(splitter.text(), splitter.scan_from()));
            true
        } else {
            match splitter.finish("") {
                ToolStreamEnd::Content(text) => {
                    push_text(events, text);
                    false
                }
                ToolStreamEnd::ToolCalls { content, calls } => {
                    push_text(events, content);
                    push_calls(events, whole_calls(calls, self.single_call));
                    true
                }
            }
        };
        let limited = matches!(stop, Stop::MaxTokens | Stop::ContextWindow);
        // A call the model closed with its arguments still open goes to the
        // client too: the tool's error is what makes the model try again.
        if called && !limited && !calls.inside_arguments() {
            Stop::ToolUse
        } else {
            stop
        }
    }

    /// Ends a reply whose engine stream was cancelled.
    fn cancelled(&mut self, events: &mut Vec<ReplyEvent>) -> Stop {
        let rest = self.reasoning.finish(false);
        self.think(rest.thinking, events);
        let mut held = rest.answer;
        held.insert_str(0, &self.stop.finish());
        self.finish(&held, Stop::EndTurn, events)
    }
}

fn push_text(events: &mut Vec<ReplyEvent>, text: &str) {
    if !text.is_empty() {
        events.push(ReplyEvent::Text(text.to_owned()));
    }
}

fn push_calls(events: &mut Vec<ReplyEvent>, calls: Vec<CallEvent>) {
    events.extend(calls.into_iter().map(|call| match call {
        CallEvent::Header { id, name, .. } => ReplyEvent::Tool { id, name },
        CallEvent::Arguments { fragment, .. } => ReplyEvent::Input(fragment),
    }));
}

/// Body state of a streamed message. Owns the request's slot through
/// `chunks`, so dropping the body (a client disconnect) frees it and cancels
/// the engine task.
struct MessageStream {
    /// `message_start`, until it is sent.
    head: Option<String>,
    /// The chunk read before the 200 went out.
    first: Option<Chunk>,
    /// `None` once the reply has ended.
    chunks: Option<EngineChunks>,
    keepalive: KeepAlive,
    answer: Answer,
    sse: SseEncoder,
    stats: Arc<ApiStats>,
    live: LiveStream,
    request_id: String,
    id: String,
}

impl MessageStream {
    /// The next events to send together; `None` once the stream is over.
    async fn next_frame(&mut self) -> Option<String> {
        if let Some(head) = self.head.take() {
            return Some(head);
        }
        let mut out = String::new();
        while self.chunks.is_some() {
            let chunk = match self.first.take() {
                Some(chunk) => Some(chunk),
                None => match self.keepalive.next(self.chunks.as_mut()).await {
                    StreamNext::Idle => return Some(PING.into()),
                    StreamNext::Chunk(chunk) => chunk,
                },
            };
            let mut events = Vec::new();
            let stop = match &chunk {
                None if self.live.cancelled() => Some(self.answer.cancelled(&mut events)),
                None => {
                    self.fail(&mut out, UNEXPLAINED_END);
                    return Some(out);
                }
                Some(Chunk {
                    error: Some(reason),
                    ..
                }) => {
                    self.fail(&mut out, reason);
                    return Some(out);
                }
                Some(chunk) => self.answer.push(chunk, &self.stats, &mut events),
            };
            for event in &events {
                self.sse.push(&mut out, event);
            }
            if let Some(stop) = stop {
                let usage = self.answer.usage();
                self.sse.finish(&mut out, &stop, usage, Default::default());
                if let Some(chunks) = self.chunks.take() {
                    if chunk.is_some_and(|c| !c.is_final) {
                        chunks.finish_early(FinishReason::Stop);
                    }
                }
            }
            // Lets the body sink send this frame before the next step runs
            // (see `stream_completion`).
            tokio::task::yield_now().await;
            if !out.is_empty() {
                return Some(out);
            }
        }
        None
    }

    /// The 200 is out, so a failure is an `error` event and the end.
    fn fail(&mut self, out: &mut String, reason: &str) {
        warn!(task = %self.id, reason = %reason, "engine failed task mid-stream");
        let failure = Failure::engine(StatusCode::INTERNAL_SERVER_ERROR, reason);
        SseEncoder::error(out, &failure.error, &self.request_id);
        self.chunks = None;
    }
}

#[cfg(test)]
mod tests;
