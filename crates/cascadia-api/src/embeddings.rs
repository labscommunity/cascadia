//! `POST /v1/embeddings` in OpenAI's format, on an engine that serves embeddings
//! ([`crate::Config::embeddings`]).

use axum::body::{Body, Bytes};
use axum::extract::{FromRequest, Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine as _;
use cascadia_types::GenerationTask;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use std::sync::atomic::Ordering;
use tracing::warn;
use uuid::Uuid;

use crate::decisions::openai_envelope;
use crate::{
    classify_chunk_error, count_engine_error, count_rejected, AppState, InFlightGuard,
    PreEngineFailure,
};

/// OpenAI's own cap on texts per request.
const MAX_INPUTS: usize = 2048;
/// Texts per engine task: a long list never holds the engine, or its stall
/// limit, for the whole request.
const TEXTS_PER_TASK: usize = 32;
/// Bytes per engine task, for long texts. One text alone may hold more.
const BYTES_PER_TASK: usize = 64 * 1024;
/// Body limit of this route when the server's own is lower: SDKs send
/// documents in lists (LangChain: 1000 at a time), well over the 1 MiB default.
pub(crate) const MIN_BODY_LIMIT: usize = 8 * 1024 * 1024;

#[derive(Deserialize)]
pub(crate) struct EmbeddingRequest {
    #[serde(default)]
    model: Option<String>,
    input: Input,
    #[serde(default)]
    encoding_format: Option<EncodingFormat>,
    #[serde(default)]
    dimensions: Option<usize>,
}

#[derive(Clone, Copy, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum EncodingFormat {
    Float,
    Base64,
}

#[derive(Deserialize)]
#[serde(
    untagged,
    expecting = "`input` must be a string, an array of strings, an array of token ids, or an array of token id arrays"
)]
enum Input {
    Text(String),
    Texts(Vec<String>),
    Tokens(Vec<u32>),
    TokenLists(Vec<Vec<u32>>),
}

impl Input {
    /// The texts to embed. Token ids are read as `cl100k_base`, the encoding of
    /// OpenAI's embedding models: LangChain sends its text that way whatever
    /// model is served, so the model's own vocabulary would misread it.
    fn into_texts(self) -> Result<Vec<String>, String> {
        let texts = match self {
            Input::Text(text) => vec![text],
            Input::Texts(texts) => texts,
            // `[]` parses as `Texts`, so this list is never empty.
            Input::Tokens(ids) => decode(&[ids])?,
            Input::TokenLists(lists) => decode(&lists)?,
        };
        if texts.is_empty() || texts.iter().any(String::is_empty) {
            return Err("`input` cannot be empty or hold an empty string".into());
        }
        if texts.len() > MAX_INPUTS {
            return Err(format!(
                "`input` holds {} texts; at most {MAX_INPUTS} are allowed",
                texts.len()
            ));
        }
        Ok(texts)
    }
}

fn decode(lists: &[Vec<u32>]) -> Result<Vec<String>, String> {
    // One id can stand for 128 bytes, so ids can hold far more text than the body.
    let mut room = MIN_BODY_LIMIT;
    let mut texts = Vec::with_capacity(lists.len());
    for ids in lists {
        let mut bytes = Vec::new();
        for id in ids {
            let piece = tiktoken_rs::cl100k_base_singleton()
                .decode_bytes(&[*id])
                .map_err(|_| "`input` holds a token id that is not in cl100k_base".to_string())?;
            room = room.checked_sub(piece.len()).ok_or_else(|| {
                format!(
                    "the token ids in `input` stand for more than {MIN_BODY_LIMIT} bytes of text"
                )
            })?;
            bytes.extend(piece);
        }
        texts.push(String::from_utf8_lossy(&bytes).into_owned());
    }
    Ok(texts)
}

fn error(
    status: StatusCode,
    kind: &str,
    message: impl Into<String>,
    param: Option<&str>,
    code: Option<&str>,
) -> Response {
    let (status, mut body) = openai_envelope(status, kind, message.into());
    body["error"]["param"] = param.into();
    body["error"]["code"] = code.into();
    (status, Json(body)).into_response()
}

fn bad_request(message: impl Into<String>, param: Option<&str>) -> Response {
    count_rejected("invalid_request");
    error(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        message,
        param,
        None,
    )
}

/// The answer to a completion request on an embedding model. The engine would
/// fail it, and that failure would mark the server unhealthy.
pub(crate) fn no_completions() -> Response {
    bad_request(
        "This model only serves embeddings; use /v1/embeddings.",
        Some("model"),
    )
}

/// `texts` cut into engine tasks, in order.
fn tasks(mut texts: &[String]) -> impl Iterator<Item = &[String]> {
    std::iter::from_fn(move || {
        let mut bytes = 0;
        let fits = texts.iter().take(TEXTS_PER_TASK).take_while(|t| {
            bytes += t.len();
            bytes <= BYTES_PER_TASK
        });
        let (task, rest) = texts.split_at(fits.count().max(1).min(texts.len()));
        texts = rest;
        (!task.is_empty()).then_some(task)
    })
}

#[derive(Serialize)]
struct EmbeddingObject {
    object: &'static str,
    index: usize,
    embedding: Vector,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Vector {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct EmbeddingList {
    object: &'static str,
    data: Vec<EmbeddingObject>,
    model: String,
    usage: serde_json::Value,
}

pub(crate) async fn create(State(state): State<AppState>, request: Request) -> Response {
    if !state.embeddings {
        count_rejected("invalid_request");
        return error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "This model does not serve embeddings. Serve an embedding model with \
             --embeddings (engine ov-genai or sycl-llama).",
            Some("model"),
            None,
        );
    }
    // Read before the permit, so a slow sender holds none, and parsed after it,
    // since a parsed body takes many times its size.
    let (parts, body) = request.into_parts();
    let request = Request::from_parts(parts.clone(), body);
    let body = match Bytes::from_request(request, &()).await {
        Ok(body) => body,
        Err(r) if r.status() == StatusCode::PAYLOAD_TOO_LARGE => {
            count_rejected("prompt_too_large");
            return error(
                r.status(),
                "invalid_request_error",
                r.body_text(),
                None,
                None,
            );
        }
        Err(r) => return bad_request(r.body_text(), None),
    };
    let Ok(_permit) = state.permits.clone().try_acquire_owned() else {
        count_rejected("capacity");
        let mut resp = error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "engine at capacity; retry after current requests complete",
            None,
            None,
        );
        resp.extensions_mut().insert(PreEngineFailure);
        return resp;
    };
    let request = Request::from_parts(parts, Body::from(body));
    let req = match Json::<EmbeddingRequest>::from_request(request, &()).await {
        Ok(Json(req)) => req,
        Err(r) => return bad_request(r.body_text(), None),
    };
    let texts = match req.input.into_texts() {
        Ok(texts) => texts,
        Err(message) => return bad_request(message, Some("input")),
    };

    state.stats.requests_total.fetch_add(1, Ordering::Relaxed);
    let _inflight = InFlightGuard::new(state.stats.clone());

    let mut vectors = Vec::with_capacity(texts.len());
    let mut prompt_tokens = 0u32;
    for batch in tasks(&texts) {
        let (embedded, tokens) = match embed(&state, batch).await {
            Ok(done) => done,
            Err(resp) => return resp,
        };
        // A model has one size; shortening its vectors is only sound for
        // models trained for it, which nothing here can tell.
        if let (Some(want), Some(got)) = (req.dimensions, embedded.first().map(Vec::len)) {
            if want != got {
                return bad_request(
                    format!(
                        "this model's embeddings have {got} dimensions; it cannot return {want}"
                    ),
                    Some("dimensions"),
                );
            }
        }
        vectors.extend(embedded);
        prompt_tokens += tokens;
    }

    let base64 = req.encoding_format == Some(EncodingFormat::Base64);
    let data = vectors.into_iter().enumerate();
    let data = data.map(|(index, v)| EmbeddingObject {
        object: "embedding",
        index,
        embedding: if base64 {
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            Vector::Base64(base64::engine::general_purpose::STANDARD.encode(bytes))
        } else {
            Vector::Float(v)
        },
    });
    Json(EmbeddingList {
        object: "list",
        data: data.collect(),
        model: req.model.unwrap_or(state.model_id),
        usage: serde_json::json!({"prompt_tokens": prompt_tokens, "total_tokens": prompt_tokens}),
    })
    .into_response()
}

/// The 400 for an engine error that is the input's fault; `None` for the engine's own.
fn refused(reason: &str) -> Option<Response> {
    let e = classify_chunk_error(reason, "input");
    if e.code.is_some() {
        count_rejected("prompt_over_window");
        return Some(error(
            StatusCode::BAD_REQUEST,
            e.kind,
            e.message,
            e.param,
            e.code,
        ));
    }
    // The engine refused the request itself (`EngineError::InvalidConfig`).
    let (_, refusal) = reason.split_once("invalid configuration: ")?;
    Some(bad_request(refusal, Some("input")))
}

/// One engine task: the vectors of `texts`, in order, and their prompt tokens.
async fn embed(state: &AppState, texts: &[String]) -> Result<(Vec<Vec<f32>>, u32), Response> {
    let failed = |reason: &str| {
        warn!(reason, "embedding failed");
        error(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "the engine failed to embed the input",
            None,
            None,
        )
    };
    let mut task = GenerationTask::new(format!("embd-{}", Uuid::new_v4().simple()), "");
    task.embedding = Some(texts.to_vec());
    // Dropping the stream (the client is gone) cancels the task.
    let mut chunks = state.runner.generate_async(task).await.map_err(|e| {
        let reason = e.to_string();
        refused(&reason).unwrap_or_else(|| {
            count_engine_error(&e);
            failed(&reason)
        })
    })?;
    while let Some(chunk) = chunks.next().await {
        if let Some(reason) = &chunk.error {
            return Err(refused(reason).unwrap_or_else(|| failed(reason)));
        }
        if chunk.is_final {
            let usable = |v: &[Vec<f32>]| {
                v.len() == texts.len() && v.iter().flatten().all(|x| x.is_finite())
            };
            return match chunk.embeddings {
                Some(v) if usable(&v) => Ok((v, chunk.prompt_tokens.unwrap_or(0))),
                _ => Err(failed("the engine returned no usable embeddings")),
            };
        }
    }
    Err(failed("the engine ended without a reply"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{make_router_with_config, Config};
    use axum::body::{to_bytes, Body};
    use axum::http::Request;
    use cascadia_engine_mock::MockBuilder;
    use cascadia_runner::Runner;
    use cascadia_types::{PeerLayout, ShardSpec};
    use serde_json::{json, Value};
    use std::sync::Arc;
    use tower::ServiceExt;

    /// Posts to a server whose mock engine embeds a text as `[byte length, 1]`
    /// and counts its words as tokens.
    async fn post(embeddings: bool, body: Value) -> (StatusCode, Value) {
        post_to("/v1/embeddings", embeddings, body).await
    }

    async fn app(embeddings: bool) -> axum::Router {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("mock-model", "CPU"),
            )
            .await
            .unwrap();
        let cfg = Config {
            embeddings,
            ..Config::default()
        };
        make_router_with_config(Arc::new(runner), "mock-model", cfg)
    }

    async fn post_to(path: &str, embeddings: bool, body: Value) -> (StatusCode, Value) {
        let request = Request::post(path).header("content-type", "application/json");
        let request = request.body(Body::from(body.to_string())).unwrap();
        send(&app(embeddings).await, request).await
    }

    async fn send(app: &axum::Router, request: Request<Body>) -> (StatusCode, Value) {
        let resp = app.clone().oneshot(request).await.unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap())
    }

    fn vectors(v: &Value) -> Vec<Value> {
        let data = v["data"].as_array().unwrap();
        data.iter().map(|d| d["embedding"].clone()).collect()
    }

    #[tokio::test]
    async fn answers_in_openai_format_in_input_order() {
        let (status, v) = post(true, json!({"model": "m", "input": ["a bc", "x"]})).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(
            v,
            json!({
                "object": "list",
                "model": "m",
                "data": [
                    {"object": "embedding", "index": 0, "embedding": [4.0, 1.0]},
                    {"object": "embedding", "index": 1, "embedding": [1.0, 1.0]},
                ],
                "usage": {"prompt_tokens": 3, "total_tokens": 3},
            })
        );
        let (_, v) = post(true, json!({"input": "abc"})).await;
        assert_eq!(vectors(&v), [json!([3.0, 1.0])]);
        assert_eq!(v["model"], "mock-model");
    }

    /// What LangChain sends by default: cl100k_base ids of the text.
    #[tokio::test]
    async fn token_ids_are_embedded_as_the_text_they_encode() {
        let ids = tiktoken_rs::cl100k_base_singleton().encode_ordinary("hello wide world");
        for input in [json!(ids), json!([ids])] {
            let (status, v) = post(true, json!({"input": input})).await;
            assert_eq!(status, StatusCode::OK, "{v}");
            assert_eq!(vectors(&v), [json!([16.0, 1.0])]);
            assert_eq!(v["usage"]["prompt_tokens"], 3);
        }
    }

    #[tokio::test]
    async fn base64_is_little_endian_f32() {
        let (_, v) = post(true, json!({"input": "abc", "encoding_format": "base64"})).await;
        // [3.0f32, 1.0f32]
        assert_eq!(vectors(&v), [json!("AABAQAAAgD8=")]);
    }

    /// Longer than one engine task, and over the server's 1 MiB body default.
    #[tokio::test]
    async fn a_long_list_keeps_its_order_and_fits_the_body_limit() {
        let texts: Vec<String> = (1..=1000).map(|i| "x".repeat(1200 + i)).collect();
        let (status, v) = post(true, json!({"input": texts})).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        for (i, vector) in vectors(&v).iter().enumerate() {
            assert_eq!(vector[0], (1201 + i) as f64);
            assert_eq!(v["data"][i]["index"], i);
        }
        assert_eq!(v["usage"]["prompt_tokens"], 1000);
    }

    #[tokio::test]
    async fn bad_requests_are_openai_400s() {
        let spaces = tiktoken_rs::cl100k_base_singleton().encode_ordinary(&" ".repeat(128));
        assert_eq!(spaces.len(), 1);
        for (body, param, says) in [
            (json!({"input": ""}), json!("input"), "cannot be empty"),
            (json!({"input": []}), json!("input"), "cannot be empty"),
            (
                json!({"input": ["a", ""]}),
                json!("input"),
                "cannot be empty",
            ),
            (json!({"input": [[]]}), json!("input"), "cannot be empty"),
            (
                json!({"input": vec!["a"; 2049]}),
                json!("input"),
                "at most 2048",
            ),
            (
                json!({"input": [4000000000u32]}),
                json!("input"),
                "cl100k_base",
            ),
            // 128 spaces are one id.
            (
                json!({"input": vec![spaces[0]; 70_000]}),
                json!("input"),
                "bytes of text",
            ),
            (
                json!({"input": {"text": "a"}}),
                json!(null),
                "must be a string",
            ),
            (
                json!({"input": "a", "encoding_format": "hex"}),
                json!(null),
                "hex",
            ),
            (
                json!({"input": "a", "dimensions": 1}),
                json!("dimensions"),
                "have 2 dimensions",
            ),
        ] {
            let (_, v) = post(true, body.clone()).await;
            assert_eq!(v["error"]["type"], "invalid_request_error", "{body}: {v}");
            assert_eq!(v["error"]["param"], param, "{body}: {v}");
            let message = v["error"]["message"].as_str().unwrap();
            assert!(message.contains(says), "{body}: {message}");
        }
        let (status, _) = post(true, json!({"input": "a", "dimensions": 2})).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn a_model_that_generates_text_says_how_to_serve_embeddings() {
        let (status, v) = post(false, json!({"input": "a"})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(v["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--embeddings"));
    }

    /// Only an embedding server reads past its own body limit.
    #[tokio::test]
    async fn the_larger_body_limit_needs_an_embedding_model() {
        let body = || json!({"input": "x".repeat(MIN_BODY_LIMIT / 2)});
        let (status, _) = post(true, body()).await;
        assert_eq!(status, StatusCode::OK);
        let request = Request::post("/v1/embeddings").header("content-type", "application/json");
        let (sent, unread) = futures::channel::mpsc::unbounded::<Result<Bytes, std::io::Error>>();
        // Answered while the client still holds the body open.
        let request = request.body(Body::from_stream(unread)).unwrap();
        let app = app(false).await;
        let answer = send(&app, request);
        let answer = tokio::time::timeout(std::time::Duration::from_secs(10), answer).await;
        let (status, v) = answer.expect("answered without the body");
        assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
        drop(sent);
    }

    #[tokio::test]
    async fn the_body_must_be_json_by_its_header() {
        let request = Request::post("/v1/embeddings");
        let request = request.body(Body::from(r#"{"input": "a"}"#)).unwrap();
        let (status, v) = send(&app(true).await, request).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let message = v["error"]["message"].as_str().unwrap();
        assert!(message.contains("Content-Type"), "{message}");
    }

    #[test]
    fn long_texts_make_smaller_engine_tasks() {
        let sizes = |lens: &[usize]| -> Vec<usize> {
            let texts: Vec<String> = lens.iter().map(|&n| "x".repeat(n)).collect();
            tasks(&texts).map(<[String]>::len).collect()
        };
        assert_eq!(sizes(&[1; 70]), [32, 32, 6]);
        let half = BYTES_PER_TASK / 2;
        assert_eq!(sizes(&[half, half, 1, BYTES_PER_TASK + 1, 1]), [2, 1, 1, 1]);
    }

    #[tokio::test]
    async fn an_engine_failure_is_a_503_and_shows_in_health() {
        let app = app(true).await;
        for (input, status, health) in [
            ("__engine_error__", 503, 503),
            ("a", 200, 200),
            ("__nan__", 503, 503),
            ("a", 200, 200),
            // The client's mistake says nothing about the engine.
            ("", 400, 200),
        ] {
            let request =
                Request::post("/v1/embeddings").header("content-type", "application/json");
            let body = json!({"input": input}).to_string();
            let (got, v) = send(&app, request.body(Body::from(body)).unwrap()).await;
            assert_eq!(got, status, "{v}");
            let request = Request::get("/health").body(Body::empty()).unwrap();
            assert_eq!(send(&app, request).await.0, health, "{input:?}");
        }
    }

    /// An engine refuses a long text at submit or in its reply; both reach here as text.
    #[test]
    fn only_the_inputs_faults_are_400s() {
        for (reason, code) in [
            (
                "prompt too long: prompt is 9 tokens but this model accepts at most 8",
                Some(400),
            ),
            (
                "task embd-1: invalid configuration: \"input\" is wrong",
                Some(400),
            ),
            ("queue full (256 pending, cap 256)", None),
            ("backend error: device lost", None),
        ] {
            let status = refused(reason).map(|r| r.status().as_u16());
            assert_eq!(status, code, "{reason}");
        }
    }

    #[tokio::test]
    async fn an_embedding_model_refuses_completions() {
        for (path, body) in [
            (
                "/v1/chat/completions",
                json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
            ),
            ("/v1/completions", json!({"model": "m", "prompt": "hi"})),
        ] {
            let (status, v) = post_to(path, true, body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
            let message = v["error"]["message"].as_str().unwrap();
            assert!(message.contains("/v1/embeddings"), "{message}");
        }
    }
}
