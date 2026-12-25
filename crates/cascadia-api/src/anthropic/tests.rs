use super::*;
use crate::{make_router_with_config, ChatTemplateConfig, Config, GenerationDefaults};
use axum::body::to_bytes;
use cascadia_engine::{Builder, Engine, EngineError, EngineResult, LoadStream, PromptCounter};
use cascadia_runner::Runner;
use cascadia_types::{PeerLayout, ShardSpec, TaskId};
use futures::StreamExt;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::sync::Mutex;
use tower::ServiceExt;

const TEMPLATE: &str = "{% if tools %}{{ tools | tojson }}\n{% endif %}\
    {% for m in messages %}{{ m.role }}: {{ m.content }}\
    {% for c in m.tool_calls or [] %}[{{ c.function.name }} {{ c.function.arguments | tojson }}]{% endfor %}\n\
    {% endfor %}{% if enable_thinking is defined and not enable_thinking %}(no thinking)\n{% endif %}";

/// [`TEMPLATE`] of a model that marks its reasoning with `<think>`.
fn reasoning_template() -> String {
    format!("{TEMPLATE}{{# </think> #}}")
}

type Script = fn(&GenerationTask) -> Vec<Chunk>;

/// Answers each task with the chunks `script` writes for it, one per step.
struct Scripted {
    script: Script,
    seen: Arc<Mutex<Vec<GenerationTask>>>,
    cancelled: Arc<Mutex<Vec<TaskId>>>,
    running: VecDeque<(TaskId, VecDeque<Chunk>)>,
}

impl Engine for Scripted {
    fn warmup(&mut self) {}
    fn cancel(&mut self, id: &TaskId) {
        self.cancelled.lock().unwrap().push(id.clone());
        self.running.retain(|(t, _)| t != id);
    }
    fn submit(&mut self, task: GenerationTask) -> EngineResult<()> {
        if task.prompt.contains("REFUSE") {
            return Err(too_long());
        }
        let chunks = (self.script)(&task).into();
        self.running.push_back((task.task_id.clone(), chunks));
        self.seen.lock().unwrap().push(task);
        Ok(())
    }
    fn prompt_counter(&self) -> Option<PromptCounter> {
        Some(Arc::new(|task| Ok(Some(words(&task.prompt)))))
    }
    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        let Some((id, mut chunks)) = self.running.pop_front() else {
            return Ok(Vec::new());
        };
        let Some(chunk) = chunks.pop_front() else {
            // Out of script: busy but silent, until cancelled.
            std::thread::sleep(Duration::from_millis(2));
            self.running.push_back((id.clone(), chunks));
            return Ok(vec![(id.clone(), Chunk::progress(id))]);
        };
        if !chunk.is_final {
            self.running.push_back((id.clone(), chunks));
        }
        Ok(vec![(id, chunk)])
    }
}

struct ScriptedBuilder(Option<Scripted>);

#[async_trait::async_trait]
impl Builder for ScriptedBuilder {
    async fn connect(&mut self, _: PeerLayout) -> EngineResult<()> {
        Ok(())
    }
    async fn load(&mut self, _: ShardSpec) -> EngineResult<LoadStream> {
        Ok(Box::pin(stream::empty()))
    }
    fn build(mut self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        Ok(Box::new(self.0.take().unwrap()))
    }
}

fn too_long() -> EngineError {
    EngineError::PromptTooLong("prompt is 6543 tokens; the model's window is 1024".into())
}

fn words(s: &str) -> u32 {
    s.split_whitespace().count() as u32
}

/// `parts` a token each, then the end `finish` gives, with the prompt counted.
fn reply(task: &GenerationTask, parts: &[&str], finish: FinishReason) -> Vec<Chunk> {
    let mut chunks: Vec<_> = parts
        .iter()
        .enumerate()
        .map(|(i, p)| Chunk::token(&task.task_id, i as i64, *p))
        .collect();
    if let Some(first) = chunks.first_mut() {
        first.prompt_tokens = Some(words(&task.prompt));
    }
    chunks.push(
        Chunk::final_marker(&task.task_id, "")
            .with_finish_reason(finish)
            .with_prompt_tokens(words(&task.prompt)),
    );
    chunks
}

struct Lab {
    app: Router,
    seen: Arc<Mutex<Vec<GenerationTask>>>,
    cancelled: Arc<Mutex<Vec<TaskId>>>,
}

fn config(template: &str) -> Config {
    Config {
        chat_template: ChatTemplateConfig {
            template: Some(template.into()),
            bos_token: None,
            eos_token: None,
        },
        generation_defaults: GenerationDefaults {
            context_window: Some(1000),
            ..Default::default()
        },
        model_aliases: vec!["claude-local".into()],
        ..Config::default()
    }
}

async fn lab_with(script: Script, cfg: Config) -> Lab {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let cancelled = Arc::new(Mutex::new(Vec::new()));
    let runner = Runner::new(Box::new(ScriptedBuilder(Some(Scripted {
        script,
        seen: seen.clone(),
        cancelled: cancelled.clone(),
        running: VecDeque::new(),
    }))));
    let shard = ShardSpec::single_stage("m", "CPU");
    runner
        .start(PeerLayout::single_stage(), shard)
        .await
        .unwrap();
    Lab {
        app: make_router_with_config(Arc::new(runner), "local-model", cfg),
        seen,
        cancelled,
    }
}

async fn lab(script: Script) -> Lab {
    lab_with(script, config(TEMPLATE)).await
}

fn hello(task: &GenerationTask) -> Vec<Chunk> {
    reply(task, &["Hello", " there", "."], FinishReason::Stop)
}

fn request(extra: Value) -> Value {
    let mut body = json!({
        "model": "local-model",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "hi"}],
    });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

fn weather_tool() -> Value {
    json!([{
        "name": "get_weather",
        "description": "Weather of a city",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    }])
}

impl Lab {
    async fn send(&self, method: &str, uri: &str, body: String) -> Response {
        let request = axum::http::Request::builder()
            .method(method)
            .uri(uri)
            .header("anthropic-version", "2023-06-01")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body))
            .unwrap();
        self.app.clone().oneshot(request).await.unwrap()
    }

    async fn call(&self, method: &str, uri: &str, body: String) -> (u16, Value) {
        let resp = self.send(method, uri, body).await;
        let status = resp.status().as_u16();
        let header = resp.headers()["request-id"].to_str().unwrap().to_owned();
        let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        if status != 200 {
            assert_eq!(body["request_id"], header, "{body}");
        }
        (status, body)
    }

    async fn message(&self, extra: Value) -> (u16, Value) {
        self.call("POST", "/v1/messages?beta=true", request(extra).to_string())
            .await
    }

    async fn events(&self, extra: Value) -> Vec<Value> {
        let mut body = request(extra);
        body["stream"] = true.into();
        let resp = self.send("POST", "/v1/messages", body.to_string()).await;
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.headers()["content-type"], "text/event-stream");
        events(&to_bytes(resp.into_body(), 1 << 20).await.unwrap())
    }

    fn prompt(&self) -> String {
        self.seen.lock().unwrap().last().unwrap().prompt.clone()
    }
}

/// The stream's events, each checked to be named as its data says.
fn events(sse: &[u8]) -> Vec<Value> {
    std::str::from_utf8(sse)
        .unwrap()
        .split_terminator("\n\n")
        .map(|event| {
            let (name, data) = event.split_once('\n').unwrap();
            let data: Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
            assert_eq!(name.strip_prefix("event: ").unwrap(), data["type"]);
            data
        })
        .collect()
}

fn types(events: &[Value]) -> Vec<&str> {
    events.iter().map(|e| e["type"].as_str().unwrap()).collect()
}

/// The message a client builds from a stream.
fn assembled(events: &[Value]) -> Value {
    let mut message = events[0]["message"].clone();
    let mut input = String::new();
    for e in &events[1..] {
        let at = e["index"].as_u64().unwrap_or(0) as usize;
        match e["type"].as_str().unwrap() {
            "content_block_start" => {
                let blocks = message["content"].as_array_mut().unwrap();
                assert_eq!(blocks.len(), at);
                blocks.push(e["content_block"].clone());
                input.clear();
            }
            "content_block_delta" => {
                let block = &mut message["content"][at];
                match e["delta"]["type"].as_str().unwrap() {
                    kind @ ("text_delta" | "thinking_delta") => {
                        let field = kind.trim_end_matches("_delta");
                        let text = format!(
                            "{}{}",
                            block[field].as_str().unwrap(),
                            e["delta"][field].as_str().unwrap()
                        );
                        block[field] = text.into();
                    }
                    "signature_delta" => block["signature"] = e["delta"]["signature"].clone(),
                    "input_json_delta" => {
                        input.push_str(e["delta"]["partial_json"].as_str().unwrap())
                    }
                    other => panic!("{other}"),
                }
            }
            "content_block_stop" if message["content"][at]["type"] == "tool_use" => {
                message["content"][at]["input"] = serde_json::from_str(&input).unwrap();
            }
            "message_delta" => {
                for (k, v) in e["delta"].as_object().unwrap() {
                    message[k] = v.clone();
                }
                message["usage"] = e["usage"].clone();
            }
            _ => {}
        }
    }
    message
}

/// `extra` answered whole and streamed must be the same message.
async fn both(lab: &Lab, extra: Value) -> Value {
    let (status, mut whole) = lab.message(extra.clone()).await;
    assert_eq!(status, 200, "{whole}");
    let mut streamed = assembled(&lab.events(extra).await);
    for m in [&mut whole, &mut streamed] {
        m["id"] = "id".into();
        for block in m["content"].as_array_mut().unwrap() {
            if block["type"] == "tool_use" {
                assert!(block["id"].as_str().unwrap().len() > 4);
                block["id"] = "call".into();
            }
        }
    }
    for key in ["content", "stop_reason", "stop_sequence", "model", "role"] {
        assert_eq!(whole[key], streamed[key], "{key}");
    }
    for key in ["input_tokens", "output_tokens"] {
        assert_eq!(whole["usage"][key], streamed["usage"][key], "{key}");
    }
    whole
}

#[tokio::test]
async fn text_reply() {
    let lab = lab(hello).await;
    let m = both(&lab, json!({"system": "Be kind."})).await;
    assert_eq!(m["type"], "message");
    assert_eq!(m["model"], "local-model");
    assert_eq!(
        m["content"],
        json!([{"type": "text", "text": "Hello there."}])
    );
    assert_eq!(m["stop_reason"], "end_turn");
    assert_eq!(m["stop_sequence"], Value::Null);
    assert_eq!(lab.prompt(), "system: Be kind.\nuser: hi\n(no thinking)\n");
    assert_eq!(m["usage"]["input_tokens"], words(&lab.prompt()));
    assert_eq!(m["usage"]["output_tokens"], 3);
}

#[tokio::test]
async fn stream_event_order() {
    let lab = lab(hello).await;
    let events = lab.events(json!({})).await;
    assert_eq!(
        types(&events),
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
}

#[tokio::test]
async fn parallel_tool_calls_stream_their_input() {
    fn calls(task: &GenerationTask) -> Vec<Chunk> {
        let parts = [
            "Checking.",
            r#"<tool_call>{"name": "get_weather", "arguments": {"#,
            r#""city": "#,
            r#""Paris"}}</tool_call>"#,
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>"#,
        ];
        reply(task, &parts, FinishReason::Stop)
    }
    let lab = lab(calls).await;
    let tools = json!({"tools": weather_tool()});
    let m = both(&lab, tools.clone()).await;
    let call = |city: &str| json!({"type": "tool_use", "id": "call", "name": "get_weather", "input": {"city": city}});
    assert_eq!(
        m["content"],
        json!([{"type": "text", "text": "Checking."}, call("Paris"), call("Rome")])
    );
    assert_eq!(m["stop_reason"], "tool_use");

    let events = lab.events(tools).await;
    let first_call: Vec<_> = events
        .iter()
        .filter(|e| e["index"] == 1 && e["type"] == "content_block_delta")
        .collect();
    assert!(first_call.len() > 1, "{events:?}");

    let one = json!({"tools": weather_tool(),
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": true}});
    let m = both(&lab, one).await;
    assert_eq!(m["content"].as_array().unwrap().len(), 2, "{m}");
    assert_eq!(m["content"][1], call("Paris"));
}

#[tokio::test]
async fn a_conversation_keeps_its_order() {
    let lab = lab(hello).await;
    let (status, m) = lab
        .message(json!({
            "tools": weather_tool(),
            "system": [{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}],
            "messages": [
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "hm", "signature": "x"},
                    {"type": "text", "text": "Looking."},
                    {"type": "tool_use", "id": "a", "name": "get_weather", "input": {"z": 1, "city": "Paris"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": [{"type": "text", "text": "18C"}]},
                    {"type": "text", "text": "And?"},
                ]},
            ],
        }))
        .await;
    assert_eq!(status, 200, "{m}");
    let prompt = lab.prompt();
    let turns = prompt.split_once('\n').unwrap().1;
    assert_eq!(
        turns,
        "system: One.\nTwo.\nuser: Weather?\n\
         assistant: Looking.[get_weather {\"city\": \"Paris\", \"z\": 1}]\n\
         tool: 18C\nuser: And?\n(no thinking)\n"
    );
}

#[tokio::test]
async fn why_a_reply_stopped() {
    let lab1 = lab(hello).await;
    let m = both(&lab1, json!({"stop_sequences": ["zzz", " the"]})).await;
    assert_eq!(m["content"][0]["text"], "Hello");
    assert_eq!(m["stop_reason"], "stop_sequence");
    assert_eq!(m["stop_sequence"], " the");
    // The reply ended before the engine's final chunk.
    assert_eq!(m["usage"]["input_tokens"], words(&lab1.prompt()));

    fn cut(task: &GenerationTask) -> Vec<Chunk> {
        reply(task, &["a", "b"], FinishReason::Length)
    }
    let lab2 = lab(cut).await;
    // 2 tokens of 50: an engine may report fewer than it generated.
    let m = both(&lab2, json!({"max_tokens": 50})).await;
    assert_eq!(m["stop_reason"], "max_tokens");
    let m = both(&lab2, json!({"max_tokens": 5000})).await;
    assert_eq!(m["stop_reason"], "model_context_window_exceeded");
}

#[tokio::test]
async fn reasoning_is_left_out_of_the_answer() {
    fn opened(task: &GenerationTask) -> Vec<Chunk> {
        reply(
            task,
            &["<thi", "nk>why", "</th", "ink>\n\n", "42"],
            FinishReason::Stop,
        )
    }
    fn closed(task: &GenerationTask) -> Vec<Chunk> {
        reply(task, &["why", "</think>", "\n\n42"], FinishReason::Stop)
    }
    let m = both(&lab(opened).await, json!({})).await;
    assert_eq!(m["content"], json!([{"type": "text", "text": "42"}]));

    let forced = "{% for m in messages %}{{ m.content }}{% endfor %}<think>\n";
    let m = both(&lab_with(closed, config(forced)).await, json!({})).await;
    assert_eq!(m["content"], json!([{"type": "text", "text": "42"}]));
    assert_eq!(m["usage"]["output_tokens"], 3, "reasoning is still billed");
}

#[tokio::test]
async fn reasoning_is_a_thinking_block_when_asked_for() {
    fn think(task: &GenerationTask) -> Vec<Chunk> {
        let parts = ["<think>", "why", " not", "</think>", "\n\n42"];
        reply(task, &parts, FinishReason::Stop)
    }
    let lab = lab_with(think, config(&reasoning_template())).await;
    let block = |text: &str| json!({"type": "thinking", "thinking": text, "signature": "cascadia-unsigned"});
    let answer = json!({"type": "text", "text": "42"});
    for (thinking, shown) in [
        (json!({"type": "adaptive"}), "why not"),
        (json!({"type": "adaptive", "display": "omitted"}), ""),
        (json!({"type": "enabled", "budget_tokens": 1024}), "why not"),
    ] {
        let m = both(&lab, json!({"thinking": thinking, "max_tokens": 2000})).await;
        assert_eq!(m["content"], json!([block(shown), answer]));
        assert!(!lab.prompt().contains("(no thinking)"));
    }
}

#[tokio::test]
async fn cached_prompt_tokens_are_reported_apart() {
    fn warm(task: &GenerationTask) -> Vec<Chunk> {
        let mut chunks = reply(task, &["ok"], FinishReason::Stop);
        let last = chunks.pop().unwrap();
        chunks.push(last.with_prompt_tokens(10).with_warm_prefix(7));
        chunks
    }
    let usage = &both(&lab(warm).await, json!({})).await["usage"];
    assert_eq!(usage["cache_read_input_tokens"], 7);
    assert_eq!(usage["input_tokens"], 3);
}

#[tokio::test]
async fn an_effort_the_template_refuses_is_dropped() {
    let picky = "{% if reasoning_effort is defined and reasoning_effort %}\
        {{ raise_exception('Unknown reasoning_effort') }}{% endif %}\
        {% for m in messages %}{{ m.content }}{% endfor %}";
    let lab = lab_with(hello, config(picky)).await;
    let thinking = json!({"type": "adaptive"});
    let m = both(
        &lab,
        json!({"thinking": thinking, "output_config": {"effort": "low"}}),
    )
    .await;
    assert_eq!(m["stop_reason"], "end_turn");
}

#[tokio::test]
async fn past_reasoning_goes_only_to_a_template_that_reads_it() {
    let history = json!({"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hm", "signature": "x"},
            {"type": "text", "text": "Hello"},
        ]},
        {"role": "user", "content": "And?"},
    ]});
    let reads = format!("{{% if '</think>' in messages[-1].content %}}{{% endif %}}{TEMPLATE}");
    for (template, shown) in [
        (
            reads.as_str(),
            "assistant: <think>\nhm\n</think>\n\nHello\n",
        ),
        (TEMPLATE, "assistant: Hello\n"),
    ] {
        let lab = lab_with(hello, config(template)).await;
        lab.message(history.clone()).await;
        assert!(lab.prompt().contains(shown), "{}", lab.prompt());
    }
}

#[tokio::test]
async fn a_prompt_over_the_window_is_a_400_clients_recognize() {
    fn late(task: &GenerationTask) -> Vec<Chunk> {
        vec![Chunk::error(&task.task_id, too_long().to_string())]
    }
    let lab = lab(late).await;
    // Refused by `submit`, and by the engine once it read the prompt.
    for text in ["REFUSE", "hi"] {
        for stream in [false, true] {
            let (status, body) = lab
                .message(json!({"stream": stream, "messages": [{"role": "user", "content": text}]}))
                .await;
            assert_eq!(status, 400, "{body}");
            assert_eq!(body["error"]["type"], "invalid_request_error");
            assert_eq!(
                body["error"]["message"],
                "prompt is too long: 6543 tokens > 1024 maximum"
            );
        }
    }
}

/// Engines word the refusal differently; both numbers reach the client from
/// each of them.
#[test]
fn every_engines_refusal_gives_the_numbers() {
    for text in [
        "prompt is 9 tokens but this model accepts at most 8",
        "prompt is 9 tokens but this model's context budget is 8",
        "prompt is 9 tokens; the model's window is 8",
    ] {
        let reason = cascadia_engine::EngineError::PromptTooLong(text.into()).to_string();
        let failure = Failure::engine(StatusCode::PAYLOAD_TOO_LARGE, &reason);
        assert_eq!(failure.error.status, 400);
        assert_eq!(
            failure.error.message,
            "prompt is too long: 9 tokens > 8 maximum"
        );
    }
}

#[tokio::test]
async fn a_failure_mid_stream_is_an_error_event() {
    fn fails(task: &GenerationTask) -> Vec<Chunk> {
        vec![
            Chunk::token(&task.task_id, 0, "Hel"),
            Chunk::error(&task.task_id, "device lost"),
        ]
    }
    let lab = lab(fails).await;
    let events = lab.events(json!({})).await;
    let last = events.last().unwrap();
    assert_eq!(last["type"], "error", "{events:?}");
    assert_eq!(last["error"]["type"], "api_error");
    assert!(!types(&events).contains(&"message_stop"));
    let (status, body) = lab.message(json!({})).await;
    assert_eq!((status, &body["error"]["type"]), (500, &json!("api_error")));
}

/// A silent engine gets pings, and a client that leaves stops it.
#[tokio::test]
async fn pings_then_a_disconnect_frees_the_engine() {
    fn silent(task: &GenerationTask) -> Vec<Chunk> {
        vec![Chunk::token(&task.task_id, 0, "Hel")]
    }
    let cfg = Config {
        sse_keepalive: Duration::from_millis(20),
        ..config(TEMPLATE)
    };
    let lab = lab_with(silent, cfg).await;
    let body = request(json!({"stream": true})).to_string();
    let mut resp = lab
        .send("POST", "/v1/messages", body)
        .await
        .into_body()
        .into_data_stream();
    let mut seen = Vec::new();
    while !seen.contains(&"ping".to_owned()) {
        let frame = resp.next().await.unwrap().unwrap();
        seen.extend(
            events(&frame)
                .iter()
                .map(|e| e["type"].as_str().unwrap().to_owned()),
        );
    }
    assert_eq!(seen[0], "message_start");
    drop(resp);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while lab.cancelled.lock().unwrap().is_empty() {
        assert!(std::time::Instant::now() < deadline, "never cancelled");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// A cancel is no engine failure: the reply so far ends, and the node stays healthy.
#[tokio::test]
async fn a_cancelled_reply_ends_with_what_it_has() {
    fn silent(task: &GenerationTask) -> Vec<Chunk> {
        vec![Chunk::token(&task.task_id, 0, "Hel")]
    }
    let lab = lab(silent).await;
    let cancel = async {
        while lab.seen.lock().unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        let id = lab.seen.lock().unwrap()[0].task_id.to_string();
        lab.send("POST", &format!("/v1/cancel/{id}"), String::new())
            .await
    };
    let ((status, body), _) = tokio::join!(lab.message(json!({})), cancel);
    assert_eq!((status, &body["stop_reason"]), (200, &json!("end_turn")));
    assert_eq!(body["content"][0]["text"], "Hel");
    let health = lab.send("GET", "/health", String::new()).await;
    assert_eq!(health.status(), 200);
}

/// Clients give up on a request whose headers do not come.
#[tokio::test]
async fn a_stream_opens_before_the_engine_says_anything() {
    let cfg = Config {
        sse_keepalive: Duration::from_millis(20),
        ..config(TEMPLATE)
    };
    let lab = lab_with(|_| Vec::new(), cfg).await;
    let body = request(json!({"stream": true})).to_string();
    let resp = lab.send("POST", "/v1/messages", body).await;
    assert_eq!(resp.status(), 200);
    let mut resp = resp.into_body().into_data_stream();
    let mut seen = Vec::new();
    while seen.len() < 2 {
        seen.extend(events(&resp.next().await.unwrap().unwrap()));
    }
    assert_eq!(types(&seen), ["message_start", "ping"]);
}

#[tokio::test]
async fn counts_are_limited_too() {
    let cfg = Config {
        max_concurrent_requests: 0,
        ..config(TEMPLATE)
    };
    let lab = lab_with(hello, cfg).await;
    let mut body = request(json!({}));
    body.as_object_mut().unwrap().remove("max_tokens");
    let path = "/v1/messages/count_tokens";
    let (status, e) = lab.call("POST", path, body.to_string()).await;
    assert_eq!(
        (status, &e["error"]["type"]),
        (503, &json!("overloaded_error")),
        "{e}"
    );
}

#[tokio::test]
async fn counted_tokens_match_the_usage() {
    let lab = lab(hello).await;
    let body = request(json!({"system": "Be kind.", "tools": weather_tool()}));
    let mut count = body.clone();
    count.as_object_mut().unwrap().remove("max_tokens");
    let (status, counted) = lab
        .call("POST", "/v1/messages/count_tokens", count.to_string())
        .await;
    assert_eq!(status, 200, "{counted}");
    let (_, m) = lab.message(body).await;
    assert_eq!(counted["input_tokens"], m["usage"]["input_tokens"]);
    assert_eq!(counted.as_object().unwrap().len(), 1);
}

#[tokio::test]
async fn models_in_each_api_s_own_shape() {
    let lab = lab(hello).await;
    let (_, list) = lab.call("GET", "/v1/models?limit=1", String::new()).await;
    assert_eq!(list["data"][0]["type"], "model");
    assert_eq!(list["data"][0]["id"], "local-model");
    assert_eq!(list["data"][0]["max_input_tokens"], 1000);
    assert_eq!(list["has_more"], true);
    let (_, one) = lab
        .call("GET", "/v1/models/claude-local", String::new())
        .await;
    assert_eq!(one["id"], "claude-local");
    assert_eq!(one["display_name"], "local-model (claude-local)");
    let (status, _) = lab.call("GET", "/v1/models/gpt", String::new()).await;
    assert_eq!(status, 404);

    let request = axum::http::Request::get("/v1/models")
        .body(axum::body::Body::empty())
        .unwrap();
    let resp = lab.app.clone().oneshot(request).await.unwrap();
    assert!(!resp.headers().contains_key("request-id"));
    let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let openai: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(openai["object"], "list");
    assert_eq!(openai["data"].as_array().unwrap().len(), 1, "no aliases");
    for (method, id) in [
        ("GET", "local-model"),
        ("DELETE", "local-model"),
        ("GET", "%FF"),
    ] {
        let request = axum::http::Request::builder()
            .method(method)
            .uri(format!("/v1/models/{id}"))
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = lab.app.clone().oneshot(request).await.unwrap();
        assert_eq!(resp.status(), 404, "OpenAI clients have no such route");
    }
    let resp = lab
        .send("DELETE", "/v1/models/local-model", String::new())
        .await;
    assert_eq!(resp.status(), 405);
    assert_eq!(resp.headers()["allow"], "GET,HEAD");
    let (status, error) = lab.call("GET", "/v1/models/%FF", String::new()).await;
    assert_eq!((status, &error["type"]), (404, &json!("error")));
    let (_, none) = lab
        .call(
            "GET",
            "/v1/models?lifecycle[]=deprecated&lifecycle[]=retired",
            String::new(),
        )
        .await;
    assert_eq!(none["data"], json!([]));
}

#[tokio::test]
async fn a_function_block_keeps_the_white_space_of_its_values() {
    fn edit(task: &GenerationTask) -> Vec<Chunk> {
        let call = [
            "<tool_call>\n<function=get_weather>\n<parameter=city>\n    if",
            " x:\n\n</parameter>\n</function>\n</tool_call>",
        ];
        reply(task, &call, FinishReason::Stop)
    }
    // A broken block before it leaves the call to the end of the reply.
    fn after_a_broken_one(task: &GenerationTask) -> Vec<Chunk> {
        let mut chunks = edit(task);
        chunks[0].text = format!(
            "<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": \"oops\n</tool_call>\n{}",
            chunks[0].text
        );
        chunks
    }
    fn inside_an_open_one(task: &GenerationTask) -> Vec<Chunk> {
        let mut chunks = edit(task);
        chunks[0].text = format!("<tool_call>\n{{\"name\": \"x\"\n{}", chunks[0].text);
        chunks
    }
    for script in [after_a_broken_one as Script, inside_an_open_one, edit] {
        let m = both(&lab(script).await, json!({"tools": weather_tool()})).await;
        assert_eq!(m["content"][0]["input"]["city"], "    if x:\n", "{m}");
    }
    fn json(task: &GenerationTask) -> Vec<Chunk> {
        let call = r#"<tool_call>{"name": "get_weather", "arguments": {"city": "<function=a>"}}</tool_call>"#;
        reply(task, &[call], FinishReason::Stop)
    }
    let m = both(&lab(json).await, json!({"tools": weather_tool()})).await;
    assert_eq!(m["content"][0]["input"]["city"], "<function=a>", "{m}");
    let lab = lab(edit).await;

    // The chat endpoint's own answer is as before.
    let body = json!({
        "model": "local-model",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}],
    });
    let request = axum::http::Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    let resp = lab.app.clone().oneshot(request).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let chat: Value =
        serde_json::from_slice(&bytes).unwrap_or_else(|_| panic!("{status} {bytes:?}"));
    let call = &chat["choices"][0]["message"]["tool_calls"][0]["function"];
    assert_eq!(call["arguments"], r#"{"city":"if x:"}"#, "{chat}");
}

#[tokio::test]
async fn only_served_names_are_answered() {
    let lab = lab(hello).await;
    let (status, m) = lab.message(json!({"model": "claude-local"})).await;
    assert_eq!((status, &m["model"]), (200, &json!("local-model")));
    let (status, body) = lab.message(json!({"model": "claude-opus-4-8"})).await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["type"], "not_found_error");
}

#[tokio::test]
async fn tool_choice() {
    let lab1 = lab(hello).await;
    let any = json!({"tools": weather_tool(), "tool_choice": {"type": "any"}});
    let (status, body) = lab1.message(any.clone()).await;
    assert_eq!(status, 400, "nothing here can force a call: {body}");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .starts_with("tool_choice"));

    let none = json!({"tools": weather_tool(), "tool_choice": {"type": "none"}});
    assert_eq!(lab1.message(none).await.0, 200);
    assert!(!lab1.prompt().contains("get_weather"));

    let cfg = Config {
        forces_tool_calls: true,
        ..config(TEMPLATE)
    };
    let lab2 = lab_with(hello, cfg).await;
    assert_eq!(lab2.message(any.clone()).await.0, 200);
    let task = lab2.seen.lock().unwrap().pop().unwrap();
    assert_eq!(task.tool_choice, Some("required".into()));

    // What llama-server writes for a forced call with reasoning off.
    fn chatty(task: &GenerationTask) -> Vec<Chunk> {
        let call = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>";
        reply(task, &["Hello!", "</think>\n", call], FinishReason::Stop)
    }
    let cfg = Config {
        forces_tool_calls: true,
        engine_applies_template: true,
        ..config(TEMPLATE)
    };
    // What a model that never reasons writes.
    fn plain(task: &GenerationTask) -> Vec<Chunk> {
        let call = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>";
        reply(task, &["Sure. ", call], FinishReason::Stop)
    }
    for script in [chatty as Script, plain] {
        let m = both(&lab_with(script, cfg.clone()).await, any.clone()).await;
        assert_eq!(m["stop_reason"], "tool_use");
        assert_eq!(m["content"].as_array().unwrap().len(), 1, "{m}");
    }
}

#[tokio::test]
async fn a_stop_sequence_counts_only_in_the_answer() {
    fn thinks(task: &GenerationTask) -> Vec<Chunk> {
        assert!(
            task.sampling.stop.is_empty(),
            "the engine would match in the reasoning"
        );
        reply(
            task,
            &["<think>a\n\nb</think>", "4\n\n2"],
            FinishReason::Stop,
        )
    }
    let lab = lab_with(thinks, config(&reasoning_template())).await;
    let ask = json!({"thinking": {"type": "adaptive"}, "stop_sequences": ["\n\n"]});
    let m = both(&lab, ask).await;
    assert_eq!(m["content"][0]["type"], "thinking");
    assert_eq!(m["content"][1]["text"], "4");
    assert_eq!(m["stop_sequence"], "\n\n");
}

/// The model stopped at its call without closing the block.
#[tokio::test]
async fn a_call_made_while_still_reasoning_is_a_call() {
    fn thinks(task: &GenerationTask) -> Vec<Chunk> {
        let call = "<tool_call>{\"name\": \"get_weather\", \"arguments\": {}}</tool_call>";
        reply(task, &["<think>hm ", call], FinishReason::Stop)
    }
    let lab = lab_with(thinks, config(&reasoning_template())).await;
    for thinking in ["adaptive", "disabled"] {
        let m = both(
            &lab,
            json!({"tools": weather_tool(), "thinking": {"type": thinking}}),
        )
        .await;
        assert_eq!(m["stop_reason"], "tool_use");
        let blocks = m["content"].as_array().unwrap();
        assert_eq!(blocks.last().unwrap()["name"], "get_weather");
    }
}

#[tokio::test]
async fn a_tag_in_the_users_own_words_opens_nothing() {
    let cfg = Config {
        engine_applies_template: true,
        ..config(TEMPLATE)
    };
    // Cut short: a reply that ends by itself would be shown even if taken for reasoning.
    fn cut(task: &GenerationTask) -> Vec<Chunk> {
        reply(task, &["Hello", " there", "."], FinishReason::Length)
    }
    let ask = json!({"messages": [{"role": "user", "content": "What is <think>"}]});
    let m = both(&lab_with(cut, cfg).await, ask).await;
    assert_eq!(m["content"][0]["text"], "Hello there.");
}

#[tokio::test]
async fn reasoning_that_cannot_be_told_from_the_answer_stays_off() {
    let lab = lab(hello).await;
    let (status, _) = lab.message(json!({"thinking": {"type": "adaptive"}})).await;
    assert_eq!(status, 200);
    assert!(lab.prompt().contains("(no thinking)"));
}

#[tokio::test]
async fn a_late_refusal_is_a_400_also_when_streamed() {
    fn over(task: &GenerationTask) -> Vec<Chunk> {
        let id = &task.task_id;
        vec![
            Chunk::progress(id.clone()),
            Chunk::error(id, too_long().to_string()),
        ]
    }
    fn invalid(task: &GenerationTask) -> Vec<Chunk> {
        let e = EngineError::InvalidConfig("cannot compile tools.0".into());
        vec![Chunk::error(&task.task_id, e.to_string())]
    }
    for (script, says) in [
        (
            over as Script,
            "prompt is too long: 6543 tokens > 1024 maximum",
        ),
        (invalid, "cannot compile tools.0"),
    ] {
        let lab = lab(script).await;
        for stream in [false, true] {
            let (status, m) = lab.message(json!({"stream": stream})).await;
            assert_eq!(status, 400, "{m}");
            assert_eq!(m["error"]["message"], says);
        }
        let health = lab.send("GET", "/health", String::new()).await;
        assert_eq!(health.status(), 200);
    }
}

#[tokio::test]
async fn a_body_that_is_not_declared_json_is_refused() {
    let lab = lab(hello).await;
    for uri in ["/v1/messages", "/v1/messages/count_tokens"] {
        let request = axum::http::Request::post(uri)
            .header("content-type", "text/plain")
            .body(axum::body::Body::from(request(json!({})).to_string()))
            .unwrap();
        assert_eq!(
            lab.app.clone().oneshot(request).await.unwrap().status(),
            415
        );
    }
}

#[tokio::test]
async fn refusals_have_anthropic_s_shape() {
    let lab = lab(hello).await;
    let post = request(json!({})).to_string();
    for (method, uri, body, status, kind) in [
        ("POST", "/v1/messages", "{", 400, "invalid_request_error"),
        ("GET", "/v1/messages", "", 405, "invalid_request_error"),
        (
            "POST",
            "/v1/messages/batches",
            &post,
            404,
            "not_found_error",
        ),
        (
            "GET",
            "/v1/messages/count_tokens",
            "",
            405,
            "invalid_request_error",
        ),
        ("GET", "/v1/files", "", 404, "not_found_error"),
    ] {
        let (got, reply) = lab.call(method, uri, body.into()).await;
        assert_eq!(got, status, "{method} {uri}");
        assert_eq!(reply["type"], "error");
        assert_eq!(reply["error"]["type"], kind, "{method} {uri}");
    }
    let big = request(json!({"system": "x".repeat(3 << 20)})).to_string();
    let (status, reply) = lab.call("POST", "/v1/messages", big).await;
    assert_eq!(
        (status, &reply["error"]["type"]),
        (413, &json!("request_too_large"))
    );
    let (status, reply) = lab
        .message(json!({"context_management": {"edits": [{"type": "x"}]}}))
        .await;
    assert_eq!(status, 400, "{reply}");
}

/// An agent's screenshots pass the server's body limit; only its text is held to that.
#[tokio::test]
async fn screenshots_do_not_count_as_text() {
    let limit = Config::default().max_body_bytes;
    let turns = |data: String, text: String| {
        json!({"messages": [
            {"role": "user", "content": "look"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
                {"type": "image", "source": {
                    "type": "base64", "media_type": "image/png", "data": data}},
                {"type": "text", "text": text}]}]},
        ]})
    };
    let lab = lab(hello).await;
    let (status, reply) = lab
        .message(turns("A".repeat(4 * limit), "done".into()))
        .await;
    assert_eq!(status, 200, "{reply}");
    assert!(!lab.prompt().contains("AAAA"));

    let long = request(turns(String::new(), "x".repeat(2 * limit)));
    for uri in ["/v1/messages", "/v1/messages/count_tokens"] {
        let mut body = long.clone();
        if uri.ends_with("tokens") {
            body.as_object_mut().unwrap().remove("max_tokens");
        }
        let (status, reply) = lab.call("POST", uri, body.to_string()).await;
        let message = reply["error"]["message"].as_str().unwrap();
        assert_eq!(status, 400, "{uri} {message}");
        assert!(message.starts_with("prompt is too long"), "{message}");
    }

    // An operator's own limit still decides.
    assert_eq!(body_limit(1 << 20), 32 << 20);
    assert_eq!(body_limit(1 << 19), 16 << 20);
    assert_eq!(body_limit(64 << 20), 64 << 20);
}

/// Without a template there is no telling the turns apart for the model.
#[tokio::test]
async fn a_conversation_is_never_cut_to_fit_a_template() {
    let raising = "{{ raise_exception('no system role') }}";
    let cfg = Config {
        single_turn_on_template_reject: true,
        ..config(raising)
    };
    let lab = lab_with(hello, cfg).await;
    let (status, body) = lab.message(json!({"system": "s"})).await;
    assert_eq!(status, 400, "{body}");
    assert!(lab.seen.lock().unwrap().is_empty());

    // With no template at all, one message is the whole prompt.
    let lab = lab_with(hello, Config::default()).await;
    assert_eq!(lab.message(json!({"system": "s"})).await.0, 400);
    assert_eq!(lab.message(json!({})).await.0, 200);
    assert_eq!(lab.prompt(), "hi");
}

/// Whichever way the model writes a call, `input` parses and has the schema's types.
#[tokio::test]
async fn a_calls_input_is_json_of_the_schemas_types() {
    fn xml(task: &GenerationTask) -> Vec<Chunk> {
        let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\n1st St\nRome\n\
            </parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        reply(task, &[call], FinishReason::Stop)
    }
    fn hermes(task: &GenerationTask) -> Vec<Chunk> {
        let call = [
            r#"<tool_call>{"name": "get_weather", "arguments": {"days": 3, "#,
            "\"city\": \"1st St",
            "\nRome\"}}</tool_call>",
        ];
        reply(task, &call, FinishReason::Stop)
    }
    let schema = json!({"properties": {"city": {"type": "string"}, "days": {"type": "integer"}}});
    let ask = json!({"tools": [{"name": "get_weather", "input_schema": schema}]});
    fn python(task: &GenerationTask) -> Vec<Chunk> {
        let call = [
            r#"<tool_call>{"name": "get_weather", "arguments": {"days": 3, "#,
            r#""city": "1st St\nRome","#,
            " }}</tool_call>",
        ];
        reply(task, &call, FinishReason::Stop)
    }
    fn glm(task: &GenerationTask) -> Vec<Chunk> {
        let call =
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>1st St\nRome</arg_value>\
            <arg_key>days</arg_key><arg_value>3</arg_value></tool_call>";
        reply(task, &[call], FinishReason::Stop)
    }
    fn glm_json(task: &GenerationTask) -> Vec<Chunk> {
        let call = "<tool_call>get_weather<arg_key>city</arg_key>\
            <arg_value>  {\"a\": 1}</arg_value></tool_call>";
        reply(task, &[call], FinishReason::Stop)
    }
    for script in [xml as Script, hermes, python, glm] {
        let m = both(&lab(script).await, ask.clone()).await;
        let input = json!({"city": "1st St\nRome", "days": 3});
        assert_eq!(m["content"][0]["input"], input, "{m}");
    }
    let m = both(&lab(glm_json).await, ask).await;
    assert_eq!(
        m["content"][0]["input"],
        json!({"city": "  {\"a\": 1}"}),
        "{m}"
    );
}

/// The model hears of its mistake only when the client runs the call.
#[tokio::test]
async fn a_call_closed_too_early_still_goes_to_the_client() {
    const BROKEN: &str =
        r#"<tool_call>{"name": "get_weather", "arguments": {"o": {"a": 1}</tool_call>"#;
    fn alone(task: &GenerationTask) -> Vec<Chunk> {
        reply(task, &[BROKEN], FinishReason::Stop)
    }
    fn then_a_good_one(task: &GenerationTask) -> Vec<Chunk> {
        let good =
            r#"<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>"#;
        reply(task, &[BROKEN, good], FinishReason::Stop)
    }
    for (script, inputs) in [
        (alone as Script, vec![json!({})]),
        (then_a_good_one, vec![json!({}), json!({"city": "Rome"})]),
    ] {
        let lab = lab(script).await;
        let ask = json!({"tools": weather_tool()});
        let (_, m) = lab.message(ask.clone()).await;
        assert_eq!(m["stop_reason"], "tool_use", "{m}");
        let content = m["content"].as_array().unwrap();
        let got: Vec<_> = content.iter().map(|b| b["input"].clone()).collect();
        assert_eq!(got, inputs);
        let events = lab.events(ask).await;
        let end = &events[events.len() - 2];
        assert_eq!(end["delta"]["stop_reason"], "tool_use", "{end}");
    }
}
