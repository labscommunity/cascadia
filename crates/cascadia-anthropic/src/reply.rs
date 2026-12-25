//! The reply side: one list of events, sent as SSE or collected into a message.

use serde_json::{json, Map, Value};

use crate::arguments::{is_object, Arguments};
use crate::ApiError;

/// Sent while a stream has nothing to say, so no client idle timer runs out.
pub const PING: &str = "event: ping\ndata: {\"type\":\"ping\"}\n\n";

/// The `signature` of a local thinking block. Clients need the field and send
/// it back; it signs nothing and is never checked.
pub const SIGNATURE: &str = "cascadia-unsigned";

/// One piece of a reply, in order. A block ends when another starts.
#[derive(Clone, Debug, PartialEq)]
pub enum ReplyEvent {
    Text(String),
    Thinking(String),
    /// A tool call starts; its arguments follow.
    Tool {
        id: String,
        name: String,
    },
    /// The next piece of the open call's arguments object.
    Input(String),
}

/// Why the reply ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    EndTurn,
    ToolUse,
    MaxTokens,
    /// The context window, not `max_tokens`, ended it.
    ContextWindow,
    Sequence(String),
}

impl Stop {
    fn reason(&self) -> &'static str {
        match self {
            Self::EndTurn => "end_turn",
            Self::ToolUse => "tool_use",
            Self::MaxTokens => "max_tokens",
            Self::ContextWindow => "model_context_window_exceeded",
            Self::Sequence(_) => "stop_sequence",
        }
    }

    fn sequence(&self) -> Option<&str> {
        match self {
            Self::Sequence(s) => Some(s),
            _ => None,
        }
    }
}

/// Token counts of a finished reply, straight from the engine.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    /// The whole prompt, cached part included.
    pub prompt: u32,
    pub output: u32,
    /// Prompt tokens read from a prefix cache; `None` when the engine does not say.
    pub cached: Option<u32>,
}

impl Usage {
    /// Anthropic's `input_tokens` leaves the cached part out.
    fn json(self) -> Value {
        let mut usage = Map::new();
        let cached = self.cached.map(|c| c.min(self.prompt));
        usage.insert(
            "input_tokens".into(),
            (self.prompt - cached.unwrap_or(0)).into(),
        );
        if let Some(cached) = cached {
            usage.insert("cache_read_input_tokens".into(), cached.into());
        }
        usage.insert("output_tokens".into(), self.output.into());
        usage.into()
    }
}

fn message(id: &str, model: &str, content: Value, stop: Option<&Stop>, usage: Value) -> Value {
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop.map(Stop::reason),
        "stop_sequence": stop.and_then(Stop::sequence),
        "stop_details": null,
        "usage": usage,
    })
}

fn event(out: &mut String, name: &str, data: &Value) {
    out.push_str(&format!("event: {name}\ndata: {data}\n\n"));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    Text,
    Thinking,
    Tool,
}

/// Encodes [`ReplyEvent`]s as the SSE events of one message. Each block is
/// closed before the next opens, and indexes run from 0 without a gap.
#[derive(Debug, Default)]
pub struct SseEncoder {
    open: Option<Block>,
    /// Blocks opened so far.
    blocks: usize,
    /// White space that starts a text block, held until real text follows: a
    /// block of nothing else is not sent (clients replay it, and the API
    /// refuses such a block).
    blank: String,
    arguments: Arguments,
}

impl SseEncoder {
    pub fn new(arguments: Arguments) -> Self {
        Self {
            arguments,
            ..Self::default()
        }
    }

    /// `message_start`. The prompt is not counted yet: `finish` carries the
    /// real counts, which clients take over these.
    pub fn start(&self, out: &mut String, id: &str, model: &str) {
        let usage = json!({"input_tokens": 0, "output_tokens": 0});
        let message = message(id, model, json!([]), None, usage);
        event(
            out,
            "message_start",
            &json!({"type": "message_start", "message": message}),
        );
    }

    pub fn push(&mut self, out: &mut String, reply: &ReplyEvent) {
        match reply {
            ReplyEvent::Text(text) if self.open == Some(Block::Text) => {
                self.delta(out, "text_delta", "text", text)
            }
            ReplyEvent::Text(text) => {
                self.blank.push_str(text);
                if !self.blank.trim_start().is_empty() {
                    let text = std::mem::take(&mut self.blank);
                    self.open(out, Block::Text, &json!({"type": "text", "text": ""}));
                    self.delta(out, "text_delta", "text", &text);
                }
            }
            ReplyEvent::Thinking(text) => {
                if self.open != Some(Block::Thinking) {
                    let start = json!({"type": "thinking", "thinking": "", "signature": ""});
                    self.open(out, Block::Thinking, &start);
                }
                // Empty for a client that asked not to see it.
                if !text.is_empty() {
                    self.delta(out, "thinking_delta", "thinking", text);
                }
            }
            ReplyEvent::Tool { id, name } => {
                let start = json!({"type": "tool_use", "id": id, "name": name, "input": {}});
                self.open(out, Block::Tool, &start);
                self.arguments.start(name);
            }
            ReplyEvent::Input(json) => {
                if let Some(json) = self.arguments.piece(json) {
                    self.delta(out, "input_json_delta", "partial_json", &json)
                }
            }
        }
    }

    /// Closes the message. `extra` fields go on the `message_delta` event.
    pub fn finish(
        &mut self,
        out: &mut String,
        stop: &Stop,
        usage: Usage,
        extra: Map<String, Value>,
    ) {
        if self.blocks == 0 {
            // A client that sees no block asks for the whole reply again.
            self.open(out, Block::Text, &json!({"type": "text", "text": ""}));
        }
        self.close(out);
        let mut delta = json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": stop.reason(),
                "stop_sequence": stop.sequence(),
                "stop_details": null,
            },
            "usage": usage.json(),
        });
        if let Some(fields) = delta.as_object_mut() {
            fields.extend(extra);
        }
        event(out, "message_delta", &delta);
        event(out, "message_stop", &json!({"type": "message_stop"}));
    }

    /// A failure after the stream started. Nothing may follow it.
    pub fn error(out: &mut String, error: &ApiError, request_id: &str) {
        out.push_str(&format!(
            "event: error\ndata: {}\n\n",
            error.body(request_id)
        ));
    }

    fn open(&mut self, out: &mut String, block: Block, start: &Value) {
        self.close(out);
        self.open = Some(block);
        self.blocks += 1;
        let data = json!({
            "type": "content_block_start",
            "index": self.blocks - 1,
            "content_block": start,
        });
        event(out, "content_block_start", &data);
    }

    fn close(&mut self, out: &mut String) {
        self.blank.clear();
        let Some(block) = self.open else { return };
        if block == Block::Thinking {
            self.delta(out, "signature_delta", "signature", SIGNATURE);
        }
        self.open = None;
        let data = json!({"type": "content_block_stop", "index": self.blocks - 1});
        event(out, "content_block_stop", &data);
    }

    /// The per-token frame, written without building a JSON tree.
    fn delta(&self, out: &mut String, kind: &str, field: &str, text: &str) {
        let Some(index) = self.blocks.checked_sub(1).filter(|_| self.open.is_some()) else {
            return;
        };
        let text = serde_json::to_string(text).expect("a string serializes");
        out.push_str(&format!(
            "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\
             \"index\":{index},\"delta\":{{\"type\":\"{kind}\",\"{field}\":{text}}}}}\n\n"
        ));
    }
}

/// Collects [`ReplyEvent`]s into the message of a request that does not stream.
#[derive(Debug, Default)]
pub struct Body {
    blocks: Vec<ReplyEvent>,
    /// The arguments of each call in `blocks`, in order.
    inputs: Vec<String>,
    arguments: Arguments,
}

impl Body {
    pub fn new(arguments: Arguments) -> Self {
        Self {
            arguments,
            ..Self::default()
        }
    }

    pub fn push(&mut self, reply: ReplyEvent) {
        match (reply, self.blocks.last_mut()) {
            (ReplyEvent::Text(text), Some(ReplyEvent::Text(all)))
            | (ReplyEvent::Thinking(text), Some(ReplyEvent::Thinking(all))) => all.push_str(&text),
            (ReplyEvent::Input(json), _) => {
                if let (Some(input), Some(json)) =
                    (self.inputs.last_mut(), self.arguments.piece(&json))
                {
                    input.push_str(&json);
                }
            }
            (reply, _) => {
                if let ReplyEvent::Tool { name, .. } = &reply {
                    self.arguments.start(name);
                    self.inputs.push(String::new());
                }
                self.blocks.push(reply);
            }
        }
    }

    /// The message. A call whose arguments were cut before they were a whole
    /// object is left out: there is no true `input` to show. One the model
    /// finished but wrote wrong stays, so the tool's own error reaches it.
    pub fn finish(
        self,
        id: &str,
        model: &str,
        stop: &Stop,
        usage: Usage,
        extra: Map<String, Value>,
    ) -> Value {
        let mut inputs = self.inputs.into_iter();
        let mut content: Vec<Value> = self
            .blocks
            .into_iter()
            .filter_map(|block| match block {
                ReplyEvent::Text(text) => {
                    (!text.trim().is_empty()).then(|| json!({"type": "text", "text": text}))
                }
                ReplyEvent::Thinking(text) => {
                    Some(json!({"type": "thinking", "thinking": text, "signature": SIGNATURE}))
                }
                ReplyEvent::Tool { id, name } => {
                    let raw = inputs.next().unwrap_or_default();
                    let input = match serde_json::from_str(&raw) {
                        Ok(input) => input,
                        Err(_) if *stop == Stop::ToolUse || is_object(&raw) != Some(true) => {
                            Map::new()
                        }
                        Err(_) => return None,
                    };
                    Some(json!({"type": "tool_use", "id": id, "name": name, "input": input}))
                }
                ReplyEvent::Input(_) => None,
            })
            .collect();
        if content.is_empty() {
            content.push(json!({"type": "text", "text": ""}));
        }
        let mut body = message(id, model, content.into(), Some(stop), usage.json());
        if let Some(fields) = body.as_object_mut() {
            fields.extend(extra);
        }
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(events: &[ReplyEvent], stop: Stop) -> (Vec<Value>, Value) {
        let mut out = String::new();
        let mut sse = SseEncoder::default();
        let mut body = Body::default();
        sse.start(&mut out, "msg_1", "m");
        for e in events {
            sse.push(&mut out, e);
            body.push(e.clone());
        }
        let usage = Usage {
            prompt: 10,
            output: 3,
            cached: Some(4),
        };
        sse.finish(&mut out, &stop, usage, Map::new());
        let frames = out
            .split_terminator("\n\n")
            .map(|frame| {
                let (name, data) = frame.split_once('\n').expect("two lines");
                let data: Value = serde_json::from_str(&data["data: ".len()..]).unwrap();
                assert_eq!(name, format!("event: {}", data["type"].as_str().unwrap()));
                data
            })
            .collect();
        (frames, body.finish("msg_1", "m", &stop, usage, Map::new()))
    }

    /// Rebuilds the message the way the SDKs do, and checks the block rules
    /// they depend on.
    fn accumulate(frames: &[Value]) -> Value {
        let mut message = frames[0]["message"].clone();
        assert_eq!(frames[0]["type"], "message_start");
        let mut inputs: Vec<String> = Vec::new();
        let mut open = None;
        for f in &frames[1..] {
            let blocks = message["content"].as_array_mut().unwrap();
            match f["type"].as_str().unwrap() {
                "content_block_start" => {
                    assert_eq!(open, None, "blocks never interleave");
                    assert_eq!(f["index"], blocks.len(), "indexes have no gap");
                    open = f["index"].as_u64();
                    blocks.push(f["content_block"].clone());
                    inputs.push(String::new());
                }
                "content_block_delta" => {
                    assert_eq!(f["index"].as_u64(), open);
                    let i = open.unwrap() as usize;
                    let d = &f["delta"];
                    match d["type"].as_str().unwrap() {
                        "input_json_delta" => {
                            inputs[i].push_str(d["partial_json"].as_str().unwrap())
                        }
                        "signature_delta" => blocks[i]["signature"] = d["signature"].clone(),
                        kind => {
                            let field = kind.trim_end_matches("_delta");
                            let old = blocks[i][field].as_str().unwrap().to_owned();
                            blocks[i][field] = (old + d[field].as_str().unwrap()).into();
                        }
                    }
                }
                "content_block_stop" => {
                    assert_eq!(f["index"].as_u64(), open.take());
                    let block = blocks.last_mut().unwrap();
                    if block["type"] == "tool_use" && !inputs.last().unwrap().is_empty() {
                        block["input"] = serde_json::from_str(inputs.last().unwrap()).unwrap();
                    }
                }
                "message_delta" => {
                    assert_eq!(open, None);
                    for k in ["stop_reason", "stop_sequence"] {
                        message[k] = f["delta"][k].clone();
                    }
                    message["usage"] = f["usage"].clone();
                }
                "message_stop" => assert_eq!(f, frames.last().unwrap()),
                other => panic!("unexpected event {other}"),
            }
        }
        message
    }

    fn text(s: &str) -> ReplyEvent {
        ReplyEvent::Text(s.into())
    }

    fn tool(id: &str) -> ReplyEvent {
        ReplyEvent::Tool {
            id: id.into(),
            name: "f".into(),
        }
    }

    #[test]
    fn a_stream_adds_up_to_the_whole_message() {
        let events = [
            ReplyEvent::Thinking("why".into()),
            ReplyEvent::Thinking(" not".into()),
            text("\n\n"),
            text("Hi \"you\"\n"),
            text("there"),
            tool("a"),
            ReplyEvent::Input("{\"x\":".into()),
            ReplyEvent::Input("1}".into()),
            tool("b"),
        ];
        let (frames, body) = run(&events, Stop::ToolUse);
        assert_eq!(accumulate(&frames), body);
        assert_eq!(
            body["content"],
            json!([
                {"type": "thinking", "thinking": "why not", "signature": SIGNATURE},
                {"type": "text", "text": "\n\nHi \"you\"\nthere"},
                {"type": "tool_use", "id": "a", "name": "f", "input": {"x": 1}},
                {"type": "tool_use", "id": "b", "name": "f", "input": {}},
            ])
        );
        assert_eq!(body["stop_reason"], "tool_use");
        assert_eq!(
            body["usage"],
            json!({"input_tokens": 6, "cache_read_input_tokens": 4, "output_tokens": 3})
        );
    }

    #[test]
    fn blank_text_before_a_call_is_not_a_block() {
        let (frames, body) = run(&[text("\n"), text(" "), tool("a")], Stop::ToolUse);
        assert_eq!(accumulate(&frames), body);
        assert_eq!(body["content"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn an_empty_reply_still_has_one_block() {
        let (frames, body) = run(&[], Stop::Sequence("END".into()));
        assert_eq!(accumulate(&frames), body);
        assert_eq!(body["content"], json!([{"type": "text", "text": ""}]));
        assert_eq!(body["stop_reason"], "stop_sequence");
        assert_eq!(body["stop_sequence"], "END");
    }

    #[test]
    fn arguments_that_are_no_object_become_an_empty_one() {
        for raw in ["null", "\"Paris\"", "[1]", ""] {
            let events = [tool("t1"), ReplyEvent::Input(raw.into())];
            let (frames, body) = run(&events, Stop::ToolUse);
            assert_eq!(body["content"][0]["input"], json!({}), "{raw}");
            assert!(
                !frames.iter().any(|f| f["type"] == "content_block_delta"),
                "{raw}"
            );
        }
    }

    #[test]
    fn a_call_cut_in_its_arguments_is_left_out_of_a_whole_message() {
        let events = [
            text("ok"),
            tool("a"),
            ReplyEvent::Input("{\"x\": \"un".into()),
        ];
        let (_, body) = run(&events, Stop::MaxTokens);
        assert_eq!(body["content"], json!([{"type": "text", "text": "ok"}]));
        assert_eq!(body["stop_reason"], "max_tokens");
    }

    #[test]
    fn a_finished_call_with_broken_arguments_still_reaches_the_client() {
        let events = [tool("a"), ReplyEvent::Input("{\"x\": 1 2}".into())];
        let (_, body) = run(&events, Stop::ToolUse);
        let call = json!({"type": "tool_use", "id": "a", "name": "f", "input": {}});
        assert_eq!(body["content"], json!([call]));
    }

    #[test]
    fn extra_fields_go_on_the_last_event_and_the_message() {
        let extra: Map<String, Value> = [("cascadia".to_owned(), json!({"receipt": "r"}))]
            .into_iter()
            .collect();
        let mut out = String::new();
        SseEncoder::default().finish(&mut out, &Stop::EndTurn, Usage::default(), extra.clone());
        assert!(out.contains("\"cascadia\":{\"receipt\":\"r\"}"), "{out}");
        let body = Body::default().finish("i", "m", &Stop::EndTurn, Usage::default(), extra);
        assert_eq!(body["cascadia"]["receipt"], "r");
    }
}
