use serde_json::{json, Value};

use super::*;

const OLD: Version = Version::V2023_06_01;
const NEW: Version = Version::V2026_10_21;

/// A valid request with `fields` set on top.
fn with(fields: Value) -> Value {
    let mut body = json!({
        "model": "m",
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": "hi"}],
    });
    for (k, v) in fields.as_object().unwrap() {
        body[k] = v.clone();
    }
    body
}

fn parse_on(version: Version, fields: Value) -> Result<Request> {
    parse_messages(with(fields).to_string().as_bytes(), version)
}

fn ok(fields: Value) -> Request {
    parse_on(OLD, fields).unwrap()
}

fn refused(fields: Value) -> String {
    let e = parse_on(OLD, fields).unwrap_err();
    assert_eq!(e.status, 400);
    e.message
}

fn turns(messages: Value) -> Vec<Turn> {
    ok(json!({ "messages": messages })).turns
}

fn user(s: &str) -> Turn {
    Turn::User(s.into())
}

fn call(id: &str) -> Value {
    json!({"type": "tool_use", "id": id, "name": "f", "input": {"b": 1, "a": 2}})
}

fn result(id: &str, content: Value) -> Value {
    json!({"type": "tool_result", "tool_use_id": id, "content": content})
}

fn after_call(blocks: Value) -> Value {
    json!([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [call("t1")]},
        {"role": "user", "content": blocks},
    ])
}

/// What Claude Code 2.1.358 sends to a model name it does not know.
#[test]
fn claude_code_request_is_accepted() {
    let r = ok(json!({
        "max_tokens": 32000,
        "stream": true,
        "metadata": {"user_id": "u"},
        "thinking": {"type": "adaptive", "display": "omitted"},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        "output_config": {"effort": "high"},
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=1; cch=ab;"},
            {"type": "text", "text": "You are an agent.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Be brief."},
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "system", "content": "reminder"},
        ],
        "tools": [
            {"name": "Read", "description": "reads", "input_schema": {"type": "object"}},
            {"name": "Later", "input_schema": {"type": "object"}, "defer_loading": true},
        ],
    }));
    assert_eq!(
        r.turns,
        [
            Turn::System("You are an agent.\nBe brief.".into()),
            user("hi\n<system>\nreminder\n</system>"),
        ]
    );
    assert_eq!(r.tools.len(), 1, "a deferred tool stays out of the prompt");
    assert_eq!(r.thinking, Thinking::On { hide: true });
    assert_eq!(r.effort.as_deref(), Some("high"));
    assert!(r.stream);
}

#[test]
fn a_tool_loop_keeps_order_ids_and_the_client_s_argument_text() {
    let body = r#"{"model":"m","max_tokens":9,"messages":[
        {"role":"user","content":"go"},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":"hm","signature":"any"},
            {"type":"text","text":"ok"},
            {"type":"tool_use","id":"t1","name":"f","input":{"b": 1, "a":2}},
            {"type":"tool_use","id":"t2","name":"g","input":{}}]},
        {"role":"user","content":[
            {"type":"text","text":"and then"},
            {"type":"tool_result","tool_use_id":"t2","content":"two","is_error":true},
            {"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"one"}]}]}]}"#;
    let r = parse_messages(body.as_bytes(), OLD).unwrap();
    assert_eq!(
        r.turns,
        [
            user("go"),
            Turn::Assistant {
                text: "ok".into(),
                thinking: "hm".into(),
                calls: vec![
                    Call {
                        id: "t1".into(),
                        name: "f".into(),
                        input: r#"{"b": 1, "a":2}"#.into()
                    },
                    Call {
                        id: "t2".into(),
                        name: "g".into(),
                        input: "{}".into()
                    },
                ],
            },
            Turn::ToolResult {
                id: "t2".into(),
                name: "g".into(),
                text: "Error: two".into()
            },
            Turn::ToolResult {
                id: "t1".into(),
                name: "f".into(),
                text: "one".into()
            },
            user("and then"),
        ]
    );
}

#[test]
fn consecutive_messages_of_one_role_are_one_turn() {
    let t = turns(json!([
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},
        {"role": "assistant", "content": "c"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "d"},
    ]));
    assert_eq!(t.len(), 3);
    assert_eq!(t[0], user("a\nb"));
    // A reply cut while it was still thinking leaves nothing to show the model.
    let t = turns(json!([
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hm", "signature": "s"},
            {"type": "text", "text": ""},
        ]},
        {"role": "user", "content": "b"},
    ]));
    assert_eq!(t, [user("a\nb")]);
    // Results may arrive one message at a time.
    let t = turns(json!([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [call("t1"), call("t2")]},
        {"role": "user", "content": [result("t1", json!("1"))]},
        {"role": "user", "content": [result("t2", json!("2"))]},
    ]));
    assert_eq!(t.len(), 4);
}

#[test]
fn a_call_and_its_result_must_pair_up() {
    let missing = refused(json!({"messages": after_call(json!("no result"))}));
    assert!(
        missing.starts_with(
            "messages.1: `tool_use` ids were found without `tool_result` blocks immediately \
             after: t1."
        ),
        "{missing}"
    );
    let unexpected = refused(json!({"messages": after_call(json!([result("nope", json!("x"))]))}));
    assert!(
        unexpected.contains("unexpected `tool_use_id` found in `tool_result` blocks: nope"),
        "{unexpected}"
    );
}

#[test]
fn a_conversation_must_end_with_the_user() {
    for last in [json!("Sure, "), json!([{"type": "text", "text": "Sure"}])] {
        let e = refused(json!({"messages": [
            {"role": "user", "content": "hi"}, {"role": "assistant", "content": last}]}));
        assert!(
            e.contains("does not support assistant message prefill"),
            "{e}"
        );
    }
    assert!(refused(json!({"messages": []})).starts_with("messages"));
    assert!(
        refused(json!({"messages": [{"role": "user", "content": ""}]})).starts_with("messages")
    );
}

#[test]
fn a_tool_reference_brings_a_deferred_tool_in() {
    let tools = json!([
        {"name": "f", "input_schema": {"type": "object"}},
        {"name": "Later", "input_schema": {"type": "object"}, "defer_loading": true},
    ]);
    let found = json!([{"type": "tool_reference", "tool_name": "Later"}]);
    let r = ok(json!({"tools": tools, "messages": after_call(json!([result("t1", found)]))}));
    assert_eq!(r.tools.len(), 2);
    assert!(matches!(&r.turns[2], Turn::ToolResult { text, .. } if text.contains("`Later`")));
}

#[test]
fn an_image_ends_a_request_only_when_a_person_sent_it() {
    let image = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}});
    let e = refused(json!({"messages": [{"role": "user", "content": [image]}]}));
    assert_eq!(
        e,
        "messages.0.content.0: image input is not supported by this model"
    );
    let pdf = json!({"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": ""}});
    let t = turns(after_call(json!([result("t1", json!([image, pdf]))])));
    assert!(
        matches!(&t[2], Turn::ToolResult { text, .. } if text.contains("cannot read images") && text.contains("document"))
    );
    // Claude Code puts a PDF a tool read next to the result.
    let t = turns(after_call(json!([result("t1", json!("read")), pdf])));
    assert!(matches!(&t[3], Turn::User(text) if text.contains("document")));
    // Clients send the history again each turn: refused there, it would end the session.
    let t = turns(json!([
        {"role": "user", "content": [{"type": "text", "text": "look"}, image, pdf]},
        {"role": "assistant", "content": "I can't."},
        {"role": "user", "content": "go on"},
    ]));
    assert!(
        matches!(&t[0], Turn::User(text) if text.starts_with("look\n[An image was here.") && text.contains("document"))
    );
}

#[test]
fn results_are_matched_to_calls_by_id_in_order() {
    let named =
        |id: &str, name: &str| json!({"type": "tool_use", "id": id, "name": name, "input": {}});
    let calls = json!([
        named("a", "f"),
        named("b", "g"),
        named("a", "h"),
        named("c", "i")
    ]);
    let messages = |results: Value| {
        json!([
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": calls},
            {"role": "user", "content": results},
        ])
    };
    let r = |id| result(id, json!("r"));
    let names: Vec<_> = turns(messages(json!([r("b"), r("a"), r("c"), r("a")])))
        .into_iter()
        .filter_map(|t| match t {
            Turn::ToolResult { name, .. } => Some(name),
            _ => None,
        })
        .collect();
    assert_eq!(names, ["g", "f", "i", "h"]);
    let e = refused(json!({"messages": messages(json!([r("a")]))}));
    assert!(e.contains("immediately after: b, a, c."), "{e}");
    let e = refused(json!({"messages": messages(json!([r("b"), r("b")]))}));
    assert!(e.contains("unexpected `tool_use_id`"), "{e}");
}

#[test]
fn documents_and_search_results_are_read_as_text() {
    let blocks = json!([
        {"type": "document", "title": "T", "source": {"type": "text", "media_type": "text/plain", "data": "body"}},
        {"type": "search_result", "source": "u", "title": "S", "content": [{"type": "text", "text": "found"}]},
    ]);
    // `media_type` is part of the source.
    let t = turns(json!([{"role": "user", "content": blocks}]));
    assert_eq!(
        t,
        [user(
            "<document>\nTitle: T\nbody\n</document>\n\
             <search_result>\nTitle: S\nSource: u\nfound\n</search_result>"
        )]
    );
    let cited = json!([{"type": "document", "citations": {"enabled": true}, "source": {"type": "text", "data": "b"}}]);
    assert_eq!(
        refused(json!({"messages": [{"role": "user", "content": cited}]})),
        "messages.0.content.0.document.citations: Extra inputs are not permitted"
    );
}

#[test]
fn a_turn_scoped_system_message_is_gone_once_the_user_speaks_again() {
    let scoped = json!({"role": "system", "clear_at": "next_user_message", "content": "short"});
    let messages = |more: Value| {
        let mut m = vec![json!({"role": "user", "content": "a"}), scoped.clone()];
        m.extend(more.as_array().unwrap().iter().cloned());
        turns(json!(m))
    };
    assert_eq!(messages(json!([])), [user("a\n<system>\nshort\n</system>")]);
    let later = messages(json!([
        {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]));
    assert_eq!(later[0], user("a"));
}

#[test]
fn an_effort_set_on_a_later_turn_wins() {
    let r = ok(json!({"output_config": {"effort": "low"}, "messages": [
        {"role": "user", "content": "a"},
        {"role": "system", "content": [], "output_config": {"effort": "max"}},
    ]}));
    assert_eq!(r.effort.as_deref(), Some("max"));
    assert_eq!(r.turns, [user("a")]);
}

/// The tool runners of the SDKs send `thread`, and go on without it only on this code.
#[test]
fn a_thread_is_refused_with_the_code_the_sdks_look_for() {
    let e = parse_on(OLD, json!({"thread": {"type": "create"}})).unwrap_err();
    let body: Value = serde_json::from_str(&e.body("req_1")).unwrap();
    let code = &body["error"]["details"]["error_code"];
    assert_eq!(code, "thread_unsupported_request");
}

/// The texts Claude Code matches to repair a request on its own.
#[test]
fn unsupported_fields_are_named_in_the_words_clients_recover_from() {
    for (field, value, at) in [
        ("safeguards", json!({}), "safeguards"),
        (
            "context_management",
            json!({"edits": [{"type": "clear_tool_uses_20250919"}]}),
            "context_management",
        ),
        (
            "output_config",
            json!({"task_budget": {"type": "tokens", "total": 1}}),
            "output_config.task_budget",
        ),
        ("mcp_servers", json!([]), "mcp_servers"),
        ("thread", json!({"type": "create"}), "thread"),
        ("container", json!("c"), "container"),
        ("fallbacks", json!([]), "fallbacks"),
        ("inference_geo", json!("us"), "inference_geo"),
        ("made_up", json!(1), "made_up"),
    ] {
        assert_eq!(
            refused(json!({ field: value })),
            format!("{at}: Extra inputs are not permitted")
        );
    }
    let hosted = refused(json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]}));
    assert!(
        hosted.starts_with("tools.0: Input tag 'web_search_20250305' found using 'type'"),
        "{hosted}"
    );
    let e = refused(json!({"speed": "fast"}));
    assert_eq!(e, "speed: only `standard` is supported");
    for kind in ["container_upload", "compaction", "tool_addition"] {
        let e = refused(json!({"messages": [{"role": "user", "content": [{"type": kind}]}]}));
        assert!(e.contains(&format!("Input tag '{kind}'")), "{e}");
    }
    let tool = json!({"name": "f", "input_schema": {"type": "object"}, "allowed_callers": ["code_execution_20250825"]});
    let e = refused(json!({"tools": [tool]}));
    assert!(e.starts_with("tools.0.custom.allowed_callers"), "{e}");
    // An unset field is no field.
    ok(json!({"safeguards": null, "container": null}));
}

#[test]
fn what_cannot_change_the_reply_is_accepted() {
    let r = ok(json!({
        "metadata": {"user_id": "u"}, "service_tier": "auto", "speed": "standard",
        "tools": [{
            "name": "f", "description": "d", "input_schema": {"type": "object"}, "strict": true,
            "eager_input_streaming": true, "allowed_callers": ["direct"],
            "input_examples": [{"a": 1}],
        }],
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": [
                {"type": "redacted_thinking", "data": "x"}, {"type": "text", "text": "b"},
            ]},
            {"role": "user", "content": "c"},
        ],
    }));
    let shown = r.tools[0].description.as_deref();
    assert_eq!(shown, Some("d\n\nExample inputs:\n{\"a\":1}"));
    let Turn::Assistant { text, thinking, .. } = &r.turns[1] else {
        panic!("{:?}", r.turns);
    };
    assert_eq!((text.as_str(), thinking.as_str()), ("b", ""));
}

#[test]
fn sampling_parameters_follow_the_api_version() {
    let sampling = json!({"temperature": 0.5, "top_p": 0.9, "top_k": 5});
    let r = ok(sampling.clone());
    assert_eq!(
        (r.temperature, r.top_p, r.top_k),
        (Some(0.5), Some(0.9), Some(5))
    );
    assert_eq!(
        parse_on(NEW, sampling).unwrap_err().message,
        "temperature: Extra inputs are not permitted"
    );
    assert!(refused(json!({"temperature": 1.5})).starts_with("temperature: "));
}

#[test]
fn every_form_of_thinking_is_read() {
    for (value, want) in [
        (json!({"type": "disabled"}), Thinking::Off),
        (json!({"type": "adaptive"}), Thinking::On { hide: false }),
        (
            json!({"type": "enabled", "budget_tokens": 1024}),
            Thinking::On { hide: false },
        ),
    ] {
        assert_eq!(ok(json!({ "thinking": value })).thinking, want);
    }
    assert!(refused(json!({"thinking": {"type": "enabled"}})).contains("budget_tokens"));
    assert!(
        refused(json!({"thinking": {"type": "enabled", "budget_tokens": 4096}}))
            .contains("must be greater than `thinking.budget_tokens`")
    );
    assert!(refused(json!({"thinking": {"type": "between_tools"}})).contains("not supported"));
}

#[test]
fn nested_json_no_reader_takes_is_refused_by_name() {
    // Half of an emoji, as JavaScript writes a string cut in its middle.
    let half = r#"{"type": "object", "description": "\ud83d"}"#;
    let deep = format!("{}1{}", "{\"a\":".repeat(200), "}".repeat(200));
    for bad in [half, deep.as_str()] {
        for (body, field) in [
            (
                format!(r#""tools": [{{"name": "f", "input_schema": {bad}}}]"#),
                "tools.0.custom.input_schema: ",
            ),
            (
                format!(
                    r#""output_config": {{"format": {{"type": "json_schema", "schema": {bad}}}}}"#
                ),
                "output_config.format.schema: ",
            ),
        ] {
            let body = format!(
                r#"{{"model": "m", "max_tokens": 9, {body},
                    "messages": [{{"role": "user", "content": "hi"}}]}}"#
            );
            let e = parse_messages(body.as_bytes(), Version::V2023_06_01).unwrap_err();
            assert_eq!(e.status, 400);
            assert!(e.message.starts_with(field), "{}", e.message);
        }
    }
}

#[test]
fn a_tool_choice_the_engine_cannot_force_is_refused() {
    let tools = json!([{"name": "f", "input_schema": {"type": "object"}, "strict": true}]);
    let choose = |choice: Value| ok(json!({"tools": tools, "tool_choice": choice}));
    let none = Features::default();
    choose(json!({"type": "auto"})).check(none).unwrap();
    choose(json!({"type": "none"})).check(none).unwrap();
    for choice in [json!({"type": "any"}), json!({"type": "tool", "name": "f"})] {
        let r = choose(choice);
        assert!(r
            .check(none)
            .unwrap_err()
            .message
            .starts_with("tool_choice: "));
        let forced = Features {
            forced_tool_choice: true,
            ..none
        };
        r.check(forced).unwrap();
    }
    assert!(choose(json!({"type": "auto", "disable_parallel_tool_use": true})).single_call);
    assert!(
        refused(json!({"tools": tools, "tool_choice": {"type": "tool", "name": "x"}}))
            .contains("'x' not found")
    );
}

#[test]
fn a_schema_is_refused_where_nothing_enforces_it() {
    let schema = json!({"type": "json_schema", "schema": {"type": "object"}});
    let yes = Features {
        json_schema: true,
        ..Features::default()
    };
    for body in [
        json!({"output_config": {"format": schema}}),
        json!({"output_format": schema}),
    ] {
        let r = ok(body.clone());
        assert_eq!(r.json_schema.as_deref(), Some(r#"{"type":"object"}"#));
        r.check(yes).unwrap();
        assert_eq!(
            r.check(Features::default()).unwrap_err().message,
            "output_config.format: Extra inputs are not permitted"
        );
        let mut tooled = body;
        tooled["tools"] = json!([{"name": "f", "input_schema": {}}]);
        assert!(ok(tooled).check(yes).is_err());
    }
}

#[test]
fn counting_takes_the_prompt_fields_only() {
    let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let r = parse_count(body.to_string().as_bytes(), NEW).unwrap();
    assert_eq!(r.max_tokens, 0);
    let mut extra = body;
    extra["max_tokens"] = json!(5);
    assert_eq!(
        parse_count(extra.to_string().as_bytes(), NEW)
            .unwrap_err()
            .message,
        "max_tokens: Extra inputs are not permitted"
    );
}

#[test]
fn malformed_bodies_say_what_is_wrong() {
    for body in ["", "[]", "{", "\"x\""] {
        let e = parse_messages(body.as_bytes(), OLD).unwrap_err();
        assert_eq!(e.status, 400);
        assert!(e.message.contains("valid JSON object"), "{}", e.message);
    }
    for (fields, want) in [
        (json!({"model": null}), "model: Field required"),
        (json!({"max_tokens": null}), "max_tokens: Field required"),
        (json!({"max_tokens": -1}), "max_tokens: Input should be"),
        (
            json!({"messages": "x"}),
            "messages: Input should be a valid list",
        ),
        (
            json!({"messages": [{"role": "user", "content": [{"type": "text"}]}]}),
            "messages.0.content.0.text.text: Field required",
        ),
        (
            json!({"messages": [{"role": "tool", "content": "x"}]}),
            "messages: Unexpected role \"tool\"",
        ),
        (
            json!({"tools": [{"name": "a b", "input_schema": {}}]}),
            "tools.0.custom.name: ",
        ),
    ] {
        let e = refused(fields);
        assert!(e.starts_with(want), "{e} / {want}");
    }
    assert!(Version::from_header(Some("2020-01-01")).is_err());
    assert_eq!(Version::from_header(None), Ok(OLD));
}
