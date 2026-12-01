//! The stateful engine counts a queued prompt for its limit check with a
//! tokenizer of its own ([`StandaloneTokenizer`]), not the pipeline's, so the
//! count never touches a pipeline that is generating. This checks, on a real
//! model, that the two count every prompt the same and so refuse and accept
//! the same prompts. Needs the `openvino` feature and
//! `CASCADIA_COUNT_PARITY_MODEL` naming an ov-genai model directory
//! (`CASCADIA_COUNT_PARITY_DEVICE` defaults to CPU):
//!
//! ```text
//! CASCADIA_COUNT_PARITY_MODEL=/path/to/Qwen3-0.6B-int4-ov \
//!   cargo test -p cascadia-engine-openvino --features openvino \
//!   --test prompt_count_parity -- --ignored --nocapture --test-threads 1
//! ```
#![cfg(feature = "openvino")]

use std::path::Path;

use cascadia_api::{
    load_chat_template_config, load_chat_template_config_at, ChatMessage, ChatPromptRenderer,
};
use cascadia_engine::{Builder, Engine, EngineError};
use cascadia_engine_openvino::OvGenaiBuilder;
use cascadia_ov_genai_shim::{LlmPipeline, PluginConfig, StandaloneTokenizer};
use cascadia_types::{GenerationTask, PeerLayout, ShardSpec};

/// The model's chat template, found as the CLI finds it for ov-genai
/// (`tokenizer/` first, then the model root).
fn chat_template(dir: &Path) -> cascadia_api::ChatTemplateConfig {
    let sub = load_chat_template_config(dir);
    if sub.template.is_some() {
        sub
    } else {
        load_chat_template_config_at(dir)
    }
}

fn msg(role: &str, content: &str) -> ChatMessage {
    ChatMessage {
        role: role.into(),
        content: content.into(),
        name: None,
        tool_calls: None,
        tool_call_id: None,
    }
}

/// Count `text` both ways and require the same count.
fn same_count(pipe: &LlmPipeline, tok: &StandaloneTokenizer, what: &str, text: &str) -> u32 {
    let by_pipe = pipe.count_tokens(text).expect("pipeline count");
    let by_tok = tok.count_tokens(text).expect("standalone count");
    println!("{what}: pipeline {by_pipe}, standalone {by_tok}");
    assert_eq!(
        by_tok, by_pipe,
        "{what}: the standalone tokenizer counts differently"
    );
    by_pipe
}

#[tokio::test]
#[ignore = "needs CASCADIA_COUNT_PARITY_MODEL and OpenVINO"]
async fn standalone_tokenizer_counts_like_the_pipeline() {
    let dir = std::env::var("CASCADIA_COUNT_PARITY_MODEL").expect("CASCADIA_COUNT_PARITY_MODEL");
    let device = std::env::var("CASCADIA_COUNT_PARITY_DEVICE").unwrap_or_else(|_| "CPU".into());
    let plugin = PluginConfig::new();
    let pipe = LlmPipeline::new(&dir, &device, &plugin).expect("pipeline");
    let tok = StandaloneTokenizer::new(&dir, &plugin).expect("standalone tokenizer");

    // A plain prompt.
    same_count(
        &pipe,
        &tok,
        "plain",
        "Explain how rainbows form, in two sentences.",
    );

    // A chat prompt rendered by the API's renderer from the model's own
    // template, as the engine receives it (thinking off: the API renders the
    // template itself). The count adds special tokens as admission does.
    let cfg = chat_template(Path::new(&dir));
    assert!(cfg.template.is_some(), "the model ships a chat template");
    let rendered = ChatPromptRenderer::new(&cfg)
        .render_with_opts(
            &[
                msg("system", "You are terse."),
                msg("user", "Name three primary colours."),
                msg("assistant", "Red, yellow, blue."),
                msg("user", "And the secondary ones?"),
            ],
            None,
            false,
        )
        .expect("render");
    println!("chat-templated prompt: {rendered:?}");
    same_count(&pipe, &tok, "chat-templated", &rendered);

    // A long prompt close to a small limit: every length from 5 under the
    // limit to 5 over it is counted the same, so it is refused or accepted
    // the same, and the engine's own admission (built as the server builds
    // it, with its separate tokenizer) decides as the pipeline's count does.
    let words: Vec<String> = (0..160)
        .map(|i| {
            format!(
                "{} ",
                ["river", "stone", "lantern", "maple", "orbit"][i % 5]
            )
        })
        .collect();
    let full: String = words.concat();
    let limit = same_count(&pipe, &tok, "long", &full) / 2;
    let mut b =
        Box::new(OvGenaiBuilder::new(dir.clone(), device.clone()).with_prompt_token_limit(limit));
    b.connect(PeerLayout::single_stage())
        .await
        .expect("connect");
    b.load(ShardSpec::single_stage("parity", device.clone()))
        .await
        .expect("load");
    let engine = b.build().expect("build");
    let admission = engine.submit_admission().expect("admission");
    let (mut refused, mut accepted) = (0, 0);
    for n in 1..=words.len() {
        let prompt: String = words[..n].concat();
        let count = pipe.count_tokens(&prompt).expect("pipeline count");
        if count + 5 < limit {
            continue;
        }
        if count > limit + 5 {
            break;
        }
        same_count(&pipe, &tok, &format!("long[{n} words]"), &prompt);
        let over = count > limit;
        let checked = admission.check(&GenerationTask::new(format!("p{n}"), prompt));
        match (over, &checked) {
            (true, Err(EngineError::PromptTooLong(_))) => refused += 1,
            (false, Ok(())) => accepted += 1,
            _ => panic!("{count} tokens against limit {limit}: admission gave {checked:?}"),
        }
    }
    println!("limit {limit}: {accepted} accepted, {refused} refused, as the pipeline counts");
    assert!(
        accepted > 0 && refused > 0,
        "both sides of the limit were checked"
    );
}
