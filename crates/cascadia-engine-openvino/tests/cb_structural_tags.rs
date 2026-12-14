//! Structural tags in continuous-batching output.
//!
//! Some tokenizers (Qwen4) mark `<think>`, `</think>`, `<tool_call>` and
//! `</tool_call>` as special tokens. The default decode skips special tokens,
//! so these tags disappear and the API cannot split reasoning or tool calls.
//! At CB pipeline create, the shim finds these tag ids and puts the tag text
//! back into the CB decode. Only the CB path does this: `LLMPipeline` still
//! drops the tags.
//!
//! Two tests:
//!
//! * On a Qwen4-style model, the CB text keeps `</think>`. With the tags
//!   removed, the CB text equals the `LLMPipeline` text, so the splice does
//!   not change the text around the tags.
//! * On a plain LM, where the tags are not special tokens, a prompt that
//!   names the tags gives the same CB and `LLMPipeline` text.
//!
//! Hardware + real IRs are required:
//!
//!   cargo test -p cascadia-engine-openvino --features openvino \
//!     --test cb_structural_tags -- --nocapture
//!
//! with CASCADIA_CB_QWEN4_MODEL=<ir-dir> (tags are special tokens) and
//! CASCADIA_CB_DECODE_MODEL=<ir-dir> (plain LM, see cb_incremental_decode.rs).
//! CASCADIA_CB_DECODE_DEVICE sets the device (default CPU). Each test skips
//! when its model is unset.
#![cfg(feature = "openvino")]

use cascadia_ov_genai_shim::{
    CbPipeline, CbSchedulerConfig, CbStatus, GenConfig, LlmPipeline, PluginConfig,
};

const TAGS: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// Greedy with the chat template, so both pipelines are deterministic.
fn cfg(max_new_tokens: u32) -> GenConfig {
    GenConfig {
        max_new_tokens,
        do_sample: false,
        temperature: 0.0,
        num_assistant_tokens: 0,
        max_ngram_size: 0,
        skip_chat_template: false,
        top_p: 1.0,
        top_k: 0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        seed: None,
    }
}

/// CB text and `LLMPipeline` text for one greedy generation of `prompt`.
fn cb_and_llm(env: &str, prompt: &str, max_new_tokens: u32) -> Option<(String, String)> {
    let Ok(model) = std::env::var(env) else {
        eprintln!("{env} not set; skipping");
        return None;
    };
    let device = std::env::var("CASCADIA_CB_DECODE_DEVICE").unwrap_or_else(|_| "CPU".into());

    let cb = CbPipeline::new(
        &model,
        &device,
        &CbSchedulerConfig::default(),
        &PluginConfig::new(),
    )
    .expect("cb pipeline");
    let mut handle = cb
        .add_request(1, prompt, &cfg(max_new_tokens))
        .expect("cb add_request");
    let mut cb_text = String::new();
    // Bounded: max_new_tokens plus prefill iterations, with slack.
    for _ in 0..4096 {
        cb.step().expect("cb step");
        let read = handle.read().expect("cb read");
        cb_text.push_str(&read.text_delta);
        if read.status != CbStatus::Running {
            assert_eq!(read.status, CbStatus::Finished, "cb request did not finish");
            break;
        }
    }
    drop(handle);
    drop(cb);

    let llm = LlmPipeline::new(&model, &device, &PluginConfig::new()).expect("llm pipeline");
    let llm_text = llm
        .generate(prompt, &cfg(max_new_tokens))
        .expect("llm generate")
        .text;
    eprintln!("cb : {cb_text:?}");
    eprintln!("llm: {llm_text:?}");
    Some((cb_text, llm_text))
}

#[test]
fn cb_keeps_special_think_tags_on_a_qwen4_style_model() {
    // A short question, so the reasoning ends well before the token cap.
    let Some((cb, llm)) = cb_and_llm("CASCADIA_CB_QWEN4_MODEL", "What is 2 + 2?", 512) else {
        return;
    };
    assert!(
        cb.contains("</think>"),
        "CB text has no </think>; the structural tag was stripped"
    );
    let stripped = TAGS.iter().fold(cb, |t, tag| t.replace(tag, ""));
    assert_eq!(
        stripped, llm,
        "CB text without the tags differs from the LLMPipeline text"
    );
}

#[test]
fn cb_matches_llm_pipeline_on_a_plain_model_when_the_prompt_names_the_tags() {
    let prompt = "Explain in two sentences what the <think> and <tool_call> tags mean.";
    let Some((cb, llm)) = cb_and_llm("CASCADIA_CB_DECODE_MODEL", prompt, 64) else {
        return;
    };
    assert_eq!(cb, llm, "CB and LLMPipeline disagree on a plain model");
}
