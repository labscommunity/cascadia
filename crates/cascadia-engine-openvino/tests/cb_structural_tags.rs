//! Structural tags in continuous-batching output.
//!
//! Some tokenizers (Qwen4) mark `<think>`, `</think>`, `<tool_call>` and
//! `</tool_call>` as special tokens. The default decode skips special tokens,
//! so these tags disappear and the API cannot split reasoning or tool calls.
//! At CB pipeline create, the shim finds these tag ids and puts the tag text
//! back into the CB decode. Only the CB path does this: the non-CB pipeline
//! still drops the tags.
//!
//! On a Qwen4-style model, the CB text keeps `</think>`. With the tags
//! removed, the CB text equals the non-CB text, so the splice does not change
//! the text around the tags. The reference is `VLMPipeline` for a VLM-layout
//! export and `LLMPipeline` otherwise, as in `genai.rs`.
//!
//! Hardware + a real IR are required:
//!
//!   cargo test -p cascadia-engine-openvino --features openvino \
//!     --test cb_structural_tags -- --nocapture
//!
//! with CASCADIA_CB_QWEN4_MODEL=<ir-dir> (tags are special tokens).
//! CASCADIA_CB_DECODE_DEVICE sets the device (default CPU). The test skips
//! when the model is unset.
#![cfg(feature = "openvino")]

use std::path::Path;

use cascadia_ov_genai_shim::{
    CbFinish, CbPipeline, CbSchedulerConfig, CbStatus, GenConfig, LlmPipeline, PluginConfig,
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

#[test]
fn cb_keeps_special_think_tags_on_a_qwen4_style_model() {
    let Ok(model) = std::env::var("CASCADIA_CB_QWEN4_MODEL") else {
        eprintln!("CASCADIA_CB_QWEN4_MODEL not set; skipping");
        return;
    };
    let device = std::env::var("CASCADIA_CB_DECODE_DEVICE").unwrap_or_else(|_| "CPU".into());
    // A short question, so the reasoning ends well before the token cap.
    let prompt = "What is 2 + 2?";
    let max_new_tokens = 2048;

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
    let mut finish = None;
    // Bounded: max_new_tokens plus prefill iterations, with slack.
    for _ in 0..8192 {
        cb.step().expect("cb step");
        let read = handle.read().expect("cb read");
        cb_text.push_str(&read.text_delta);
        if read.status != CbStatus::Running {
            assert_eq!(read.status, CbStatus::Finished, "cb request did not finish");
            finish = Some(read.finish);
            break;
        }
    }
    drop(handle);
    drop(cb);
    eprintln!("cb : {cb_text:?}");
    let finish = finish.expect("cb request still running after the step bound");
    // A cut at the cap can fall inside the reasoning, before `</think>`.
    // That is not a stripped tag, so require a natural stop first.
    assert_ne!(
        finish,
        CbFinish::Length,
        "cb request hit the {max_new_tokens}-token cap; raise the cap"
    );

    // Pick the reference pipeline by layout, as genai.rs does.
    // LLMPipeline fails on a VLM-layout export.
    let dir = Path::new(&model);
    let is_vlm_layout = dir.join("openvino_language_model.xml").exists()
        && !dir.join("openvino_model.xml").exists();
    let reference = if is_vlm_layout {
        LlmPipeline::vlm(&model, &device, false, false, &PluginConfig::new())
    } else {
        LlmPipeline::new(&model, &device, &PluginConfig::new())
    }
    .expect("reference pipeline");
    let ref_text = reference
        .generate(prompt, &cfg(max_new_tokens))
        .expect("reference generate")
        .text;
    eprintln!("ref: {ref_text:?}");

    assert!(
        cb_text.contains("</think>"),
        "CB text has no </think>; the structural tag was stripped"
    );
    let stripped = TAGS.iter().fold(cb_text, |t, tag| t.replace(tag, ""));
    assert_eq!(
        stripped, ref_text,
        "CB text without the tags differs from the non-CB pipeline text"
    );
}
