//! Special tokens kept on the default (`LLMPipeline`) path when the API did
//! not render the prompt: the shim must still generate from ids and decode
//! with `decode_ids`, the only decode that keeps marker text (and the only one
//! the API trusts to read markers from).
//!
//! * the engine applies the chat template: the shim's `cb_request_inputs`
//!   branch;
//! * a raw prompt with the template off: its `tok.encode` fallback.
//!
//! Needs a marker-dialect IR (Muse Glimmer 1.5, whose replies carry
//! `<|message|>`) and the hardware to run it:
//!
//!   CASCADIA_MARKER_MODEL=<ir-dir> cargo test -p cascadia-engine-openvino \
//!     --features openvino --test marker_text_kept -- --nocapture
//!
//! CASCADIA_MARKER_DEVICE picks the device (default CPU). Skips when the model
//! is unset. Not checked here: the `<|` escape of ordinary text, since no
//! generation setting makes a reply spell `<|` reliably.
#![cfg(feature = "openvino")]

use cascadia_ov_genai_shim::{GenConfig, LlmPipeline, PluginConfig};

fn cfg(skip_chat_template: bool) -> GenConfig {
    GenConfig {
        max_new_tokens: 64,
        do_sample: false,
        temperature: 0.0,
        num_assistant_tokens: 0,
        max_ngram_size: 0,
        skip_chat_template,
        prompt_templated: false,
        top_p: 1.0,
        top_k: 0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        seed: None,
        keep_special_tokens: true,
    }
}

#[test]
fn kept_special_tokens_reach_untemplated_prompts() {
    let Ok(model) = std::env::var("CASCADIA_MARKER_MODEL") else {
        eprintln!("CASCADIA_MARKER_MODEL not set; skipping");
        return;
    };
    let device = std::env::var("CASCADIA_MARKER_DEVICE").unwrap_or_else(|_| "CPU".into());
    let llm = LlmPipeline::new(&model, &device, &PluginConfig::new()).expect("llm pipeline");

    let templated = llm
        .generate("What is the capital of France?", &cfg(false))
        .expect("engine-templated generate")
        .text;
    eprintln!("engine-templated: {templated:?}");
    assert!(
        templated.contains("<|message|>"),
        "the engine-templated reply lost its marker text (not decoded by decode_ids)"
    );

    let raw = llm
        .generate("The capital of France is", &cfg(true))
        .expect("raw generate")
        .text;
    eprintln!("raw: {raw:?}");
    assert!(!raw.is_empty(), "the raw prompt generated nothing");
}
