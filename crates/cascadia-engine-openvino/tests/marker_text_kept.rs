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
//! is unset. The `<|` escape of ordinary text is checked on a raw prompt the
//! model completes with F#'s backward pipe (`<|`).
#![cfg(feature = "openvino")]

use cascadia_ov_genai_shim::{GenConfig, LlmPipeline, PluginConfig};

fn cfg(skip_chat_template: bool, keep_special_tokens: bool) -> GenConfig {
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
        keep_special_tokens,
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
        .generate("What is the capital of France?", &cfg(false, true))
        .expect("engine-templated generate")
        .text;
    eprintln!("engine-templated: {templated:?}");
    assert!(
        templated.contains("<|message|>"),
        "the engine-templated reply lost its marker text (not decoded by decode_ids)"
    );

    let raw = llm
        .generate("The capital of France is", &cfg(true, true))
        .expect("raw generate")
        .text;
    eprintln!("raw: {raw:?}");
    assert!(!raw.is_empty(), "the raw prompt generated nothing");
}

/// A `<|` that opens a special token's text (`<|name|>`), not ordinary text.
fn opens_special(rest: &str) -> bool {
    let name = &rest[2..];
    let end = name
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(name.len());
    end > 0 && name[end..].starts_with("|>")
}

/// With special tokens kept, a `<|` the model writes as text comes back as
/// `< |` (so it cannot pass for a marker); with them skipped, as written.
#[test]
fn kept_special_tokens_escape_a_spelled_bar() {
    let Ok(model) = std::env::var("CASCADIA_MARKER_MODEL") else {
        eprintln!("CASCADIA_MARKER_MODEL not set; skipping");
        return;
    };
    let device = std::env::var("CASCADIA_MARKER_DEVICE").unwrap_or_else(|_| "CPU".into());
    let llm = LlmPipeline::new(&model, &device, &PluginConfig::new()).expect("llm pipeline");
    let prompt = "In F#, `x |> f` pipes x forward into f. The backward pipe operator \
                  is written `<|`, so the same call reads `f";

    let kept = llm.generate(prompt, &cfg(true, true)).expect("kept").text;
    eprintln!("kept: {kept:?}");
    assert!(
        kept.contains("< |"),
        "no escaped backward pipe in the kept reply: {kept:?}"
    );
    for (at, _) in kept.match_indices("<|") {
        assert!(
            opens_special(&kept[at..]),
            "a bare `<|` at {at} in the kept reply: {kept:?}"
        );
    }

    let skipped = llm
        .generate(prompt, &cfg(true, false))
        .expect("skipped")
        .text;
    eprintln!("skipped: {skipped:?}");
    assert!(
        skipped.contains("<|"),
        "the skipped reply has no backward pipe: {skipped:?}"
    );
}
