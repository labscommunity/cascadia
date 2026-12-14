//! Long-output parity for the continuous-batching incremental detokenizer.
//!
//! The shim does not decode all generated ids on each CB read. It commits a
//! verified prefix when the uncommitted tail reaches 32 tokens, and then
//! decodes only the tail. A bad cut point corrupts or duplicates text, but it
//! does not cause an error. The short chat-template parity test (32 tokens)
//! reaches at most one compaction, so this test generates enough tokens for
//! several compactions.
//!
//! `LLMPipeline` decodes the full sequence in one call. With greedy decoding,
//! the joined CB `text_delta`s must equal its text byte for byte.
//!
//! Hardware + a real IR are required:
//!
//!   cargo test -p cascadia-engine-openvino --features openvino \
//!     --test cb_incremental_decode -- --nocapture
//!
//! with CASCADIA_CB_DECODE_MODEL=<ir-dir> (a plain LM IR where CB and
//! LLMPipeline agree, see cb_chat_template_parity.rs) and optionally
//! CASCADIA_CB_DECODE_DEVICE (default CPU). Skips when the model is unset.
#![cfg(feature = "openvino")]

use cascadia_ov_genai_shim::{
    CbPipeline, CbSchedulerConfig, CbStatus, GenConfig, LlmPipeline, PluginConfig,
};

/// Greedy, so both pipelines are deterministic and a diff means the decode
/// differed, not the sampling.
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

/// One CB generation: the joined text and the sum of the reported tokens.
fn cb_generate(pipe: &CbPipeline, id: u64, prompt: &str, max_new_tokens: u32) -> (String, u32) {
    let mut handle = pipe
        .add_request(id, prompt, &cfg(max_new_tokens))
        .expect("cb add_request");
    let mut text = String::new();
    let mut tokens = 0u32;
    // Bounded: max_new_tokens plus prefill iterations, with slack.
    for _ in 0..4096 {
        pipe.step().expect("cb step");
        let read = handle.read().expect("cb read");
        // A re-anchor means a later decode did not extend the earlier one.
        // A bad compaction cut is one way to cause that.
        assert!(!read.resynced, "cb read re-anchored after {tokens} tokens");
        text.push_str(&read.text_delta);
        tokens += read.new_tokens;
        if read.status != CbStatus::Running {
            assert_eq!(read.status, CbStatus::Finished, "cb request did not finish");
            break;
        }
    }
    (text, tokens)
}

/// Model path and device, or `None` (with the reason printed).
fn model() -> Option<(String, String)> {
    let Ok(model) = std::env::var("CASCADIA_CB_DECODE_MODEL") else {
        eprintln!("CASCADIA_CB_DECODE_MODEL not set; skipping");
        return None;
    };
    let device = std::env::var("CASCADIA_CB_DECODE_DEVICE").unwrap_or_else(|_| "CPU".into());
    Some((model, device))
}

/// CB text must equal the one-shot decode for each prompt, over at least
/// `min_tokens` generated tokens. Returns the CB texts.
fn assert_cb_matches_llm(
    model: &str,
    device: &str,
    prompts: &[&str],
    max_new_tokens: u32,
    min_tokens: u32,
) -> Vec<String> {
    let cb = CbPipeline::new(
        model,
        device,
        &CbSchedulerConfig::default(),
        &PluginConfig::new(),
    )
    .expect("cb pipeline");
    let cb_out: Vec<(String, u32)> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| cb_generate(&cb, i as u64, p, max_new_tokens))
        .collect();
    drop(cb);

    let llm = LlmPipeline::new(model, device, &PluginConfig::new()).expect("llm pipeline");
    let mut texts = Vec::new();
    for (prompt, (cb_text, cb_tokens)) in prompts.iter().zip(cb_out) {
        let llm_out = llm
            .generate(prompt, &cfg(max_new_tokens))
            .expect("llm generate");
        eprintln!("prompt: {prompt:?}");
        eprintln!("cb  ({cb_tokens} tokens): {cb_text:?}");
        eprintln!(
            "llm ({} tokens): {:?}",
            llm_out.generated_tokens, llm_out.text
        );
        // Fewer tokens would not reach enough compactions to test them.
        assert!(
            cb_tokens >= min_tokens,
            "{prompt:?}: CB generated only {cb_tokens} tokens, need {min_tokens}; \
             use a model that writes longer output"
        );
        assert_eq!(
            cb_tokens, llm_out.generated_tokens,
            "{prompt:?}: generated-token counts differ"
        );
        assert_eq!(
            cb_text, llm_out.text,
            "{prompt:?}: CB incremental decode differs from the one-shot decode"
        );
        texts.push(cb_text);
    }
    texts
}

#[test]
fn cb_long_output_matches_llm_pipeline_across_compactions() {
    let Some((model, device)) = model() else {
        return;
    };
    // 192 tokens: about five compactions at a 32-token trigger.
    assert_cb_matches_llm(
        &model,
        &device,
        &["Write a long story about a lighthouse keeper and a storm."],
        192,
        128,
    );
}

/// Emoji and CJK characters take 3 or 4 UTF-8 bytes, and byte-level
/// tokenizers often split one character over several tokens. A compaction
/// cut inside such a character must not commit a partial sequence.
#[test]
fn cb_multibyte_output_matches_llm_pipeline_across_compactions() {
    let Some((model, device)) = model() else {
        return;
    };
    let prompts = [
        "Repeat the emoji 🙂 80 times, separated by spaces.",
        "请用中文写一篇关于大海和灯塔的长文章。",
    ];
    // 160 tokens: about four compactions at a 32-token trigger.
    let texts = assert_cb_matches_llm(&model, &device, &prompts, 160, 96);
    for (prompt, text) in prompts.iter().zip(texts) {
        assert!(
            !text.contains('\u{FFFD}'),
            "{prompt:?}: CB text contains U+FFFD: {text:?}"
        );
        // Without multi-byte output the test proves nothing about the cut.
        let multibyte = text.chars().filter(|c| c.len_utf8() >= 3).count();
        assert!(
            multibyte >= 16,
            "{prompt:?}: only {multibyte} multi-byte chars in the CB text; \
             use a model that follows the prompt"
        );
    }
}
