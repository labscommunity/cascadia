//! A prompt the API rendered through the model's chat template reaches the
//! model with no BOS added beyond what the template writes, on both ov-genai
//! pipelines.
//!
//! A rendered template carries whatever BOS the template writes (Llama-3.x
//! `<|begin_of_text|>`, Gemma `<bos>`, Mistral `<s>`; TinyLlama-Chat's writes
//! none). Handing a template that writes one to ov-genai's string entry points
//! encodes it with special tokens added, which prepends a second BOS: the
//! output stays fluent and just gets quietly worse.
//! The reference is the pipeline templating the raw user message itself
//! (`apply_chat_template` on), which encodes the rendered text without adding
//! special tokens. Greedy decoding makes the text comparison exact.
//!
//! Hardware + a real IR whose tokenizer adds special tokens are required (see
//! below):
//!
//!   CASCADIA_BOS_PARITY_MODEL=<ir-dir> \
//!     cargo test -p cascadia-engine-openvino --features openvino \
//!     --test bos_parity -- --nocapture
//!
//! Works with any IR whose template starts with BOS (Llama-3.x such as
//! OpenVINO/Llama-3.2-1B-Instruct-int4-ov, gemma-2b-it), and with any whose
//! tokenizer adds special tokens at all (TinyLlama-1.1B-Chat adds a BOS its
//! template lacks); it fails loudly on a tokenizer that adds none, so it
//! cannot pass vacuously. Optional: CASCADIA_BOS_PARITY_DEVICE (default CPU)
//! and CASCADIA_BOS_PARITY_VLM_MODEL=<vlm-ir-dir> to check the VLM path too
//! (a Gemma 3 export such as gemma-3-4b-it doubles the BOS there, so it
//! exercises the drop; the raw path shows the doubled count).
//! Skips when CASCADIA_BOS_PARITY_MODEL is unset (the VLM test: when
//! CASCADIA_BOS_PARITY_VLM_MODEL is unset).
//!
//! CASCADIA_BOS_PARITY_NO_BOS=1 accepts a tokenizer that adds no special
//! tokens (Qwen3, Qwen3.5/3.6): no
//! second BOS can appear there, so the run then checks only that the
//! templated prompt reaches the pipeline untouched and gives the pipeline's
//! own reply, which is the claim for those models (on the NPU, or on a
//! Qwen3.5/3.6 VLM-layout export). It says so on stderr.
#![cfg(feature = "openvino")]

use cascadia_ov_genai_shim::{
    CbPipeline, CbSchedulerConfig, CbStatus, GenConfig, LlmPipeline, PluginConfig,
};

const USER: &str = "What is the capital of France?";

/// Greedy. `templated`: the prompt is the rendered template (skip
/// ov-genai's apply, encode without special tokens); otherwise the pipeline
/// templates the raw user message itself.
fn cfg(templated: bool) -> GenConfig {
    GenConfig {
        max_new_tokens: 24,
        do_sample: false,
        temperature: 0.0,
        skip_chat_template: templated,
        prompt_templated: templated,
        top_p: 1.0,
        ..GenConfig::default()
    }
}

fn cb_generate(pipe: &CbPipeline, id: u64, prompt: &str, cfg: &GenConfig) -> String {
    let mut handle = pipe.add_request(id, prompt, cfg).expect("cb add_request");
    let mut text = String::new();
    for _ in 0..1024 {
        pipe.step().expect("cb step");
        let read = handle.read().expect("cb read");
        text.push_str(&read.text_delta);
        if read.status != CbStatus::Running {
            break;
        }
    }
    text
}

/// The rendered prompt, its token count without special tokens, its count
/// with them, and how many special tokens the tokenizer adds to plain text.
/// On LLMPipeline the count with them follows the shim's rule for a prompt
/// not flagged templated: a prompt that starts with the BOS text is encoded
/// without special tokens (encode_bos_rendered), so a template that writes
/// BOS gives the same count both ways. A VLM tokenizer handle counts with
/// plain encoding, so there the count with them shows the doubled BOS.
/// The added count comes from the raw user message, which never starts with
/// BOS. It must be nonzero (else a doubled BOS cannot happen and the check
/// proves nothing), unless CASCADIA_BOS_PARITY_NO_BOS=1 accepts zero.
fn rendered_prompt(pipe: &LlmPipeline, model: &str) -> (String, u32, u32, u32) {
    let rendered = pipe.apply_chat_template(USER).expect("render template");
    let with = pipe.count_tokens(&rendered, true).expect("count with");
    let without = pipe.count_tokens(&rendered, false).expect("count without");
    let added = pipe.count_tokens(USER, true).expect("count user with")
        - pipe.count_tokens(USER, false).expect("count user without");
    eprintln!(
        "{model}: rendered {rendered:?}, {without} tokens (+special: {with}); \
         the tokenizer adds {added} special tokens to plain text"
    );
    if added == 0 && std::env::var("CASCADIA_BOS_PARITY_NO_BOS").as_deref() == Ok("1") {
        eprintln!(
            "{model}'s tokenizer adds no special tokens (CASCADIA_BOS_PARITY_NO_BOS=1): \
             checking only that the templated prompt arrives untouched and matches the reference"
        );
        return (rendered, without, with, added);
    }
    assert!(
        added > 0,
        "{model}'s tokenizer adds no special tokens to plain text; \
         pick a BOS-template model (Llama-3.x, gemma-2b-it) or the check proves nothing \
         (CASCADIA_BOS_PARITY_NO_BOS=1 checks only the untouched prompt)"
    );
    (rendered, without, with, added)
}

#[test]
fn a_templated_prompt_carries_one_bos_on_both_pipelines() {
    let Ok(model) = std::env::var("CASCADIA_BOS_PARITY_MODEL") else {
        eprintln!("CASCADIA_BOS_PARITY_MODEL not set; skipping");
        return;
    };
    let device = std::env::var("CASCADIA_BOS_PARITY_DEVICE").unwrap_or_else(|_| "CPU".into());

    let llm = LlmPipeline::new(&model, &device, &PluginConfig::new()).expect("llm pipeline");
    let (rendered, templated_tokens, with_special, added) = rendered_prompt(&llm, &model);

    let reference = llm.generate(USER, &cfg(false)).expect("reference generate");
    let ours = llm
        .generate(&rendered, &cfg(true))
        .expect("templated generate");
    let mut raw_cfg = cfg(true);
    raw_cfg.prompt_templated = false;
    let raw = llm.generate(&rendered, &raw_cfg).expect("raw generate");
    eprintln!(
        "llm reference: {:?} ({:?} prompt tokens)",
        reference.text, reference.prompt_tokens
    );
    eprintln!(
        "llm templated: {:?} ({:?} prompt tokens)",
        ours.text, ours.prompt_tokens
    );
    eprintln!(
        "llm raw:       {:?} ({:?} prompt tokens)",
        raw.text, raw.prompt_tokens
    );

    assert_eq!(
        reference.prompt_tokens,
        Some(templated_tokens),
        "reference prompt tokens"
    );
    assert_eq!(
        ours.prompt_tokens,
        Some(templated_tokens),
        "a templated prompt reached LLMPipeline with a doubled BOS"
    );
    assert_eq!(
        ours.text, reference.text,
        "LLMPipeline templated vs reference"
    );
    // A prompt not flagged templated goes through encode_bos_rendered. A
    // template that writes BOS keeps only that BOS (the count with special
    // tokens equals the count without). A template that writes none gets the
    // BOS the tokenizer adds. A doubled BOS is the template's BOS plus the
    // added tokens: the raw path must not give that count.
    let doubled = templated_tokens + added;
    assert!(
        with_special == templated_tokens || with_special == doubled,
        "count with special tokens is {with_special}: \
         neither {templated_tokens} (template BOS) nor {doubled} (tokenizer BOS)"
    );
    assert_eq!(
        raw.prompt_tokens,
        Some(with_special),
        "raw string path changed ({doubled} tokens is a doubled BOS \
         when the template writes one)"
    );
    drop(llm);
    if device.eq_ignore_ascii_case("NPU") {
        // The NPU compiler has no PagedAttention, so ContinuousBatchingPipeline
        // does not compile there (OpenVINO 2026.4.1); Cascadia builds it only
        // for --cb, and its NPU path is the LLMPipeline checked above.
        eprintln!("cb: not built on the NPU (no PagedAttention there); LLMPipeline checked");
        return;
    }

    let cb = CbPipeline::new(
        &model,
        &device,
        &CbSchedulerConfig::default(),
        &PluginConfig::new(),
    )
    .expect("cb pipeline");
    assert_eq!(
        cb.count_tokens(&rendered, false),
        Some(templated_tokens),
        "CB tokenizer disagrees"
    );
    // The prompt limit counts what add_request hands the scheduler. A prompt
    // flagged templated is encoded without special tokens, and that flag wins
    // over apply_chat_template: the count must be the templated count both ways.
    assert_eq!(
        cb.count_request_tokens(&rendered, false, true),
        Some(templated_tokens),
        "CB request count of a templated prompt"
    );
    assert_eq!(
        cb.count_request_tokens(&rendered, true, true),
        Some(templated_tokens),
        "CB request count: prompt_templated must win over apply_chat_template"
    );
    let cb_ours = cb_generate(&cb, 1, &rendered, &cfg(true));
    let cb_reference = cb_generate(&cb, 2, USER, &cfg(false));
    eprintln!("cb  templated: {cb_ours:?}");
    eprintln!("cb  reference: {cb_reference:?}");
    assert_eq!(
        cb_ours, reference.text,
        "CB templated vs LLMPipeline reference"
    );
    assert_eq!(
        cb_reference, reference.text,
        "CB own template vs LLMPipeline reference"
    );
}

#[test]
fn a_templated_prompt_carries_one_bos_on_the_vlm_pipeline() {
    let Ok(model) = std::env::var("CASCADIA_BOS_PARITY_VLM_MODEL") else {
        eprintln!("CASCADIA_BOS_PARITY_VLM_MODEL not set; skipping");
        return;
    };
    let device = std::env::var("CASCADIA_BOS_PARITY_DEVICE").unwrap_or_else(|_| "CPU".into());
    let vlm = LlmPipeline::vlm(&model, &device, false, false, &PluginConfig::new())
        .expect("vlm pipeline");
    let (rendered, templated_tokens, with_special, _) = rendered_prompt(&vlm, &model);
    let reference = vlm.generate(USER, &cfg(false)).expect("reference generate");
    let ours = vlm
        .generate(&rendered, &cfg(true))
        .expect("templated generate");
    // Not flagged templated, the shim leaves the VLM prompt as it is: the
    // doubled BOS the templated path drops (or, for a tokenizer that adds
    // none, the same count).
    let mut raw_cfg = cfg(true);
    raw_cfg.prompt_templated = false;
    let raw = vlm.generate(&rendered, &raw_cfg).expect("raw generate");
    eprintln!(
        "vlm reference: {:?} ({:?} prompt tokens)",
        reference.text, reference.prompt_tokens
    );
    eprintln!(
        "vlm templated: {:?} ({:?} prompt tokens)",
        ours.text, ours.prompt_tokens
    );
    eprintln!(
        "vlm raw:       {:?} ({:?} prompt tokens)",
        raw.text, raw.prompt_tokens
    );
    if with_special > templated_tokens {
        eprintln!(
            "vlm: the tokenizer adds a BOS the template already wrote ({templated_tokens} tokens, \
             {with_special} with special tokens): the templated prompt dropped one"
        );
    }
    assert_eq!(
        raw.prompt_tokens,
        Some(with_special),
        "raw VLM path changed"
    );
    assert_eq!(
        reference.prompt_tokens,
        Some(templated_tokens),
        "reference prompt tokens"
    );
    assert_eq!(
        ours.prompt_tokens,
        Some(templated_tokens),
        "VLM templated prompt tokens"
    );
    assert_eq!(ours.text, reference.text, "VLM templated vs reference");
}
