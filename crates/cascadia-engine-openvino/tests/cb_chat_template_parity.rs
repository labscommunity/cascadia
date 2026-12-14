//! Chat-template parity between the continuous-batching and monolithic
//! ov-genai paths.
//!
//! `ContinuousBatchingPipeline`'s string `add_request()` overload ignores
//! `GenerationConfig::apply_chat_template` (OV GenAI 2026.2), so the shim
//! renders the template itself and enrolls the encoded ids. Two things can go
//! wrong there and neither shows up as an error:
//!
//! * not templating at all — what upstream does, and what this test caught.
//!   The engine relies on that flag whenever the API could not pre-render the
//!   template, and for thinking-on requests; those got raw prompts.
//! * templating and then encoding with `add_special_tokens=true`, which
//!   prepends a second BOS because the rendered template already carries one.
//!   The output stays fluent, just quietly worse.
//!
//! Both are invisible in isolation, so this compares against `LLMPipeline`,
//! where the flag is known to work. Greedy decoding makes the comparison exact:
//! on a matching prompt the two pipelines agree byte for byte (verified on
//! Phi-3.5-mini/CPU), so any prompt-level difference shows up as a text diff.
//!
//! Hardware + a real IR are required:
//!
//!   cargo test -p cascadia-engine-openvino --features openvino \
//!     --test cb_chat_template_parity -- --nocapture
//!
//! with CASCADIA_CB_TEMPLATE_MODEL=<ir-dir>. Skips when unset.
#![cfg(feature = "openvino")]

use cascadia_ov_genai_shim::{
    CbPipeline, CbSchedulerConfig, CbStatus, GenConfig, LlmPipeline, PluginConfig,
};

/// Greedy, so both pipelines are deterministic and a diff means the prompt
/// differed — not that sampling wandered.
fn cfg(skip_chat_template: bool) -> GenConfig {
    GenConfig {
        max_new_tokens: 32,
        do_sample: false,
        temperature: 0.0,
        num_assistant_tokens: 0,
        max_ngram_size: 0,
        skip_chat_template,
        top_p: 1.0,
        top_k: 0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        seed: None,
    }
}

fn cb_generate(pipe: &CbPipeline, id: u64, prompt: &str, skip: bool) -> String {
    let mut handle = pipe
        .add_request(id, prompt, &cfg(skip))
        .expect("cb add_request");
    let mut text = String::new();
    // Bounded: 32 max_new_tokens plus prefill iterations, with slack.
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

#[test]
fn cb_matches_llm_pipeline_with_and_without_the_chat_template() {
    let Ok(model) = std::env::var("CASCADIA_CB_TEMPLATE_MODEL") else {
        eprintln!("CASCADIA_CB_TEMPLATE_MODEL not set; skipping");
        return;
    };
    let device = std::env::var("CASCADIA_CB_TEMPLATE_DEVICE").unwrap_or_else(|_| "CPU".into());
    let prompt = "What is the capital of France?";

    let cb = CbPipeline::new(
        &model,
        &device,
        &CbSchedulerConfig::default(),
        &PluginConfig::new(),
    )
    .expect("cb pipeline");
    let cb_templated = cb_generate(&cb, 1, prompt, /*skip=*/ false);
    let cb_raw = cb_generate(&cb, 2, prompt, /*skip=*/ true);
    drop(cb);

    let llm = LlmPipeline::new(&model, &device, &PluginConfig::new()).expect("llm pipeline");
    let llm_templated = llm
        .generate(prompt, &cfg(false))
        .expect("llm generate")
        .text;
    let llm_raw = llm.generate(prompt, &cfg(true)).expect("llm generate").text;

    eprintln!("cb  templated: {cb_templated:?}");
    eprintln!("llm templated: {llm_templated:?}");
    eprintln!("cb  raw:       {cb_raw:?}");
    eprintln!("llm raw:       {llm_raw:?}");

    // The bug itself: asking for the template has to change something.
    assert_ne!(
        cb_templated, cb_raw,
        "apply_chat_template had no effect on the CB path — the template is \
         not being applied (upstream's string add_request ignores the flag)"
    );
    // Catches templating that produces the wrong ids — a doubled BOS from
    // encoding the rendered template with add_special_tokens=true is the
    // likely way to get here, and it is otherwise invisible.
    assert_eq!(
        cb_templated, llm_templated,
        "CB and LLMPipeline disagree WITH the chat template; the CB prompt is \
         not tokenizing the same way"
    );
    // The branch the shim deliberately leaves on upstream's string overload.
    assert_eq!(
        cb_raw, llm_raw,
        "CB and LLMPipeline disagree WITHOUT the chat template"
    );
}

/// The model's BOS text from `tokenizer_config.json` (a plain string or an
/// `AddedToken` object), or `None` when it declares none (Qwen).
fn bos_text(model: &str) -> Option<String> {
    let raw =
        std::fs::read_to_string(std::path::Path::new(model).join("tokenizer_config.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
    match &v["bos_token"] {
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Object(o) => o.get("content")?.as_str().map(str::to_owned),
        _ => None,
    }
    .filter(|s| !s.is_empty())
}

/// The model path and its BOS text, or `None` (with the reason printed) when
/// the test has nothing to check.
fn bos_case() -> Option<(String, String, String)> {
    let Ok(model) = std::env::var("CASCADIA_CB_TEMPLATE_MODEL") else {
        eprintln!("CASCADIA_CB_TEMPLATE_MODEL not set; skipping");
        return None;
    };
    let Some(bos) = bos_text(&model) else {
        eprintln!("{model} declares no bos_token; nothing to double, skipping");
        return None;
    };
    let device = std::env::var("CASCADIA_CB_TEMPLATE_DEVICE").unwrap_or_else(|_| "CPU".into());
    Some((model, device, bos))
}

/// Prompts whose greedy output a second BOS visibly changes (gemma-2b on
/// CPU: both differ with two; "What is the capital of France?" does not, so a
/// single prompt is not enough to tell).
const BOS_PROMPTS: [&str; 2] = [
    "Write one short sentence about a cat.",
    "Count from 1 to 10.",
];

// A prompt the API rendered through the model's chat template starts with the
// template's `{{ bos_token }}` text. GenAI's string overloads encode with
// special tokens, so before the shim handled it that text plus the encoder's
// own BOS gave two (gemma-2b: 16 prompt tokens starting [2, 2, 106] where
// GenAI's own template path gives 15). A prompt with the BOS text must
// tokenize and generate exactly like the same prompt without it — the encoder
// adds one BOS to the latter. One test per pipeline: the CB one needs paged
// attention, which the arm64 macOS CPU plugin cannot build.

#[test]
fn llm_prompt_starting_with_the_bos_text_gets_one_bos() {
    let Some((model, device, bos)) = bos_case() else {
        return;
    };
    let llm = LlmPipeline::new(&model, &device, &PluginConfig::new()).expect("llm pipeline");
    eprintln!("bos text: {bos:?}");
    for prompt in BOS_PROMPTS {
        let with_bos = format!("{bos}{prompt}");
        let count = (llm.count_tokens(&with_bos), llm.count_tokens(prompt));
        let a = llm.generate(&with_bos, &cfg(true)).expect("llm generate");
        let b = llm.generate(prompt, &cfg(true)).expect("llm generate");
        eprintln!("llm count (with bos, plain): {count:?}");
        eprintln!(
            "llm text with bos: {:?} ({} tokens)",
            a.text, a.generated_tokens
        );
        eprintln!(
            "llm text plain:    {:?} ({} tokens)",
            b.text, b.generated_tokens
        );
        assert_eq!(
            a.text, b.text,
            "{prompt:?}: the prompt carrying the BOS text generated differently — a second BOS"
        );
        assert_eq!(
            a.generated_tokens, b.generated_tokens,
            "generated-token counts differ"
        );
        assert!(a.generated_tokens > 0, "no generated-token count reported");
        assert!(count.1.is_some(), "count_tokens returned None");
        assert_eq!(
            count.0, count.1,
            "{prompt:?}: count_tokens counted a second BOS"
        );
    }
}

#[test]
fn cb_prompt_starting_with_the_bos_text_gets_one_bos() {
    let Some((model, device, bos)) = bos_case() else {
        return;
    };
    let cb = CbPipeline::new(
        &model,
        &device,
        &CbSchedulerConfig::default(),
        &PluginConfig::new(),
    )
    .expect("cb pipeline");
    eprintln!("bos text: {bos:?}");
    for (i, prompt) in BOS_PROMPTS.into_iter().enumerate() {
        let with_bos = format!("{bos}{prompt}");
        let count = (cb.count_tokens(&with_bos), cb.count_tokens(prompt));
        let a = cb_generate(&cb, 2 * i as u64, &with_bos, /*skip=*/ true);
        let b = cb_generate(&cb, 2 * i as u64 + 1, prompt, /*skip=*/ true);
        eprintln!("cb count (with bos, plain): {count:?}");
        eprintln!("cb text with bos: {a:?}");
        eprintln!("cb text plain:    {b:?}");
        assert_eq!(
            a, b,
            "{prompt:?}: the prompt carrying the BOS text generated differently — a second BOS"
        );
        assert!(count.1.is_some(), "count_tokens returned None");
        assert_eq!(
            count.0, count.1,
            "{prompt:?}: count_tokens counted a second BOS"
        );
    }
}

// On a VLM-layout export the CB string add_request does honour
// apply_chat_template: GenAI templates once and encodes the result without
// special tokens. A prompt that the shim renders itself, with the flag
// cleared, is encoded with special tokens. For a template that emits BOS text
// (Gemma3) that gives two BOS tokens. VLMPipeline is the reference: it takes
// the same flag through the same inputs embedder. Needs a VLM-layout IR
// (`openvino_language_model.xml`) whose chat template emits the BOS text:
//
//   CASCADIA_CB_VLM_TEMPLATE_MODEL=<ir-dir> cargo test -p cascadia-engine-openvino \
//     --features openvino --test cb_chat_template_parity -- --nocapture vlm
#[test]
fn vlm_cb_matches_vlm_pipeline_with_the_chat_template() {
    let Ok(model) = std::env::var("CASCADIA_CB_VLM_TEMPLATE_MODEL") else {
        eprintln!("CASCADIA_CB_VLM_TEMPLATE_MODEL not set; skipping");
        return;
    };
    let device = std::env::var("CASCADIA_CB_TEMPLATE_DEVICE").unwrap_or_else(|_| "CPU".into());
    let cb = CbPipeline::new(
        &model,
        &device,
        &CbSchedulerConfig::default(),
        &PluginConfig::new(),
    )
    .expect("cb pipeline");
    let prompts = ["What is the capital of France?"]
        .into_iter()
        .chain(BOS_PROMPTS)
        .collect::<Vec<_>>();
    let cb_texts: Vec<String> = prompts
        .iter()
        .enumerate()
        .map(|(i, p)| cb_generate(&cb, i as u64, p, /*skip=*/ false))
        .collect();
    drop(cb);

    let vlm = LlmPipeline::vlm(&model, &device, false, false, &PluginConfig::new())
        .expect("vlm pipeline");
    for (prompt, cb_text) in prompts.iter().zip(&cb_texts) {
        let vlm_text = vlm
            .generate(prompt, &cfg(false))
            .expect("vlm generate")
            .text;
        eprintln!("{prompt:?}\n  cb  templated: {cb_text:?}\n  vlm templated: {vlm_text:?}");
        assert_eq!(
            *cb_text, vlm_text,
            "{prompt:?}: VLM CB and VLMPipeline disagree WITH the chat template; \
             the CB prompt is not tokenizing the same way (a second BOS?)"
        );
    }
}
