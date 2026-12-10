//! A model's context window from its Hugging Face `config.json`, RoPE scaling
//! applied. The ov-genai prompt check refuses prompts past it, and the API sizes
//! default answers and ends streams at it, so the two never disagree.
//!
//! Not for ov-runtime, ov-dist-spec and gemma4, whose shards bake plain RoPE,
//! nor for qwen35, which ends at the stated window itself: their window is the
//! stated `max_position_embeddings`, and the API takes it from the reader their
//! own prompt check uses.

/// Context-window keys in `config.json`, first match wins (vLLM's list).
const WINDOW_KEYS: [&str; 7] = [
    "max_position_embeddings",
    "n_positions",
    "max_seq_len",
    "seq_length",
    "max_sequence_length",
    "max_seq_length",
    "seq_len",
];

/// The context window `config` (a parsed `config.json`) states, with its RoPE
/// scaling applied. `text_config` comes first: a multimodal config's root
/// window belongs to the wrapper, not the language model (vLLM's
/// `hf_text_config`). Each object takes the `rope_scaling` it carries itself.
/// Gemma 3's window already counts its scaling (vLLM skips it for that
/// family). `None` when no window key holds a positive integer.
pub fn context_window_of(config: &serde_json::Value) -> Option<u32> {
    let is_gemma3 = [Some(config), config.get("text_config")]
        .into_iter()
        .flatten()
        .filter_map(|o| o.get("model_type").and_then(|t| t.as_str()))
        .any(|t| t.contains("gemma3"));
    let window = |o: &serde_json::Value| {
        if is_gemma3 {
            window_of(o)
        } else {
            scaled_window_of(o)
        }
    };
    config
        .get("text_config")
        .and_then(window)
        .or_else(|| window(config))
}

/// The first positive window key in `v` that fits a `u32`.
fn window_of(v: &serde_json::Value) -> Option<u32> {
    WINDOW_KEYS.iter().find_map(|k| {
        v.get(*k)
            .and_then(|x| x.as_u64())
            .filter(|&w| w > 0)
            .and_then(|w| u32::try_from(w).ok())
    })
}

/// [`window_of`] with `v`'s RoPE scaling applied, by vLLM's rule
/// (`vllm/config/model.py` `_get_and_verify_max_len`): a `rope_scaling` (or
/// `rope_parameters`) object with a numeric `factor` multiplies the window,
/// unless its `rope_type` (or `type`) is one whose window already counts the
/// scaling: `su`, `longrope`, `llama3`, or a YaRN variant (`yarn`,
/// `deepseek_yarn`, `deepseek_llama_scaling`). Per-layer-type
/// `rope_parameters` (one object per layer type) use the first layer entry
/// that has a factor, as vLLM assumes they share it.
///
/// Two departures, both toward what the model really spans:
/// - A YaRN entry that states both `factor` and
///   `original_max_position_embeddings` spans `original x factor`, unless the
///   stated window is larger. Transformers builds the YaRN RoPE from that
///   factor over the original length, and vLLM's context-extension guide
///   serves Qwen3 with YaRN at `--max-model-len 131072` (32768 x 4) while its
///   derived length stays at `max_position_embeddings` (40960). DeepSeek-V3
///   (163840 = 4096 x 40) is the same either way.
/// - A factor below 1 shrinks nothing: it is not a context extension.
fn scaled_window_of(v: &serde_json::Value) -> Option<u32> {
    let window = window_of(v)?;
    let Some(params) = v
        .get("rope_scaling")
        .and_then(|r| r.as_object())
        .or_else(|| v.get("rope_parameters").and_then(|r| r.as_object()))
    else {
        return Some(window);
    };
    let is_entry = |o: &serde_json::Map<String, serde_json::Value>| {
        ["rope_type", "type", "factor"]
            .iter()
            .any(|k| o.contains_key(*k))
    };
    let scaling = if is_entry(params) {
        params
    } else {
        // Nested per layer type: the first entry with a factor, else the first.
        let mut entries = params.values().filter_map(|e| e.as_object());
        match params
            .values()
            .filter_map(|e| e.as_object())
            .find(|e| e.contains_key("factor"))
            .or_else(|| entries.next())
        {
            Some(e) => e,
            None => return Some(window),
        }
    };
    let kind = scaling
        .get("rope_type")
        .or_else(|| scaling.get("type"))
        .and_then(|t| t.as_str());
    let Some(factor) = scaling
        .get("factor")
        .and_then(|f| f.as_f64())
        .filter(|f| f.is_finite() && *f >= 1.0)
    else {
        return Some(window);
    };
    // Truncated as vLLM's `int()`; a result past `u32` saturates.
    let times = |base: u64| u32::try_from((base as f64 * factor) as u64).unwrap_or(u32::MAX);
    match kind {
        Some("yarn" | "deepseek_yarn" | "deepseek_llama_scaling") => {
            let original = scaling
                .get("original_max_position_embeddings")
                .and_then(|o| o.as_u64())
                .filter(|&o| o > 0);
            Some(original.map_or(window, |o| window.max(times(o))))
        }
        Some("su" | "longrope" | "llama3") => Some(window),
        _ => Some(times(u64::from(window)).max(1)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(json: &str) -> Option<u32> {
        context_window_of(&serde_json::from_str(json).unwrap())
    }

    /// The case the ov-genai prompt check and the API's window used to read
    /// differently (131072 vs 32768): both now call this.
    #[test]
    fn yarn_with_its_original_length_spans_original_times_factor() {
        assert_eq!(
            of(r#"{"max_position_embeddings": 32768, "rope_scaling":
                {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}"#),
            Some(131072)
        );
        // Qwen3 with YaRN added as its model card says.
        assert_eq!(
            of(r#"{"max_position_embeddings": 40960, "rope_scaling":
                {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}"#),
            Some(131072)
        );
        // Under text_config too.
        assert_eq!(
            of(
                r#"{"text_config": {"max_position_embeddings": 8192, "rope_scaling":
                {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 8192}}}"#
            ),
            Some(16384)
        );
    }

    #[test]
    fn yarn_without_both_values_keeps_the_stated_window() {
        for json in [
            r#"{"max_position_embeddings": 40960, "rope_scaling": {"rope_type": "yarn", "factor": 4.0}}"#,
            r#"{"max_position_embeddings": 8192, "rope_scaling":
                {"rope_type": "yarn", "original_max_position_embeddings": 4096}}"#,
            r#"{"max_position_embeddings": 163840, "rope_scaling": {"type": "deepseek_yarn", "factor": 40.0}}"#,
        ] {
            let want = window_of(&serde_json::from_str(json).unwrap());
            assert_eq!(of(json), want, "{json}");
        }
    }

    #[test]
    fn a_factor_below_one_shrinks_nothing() {
        assert_eq!(
            of(r#"{"max_position_embeddings": 8192, "rope_scaling":
                {"rope_type": "linear", "factor": 0.5, "original_max_position_embeddings": 8192}}"#),
            Some(8192)
        );
    }

    #[test]
    fn no_window_key_gives_none() {
        assert_eq!(of(r#"{"hidden_size": 4096}"#), None);
        assert_eq!(of(r#"{"max_position_embeddings": 0}"#), None);
    }
}
