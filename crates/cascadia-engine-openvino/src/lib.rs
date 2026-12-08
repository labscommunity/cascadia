//! OpenVINO engines for cascadia.
//!
//! Currently exposes [`OvGenaiBuilder`] / [`OvGenaiEngine`] — the Rust
//! port of `cascadia/worker/engines/openvino/genai_engine.py`. Wraps
//! `cascadia-ov-genai-shim` (FFI to openvino-genai) under the
//! [`cascadia_engine::Engine`] and [`cascadia_engine::Builder`] traits.
//!
//! Two further engines from the Python tree (`ov-runtime`,
//! `ov-dist-spec`) are deferred — they need the lower-level
//! `openvino` crate (Core/CompiledModel/InferRequest) and the
//! distributed spec-decode protocol; tracked separately.

mod decision;
pub mod dist_spec;
pub mod gemma3_vision;
pub mod gemma4;
pub mod gemma4_vision;
pub mod genai;
mod genai_media;
pub mod image_cache;
pub mod internvl_vision;
#[cfg(feature = "kv_coord")]
pub mod kv_coordination;
pub mod llava_next_vision;
pub mod packed;
mod packed_exec;
mod pass_timing;
pub mod phi3v_vision;
pub mod pixtral_vision;
pub mod prefix_cache;
pub mod qwen35_vision;
pub mod qwen36;
pub mod qwen_vl_vision;
pub mod rotary;
pub mod runtime;
pub mod vision_kv;
mod warn_limit;

pub use dist_spec::{
    DistributedMaskedReq, FrameKind, MaskedReq, OvDistSpecBuilder, OvDistSpecEngine,
    OvDistSpecWorkerBuilder, OvDistSpecWorkerEngine, SpecDecodeStats,
};
pub use gemma4::{Gemma4Builder, Gemma4Engine};
pub use genai::{OvGenaiBuilder, OvGenaiCbEngine, OvGenaiEngine};
pub use qwen36::{Qwen36Builder, Qwen36Engine};
pub use rotary::{ModelTextConfig, RopeScalingConfig, Rotary};
pub use runtime::{OvRuntimeBuilder, OvRuntimeEngine};

#[cfg(test)]
pub(crate) async fn assert_closed(
    client: &mut cascadia_transport::ActivationClient,
    peer: &mut tokio::net::TcpStream,
) {
    use tokio::io::AsyncReadExt;
    let mut byte = [0u8; 1];
    let read = tokio::time::timeout(std::time::Duration::from_secs(5), peer.read(&mut byte)).await;
    assert!(
        matches!(read, Ok(Ok(0))),
        "the peer must see the connection close, got {read:?}"
    );
    assert!(
        matches!(
            client.recv_raw(1).await,
            Err(cascadia_transport::TransportError::NotConnected)
        ),
        "later exchanges must fail instead of reading a late reply"
    );
}

/// Tests that touch the process-global activation-timeout knob (or read a
/// value derived from it under a precondition) must hold this lock: three
/// runtime.rs tests set it to 1 s and back while gemma4's ceiling test asserts
/// the budget exceeds the ceiling — racing them made the full-workspace suite
/// flake with "transport budget (10s) must exceed the ceiling".
#[cfg(test)]
pub(crate) fn timeout_knob_lock() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

/// `max_position_embeddings` (top level or `text_config`) from a pipeline's HF config where its
/// stages load it, `tokenizer/` then the pipeline root. `None` when neither records one.
pub(crate) fn pipeline_model_window(pipeline_dir: &std::path::Path) -> Option<u32> {
    pipeline_config_value(pipeline_dir, "max_position_embeddings")
}

/// A positive `u32` field of a pipeline's HF config, top level or `text_config`, from the first
/// directory that holds a usable one: `tokenizer/`, then the pipeline root.
pub(crate) fn pipeline_config_value(pipeline_dir: &std::path::Path, key: &str) -> Option<u32> {
    [pipeline_dir.join("tokenizer"), pipeline_dir.to_path_buf()]
        .iter()
        .find_map(|dir| {
            let raw = std::fs::read_to_string(dir.join("config.json")).ok()?;
            let v: serde_json::Value = serde_json::from_str(&raw).ok()?;
            let field = |c: &serde_json::Value| c.get(key)?.as_u64();
            field(&v)
                .or_else(|| field(v.get("text_config")?))
                .filter(|n| *n > 0)
                .and_then(|n| u32::try_from(n).ok())
        })
}

/// The prompt bound for a stage whose prefill crosses the wire as one frame: the model window, or
/// the most tokens that fit `MAX_TENSOR_BYTES` at `frame_bytes_per_token`, whichever is lower. A
/// receiver rejects a larger frame without reading its body, which strands the chain, so these
/// prompts are refused before anything is sent. 0 bytes means unknown and leaves the window as is.
pub(crate) fn forwarded_prompt_window(
    model_window: Option<u32>,
    frame_bytes_per_token: usize,
) -> Option<u32> {
    let frame_cap = (frame_bytes_per_token > 0).then(|| {
        u32::try_from(cascadia_transport::MAX_TENSOR_BYTES / frame_bytes_per_token)
            .unwrap_or(u32::MAX)
    });
    match (model_window, frame_cap) {
        (Some(window), Some(cap)) => Some(window.min(cap)),
        (window, cap) => window.or(cap),
    }
}

/// Refuse a prompt over a pipeline stage's model window at submit, counted as admission encodes
/// it. Nothing else bounds these stages' prompts, so an unrefused one prefills past what the
/// model was built for. `resume_len` resume ids join the prompt in the same prefill, so they
/// count too. No window or no count admits it.
pub(crate) fn refuse_over_model_window(
    tokenizer: Option<&tokenizers::Tokenizer>,
    prompt: &str,
    window: Option<u32>,
    resume_len: usize,
) -> cascadia_engine::EngineResult<()> {
    let (Some(tokenizer), Some(window)) = (tokenizer, window) else {
        return Ok(());
    };
    let Ok(encoding) = tokenizer.encode(prompt, false) else {
        return Ok(());
    };
    let tokens =
        u32::try_from(encoding.get_ids().len().saturating_add(resume_len)).unwrap_or(u32::MAX);
    match genai::prompt_over_limit(tokens, window) {
        Some(msg) => Err(cascadia_engine::EngineError::PromptTooLong(msg)),
        None => Ok(()),
    }
}

/// Exclusive id bound for `validate_resume_ids`: max assigned id + 1 — NOT
/// `get_vocab_size(true)`, which returns the ENTRY COUNT and under-counts the
/// bound on a sparse vocab (added tokens with gapped ids), wrongly rejecting
/// legitimate resume ids. Falls back to the count for an empty vocab map.
pub(crate) fn resume_vocab_bound(tok: &tokenizers::Tokenizer) -> u32 {
    tok.get_vocab(true)
        .values()
        .max()
        .map(|&m| m.saturating_add(1))
        .unwrap_or(0)
        .max(tok.get_vocab_size(true) as u32)
}

/// `max_position_embeddings` from `dir/config.json` (`text_config` or `llm_config` when nested), widened by a
/// `rope_scaling` that states its factor over an original window. `None` when the
/// tree does not state it — the caller's prompt-window guard is then off, so say which of the
/// three ways that happened rather than letting an unreadable config disable it silently.
/// `engine` prefixes the warning.
pub(crate) fn read_max_ctx(dir: &std::path::Path, engine: &str) -> Option<usize> {
    let raw = match std::fs::read_to_string(dir.join("config.json")) {
        Ok(raw) => raw,
        Err(e) => {
            tracing::warn!(error = %e, "{engine}: no readable config.json; the prompt-window guard is OFF");
            return None;
        }
    };
    let v: serde_json::Value = match serde_json::from_str(&raw) {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!(error = %e, "{engine}: config.json is not valid JSON; the prompt-window guard is OFF");
            return None;
        }
    };
    // InternVL nests its language model's config as `llm_config`.
    let cfg = ["text_config", "llm_config"]
        .iter()
        .find_map(|k| v.get(*k))
        .unwrap_or(&v);
    let max = cfg["max_position_embeddings"]
        .as_u64()
        .filter(|&m| m > 0)
        .map(|m| m as usize);
    // A RoPE scaling that states its original window (YaRN on Qwen2.5, for one) serves
    // `factor` times it while `max_position_embeddings` keeps the original: the larger wins,
    // so the guard never refuses a prompt the scaled model takes.
    let scaled = cfg
        .get("rope_scaling")
        .and_then(|r| {
            Some((
                r["factor"].as_f64()?,
                r["original_max_position_embeddings"].as_u64()?,
            ))
        })
        .map(|(f, orig)| (f * orig as f64) as usize);
    let max = match (max, scaled) {
        (Some(m), Some(s)) => Some(m.max(s)),
        (m, _) => m,
    };
    if max.is_none() {
        tracing::warn!(
            "{engine}: config.json states no max_position_embeddings; the prompt-window guard is OFF"
        );
    }
    max
}

#[cfg(test)]
mod model_window_tests {
    use super::{forwarded_prompt_window, pipeline_model_window, refuse_over_model_window};
    use cascadia_engine::EngineError;

    fn word_tokenizer() -> tokenizers::Tokenizer {
        let json = r#"{"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[],"normalizer":null,
            "pre_tokenizer":{"type":"Whitespace"},
            "post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"hi":0},"unk_token":"hi"}}"#;
        tokenizers::Tokenizer::from_bytes(json.as_bytes()).expect("tokenizer")
    }

    #[test]
    fn refuses_only_a_counted_prompt_past_the_window() {
        let tok = word_tokenizer();
        assert!(refuse_over_model_window(Some(&tok), "hi hi hi", Some(3), 0).is_ok());
        let err = refuse_over_model_window(Some(&tok), "hi hi hi hi", Some(3), 0).unwrap_err();
        match err {
            EngineError::PromptTooLong(msg) => {
                assert!(
                    msg.contains("prompt is 4 tokens") && msg.contains("at most 3"),
                    "{msg}"
                )
            }
            other => panic!("expected PromptTooLong, got {other:?}"),
        }
        assert!(refuse_over_model_window(Some(&tok), "hi hi hi hi", None, 0).is_ok());
        assert!(refuse_over_model_window(None, "hi hi hi hi", Some(3), 0).is_ok());
    }

    #[test]
    fn resume_ids_count_against_the_window() {
        // A resume sends prompt + resume ids in one prefill frame, so both count.
        let tok = word_tokenizer();
        assert!(refuse_over_model_window(Some(&tok), "hi hi", Some(3), 1).is_ok());
        let err = refuse_over_model_window(Some(&tok), "hi hi", Some(3), 2).unwrap_err();
        match err {
            EngineError::PromptTooLong(msg) => {
                assert!(
                    msg.contains("prompt is 4 tokens") && msg.contains("at most 3"),
                    "{msg}"
                )
            }
            other => panic!("expected PromptTooLong, got {other:?}"),
        }
    }

    #[test]
    fn a_forwarded_prompt_is_bounded_by_the_frame_it_becomes() {
        // Measured frames: gemma4 refused 11,428 tokens at 269,152,256 bytes (23,552 per token).
        // ov-runtime sends f16 at hidden 4096. ov-dist-spec prefills in spans and does not use this.
        assert_eq!(forwarded_prompt_window(Some(131_072), 23_552), Some(11_397));
        assert_eq!(forwarded_prompt_window(Some(131_072), 8_192), Some(32_768));
        // The lower bound wins either way.
        assert_eq!(forwarded_prompt_window(Some(4_096), 8_192), Some(4_096));
        // Either side unknown leaves the other in force.
        assert_eq!(forwarded_prompt_window(None, 8_192), Some(32_768));
        assert_eq!(forwarded_prompt_window(Some(4_096), 0), Some(4_096));
        assert_eq!(forwarded_prompt_window(None, 0), None);
    }

    #[test]
    fn pipeline_window_follows_where_the_stage_loads_its_config() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(pipeline_model_window(dir.path()), None);
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config":{"max_position_embeddings":32768}}"#,
        )
        .unwrap();
        assert_eq!(pipeline_model_window(dir.path()), Some(32768));
        std::fs::create_dir(dir.path().join("tokenizer")).unwrap();
        std::fs::write(
            dir.path().join("tokenizer/config.json"),
            r#"{"max_position_embeddings":4096}"#,
        )
        .unwrap();
        assert_eq!(
            pipeline_model_window(dir.path()),
            Some(4096),
            "tokenizer/ wins"
        );
        std::fs::write(
            dir.path().join("tokenizer/config.json"),
            r#"{"max_position_embeddings":0}"#,
        )
        .unwrap();
        assert_eq!(
            pipeline_model_window(dir.path()),
            Some(32768),
            "0 is not a window"
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn read_max_ctx_widens_by_a_stated_rope_scaling() {
        let dir = tempfile::tempdir().unwrap();
        let write = |v: &str| std::fs::write(dir.path().join("config.json"), v).unwrap();
        // Qwen2.5 with YaRN on: the window stays 32768 in the key, 4x that in practice.
        write(
            r#"{"max_position_embeddings":32768,"rope_scaling":{"type":"yarn","factor":4.0,"original_max_position_embeddings":32768}}"#,
        );
        assert_eq!(super::read_max_ctx(dir.path(), "t"), Some(131072));
        // Llama 3.1: the key already states the scaled window.
        write(
            r#"{"max_position_embeddings":131072,"rope_scaling":{"rope_type":"llama3","factor":8.0,"original_max_position_embeddings":8192}}"#,
        );
        assert_eq!(super::read_max_ctx(dir.path(), "t"), Some(131072));
        // No original window stated: the key alone.
        write(r#"{"max_position_embeddings":4096,"rope_scaling":{"type":"linear","factor":2.0}}"#);
        assert_eq!(super::read_max_ctx(dir.path(), "t"), Some(4096));
        // InternVL2 states its language model's window under `llm_config`.
        write(r#"{"model_type":"internvl_chat","llm_config":{"max_position_embeddings":131072}}"#);
        assert_eq!(super::read_max_ctx(dir.path(), "t"), Some(131072));
    }
}
