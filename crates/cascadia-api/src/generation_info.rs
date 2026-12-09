//! What a model directory says about generation: its context window and its
//! recommended sampling values. Read once at startup by the CLI to resolve
//! the server's [`crate::GenerationDefaults`].

use std::path::Path;

/// Generation facts read from a model directory. Every field is `None` when
/// the files are missing, malformed, or do not carry the key.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ModelGenerationInfo {
    /// The model's context window from `config.json`, read by
    /// [`cascadia_types::context_window_of`] (the reader the ov-genai prompt
    /// check uses too; ov-runtime, ov-dist-spec, gemma4 and qwen35 have
    /// their own).
    pub context_window: Option<u32>,
    /// The compiled KV size of a static-shape (NPU) `cascadia shard` export:
    /// the smallest `static_context` over the `stage_<r>/stage_config.json`
    /// files whose `stateful` is false. Only the ov-runtime engine uses it.
    pub static_context: Option<u32>,
    /// `generation_config.json` `temperature`.
    pub temperature: Option<f32>,
    /// `generation_config.json` `top_p`.
    pub top_p: Option<f32>,
}

/// Reads `generation_config.json` and `config.json` from `model_dir`, then
/// from `model_dir/tokenizer/` for any value the root does not give, plus the
/// static (NPU) context of a shard tree. Never fails: a missing or malformed
/// file just leaves its fields `None` ([`model_file_warnings`] says which).
pub fn read_model_generation_info(model_dir: &Path) -> ModelGenerationInfo {
    let dirs = [model_dir.to_path_buf(), model_dir.join("tokenizer")];
    let sampling = |key: &str| {
        first(&dirs, "generation_config.json", |v| {
            v.get(key)
                .and_then(|x| x.as_f64())
                // The range is the CLI's call (it warns about a value it
                // ignores); only non-numbers are dropped here.
                .filter(|x| x.is_finite())
                .map(|x| x as f32)
        })
    };
    ModelGenerationInfo {
        // One reader for this and the ov-genai prompt check (see
        // `cascadia_types::context_window_of`).
        context_window: first(&dirs, "config.json", cascadia_types::context_window_of),
        static_context: static_context(model_dir),
        temperature: sampling("temperature"),
        top_p: sampling("top_p"),
    }
}

/// The first value `get` finds in `file` across `dirs`, in order. A missing
/// or malformed file, or one without the value, falls through to the next.
fn first<T>(
    dirs: &[std::path::PathBuf],
    file: &str,
    get: impl Fn(&serde_json::Value) -> Option<T>,
) -> Option<T> {
    dirs.iter()
        .filter_map(|d| read_json(&d.join(file)))
        .find_map(|v| get(&v))
}

fn read_json(path: &Path) -> Option<serde_json::Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// Why the generation files of a model directory, or the sampling values in
/// them, cannot be used, one line for each, naming the file. Such a file or
/// value is skipped as if it were absent ([`read_model_generation_info`]), so
/// the CLI logs these once at startup. A missing file, a missing key and a
/// `null` value give none.
pub fn model_file_warnings(model_dir: &Path) -> Vec<String> {
    use std::io::ErrorKind;
    let mut w = Vec::new();
    for dir in [model_dir.to_path_buf(), model_dir.join("tokenizer")] {
        for file in ["config.json", "generation_config.json"] {
            let path = dir.join(file);
            let bytes = match std::fs::read(&path) {
                Ok(b) => b,
                // `NotADirectory`: the model is a single file (a GGUF).
                Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
                    continue
                }
                Err(e) => {
                    w.push(format!("cannot read {}: {e}; ignoring it", path.display()));
                    continue;
                }
            };
            let json: serde_json::Value = match serde_json::from_slice(&bytes) {
                Ok(v) => v,
                Err(e) => {
                    w.push(format!(
                        "{} is not valid JSON: {e}; ignoring it",
                        path.display()
                    ));
                    continue;
                }
            };
            if file != "generation_config.json" {
                continue;
            }
            for key in ["temperature", "top_p"] {
                if let Some(v) = json.get(key).filter(|v| !v.is_null() && !v.is_number()) {
                    w.push(format!(
                        "{}: {key} is {v}, not a number; ignoring it",
                        path.display()
                    ));
                }
            }
        }
    }
    w
}

/// Smallest `static_context` over `stage_*/stage_config.json` with
/// `"stateful": false` (an absent `stateful` means stateful, as the engine
/// reads it).
fn static_context(model_dir: &Path) -> Option<u32> {
    std::fs::read_dir(model_dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("stage_"))
        .filter_map(|e| read_json(&e.path().join("stage_config.json")))
        .filter(|v| v.get("stateful").and_then(|s| s.as_bool()) == Some(false))
        .filter_map(|v| v.get("static_context")?.as_u64())
        .filter_map(|c| u32::try_from(c).ok())
        .filter(|&c| c > 0)
        .min()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, rel: &str, body: &str) {
        let p = dir.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, body).unwrap();
    }

    #[test]
    fn empty_dir_gives_nothing() {
        let d = tempfile::tempdir().unwrap();
        assert_eq!(
            read_model_generation_info(d.path()),
            ModelGenerationInfo::default()
        );
    }

    #[test]
    fn missing_dir_gives_nothing() {
        let d = tempfile::tempdir().unwrap();
        let info = read_model_generation_info(&d.path().join("absent"));
        assert_eq!(info, ModelGenerationInfo::default());
    }

    #[test]
    fn config_without_a_window_key_gives_no_window() {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "config.json", r#"{"hidden_size": 4096}"#);
        assert_eq!(read_model_generation_info(d.path()).context_window, None);
    }

    #[test]
    fn window_from_max_position_embeddings() {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "config.json",
            r#"{"max_position_embeddings": 32768}"#,
        );
        assert_eq!(
            read_model_generation_info(d.path()).context_window,
            Some(32768)
        );
    }

    #[test]
    fn window_keys_follow_the_vllm_order() {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "config.json",
            r#"{"seq_len": 1, "n_positions": 2048}"#,
        );
        assert_eq!(
            read_model_generation_info(d.path()).context_window,
            Some(2048)
        );
    }

    #[test]
    fn window_under_text_config() {
        // Gemma keeps the window under `text_config`.
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "config.json",
            r#"{"text_config": {"max_position_embeddings": 131072}}"#,
        );
        assert_eq!(
            read_model_generation_info(d.path()).context_window,
            Some(131072)
        );
    }

    #[test]
    fn text_config_window_wins_over_the_root() {
        // The repo's rule (qwen35 `read_max_ctx`) and vLLM's: a multimodal
        // config's root window is the vision/wrapper one, not the LM's.
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "config.json",
            r#"{"text_config": {"max_position_embeddings": 262144}, "max_position_embeddings": 4096}"#,
        );
        assert_eq!(
            read_model_generation_info(d.path()).context_window,
            Some(262144)
        );
    }

    #[test]
    fn root_window_when_text_config_has_none() {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "config.json",
            r#"{"text_config": {"hidden_size": 8}, "max_position_embeddings": 4096}"#,
        );
        assert_eq!(
            read_model_generation_info(d.path()).context_window,
            Some(4096)
        );
    }

    #[test]
    fn root_wins_and_tokenizer_dir_is_the_fallback() {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "tokenizer/config.json",
            r#"{"max_position_embeddings": 8192}"#,
        );
        write(
            d.path(),
            "tokenizer/generation_config.json",
            r#"{"temperature": 0.6}"#,
        );
        let info = read_model_generation_info(d.path());
        assert_eq!(info.context_window, Some(8192));
        assert_eq!(info.temperature, Some(0.6));

        write(
            d.path(),
            "config.json",
            r#"{"max_position_embeddings": 4096}"#,
        );
        write(
            d.path(),
            "generation_config.json",
            r#"{"temperature": 0.3}"#,
        );
        let info = read_model_generation_info(d.path());
        assert_eq!(info.context_window, Some(4096));
        assert_eq!(info.temperature, Some(0.3));
    }

    #[test]
    fn sampling_values_from_generation_config() {
        let d = tempfile::tempdir().unwrap();
        // `do_sample` is not applied.
        write(
            d.path(),
            "generation_config.json",
            r#"{"do_sample": false, "temperature": 0.7, "top_p": 0.8, "top_k": 20}"#,
        );
        let info = read_model_generation_info(d.path());
        assert_eq!(info.temperature, Some(0.7));
        assert_eq!(info.top_p, Some(0.8));
    }

    #[test]
    fn generation_config_without_sampling_keys_gives_none() {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "generation_config.json", r#"{"eos_token_id": 2}"#);
        let info = read_model_generation_info(d.path());
        assert_eq!(info.temperature, None);
        assert_eq!(info.top_p, None);
    }

    #[test]
    fn malformed_json_gives_none_never_a_panic() {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "config.json", "{not json");
        write(d.path(), "generation_config.json", "");
        write(d.path(), "stage_0/stage_config.json", "[");
        assert_eq!(
            read_model_generation_info(d.path()),
            ModelGenerationInfo::default()
        );
        // Wrong types are ignored too.
        write(
            d.path(),
            "config.json",
            r#"{"max_position_embeddings": "lots"}"#,
        );
        write(
            d.path(),
            "generation_config.json",
            r#"{"temperature": "hot", "top_p": null}"#,
        );
        assert_eq!(
            read_model_generation_info(d.path()),
            ModelGenerationInfo::default()
        );
    }

    /// A file that is there but cannot be used is named, with the reason.
    #[test]
    fn unusable_model_files_are_named_in_a_warning() {
        for (file, body, reason) in [
            (
                "config.json",
                r#"{"max_position_embeddings": 327"#,
                "not valid JSON: EOF",
            ),
            (
                "generation_config.json",
                r#"{"temperature": 0.6,}"#,
                "not valid JSON: trailing comma",
            ),
            (
                "tokenizer/generation_config.json",
                r#"{"temperature": "0.6"}"#,
                r#"temperature is "0.6", not a number"#,
            ),
            (
                "generation_config.json",
                r#"{"temperature": 0.6, "top_p": [0.9]}"#,
                "top_p is [0.9], not a number",
            ),
        ] {
            let d = tempfile::tempdir().unwrap();
            write(d.path(), file, body);
            let w = model_file_warnings(d.path());
            assert_eq!(w.len(), 1, "{file}: {w:?}");
            let path = file
                .split('/')
                .fold(d.path().to_path_buf(), |p, f| p.join(f));
            assert!(w[0].contains(&path.display().to_string()), "{w:?}");
            assert!(w[0].contains(reason), "{w:?}");
        }
        // Unreadable: a directory in the file's place.
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir(d.path().join("config.json")).unwrap();
        let w = model_file_warnings(d.path());
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(
            w[0].contains("cannot read") && w[0].contains("config.json"),
            "{w:?}"
        );
    }

    #[test]
    fn missing_model_files_and_null_values_give_no_warning() {
        let none = Vec::<String>::new();
        let d = tempfile::tempdir().unwrap();
        assert_eq!(model_file_warnings(d.path()), none);
        assert_eq!(model_file_warnings(&d.path().join("absent")), none);
        // A model that is one file, as sycl-llama's GGUF.
        write(d.path(), "m.gguf", "GGUF");
        assert_eq!(model_file_warnings(&d.path().join("m.gguf")), none);
        write(d.path(), "config.json", "{}");
        write(
            d.path(),
            "generation_config.json",
            r#"{"temperature": 0.7, "top_p": null}"#,
        );
        assert_eq!(model_file_warnings(d.path()), none);
    }

    #[test]
    fn malformed_root_file_falls_back_to_tokenizer_dir() {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "config.json", "{oops");
        write(
            d.path(),
            "tokenizer/config.json",
            r#"{"max_position_embeddings": 2048}"#,
        );
        assert_eq!(
            read_model_generation_info(d.path()).context_window,
            Some(2048)
        );
    }

    #[test]
    fn static_context_is_the_smallest_stateless_stage() {
        let d = tempfile::tempdir().unwrap();
        write(
            d.path(),
            "pipeline_config.json",
            r#"{"model_id": "m", "num_stages": 3}"#,
        );
        write(
            d.path(),
            "stage_0/stage_config.json",
            r#"{"stateful": false, "static_context": 2048}"#,
        );
        write(
            d.path(),
            "stage_1/stage_config.json",
            r#"{"stateful": false, "static_context": 1024}"#,
        );
        // A stateful stage's static_context is not a compiled KV size.
        write(
            d.path(),
            "stage_2/stage_config.json",
            r#"{"stateful": true, "static_context": 512}"#,
        );
        assert_eq!(
            read_model_generation_info(d.path()).static_context,
            Some(1024)
        );
    }

    #[test]
    fn stateful_or_unmarked_stages_have_no_static_context() {
        let d = tempfile::tempdir().unwrap();
        // Absent `stateful` = stateful (the engine's default).
        write(
            d.path(),
            "stage_0/stage_config.json",
            r#"{"static_context": 1024}"#,
        );
        write(
            d.path(),
            "stage_1/stage_config.json",
            r#"{"stateful": true}"#,
        );
        assert_eq!(read_model_generation_info(d.path()).static_context, None);
    }

    fn window_with(config: &str) -> Option<u32> {
        let d = tempfile::tempdir().unwrap();
        write(d.path(), "config.json", config);
        read_model_generation_info(d.path()).context_window
    }

    #[test]
    fn rope_scaling_multiplies_the_window_as_vllm_does() {
        for (config, want) in [
            // A YaRN entry with both a factor and the original length spans
            // original x factor (what the RoPE is built for, and the length
            // vLLM's context-extension guide serves), unless the stated
            // window is larger.
            (
                r#"{"max_position_embeddings": 40960, "rope_scaling":
                    {"rope_type": "yarn", "factor": 4.0,
                     "original_max_position_embeddings": 32768}}"#,
                131072,
            ),
            (
                r#"{"max_position_embeddings": 32768, "rope_scaling":
                    {"type": "yarn", "factor": 4.0,
                     "original_max_position_embeddings": 32768}}"#,
                131072,
            ),
            // DeepSeek-V3 states the scaled window already: 4096 x 40.
            (
                r#"{"max_position_embeddings": 163840, "rope_scaling":
                    {"type": "yarn", "factor": 40.0,
                     "original_max_position_embeddings": 4096}}"#,
                163840,
            ),
            // Without the original length, YaRN variants already count the
            // scaling in the window (vLLM).
            (
                r#"{"max_position_embeddings": 32768, "rope_scaling":
                    {"type": "yarn", "factor": 4.0}}"#,
                32768,
            ),
            (
                r#"{"max_position_embeddings": 163840, "rope_scaling":
                    {"type": "deepseek_yarn", "factor": 40.0}}"#,
                163840,
            ),
            (
                r#"{"max_position_embeddings": 16384, "rope_scaling":
                    {"rope_type": "deepseek_llama_scaling", "factor": 4.0}}"#,
                16384,
            ),
            // Newer configs name it rope_parameters.
            (
                r#"{"max_position_embeddings": 4096, "rope_parameters":
                    {"rope_type": "linear", "factor": 2.0}}"#,
                8192,
            ),
            (
                r#"{"max_position_embeddings": 4096, "rope_scaling":
                    {"type": "linear", "factor": 2.0}}"#,
                8192,
            ),
            (
                r#"{"max_position_embeddings": 4096, "rope_scaling":
                    {"rope_type": "dynamic", "factor": 1.5}}"#,
                6144,
            ),
            // Types whose window already includes the scaling.
            (
                r#"{"max_position_embeddings": 131072, "rope_scaling":
                    {"rope_type": "llama3", "factor": 8.0,
                     "original_max_position_embeddings": 8192}}"#,
                131072,
            ),
            (
                r#"{"max_position_embeddings": 131072, "rope_scaling":
                    {"type": "longrope", "factor": 32.0,
                     "original_max_position_embeddings": 4096}}"#,
                131072,
            ),
            (
                r#"{"max_position_embeddings": 4096, "rope_scaling":
                    {"type": "su", "factor": 2.0}}"#,
                4096,
            ),
            // vLLM multiplies any other type that carries a factor,
            // `default` and `mrope` included.
            (
                r#"{"max_position_embeddings": 32768, "rope_scaling":
                    {"type": "mrope", "factor": 2.0}}"#,
                65536,
            ),
            (
                r#"{"max_position_embeddings": 4096, "rope_scaling":
                    {"rope_type": "default", "factor": 2.0}}"#,
                8192,
            ),
            // A null rope_scaling next to rope_parameters: the latter counts.
            (
                r#"{"max_position_embeddings": 4096, "rope_scaling": null,
                    "rope_parameters": {"rope_type": "linear", "factor": 2.0}}"#,
                8192,
            ),
            // Per-layer-type rope_parameters: the layers' own entries count.
            (
                r#"{"max_position_embeddings": 4096, "rope_parameters":
                    {"full_attention": {"rope_type": "linear", "factor": 4.0},
                     "sliding_attention": {"rope_type": "default"}}}"#,
                16384,
            ),
            (
                r#"{"max_position_embeddings": 40960, "rope_parameters":
                    {"full_attention": {"rope_type": "yarn", "factor": 4.0}}}"#,
                40960,
            ),
            // A factor below 1 is not an extension: unchanged.
            (
                r#"{"max_position_embeddings": 8192, "rope_scaling":
                    {"rope_type": "linear", "factor": 0.5}}"#,
                8192,
            ),
            // Absent, null, or without a numeric factor: unchanged.
            (r#"{"max_position_embeddings": 4096}"#, 4096),
            (
                r#"{"max_position_embeddings": 4096, "rope_scaling": null}"#,
                4096,
            ),
            (
                r#"{"max_position_embeddings": 4096, "rope_scaling": {"type": "linear"}}"#,
                4096,
            ),
            (
                r#"{"max_position_embeddings": 4096, "rope_scaling":
                    {"type": "linear", "factor": "2"}}"#,
                4096,
            ),
        ] {
            assert_eq!(window_with(config), Some(want), "{config}");
        }
    }

    #[test]
    fn rope_scaling_comes_from_where_the_window_came_from() {
        // The window from text_config takes text_config's scaling, not the
        // root's.
        assert_eq!(
            window_with(
                r#"{"text_config": {"max_position_embeddings": 4096,
                     "rope_scaling": {"type": "linear", "factor": 2.0}},
                    "rope_scaling": {"type": "linear", "factor": 8.0}}"#
            ),
            Some(8192)
        );
        // A root window with the root's scaling.
        assert_eq!(
            window_with(
                r#"{"text_config": {"hidden_size": 8,
                     "rope_scaling": {"type": "linear", "factor": 8.0}},
                    "max_position_embeddings": 4096,
                    "rope_scaling": {"type": "linear", "factor": 2.0}}"#
            ),
            Some(8192)
        );
    }

    /// Gemma 3's window already counts its linear scaling (vLLM skips it),
    /// whether the model type sits at the root or in text_config.
    #[test]
    fn gemma3_window_is_not_scaled_again() {
        for config in [
            r#"{"model_type": "gemma3", "text_config": {"model_type": "gemma3_text",
                 "max_position_embeddings": 131072,
                 "rope_scaling": {"rope_type": "linear", "factor": 8.0}}}"#,
            r#"{"model_type": "gemma3_text", "max_position_embeddings": 131072,
                 "rope_scaling": {"rope_type": "linear", "factor": 8.0}}"#,
        ] {
            assert_eq!(window_with(config), Some(131072), "{config}");
        }
    }
}
