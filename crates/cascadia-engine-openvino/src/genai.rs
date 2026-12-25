//! Single-stage engine backed by `openvino_genai::LLMPipeline`.
//!
//! Mirrors `cascadia/worker/engines/openvino/genai_engine.py`. Three classes
//! of acceleration:
//!
//! * **FastDraft speculative decode** when `draft_model_path` is set.
//! * **Prompt Lookup decoding** when `prompt_lookup_ngram > 0`.
//! * **Plugin properties** (CACHE_DIR, KV_CACHE_PRECISION,
//!   DYNAMIC_QUANTIZATION_GROUP_SIZE) via `PluginConfig`.
//!
//! Token counting uses the LlmPipeline tokenizer (per the c57 lesson —
//! `perf_metrics` defaults to `max_new_tokens` when EOS fires early on
//! short greedy decodes, which inflates reported tok/s). The finish
//! reason is the one the pipeline reports (see `stateful_finish`).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use cascadia_engine::{
    Builder, Engine, EngineError, EngineResult, InflightCancel, LoadStream, OneShotStop,
    PromptCounter, VisibleArm,
};
use cascadia_ov_genai_shim::{
    CbFinish, CbHandle, CbPipeline, CbRead, CbSchedulerConfig, CbStatus, Error as OvError,
    GenConfig, GenResult, LlmPipeline, PluginConfig, PollAction, Tokenizer as OvTokenizer,
};
use cascadia_types::{
    Chunk, FinishReason, GenerationTask, LoadProgress, PeerLayout, SamplingParams, ShardSpec,
    TaskId,
};
use futures::stream;
use tracing::{info, warn};

/// GenAI 2026.5's `GenerationConfig::validate()` rejects more draft tokens per
/// round, at generate time; refuse them at load on every SDK instead (older ones
/// drafted that many, which never pays off). Only with a draft model: without
/// one `--spec-k` is ignored.
const MAX_SPECULATIVE_K: u32 = 100;

pub struct OvGenaiBuilder {
    pub model_path: String,
    pub device: String,
    pub cache_dir: Option<String>,
    pub kv_cache_precision: Option<String>,
    pub dyn_quant_group: Option<String>,
    /// Extra `(key, value)` OV plugin properties (PERFORMANCE_HINT,
    /// INFERENCE_PRECISION_HINT, NPU knobs, …) plumbed verbatim from the CLI.
    pub ov_properties: Vec<(String, String)>,
    pub draft_model_path: Option<String>,
    pub draft_device: Option<String>,
    pub speculative_k: u32,
    pub prompt_lookup_ngram: u32,
    /// True when the API pre-renders the model's chat template (so the engine
    /// tells ov-genai to skip its internal apply — lets `enable_thinking` work).
    pub prompt_pretemplated: bool,
    /// Continuous batching (#20): serve concurrent requests through one
    /// `ContinuousBatchingPipeline` instead of one-generation-per-`step()`.
    pub continuous_batching: Option<CbSchedulerConfig>,
    /// Largest prompt, in tokens, `submit` accepts; 0 means the served window
    /// (see `with_prompt_token_limit`).
    pub prompt_token_limit: u32,
    /// The server's known context window. Without `--cb` one `generate()`
    /// call makes the whole answer, so its limit is cut to what the prompt
    /// leaves of this window.
    pub context_window: Option<u32>,
    /// End a running stateful generation at a `stop` match. Default
    /// true; off when the server has a marker dialect, whose filtered text is
    /// not what the engine sees (the CLI decides).
    pub engine_stop_check: bool,
    pipe: Option<Box<dyn StatefulPipe>>,
    cb_pipe: Option<CbPipeline>,
}

impl Default for OvGenaiBuilder {
    fn default() -> Self {
        Self::new(String::new(), String::new())
    }
}

impl OvGenaiBuilder {
    pub fn new(model_path: impl Into<String>, device: impl Into<String>) -> Self {
        Self {
            model_path: model_path.into(),
            device: device.into(),
            cache_dir: None,
            kv_cache_precision: None,
            dyn_quant_group: None,
            ov_properties: Vec::new(),
            draft_model_path: None,
            draft_device: None,
            speculative_k: 0,
            prompt_lookup_ngram: 0,
            prompt_pretemplated: false,
            continuous_batching: None,
            prompt_token_limit: 0,
            context_window: None,
            engine_stop_check: true,
            pipe: None,
            cb_pipe: None,
        }
    }

    /// Whether the stateful engine ends a running generation at a `stop`
    /// match (see [`Self::engine_stop_check`]).
    pub fn with_engine_stop_check(mut self, on: bool) -> Self {
        self.engine_stop_check = on;
        self
    }

    /// The server's known context window (see [`Self::context_window`]).
    pub fn with_context_window(mut self, window: Option<u32>) -> Self {
        self.context_window = window;
        self
    }

    /// Enable continuous batching (#20) with the given scheduler knobs.
    pub fn with_continuous_batching(mut self, sched: CbSchedulerConfig) -> Self {
        self.continuous_batching = Some(sched);
        self
    }

    /// Refuse prompts over `limit` tokens at `submit` with `PromptTooLong`, before any
    /// generation starts. Past the model's window ov-genai does not fail on its own: on CPU
    /// it generates junk with a normal finish. Unset, the limit is the served window: the NPU
    /// `MAX_PROMPT_LEN` (GenAI's default 1024), else the model config's window
    /// ([`cascadia_types::context_window_of`], RoPE scaling applied). The count is of the prompt as submitted, so when ov-genai
    /// applies the chat template itself the template's own tokens are not counted.
    pub fn with_prompt_token_limit(mut self, limit: u32) -> Self {
        self.prompt_token_limit = limit;
        self
    }

    /// Set when the API renders the chat template itself (template loaded).
    pub fn with_prompt_pretemplated(mut self, v: bool) -> Self {
        self.prompt_pretemplated = v;
        self
    }

    pub fn with_cache_dir(mut self, dir: impl Into<String>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
    pub fn with_kv_cache_precision(mut self, prec: impl Into<String>) -> Self {
        self.kv_cache_precision = Some(prec.into());
        self
    }
    pub fn with_dyn_quant_group(mut self, group: impl Into<String>) -> Self {
        self.dyn_quant_group = Some(group.into());
        self
    }
    /// Append extra `(key, value)` OV plugin properties (CLI perf flags).
    pub fn with_ov_properties(mut self, props: Vec<(String, String)>) -> Self {
        self.ov_properties.extend(props);
        self
    }
    pub fn with_draft(
        mut self,
        path: impl Into<String>,
        device: impl Into<String>,
        k: u32,
    ) -> Self {
        self.draft_model_path = Some(path.into());
        self.draft_device = Some(device.into());
        self.speculative_k = k;
        self
    }
    pub fn with_prompt_lookup(mut self, ngram: u32) -> Self {
        self.prompt_lookup_ngram = ngram;
        self
    }

    /// Whether a draft-model or prompt-lookup pipeline must get a `scheduler_config` with
    /// prefix caching off. Not when a device is "NPU" (the exact name GenAI compares): GenAI
    /// then uses its stateful pipeline, which does not accept the `scheduler_config` property.
    /// Elsewhere only when the main or the draft model has recurrent layers: GenAI refuses prefix
    /// caching with candidate tokens for those models only, so all others keep its default.
    fn disable_prefix_caching(&self) -> bool {
        self.device != "NPU"
            && self.draft_device.as_deref() != Some("NPU")
            && std::iter::once(&self.model_path)
                .chain(&self.draft_model_path)
                .any(|dir| model_may_be_recurrent(dir))
    }

    fn build_plugin_config(&self) -> PluginConfig {
        let mut cfg = PluginConfig::new();
        if let Some(dir) = &self.cache_dir {
            cfg = cfg.with("CACHE_DIR", dir);
        }
        if let Some(prec) = &self.kv_cache_precision {
            cfg = cfg.with("KV_CACHE_PRECISION", prec);
        }
        if let Some(group) = &self.dyn_quant_group {
            cfg = cfg.with("DYNAMIC_QUANTIZATION_GROUP_SIZE", group);
        }
        for (key, val) in &self.ov_properties {
            cfg = cfg.with(key, val);
        }
        cfg
    }
}

/// ov::genai builds its tokenizer from OpenVINO IRs in the model dir. Without
/// them the pipeline still constructs, then every request returns an empty
/// string with no error — reject the directory instead of serving silence.
fn check_tokenizer_irs(dir: &str) -> EngineResult<()> {
    let d = PathBuf::from(dir);
    let missing: Vec<&str> = ["openvino_tokenizer.xml", "openvino_detokenizer.xml"]
        .into_iter()
        .filter(|f| !d.join(f).exists())
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    // A staged tree is a common mistake here: it has no tokenizer IRs because the
    // staged engines tokenize in Rust. Say so — and name the engine that matches
    // this tree — rather than telling the user to re-export a model they already
    // exported. Two tree shapes exist: export_shards.py / the gemma4 exporters
    // write pipeline_config.json, while the surgery exporters write manifest.json.
    let read_key = |file: &str, key: &str| -> Option<String> {
        std::fs::read_to_string(d.join(file))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v[key].as_str().map(str::to_owned))
    };
    let engine = match (
        read_key("pipeline_config.json", "export_version"),
        read_key("manifest.json", "arch"),
    ) {
        (Some(v), _) if v.starts_with("gemma4") => Some("gemma4"),
        (Some(_), _) => Some("ov-runtime"),
        // qwen3_5 (dense Qwen3.8) and qwen3_5_moe (Qwen3.5/3.6) share the
        // surgery exporter and the staged engine.
        (_, Some(a)) if a.starts_with("qwen3_5") => Some("qwen35"),
        (_, Some(_)) => Some("sparse-moe"),
        _ => None,
    };
    if let Some(engine) = engine {
        return Err(EngineError::InvalidConfig(format!(
            "{dir} is a staged tree, which ov-genai cannot serve. Use --engine {engine}."
        )));
    }
    Err(EngineError::InvalidConfig(format!(
        "{} missing from {dir}. ov-genai needs the tokenizer IRs beside the model IR; \
         an export without them generates empty output. Re-export with \
         `pip install \"optimum-intel[openvino]\"` + `optimum-cli export openvino`, \
         or download a pre-exported IR.",
        missing.join(" + "),
    )))
}

#[async_trait]
impl Builder for OvGenaiBuilder {
    async fn connect(&mut self, peers: PeerLayout) -> EngineResult<()> {
        if peers.upstream.is_some() || peers.downstream.is_some() {
            return Err(EngineError::PeerRejected(
                "ov-genai is single-stage only; do not configure peers".into(),
            ));
        }
        Ok(())
    }

    async fn load(&mut self, shard: ShardSpec) -> EngineResult<LoadStream> {
        if !(shard.is_first_stage && shard.is_last_stage) {
            return Err(EngineError::ShardRejected(
                "ov-genai requires --total 1".into(),
            ));
        }
        if self.draft_model_path.is_some() && self.prompt_lookup_ngram > 0 {
            return Err(EngineError::InvalidConfig(
                "--draft-model and --prompt-lookup are mutually exclusive (both set \
                 GenerationConfig.num_assistant_tokens). Use one."
                    .into(),
            ));
        }
        if self.draft_model_path.is_some() && self.speculative_k > MAX_SPECULATIVE_K {
            return Err(EngineError::InvalidConfig(format!(
                "--spec-k {} is above the limit of {MAX_SPECULATIVE_K} draft tokens per round \
                 (GenerationConfig.num_assistant_tokens)",
                self.speculative_k
            )));
        }
        if self.continuous_batching.is_some()
            && (self.draft_model_path.is_some() || self.prompt_lookup_ngram > 0)
        {
            return Err(EngineError::InvalidConfig(
                "--cb is incompatible with --draft-model / --prompt-lookup: the \
                 continuous-batching scheduler owns batch composition. Drop one."
                    .into(),
            ));
        }

        if !PathBuf::from(&self.model_path).exists() {
            return Err(EngineError::ModelNotFound(self.model_path.clone()));
        }
        if let Some(dpath) = &self.draft_model_path {
            if !PathBuf::from(dpath).exists() {
                return Err(EngineError::ModelNotFound(dpath.clone()));
            }
        }

        check_tokenizer_irs(&self.model_path)?;
        if let Some(draft) = &self.draft_model_path {
            check_tokenizer_irs(draft)?;
        }

        let mut progress = vec![LoadProgress::message(format!(
            "locating IR at {}",
            self.model_path
        ))];

        let plugin = self.build_plugin_config();
        // VLM-layout export (Qwen3.5/3.6 etc.): language model + separate
        // embeddings IRs, no `openvino_model.xml`. Needs VLMPipeline —
        // LLMPipeline fails on it with "Port for tensor name input_ids
        // was not found". Served text-only.
        let model_dir = PathBuf::from(&self.model_path);
        let is_vlm_layout = is_vlm_layout(&model_dir);
        if let Some(sched) = &self.continuous_batching {
            if is_vlm_layout {
                return Err(EngineError::InvalidConfig(
                    "--cb is not supported on VLM-layout exports; \
                     ContinuousBatchingPipeline needs a plain LM export"
                        .into(),
                ));
            }
            progress.push(LoadProgress::message(format!(
                "compiling ContinuousBatchingPipeline on {} (cache {} GB, max_num_seqs {}, \
                 max_batched_tokens {})",
                self.device, sched.cache_size_gb, sched.max_num_seqs, sched.max_num_batched_tokens,
            )));
            let pipe = CbPipeline::new(&self.model_path, &self.device, sched, &plugin)
                .map_err(map_ov_err)?;
            progress.push(LoadProgress::ready());
            self.cb_pipe = Some(pipe);
            return Ok(Box::pin(stream::iter(progress)));
        }
        let pipe = if is_vlm_layout {
            if self.draft_model_path.is_some() {
                return Err(EngineError::InvalidConfig(
                    "--draft-model is not supported on VLM-layout exports; \
                     use --prompt-lookup instead"
                        .into(),
                ));
            }
            let prompt_lookup = self.prompt_lookup_ngram > 0;
            progress.push(LoadProgress::message(format!(
                "VLM-layout export detected; compiling VLMPipeline{} on {}",
                if prompt_lookup {
                    " + prompt_lookup"
                } else {
                    ""
                },
                self.device
            )));
            LlmPipeline::vlm(
                &self.model_path,
                &self.device,
                prompt_lookup,
                prompt_lookup && self.disable_prefix_caching(),
                &plugin,
            )
            .map_err(map_ov_err)?
        } else if let Some(dpath) = &self.draft_model_path {
            progress.push(LoadProgress::message(format!(
                "loading draft model {dpath}"
            )));
            progress.push(LoadProgress::message(format!(
                "compiling LLMPipeline + draft on {}",
                self.device
            )));
            LlmPipeline::with_draft(
                &self.model_path,
                &self.device,
                dpath,
                self.draft_device.as_deref().unwrap_or(&self.device),
                self.disable_prefix_caching(),
                &plugin,
            )
            .map_err(map_ov_err)?
        } else if self.prompt_lookup_ngram > 0 {
            progress.push(LoadProgress::message(format!(
                "compiling LLMPipeline + prompt_lookup (n={}) on {}",
                self.prompt_lookup_ngram, self.device
            )));
            LlmPipeline::with_prompt_lookup(
                &self.model_path,
                &self.device,
                self.disable_prefix_caching(),
                &plugin,
            )
            .map_err(map_ov_err)?
        } else {
            progress.push(LoadProgress::message(format!(
                "compiling LLMPipeline on {}",
                self.device
            )));
            LlmPipeline::new(&self.model_path, &self.device, &plugin).map_err(map_ov_err)?
        };
        progress.push(LoadProgress::ready());

        self.pipe = Some(Box::new(pipe));
        Ok(Box::pin(stream::iter(progress)))
    }

    fn build(self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        let prompt_token_limit = match self.prompt_token_limit {
            0 => default_prompt_token_limit(&self.device, &self.model_path, &self.ov_properties),
            n => n,
        };
        // The CB engine rebuilds its pipeline from the same plugin config.
        let plugin = self.build_plugin_config();
        if let Some(pipe) = self.cb_pipe {
            let sched = self.continuous_batching.clone().unwrap_or_default();
            let batch_token_cap = cb_batch_token_cap(&sched);
            let cb_limit = cb_prompt_token_limit(prompt_token_limit, batch_token_cap);
            if cb_limit != prompt_token_limit {
                warn!(
                    limit = cb_limit,
                    model_limit = prompt_token_limit,
                    max_batched_tokens = sched.max_num_batched_tokens,
                    "ov-genai cb: prompt limit lowered to the scheduler batch size \
                     (--cb-max-batched-tokens, or OpenVINO's 256 when unset) because \
                     --cb-dynamic-split-fuse is off; a longer prompt fails the scheduler \
                     iteration, so it is refused up front instead"
                );
            }
            let (model_path, device) = (self.model_path.clone(), self.device.clone());
            let rebuild: CbPipeFactory = Box::new(move || {
                CbPipeline::new(&model_path, &device, &sched, &plugin)
                    .map(|p| Box::new(p) as Box<dyn CbPipe>)
            });
            return Ok(Box::new(OvGenaiCbEngine {
                // Not counted when the pipeline adds its own template to the prompt.
                counter: self
                    .prompt_pretemplated
                    .then(|| prompt_counter(self.model_path.clone())),
                active: Vec::new(),
                pipe: CbPipeSlot::Ready(Box::new(pipe)),
                rebuild,
                prompt_pretemplated: self.prompt_pretemplated,
                prompt_token_limit: cb_limit,
                batch_token_cap,
                next_request_id: 0,
                max_tokens_default: 256,
                idle_steps: 0,
                step_failures: 0,
                rebuild_failures: 0,
            }));
        }
        let pipe = self.pipe.ok_or(EngineError::NotLoaded)?;
        Ok(Box::new(OvGenaiEngine {
            counter: Some(prompt_counter(self.model_path.clone())),
            pipe,
            speculative_k: self.speculative_k,
            prompt_lookup_ngram: self.prompt_lookup_ngram,
            prompt_pretemplated: self.prompt_pretemplated,
            prompt_token_limit,
            pending: Vec::new(),
            max_tokens_default: 256,
            context_window: self.context_window,
            inflight: Arc::new(InflightCancel::new()),
            engine_stop_check: self.engine_stop_check,
            streamer_thread_logged: false,
        }))
    }
}

fn is_vlm_layout(dir: &std::path::Path) -> bool {
    dir.join("openvino_language_model.xml").exists() && !dir.join("openvino_model.xml").exists()
}

/// [`Engine::prompt_counter`] over the model's tokenizer, loaded on the first
/// count: the pipeline's own sits behind the engine lock for as long as it
/// generates.
fn prompt_counter(model_path: String) -> PromptCounter {
    let tokenizer = std::sync::Mutex::new(None::<Arc<OvTokenizer>>);
    Arc::new(move |task: &GenerationTask| {
        let tokenizer = {
            let mut slot = tokenizer.lock().unwrap_or_else(|e| e.into_inner());
            match &*slot {
                Some(t) => t.clone(),
                None => {
                    let vlm = is_vlm_layout(std::path::Path::new(&model_path));
                    let t = OvTokenizer::load(&model_path, vlm).map_err(map_ov_err)?;
                    slot.insert(Arc::new(t)).clone()
                }
            }
        };
        tokenizer.count(&task.prompt).map(Some).map_err(map_ov_err)
    })
}

/// `has_recurrent_layers` of `dir`'s config.json. True when the file cannot be read or parsed:
/// prefix caching on a recurrent model can stop the pipeline for good, so "off" is the safe side.
fn model_may_be_recurrent(dir: &str) -> bool {
    let cfg = std::fs::read_to_string(std::path::Path::new(dir).join("config.json"))
        .map_err(|e| e.to_string())
        .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()));
    match cfg {
        Ok(cfg) => has_recurrent_layers(&cfg),
        Err(error) => {
            info!(
                model = dir,
                error, "ov-genai: config.json is not readable; prefix caching is off"
            );
            true
        }
    }
}

/// Whether a config (top level or `text_config`) has linear-attention or other recurrent layers:
/// a `layer_types` entry that is not an attention type (`full_attention`, `sliding_attention`, …),
/// or, without `layer_types`, a key that only hybrid and SSM models have (Nemotron-H, Zamba2, …)
/// or a `full_attention_interval` above 1. None of these keys: no such layers.
fn has_recurrent_layers(cfg: &serde_json::Value) -> bool {
    const HYBRID_KEYS: [&str; 3] = [
        "hybrid_override_pattern",
        "layers_block_type",
        "hybrid_layer_ids",
    ];
    [cfg, &cfg["text_config"]]
        .into_iter()
        .any(|c| match c["layer_types"].as_array() {
            Some(types) => types.iter().any(|t| {
                !t.as_str()
                    .is_some_and(|t| t.ends_with("attention") && t != "linear_attention")
            }),
            None => {
                c["full_attention_interval"].as_u64().is_some_and(|n| n > 1)
                    || c.as_object().is_some_and(|c| {
                        c.keys().any(|k| {
                            HYBRID_KEYS.contains(&k.as_str())
                                || k.starts_with("mamba_")
                                || k.starts_with("ssm_")
                        })
                    })
            }
        })
}

/// The prompt limit when the embedder sets none: on NPU the `MAX_PROMPT_LEN` GenAI is
/// given (else its default 1024), elsewhere the model's window from its config, read by
/// [`cascadia_types::context_window_of`]; 0 (off) when the model records none.
fn default_prompt_token_limit(device: &str, model_path: &str, props: &[(String, String)]) -> u32 {
    // Same NPU test the CLI uses to decide MAX_PROMPT_LEN applies ("NPU", "NPU.0").
    if device.trim().to_ascii_uppercase().starts_with("NPU") {
        return props
            .iter()
            .find(|(k, _)| k == "MAX_PROMPT_LEN")
            .and_then(|(_, v)| v.parse().ok())
            .unwrap_or(1024);
    }
    let cfg = std::fs::read_to_string(std::path::Path::new(model_path).join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok());
    // The same reader the API sizes answers by. Only a prompt over the window is refused: one
    // shorter leaves the API's window room to answer, and one exactly at it is accepted with
    // no room left, so the API's window cut skips it and the engine bounds that answer.
    cfg.as_ref()
        .and_then(cascadia_types::context_window_of)
        .unwrap_or(0)
}

/// The CB engine's prompt limit. With dynamic split-fuse off, OpenVINO cannot split a
/// prefill across scheduler iterations: a prompt longer than `max_num_batched_tokens`
/// fails the whole iteration ("Sequence length (N) is longer than max number of tokens
/// in batch"), and GenAI 2026.5 then keeps failing every later request on that
/// pipeline. Refuse such prompts at submit with the usual 413 instead. 0 means no limit.
fn cb_prompt_token_limit(limit: u32, batch_token_cap: u32) -> u32 {
    match (limit, batch_token_cap) {
        (n, 0) | (0, n) => n,
        (n, cap) => n.min(cap),
    }
}

/// OpenVINO GenAI's own `max_num_batched_tokens`, used when ours is 0 (the shim then
/// leaves the SDK default in place). 2026.5 `scheduler_config.hpp`: 256.
const OV_DEFAULT_MAX_NUM_BATCHED_TOKENS: u64 = 256;

/// The most prompt tokens one scheduler iteration accepts: `max_num_batched_tokens`
/// (or OpenVINO's default when unset) when dynamic split-fuse is off, else 0 (no cap;
/// the prefill is split).
fn cb_batch_token_cap(sched: &CbSchedulerConfig) -> u32 {
    if sched.dynamic_split_fuse != Some(false) {
        return 0;
    }
    let tokens = match sched.max_num_batched_tokens {
        0 => OV_DEFAULT_MAX_NUM_BATCHED_TOKENS,
        n => n,
    };
    u32::try_from(tokens).unwrap_or(u32::MAX)
}

/// The `PromptTooLong` message for a prompt over `limit` tokens; None when it fits or
/// `limit` is 0.
pub(crate) fn prompt_over_limit(prompt_tokens: u32, limit: u32) -> Option<String> {
    (limit > 0 && prompt_tokens > limit)
        .then(|| format!("prompt is {prompt_tokens} tokens but this model accepts at most {limit}"))
}

/// The submit-time refusal both ov-genai engines share. No count (no tokenizer)
/// passes, as before the limit existed.
fn refuse_over_limit(
    task_id: &impl std::fmt::Display,
    prompt_tokens: Option<u32>,
    limit: u32,
) -> EngineResult<()> {
    match prompt_tokens.and_then(|n| prompt_over_limit(n, limit).map(|msg| (n, msg))) {
        Some((n, msg)) => {
            warn!(task = %task_id, prompt_tokens = n, limit, "ov-genai: refusing over-limit prompt");
            Err(EngineError::PromptTooLong(msg))
        }
        None => Ok(()),
    }
}

fn map_ov_err(err: OvError) -> EngineError {
    match err {
        OvError::Stub => {
            EngineError::Backend("openvino-genai shim built without the `openvino` feature".into())
        }
        OvError::Utf8(s) => EngineError::InvalidConfig(s),
        OvError::Native(s) => EngineError::Backend(s),
    }
}

/// The answer limit for one stateful `generate()` call: `max_new`, cut to
/// what is left of the server's known context window after the prompt, so
/// the prompt plus the answer never run past it. Unchanged when either count
/// is unknown, or when the prompt alone reaches the window (the pipeline
/// accepted it, so that window is not its real limit).
fn stateful_max_new(max_new: u32, prompt_tokens: Option<u32>, window: Option<u32>) -> u32 {
    match (prompt_tokens, window) {
        (Some(prompt), Some(window)) if prompt < window => max_new.min(window - prompt),
        _ => max_new,
    }
}

/// Why one stateful `generate()` call ended: cut at its token limit (`length`)
/// or ended by the model (`stop`). The reason the pipeline reported decides.
///
/// Only when it reported none do the counts decide, which is an estimate.
/// `generated` is the pipeline's own count, 0 when it reports none. It can be
/// wrong: the static NPU pipeline leaves its first token out, and speculative
/// decoding can count a rejected draft token twice. `text_tokens` is the
/// decoded text encoded again, which can be fewer tokens than were made.
fn stateful_finish(
    reported: CbFinish,
    max_new: u32,
    generated: u32,
    text_tokens: Option<u32>,
) -> FinishReason {
    match reported {
        CbFinish::Stop => return FinishReason::Stop,
        CbFinish::Length => return FinishReason::Length,
        CbFinish::Unknown => {}
    }
    let text_at_limit = text_tokens.is_some_and(|n| n >= max_new);
    let at_limit = match generated {
        0 => text_at_limit,
        n => n >= max_new || (n + 1 == max_new && text_at_limit),
    };
    if at_limit {
        FinishReason::Length
    } else {
        FinishReason::Stop
    }
}

/// The slice of [`LlmPipeline`] the stateful engine uses: a test seam like
/// [`CbPipe`], so `step()`'s cancel and stop handling runs without OpenVINO.
trait StatefulPipe: Send {
    fn count_tokens(&self, text: &str) -> Option<u32>;
    fn generate(&self, prompt: &str, cfg: &GenConfig) -> Result<GenResult, OvError>;
    fn generate_polled(
        &self,
        prompt: &str,
        cfg: &GenConfig,
        tail_tokens: usize,
        poll: &mut (dyn FnMut(&str, usize) -> PollAction + Send),
    ) -> Result<GenResult, OvError>;
}

impl StatefulPipe for LlmPipeline {
    fn count_tokens(&self, text: &str) -> Option<u32> {
        LlmPipeline::count_tokens(self, text)
    }
    fn generate(&self, prompt: &str, cfg: &GenConfig) -> Result<GenResult, OvError> {
        LlmPipeline::generate(self, prompt, cfg)
    }
    fn generate_polled(
        &self,
        prompt: &str,
        cfg: &GenConfig,
        tail_tokens: usize,
        poll: &mut (dyn FnMut(&str, usize) -> PollAction + Send),
    ) -> Result<GenResult, OvError> {
        LlmPipeline::generate_polled(self, prompt, cfg, tail_tokens, poll)
    }
}

/// Calls [`InflightCancel::end`] when dropped, so every path out of a begun
/// task (success, error, a panic unwinding through `step`) frees the handle.
struct EndInflight(Arc<InflightCancel>);

impl Drop for EndInflight {
    fn drop(&mut self) {
        self.0.end();
    }
}

/// The final chunk for a cancelled task: empty, `Cancelled`, with
/// the prompt's token count when it is known, so the runner books the prompt.
/// No text and no `n_tokens`: no TTFT sample, 0 generated tokens.
fn cancelled_chunk(task_id: &TaskId, prompt_tokens: Option<u32>) -> Chunk {
    let mut chunk =
        Chunk::final_marker(task_id.clone(), "").with_finish_reason(FinishReason::Cancelled);
    chunk.prompt_tokens = prompt_tokens;
    chunk
}

pub struct OvGenaiEngine {
    /// See [`Engine::prompt_counter`].
    counter: Option<PromptCounter>,
    pipe: Box<dyn StatefulPipe>,
    speculative_k: u32,
    prompt_lookup_ngram: u32,
    prompt_pretemplated: bool,
    prompt_token_limit: u32,
    pending: Vec<GenerationTask>,
    max_tokens_default: u32,
    /// The server's known context window: one `generate()` call makes the
    /// whole answer, so its limit is cut to what the prompt leaves of it.
    context_window: Option<u32>,
    /// The runner signals a cancel here while `step()` holds the engine
    /// lock; the poll closure reads it once per streamer write.
    inflight: Arc<InflightCancel>,
    /// End a running generation at a `stop` match.
    engine_stop_check: bool,
    /// Set once the first poll of the engine's life has told which thread
    /// runs ov-genai's streamer (logged once, for the hardware check).
    streamer_thread_logged: bool,
}

impl Engine for OvGenaiEngine {
    fn prompt_counter(&self) -> Option<PromptCounter> {
        self.counter.clone()
    }

    fn warmup(&mut self) {
        let cfg = self.gen_config(
            /*max_tokens*/ 4,
            /*temperature*/ 0.0,
            /*enable_thinking*/ false,
            &SamplingParams::default(),
        );
        match self.pipe.generate("Hi", &cfg) {
            Ok(_) => info!(
                spec_k = self.speculative_k,
                prompt_lookup = self.prompt_lookup_ngram,
                "ov-genai warmup ok"
            ),
            Err(err) => warn!(error = %err, "ov-genai warmup failed"),
        }
    }

    fn submit(&mut self, task: GenerationTask) -> EngineResult<()> {
        // No forced-prefix path in the ov-genai pipelines: accepting a resumed task
        // would regenerate from scratch and report success on a corrupt "resume".
        // The enterprise shard backend declines these pre-submit (its
        // shard_is_ov_genai guard); this is the engine-side backstop for any
        // caller that misses that guard.
        if task.resume_ids().is_some() {
            return Err(EngineError::Backend(
                "resume_unsupported: ov-genai has no forced-prefix path".to_string(),
            ));
        }
        if self.pending.iter().any(|t| t.task_id == task.task_id) {
            return Ok(());
        }
        if self.pending.len() >= crate::dist_spec::MAX_PENDING_TASKS {
            tracing::warn!(
                queued = self.pending.len(),
                cap = crate::dist_spec::MAX_PENDING_TASKS,
                "ov-genai: pending queue at cap; rejecting task"
            );
            return Err(EngineError::QueueFull {
                queued: self.pending.len(),
                cap: crate::dist_spec::MAX_PENDING_TASKS,
            });
        }
        if self.prompt_token_limit > 0 {
            let n = self.pipe.count_tokens(&task.prompt);
            refuse_over_limit(&task.task_id, n, self.prompt_token_limit)?;
        }
        self.pending.push(task);
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        // A running generation holds the engine mutex for its whole step(), so
        // this (&mut self) only runs between tasks and drops a queued one. A
        // running one is ended through `inflight` instead, which the runner
        // signals without the lock. The runner signalled it for this id too;
        // the task will now never begin, so drop that early entry.
        self.pending.retain(|t| &t.task_id != task_id);
        self.inflight.forget(task_id);
    }

    fn inflight_cancel(&self) -> Option<Arc<InflightCancel>> {
        Some(self.inflight.clone())
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        let task = self.pending.remove(0);
        let _end = EndInflight(self.inflight.clone());
        if self.inflight.begin(&task.task_id) {
            info!(
                task = %task.task_id,
                tokens = 0u64,
                tokens_at_signal = 0u64,
                elapsed_s = 0.0,
                "task cancelled"
            );
            let chunk = cancelled_chunk(&task.task_id, None);
            return Ok(vec![(task.task_id, chunk)]);
        }
        let max_new = if task.max_tokens > 0 {
            task.max_tokens
        } else {
            self.max_tokens_default
        };
        let prompt_tokens = self.pipe.count_tokens(&task.prompt);
        // The pipeline does not stop at the window itself; capped here,
        // `stateful_finish` below reports `length` there.
        let max_new = stateful_max_new(max_new, prompt_tokens, self.context_window);
        let cfg = self.gen_config(
            max_new,
            task.temperature,
            task.enable_thinking,
            &task.sampling,
        );

        let started = Instant::now();
        // Always the polled generate, so a cancel always works (the A/B in the
        // hardware check prices the per-token callback).
        let inflight = self.inflight.clone();
        let stop = if self.engine_stop_check {
            OneShotStop::new(&task.sampling.stop)
        } else {
            OneShotStop::new(&[])
        };
        // The shim decodes the last `tail_tokens` generated ids per write and
        // the check runs on that suffix decode: it is a substring of
        // the returned text (OneShotStop's input contract), unlike streamer
        // pieces. The +16 covers a run of 0-byte (special) tokens. A draft
        // model or prompt-lookup writes a whole speculative round at once
        // (up to `num_assistant_tokens` + 1 ids), so the window grows by that
        // round too, as sparse-moe's `extra_slack` does. 0 = no decode at all
        // when nothing is checked.
        let round_slack = if cfg.num_assistant_tokens > 0 {
            cfg.num_assistant_tokens as usize + 1
        } else {
            0
        };
        let tail_tokens = if stop.is_active() {
            stop.max_stop_bytes() + 16 + round_slack
        } else {
            0
        };
        // Arm the check only on text the visible answer keeps: an
        // engine stop inside a stripped prompt echo or leading whitespace
        // would give a different answer than a run with the check off.
        let mut arm = VisibleArm::new(&task.prompt, tail_tokens);
        let mut polled_tokens: u64 = 0;
        // The count when the poll first saw the cancel (this poll's tokens
        // included): `tokens - tokens_at_signal` is what ran past the signal.
        let mut tokens_at_signal: Option<u64> = None;
        let mut stopped_on_match = false;
        // Which thread ov-genai calls the streamer on, probed on the first
        // poll of the engine's life only: inline (the stateful backend) or its
        // own worker thread (the paged-attention / CB adapter, speculative
        // pipelines). Logged after generate, on this thread.
        let step_thread = std::thread::current().id();
        let mut probe_thread = !self.streamer_thread_logged;
        let mut threaded_streamer: Option<bool> = None;
        let generated = {
            // The answer the closure has given once it ended the generation:
            // the shim polls once more at the end (n_tokens 0), and that call
            // must not decide again.
            let mut ended: Option<PollAction> = None;
            let mut poll = |tail: &str, n_tokens: usize| -> PollAction {
                if probe_thread {
                    probe_thread = false;
                    threaded_streamer = Some(std::thread::current().id() != step_thread);
                }
                polled_tokens += n_tokens as u64;
                if let Some(action) = ended {
                    return action;
                }
                if inflight.cancelled() {
                    tokens_at_signal = Some(polled_tokens);
                    ended = Some(PollAction::Cancel);
                    return PollAction::Cancel;
                }
                if tail_tokens > 0
                    && n_tokens > 0
                    && arm.armed(polled_tokens as usize, tail)
                    && stop.matches_tail(tail)
                {
                    stopped_on_match = true;
                    ended = Some(PollAction::Stop);
                    return PollAction::Stop;
                }
                PollAction::Running
            };
            self.pipe
                .generate_polled(&task.prompt, &cfg, tail_tokens, &mut poll)
        };
        if let Some(threaded_streamer) = threaded_streamer {
            self.streamer_thread_logged = true;
            info!(threaded_streamer, "ov-genai streamer thread");
        }
        if self.inflight.cancelled() {
            // Also when generate failed after the CANCEL: the task ends as
            // cancelled, never as an error or a partial success.
            // No poll saw the signal (it came after the last one): nothing ran
            // past it.
            // The shim does not poll again after a CANCEL, so the polls miss
            // the tokens that ran past it (a threaded wrapper drains its
            // queue). The generate's own count has them; it can be 0 when
            // the perf metrics failed, so never take less than the polls saw.
            let tokens = match &generated {
                Ok(r) => polled_tokens.max(u64::from(r.generated_tokens)),
                Err(err) => {
                    // Not dropped: a poll panic or a device error is a real
                    // failure, even when the task is booked as cancelled.
                    warn!(task = %task.task_id, error = %err, "generate failed after a cancel");
                    polled_tokens
                }
            };
            info!(
                task = %task.task_id,
                tokens,
                tokens_at_signal = tokens_at_signal.unwrap_or(tokens),
                elapsed_s = started.elapsed().as_secs_f64(),
                "task cancelled"
            );
            let chunk = cancelled_chunk(&task.task_id, prompt_tokens);
            return Ok(vec![(task.task_id, chunk)]);
        }
        let result = match generated {
            Ok(r) => r,
            Err(err) => {
                // A panic in the poll closure lands here too
                // (`err.is_poll_panic()`): it cancelled the generation, and
                // its partial text must not read as a success.
                warn!(task = %task.task_id, error = %err, "generate failed");
                // Chunk::error, not an empty final_marker: the latter reads as
                // a SUCCESSFUL empty completion, so the client got a 200 with
                // no content and cascadia_tasks_failed_total never moved —
                // the failure was booked as finish_reason="stop" with zero
                // tokens. Same class as the poisoned-head bug guarded in
                // qwen36.rs. This is the default engine, so it was the common
                // failure that the failure metric could not see.
                let final_chunk = Chunk::error(task.task_id.clone(), err.to_string());
                return Ok(vec![(task.task_id, final_chunk)]);
            }
        };
        let elapsed = started.elapsed().as_secs_f64();

        let raw = result.text;
        let text = match raw.strip_prefix(&task.prompt) {
            Some(stripped) => stripped.trim_start().to_string(),
            None => raw,
        };
        // The check armed only on text this visible answer keeps,
        // so it holds the stop. If it doesn't, the stop-text invariant (a window
        // decode is a substring of the final decode) broke. That can rarely
        // happen when a detokenizer cleanup rule (`clean_up_tokenization_spaces`)
        // rewrites text based on later tokens. Keep the text and warn: the
        // hardware check fails on that line.
        if stopped_on_match && !OneShotStop::new(&task.sampling.stop).push(&text) {
            warn!(
                task = %task.task_id,
                "engine stopped on a stop the returned text lacks (stop-text invariant)"
            );
        }
        // Prefer tokenizer-based count; fall back to perf_metrics value.
        let text_tokens = self.pipe.count_tokens(&text);
        let tokens = text_tokens.unwrap_or(result.generated_tokens);
        let tok_s = if elapsed > 0.0 {
            tokens as f64 / elapsed
        } else {
            0.0
        };
        if stopped_on_match {
            info!(
                task = %task.task_id,
                tokens,
                elapsed_s = elapsed,
                "task stopped at stop string"
            );
        } else {
            info!(
                task = %task.task_id,
                tokens,
                elapsed_s = elapsed,
                tok_s,
                "task done"
            );
        }

        // Carry the real token counts on the final chunk so the API's
        // `usage` block is populated (issue #55 — previously always 0 for
        // this engine because the whole response lands on one chunk with no
        // per-token count). `prompt_tokens` is the rendered-prompt token
        // count; it is exact when the API pre-templated the prompt
        // (`skip_chat_template`) and a slight undercount when ov-genai
        // applies its own template internally (the template wrapping isn't
        // counted). None when the tokenizer is unavailable.
        // A stop match ended it: `stop`, whatever the count. The text keeps
        // the match; the API's StopMatcher makes the cut.
        let finish = if stopped_on_match {
            FinishReason::Stop
        } else {
            stateful_finish(result.finish, max_new, result.generated_tokens, text_tokens)
        };
        let mut chunk = Chunk::final_marker(task.task_id.clone(), text)
            .with_n_tokens(tokens)
            .with_finish_reason(finish);
        if let Some(prompt_tokens) = prompt_tokens {
            chunk = chunk.with_prompt_tokens(prompt_tokens);
        }
        Ok(vec![(task.task_id, chunk)])
    }
}

/// Scheduler iterations the CB warmup will drive before giving up. The warmup
/// request asks for 4 tokens, so a healthy pipeline terminates in a handful.
const WARMUP_MAX_STEPS: usize = 64;

/// Consecutive scheduler iterations in which NO in-flight request produced a
/// token before the engine declares the batch stalled.
///
/// The liveness chunk emitted on such an iteration (see [`OvGenaiCbEngine`])
/// deliberately hides them from the runner's no-progress guard, so this is the
/// engine's own replacement for it — without a bound, a genuinely wedged
/// pipeline that keeps returning success would stream empty chunks until every
/// request hit max_tokens.
///
/// The counter only advances while the WHOLE batch is quiet (any request
/// producing a token resets it), so the largest legitimate run is one request's
/// chunked prefill: ceil(prompt_tokens / max_num_batched_tokens). At the
/// ov-genai default 256-token window this covers a ~512K-token prompt, which is
/// far beyond any supported context, while still terminating.
const MAX_IDLE_STEPS: u32 = 2048;

/// Consecutive failed pipeline rebuilds after which the CB engine gives up and
/// refuses new work at `submit()` until the worker restarts. Counts rebuilds,
/// not failed steps: a step can fail because of what one request sent, and a
/// successful rebuild recovers from that, so counting steps would let a few
/// bad requests in a row disable the worker. A rebuild that keeps failing means
/// the device or its memory is gone.
const MAX_REBUILD_FAILURES: u32 = 3;

/// The slice of [`CbPipeline`] the continuous-batching engine actually uses.
///
/// Exists so the engine's state machine is testable without OpenVINO. The real
/// implementation is the FFI type; tests drive a scripted mock. Without it the
/// engine is untestable in a stub build — `CbPipeline::new` returns
/// `Error::Stub`, and every method on a stub pipeline errors, so `step()` can
/// only ever reach its failure branch.
trait CbPipe: Send {
    fn add_request(
        &self,
        request_id: u64,
        prompt: &str,
        cfg: &GenConfig,
    ) -> Result<Box<dyn CbReq>, OvError>;
    fn step(&self) -> Result<(), OvError>;
    /// The tokens `add_request` hands the scheduler for `text`: with
    /// `apply_chat_template`, the rendered template's.
    fn count_tokens(&self, text: &str, apply_chat_template: bool) -> Option<u32>;
}

/// Builds a fresh CB pipeline from the model path, device, scheduler and plugin
/// config the engine was loaded with. The engine calls it after a failed scheduler
/// iteration: GenAI 2026.5 has no reset on `ContinuousBatchingPipeline`, and a
/// pipeline that failed one iteration keeps failing every later request.
type CbPipeFactory = Box<dyn FnMut() -> Result<Box<dyn CbPipe>, OvError> + Send>;

/// The CB engine's pipeline: ready to serve, or gone (a rebuild failed, or is under
/// way) with the reason new work is refused.
enum CbPipeSlot {
    Ready(Box<dyn CbPipe>),
    Unusable(String),
}

/// One enrolled request, as the engine sees it.
trait CbReq: Send {
    fn read(&mut self) -> Result<CbRead, OvError>;
    fn cancel(&self) -> Result<(), OvError>;
}

impl CbPipe for CbPipeline {
    fn add_request(
        &self,
        request_id: u64,
        prompt: &str,
        cfg: &GenConfig,
    ) -> Result<Box<dyn CbReq>, OvError> {
        Ok(Box::new(CbPipeline::add_request(
            self, request_id, prompt, cfg,
        )?))
    }
    fn step(&self) -> Result<(), OvError> {
        CbPipeline::step(self)
    }
    fn count_tokens(&self, text: &str, apply_chat_template: bool) -> Option<u32> {
        CbPipeline::count_request_tokens(self, text, apply_chat_template)
    }
}

impl CbReq for CbHandle {
    fn read(&mut self) -> Result<CbRead, OvError> {
        CbHandle::read(self)
    }
    fn cancel(&self) -> Result<(), OvError> {
        CbHandle::cancel(self)
    }
}

/// Per-request generation state on the continuous-batching engine.
struct ActiveCbTask {
    task_id: TaskId,
    handle: Box<dyn CbReq>,
    total_tokens: u32,
    max_tokens: u32,
    prompt_tokens: Option<u32>,
    /// `prompt_tokens` has ridden a chunk already (the first one).
    prompt_reported: bool,
    started: Instant,
}

/// Continuous-batching ov-genai engine (#20). Unlike [`OvGenaiEngine`]'s
/// monolithic step (one whole generation per call), every `step()` advances
/// the batch by one scheduler iteration and emits one text delta per request
/// that progressed — the runner's per-task chunk buffers route each delta to
/// its owner. Which enrolled requests actually run in a given iteration is the
/// scheduler's choice, bounded by `max_num_seqs` / `max_num_batched_tokens`
/// and KV-cache pressure; a request may sit out a step entirely. `submit()`
/// enrolls into the running batch immediately, so a request arriving
/// mid-generation joins the next iteration instead of waiting for the batch
/// to drain.
///
/// A step that progresses the batch without producing any token — every
/// iteration of a chunked prefill does this — still emits a zero-token chunk.
/// An empty Vec from `step()` means "nothing in flight", and the runner's
/// no-progress guard relies on that distinction.
pub struct OvGenaiCbEngine {
    /// See [`Engine::prompt_counter`].
    counter: Option<PromptCounter>,
    active: Vec<ActiveCbTask>,
    pipe: CbPipeSlot,
    /// Replaces `pipe` after a failed scheduler iteration.
    rebuild: CbPipeFactory,
    prompt_pretemplated: bool,
    prompt_token_limit: u32,
    /// `max_num_batched_tokens` when split-fuse is off (a longer prompt fails
    /// the scheduler iteration), else 0.
    batch_token_cap: u32,
    next_request_id: u64,
    max_tokens_default: u32,
    /// Consecutive iterations in which the whole batch produced nothing.
    idle_steps: u32,
    /// Consecutive `pipe.step()` failures, for the logs; each one rebuilds the
    /// pipeline.
    step_failures: u32,
    /// Consecutive failed rebuilds. At MAX_REBUILD_FAILURES the engine stops
    /// retrying and `submit()` refuses work until the worker restarts.
    rebuild_failures: u32,
}

impl OvGenaiCbEngine {
    /// Swaps the failed pipeline for a fresh one. The old one is dropped first so
    /// two KV caches never coexist; every handle on it is already gone (the
    /// failed step drained `active`). A failed rebuild leaves the slot unusable;
    /// `submit()` retries it until MAX_REBUILD_FAILURES in a row.
    ///
    /// Rebuilds are bounded by the request rate: one runs only after a step
    /// fails (a step runs only with a request in flight) or when a request
    /// arrives at an unusable slot, so a client sending bad requests costs a
    /// rebuild per request, never a loop.
    fn rebuild_pipe(&mut self) {
        self.pipe = CbPipeSlot::Unusable("cb pipeline rebuild did not finish".into());
        let started = Instant::now();
        match (self.rebuild)() {
            Ok(pipe) => {
                warn!(
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    consecutive_step_failures = self.step_failures,
                    "cb pipeline rebuilt after a failed scheduler iteration"
                );
                self.rebuild_failures = 0;
                self.pipe = CbPipeSlot::Ready(pipe);
            }
            Err(err) => {
                self.rebuild_failures += 1;
                warn!(
                    error = %err,
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    consecutive = self.rebuild_failures,
                    "cb pipeline rebuild failed"
                );
                self.pipe = CbPipeSlot::Unusable(format!(
                    "rebuild after a failed scheduler iteration failed: {err}"
                ));
            }
        }
    }
}

impl Engine for OvGenaiCbEngine {
    fn prompt_counter(&self) -> Option<PromptCounter> {
        self.counter.clone()
    }

    fn warmup(&mut self) {
        let cfg = build_gen_config(
            0,
            0,
            self.prompt_pretemplated,
            /*max_tokens*/ 4,
            /*temperature*/ 0.0,
            /*enable_thinking*/ false,
            &SamplingParams::default(),
        );
        let CbPipeSlot::Ready(pipe) = &self.pipe else {
            warn!("ov-genai cb warmup skipped: pipeline unusable");
            return;
        };
        // u64::MAX cannot collide with the sequential request-id counter.
        match pipe.add_request(u64::MAX, "Hi", &cfg) {
            Ok(mut handle) => {
                // Only a terminal status means the pipeline actually served a
                // request. Reporting "ok" after a failed step told operators
                // the worker was healthy when it was not, and dropped the
                // native OV message that says why.
                let mut reached_terminal = false;
                for _ in 0..WARMUP_MAX_STEPS {
                    if let Err(err) = pipe.step() {
                        warn!(error = %err, "cb warmup step failed");
                        break;
                    }
                    match handle.read() {
                        Ok(r) if r.status != CbStatus::Running => {
                            reached_terminal = true;
                            break;
                        }
                        Ok(_) => {}
                        Err(err) => {
                            warn!(error = %err, "cb warmup read failed");
                            break;
                        }
                    }
                }
                if reached_terminal {
                    info!("ov-genai continuous-batching warmup ok");
                } else {
                    warn!(
                        max_steps = WARMUP_MAX_STEPS,
                        "cb warmup never reached a terminal status; pipeline may be unhealthy"
                    );
                }
            }
            Err(err) => warn!(error = %err, "ov-genai cb warmup failed"),
        }
    }

    fn submit(&mut self, task: GenerationTask) -> EngineResult<()> {
        // No forced-prefix path in the ov-genai pipelines: accepting a resumed task
        // would regenerate from scratch and report success on a corrupt "resume".
        // The enterprise shard backend declines these pre-submit (its
        // shard_is_ov_genai guard); this is the engine-side backstop for any
        // caller that misses that guard.
        if task.resume_ids().is_some() {
            return Err(EngineError::Backend(
                "resume_unsupported: ov-genai has no forced-prefix path".to_string(),
            ));
        }
        if self.active.iter().any(|t| t.task_id == task.task_id) {
            return Ok(());
        }
        // A failed rebuild left no pipeline: retry it for this request, until
        // MAX_REBUILD_FAILURES in a row say the device is gone. Then refuse up
        // front rather than pay a rebuild per request forever.
        if matches!(self.pipe, CbPipeSlot::Unusable(_))
            && self.rebuild_failures < MAX_REBUILD_FAILURES
        {
            self.rebuild_pipe();
        }
        let pipe = match &self.pipe {
            CbPipeSlot::Ready(pipe) => pipe,
            CbPipeSlot::Unusable(reason) => {
                let next = if self.rebuild_failures >= MAX_REBUILD_FAILURES {
                    "restart the worker"
                } else {
                    "retrying on the next request"
                };
                return Err(EngineError::Backend(format!(
                    "cb pipeline unusable: {reason}; {next}"
                )));
            }
        };
        if self.active.len() >= crate::dist_spec::MAX_PENDING_TASKS {
            tracing::warn!(
                queued = self.active.len(),
                cap = crate::dist_spec::MAX_PENDING_TASKS,
                "ov-genai cb: pending queue at cap; rejecting task"
            );
            return Err(EngineError::QueueFull {
                queued: self.active.len(),
                cap: crate::dist_spec::MAX_PENDING_TASKS,
            });
        }
        // Count what add_request will hand the scheduler: the shim renders the
        // chat template itself unless the API already did, and the batch cap
        // applies to the rendered length.
        let prompt_tokens = pipe.count_tokens(&task.prompt, !self.prompt_pretemplated);
        // No count means the tokenizer failed (the real pipeline always has
        // one), and add_request encodes with the same tokenizer. Without a count
        // the batch cap cannot be checked, and a prompt over it would fail the
        // iteration and cost a rebuild, so refuse.
        if prompt_tokens.is_none() && self.batch_token_cap > 0 {
            return Err(EngineError::Backend(format!(
                "cb: could not count the prompt's tokens, and with --cb-dynamic-split-fuse \
                 false a prompt over --cb-max-batched-tokens ({}) fails the batch",
                self.batch_token_cap
            )));
        }
        refuse_over_limit(&task.task_id, prompt_tokens, self.prompt_token_limit)?;
        let max_tokens = if task.max_tokens > 0 {
            task.max_tokens
        } else {
            self.max_tokens_default
        };
        let cfg = build_gen_config(
            0,
            0,
            self.prompt_pretemplated,
            max_tokens,
            task.temperature,
            task.enable_thinking,
            &task.sampling,
        );
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        let handle = pipe
            .add_request(request_id, &task.prompt, &cfg)
            .map_err(map_ov_err)?;
        self.active.push(ActiveCbTask {
            prompt_tokens,
            prompt_reported: false,
            task_id: task.task_id,
            handle,
            total_tokens: 0,
            max_tokens,
            started: Instant::now(),
        });
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        // Per-request abort — the CB scheduler frees the request's KV blocks
        // on the next iteration; every other in-flight request is untouched.
        // (The stateful engine drops queued tasks here and ends its running
        // one through the in-flight handle; see OvGenaiEngine::cancel.)
        if let Some(idx) = self.active.iter().position(|t| &t.task_id == task_id) {
            let t = self.active.swap_remove(idx);
            if let Err(err) = t.handle.cancel() {
                warn!(task = %task_id, error = %err, "cb cancel failed");
            }
        }
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.active.is_empty() {
            return Ok(Vec::new());
        }
        let stepped = match &self.pipe {
            CbPipeSlot::Ready(pipe) => pipe.step(),
            // Unreachable while submit refuses work on an unusable slot; fail
            // anything in flight rather than step a dropped pipeline.
            CbPipeSlot::Unusable(reason) => Err(OvError::Native(reason.clone())),
        };
        if let Err(err) = stepped {
            // A failed scheduler iteration poisons every in-flight request:
            // fail them all explicitly rather than spinning on a broken batch.
            // Each drained task still gets its own error chunk — that per-task
            // routing is why this returns Ok rather than an engine-level Err.
            // On GenAI 2026.5 it also poisons the pipeline itself (every later
            // request fails with the same error), so rebuild it once the
            // in-flight handles are gone (see rebuild_pipe for the bound).
            self.step_failures += 1;
            warn!(
                error = %err,
                in_flight = self.active.len(),
                consecutive = self.step_failures,
                "cb step failed"
            );
            let failed = self
                .active
                .drain(..)
                .map(|t| {
                    let chunk = Chunk::error(t.task_id.clone(), format!("cb step failed: {err}"));
                    (t.task_id, chunk)
                })
                .collect();
            if matches!(self.pipe, CbPipeSlot::Ready(_)) {
                self.rebuild_pipe();
            }
            return Ok(failed);
        }
        self.step_failures = 0;

        let mut out = Vec::new();
        let mut idx = 0;
        while idx < self.active.len() {
            let read = match self.active[idx].handle.read() {
                Ok(r) => r,
                Err(err) => {
                    let t = self.active.swap_remove(idx);
                    warn!(task = %t.task_id, error = %err, "cb read failed");
                    let chunk = Chunk::error(t.task_id.clone(), format!("cb read failed: {err}"));
                    out.push((t.task_id, chunk));
                    continue;
                }
            };
            if read.resynced {
                warn!(
                    task = %self.active[idx].task_id,
                    "cb detokenizer re-decode stopped extending the emitted text; \
                     re-anchored (a short run of output may be missing)"
                );
            }
            self.active[idx].total_tokens += read.new_tokens;
            match read.status {
                CbStatus::Running => {
                    // Every chunk carries ITS OWN token increment in n_tokens
                    // — the API sums per-chunk counts, so a cumulative total
                    // here double-counts (measured 2N-1 on-HW). Emit even
                    // when the text delta is empty (UTF-8 hold-back) so those
                    // tokens are still counted.
                    if !read.text_delta.is_empty() || read.new_tokens > 0 {
                        let t = &mut self.active[idx];
                        let mut chunk = Chunk::token(t.task_id.clone(), 0, read.text_delta)
                            .with_n_tokens(read.new_tokens);
                        // The first emitted chunk carries the prompt count
                        // too, so a consumer that stops early has it.
                        if let Some(n) = t.prompt_tokens {
                            chunk = chunk.with_first_prompt_tokens(&mut t.prompt_reported, n);
                        }
                        out.push((t.task_id.clone(), chunk));
                    }
                    idx += 1;
                }
                CbStatus::Ignored => {
                    // OpenVINO ran out of KV cache and abandoned the request.
                    // Name the knobs that fix it either way.
                    let t = self.active.swap_remove(idx);
                    let outcome = if t.total_tokens > 0 {
                        "length"
                    } else {
                        "error"
                    };
                    cascadia_metrics::KV_CACHE_EXHAUSTED_TOTAL
                        .with_label_values(&[outcome])
                        .inc();
                    if t.total_tokens > 0 {
                        warn!(
                            task = %t.task_id,
                            tokens = t.total_tokens,
                            in_flight = self.active.len(),
                            "cb scheduler ran out of KV cache: request ended with \
                             finish_reason length after {} tokens. Raise --cb-cache-size \
                             or lower --cb-max-num-seqs.",
                            t.total_tokens
                        );
                    } else {
                        warn!(
                            task = %t.task_id,
                            in_flight = self.active.len(),
                            "cb scheduler dropped a request before it produced output: KV \
                             cache exhausted. Raise --cb-cache-size or lower --cb-max-num-seqs."
                        );
                    }
                    if t.total_tokens > 0 {
                        // It already produced output: keep it and end like an
                        // answer that hit its limit (`length`), counted as the
                        // Finished branch counts, rather than losing the text
                        // to an error.
                        let mut chunk = Chunk::final_marker(t.task_id.clone(), read.text_delta)
                            .with_n_tokens(read.new_tokens)
                            .with_finish_reason(FinishReason::Length);
                        if let Some(prompt_tokens) = t.prompt_tokens {
                            chunk = chunk.with_prompt_tokens(prompt_tokens);
                        }
                        out.push((t.task_id, chunk));
                        continue;
                    }
                    // Nothing produced: finalising it like a normal completion
                    // would hand the client HTTP 200 with an empty body, so
                    // fail it loudly.
                    let chunk = Chunk::error(
                        t.task_id.clone(),
                        "continuous-batching scheduler dropped this request before it \
                         produced output: KV cache exhausted. Raise --cb-cache-size or \
                         lower --cb-max-num-seqs."
                            .to_string(),
                    );
                    out.push((t.task_id, chunk));
                }
                CbStatus::Finished | CbStatus::Cancelled => {
                    let t = self.active.swap_remove(idx);
                    let elapsed = t.started.elapsed().as_secs_f64();
                    let tok_s = if elapsed > 0.0 {
                        t.total_tokens as f64 / elapsed
                    } else {
                        0.0
                    };
                    info!(
                        task = %t.task_id,
                        tokens = t.total_tokens,
                        elapsed_s = elapsed,
                        tok_s,
                        in_flight = self.active.len(),
                        "cb task done"
                    );
                    // Prefer OpenVINO's own reason. It reports NONE when the
                    // terminal read carried no new output, so keep the
                    // token-count inference as the fallback — it is what the
                    // monolithic path uses and is right for the common case.
                    let finish = match (read.status, read.finish) {
                        (CbStatus::Cancelled, _) => FinishReason::Cancelled,
                        (_, CbFinish::Stop) => FinishReason::Stop,
                        (_, CbFinish::Length) => FinishReason::Length,
                        (_, CbFinish::Unknown) if t.total_tokens >= t.max_tokens => {
                            FinishReason::Length
                        }
                        (_, CbFinish::Unknown) => FinishReason::Stop,
                    };
                    // n_tokens is this chunk's increment, not the cumulative
                    // total — interim chunks already carried theirs.
                    let mut chunk = Chunk::final_marker(t.task_id.clone(), read.text_delta)
                        .with_n_tokens(read.new_tokens)
                        .with_finish_reason(finish);
                    if let Some(prompt_tokens) = t.prompt_tokens {
                        chunk = chunk.with_prompt_tokens(prompt_tokens);
                    }
                    out.push((t.task_id, chunk));
                }
            }
        }
        // Liveness. Every other engine returns an empty Vec only when nothing
        // is in flight, so the runner reads three consecutive empty steps as a
        // wedged engine and fails the stream (MAX_CONSECUTIVE_EMPTY_STEPS,
        // cascadia-runner). A CB prefill legitimately spans
        // ceil(prompt_tokens / max_num_batched_tokens) iterations that produce
        // no token for ANY request, so without this a prompt longer than ~3x
        // the batch window is killed mid-prefill before its first token
        // (reproduced on-HW: 1211 tokens at the default 256-token window).
        // One chunk is enough — any non-empty step resets the counter for
        // every stream. n_tokens MUST be Some(0): the SSE path does
        // `n_tokens.unwrap_or(1)` and would otherwise inflate reported usage.
        //
        // Hiding these iterations from the runner's guard means the engine owes
        // it a replacement, or a truly wedged pipeline would heartbeat until
        // every request hit max_tokens: MAX_IDLE_STEPS bounds the quiet run and
        // fails the batch loudly past it.
        if out.is_empty() && !self.active.is_empty() {
            self.idle_steps += 1;
            if self.idle_steps > MAX_IDLE_STEPS {
                warn!(
                    idle_steps = self.idle_steps,
                    in_flight = self.active.len(),
                    "cb pipeline produced no tokens for {MAX_IDLE_STEPS} consecutive \
                     iterations; failing in-flight requests"
                );
                self.idle_steps = 0;
                return Ok(self
                    .active
                    .drain(..)
                    .map(|t| {
                        let chunk = Chunk::error(
                            t.task_id.clone(),
                            format!(
                                "cb pipeline stalled: no tokens produced for \
                                 {MAX_IDLE_STEPS} scheduler iterations"
                            ),
                        );
                        (t.task_id, chunk)
                    })
                    .collect());
            }
            let t = &self.active[0];
            out.push((
                t.task_id.clone(),
                Chunk::token(t.task_id.clone(), 0, String::new()).with_n_tokens(0),
            ));
        } else {
            self.idle_steps = 0;
        }
        Ok(out)
    }
}

/// Shared `GenConfig` assembly for both ov-genai engines (the CB engine
/// passes 0 for the speculative knobs — the CB scheduler owns batching).
fn build_gen_config(
    speculative_k: u32,
    prompt_lookup_ngram: u32,
    prompt_pretemplated: bool,
    max_tokens: u32,
    temperature: f32,
    _enable_thinking: bool,
    sampling: &SamplingParams,
) -> GenConfig {
    let do_sample = temperature > 0.0;
    let mut cfg = GenConfig {
        max_new_tokens: max_tokens,
        do_sample,
        temperature: if do_sample { temperature } else { 0.0 },
        num_assistant_tokens: 0,
        max_ngram_size: 0,
        // When the API rendered the chat template (both thinking-ON and
        // thinking-OFF, preserving system prompt, multi-turn history, and
        // tools), tell ov-genai to skip its own single-turn template apply.
        skip_chat_template: prompt_pretemplated,
        // OpenAI sampling knobs (#14). top_p/top_k take effect in the
        // sampling regime (do_sample, i.e. temperature > 0); penalties and
        // seed are forwarded regardless.
        //
        // `seed` maps to GenerationConfig.rng_seed. What that buys you differs
        // per pipeline, so the caveat lives on the monolithic engine's
        // gen_config (the pipeline it applies to) rather than here — this
        // function also builds configs for the continuous-batching path.
        top_p: if sampling.top_p > 0.0 {
            sampling.top_p.min(1.0)
        } else {
            1.0
        },
        top_k: sampling.top_k,
        frequency_penalty: sampling.frequency_penalty,
        presence_penalty: sampling.presence_penalty,
        seed: sampling.seed,
    };
    if speculative_k > 0 {
        cfg.num_assistant_tokens = speculative_k;
    }
    if prompt_lookup_ngram > 0 {
        cfg.num_assistant_tokens = speculative_k.max(5);
        cfg.max_ngram_size = prompt_lookup_ngram;
    }
    cfg
}

impl OvGenaiEngine {
    /// SEED CAVEAT (validated on-HW, OpenVINO GenAI 2026.1; not re-checked on
    /// the current 2026.2 floor): `seed` is forwarded to
    /// `GenerationConfig.rng_seed`, but it does NOT make ov-genai reproducible
    /// across requests on this reused `LLMPipeline`. OV-GenAI's
    /// `StatefulLLMPipeline` only re-seeds when the seed VALUE CHANGES between
    /// consecutive `generate()` calls (`if (m_sampler.get_seed() !=
    /// config.rng_seed) set_seed(...)`) and never calls `clear_request_info`,
    /// so two identical seeds in a row reuse the advanced RNG and diverge.
    /// Different seeds DO change the output, and the Rust-sampler engines
    /// (ov-runtime/sparse-moe) honor seed fully — they re-seed per request.
    ///
    /// This is a property of `StatefulLLMPipeline`, so it does not describe
    /// [`OvGenaiCbEngine`]: `ContinuousBatchingPipeline` builds a fresh request
    /// context per request. Whether that yields per-request reproducibility in
    /// practice is untested here.
    fn gen_config(
        &self,
        max_tokens: u32,
        temperature: f32,
        enable_thinking: bool,
        sampling: &SamplingParams,
    ) -> GenConfig {
        build_gen_config(
            self.speculative_k,
            self.prompt_lookup_ngram,
            self.prompt_pretemplated,
            max_tokens,
            temperature,
            enable_thinking,
            sampling,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};

    #[test]
    fn stateful_answers_end_where_prompt_plus_answer_fill_the_window() {
        // (max_new, prompt, window) -> limit
        for (max_new, prompt, window, want) in [
            // An unset limit is the whole window: cut to what the prompt left.
            (4096, Some(1000), Some(4096), 3096),
            // A smaller explicit limit stays.
            (256, Some(1000), Some(4096), 256),
            (3096, Some(1000), Some(4096), 3096),
            // Unknown prompt count or window: unchanged.
            (4096, None, Some(4096), 4096),
            (4096, Some(1000), None, 4096),
            // A prompt that alone reaches the window: unchanged.
            (4096, Some(4096), Some(4096), 4096),
            (4096, Some(5000), Some(4096), 4096),
            // One token of room left.
            (4096, Some(4095), Some(4096), 1),
        ] {
            assert_eq!(
                stateful_max_new(max_new, prompt, window),
                want,
                "max_new {max_new}, prompt {prompt:?}, window {window:?}"
            );
        }
    }

    #[test]
    fn stateful_finish_follows_the_reported_reason() {
        use FinishReason::{Length, Stop};
        // (reported, max_new, generated, text_tokens) -> reason
        for (reported, max_new, generated, text, want) in [
            // An EOS that is the last permitted token.
            (CbFinish::Stop, 8, 8, Some(7), Stop),
            // Speculative decoding can count a rejected draft token twice.
            (CbFinish::Stop, 8, 8, Some(5), Stop),
            (CbFinish::Stop, 8, 9, None, Stop),
            // Cut on the static NPU pipeline: its first token is not counted,
            // and the text encodes short.
            (CbFinish::Length, 8, 7, Some(6), Length),
            (CbFinish::Length, 8, 0, None, Length),
        ] {
            assert_eq!(
                stateful_finish(reported, max_new, generated, text),
                want,
                "{reported:?}, max_new {max_new}, generated {generated}, text {text:?}"
            );
        }
    }

    #[test]
    fn stateful_finish_falls_back_to_the_counts() {
        use FinishReason::{Length, Stop};
        // (max_new, generated, text_tokens) -> reason
        for (max_new, generated, text, want) in [
            // Cut at the limit, but the text encodes to fewer tokens.
            (3096, 3096, Some(3090), Length),
            (3096, 3096, Some(3096), Length),
            (3096, 3096, None, Length),
            // A model stop, the EOS counted by the pipeline only.
            (3096, 12, Some(11), Stop),
            (3096, 3095, Some(3094), Stop),
            // A model stop whose text encodes to more tokens than were made.
            (3096, 3000, Some(3100), Stop),
            // The static NPU pipeline does not count its first token.
            (3096, 3095, Some(3096), Length),
            // No pipeline count: the text decides.
            (3096, 0, Some(3096), Length),
            (3096, 0, Some(11), Stop),
            (1, 0, Some(1), Length),
            (3096, 0, None, Stop),
        ] {
            assert_eq!(
                stateful_finish(CbFinish::Unknown, max_new, generated, text),
                want,
                "max_new {max_new}, generated {generated}, text {text:?}"
            );
        }
    }

    /// Records the token limit of each `generate()` call, and fills that limit.
    struct WindowStatefulPipe {
        limits: Arc<Mutex<Vec<u32>>>,
        finish: CbFinish,
    }

    impl StatefulPipe for WindowStatefulPipe {
        fn generate(&self, _prompt: &str, cfg: &GenConfig) -> Result<GenResult, OvError> {
            self.limits.lock().unwrap().push(cfg.max_new_tokens);
            Ok(GenResult {
                text: "answer".into(),
                generated_tokens: cfg.max_new_tokens,
                finish: self.finish,
            })
        }
        fn count_tokens(&self, text: &str) -> Option<u32> {
            Some(if text == "hello" { 1000 } else { 1 })
        }
        fn generate_polled(
            &self,
            prompt: &str,
            cfg: &GenConfig,
            _tail_tokens: usize,
            _poll: &mut (dyn FnMut(&str, usize) -> PollAction + Send),
        ) -> Result<GenResult, OvError> {
            self.generate(prompt, cfg)
        }
    }

    /// The window set on the builder reaches the pipeline as the token limit,
    /// and an answer cut there says `length`.
    #[test]
    fn stateful_step_caps_generate_at_the_builder_window() {
        for (window, want) in [(Some(4096), 3096), (None, 4096)] {
            let limits = Arc::new(Mutex::new(Vec::new()));
            let mut b = OvGenaiBuilder::new("no-model", "CPU").with_context_window(window);
            b.pipe = Some(Box::new(WindowStatefulPipe {
                limits: limits.clone(),
                finish: CbFinish::Unknown,
            }));
            let mut e = Box::new(b).build().unwrap();
            e.submit(task("t1", 4096)).unwrap();
            let out = e.step().unwrap();
            assert_eq!(*limits.lock().unwrap(), [want], "window {window:?}");
            assert_eq!(out[0].1.finish_reason, Some(FinishReason::Length));
            assert_eq!(out[0].1.prompt_tokens, Some(1000));
        }
    }

    /// The pipeline's own reason reaches the final chunk, also when the counts
    /// say `length`. The token count stays the text's.
    #[test]
    fn stateful_step_reports_the_pipeline_finish_reason() {
        for (finish, want) in [
            (CbFinish::Stop, FinishReason::Stop),
            (CbFinish::Length, FinishReason::Length),
            (CbFinish::Unknown, FinishReason::Length),
        ] {
            let mut b = OvGenaiBuilder::new("no-model", "CPU");
            b.pipe = Some(Box::new(WindowStatefulPipe {
                limits: Arc::default(),
                finish,
            }));
            let mut e = Box::new(b).build().unwrap();
            e.submit(task("t1", 8)).unwrap();
            let out = e.step().unwrap();
            assert_eq!(out[0].1.finish_reason, Some(want), "{finish:?}");
            assert_eq!(out[0].1.n_tokens, Some(1), "{finish:?}");
        }
    }

    // ---- CB engine state machine -------------------------------------------
    //
    // Driven through the CbPipe seam with a scripted mock, so the whole state
    // machine runs without OpenVINO. Before the seam none of this was reachable:
    // a stub CbPipeline errors on every call, so step() could only ever take its
    // failure branch.

    #[derive(Default)]
    struct MockState {
        /// Scripted reads per enrolled request, in enrollment order.
        reads: Vec<VecDeque<Result<CbRead, OvError>>>,
        /// Returned once a request's script runs out.
        default_read: Option<CbRead>,
        step_fails: bool,
        /// Steps that fail before `step_fails` applies again.
        fail_next_steps: u32,
        /// Rebuilds that fail before the factory succeeds again.
        rebuild_fails_left: u32,
        rebuilds: usize,
        /// MockPipes alive now, and the most ever alive at once.
        live_pipes: usize,
        max_live_pipes: usize,
        /// What `count_tokens` reports with the chat template applied; falls
        /// back to `prompt_tokens` when unset.
        templated_tokens: Option<u32>,
        /// Makes `count_tokens` report no count.
        count_none: bool,
        /// What `count_tokens` reports; 7 when unset.
        prompt_tokens: Option<u32>,
        steps: usize,
        added: Vec<u64>,
        cancelled: Vec<u64>,
    }

    struct MockPipe {
        st: Arc<Mutex<MockState>>,
    }
    struct MockReq {
        st: Arc<Mutex<MockState>>,
        idx: usize,
        id: u64,
    }

    impl CbPipe for MockPipe {
        fn add_request(
            &self,
            request_id: u64,
            _prompt: &str,
            _cfg: &GenConfig,
        ) -> Result<Box<dyn CbReq>, OvError> {
            let mut st = self.st.lock().unwrap();
            st.added.push(request_id);
            let idx = st.added.len() - 1;
            while st.reads.len() <= idx {
                st.reads.push(VecDeque::new());
            }
            Ok(Box::new(MockReq {
                st: self.st.clone(),
                idx,
                id: request_id,
            }))
        }
        fn step(&self) -> Result<(), OvError> {
            let mut st = self.st.lock().unwrap();
            st.steps += 1;
            if st.fail_next_steps > 0 {
                st.fail_next_steps -= 1;
                return Err(OvError::Native("mock step failure".into()));
            }
            if st.step_fails {
                Err(OvError::Native("mock step failure".into()))
            } else {
                Ok(())
            }
        }
        fn count_tokens(&self, _text: &str, apply_chat_template: bool) -> Option<u32> {
            let st = self.st.lock().unwrap();
            if st.count_none {
                return None;
            }
            let raw = st.prompt_tokens.unwrap_or(7);
            Some(if apply_chat_template {
                st.templated_tokens.unwrap_or(raw)
            } else {
                raw
            })
        }
    }

    impl MockPipe {
        fn new(st: &Arc<Mutex<MockState>>) -> Self {
            let mut g = st.lock().unwrap();
            g.live_pipes += 1;
            g.max_live_pipes = g.max_live_pipes.max(g.live_pipes);
            Self { st: st.clone() }
        }
    }

    impl Drop for MockPipe {
        fn drop(&mut self) {
            // Poison-tolerant: a panicking test drops the engine while
            // unwinding, and a second panic here would abort the whole run.
            let mut g = self.st.lock().unwrap_or_else(|e| e.into_inner());
            g.live_pipes -= 1;
        }
    }

    impl CbReq for MockReq {
        fn read(&mut self) -> Result<CbRead, OvError> {
            let mut st = self.st.lock().unwrap();
            if let Some(r) = st.reads.get_mut(self.idx).and_then(|q| q.pop_front()) {
                return r;
            }
            match &st.default_read {
                Some(r) => Ok(r.clone()),
                None => Err(OvError::Native("mock: script exhausted".into())),
            }
        }
        fn cancel(&self) -> Result<(), OvError> {
            self.st.lock().unwrap().cancelled.push(self.id);
            Ok(())
        }
    }

    fn read_of(status: CbStatus, tokens: u32, text: &str, finish: CbFinish) -> CbRead {
        CbRead {
            text_delta: text.to_string(),
            new_tokens: tokens,
            status,
            finish,
            resynced: false,
        }
    }

    /// A read that reports progress but no output — every iteration of a
    /// chunked prefill looks like this.
    fn idle_read() -> CbRead {
        read_of(CbStatus::Running, 0, "", CbFinish::Unknown)
    }

    fn mock_engine(st: &Arc<Mutex<MockState>>) -> OvGenaiCbEngine {
        OvGenaiCbEngine {
            counter: None,
            active: Vec::new(),
            pipe: CbPipeSlot::Ready(Box::new(MockPipe::new(st))),
            rebuild: {
                let st = st.clone();
                Box::new(move || {
                    let fails = {
                        let mut g = st.lock().unwrap();
                        g.rebuilds += 1;
                        let fails = g.rebuild_fails_left > 0;
                        g.rebuild_fails_left = g.rebuild_fails_left.saturating_sub(1);
                        fails
                    };
                    if fails {
                        return Err(OvError::Native("mock rebuild failure".into()));
                    }
                    Ok(Box::new(MockPipe::new(&st)) as Box<dyn CbPipe>)
                })
            },
            prompt_pretemplated: false,
            prompt_token_limit: 0,
            batch_token_cap: 0,
            next_request_id: 0,
            max_tokens_default: 256,
            idle_steps: 0,
            step_failures: 0,
            rebuild_failures: 0,
        }
    }

    fn task(id: &str, max_tokens: u32) -> GenerationTask {
        GenerationTask::new(id, "hello").with_max_tokens(max_tokens)
    }

    /// Option B: the CB engine has no forced-prefix path — a resumed submit
    /// must be declined with the `resume_unsupported:` sentinel in the error,
    /// BEFORE any request is admitted (silently accepting would regenerate
    /// from scratch and present it as a resume). Any rewording that drops the
    /// sentinel silently breaks the scheduler's re-route matching.
    #[test]
    fn cb_submit_declines_resumed_task_with_sentinel() {
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        let mut t = task("t1", 8);
        t.resume_token_ids = Some(vec![1, 2]);
        let err = e.submit(t).expect_err("resumed submit must be declined");
        assert!(
            err.to_string().contains("resume_unsupported:"),
            "decline must carry the sentinel the scheduler matches on: {err}"
        );
        // Nothing was admitted.
        assert!(e.active.is_empty());
    }

    #[test]
    fn refuse_over_limit_refuses_only_a_counted_prompt_past_the_limit() {
        let id = "t1";
        assert!(matches!(
            refuse_over_limit(&id, Some(2049), 2048),
            Err(EngineError::PromptTooLong(_))
        ));
        assert!(
            refuse_over_limit(&id, Some(2048), 2048).is_ok(),
            "at the limit fits"
        );
        assert!(
            refuse_over_limit(&id, None, 2048).is_ok(),
            "no count passes"
        );
        assert!(
            refuse_over_limit(&id, Some(9999), 0).is_ok(),
            "0 means no limit"
        );
    }

    #[test]
    fn prompt_over_limit_rejects_only_past_the_limit() {
        assert_eq!(prompt_over_limit(5000, 0), None, "0 means no limit");
        assert_eq!(
            prompt_over_limit(2048, 2048),
            None,
            "a prompt at the limit fits"
        );
        let msg = prompt_over_limit(2049, 2048).expect("one over is refused");
        assert!(msg.contains("2049") && msg.contains("2048"), "{msg}");
    }

    /// Without an explicit limit the engine refuses past the window it serves: the NPU
    /// prompt cap GenAI is given (else GenAI's default 1024), or the model's own window.
    #[test]
    fn default_prompt_limit_is_the_served_window() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().to_str().unwrap();
        assert_eq!(
            default_prompt_token_limit("CPU", model, &[]),
            0,
            "no config: off"
        );
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings":2048}"#,
        )
        .unwrap();
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 2048);
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config":{"max_position_embeddings":4096}}"#,
        )
        .unwrap();
        assert_eq!(default_prompt_token_limit("GPU", model, &[]), 4096);
        assert_eq!(default_prompt_token_limit("NPU", model, &[]), 1024);
        let cap = [("MAX_PROMPT_LEN".to_string(), "2048".to_string())];
        assert_eq!(default_prompt_token_limit("NPU", model, &cap), 2048);
        // Any NPU spelling the CLI treats as NPU gets the NPU cap.
        assert_eq!(default_prompt_token_limit("NPU.0", model, &[]), 1024);
        assert_eq!(default_prompt_token_limit(" npu ", model, &cap), 2048);
    }

    /// YaRN / linear / dynamic rope scaling extends the window to
    /// `original_max_position_embeddings * factor`; without the original length, and for
    /// llama3 and longrope, `max_position_embeddings` already states the scaled window.
    #[test]
    fn default_prompt_limit_follows_rope_scaling() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().to_str().unwrap();
        let write = |json: &str| std::fs::write(dir.path().join("config.json"), json).unwrap();
        write(
            r#"{"max_position_embeddings":32768,"rope_scaling":{"type":"yarn","factor":4.0,
                "original_max_position_embeddings":32768}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 131072);
        // No original length: the stated positions are already the window.
        write(
            r#"{"max_position_embeddings":40960,"rope_scaling":{"rope_type":"yarn","factor":4.0}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 40960);
        // Gemma 3 (google/gemma-3-4b-it): 131072 is the scaled window, not the base.
        write(
            r#"{"model_type":"gemma3","text_config":{"model_type":"gemma3_text",
                "max_position_embeddings":131072,
                "rope_scaling":{"factor":8.0,"rope_type":"linear"}}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 131072);
        write(
            r#"{"max_position_embeddings":131072,"rope_scaling":{"rope_type":"llama3","factor":8.0,
                "original_max_position_embeddings":8192}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 131072);
    }

    /// Linear and dynamic scale like YaRN, also under `text_config`. A missing factor or a
    /// factor below 1 keeps `max_position_embeddings`, and `text_config` wins over the top
    /// level.
    #[test]
    fn default_prompt_limit_scales_linear_dynamic_and_nested_rope() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().to_str().unwrap();
        let write = |json: &str| std::fs::write(dir.path().join("config.json"), json).unwrap();
        write(
            r#"{"max_position_embeddings":4096,"rope_scaling":{"type":"linear","factor":4.0,
                "original_max_position_embeddings":4096}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 16384);
        write(
            r#"{"max_position_embeddings":4096,"rope_scaling":{"rope_type":"dynamic","factor":2.0,
                "original_max_position_embeddings":4096}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 8192);
        write(
            r#"{"text_config":{"max_position_embeddings":8192,"rope_scaling":{"rope_type":"yarn",
                "factor":2.0,"original_max_position_embeddings":8192}}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 16384);
        write(
            r#"{"max_position_embeddings":8192,"rope_scaling":{"rope_type":"yarn",
                "original_max_position_embeddings":4096}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 8192);
        write(
            r#"{"max_position_embeddings":8192,"rope_scaling":{"rope_type":"linear","factor":0.5,
                "original_max_position_embeddings":8192}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 8192);
        // The language model's own config wins, as in vLLM's `hf_text_config`.
        write(
            r#"{"max_position_embeddings":4096,"text_config":{"max_position_embeddings":131072}}"#,
        );
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 131072);
        // Without the original length, linear and dynamic multiply the stated window
        // (lmsys/vicuna-7b-v1.5-16k: 4096 x 4).
        write(r#"{"max_position_embeddings":4096,"rope_scaling":{"type":"linear","factor":4.0}}"#);
        assert_eq!(default_prompt_token_limit("CPU", model, &[]), 16384);
    }

    /// Past the window ov-genai generates junk instead of failing, so the limit must be
    /// enforced before the request reaches the pipeline.
    #[test]
    fn cb_submit_refuses_an_over_limit_prompt_before_admitting_it() {
        let st = Arc::new(Mutex::new(MockState {
            prompt_tokens: Some(3071),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.prompt_token_limit = 2048;
        let err = e.submit(task("t1", 8)).expect_err("over-limit prompt");
        assert!(matches!(err, EngineError::PromptTooLong(_)), "{err}");
        assert!(e.active.is_empty());
        assert!(
            st.lock().unwrap().added.is_empty(),
            "never handed to the pipeline"
        );
    }

    #[test]
    fn cb_submit_admits_a_prompt_at_the_limit() {
        let st = Arc::new(Mutex::new(MockState {
            prompt_tokens: Some(2048),
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.prompt_token_limit = 2048;
        e.submit(task("t1", 8)).expect("fits");
        assert_eq!(e.active.len(), 1);
        assert_eq!(e.active[0].prompt_tokens, Some(2048));
    }

    /// The B1 fix: a step that progressed the batch without producing a token
    /// must still report progress, or the runner's no-progress guard kills a
    /// perfectly healthy request mid-prefill. n_tokens must be an explicit 0 —
    /// the SSE path does `n_tokens.unwrap_or(1)`.
    #[test]
    fn cb_step_emits_a_zero_token_liveness_chunk_when_nothing_was_produced() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();

        let out = e.step().unwrap();
        assert_eq!(out.len(), 1, "must not return an empty Vec while in flight");
        let (tid, chunk) = &out[0];
        assert_eq!(tid, "t1");
        assert!(chunk.text.is_empty());
        assert!(!chunk.is_final);
        assert_eq!(chunk.n_tokens, Some(0), "explicit 0, not None");
        assert!(chunk.error.is_none());
    }

    /// ...but the liveness chunk hides those iterations from the runner's
    /// guard, so the engine owes it a bound. At the real MAX_IDLE_STEPS.
    #[test]
    fn cb_liveness_is_bounded_so_a_wedged_batch_still_fails() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 4096)).unwrap();

        for i in 0..MAX_IDLE_STEPS {
            let out = e.step().unwrap();
            assert!(
                out[0].1.error.is_none(),
                "failed early at idle step {i} of {MAX_IDLE_STEPS}"
            );
        }
        // One past the bound: the batch is declared stalled.
        let out = e.step().unwrap();
        assert_eq!(out.len(), 1);
        let err = out[0].1.error.as_deref().expect("must fail past the bound");
        assert!(err.contains("stalled"), "{err}");
        assert!(e.active.is_empty(), "stalled requests must be dropped");
    }

    /// A single producing iteration resets the idle run — otherwise a long but
    /// healthy generation would eventually trip the bound.
    #[test]
    fn cb_progress_resets_the_idle_counter() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        {
            let mut g = st.lock().unwrap();
            g.reads.push(VecDeque::new());
            for _ in 0..MAX_IDLE_STEPS {
                g.reads[0].push_back(Ok(idle_read()));
            }
            g.reads[0].push_back(Ok(read_of(CbStatus::Running, 1, "x", CbFinish::Unknown)));
            for _ in 0..MAX_IDLE_STEPS {
                g.reads[0].push_back(Ok(idle_read()));
            }
        }
        let mut e = mock_engine(&st);
        e.submit(task("t1", 4096)).unwrap();
        for i in 0..(2 * MAX_IDLE_STEPS + 1) {
            let out = e.step().unwrap();
            assert!(
                out[0].1.error.is_none(),
                "tripped at step {i} despite progress"
            );
        }
    }

    /// A request OpenVINO abandoned for want of KV cache before it produced
    /// anything must not be finalised like a normal (empty) completion.
    #[test]
    fn cb_ignored_status_is_reported_as_an_error() {
        let exhausted = || {
            cascadia_metrics::KV_CACHE_EXHAUSTED_TOTAL
                .with_label_values(&["error"])
                .get()
        };
        let before = exhausted();
        let st = Arc::new(Mutex::new(MockState::default()));
        st.lock()
            .unwrap()
            .reads
            .push(VecDeque::from(vec![Ok(read_of(
                CbStatus::Ignored,
                0,
                "",
                CbFinish::Unknown,
            ))]));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();

        let out = e.step().unwrap();
        assert_eq!(out.len(), 1);
        let c = &out[0].1;
        let err = c
            .error
            .as_deref()
            .expect("eviction must surface as an error");
        assert!(err.contains("KV cache exhausted"), "{err}");
        assert!(
            !err.contains("after"),
            "nothing was produced, so no count: {err}"
        );
        assert!(c.is_final);
        assert!(e.active.is_empty());
        assert!(exhausted() > before, "not counted");
    }

    /// A request dropped for want of KV cache AFTER it produced output keeps
    /// that output: its last text goes out and it ends with `length`, like an
    /// answer that hit its limit, not as an error.
    #[test]
    fn cb_ignored_after_output_ends_with_length_and_keeps_the_text() {
        let exhausted = || {
            cascadia_metrics::KV_CACHE_EXHAUSTED_TOTAL
                .with_label_values(&["length"])
                .get()
        };
        let before = exhausted();
        let st = Arc::new(Mutex::new(MockState::default()));
        st.lock().unwrap().reads.push(VecDeque::from(vec![
            Ok(read_of(CbStatus::Running, 3, "abc", CbFinish::Unknown)),
            Ok(read_of(CbStatus::Ignored, 2, "de", CbFinish::Unknown)),
        ]));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 4096)).unwrap();

        let first = e.step().unwrap();
        let out = e.step().unwrap();
        assert_eq!(out.len(), 1);
        let c = &out[0].1;
        assert!(c.error.is_none(), "{:?}", c.error);
        assert!(c.is_final);
        assert_eq!(c.text, "de");
        assert_eq!(c.n_tokens, Some(2));
        assert_eq!(c.finish_reason, Some(FinishReason::Length));
        assert_eq!(c.prompt_tokens, Some(7));
        assert!(e.active.is_empty());
        let mut total = 0;
        first[0].1.accumulate_tokens(&mut total);
        c.accumulate_tokens(&mut total);
        assert_eq!(total, 5);
        assert!(exhausted() > before, "not counted");
    }

    /// Tokens produced by the very read that reports the drop count too.
    #[test]
    fn cb_ignored_on_the_first_read_with_tokens_ends_with_length() {
        let st = Arc::new(Mutex::new(MockState::default()));
        st.lock()
            .unwrap()
            .reads
            .push(VecDeque::from(vec![Ok(read_of(
                CbStatus::Ignored,
                1,
                "x",
                CbFinish::Unknown,
            ))]));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();
        let out = e.step().unwrap();
        let c = &out[0].1;
        assert!(c.error.is_none(), "{:?}", c.error);
        assert_eq!(c.text, "x");
        assert_eq!(c.finish_reason, Some(FinishReason::Length));
    }

    /// Prefer OpenVINO's own reason over guessing from token counts.
    #[test]
    fn cb_final_chunk_prefers_the_reported_finish_reason() {
        let st = Arc::new(Mutex::new(MockState::default()));
        st.lock()
            .unwrap()
            .reads
            .push(VecDeque::from(vec![Ok(read_of(
                CbStatus::Finished,
                1,
                "!",
                CbFinish::Length,
            ))]));
        let mut e = mock_engine(&st);
        // Only 1 token against a cap of 4096 — inference alone would say Stop.
        e.submit(task("t1", 4096)).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out[0].1.finish_reason, Some(FinishReason::Length));
    }

    /// ...and fall back to the token-count inference when it reports nothing,
    /// which is what happens when the terminal read carries no new output.
    #[test]
    fn cb_final_chunk_falls_back_to_token_inference() {
        for (max_tokens, produced, want) in [
            (4u32, 4u32, FinishReason::Length),
            (4096, 1, FinishReason::Stop),
        ] {
            let st = Arc::new(Mutex::new(MockState::default()));
            st.lock()
                .unwrap()
                .reads
                .push(VecDeque::from(vec![Ok(read_of(
                    CbStatus::Finished,
                    produced,
                    "x",
                    CbFinish::Unknown,
                ))]));
            let mut e = mock_engine(&st);
            e.submit(task("t1", max_tokens)).unwrap();
            let out = e.step().unwrap();
            assert_eq!(out[0].1.finish_reason, Some(want), "max={max_tokens}");
        }
    }

    /// Regression for the token accounting fixed in 7c8e6db: the API SUMS
    /// per-chunk counts, so each chunk must carry its own increment. Emitting
    /// the running total here measured 2N-1 on hardware.
    #[test]
    fn cb_chunks_carry_per_chunk_token_increments_not_the_total() {
        let st = Arc::new(Mutex::new(MockState::default()));
        st.lock().unwrap().reads.push(VecDeque::from(vec![
            Ok(read_of(CbStatus::Running, 3, "abc", CbFinish::Unknown)),
            Ok(read_of(CbStatus::Running, 4, "defg", CbFinish::Unknown)),
            Ok(read_of(CbStatus::Finished, 2, "hi", CbFinish::Unknown)),
        ]));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 4096)).unwrap();

        let mut counts = Vec::new();
        let mut text = String::new();
        for _ in 0..3 {
            for (_, c) in e.step().unwrap() {
                counts.push(c.n_tokens.unwrap());
                text.push_str(&c.text);
            }
        }
        assert_eq!(counts, vec![3, 4, 2], "must be increments, not 3,7,9");
        assert_eq!(text, "abcdefghi");
    }

    /// The prompt count rides the first emitted chunk as well as the
    /// final one, so a consumer that stops early (the API on a `stop` match)
    /// still has it. A zero-token liveness chunk before it does not count.
    #[test]
    fn cb_first_and_final_chunks_carry_the_prompt_count() {
        let st = Arc::new(Mutex::new(MockState::default()));
        st.lock().unwrap().reads.push(VecDeque::from(vec![
            Ok(idle_read()),
            Ok(read_of(CbStatus::Running, 3, "abc", CbFinish::Unknown)),
            Ok(read_of(CbStatus::Running, 4, "defg", CbFinish::Unknown)),
            Ok(read_of(CbStatus::Finished, 2, "hi", CbFinish::Unknown)),
        ]));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 4096)).unwrap();
        let mut counts = Vec::new();
        for _ in 0..4 {
            for (_, c) in e.step().unwrap() {
                if !c.is_progress() {
                    counts.push(c.prompt_tokens);
                }
            }
        }
        assert_eq!(counts, vec![Some(7), None, Some(7)]);
    }

    /// A failed scheduler iteration poisons the whole batch: every in-flight
    /// request gets its own error chunk rather than one stream eating it.
    #[test]
    fn cb_step_failure_fails_every_in_flight_request() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();
        e.submit(task("t2", 8)).unwrap();

        let out = e.step().unwrap();
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|(_, c)| c.error.is_some() && c.is_final));
        assert!(e.active.is_empty());
    }

    /// GenAI 2026.5 keeps failing every request on a pipeline whose scheduler
    /// iteration failed once, so the engine rebuilds it: the in-flight request
    /// still fails, the next one is served by the new pipeline, and the old
    /// pipeline is gone before the new one is built (no second KV cache).
    #[test]
    fn cb_step_failure_rebuilds_the_pipeline_and_the_next_request_succeeds() {
        let st = Arc::new(Mutex::new(MockState {
            fail_next_steps: 1,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].1.error.is_some() && out[0].1.is_final, "{out:?}");

        {
            let g = st.lock().unwrap();
            assert_eq!(g.rebuilds, 1, "a failed step must rebuild the pipeline");
            assert_eq!(g.live_pipes, 1, "the old pipeline must be dropped");
            assert_eq!(g.max_live_pipes, 1, "dropped before the new one is built");
        }

        st.lock()
            .unwrap()
            .reads
            .push(VecDeque::from(vec![Ok(read_of(
                CbStatus::Finished,
                2,
                "hi",
                CbFinish::Stop,
            ))]));
        e.submit(task("t2", 8)).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out.len(), 1);
        assert!(out[0].1.error.is_none(), "{out:?}");
        assert_eq!(out[0].1.text, "hi");
        assert_eq!(e.step_failures, 0, "a good step clears the failure count");
    }

    /// A rebuild that fails leaves no pipeline: the next request retries it,
    /// and after MAX_REBUILD_FAILURES failed rebuilds in a row the engine
    /// refuses work with the "restart the worker" error and stops rebuilding,
    /// rather than panicking or touching the dropped pipeline.
    #[test]
    fn cb_failed_rebuilds_refuse_new_work_after_the_cap() {
        let st = Arc::new(Mutex::new(MockState {
            fail_next_steps: 1,
            rebuild_fails_left: u32::MAX,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();
        let out = e.step().unwrap();
        assert!(out[0].1.error.is_some());
        assert_eq!(st.lock().unwrap().live_pipes, 0, "failed pipeline dropped");
        assert_eq!(st.lock().unwrap().rebuilds, 1);

        // Retries at submit until the cap; each refusal names the reason.
        for want in 2..=MAX_REBUILD_FAILURES {
            let err = e
                .submit(task("t2", 8))
                .expect_err("no pipeline to serve it");
            assert!(matches!(err, EngineError::Backend(_)), "{err:?}");
            assert!(err.to_string().contains("unusable"), "{err}");
            assert_eq!(st.lock().unwrap().rebuilds, want as usize);
        }
        let err = e.submit(task("t3", 8)).expect_err("must refuse");
        let msg = err.to_string();
        assert!(
            msg.contains("unusable") && msg.contains("restart the worker"),
            "{msg}"
        );
        assert_eq!(
            st.lock().unwrap().rebuilds,
            MAX_REBUILD_FAILURES as usize,
            "no rebuild past the cap"
        );
        assert!(e.step().unwrap().is_empty(), "nothing left in flight");
    }

    /// One failed rebuild is not fatal: the next request rebuilds and is served.
    #[test]
    fn cb_submit_retries_a_failed_rebuild() {
        let st = Arc::new(Mutex::new(MockState {
            fail_next_steps: 1,
            rebuild_fails_left: 1,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();
        let _ = e.step().unwrap();
        st.lock().unwrap().default_read =
            Some(read_of(CbStatus::Finished, 2, "hi", CbFinish::Stop));
        e.submit(task("t2", 8)).expect("rebuilt at submit");
        assert_eq!(st.lock().unwrap().rebuilds, 2);
        let out = e.step().unwrap();
        assert!(out[0].1.error.is_none(), "{out:?}");
        assert_eq!(e.rebuild_failures, 0);
    }

    /// A step can fail because of what one request sent. As long as the
    /// pipeline rebuilds, any number of such failures in a row must not
    /// disable the worker: the next good request is served.
    #[test]
    fn cb_request_caused_step_failures_never_disable_the_worker() {
        let rounds = MAX_REBUILD_FAILURES + 2;
        let st = Arc::new(Mutex::new(MockState {
            fail_next_steps: rounds,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        for i in 0..rounds {
            e.submit(task(&format!("bad{i}"), 8))
                .expect("a rebuilt pipeline admits work");
            let out = e.step().unwrap();
            assert!(out[0].1.error.is_some(), "{out:?}");
        }
        assert_eq!(st.lock().unwrap().rebuilds, rounds as usize);
        st.lock().unwrap().default_read =
            Some(read_of(CbStatus::Finished, 2, "hi", CbFinish::Stop));
        e.submit(task("good", 8)).expect("still serving");
        let out = e.step().unwrap();
        assert!(out[0].1.error.is_none(), "{out:?}");
        assert_eq!(out[0].1.text, "hi");
    }

    /// With split-fuse off, a prompt longer than max_num_batched_tokens fails the
    /// scheduler iteration (and on GenAI 2026.5 the pipeline with it), so the CB
    /// engine's prompt limit drops to the batch size and such a prompt gets the
    /// usual PromptTooLong (413). With split-fuse on or unset, nothing changes.
    #[test]
    fn cb_prompt_limit_is_capped_by_the_batch_when_split_fuse_is_off() {
        let off = CbSchedulerConfig {
            max_num_batched_tokens: 64,
            dynamic_split_fuse: Some(false),
            ..Default::default()
        };
        let cap = cb_batch_token_cap(&off);
        assert_eq!(cap, 64);
        assert_eq!(cb_prompt_token_limit(32768, cap), 64);
        assert_eq!(cb_prompt_token_limit(0, cap), 64, "no model limit");
        assert_eq!(cb_prompt_token_limit(40, cap), 40, "lower model limit wins");
        // No --cb-max-batched-tokens: the shim keeps OpenVINO's 256, which still caps
        // a prompt when split-fuse is off.
        let unset = CbSchedulerConfig {
            max_num_batched_tokens: 0,
            ..off.clone()
        };
        assert_eq!(cb_batch_token_cap(&unset), 256);
        assert_eq!(cb_prompt_token_limit(2048, cb_batch_token_cap(&unset)), 256);
        for fuse in [None, Some(true)] {
            let sched = CbSchedulerConfig {
                dynamic_split_fuse: fuse,
                ..off.clone()
            };
            assert_eq!(cb_batch_token_cap(&sched), 0, "{fuse:?}");
            assert_eq!(
                cb_prompt_token_limit(32768, cb_batch_token_cap(&sched)),
                32768
            );
        }

        let st = Arc::new(Mutex::new(MockState {
            prompt_tokens: Some(65),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.batch_token_cap = cap;
        e.prompt_token_limit = cb_prompt_token_limit(32768, cap);
        let err = e
            .submit(task("long", 8))
            .expect_err("65 > 64 must be refused");
        assert!(matches!(err, EngineError::PromptTooLong(_)), "{err:?}");
        st.lock().unwrap().prompt_tokens = Some(64);
        e.submit(task("fits", 8)).expect("64 fits");
    }

    /// The batch cap applies to what the scheduler receives. When the shim
    /// renders the chat template (the API did not), that is the rendered
    /// prompt, longer than the raw one: count it, not the raw text.
    #[test]
    fn cb_limit_counts_the_rendered_template_when_the_shim_applies_it() {
        let st = Arc::new(Mutex::new(MockState {
            prompt_tokens: Some(50),
            templated_tokens: Some(70),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.batch_token_cap = 64;
        e.prompt_token_limit = 64;
        e.prompt_pretemplated = false;
        let err = e
            .submit(task("raw", 8))
            .expect_err("70 rendered tokens > 64");
        assert!(matches!(err, EngineError::PromptTooLong(_)), "{err:?}");
        e.prompt_pretemplated = true;
        e.submit(task("pre", 8))
            .expect("pretemplated: the prompt is sent as is, 50 tokens");
    }

    /// No count with a batch cap in force: refuse, since an uncounted prompt
    /// over the cap would fail the batch. Without a cap, admit as before.
    #[test]
    fn cb_uncounted_prompt_is_refused_only_under_a_batch_cap() {
        let st = Arc::new(Mutex::new(MockState {
            count_none: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("no-cap", 8)).expect("no cap: admitted");
        e.batch_token_cap = 64;
        let err = e.submit(task("capped", 8)).expect_err("must refuse");
        assert!(err.to_string().contains("could not count"), "{err}");
    }

    #[test]
    fn cb_submit_is_idempotent_and_honours_the_queue_cap() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();
        e.submit(task("t1", 8)).unwrap();
        assert_eq!(
            e.active.len(),
            1,
            "resubmitting a live task must be a no-op"
        );
        assert_eq!(
            st.lock().unwrap().added.len(),
            1,
            "and must not re-enroll it"
        );

        for i in 1..crate::dist_spec::MAX_PENDING_TASKS {
            e.submit(task(&format!("f{i}"), 8)).unwrap();
        }
        let err = e.submit(task("overflow", 8)).expect_err("cap must reject");
        assert!(matches!(err, EngineError::QueueFull { .. }), "{err:?}");
    }

    /// The trait contract: after cancel returns, step emits nothing more for
    /// that task.
    #[test]
    fn cb_cancel_drops_the_task_and_aborts_it_upstream() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();
        e.submit(task("t2", 8)).unwrap();
        e.cancel(&"t1".to_string());

        assert_eq!(e.active.len(), 1);
        assert_eq!(st.lock().unwrap().cancelled, vec![0], "must abort upstream");
        for _ in 0..5 {
            for (tid, _) in e.step().unwrap() {
                assert_ne!(tid, "t1", "cancelled task must not emit chunks");
            }
        }
    }
    use cascadia_engine::EngineError;
    use cascadia_types::{PeerEndpoint, PeerLayout, ShardSpec};

    #[test]
    fn ov_properties_reach_plugin_config() {
        // Intercepts the PluginConfig the builder hands to
        // ov::Core::compile_model: every injected (key, value) — the CLI's
        // --ov-* perf flags — must land in its entries, alongside the
        // pre-existing cache_dir wiring.
        let b = OvGenaiBuilder::new("/x", "GPU")
            .with_cache_dir("/tmp/ovc")
            .with_ov_properties(vec![
                ("PERFORMANCE_HINT".into(), "LATENCY".into()),
                ("INFERENCE_PRECISION_HINT".into(), "f16".into()),
            ]);
        let cfg = b.build_plugin_config();
        let has = |k: &str, v: &str| cfg.entries.iter().any(|(ek, ev)| ek == k && ev == v);
        assert!(has("CACHE_DIR", "/tmp/ovc"));
        assert!(has("PERFORMANCE_HINT", "LATENCY"));
        assert!(has("INFERENCE_PRECISION_HINT", "f16"));
    }

    #[tokio::test]
    async fn rejects_peer_layout() {
        let mut b = OvGenaiBuilder::new("/x", "CPU");
        let layout = PeerLayout::first_of(PeerEndpoint::new("h", 1));
        let res = b.connect(layout).await;
        assert!(matches!(res, Err(EngineError::PeerRejected(_))));
    }

    #[tokio::test]
    async fn rejects_multi_stage_shard() {
        let mut b = OvGenaiBuilder::new("/some/missing/path", "CPU");
        let multi = ShardSpec {
            model_id: "x".into(),
            layer_start: 0,
            layer_end: 0,
            total_layers: 0,
            device: "CPU".into(),
            is_first_stage: true,
            is_last_stage: false,
            tp_size: 1,
            tp_rank: 0,
        };
        let res = b.load(multi).await;
        assert!(matches!(res, Err(EngineError::ShardRejected(_))));
    }

    #[tokio::test]
    async fn rejects_draft_and_prompt_lookup_combo() {
        let mut b = OvGenaiBuilder::new("/some/missing/path", "CPU")
            .with_draft("/draft/missing", "CPU", 5)
            .with_prompt_lookup(3);
        let shard = ShardSpec::single_stage("model", "CPU");
        let res = b.load(shard).await;
        assert!(matches!(res, Err(EngineError::InvalidConfig(_))));
    }

    #[tokio::test]
    async fn rejects_spec_k_above_limit() {
        let mut b = OvGenaiBuilder::new("/missing", "CPU").with_draft("/draft/missing", "CPU", 101);
        let err = b
            .load(ShardSpec::single_stage("model", "CPU"))
            .await
            .err()
            .expect("must reject");
        let msg = err.to_string();
        assert!(
            matches!(err, EngineError::InvalidConfig(_))
                && msg.contains("--spec-k 101")
                && msg.contains("100"),
            "{msg}"
        );

        // At the limit, or with no draft model to use it, it passes this check and fails later
        // on the missing model.
        let mut b = OvGenaiBuilder::new("/missing", "CPU").with_draft("/draft/missing", "CPU", 100);
        let res = b.load(ShardSpec::single_stage("model", "CPU")).await;
        assert!(matches!(res, Err(EngineError::ModelNotFound(_))));
        let mut b = OvGenaiBuilder::new("/missing", "CPU");
        b.speculative_k = 101;
        let res = b.load(ShardSpec::single_stage("model", "CPU")).await;
        assert!(matches!(res, Err(EngineError::ModelNotFound(_))));
    }

    #[test]
    fn no_scheduler_config_when_a_device_is_npu() {
        let lookup = |dev: &str| OvGenaiBuilder::new("/m", dev).with_prompt_lookup(3);
        let draft =
            |dev: &str, ddev: &str| OvGenaiBuilder::new("/m", dev).with_draft("/d", ddev, 5);
        assert!(!lookup("NPU").disable_prefix_caching());
        assert!(!draft("NPU", "NPU").disable_prefix_caching());
        assert!(!draft("NPU", "CPU").disable_prefix_caching());
        assert!(!draft("GPU", "NPU").disable_prefix_caching());
        assert!(lookup("GPU").disable_prefix_caching());
        assert!(draft("GPU", "CPU").disable_prefix_caching());
    }

    #[test]
    fn recurrent_layers_come_from_the_config() {
        let check = |cfg: serde_json::Value| {
            let nested = has_recurrent_layers(&serde_json::json!({ "text_config": cfg }));
            assert_eq!(has_recurrent_layers(&cfg), nested, "{cfg}");
            nested
        };
        let types = |t: &[&str]| check(serde_json::json!({ "layer_types": t }));
        assert!(types(&["linear_attention", "full_attention"]));
        assert!(types(&["full_attention", "conv"]));
        assert!(types(&["mamba", "attention"]));
        assert!(!types(&["full_attention", "sliding_attention"]));
        assert!(!types(&["chunked_attention", "attention"]));
        assert!(check(serde_json::json!({"full_attention_interval": 4})));
        assert!(!check(serde_json::json!({"full_attention_interval": 1})));
        // Hybrid configs without `layer_types`, for example Nemotron-H and Zamba2.
        for cfg in [
            serde_json::json!({"hybrid_override_pattern": "M-M-M*-"}),
            serde_json::json!({"layers_block_type": ["mamba", "attention"]}),
            serde_json::json!({"hybrid_layer_ids": [6, 12]}),
            serde_json::json!({"mamba_d_conv": 4}),
            serde_json::json!({"ssm_state_size": 128}),
        ] {
            assert!(check(cfg.clone()), "{cfg}");
        }
        // `layer_types` wins over all other keys. granite-4.0-micro has `mamba_*` keys and only
        // attention layers.
        assert!(!check(serde_json::json!({
            "layer_types": ["full_attention"], "full_attention_interval": 4
        })));
        assert!(!check(serde_json::json!({
            "layer_types": ["attention", "attention"], "mamba_d_conv": 4, "mamba_expand": 2
        })));
        assert!(!check(serde_json::json!({"num_hidden_layers": 32})));
    }

    #[test]
    fn prefix_caching_is_off_only_for_recurrent_or_unknown_models() {
        let model = |config: Option<&str>| {
            let dir = tempfile::tempdir().unwrap();
            if let Some(text) = config {
                std::fs::write(dir.path().join("config.json"), text).unwrap();
            }
            dir
        };
        let plain = model(Some(r#"{"num_hidden_layers": 32}"#));
        let linear = model(Some(r#"{"layer_types": ["linear_attention"]}"#));
        let (missing, broken) = (model(None), model(Some("{")));
        let lookup = |m: &tempfile::TempDir| {
            OvGenaiBuilder::new(m.path().to_str().unwrap(), "GPU").with_prompt_lookup(3)
        };
        let draft = |m: &tempfile::TempDir, d: &tempfile::TempDir| {
            OvGenaiBuilder::new(m.path().to_str().unwrap(), "GPU").with_draft(
                d.path().to_str().unwrap(),
                "CPU",
                5,
            )
        };
        assert!(!lookup(&plain).disable_prefix_caching());
        assert!(!draft(&plain, &plain).disable_prefix_caching());
        assert!(lookup(&linear).disable_prefix_caching());
        assert!(draft(&linear, &plain).disable_prefix_caching());
        assert!(draft(&plain, &linear).disable_prefix_caching());
        assert!(lookup(&missing).disable_prefix_caching());
        assert!(lookup(&broken).disable_prefix_caching());
    }

    #[tokio::test]
    async fn rejects_missing_model() {
        let mut b = OvGenaiBuilder::new("/definitely/does/not/exist", "CPU");
        let shard = ShardSpec::single_stage("model", "CPU");
        let res = b.load(shard).await;
        assert!(matches!(res, Err(EngineError::ModelNotFound(_))));
    }

    #[tokio::test]
    async fn cb_rejects_draft_and_prompt_lookup() {
        for b in [
            OvGenaiBuilder::new("/missing", "CPU")
                .with_continuous_batching(CbSchedulerConfig::default())
                .with_draft("/draft/missing", "CPU", 5),
            OvGenaiBuilder::new("/missing", "CPU")
                .with_continuous_batching(CbSchedulerConfig::default())
                .with_prompt_lookup(3),
        ] {
            let mut b = b;
            let shard = ShardSpec::single_stage("model", "CPU");
            let err = b.load(shard).await.err().expect("must reject");
            let msg = err.to_string();
            assert!(
                matches!(err, EngineError::InvalidConfig(_)) && msg.contains("--cb"),
                "{msg}"
            );
        }
    }

    #[tokio::test]
    async fn cb_rejects_vlm_layout() {
        let dir = tempfile::tempdir().unwrap();
        for f in [
            "openvino_language_model.xml",
            "openvino_tokenizer.xml",
            "openvino_detokenizer.xml",
        ] {
            std::fs::write(dir.path().join(f), "").unwrap();
        }
        let mut b = OvGenaiBuilder::new(dir.path().to_str().unwrap(), "CPU")
            .with_continuous_batching(CbSchedulerConfig::default());
        let shard = ShardSpec::single_stage("model", "CPU");
        let err = b.load(shard).await.err().expect("must reject");
        assert!(err.to_string().contains("VLM-layout"), "{err}");
    }

    /// Stub builds surface a Backend error from CbPipeline::new — proves the
    /// CB branch is reached with a valid LM-layout dir (and on the AI-PC lane
    /// with `--features openvino` this same path compiles a real pipeline).
    #[cfg(not(feature = "openvino"))]
    #[tokio::test]
    async fn cb_load_reaches_pipeline_construction() {
        let dir = tempfile::tempdir().unwrap();
        for f in [
            "openvino_model.xml",
            "openvino_tokenizer.xml",
            "openvino_detokenizer.xml",
        ] {
            std::fs::write(dir.path().join(f), "").unwrap();
        }
        let mut b = OvGenaiBuilder::new(dir.path().to_str().unwrap(), "CPU")
            .with_continuous_batching(CbSchedulerConfig::default());
        let shard = ShardSpec::single_stage("model", "CPU");
        let err = b.load(shard).await.err().expect("stub must error");
        assert!(
            matches!(err, EngineError::Backend(_)),
            "expected stub Backend error, got {err}"
        );
    }

    #[tokio::test]
    async fn build_before_load_fails() {
        let b = Box::new(OvGenaiBuilder::new("/x", "CPU"));
        let res = b.build();
        assert!(matches!(res, Err(EngineError::NotLoaded)));
    }

    #[test]
    fn tokenizer_irs_are_required() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("openvino_model.xml"), "").unwrap();
        // Model IR present, tokenizer IRs absent: this used to serve empty strings.
        let err = check_tokenizer_irs(&dir.path().to_string_lossy())
            .unwrap_err()
            .to_string();
        assert!(err.contains("openvino_tokenizer.xml"), "{err}");
        assert!(err.contains("openvino_detokenizer.xml"), "{err}");

        for f in ["openvino_tokenizer.xml", "openvino_detokenizer.xml"] {
            std::fs::write(dir.path().join(f), "").unwrap();
        }
        assert!(check_tokenizer_irs(&dir.path().to_string_lossy()).is_ok());
    }

    #[test]
    fn a_staged_tree_names_the_engine_that_can_serve_it() {
        // The (file, key, value) triples each exporter actually writes — not a
        // fabricated combination. export_shards.py and the gemma4 exporters write
        // pipeline_config.json; the surgery exporters write manifest.json only.
        for (file, key, value, engine) in [
            (
                "pipeline_config.json",
                "export_version",
                "v5_canonical_inputs",
                "ov-runtime",
            ),
            (
                "pipeline_config.json",
                "export_version",
                "gemma4_cached_v1",
                "gemma4",
            ),
            (
                "pipeline_config.json",
                "export_version",
                "gemma4_cached_v1.1",
                "gemma4",
            ),
            ("manifest.json", "arch", "qwen3_5_moe", "qwen35"),
            ("manifest.json", "arch", "qwen3_5", "qwen35"),
            ("manifest.json", "arch", "minimax_m2", "sparse-moe"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join(file), format!("{{\"{key}\": \"{value}\"}}")).unwrap();
            let err = check_tokenizer_irs(&dir.path().to_string_lossy())
                .unwrap_err()
                .to_string();
            assert!(err.contains("staged tree"), "{err}");
            assert!(err.contains(&format!("--engine {engine}")), "{err}");
        }
    }

    #[test]
    fn build_gen_config_skips_chat_template_when_pretemplated_even_with_thinking() {
        let sampling = SamplingParams::default();
        let cfg_think = build_gen_config(0, 0, true, 128, 0.0, true, &sampling);
        assert!(cfg_think.skip_chat_template);
        let cfg_nothink = build_gen_config(0, 0, true, 128, 0.0, false, &sampling);
        assert!(cfg_nothink.skip_chat_template);
        let cfg_raw = build_gen_config(0, 0, false, 128, 0.0, true, &sampling);
        assert!(!cfg_raw.skip_chat_template);
    }

    // ---- stateful engine: polled generate ---------------------
    //
    // Driven through the StatefulPipe seam: the mock feeds the engine's poll
    // closure one scripted piece at a time, as the shim's streamer does.

    use cascadia_engine::InflightCancel;
    use cascadia_ov_genai_shim::{GenResult, PollAction, POLL_PANICKED};

    #[derive(Default)]
    struct StatefulState {
        /// (token text, n_tokens) per streamer write. Each entry is one
        /// "token" for the tail decode (the shim decodes ids, not writes).
        pieces: Vec<(String, usize)>,
        /// The `tail_tokens` of every generate_polled call.
        tail_tokens: Vec<usize>,
        /// Panic in count_tokens (a panic inside step, after begin).
        count_panics: bool,
        /// Before piece i is polled, cancel the running task through this
        /// handle (what the runner does on a disconnect).
        cancel_before: Option<(usize, Arc<InflightCancel>, TaskId)>,
        /// After a CANCEL answer, return Err (as a native generate may).
        err_after_cancel: bool,
        /// After a CANCEL answer, run this many more writes without a poll and
        /// count them in `generated_tokens`, as the shim does when a threaded
        /// wrapper drains queued tokens (it answers the latched CANCEL itself).
        drain_after_cancel: usize,
        /// At piece i, fail the way the shim does after the poll panicked.
        poll_panic_at: Option<usize>,
        /// At piece i, pass this tail instead of the decode (a detokenizer
        /// whose window decode disagrees with the final decode).
        tail_override: Option<(usize, String)>,
        /// Call the poll closure from a spawned thread, as ov-genai does when
        /// it runs the streamer on its worker thread (the CB adapter).
        poll_from_thread: bool,
        /// Instead of `pieces`: one entry per streamer write, each the token
        /// texts it carries (a speculative round writes several ids at once).
        writes: Vec<Vec<String>>,
        /// Pieces polled (the end flush not included).
        consumed: usize,
        /// Every poll call: (text, n_tokens, answer).
        polls: Vec<(String, usize, PollAction)>,
        plain_calls: usize,
        polled_calls: usize,
        last_cfg: Option<GenConfig>,
    }

    struct MockStatefulPipe {
        st: Arc<Mutex<StatefulState>>,
    }

    impl StatefulPipe for MockStatefulPipe {
        fn count_tokens(&self, text: &str) -> Option<u32> {
            if self.st.lock().unwrap().count_panics {
                panic!("mock: count_tokens panicked");
            }
            Some(text.split_whitespace().count() as u32)
        }
        fn generate(&self, _prompt: &str, cfg: &GenConfig) -> Result<GenResult, OvError> {
            let mut st = self.st.lock().unwrap();
            st.plain_calls += 1;
            st.last_cfg = Some(cfg.clone());
            Ok(GenResult {
                text: "warm".into(),
                generated_tokens: 1,
                finish: CbFinish::Unknown,
            })
        }
        fn generate_polled(
            &self,
            prompt: &str,
            cfg: &GenConfig,
            tail_tokens: usize,
            poll: &mut (dyn FnMut(&str, usize) -> PollAction + Send),
        ) -> Result<GenResult, OvError> {
            if self.st.lock().unwrap().poll_from_thread {
                return std::thread::scope(|sc| {
                    sc.spawn(|| self.run_polled(prompt, cfg, tail_tokens, poll))
                        .join()
                        .expect("mock streamer thread")
                });
            }
            self.run_polled(prompt, cfg, tail_tokens, poll)
        }
    }

    impl MockStatefulPipe {
        fn run_polled(
            &self,
            _prompt: &str,
            cfg: &GenConfig,
            tail_tokens: usize,
            poll: &mut (dyn FnMut(&str, usize) -> PollAction + Send),
        ) -> Result<GenResult, OvError> {
            let tail_override = self.st.lock().unwrap().tail_override.clone();
            let (pieces, tokens, ends, cancel_before, err_after_cancel, poll_panic_at, drain) = {
                let mut st = self.st.lock().unwrap();
                // Per write: (text, n_tokens); per token: its text; per write:
                // the token count after it.
                let (pieces, tokens): (Vec<(String, usize)>, Vec<String>) = if st.writes.is_empty()
                {
                    let toks = st.pieces.iter().map(|(t, _)| t.clone()).collect();
                    (st.pieces.clone(), toks)
                } else {
                    let pieces = st.writes.iter().map(|w| (w.concat(), w.len())).collect();
                    (pieces, st.writes.concat())
                };
                let ends: Vec<usize> = if st.writes.is_empty() {
                    (1..=pieces.len()).collect()
                } else {
                    st.writes
                        .iter()
                        .scan(0, |acc, w| {
                            *acc += w.len();
                            Some(*acc)
                        })
                        .collect()
                };
                st.polled_calls += 1;
                st.tail_tokens.push(tail_tokens);
                st.last_cfg = Some(cfg.clone());
                (
                    pieces,
                    tokens,
                    ends,
                    st.cancel_before.clone(),
                    st.err_after_cancel,
                    st.poll_panic_at,
                    st.drain_after_cancel,
                )
            };
            let mut text = String::new();
            let mut n_total = 0usize;
            for (i, (piece, n)) in pieces.iter().enumerate() {
                if poll_panic_at == Some(i) {
                    return Err(OvError::Native(POLL_PANICKED.into()));
                }
                if let Some((at, h, id)) = &cancel_before {
                    if *at == i {
                        h.cancel(id);
                    }
                }
                text.push_str(piece);
                n_total += n;
                // What the shim passes: a decode of the last `tail_tokens`
                // tokens, or nothing.
                let tail: String =
                    if let Some((_, t)) = tail_override.as_ref().filter(|(at, _)| *at == i) {
                        t.clone()
                    } else if tail_tokens > 0 && *n > 0 {
                        let end = ends[i];
                        tokens[end.saturating_sub(tail_tokens)..end].concat()
                    } else {
                        String::new()
                    };
                let action = poll(&tail, *n);
                {
                    let mut st = self.st.lock().unwrap();
                    st.consumed += 1;
                    st.polls.push((tail, *n, action));
                }
                if action != PollAction::Running {
                    // The end flush comes after a STOP/CANCEL too.
                    let flush = poll("", 0);
                    self.st
                        .lock()
                        .unwrap()
                        .polls
                        .push((String::new(), 0, flush));
                    if action == PollAction::Cancel && err_after_cancel {
                        return Err(OvError::Native("mock: generate failed after cancel".into()));
                    }
                    if action == PollAction::Cancel {
                        for (piece, n) in pieces.iter().skip(i + 1).take(drain) {
                            text.push_str(piece);
                            n_total += n;
                        }
                    }
                    return Ok(GenResult {
                        text,
                        generated_tokens: n_total as u32,
                        finish: CbFinish::Unknown,
                    });
                }
            }
            let flush = poll("", 0);
            self.st
                .lock()
                .unwrap()
                .polls
                .push((String::new(), 0, flush));
            Ok(GenResult {
                text,
                generated_tokens: n_total as u32,
                finish: CbFinish::Unknown,
            })
        }
    }

    fn pieces(texts: &[&str]) -> Vec<(String, usize)> {
        texts.iter().map(|t| (t.to_string(), 1)).collect()
    }

    /// The stateful engine as `build()` makes it, over the mock pipe.
    fn stateful_engine_with(
        st: &Arc<Mutex<StatefulState>>,
        configure: impl FnOnce(OvGenaiBuilder) -> OvGenaiBuilder,
    ) -> Box<dyn Engine> {
        let mut b = configure(OvGenaiBuilder::new("/x", "CPU"));
        b.pipe = Some(Box::new(MockStatefulPipe { st: st.clone() }));
        Box::new(b).build().expect("build")
    }

    fn stateful_engine(st: &Arc<Mutex<StatefulState>>) -> Box<dyn Engine> {
        stateful_engine_with(st, |b| b)
    }

    fn stop_task(id: &str, max_tokens: u32, stops: &[&str]) -> GenerationTask {
        task(id, max_tokens).with_sampling(SamplingParams {
            stop: stops.iter().map(|s| s.to_string()).collect(),
            ..SamplingParams::default()
        })
    }

    std::thread_local! {
        /// Where the test subscriber writes this thread's log lines, if anywhere.
        static LOG_BUF: std::cell::RefCell<Option<Arc<Mutex<Vec<u8>>>>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Writes into the current thread's [`LOG_BUF`], else nowhere.
    struct ThreadLogBuf;

    impl std::io::Write for ThreadLogBuf {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            LOG_BUF.with(|cell| {
                if let Some(buf) = cell.borrow().as_ref() {
                    buf.lock().unwrap().extend_from_slice(b);
                }
            });
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Run `f` and return the INFO log lines it wrote on this thread.
    ///
    /// One global INFO subscriber for the whole test binary, writing per
    /// thread. A scoped subscriber (`with_default`) per test raced with
    /// parallel tests that hit the same log callsites with no subscriber:
    /// tracing could cache such a callsite as never enabled and drop the
    /// line the test reads.
    fn capture_logs<R>(f: impl FnOnce() -> R) -> (R, String) {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            let sub = tracing_subscriber::fmt()
                .with_writer(|| ThreadLogBuf)
                .with_ansi(false)
                .with_max_level(tracing::Level::INFO)
                .finish();
            tracing::subscriber::set_global_default(sub).expect("one test subscriber");
        });
        let buf = Arc::new(Mutex::new(Vec::new()));
        LOG_BUF.with(|cell| *cell.borrow_mut() = Some(buf.clone()));
        let r = f();
        LOG_BUF.with(|cell| *cell.borrow_mut() = None);
        let out = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
        (r, out)
    }

    fn is_empty_cancelled(c: &Chunk) -> bool {
        c.is_final
            && c.error.is_none()
            && c.text.is_empty()
            && c.finish_reason == Some(FinishReason::Cancelled)
    }

    /// The first poll of the engine's life logs whether ov-genai runs the
    /// streamer inline (the stateful backend) or on its own worker thread
    /// (the CB adapter, speculative pipelines); later polls and steps don't.
    #[test]
    fn stateful_engine_logs_the_streamer_thread_once() {
        for (threaded, want) in [
            (false, "threaded_streamer=false"),
            (true, "threaded_streamer=true"),
        ] {
            let st = Arc::new(Mutex::new(StatefulState::default()));
            {
                let mut s = st.lock().unwrap();
                s.pieces = pieces(&["one", " two", " three"]);
                s.poll_from_thread = threaded;
            }
            let mut e = stateful_engine(&st);
            e.submit(task("t1", 64)).unwrap();
            e.submit(task("t2", 64)).unwrap();
            let (_, logs) = capture_logs(|| {
                e.step().unwrap();
                e.step().unwrap();
            });
            assert!(logs.contains(want), "{threaded}: {logs}");
            assert_eq!(
                logs.matches("ov-genai streamer thread").count(),
                1,
                "{threaded}: logged once for the engine's life: {logs}"
            );
        }
    }

    #[test]
    fn stateful_engine_exposes_its_inflight_handle() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        let e = stateful_engine(&st);
        let a = e.inflight_cancel().expect("stateful engine has a handle");
        let b = e.inflight_cancel().expect("same handle again");
        assert!(Arc::ptr_eq(&a, &b));
    }

    #[test]
    fn stateful_cancel_mid_generate_ends_within_one_piece_and_is_empty_cancelled() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        let mut e = stateful_engine(&st);
        let h = e.inflight_cancel().unwrap();
        {
            let mut s = st.lock().unwrap();
            s.pieces = pieces(&["one", " two", " three", " four", " five", " six"]);
            s.cancel_before = Some((2, h.clone(), TaskId::from("t1")));
        }
        e.submit(task("t1", 64)).unwrap();
        let (out, logs) = capture_logs(|| e.step().unwrap());
        assert_eq!(out.len(), 1);
        assert!(is_empty_cancelled(&out[0].1), "{:?}", out[0].1);
        let s = st.lock().unwrap();
        // The cancel landed before piece 2's poll: that poll answers Cancel.
        assert_eq!(s.consumed, 3, "at most one more piece after the cancel");
        assert_eq!(s.polls[2].2, PollAction::Cancel);
        // Idempotent: the end flush after the Cancel also says Cancel.
        assert_eq!(
            s.polls.last().unwrap(),
            &(String::new(), 0, PollAction::Cancel)
        );
        assert!(logs.contains("task cancelled"), "{logs}");
        assert!(logs.contains("tokens=3"), "{logs}");
        // end() ran: the handle is free for the next task.
        assert!(!h.cancelled());
    }

    /// `key=value` of the first log line holding `line`, as the hardware
    /// check reads it.
    fn log_field(logs: &str, line: &str, key: &str) -> Option<u64> {
        let l = logs.lines().find(|l| l.contains(line))?;
        let at = l.find(&format!(" {key}="))? + key.len() + 2;
        l[at..]
            .split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse()
            .ok()
    }

    /// The cancelled task's line carries the count at the moment the poll saw
    /// the signal (this poll's tokens included), never above the final count;
    /// the hardware check takes `tokens - tokens_at_signal` as the overrun.
    #[test]
    fn stateful_cancel_logs_the_tokens_at_the_signal() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        let mut e = stateful_engine(&st);
        let h = e.inflight_cancel().unwrap();
        {
            let mut s = st.lock().unwrap();
            // A speculative round writes several ids at once: the signal lands
            // before the third write (2 ids), which the poll still counts.
            s.writes = vec![
                vec!["one".into()],
                vec![" two".into(), " three".into()],
                vec![" four".into(), " five".into()],
                vec![" six".into()],
            ];
            s.cancel_before = Some((2, h.clone(), TaskId::from("t1")));
            // The last write runs past the signal without a poll (a threaded
            // wrapper drains it): only the generate's own count has it.
            s.drain_after_cancel = 1;
        }
        e.submit(task("t1", 64)).unwrap();
        let (_, logs) = capture_logs(|| e.step().unwrap());
        let at = log_field(&logs, "task cancelled", "tokens_at_signal");
        let n = log_field(&logs, "task cancelled", "tokens");
        assert_eq!(at, Some(5), "{logs}");
        assert_eq!(n, Some(6), "the overrun is measured: {logs}");
        assert!(at <= n, "{logs}");
    }

    /// The at-signal count exists only for a cancelled task: 0 for one
    /// cancelled before it began, absent from `task done` and the stop line.
    #[test]
    fn stateful_tokens_at_signal_only_on_a_cancel() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().pieces = pieces(&["a"]);
        let mut e = stateful_engine(&st);
        let h = e.inflight_cancel().unwrap();
        e.submit(task("t1", 64)).unwrap();
        h.cancel(&TaskId::from("t1"));
        let (_, logs) = capture_logs(|| e.step().unwrap());
        assert_eq!(
            log_field(&logs, "task cancelled", "tokens_at_signal"),
            Some(0),
            "{logs}"
        );

        let (_, logs) = {
            e.submit(task("t2", 64)).unwrap();
            capture_logs(|| e.step().unwrap())
        };
        assert!(logs.contains("task done"), "{logs}");
        assert!(!logs.contains("tokens_at_signal"), "{logs}");

        st.lock().unwrap().pieces = pieces(&["one", " two", " tw", "enty", " more"]);
        e.submit(stop_task("t3", 64, &["twenty"])).unwrap();
        let (_, logs) = capture_logs(|| e.step().unwrap());
        assert!(logs.contains("task stopped at stop string"), "{logs}");
        assert!(!logs.contains("tokens_at_signal"), "{logs}");
    }

    /// An interrupted generation still books its prompt: the cancelled final
    /// carries `prompt_tokens` (counted before generate), with no text and no
    /// `n_tokens`, so no TTFT sample and 0 generated tokens.
    #[tokio::test]
    async fn stateful_interrupt_books_the_prompt_tokens() {
        use cascadia_types::{PeerLayout, ShardSpec};
        use futures::StreamExt;
        const MODEL: &str = "ov-genai-interrupt-prompt-model";

        struct Prebuilt(Option<Box<dyn Engine>>);
        #[async_trait::async_trait]
        impl Builder for Prebuilt {
            async fn connect(&mut self, _peers: PeerLayout) -> EngineResult<()> {
                Ok(())
            }
            async fn load(&mut self, _shard: ShardSpec) -> EngineResult<LoadStream> {
                Ok(Box::pin(futures::stream::empty()))
            }
            fn build(mut self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
                Ok(self.0.take().unwrap())
            }
        }

        let st = Arc::new(Mutex::new(StatefulState::default()));
        let e = stateful_engine(&st);
        let h = e.inflight_cancel().unwrap();
        {
            let mut s = st.lock().unwrap();
            s.pieces = pieces(&["one", " two", " three"]);
            // What Runner::interrupt does: signal the handle, nothing else.
            s.cancel_before = Some((1, h, TaskId::from("t-intr")));
        }
        let runner = Arc::new(cascadia_runner::Runner::new(Box::new(Prebuilt(Some(e)))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage(MODEL, "CPU"),
            )
            .await
            .unwrap();
        let prompt = || {
            cascadia_metrics::TOKENS_PROMPT_TOTAL
                .with_label_values(&[MODEL])
                .get()
        };
        let generated = || {
            cascadia_metrics::TOKENS_GENERATED_TOTAL
                .with_label_values(&[MODEL])
                .get()
        };
        let ttft = || {
            cascadia_metrics::GENERATION_TTFT_SECONDS
                .with_label_values(&[MODEL])
                .get_sample_count()
        };
        let (p0, g0, t0) = (prompt(), generated(), ttft());
        let mut stream = runner.generate_async(task("t-intr", 64)).await.unwrap();
        let mut last = None;
        while let Some(c) = stream.next().await {
            last = Some(c);
        }
        let last = last.expect("a final chunk");
        assert!(is_empty_cancelled(&last), "{last:?}");
        assert_eq!(last.n_tokens, None);
        // The mock counts the prompt "hello" as 1 token.
        assert_eq!(prompt() - p0, 1, "the prompt is booked");
        assert_eq!(generated() - g0, 0);
        assert_eq!(ttft() - t0, 0, "no TTFT sample");
    }

    #[test]
    fn stateful_cancel_before_begin_never_generates() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().pieces = pieces(&["a"]);
        let mut e = stateful_engine(&st);
        let h = e.inflight_cancel().unwrap();
        e.submit(task("t1", 64)).unwrap();
        // The runner signals the handle while the task is still queued.
        h.cancel(&TaskId::from("t1"));
        let out = e.step().unwrap();
        assert!(is_empty_cancelled(&out[0].1), "{:?}", out[0].1);
        let s = st.lock().unwrap();
        assert_eq!((s.polled_calls, s.plain_calls), (0, 0));
        drop(s);
        // end() ran: a next task begins clean.
        assert!(!h.begin(&TaskId::from("t2")));
        h.end();
    }

    #[test]
    fn stateful_engine_cancel_forgets_a_queued_task() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().pieces = pieces(&["a"]);
        let mut e = stateful_engine(&st);
        let h = e.inflight_cancel().unwrap();
        e.submit(task("t1", 64)).unwrap();
        // Runner order: signal the handle (an early entry), then Engine::cancel.
        h.cancel(&TaskId::from("t1"));
        e.cancel(&TaskId::from("t1"));
        // The early entry is gone: a resubmit of the same id runs.
        e.submit(task("t1", 64)).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out[0].1.text, "a");
        assert_eq!(out[0].1.finish_reason, Some(FinishReason::Stop));
    }

    #[test]
    fn stateful_stop_match_stops_keeps_the_match_and_logs() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().pieces = pieces(&["one", " two", " tw", "enty", " more", " more"]);
        let mut e = stateful_engine(&st);
        e.submit(stop_task("t1", 64, &["twenty"])).unwrap();
        let (out, logs) = capture_logs(|| e.step().unwrap());
        let c = &out[0].1;
        assert!(c.error.is_none(), "{c:?}");
        assert_eq!(c.text, "one two twenty");
        assert_eq!(c.finish_reason, Some(FinishReason::Stop));
        let s = st.lock().unwrap();
        assert_eq!(s.consumed, 4);
        assert_eq!(s.polls[3].2, PollAction::Stop);
        // Idempotent at the end flush.
        assert_eq!(s.polls.last().unwrap().2, PollAction::Stop);
        assert!(logs.contains("task stopped at stop string"), "{logs}");
        assert!(logs.contains("tokens=3"), "{logs}");
    }

    #[test]
    fn stateful_stop_check_off_runs_to_the_end() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().pieces = pieces(&["one", " twenty", " more"]);
        let mut e = stateful_engine_with(&st, |b| b.with_engine_stop_check(false));
        e.submit(stop_task("t1", 64, &["twenty"])).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out[0].1.text, "one twenty more");
        let s = st.lock().unwrap();
        assert_eq!(s.consumed, 3);
        assert!(s.polls.iter().all(|p| p.2 == PollAction::Running));
    }

    #[test]
    fn stateful_poll_panic_is_a_chunk_error() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        {
            let mut s = st.lock().unwrap();
            s.pieces = pieces(&["a", " b", " c"]);
            s.poll_panic_at = Some(1);
        }
        let mut e = stateful_engine(&st);
        let h = e.inflight_cancel().unwrap();
        e.submit(task("t1", 64)).unwrap();
        let out = e.step().unwrap();
        let c = &out[0].1;
        assert!(c.is_final);
        assert!(c.error.is_some(), "a poll panic must fail the task: {c:?}");
        assert!(c.text.is_empty());
        // end() ran on the error path too.
        assert!(!h.begin(&TaskId::from("t2")));
        h.end();
    }

    #[test]
    fn stateful_err_after_cancel_is_cancelled_not_an_error() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        let mut e = stateful_engine(&st);
        let h = e.inflight_cancel().unwrap();
        {
            let mut s = st.lock().unwrap();
            s.pieces = pieces(&["a", " b", " c"]);
            s.cancel_before = Some((1, h.clone(), TaskId::from("t1")));
            s.err_after_cancel = true;
        }
        e.submit(task("t1", 64)).unwrap();
        let (out, logs) = capture_logs(|| e.step().unwrap());
        assert!(is_empty_cancelled(&out[0].1), "{:?}", out[0].1);
        assert!(!h.cancelled());
        // The native error is not dropped: it is logged before the cancel.
        let warn = logs
            .lines()
            .position(|l| l.contains("generate failed after a cancel"));
        let info = logs.lines().position(|l| l.contains("task cancelled"));
        assert!(warn.is_some() && warn < info, "{logs}");
        let l = logs.lines().nth(warn.unwrap()).unwrap();
        assert!(l.contains("WARN") && l.contains("task=t1"), "{logs}");
        assert!(l.contains("mock: generate failed after cancel"), "{logs}");
    }

    #[test]
    fn stateful_without_stop_keeps_text_finish_and_counts() {
        for (max_tokens, want) in [(64u32, FinishReason::Stop), (3, FinishReason::Length)] {
            let st = Arc::new(Mutex::new(StatefulState::default()));
            st.lock().unwrap().pieces = pieces(&["alpha", " beta", " gamma"]);
            let mut e = stateful_engine(&st);
            e.submit(task("t1", max_tokens)).unwrap();
            let (out, logs) = capture_logs(|| e.step().unwrap());
            let c = &out[0].1;
            assert!(c.is_final && c.error.is_none(), "{c:?}");
            assert_eq!(c.text, "alpha beta gamma");
            assert_eq!(c.n_tokens, Some(3));
            // The mock's count of the prompt "hello".
            assert_eq!(c.prompt_tokens, Some(1));
            assert_eq!(c.finish_reason, Some(want), "max_tokens {max_tokens}");
            assert!(logs.contains("task done"), "{logs}");
            let s = st.lock().unwrap();
            assert_eq!((s.polled_calls, s.plain_calls), (1, 0));
            assert_eq!(s.last_cfg.as_ref().unwrap().max_new_tokens, max_tokens);
        }
    }

    /// A stop split over two tokens is found: the tail decode spans them.
    #[test]
    fn stateful_stop_across_a_token_boundary() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().pieces = pieces(&["a", " sto", "p!", " more"]);
        let mut e = stateful_engine(&st);
        e.submit(stop_task("t1", 64, &["stop"])).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out[0].1.text, "a stop!");
        assert_eq!(out[0].1.finish_reason, Some(FinishReason::Stop));
        let s = st.lock().unwrap();
        assert_eq!(s.consumed, 3);
        // The window covers the longest stop plus slack.
        assert_eq!(s.tail_tokens, [4 + 16]);
    }

    /// With nothing to match, the shim decodes nothing per token.
    #[test]
    fn stateful_tail_tokens_is_zero_without_an_active_stop_check() {
        let cases: [(&str, bool, Vec<&str>); 3] = [
            ("no stops", true, vec![]),
            ("only empty stops", true, vec![""]),
            ("check off", false, vec!["x"]),
        ];
        for (name, check, stops) in cases {
            let st = Arc::new(Mutex::new(StatefulState::default()));
            st.lock().unwrap().pieces = pieces(&["a", " x", " b"]);
            let mut e = stateful_engine_with(&st, |b| b.with_engine_stop_check(check));
            e.submit(stop_task("t1", 64, &stops)).unwrap();
            let out = e.step().unwrap();
            assert_eq!(out[0].1.text, "a x b", "{name}");
            let s = st.lock().unwrap();
            assert_eq!(s.tail_tokens, [0], "{name}");
            assert!(s.polls.iter().all(|p| p.0.is_empty()), "{name}");
        }
    }

    /// One stateful step over `toks` (one token per write) with `stops`, with the
    /// engine stop check on or off: (final chunk, writes consumed).
    fn run_stateful(prompt: &str, toks: &[&str], stops: &[&str], check: bool) -> (Chunk, usize) {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().pieces = pieces(toks);
        let mut e = stateful_engine_with(&st, |b| b.with_engine_stop_check(check));
        let mut t = stop_task("t1", 64, stops);
        t.prompt = prompt.into();
        e.submit(t).unwrap();
        let out = e.step().unwrap();
        let consumed = st.lock().unwrap().consumed;
        (out[0].1.clone(), consumed)
    }

    /// An empty prompt: step's strip_prefix + trim_start apply, and the
    /// leading "\n"s are not part of the answer. The engine must not stop on
    /// them: it returns the visible text, so the API cut gives "Hi",
    /// the same as with the check off.
    #[test]
    fn stateful_empty_prompt_does_not_stop_in_leading_whitespace() {
        let toks = ["\n", "\n", "Hi", "\n", "There"];
        let (on, consumed) = run_stateful("", &toks, &["\n"], true);
        let (off, _) = run_stateful("", &toks, &["\n"], false);
        assert_eq!(on.text, "Hi\nThere");
        assert_eq!(on.text, off.text);
        assert_eq!(on.finish_reason, off.finish_reason);
        assert_eq!(
            consumed,
            toks.len(),
            "not armed inside the window: no engine stop"
        );
    }

    /// The model repeats the prompt: the strip removes it, so a stop inside
    /// the echo must not end the generation. The answer is built on
    /// "There", the same as with the check off.
    #[test]
    fn stateful_stop_in_a_prompt_echo_keeps_the_visible_answer() {
        let toks = ["Hi", "\n", "There", "\n"];
        let (on, _) = run_stateful("Hi", &toks, &["\n"], true);
        let (off, _) = run_stateful("Hi", &toks, &["\n"], false);
        assert_eq!(on.text, "There\n");
        assert_eq!(on.text, off.text);
    }

    /// A chat-style prompt the output doesn't start with: no strip, so the
    /// check is armed from the first token.
    #[test]
    fn stateful_chat_prompt_arms_the_stop_at_once() {
        let (c, consumed) = run_stateful(
            "<|user|>count<|assistant|>",
            &["one", "\n", "two", "\n"],
            &["\n"],
            true,
        );
        assert_eq!(consumed, 2);
        assert_eq!(c.text, "one\n");
        assert_eq!(c.finish_reason, Some(FinishReason::Stop));
    }

    /// An echo longer than the window: the visible text starts after the
    /// window decode stopped being the whole text, so the check never arms
    /// (latency only; the answer equals the check-off run).
    #[test]
    fn stateful_a_long_echo_never_arms() {
        // Stop "x": window 1 + 16 = 17 tokens; the echo is 20.
        let echo: Vec<String> = (0..20).map(|i| format!("w{i} ")).collect();
        let prompt = echo.concat();
        let mut toks: Vec<&str> = echo.iter().map(String::as_str).collect();
        toks.extend(["x", " y", " x", " z"]);
        let (on, consumed) = run_stateful(&prompt, &toks, &["x"], true);
        let (off, _) = run_stateful(&prompt, &toks, &["x"], false);
        assert_eq!(consumed, toks.len());
        assert_eq!(on.text, "x y x z");
        assert_eq!(on.text, off.text);
    }

    /// The window is the last `tail_tokens` tokens, not the whole history:
    /// stop "x" asks for 1 + 16 = 17.
    #[test]
    fn stateful_tail_window_is_the_last_tail_tokens() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        let names: Vec<String> = (0..30).map(|i| format!(" p{i}")).collect();
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        st.lock().unwrap().pieces = pieces(&refs);
        let mut e = stateful_engine(&st);
        e.submit(stop_task("t1", 64, &["x"])).unwrap();
        e.step().unwrap();
        let s = st.lock().unwrap();
        assert_eq!(s.tail_tokens, [17]);
        assert_eq!(s.consumed, 30);
        let want: String = names[30 - 17..].concat();
        // The last write's tail (the end call after it is empty).
        assert_eq!(s.polls[29].0, want);
        assert_eq!(s.polls[29].1, 1);
        assert_eq!(s.polls[30], (String::new(), 0, PollAction::Running));
    }

    /// The stop-text invariant broken (a window decode that matched while the visible
    /// text doesn't hold the stop): keep the visible text,
    /// and say so in a warn the hardware check fails on.
    #[test]
    fn stateful_stop_missing_from_both_texts_keeps_visible_and_warns() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        {
            let mut s = st.lock().unwrap();
            s.pieces = pieces(&["  alpha", " beta", " gamma"]);
            s.tail_override = Some((1, "STOP".into()));
        }
        let mut e = stateful_engine(&st);
        // The default chat-style prompt: armed at once, no strip.
        e.submit(stop_task("t1", 64, &["STOP"])).unwrap();
        let (out, logs) = capture_logs(|| e.step().unwrap());
        assert_eq!(st.lock().unwrap().consumed, 2);
        assert_eq!(out[0].1.text, "  alpha beta");
        assert_eq!(out[0].1.finish_reason, Some(FinishReason::Stop));
        assert!(
            logs.contains("engine stopped on a stop the returned text lacks (stop-text invariant)"),
            "{logs}"
        );
    }

    /// A speculative round writes up to `num_assistant_tokens` + 1 ids at
    /// once, so the window grows by that much with a draft model or
    /// prompt-lookup on.
    #[test]
    fn stateful_tail_tokens_adds_the_round_with_draft_or_prompt_lookup() {
        type Configure = fn(OvGenaiBuilder) -> OvGenaiBuilder;
        let cases: [(&str, Configure, usize); 3] = [
            ("plain", |b| b, 4 + 16),
            ("draft k=7", |b| b.with_draft("/d", "CPU", 7), 4 + 16 + 8),
            // prompt-lookup proposes max(k, 5) candidates per round.
            ("prompt-lookup", |b| b.with_prompt_lookup(3), 4 + 16 + 6),
        ];
        for (name, configure, want) in cases {
            let st = Arc::new(Mutex::new(StatefulState::default()));
            st.lock().unwrap().pieces = pieces(&["a", " b"]);
            let mut e = stateful_engine_with(&st, configure);
            e.submit(stop_task("t1", 64, &["stop"])).unwrap();
            e.step().unwrap();
            assert_eq!(st.lock().unwrap().tail_tokens, [want], "{name}");
        }
    }

    /// One write carries a whole speculative round of 23 ids, with the stop
    /// at its start: the window without the round slack (6 + 16 = 22 ids)
    /// misses it, with the slack the engine stops on that write.
    #[test]
    fn stateful_stop_at_the_start_of_a_long_round_is_found() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        {
            let mut round = vec!["twenty".to_string()];
            round.extend(std::iter::repeat_n(" a".to_string(), 22));
            let mut s = st.lock().unwrap();
            s.writes = vec![vec!["one ".into()], round, vec![" more".into()]];
        }
        let mut e = stateful_engine_with(&st, |b| b.with_draft("/d", "CPU", 22));
        e.submit(stop_task("t1", 64, &["twenty"])).unwrap();
        let out = e.step().unwrap();
        let s = st.lock().unwrap();
        assert_eq!(s.polls[1].1, 23, "one write of 23 ids");
        assert_eq!(s.consumed, 2, "stopped on the long write");
        assert_eq!(s.polls[1].2, PollAction::Stop);
        assert_eq!(out[0].1.finish_reason, Some(FinishReason::Stop));
        assert!(out[0].1.text.starts_with("one twenty"));
    }

    /// A match on the last allowed token is `stop`, not `length`.
    #[test]
    fn stateful_stop_beats_length() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().pieces = pieces(&["a", " b", " stop", " x"]);
        let mut e = stateful_engine(&st);
        e.submit(stop_task("t1", 3, &["stop"])).unwrap();
        let out = e.step().unwrap();
        let c = &out[0].1;
        assert_eq!(c.text, "a b stop");
        assert_eq!(c.n_tokens, Some(3));
        assert_eq!(c.finish_reason, Some(FinishReason::Stop));
    }

    /// A panic inside step after begin still ends the handle's task.
    #[test]
    fn stateful_panic_in_step_still_ends_the_inflight_task() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().count_panics = true;
        let mut e = stateful_engine(&st);
        let h = e.inflight_cancel().unwrap();
        e.submit(task("t1", 64)).unwrap();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| e.step()));
        assert!(r.is_err(), "count_tokens panicked inside step");
        // t1 is not current: its cancel doesn't set the flag.
        h.cancel(&TaskId::from("t1"));
        assert!(!h.cancelled());
        // A new task begins clean and becomes current.
        assert!(!h.begin(&TaskId::from("t2")));
        h.cancel(&TaskId::from("t2"));
        assert!(h.cancelled());
        h.end();
    }

    #[test]
    fn stateful_warmup_uses_plain_generate() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        let mut e = stateful_engine(&st);
        e.warmup();
        let s = st.lock().unwrap();
        assert_eq!((s.plain_calls, s.polled_calls), (1, 0));
        assert_eq!(s.last_cfg.as_ref().unwrap().max_new_tokens, 4);
    }

    #[test]
    fn stateful_window_still_caps_max_new() {
        let st = Arc::new(Mutex::new(StatefulState::default()));
        st.lock().unwrap().pieces = pieces(&["x"]);
        let mut e = stateful_engine_with(&st, |b| b.with_context_window(Some(10)));
        // The mock counts 3 prompt tokens: 10 - 3 = 7 left.
        let mut t = task("t1", 4096);
        t.prompt = "a b c".into();
        e.submit(t).unwrap();
        e.step().unwrap();
        let s = st.lock().unwrap();
        assert_eq!(s.last_cfg.as_ref().unwrap().max_new_tokens, 7);
    }

    #[test]
    fn stateful_draft_and_prompt_lookup_builds_use_the_polled_seam() {
        type Configure = fn(OvGenaiBuilder) -> OvGenaiBuilder;
        let cases: [(&str, Configure); 2] = [
            ("draft", |b| b.with_draft("/d", "CPU", 5)),
            ("prompt-lookup", |b| b.with_prompt_lookup(3)),
        ];
        for (name, configure) in cases {
            let st = Arc::new(Mutex::new(StatefulState::default()));
            st.lock().unwrap().pieces = pieces(&["a", " stop", " b"]);
            let mut e = stateful_engine_with(&st, configure);
            assert!(e.inflight_cancel().is_some(), "{name}");
            e.submit(stop_task("t1", 64, &["stop"])).unwrap();
            let out = e.step().unwrap();
            assert_eq!(out[0].1.text, "a stop", "{name}");
            let s = st.lock().unwrap();
            assert_eq!(s.polled_calls, 1, "{name}");
            let cfg = s.last_cfg.as_ref().unwrap();
            match name {
                "draft" => assert_eq!(cfg.num_assistant_tokens, 5),
                _ => assert_eq!(cfg.max_ngram_size, 3),
            }
        }
    }
}
