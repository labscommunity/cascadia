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

use std::collections::{HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, RandomState};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use cascadia_engine::{Builder, Engine, EngineError, EngineResult, LoadStream};
use cascadia_metrics::UnenforcedReason;
use cascadia_ov_genai_shim::{
    clean_backend_message, CbFinish, CbHandle, CbPipeline, CbRead, CbSchedulerConfig, CbStatus,
    Error as OvError, GenConfig, GenResult, LlmPipeline, PluginConfig,
};
use cascadia_types::{
    Chunk, FinishReason, GenerationTask, GrammarKind, LoadProgress, PeerLayout, SamplingParams,
    ShardSpec, TaskId,
};
use futures::stream;
use tracing::{debug, info, warn};

use crate::decode_keep::tool_marker_ids;

/// GenAI 2026.5's `GenerationConfig::validate()` rejects more draft tokens per
/// round, at generate time; refuse them at load on every SDK instead (older ones
/// drafted that many, which never pays off). Only with a draft model: without
/// one `--spec-k` is ignored.
const MAX_SPECULATIVE_K: u32 = 100;

#[derive(Default)]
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
    pipe: Option<Box<dyn StatefulPipe>>,
    cb_pipe: Option<CbPipeline>,
    /// How `load` built the pipeline, kept so the engine can build it again.
    recipe: Option<PipelineRecipe>,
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
            pipe: None,
            cb_pipe: None,
            recipe: None,
        }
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

/// Which GenAI pipeline [`PipelineRecipe`] builds.
#[derive(Clone)]
enum PipelineKind {
    /// `ContinuousBatchingPipeline` with these scheduler knobs (`--cb`).
    Cb(CbSchedulerConfig),
    /// `VLMPipeline` for a VLM-layout export, served text-only.
    Vlm { prompt_lookup: bool },
    /// `LLMPipeline` with a draft model (speculative decoding).
    Draft { path: String, device: String },
    /// `LLMPipeline` with prompt lookup decoding.
    PromptLookup,
    /// Plain `LLMPipeline`.
    Plain,
}

/// Everything needed to build the engine's pipeline: `load` builds it from
/// this, and the engine keeps it to build the pipeline again (see
/// [`MAX_DISTINCT_SCHEMAS`]), since `build` consumes the builder.
#[derive(Clone)]
struct PipelineRecipe {
    model_path: String,
    device: String,
    plugin: PluginConfig,
    kind: PipelineKind,
    /// Draft-model and prompt-lookup pipelines get a `scheduler_config` with
    /// prefix caching off (see [`OvGenaiBuilder::disable_prefix_caching`]).
    disable_prefix_caching: bool,
    /// Gemma 4's tool-call marker ids, handed to every pipeline built from
    /// this recipe, a rebuilt one included (see [`install_keep_tokens`]).
    keep: Vec<(u32, String)>,
}

impl PipelineRecipe {
    /// The stateful pipeline. Not for [`PipelineKind::Cb`].
    fn build_stateful(&self) -> Result<LlmPipeline, OvError> {
        let (model, device, plugin) = (&self.model_path, &self.device, &self.plugin);
        let no_prefix_cache = self.disable_prefix_caching;
        match &self.kind {
            PipelineKind::Vlm { prompt_lookup } => LlmPipeline::vlm(
                model,
                device,
                *prompt_lookup,
                *prompt_lookup && no_prefix_cache,
                plugin,
            ),
            PipelineKind::Draft {
                path,
                device: draft_device,
            } => {
                LlmPipeline::with_draft(model, device, path, draft_device, no_prefix_cache, plugin)
            }
            PipelineKind::PromptLookup => {
                LlmPipeline::with_prompt_lookup(model, device, no_prefix_cache, plugin)
            }
            PipelineKind::Plain => LlmPipeline::new(model, device, plugin),
            PipelineKind::Cb(_) => Err(OvError::Native(
                "a continuous-batching recipe builds no stateful pipeline".into(),
            )),
        }
        .map(|pipe| self.with_keep_tokens(pipe))
    }

    /// `pipe`, just built from this recipe, told which tokens to keep.
    fn with_keep_tokens<P: KeepTokenSink>(&self, mut pipe: P) -> P {
        install_keep_tokens(&mut pipe, &self.keep);
        pipe
    }

    /// The continuous-batching pipeline. Only for [`PipelineKind::Cb`].
    fn build_cb(&self) -> Result<CbPipeline, OvError> {
        match &self.kind {
            PipelineKind::Cb(sched) => {
                CbPipeline::new(&self.model_path, &self.device, sched, &self.plugin)
            }
            _ => Err(OvError::Native(
                "a stateful recipe builds no continuous-batching pipeline".into(),
            )),
        }
        .map(|pipe| self.with_keep_tokens(pipe))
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
        let is_vlm_layout = model_dir.join("openvino_language_model.xml").exists()
            && !model_dir.join("openvino_model.xml").exists();
        let kind = if let Some(sched) = &self.continuous_batching {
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
            PipelineKind::Cb(sched.clone())
        } else if is_vlm_layout {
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
            PipelineKind::Vlm { prompt_lookup }
        } else if let Some(dpath) = &self.draft_model_path {
            progress.push(LoadProgress::message(format!(
                "loading draft model {dpath}"
            )));
            progress.push(LoadProgress::message(format!(
                "compiling LLMPipeline + draft on {}",
                self.device
            )));
            PipelineKind::Draft {
                path: dpath.clone(),
                device: self
                    .draft_device
                    .clone()
                    .unwrap_or_else(|| self.device.clone()),
            }
        } else if self.prompt_lookup_ngram > 0 {
            progress.push(LoadProgress::message(format!(
                "compiling LLMPipeline + prompt_lookup (n={}) on {}",
                self.prompt_lookup_ngram, self.device
            )));
            PipelineKind::PromptLookup
        } else {
            progress.push(LoadProgress::message(format!(
                "compiling LLMPipeline on {}",
                self.device
            )));
            PipelineKind::Plain
        };
        let recipe = PipelineRecipe {
            model_path: self.model_path.clone(),
            device: self.device.clone(),
            plugin,
            kind,
            disable_prefix_caching: self.disable_prefix_caching(),
            keep: tool_marker_keep_list(&model_dir),
        };
        if matches!(recipe.kind, PipelineKind::Cb(_)) {
            self.cb_pipe = Some(recipe.build_cb().map_err(map_ov_err)?);
        } else {
            self.pipe = Some(Box::new(recipe.build_stateful().map_err(map_ov_err)?));
        }
        progress.push(LoadProgress::ready());
        self.recipe = Some(recipe);
        Ok(Box::pin(stream::iter(progress)))
    }

    fn build(self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        let prompt_token_limit = match self.prompt_token_limit {
            0 => default_prompt_token_limit(&self.device, &self.model_path, &self.ov_properties),
            n => n,
        };
        let recipe = self.recipe.ok_or(EngineError::NotLoaded)?;
        let floor = rebuild_floor(std::env::var(REBUILD_FLOOR_ENV).ok().as_deref());
        let rebuild = RebuildState::new(Box::new(SystemClock::new()), floor);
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
            return Ok(Box::new(OvGenaiCbEngine {
                active: Vec::new(),
                pipe: Box::new(pipe),
                unusable: None,
                device: self.device,
                prompt_pretemplated: self.prompt_pretemplated,
                prompt_token_limit: cb_limit,
                batch_token_cap,
                next_request_id: 0,
                max_tokens_default: 256,
                idle_steps: 0,
                step_failures: 0,
                rebuild_failures: 0,
                suspect_failures: 0,
                blamed_in_run: HashMap::new(),
                canary_failed_in_run: false,
                structured_unavailable: None,
                ov_version: cascadia_ov_genai_shim::ov_version,
                quarantined: QuarantineSet::default(),
                strikes: StrikeSet::default(),
                compiled: QuarantineSet::default(),
                schema_keys: RandomState::new(),
                schema_budget: SchemaBudget::default(),
                build_pipe: Box::new(move || {
                    recipe.build_cb().map(|p| Box::new(p) as Box<dyn CbPipe>)
                }),
                rebuild,
                cut: Vec::new(),
            }));
        }
        let pipe = self.pipe.ok_or(EngineError::NotLoaded)?;
        Ok(Box::new(OvGenaiEngine {
            pipe,
            device: self.device,
            draft_model: self.draft_model_path.is_some(),
            speculative_k: self.speculative_k,
            prompt_lookup_ngram: self.prompt_lookup_ngram,
            prompt_pretemplated: self.prompt_pretemplated,
            prompt_token_limit,
            pending: Vec::new(),
            max_tokens_default: 256,
            context_window: self.context_window,
            structured_unavailable: None,
            ov_version: cascadia_ov_genai_shim::ov_version,
            schema_budget: SchemaBudget::default(),
            build_pipe: Box::new(move || {
                recipe
                    .build_stateful()
                    .map(|p| Box::new(p) as Box<dyn StatefulPipe>)
            }),
            rebuild,
        }))
    }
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

/// Gemma 4's tool-call markers in the model's `tokenizer.json`, as
/// `(id, text)`. Empty when the file is missing or unreadable, or the
/// vocabulary has no such markers, which leaves decoding exactly as before.
///
/// OpenVINO GenAI decodes with special tokens skipped, which erases these
/// markers and with them the call; the shim keeps the listed ids as text.
fn tool_marker_keep_list(model_dir: &Path) -> Vec<(u32, String)> {
    let path = model_dir.join("tokenizer.json");
    if !path.is_file() {
        debug!(
            path = %path.display(),
            "no tokenizer.json next to the model; a Gemma 4 model's tool-call markers are not kept"
        );
        return Vec::new();
    }
    match read_keep_list(&path) {
        Ok(keep) => keep,
        Err(e) => {
            warn!(path = %path.display(), error = %e, "tokenizer.json unreadable; tool-call markers are not kept");
            Vec::new()
        }
    }
}

/// [`tool_marker_keep_list`] from the file at `path`. A vocabulary whose
/// bytes lack the call-open marker has none to keep, so it is not parsed:
/// a load builds no tokenizer for a model that isn't Gemma 4.
fn read_keep_list(path: &Path) -> Result<Vec<(u32, String)>, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    if !crate::decode_keep::mentions_tool_markers(&bytes) {
        return Ok(Vec::new());
    }
    let tok = tokenizers::Tokenizer::from_bytes(&bytes).map_err(|e| e.to_string())?;
    Ok(tool_marker_ids(&tok))
}

/// A pipeline that can be told which token ids to keep as text when decoding.
trait KeepTokenSink {
    fn set_keep_tokens(&mut self, keep: &[(u32, String)]) -> Result<(), OvError>;
}

impl KeepTokenSink for LlmPipeline {
    fn set_keep_tokens(&mut self, keep: &[(u32, String)]) -> Result<(), OvError> {
        LlmPipeline::set_keep_tokens(self, keep)
    }
}

impl KeepTokenSink for CbPipeline {
    fn set_keep_tokens(&mut self, keep: &[(u32, String)]) -> Result<(), OvError> {
        CbPipeline::set_keep_tokens(self, keep)
    }
}

/// Hands a non-empty keep list to a freshly created pipeline, once. An empty
/// list never reaches the shim, so a model without the markers runs the
/// shim's unchanged decode. A refusal only costs the markers: the load goes on.
fn install_keep_tokens(pipe: &mut impl KeepTokenSink, keep: &[(u32, String)]) {
    if keep.is_empty() {
        return;
    }
    match pipe.set_keep_tokens(keep) {
        Ok(()) => info!(
            count = keep.len(),
            "keeping tool-call marker tokens when decoding"
        ),
        Err(e) => warn!(error = %e, "could not keep tool-call marker tokens; calls will not parse"),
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

/// The slice of [`LlmPipeline`] the stateful engine actually uses. As
/// [`CbPipe`], it exists so the engine (the schema budget's rebuild in
/// particular) is testable without OpenVINO.
trait StatefulPipe: Send {
    fn generate(&self, prompt: &str, cfg: &GenConfig) -> Result<GenResult, OvError>;
    fn count_tokens(&self, text: &str) -> Option<u32>;
    fn validate_json_schema(&self, schema: &str) -> Result<(), OvError>;
}

impl StatefulPipe for LlmPipeline {
    fn generate(&self, prompt: &str, cfg: &GenConfig) -> Result<GenResult, OvError> {
        LlmPipeline::generate(self, prompt, cfg)
    }
    fn count_tokens(&self, text: &str) -> Option<u32> {
        LlmPipeline::count_tokens(self, text)
    }
    fn validate_json_schema(&self, schema: &str) -> Result<(), OvError> {
        LlmPipeline::validate_json_schema(self, schema)
    }
}

/// The JSON schema `response_format: {"type":"json_object"}` maps to. It is
/// the server's own fixed schema, never a client's, so a failed batch is
/// never blamed on it: quarantining it would refuse every json_object
/// request.
const JSON_OBJECT_PROBE: &str = r#"{"type":"object","additionalProperties":true}"#;

/// Schema, prompt and token budget for the warmup structured-output probe.
/// The prompt does not ask for JSON and the schema allows exactly one
/// answer, so the expected output appears only when the constraint is
/// really applied. The answer is a handful of tokens; the rest of the budget
/// is room for the whitespace the grammar allows between them.
const PROBE_SCHEMA: &str = r#"{"type":"object","properties":{"k":{"const":"zq"}},"required":["k"],"additionalProperties":false}"#;
const PROBE_PROMPT: &str = "Say hello.";
const PROBE_MAX_TOKENS: u32 = 48;

/// Request id of the CB structured-output probe, and `- 1` of its retry (the
/// plain warmup uses `u64::MAX`); none can collide with the sequential
/// request-id counter.
const PROBE_REQUEST_ID: u64 = u64::MAX - 1;

/// How many schemas the CB engine remembers as having failed to compile.
const QUARANTINE_CAPACITY: usize = 256;
/// How long a schema that failed to compile is refused.
const QUARANTINE_TTL: Duration = Duration::from_secs(10 * 60);

/// The JSON schema a task's output must follow, if it carries one.
fn grammar_json_schema(task: &GenerationTask) -> Option<&str> {
    match &task.grammar {
        Some(g) => match g.kind {
            GrammarKind::JsonSchema => Some(g.body.as_str()),
        },
        None => None,
    }
}

/// The schema text GenAI is sent for `task`: the client's, with every
/// unbounded `integer` bounded to the `i64` range
/// ([`cascadia_grammar::bound_integers`]), since xgrammar, like llguidance,
/// allows an integer of any length and a small model in JSON mode can repeat
/// digits until max_tokens. Key order is kept. A schema that is not JSON, or
/// has nothing to bound, goes as the client wrote it. The schema budget and
/// quarantine still key on the client's text.
fn genai_json_schema(task: &GenerationTask) -> Option<String> {
    let schema = grammar_json_schema(task)?;
    let Ok(mut value) = serde_json::from_str::<serde_json::Value>(schema) else {
        return Some(schema.to_owned());
    };
    match cascadia_grammar::bound_integers(&mut value) {
        0 => Some(schema.to_owned()),
        n if n > GENAI_MAX_BOUNDED_INTEGERS => {
            tracing::warn!(
                integers = n,
                "response_format integer length not bounded: the schema has more than \
                 {GENAI_MAX_BOUNDED_INTEGERS} integers to bound"
            );
            Some(schema.to_owned())
        }
        _ => Some(value.to_string()),
    }
}

/// Most integers [`genai_json_schema`] bounds in one schema. xgrammar
/// compiles each bounded integer's range on its own (the xgrammar guard
/// prices that, per digit of the bounds); the cap keeps the compile the
/// bounds add small: 1000 required ones took 1.37 s against 0.10 s
/// unbounded, 200 took 0.17 s against 0.02 s (xgrammar 0.1.31, Qwen2.5
/// tokenizer, one thread). Past this the schema goes as the client wrote it,
/// as the llguidance engines do for a schema with too many integers.
const GENAI_MAX_BOUNDED_INTEGERS: usize = 256;

/// The message inside a shim error, without the shim's own prefix.
fn ov_message(err: OvError) -> String {
    match err {
        OvError::Native(m) => m,
        other => other.to_string(),
    }
}

/// What submit does with a task's output constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GrammarVerdict {
    /// The task has no constraint.
    None,
    /// The constraint is applied.
    Apply,
    /// A best-effort constraint this engine can't apply: the task runs
    /// without it.
    Drop(UnenforcedReason),
}

/// Submit-time check of a task's output constraint: refuse it when this model
/// cannot do structured output, when xgrammar would take too long to compile
/// the schema (it compiles inside the request with no time limit, and a
/// worker stuck in a minutes-long compile answers nothing else), or when the
/// schema does not compile. A best-effort constraint is dropped instead of
/// refused in each of these cases. Tasks without a grammar pass straight through.
fn check_grammar(
    task: &GenerationTask,
    unavailable: Option<&(UnenforcedReason, String)>,
    validate: impl FnOnce(&str) -> Result<(), OvError>,
) -> EngineResult<GrammarVerdict> {
    // The text GenAI will compile: priced and validated as sent.
    let Some(schema) = genai_json_schema(task) else {
        return Ok(GrammarVerdict::None);
    };
    let schema = schema.as_str();
    let best_effort = task.grammar.as_ref().is_some_and(|g| g.best_effort);
    if let Some((reason, text)) = unavailable {
        if best_effort {
            return Ok(GrammarVerdict::Drop(*reason));
        }
        return Err(EngineError::InvalidConfig(format!(
            "structured output is not available for this model: {text}"
        )));
    }
    // A schema that is not JSON is left to `validate` to report. (One nested
    // deeper than serde_json's limit of 128 can't be: the API parses each
    // request body with that limit.)
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(schema) {
        if let Some(msg) = cascadia_grammar::xgrammar_cost_error(&value) {
            if best_effort {
                // A best-effort grammar (a forced tool call's) runs
                // unconstrained rather than turn into a 400.
                info!(task = %task.task_id, reason = %msg, "dropping a best-effort schema");
                let reason = if msg.starts_with("xgrammar would reject") {
                    UnenforcedReason::SchemaRejected
                } else {
                    UnenforcedReason::TooComplex
                };
                return Ok(GrammarVerdict::Drop(reason));
            }
            return Err(EngineError::InvalidConfig(format!(
                "response_format json_schema: {msg}"
            )));
        }
    }
    match validate(schema) {
        Ok(()) => Ok(GrammarVerdict::Apply),
        Err(err) if best_effort => {
            info!(
                task = %task.task_id,
                error = %clean_backend_message(&ov_message(err)),
                "the backend refused a best-effort schema"
            );
            Ok(GrammarVerdict::Drop(UnenforcedReason::SchemaRejected))
        }
        Err(err) => Err(EngineError::InvalidConfig(format!(
            "response_format json_schema: {}",
            client_message(err, "schema validation failed")
        ))),
    }
}

/// [`check_grammar`] at submit, for both pipelines: a dropped best-effort
/// constraint is removed from the task (logged and counted) before the task
/// is stored, so nothing downstream sees it.
fn admit_grammar(
    task: &mut GenerationTask,
    unavailable: Option<&(UnenforcedReason, String)>,
    validate: impl FnOnce(&str) -> Result<(), OvError>,
) -> EngineResult<()> {
    if let GrammarVerdict::Drop(reason) = check_grammar(task, unavailable, validate)? {
        crate::structured::drop_best_effort_grammar(task, reason);
    }
    Ok(())
}

/// The one line of a shim error a client may see: the backend's raw text,
/// logged here in full, reduced by [`clean_backend_message`].
fn client_message(err: OvError, what: &str) -> String {
    let raw = ov_message(err);
    let clean = clean_backend_message(&raw);
    if clean != raw {
        warn!(raw = %raw, "{what}");
    }
    clean
}

/// What a client of a failed CB step is told when its own schema is not
/// blamed for it. Carries no backend text: that text can name another
/// client's schema.
const CB_BATCH_FAILED: &str =
    "cb step failed: the batch this request ran in failed; retry the request";

/// What a client of a failed CB step is told when its schema is one of
/// several that may have caused it (the backend's reason may come from
/// another of them, so it is not passed on), or is the one suspect but the
/// reason does not read as a grammar error.
const CB_BATCH_SCHEMA_SUSPECT: &str =
    "cb step failed: a schema in this batch may have caused it; retry the request";

/// What the client of a failed CB step whose schema is the one blamed for
/// it is told when the reason reads as a grammar error: the backend's raw
/// text (logged in full by the caller) can carry build paths, so it is
/// reduced by [`clean_backend_message`].
fn step_failure_message(err: &OvError) -> String {
    let detail = match err {
        OvError::Native(m) => clean_backend_message(m),
        other => other.to_string(),
    };
    format!("cb step failed: {detail}")
}

/// The probe schema's one answer, without whitespace.
const PROBE_ANSWER: &str = r#"{"k":"zq"}"#;

/// `text` with the whitespace outside JSON strings removed.
fn strip_json_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let (mut in_string, mut escaped) = (false, false);
    for c in text.chars() {
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
        } else if c == '"' {
            in_string = true;
            out.push(c);
        } else if !matches!(c, ' ' | '\t' | '\n' | '\r') {
            out.push(c);
        }
    }
    out
}

/// Decide the warmup structured-output probe. `None` means available: the
/// trimmed output is exactly the probe schema's one answer `{"k":"zq"}`, or
/// it is empty or a proper prefix of that answer (the grammar allows
/// whitespace between tokens, so the budget can end before the object is
/// complete: inconclusive, not a failure). `Some(reason)` means unavailable;
/// an error's text is cleaned for clients.
fn probe_verdict(r: Result<String, OvError>) -> Option<String> {
    match r {
        Ok(text) => {
            let t = text.trim();
            if t.is_empty() {
                info!("structured output probe inconclusive: no output within the token budget");
                return None;
            }
            let compact = strip_json_whitespace(t);
            if compact.len() < PROBE_ANSWER.len() && PROBE_ANSWER.starts_with(&compact) {
                info!(
                    output = %t,
                    "structured output probe inconclusive: the token budget ended inside the answer"
                );
                return None;
            }
            let want = serde_json::json!({"k": "zq"});
            if serde_json::from_str::<serde_json::Value>(t).is_ok_and(|v| v == want) {
                None
            } else {
                let head: String = t.chars().take(40).collect();
                Some(format!("the output constraint was not applied: {head}"))
            }
        }
        Err(err) => Some(client_message(err, "structured output probe failed")),
    }
}

/// Run the probe, and once more if it fails: one failed generation at
/// startup is not enough to turn structured output off for the run.
fn probe_with_retry(mut run: impl FnMut() -> Result<String, OvError>) -> Result<String, OvError> {
    match run() {
        Err(err) => {
            warn!(error = %err, "structured output probe failed; retrying once");
            run()
        }
        ok => ok,
    }
}

/// Whether a GenAI runtime build string (`2026.4.1.0-3408-…`) is older than
/// 2026.4. `None` when it does not start with `<major>.<minor>`.
fn runtime_older_than_2026_4(build: &str) -> Option<bool> {
    let head = build.split('-').next()?;
    let mut parts = head.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next()?.parse().ok()?;
    Some((major, minor) < (2026, 4))
}

/// Why structured output cannot run on this engine, decided without running
/// the warmup probe: a GenAI runtime older than 2026.4 (see
/// [`version_gate`]), an NPU device (see [`npu_gate`]) or a draft model (see
/// [`draft_model_gate`]). `None` means run the probe.
fn structured_gate(
    device: &str,
    draft_model: bool,
    version: Result<cascadia_ov_genai_shim::OvVersion, OvError>,
) -> Option<(UnenforcedReason, String)> {
    version_gate(version)
        .map(|m| (UnenforcedReason::GenaiVersion, m))
        .or_else(|| npu_gate(device).map(|m| (UnenforcedReason::Npu, m)))
        .or_else(|| draft_model_gate(draft_model).map(|m| (UnenforcedReason::DraftModel, m)))
}

/// True when `device` is an NPU or lists one: `NPU`, `NPU.0`, or a
/// `HETERO:`/`AUTO:`/`MULTI:` list such as `HETERO:GPU,NPU`. Case-insensitive.
fn uses_npu(device: &str) -> bool {
    let list = device.split_once(':').map_or(device, |(_, list)| list);
    list.split(',')
        .any(|d| d.trim().to_ascii_uppercase().starts_with("NPU"))
}

/// Why structured output cannot run on an NPU device. On GenAI 2026.4.1 the
/// NPU pipeline lets tokens the grammar forbids through: a `json_object`
/// request returned raw newlines inside strings (invalid JSON, finish
/// `stop`) where the same model on GPU returned valid JSON. A probe can pass
/// by luck, so the device is refused outright.
fn npu_gate(device: &str) -> Option<String> {
    uses_npu(device).then(|| {
        "not reliable on NPU with this OpenVINO GenAI version (the output \
         constraint is not fully applied); use GPU or CPU for response_format"
            .to_owned()
    })
}

/// Why structured output cannot run on a stateful pipeline with a draft
/// model, without trying it. On GenAI 2026.4.1 a draft model's proposals
/// reach the grammar with token ids outside the main model's vocabulary
/// (xgrammar logs "token id ... is out of range") and the constrained output
/// can loop on whitespace to the token cap, while the same request without
/// the draft passes. A probe can pass by luck, so the pairing is refused
/// outright. Prompt lookup proposes tokens from the prompt itself and keeps
/// the probe. `None` (run the probe) without a draft model.
fn draft_model_gate(draft_model: bool) -> Option<String> {
    draft_model.then(|| {
        "not supported with a draft model (speculative decoding); \
         run without --draft-model for response_format"
            .to_owned()
    })
}

/// Where an engine reads the loaded GenAI runtime's version at warmup:
/// [`cascadia_ov_genai_shim::ov_version`] in every real engine; tests pin a
/// fixed version so the verdict doesn't depend on the host's runtime.
type OvVersionSource = fn() -> Result<cascadia_ov_genai_shim::OvVersion, OvError>;

/// Why structured output cannot run on the loaded GenAI runtime, without
/// trying it: an output constraint on GenAI older than 2026.4 crashes the
/// process. `None` (run the probe) when the version is newer or unknown.
fn version_gate(v: Result<cascadia_ov_genai_shim::OvVersion, OvError>) -> Option<String> {
    let v = v.ok()?;
    runtime_older_than_2026_4(&v.runtime_genai)?.then(|| {
        format!(
            "needs OpenVINO GenAI 2026.4 or newer; this runtime is {}",
            v.runtime_genai
        )
    })
}

/// Whether a backend error reads as a grammar or schema compile error.
fn looks_like_grammar_error(raw: &str) -> bool {
    let raw = raw.to_ascii_lowercase();
    ["grammar", "json schema", "json_schema"]
        .iter()
        .any(|k| raw.contains(k))
}

/// The final chunk for a stateful `generate` that failed. When the request
/// carries a client's schema and the backend's error reads as a grammar or
/// schema error (the grammar is compiled inside `generate`), it is refused
/// as an invalid request with the backend's cleaned message. Any other error
/// (a device error, resource exhaustion), the server's own `json_object`
/// schema and requests without a schema keep the plain failure.
fn generate_failure_chunk(task: &GenerationTask, err: OvError, resource: bool) -> Chunk {
    let client_schema = grammar_json_schema(task).is_some_and(|s| s != JSON_OBJECT_PROBE);
    let grammar_error = match &err {
        OvError::Native(raw) => looks_like_grammar_error(raw),
        _ => false,
    };
    if client_schema && grammar_error && !resource {
        Chunk::rejected(
            task.task_id.clone(),
            format!(
                "response_format json_schema: {}",
                client_message(err, "generate failed with a schema")
            ),
        )
    } else {
        Chunk::error(task.task_id.clone(), err.to_string())
    }
}

/// Log the probe's outcome and turn it into the engine's
/// `structured_unavailable` value.
fn record_probe(verdict: Option<(UnenforcedReason, String)>) -> Option<(UnenforcedReason, String)> {
    match &verdict {
        Some((_, reason)) => warn!(
            reason = %reason,
            "structured output (response_format) unavailable for this model"
        ),
        None => info!("structured output available"),
    }
    verdict
}

/// A set of schemas (by body hash): those that recently failed to compile on
/// the CB pipeline, or those that recently compiled. Bounded and
/// time-limited: the oldest entry is dropped past capacity, and an entry
/// stops counting after [`QUARANTINE_TTL`].
#[derive(Default)]
struct QuarantineSet {
    order: VecDeque<(u64, Instant)>,
    members: HashSet<u64>,
}

impl QuarantineSet {
    fn prune(&mut self, now: Instant) {
        // Entries are only ever appended with a non-decreasing time, so the
        // expired ones are all at the front.
        while let Some(&(h, at)) = self.order.front() {
            if now.saturating_duration_since(at) < QUARANTINE_TTL {
                break;
            }
            self.order.pop_front();
            self.members.remove(&h);
        }
    }

    fn contains(&mut self, h: u64, now: Instant) -> bool {
        self.prune(now);
        self.members.contains(&h)
    }

    fn insert(&mut self, h: u64, now: Instant) {
        self.prune(now);
        if self.members.contains(&h) {
            return;
        }
        if self.order.len() >= QUARANTINE_CAPACITY {
            if let Some((old, _)) = self.order.pop_front() {
                self.members.remove(&old);
            }
        }
        self.order.push_back((h, now));
        self.members.insert(h);
    }

    fn remove(&mut self, h: u64) {
        if self.members.remove(&h) {
            self.order.retain(|&(m, _)| m != h);
        }
    }

    /// Insert `h`, or restart its time if it is already in.
    fn refresh(&mut self, h: u64, now: Instant) {
        self.remove(h);
        self.insert(h, now);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.order.len()
    }
}

/// Strikes against schemas (by body hash) that were among several new
/// schemas in a failed CB step, so no single one could be blamed. Bounded
/// like [`QuarantineSet`]: an entry lapses [`QUARANTINE_TTL`] after its last
/// strike, and past [`QUARANTINE_CAPACITY`] the stalest one is dropped.
#[derive(Default)]
struct StrikeSet {
    strikes: HashMap<u64, (u32, Instant)>,
}

impl StrikeSet {
    /// Record a strike against `h`; returns its strikes within the window.
    fn strike(&mut self, h: u64, now: Instant) -> u32 {
        self.strikes
            .retain(|_, (_, at)| now.saturating_duration_since(*at) < QUARANTINE_TTL);
        if !self.strikes.contains_key(&h) && self.strikes.len() >= QUARANTINE_CAPACITY {
            if let Some(oldest) = self
                .strikes
                .iter()
                .min_by_key(|(_, (_, at))| *at)
                .map(|(k, _)| *k)
            {
                self.strikes.remove(&oldest);
            }
        }
        let entry = self.strikes.entry(h).or_insert((0, now));
        entry.0 += 1;
        entry.1 = now;
        entry.0
    }

    /// Drop the strikes against `h`.
    fn clear(&mut self, h: u64) {
        self.strikes.remove(&h);
    }

    /// Take back `n` of the strikes against `h`; the entry goes when none
    /// are left.
    fn take_back(&mut self, h: u64, n: u32) {
        if let Some((count, _)) = self.strikes.get_mut(&h) {
            *count = count.saturating_sub(n);
            if *count == 0 {
                self.strikes.remove(&h);
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.strikes.len()
    }
}

/// Strikes at which a schema seen in several shared failed steps is
/// quarantined.
const QUARANTINE_STRIKES: u32 = 2;

/// Most distinct `response_format` schemas one pipeline lets through to
/// GenAI. Its xgrammar backend keeps every compiled grammar for the
/// pipeline's life, with no size limit and no way to evict one: measured on
/// an Arc 140V GPU with Qwen3-8B (worker host memory), about 3.4 MB for a
/// small schema and about 30 MB for one with long strings, so a client
/// sending ever-new schemas would grow the worker until it runs out of
/// memory. 64 of them is about 0.2–1.9 GB. Dropping the pipeline frees
/// them, so once the budget is full and a new schema is refused, the engine
/// rebuilds the pipeline (see [`RebuildState`]).
const MAX_DISTINCT_SCHEMAS: usize = 64;

/// The distinct schemas let through to GenAI since the pipeline was built
/// (their text, at most 64 of the API's 64 KiB): past
/// [`MAX_DISTINCT_SCHEMAS`] a new one is refused, one already let through
/// still runs (GenAI compiles it from its cache). A rebuilt pipeline starts
/// a new budget.
#[derive(Default)]
struct SchemaBudget {
    seen: HashSet<String>,
    /// New schemas refused since the budget filled.
    refused: u64,
    /// Times the budget-full warning was logged: once per pipeline.
    full_warnings: u32,
}

/// [`SchemaBudget::check`] refused a new schema: the budget is full.
#[derive(Debug, PartialEq, Eq)]
struct BudgetFull;

/// The schema [`SchemaBudget`] counts for `task`: a client's. json_object's
/// fixed schema is one grammar per pipeline, compiled once, so it neither
/// takes a slot nor is ever refused (the budget bounds the client schemas'
/// grammars, plus that one).
fn counted_schema(task: &GenerationTask) -> Option<&str> {
    grammar_json_schema(task).filter(|s| *s != JSON_OBJECT_PROBE)
}

impl SchemaBudget {
    /// Refuses `task` when its schema is new and the budget is full, and
    /// counts the refusal. Checked before the request is handed to GenAI;
    /// [`Self::record`] counts it once GenAI has taken it. The first refusal
    /// is logged at WARN (once per pipeline), each one at DEBUG with the
    /// running count. The caller answers the refusal with
    /// [`budget_full_error`].
    fn check(&mut self, task: &GenerationTask) -> Result<(), BudgetFull> {
        if self.has_room(task) {
            return Ok(());
        }
        self.refused += 1;
        if self.full_warnings == 0 {
            self.full_warnings += 1;
            tracing::warn!(
                distinct = self.seen.len(),
                limit = MAX_DISTINCT_SCHEMAS,
                "ov-genai: the response_format schema budget is full: new schemas are refused \
                 until the pipeline is rebuilt (GenAI keeps every compiled grammar for the \
                 pipeline's life); schemas already served keep working. Further refusals are \
                 logged at debug"
            );
        }
        tracing::debug!(
            refused = self.refused,
            limit = MAX_DISTINCT_SCHEMAS,
            "ov-genai: refused a new response_format schema: the schema budget is full"
        );
        Err(BudgetFull)
    }

    /// True when `task` can go to GenAI as far as the budget goes: it has no
    /// counted schema (none, or json_object's), its schema was let through
    /// already, or there is a slot left.
    fn has_room(&self, task: &GenerationTask) -> bool {
        counted_schema(task)
            .is_none_or(|s| self.seen.contains(s) || self.seen.len() < MAX_DISTINCT_SCHEMAS)
    }

    /// [`Self::check`] at submit. While no rebuild may start for it
    /// (`may_rebuild` false: [`REBUILD_FLOOR`] holds, or a CB engine has
    /// requests in flight and would need a drain), a best-effort grammar
    /// (a forced tool call's) the budget has no room for is dropped (counted
    /// as `too_complex`: the closest reason, as the schema is over a limit of
    /// this worker's, not refused by the backend and not a passing load) and
    /// the task runs unconstrained; a strict one gets the refusal. A drop is
    /// not a refusal: it neither counts in `refused` nor logs the budget-full
    /// warning. When a rebuild may start, a best-effort grammar is refused
    /// like a strict one, so it triggers the rebuild (see
    /// [`after_best_effort_rebuild`]). Run before [`Self::record`], which then
    /// counts nothing for a dropped grammar.
    fn admit(&mut self, task: &mut GenerationTask, may_rebuild: bool) -> Result<(), BudgetFull> {
        if !may_rebuild
            && !self.has_room(task)
            && crate::structured::drop_best_effort_grammar(task, UnenforcedReason::TooComplex)
        {
            return Ok(());
        }
        self.check(task)
    }

    /// How many distinct schemas have been let through.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.seen.len()
    }

    /// Counts `task`'s schema as let through to GenAI.
    fn record(&mut self, task: &GenerationTask) {
        if let Some(schema) = counted_schema(task) {
            if !self.seen.contains(schema) {
                self.seen.insert(schema.to_owned());
            }
        }
    }
}

/// How long a pipeline serves before the schema budget may rebuild it: at
/// most one rebuild per this long (plus jitter), counted from when the
/// pipeline was built. A rebuild reloads the model (about 6.5 s for a 1.5B
/// model on a laptop CPU, 34 s on a 2-vCPU VM), so a client sending ever-new
/// schemas costs the other clients at most that once per floor.
const REBUILD_FLOOR: Duration = Duration::from_secs(10 * 60);

/// Overrides [`REBUILD_FLOOR`] in whole seconds, at least
/// [`REBUILD_FLOOR_MIN`]: a longer floor makes a client sending ever-new
/// schemas cost fewer reloads, a shorter one lets a test drive many rebuilds.
const REBUILD_FLOOR_ENV: &str = "CASCADIA_OV_GENAI_REBUILD_FLOOR_SECS";

/// The shortest floor [`REBUILD_FLOOR_ENV`] may set.
const REBUILD_FLOOR_MIN: Duration = Duration::from_secs(60);

/// The longest floor [`REBUILD_FLOOR_ENV`] may set: a week, so the floor
/// added to the clock can never overflow it.
const REBUILD_FLOOR_MAX: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// The rebuild floor for a raw [`REBUILD_FLOOR_ENV`] value: the default
/// when unset, empty or not a whole number of seconds, and between
/// [`REBUILD_FLOOR_MIN`] and [`REBUILD_FLOOR_MAX`].
fn rebuild_floor(raw: Option<&str>) -> Duration {
    let Some(raw) = raw.map(str::trim).filter(|r| !r.is_empty()) else {
        return REBUILD_FLOOR;
    };
    match raw.parse::<u64>() {
        Ok(secs) if Duration::from_secs(secs) > REBUILD_FLOOR_MAX => {
            warn!(
                value = secs,
                max_s = REBUILD_FLOOR_MAX.as_secs(),
                "{REBUILD_FLOOR_ENV} is above the maximum; using the maximum"
            );
            REBUILD_FLOOR_MAX
        }
        Ok(secs) if Duration::from_secs(secs) >= REBUILD_FLOOR_MIN => Duration::from_secs(secs),
        Ok(secs) => {
            warn!(
                value = secs,
                min_s = REBUILD_FLOOR_MIN.as_secs(),
                "{REBUILD_FLOOR_ENV} is below the minimum; using the minimum"
            );
            REBUILD_FLOOR_MIN
        }
        // One or more digits but too big for u64: a whole number above the
        // maximum. A bare sign has no digits and falls through to the default.
        Err(_)
            if {
                let digits = raw.strip_prefix('+').unwrap_or(raw);
                !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
            } =>
        {
            warn!(
                value = raw,
                max_s = REBUILD_FLOOR_MAX.as_secs(),
                "{REBUILD_FLOOR_ENV} is above the maximum; using the maximum"
            );
            REBUILD_FLOOR_MAX
        }
        Err(_) => {
            warn!(
                value = raw,
                default_s = REBUILD_FLOOR.as_secs(),
                "{REBUILD_FLOOR_ENV} is not a whole number of seconds; using the default"
            );
            REBUILD_FLOOR
        }
    }
}

/// "10 minutes", "1 minute", "90 s": a floor as a client reads it.
fn floor_text(floor: Duration) -> String {
    let secs = floor.as_secs();
    match (secs % 60, secs / 60) {
        (0, 1) => "1 minute".to_owned(),
        (0, m) => format!("{m} minutes"),
        _ => format!("{secs} s"),
    }
}

/// Most random time added to [`REBUILD_FLOOR`], drawn for each pipeline, so
/// workers whose budgets filled together do not all rebuild together.
const REBUILD_JITTER_MAX: Duration = Duration::from_secs(60);

/// Longest the CB engine waits for the requests in flight to finish before
/// a rebuild. It admits nothing meanwhile (a retryable
/// [`EngineError::Unavailable`]); those still running at the cap fail with
/// the retryable [`cascadia_engine::PIPELINE_REBUILD_INTERRUPTED`]. The API
/// keeps both out of its readiness latch.
const REBUILD_DRAIN_CAP: Duration = Duration::from_secs(15);

/// What a client of a refused new schema learns about the rebuild that
/// clears the budget.
enum RebuildNote {
    /// The pipeline was rebuilt during this request, and the schemas still
    /// queued filled the new budget at once.
    Rebuilt,
    /// The CB engine rebuilds once the requests in flight finish.
    AfterDrain,
    /// The rebuild floor (`floor`) holds: no rebuild may start for `wait`.
    Wait { wait: Duration, floor: Duration },
}

/// The 400 for a new schema refused by a full [`SchemaBudget`]. Starts with
/// "structured output is not available for this model": a node routes the
/// refusal by that prefix.
fn budget_full_error(note: RebuildNote) -> EngineError {
    let next = match note {
        RebuildNote::Rebuilt => "the worker has just rebuilt its pipeline to clear the limit, \
             and the requests waiting their turn filled it again; retry the request once they \
             finish"
            .to_owned(),
        RebuildNote::AfterDrain => format!(
            "the worker rebuilds its pipeline to clear the limit once the requests in flight \
             finish (within {} s); retry the request after that",
            REBUILD_DRAIN_CAP.as_secs()
        ),
        RebuildNote::Wait { wait, floor } => format!(
            "the worker rebuilds its pipeline to clear the limit at most once every {}; \
             the next rebuild can start in {} s, on the first new schema after that",
            floor_text(floor),
            wait.as_secs() + u64::from(wait.subsec_nanos() > 0),
        ),
    };
    EngineError::InvalidConfig(format!(
        "structured output is not available for this model: this worker has reached its \
         limit of {MAX_DISTINCT_SCHEMAS} distinct response_format schemas per pipeline (GenAI \
         keeps each compiled grammar for the pipeline's life); schemas it has already served \
         keep working, and {next}"
    ))
}

/// `task` carries a best-effort grammar (a forced tool call's).
fn is_best_effort(task: &GenerationTask) -> bool {
    task.grammar.as_ref().is_some_and(|g| g.best_effort)
}

/// A best-effort grammar whose refusal by a full budget rebuilt the
/// pipeline: it runs on the new pipeline, constrained, unless the rebuilt
/// pipeline failed its structured-output check (`unavailable`), or the new
/// `budget` is full already (the stateful rebuild counts the queued tasks'
/// schemas against it), when it is dropped for that reason. Never refused,
/// and never recorded past the budget's limit.
fn after_best_effort_rebuild(
    task: &mut GenerationTask,
    unavailable: Option<&(UnenforcedReason, String)>,
    budget: &SchemaBudget,
) {
    if let Some((why, _)) = unavailable {
        crate::structured::drop_best_effort_grammar(task, *why);
    } else if !budget.has_room(task) {
        crate::structured::drop_best_effort_grammar(task, UnenforcedReason::TooComplex);
    }
    debug_assert!(budget.has_room(task));
}

/// The time source of the rebuild schedule. Injectable so the floor, its
/// jitter and the CB drain cap are testable without waiting.
trait RebuildClock: Send {
    fn now(&self) -> Instant;
    /// A random duration in `0..=max`.
    fn jitter(&mut self, max: Duration) -> Duration;
}

/// The real clock, with jitter drawn from a randomly keyed hash.
struct SystemClock {
    keys: RandomState,
    draws: u64,
}

impl SystemClock {
    fn new() -> Self {
        Self {
            keys: RandomState::new(),
            draws: 0,
        }
    }
}

impl RebuildClock for SystemClock {
    fn now(&self) -> Instant {
        Instant::now()
    }
    fn jitter(&mut self, max: Duration) -> Duration {
        self.draws += 1;
        let span = u64::try_from(max.as_millis()).unwrap_or(u64::MAX);
        Duration::from_millis(self.keys.hash_one(self.draws) % span.saturating_add(1))
    }
}

/// Builds the pipeline again from the builder's [`PipelineRecipe`].
type Rebuild<P> = Box<dyn FnMut() -> Result<Box<P>, OvError> + Send>;

/// When an engine may rebuild its pipeline to clear a full [`SchemaBudget`],
/// and how its rebuilds went. Shared by both engines; each runs the rebuild
/// itself, at a point where nothing is in flight.
struct RebuildState {
    clock: Box<dyn RebuildClock>,
    /// The rebuild floor: [`REBUILD_FLOOR`] unless [`REBUILD_FLOOR_ENV`]
    /// sets it.
    floor: Duration,
    /// No rebuild starts before this: when the pipeline was built, plus
    /// `floor` and up to [`REBUILD_JITTER_MAX`].
    not_before: Instant,
    /// CB only: since when the engine admits nothing, draining for a rebuild.
    draining_since: Option<Instant>,
    /// Rebuilds done. Engine-local, like [`SchemaBudget::refused`]: logged on
    /// each rebuild.
    rebuilds: u64,
    /// Set when a rebuild failed: the engine has no pipeline and refuses
    /// every request with this until the worker restarts.
    failed: Option<String>,
}

impl RebuildState {
    fn new(mut clock: Box<dyn RebuildClock>, floor: Duration) -> Self {
        let not_before = clock.now() + floor + clock.jitter(REBUILD_JITTER_MAX);
        Self {
            clock,
            floor,
            not_before,
            draining_since: None,
            rebuilds: 0,
            failed: None,
        }
    }

    /// How long until a rebuild may start; `None` when one may start now.
    fn wait(&self) -> Option<Duration> {
        let now = self.clock.now();
        (now < self.not_before).then(|| self.not_before - now)
    }

    /// A new pipeline was built: count it, and start its floor.
    fn rebuilt(&mut self) {
        self.rebuilds += 1;
        self.not_before = self.clock.now() + self.floor + self.clock.jitter(REBUILD_JITTER_MAX);
    }

    /// The error every request gets once a rebuild failed: a 5xx, so the
    /// API's readiness (`/health`) reports the worker degraded from the
    /// first one on, and nothing ever succeeds to clear it.
    fn refusal(&self) -> Option<EngineError> {
        self.failed.clone().map(EngineError::Backend)
    }

    /// The message for a failed rebuild, logged in full.
    fn fail(&mut self, err: OvError) {
        let reason = client_message(err, "ov-genai pipeline rebuild failed");
        tracing::error!(
            reason = %reason,
            "ov-genai: the pipeline rebuild failed; this worker serves no requests until it \
             is restarted"
        );
        self.failed = Some(format!(
            "ov-genai pipeline rebuild failed: {reason}; this worker serves no requests until \
             it is restarted"
        ));
    }
}

/// Stands in for the pipeline while a rebuild builds the next one, and for
/// good once a rebuild failed: every call fails.
struct NoPipe;

const NO_PIPE: &str = "no pipeline: it is being rebuilt or its rebuild failed";

impl StatefulPipe for NoPipe {
    fn generate(&self, _prompt: &str, _cfg: &GenConfig) -> Result<GenResult, OvError> {
        Err(OvError::Native(NO_PIPE.into()))
    }
    fn count_tokens(&self, _text: &str) -> Option<u32> {
        None
    }
    fn validate_json_schema(&self, _schema: &str) -> Result<(), OvError> {
        Err(OvError::Native(NO_PIPE.into()))
    }
}

pub struct OvGenaiEngine {
    pipe: Box<dyn StatefulPipe>,
    /// The OpenVINO device string the pipeline was compiled for.
    device: String,
    /// Built with a draft model (speculative decoding), as opposed to prompt
    /// lookup, which also sets `num_assistant_tokens`.
    draft_model: bool,
    speculative_k: u32,
    prompt_lookup_ngram: u32,
    prompt_pretemplated: bool,
    prompt_token_limit: u32,
    pending: Vec<GenerationTask>,
    max_tokens_default: u32,
    /// The server's known context window: one `generate()` call makes the
    /// whole answer, so its limit is cut to what the prompt leaves of it.
    context_window: Option<u32>,
    /// Set by the warmup probe when this model cannot do structured output;
    /// tasks with a grammar are then refused at submit with this reason (a
    /// best-effort grammar is dropped instead).
    structured_unavailable: Option<(UnenforcedReason, String)>,
    /// The runtime version the warmup's [`version_gate`] reads.
    ov_version: OvVersionSource,
    schema_budget: SchemaBudget,
    /// Builds the pipeline again when the schema budget is full.
    build_pipe: Rebuild<dyn StatefulPipe>,
    rebuild: RebuildState,
}

impl Engine for OvGenaiEngine {
    fn warmup(&mut self) {
        let cfg = self.gen_config(
            /*max_tokens*/ 4,
            /*temperature*/ 0.0,
            /*enable_thinking*/ false,
            &SamplingParams::default(),
            None,
        );
        match self.pipe.generate("Hi", &cfg) {
            Ok(_) => info!(
                spec_k = self.speculative_k,
                prompt_lookup = self.prompt_lookup_ngram,
                "ov-genai warmup ok"
            ),
            Err(err) => warn!(error = %err, "ov-genai warmup failed"),
        }

        // Structured-output probe: one real generation under the probe
        // schema, through this engine's own config (prompt lookup included),
        // so a model or pipeline that cannot run with an output constraint
        // is found here rather than per request. A draft model skips it: see
        // `draft_model_gate`.
        if let Some(reason) = structured_gate(&self.device, self.draft_model, (self.ov_version)()) {
            self.structured_unavailable = record_probe(Some(reason));
            return;
        }
        let cfg = self.gen_config(
            PROBE_MAX_TOKENS,
            0.0,
            false,
            &SamplingParams::default(),
            Some(PROBE_SCHEMA.to_owned()),
        );
        let result = probe_with_retry(|| {
            self.pipe.generate(PROBE_PROMPT, &cfg).map(|r| {
                match r.text.strip_prefix(PROBE_PROMPT) {
                    Some(rest) => rest.to_owned(),
                    None => r.text,
                }
            })
        });
        self.structured_unavailable =
            record_probe(probe_verdict(result).map(|m| (UnenforcedReason::ProbeFailed, m)));
    }

    fn submit(&mut self, mut task: GenerationTask) -> EngineResult<()> {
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
        if let Some(err) = self.rebuild.refusal() {
            return Err(err);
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
        admit_grammar(&mut task, self.structured_unavailable.as_ref(), |s| {
            self.pipe.validate_json_schema(s)
        })?;
        let may_rebuild = self.rebuild.wait().is_none();
        if self.schema_budget.admit(&mut task, may_rebuild).is_err() {
            if !is_best_effort(&task) {
                if let Some(err) = self.budget_full() {
                    return Err(err);
                }
                // Rebuilt: admitted on the new pipeline, whose check and
                // budget (which counts the schemas still queued) it must
                // pass too.
                admit_grammar(&mut task, self.structured_unavailable.as_ref(), |s| {
                    self.pipe.validate_json_schema(s)
                })?;
                if self.schema_budget.check(&task).is_err() {
                    return Err(budget_full_error(RebuildNote::Rebuilt));
                }
            } else {
                // Nothing runs between steps: rebuild now, then go on.
                self.rebuild_pipeline();
                if let Some(err) = self.rebuild.refusal() {
                    return Err(err);
                }
                after_best_effort_rebuild(
                    &mut task,
                    self.structured_unavailable.as_ref(),
                    &self.schema_budget,
                );
            }
        }
        self.schema_budget.record(&task);
        self.pending.push(task);
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        // Monolithic step(): a generation already running holds the engine
        // mutex for its whole duration, so cancel() (also &mut self) can only
        // run between tasks — it drops queued tasks before they start.
        // Interrupting an in-flight ov-genai generation needs a StreamerBase
        // callback returning CANCEL (C++ shim work) — tracked as a follow-up.
        self.pending.retain(|t| &t.task_id != task_id);
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(reason) = &self.rebuild.failed {
            // No pipeline: the tasks queued before the rebuild failed get
            // its reason, as a failure (a 503).
            return Ok(self
                .pending
                .drain(..)
                .map(|t| (t.task_id.clone(), Chunk::error(t.task_id, reason.clone())))
                .collect());
        }
        let mut task = self.pending.remove(0);
        // Queued before a rebuild whose structured-output check failed: refused
        // as a new one would be at submit (a best-effort grammar is dropped
        // and the task runs unconstrained).
        if let (true, Some((why, reason))) = (
            grammar_json_schema(&task).is_some(),
            self.structured_unavailable.as_ref(),
        ) {
            if !crate::structured::drop_best_effort_grammar(&mut task, *why) {
                let msg = format!("structured output is not available for this model: {reason}");
                return Ok(vec![(
                    task.task_id.clone(),
                    Chunk::rejected(task.task_id, msg),
                )]);
            }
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
            genai_json_schema(&task),
        );

        let started = Instant::now();
        let result = match self.pipe.generate(&task.prompt, &cfg) {
            Ok(r) => r,
            Err(err) => {
                warn!(task = %task.task_id, error = %err, "generate failed");
                // An error chunk, not an empty final_marker: the latter reads
                // as a SUCCESSFUL empty completion, so the client got a 200
                // with no content and cascadia_tasks_failed_total never
                // moved — the failure was booked as finish_reason="stop" with
                // zero tokens. Same class as the poisoned-head bug guarded in
                // qwen36.rs. This is the default engine, so it was the common
                // failure that the failure metric could not see.
                let resource = cascadia_ov_genai_shim::last_error_resource_exhausted();
                let final_chunk = generate_failure_chunk(&task, err, resource);
                return Ok(vec![(task.task_id, final_chunk)]);
            }
        };
        let elapsed = started.elapsed().as_secs_f64();

        let mut text = result.text;
        if let Some(stripped) = text.strip_prefix(&task.prompt) {
            text = stripped.trim_start().to_string();
        }
        // Prefer tokenizer-based count; fall back to perf_metrics value.
        let text_tokens = self.pipe.count_tokens(&text);
        let tokens = text_tokens.unwrap_or(result.generated_tokens);
        let tok_s = if elapsed > 0.0 {
            tokens as f64 / elapsed
        } else {
            0.0
        };
        info!(
            task = %task.task_id,
            tokens,
            elapsed_s = elapsed,
            tok_s,
            "task done"
        );

        // Carry the real token counts on the final chunk so the API's
        // `usage` block is populated (issue #55 — previously always 0 for
        // this engine because the whole response lands on one chunk with no
        // per-token count). `prompt_tokens` is the rendered-prompt token
        // count; it is exact when the API pre-templated the prompt
        // (`skip_chat_template`) and a slight undercount when ov-genai
        // applies its own template internally (the template wrapping isn't
        // counted). None when the tokenizer is unavailable.
        let finish = stateful_finish(result.finish, max_new, result.generated_tokens, text_tokens);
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

/// Step failures since the last successful step that are blamed on new
/// schemas. A step that fails with a request whose schema has not yet
/// produced output in flight is blamed on that schema, whatever else shares
/// the step, and that schema is refused after its first or second such
/// failure. At this many the engine checks the device itself with a canary
/// on the rebuilt pipeline (see [`OvGenaiCbEngine::run_canary`]): if the
/// canary succeeds the schemas keep the blame and the count starts over; if
/// it fails the step is the device's, and no schema is blamed for it. Either
/// way a failed step only rebuilds the pipeline: it never disables the
/// worker (see [`MAX_REBUILD_FAILURES`]).
const MAX_SUSPECT_FAILURES: u32 = 8;

/// Token budget of the canary request.
const CANARY_MAX_TOKENS: u32 = 4;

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
    /// Must only be called from the engine's own `&mut self` methods: the
    /// tokenizer's structured-output state is not safe to touch while a step
    /// or add_request runs on the same pipeline.
    fn validate_json_schema(&self, schema: &str) -> Result<(), OvError>;
}

/// Why the CB engine rebuilds its pipeline. Both go through
/// [`OvGenaiCbEngine::rebuild_pipeline`]; they differ in what the new
/// pipeline starts over with and in what a failed rebuild means.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RebuildCause {
    /// A scheduler iteration failed: GenAI 2026.5 has no reset on
    /// `ContinuousBatchingPipeline`, and a pipeline that failed one iteration
    /// keeps failing every later request. A failed rebuild is retried at
    /// `submit()` until [`MAX_REBUILD_FAILURES`] in a row.
    FailedStep,
    /// A new schema found the schema budget full (see
    /// [`MAX_DISTINCT_SCHEMAS`]). A failed rebuild leaves the engine without
    /// a pipeline until the worker restarts (see [`RebuildState::fail`]).
    SchemaBudget,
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
    fn validate_json_schema(&self, schema: &str) -> Result<(), OvError> {
        CbPipeline::validate_json_schema(self, schema)
    }
}

impl CbPipe for NoPipe {
    fn add_request(
        &self,
        _request_id: u64,
        _prompt: &str,
        _cfg: &GenConfig,
    ) -> Result<Box<dyn CbReq>, OvError> {
        Err(OvError::Native(NO_PIPE.into()))
    }
    fn step(&self) -> Result<(), OvError> {
        Err(OvError::Native(NO_PIPE.into()))
    }
    fn count_tokens(&self, _text: &str, _apply_chat_template: bool) -> Option<u32> {
        None
    }
    fn validate_json_schema(&self, _schema: &str) -> Result<(), OvError> {
        Err(OvError::Native(NO_PIPE.into()))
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
    /// Hash of the task's JSON schema; `None` without one and for the
    /// json_object schema (the warmup probe already compiled that).
    grammar_hash: Option<u64>,
    /// False until a read returned at least one new token.
    produced: bool,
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
    active: Vec<ActiveCbTask>,
    /// The pipeline; [`NoPipe`] while a rebuild runs and after one failed.
    pipe: Box<dyn CbPipe>,
    /// Set when the rebuild after a failed step failed: why new work is
    /// refused. `submit()` retries the rebuild until [`MAX_REBUILD_FAILURES`]
    /// in a row.
    unusable: Option<String>,
    /// The OpenVINO device string the pipeline was compiled for.
    device: String,
    prompt_pretemplated: bool,
    prompt_token_limit: u32,
    /// `max_num_batched_tokens` when split-fuse is off (a longer prompt fails
    /// the scheduler iteration), else 0.
    batch_token_cap: u32,
    next_request_id: u64,
    max_tokens_default: u32,
    /// Consecutive iterations in which the whole batch produced nothing.
    idle_steps: u32,
    /// `pipe.step()` failures blamed on no schema since the last successful
    /// step or canary, for the logs: each failed step rebuilds the pipeline,
    /// and none disables the worker.
    step_failures: u32,
    /// Consecutive failed rebuilds. At MAX_REBUILD_FAILURES the engine stops
    /// retrying and `submit()` refuses work until the worker restarts.
    rebuild_failures: u32,
    /// Step failures blamed on new schemas since the last successful step
    /// or canary. At [`MAX_SUSPECT_FAILURES`] a canary decides.
    suspect_failures: u32,
    /// Schemas quarantined or struck during the current run of failures, with
    /// the strikes each got in it. They are released (and only those strikes
    /// taken back) if the run turns out to have been the device's fault.
    blamed_in_run: HashMap<u64, u32>,
    /// A canary failed during the current run of failures.
    canary_failed_in_run: bool,
    /// Set by the warmup probe when this model cannot do structured output.
    structured_unavailable: Option<(UnenforcedReason, String)>,
    /// The runtime version the warmup's [`version_gate`] reads.
    ov_version: OvVersionSource,
    /// Schemas that recently took a scheduler iteration down with them.
    quarantined: QuarantineSet,
    /// Strikes against schemas that shared a failed step with others.
    strikes: StrikeSet,
    /// Schemas that recently produced output, so compiled: never a suspect
    /// in a failed step.
    compiled: QuarantineSet,
    /// Random keys for [`Self::schema_hash`], drawn once per engine.
    schema_keys: RandomState,
    schema_budget: SchemaBudget,
    /// Builds the pipeline again from the builder's recipe, after a failed
    /// scheduler iteration or when the schema budget is full (see
    /// [`RebuildCause`]).
    build_pipe: Rebuild<dyn CbPipe>,
    rebuild: RebuildState,
    /// Error chunks for requests the rebuild's drain cut outside `step()`
    /// (in `submit` or `cancel`); the next `step()` hands them out.
    cut: Vec<(TaskId, Chunk)>,
}

impl Engine for OvGenaiCbEngine {
    fn warmup(&mut self) {
        let cfg = build_gen_config(
            0,
            0,
            self.prompt_pretemplated,
            /*max_tokens*/ 4,
            /*temperature*/ 0.0,
            /*enable_thinking*/ false,
            &SamplingParams::default(),
            None,
        );
        if self.unusable.is_some() || self.rebuild.failed.is_some() {
            warn!("ov-genai cb warmup skipped: pipeline unusable");
            return;
        }
        let pipe = &self.pipe;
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

        // `--cb` refuses a draft model at load, so only the device and the
        // runtime decide here.
        if let Some(reason) = structured_gate(&self.device, false, (self.ov_version)()) {
            self.structured_unavailable = record_probe(Some(reason));
            return;
        }
        let mut request_id = PROBE_REQUEST_ID;
        let result = probe_with_retry(|| {
            let r = self.run_structured_probe(request_id);
            request_id -= 1;
            r
        });
        self.structured_unavailable =
            record_probe(probe_verdict(result).map(|m| (UnenforcedReason::ProbeFailed, m)));
    }

    fn submit(&mut self, mut task: GenerationTask) -> EngineResult<()> {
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
        if let Some(err) = self.rebuild.refusal() {
            return Err(err);
        }
        if self.active.iter().any(|t| t.task_id == task.task_id) {
            return Ok(());
        }
        // Draining for a rebuild (the schema budget is full): admit nothing
        // until the requests in flight are gone, then rebuild before this
        // request. The refusal is a retryable 503.
        if self.rebuild.draining_since.is_some() {
            // `step()` runs only while a stream reads, so the cap is held here
            // too: a client that stopped reading must not hold the drain open.
            self.end_drain_past_cap();
            if !self.active.is_empty() {
                return Err(EngineError::Unavailable(
                    cascadia_engine::PIPELINE_REBUILDING.to_owned(),
                ));
            }
            self.rebuild_pipeline(RebuildCause::SchemaBudget);
            if let Some(err) = self.rebuild.refusal() {
                return Err(err);
            }
        }
        // A failed rebuild after a failed step left no pipeline: retry it for
        // this request, until MAX_REBUILD_FAILURES in a row say the device is
        // gone. Then refuse up front rather than pay a rebuild per request
        // forever.
        if self.unusable.is_some() && self.rebuild_failures < MAX_REBUILD_FAILURES {
            self.rebuild_pipeline(RebuildCause::FailedStep);
        }
        if let Some(reason) = &self.unusable {
            let next = if self.rebuild_failures >= MAX_REBUILD_FAILURES {
                "restart the worker"
            } else {
                "retrying on the next request"
            };
            return Err(EngineError::Backend(format!(
                "cb pipeline unusable: {reason}; {next}"
            )));
        }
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
        let prompt_tokens = self
            .pipe
            .count_tokens(&task.prompt, !self.prompt_pretemplated);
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
        let quarantined = grammar_json_schema(&task)
            .filter(|s| *s != JSON_OBJECT_PROBE)
            .map(|s| self.schema_hash(s))
            .is_some_and(|h| self.quarantined.contains(h, Instant::now()));
        if quarantined
            && !crate::structured::drop_best_effort_grammar(
                &mut task,
                UnenforcedReason::SchemaRejected,
            )
        {
            return Err(EngineError::InvalidConfig(
                "response_format json_schema: this schema failed to compile on this \
                 server; retry later or change the schema"
                    .to_string(),
            ));
        }
        admit_grammar(&mut task, self.structured_unavailable.as_ref(), |s| {
            self.pipe.validate_json_schema(s)
        })?;
        // A best-effort grammar rebuilds only an idle pipeline: with
        // requests in flight the rebuild needs a drain, which would refuse
        // work for the forced tool's sake alone, so it is dropped instead.
        // A strict schema still starts the drain (see `budget_full`).
        let may_rebuild = self.rebuild.wait().is_none() && self.active.is_empty();
        if self.schema_budget.admit(&mut task, may_rebuild).is_err() {
            if !is_best_effort(&task) {
                if let Some(err) = self.budget_full() {
                    return Err(err);
                }
                // Rebuilt: admitted on the new pipeline, whose check and
                // budget (which counts the schemas still queued) it must
                // pass too.
                admit_grammar(&mut task, self.structured_unavailable.as_ref(), |s| {
                    self.pipe.validate_json_schema(s)
                })?;
                if self.schema_budget.check(&task).is_err() {
                    return Err(budget_full_error(RebuildNote::Rebuilt));
                }
            } else {
                self.rebuild_pipeline(RebuildCause::SchemaBudget);
                if let Some(err) = self.rebuild.refusal() {
                    return Err(err);
                }
                after_best_effort_rebuild(
                    &mut task,
                    self.structured_unavailable.as_ref(),
                    &self.schema_budget,
                );
            }
        }
        let schema = grammar_json_schema(&task);
        let grammar_hash = schema
            .filter(|s| *s != JSON_OBJECT_PROBE)
            .map(|s| self.schema_hash(s));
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
            genai_json_schema(&task),
        );
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        let handle = self
            .pipe
            .add_request(request_id, &task.prompt, &cfg)
            .map_err(map_ov_err)?;
        self.schema_budget.record(&task);
        self.active.push(ActiveCbTask {
            prompt_tokens,
            prompt_reported: false,
            task_id: task.task_id,
            handle,
            total_tokens: 0,
            max_tokens,
            started: Instant::now(),
            grammar_hash,
            produced: false,
        });
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        // Per-request abort — the CB scheduler frees the request's KV blocks
        // on the next iteration; every other in-flight request is untouched.
        // (The monolithic engine can only drop queued tasks; see
        // OvGenaiEngine::cancel.)
        if let Some(idx) = self.active.iter().position(|t| &t.task_id == task_id) {
            let t = self.active.swap_remove(idx);
            if let Err(err) = t.handle.cancel() {
                warn!(task = %task_id, error = %err, "cb cancel failed");
            }
        }
        self.cut.retain(|(id, _)| id != task_id);
        self.end_drain_past_cap();
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        self.end_drain_past_cap();
        if !self.cut.is_empty() {
            return Ok(std::mem::take(&mut self.cut));
        }
        if self.active.is_empty() {
            return Ok(Vec::new());
        }
        // With no pipeline (a rebuild failed), NoPipe fails the step and
        // whatever is in flight with it; submit refuses new work meanwhile.
        if let Err(err) = self.pipe.step() {
            // A failed scheduler iteration poisons every in-flight request:
            // fail them all explicitly rather than spinning on a broken batch.
            // Each drained task still gets its own error chunk — that per-task
            // routing is why this returns Ok rather than an engine-level Err.
            // On GenAI 2026.5 it also poisons the pipeline itself (every later
            // request fails with the same error), so rebuild it once the
            // in-flight handles are gone (see rebuild_pipeline for the bound).
            //
            // OV compiles a request's grammar on its first sampled step, so a
            // step that fails while such a request is new may have failed on
            // that compile. Its schema is a suspect: the one suspect in a
            // step is refused for a while, and with several there is no
            // telling which one failed, so each gets a strike and a schema
            // that keeps turning up in failed steps is refused anyway
            // (pairing a failing schema with another does not dodge it).
            // Resource exhaustion and json_object (the server's own schema)
            // are never blamed on one.
            //
            // No failed step disables the worker: each one rebuilds the
            // pipeline. Client work never decides whether the device is
            // healthy: after MAX_SUSPECT_FAILURES steps blamed on schemas an
            // internal canary on the rebuilt pipeline does, and a step it
            // shows to be the device's blames no schema.
            //
            // A schema that already produced output (in this batch or
            // recently) compiled, so it is never a suspect.
            let resource = cascadia_ov_genai_shim::last_error_resource_exhausted();
            let mut suspects: Vec<u64> = if resource {
                Vec::new()
            } else {
                let now = Instant::now();
                let streaming: HashSet<u64> = self
                    .active
                    .iter()
                    .filter(|t| t.produced)
                    .filter_map(|t| t.grammar_hash)
                    .collect();
                let mut new: Vec<u64> = self
                    .active
                    .iter()
                    .filter(|t| !t.produced)
                    .filter_map(|t| t.grammar_hash)
                    .filter(|h| !streaming.contains(h))
                    .collect();
                new.retain(|h| !self.compiled.contains(*h, now));
                new
            };
            // Several requests with one schema are one suspect.
            suspects.sort_unstable();
            suspects.dedup();
            let drained: Vec<ActiveCbTask> = self.active.drain(..).collect();
            for t in &drained {
                // The canary below must run on its own.
                let _ = t.handle.cancel();
            }
            // Each handle keeps the old pipeline alive: drop them first.
            let failed_ids: Vec<(TaskId, Option<u64>)> = drained
                .into_iter()
                .map(|t| (t.task_id, t.grammar_hash))
                .collect();
            if self.rebuild.failed.is_none() && self.unusable.is_none() {
                self.rebuild_pipeline(RebuildCause::FailedStep);
            }
            let excused = !suspects.is_empty() && {
                self.suspect_failures += 1;
                self.suspect_failures < MAX_SUSPECT_FAILURES || {
                    // No pipeline to check: the device is not shown healthy.
                    let healthy = self.unusable.is_none() && self.run_canary();
                    if healthy {
                        // A canary that failed earlier in this run means the
                        // device, not the schemas, failed those steps.
                        self.end_failure_run(self.canary_failed_in_run);
                    } else {
                        self.canary_failed_in_run = true;
                    }
                    healthy
                }
            };
            let mut refused = 0;
            if excused {
                let now = Instant::now();
                if let [h] = suspects[..] {
                    self.quarantined.insert(h, now);
                    self.blamed_in_run.entry(h).or_insert(0);
                    refused = 1;
                } else {
                    for h in &suspects {
                        if self.strikes.strike(*h, now) >= QUARANTINE_STRIKES {
                            self.quarantined.insert(*h, now);
                            refused += 1;
                        }
                        *self.blamed_in_run.entry(*h).or_insert(0) += 1;
                    }
                }
            } else {
                self.step_failures += 1;
            }
            // Only the client(s) of the one schema blamed for the step see
            // the backend's reason (cleaned), and only when it reads as a
            // grammar or schema error: any other reason (a device error) is
            // not about their schema. With several suspects the reason may
            // come from any of them, and anyone else's request did not cause
            // it, so they get a fixed text: the reason can name another
            // client's schema.
            let grammar_error =
                matches!(&err, OvError::Native(raw) if looks_like_grammar_error(raw));
            let failed: Vec<(TaskId, Chunk)> = failed_ids
                .into_iter()
                .map(|(id, grammar_hash)| {
                    let suspect = excused && grammar_hash.is_some_and(|h| suspects.contains(&h));
                    let msg = match (suspect, suspects.len()) {
                        (true, 1) if grammar_error => step_failure_message(&err),
                        (true, _) => CB_BATCH_SCHEMA_SUSPECT.to_string(),
                        (false, _) => CB_BATCH_FAILED.to_string(),
                    };
                    (id.clone(), Chunk::error(id, msg))
                })
                .collect();
            if !suspects.is_empty() {
                warn!(
                    schemas = suspects.len(),
                    refused,
                    blamed = excused,
                    suspect_failures = self.suspect_failures,
                    "cb step failed with new schema-constrained requests in the batch"
                );
            }
            warn!(
                error = %err,
                in_flight = failed.len(),
                consecutive = self.step_failures,
                "cb step failed"
            );
            return Ok(failed);
        }
        // A canary that failed in this run means the device, not the schemas,
        // failed those steps.
        self.end_failure_run(self.canary_failed_in_run);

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
            if read.new_tokens > 0 && !self.active[idx].produced {
                self.active[idx].produced = true;
                // Output means the schema compiled, so it did not cause an
                // earlier failed step it shared with others, and is not a
                // suspect in a later one.
                if let Some(h) = self.active[idx].grammar_hash {
                    self.strikes.clear(h);
                    self.quarantined.remove(h);
                    self.compiled.refresh(h, Instant::now());
                }
            }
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

impl OvGenaiCbEngine {
    /// A new schema on a full budget. Past the rebuild floor the pipeline
    /// is rebuilt: at once when nothing is in flight (`None`: the caller
    /// admits the request on the new pipeline if its check and budget
    /// allow), else after a drain (see [`REBUILD_DRAIN_CAP`]), and the
    /// request gets the 400. A failed rebuild answers it with the failure.
    fn budget_full(&mut self) -> Option<EngineError> {
        if let Some(wait) = self.rebuild.wait() {
            return Some(budget_full_error(RebuildNote::Wait {
                wait,
                floor: self.rebuild.floor,
            }));
        }
        if self.active.is_empty() {
            self.rebuild_pipeline(RebuildCause::SchemaBudget);
            return self.rebuild.refusal();
        }
        self.rebuild.draining_since = Some(self.rebuild.clock.now());
        warn!(
            in_flight = self.active.len(),
            drain_cap_s = REBUILD_DRAIN_CAP.as_secs(),
            "ov-genai cb: the response_format schema budget is full; admitting nothing until \
             the requests in flight finish, then rebuilding the pipeline"
        );
        Some(budget_full_error(RebuildNote::AfterDrain))
    }

    /// Once the drain for a rebuild has run [`REBUILD_DRAIN_CAP`], cut what
    /// still runs: abort each request (dropping its handle, which holds the
    /// old pipeline alive) and queue its retryable error for the next
    /// `step()`. The next request then rebuilds.
    fn end_drain_past_cap(&mut self) {
        let Some(since) = self.rebuild.draining_since else {
            return;
        };
        if self.active.is_empty()
            || self.rebuild.clock.now().saturating_duration_since(since) < REBUILD_DRAIN_CAP
        {
            return;
        }
        warn!(
            in_flight = self.active.len(),
            drain_cap_s = REBUILD_DRAIN_CAP.as_secs(),
            "ov-genai cb: requests still running when the drain for the pipeline rebuild \
             ended; failing them"
        );
        for t in self.active.drain(..) {
            let _ = t.handle.cancel();
            let chunk = Chunk::error(
                t.task_id.clone(),
                cascadia_engine::PIPELINE_REBUILD_INTERRUPTED,
            );
            self.cut.push((t.task_id, chunk));
        }
    }

    /// Drop the pipeline and build it again from the recipe; the one rebuild
    /// path for both [`RebuildCause`]s. Only with nothing in flight (each
    /// request's handle keeps the old pipeline alive). The old pipeline is
    /// dropped first so two KV caches never coexist.
    ///
    /// Either way the new pipeline holds no compiled grammar, so the schema
    /// budget starts over. After a full schema budget everything else starts
    /// over too: no quarantined, struck or compiled schemas, no run of
    /// failures, and the warmup, structured-output check included, runs
    /// again; a failed rebuild leaves the engine without a pipeline until the
    /// worker restarts. After a failed step what the engine learned about
    /// schemas stays, and a failed rebuild leaves the engine unusable until a
    /// later request's rebuild succeeds (see [`MAX_REBUILD_FAILURES`]).
    ///
    /// Rebuilds after failed steps are bounded by the request rate: one runs
    /// only after a step fails (a step runs only with a request in flight) or
    /// when a request arrives at an unusable engine, so a client sending bad
    /// requests costs a rebuild per request, never a loop.
    fn rebuild_pipeline(&mut self, cause: RebuildCause) {
        debug_assert!(self.active.is_empty());
        let started = Instant::now();
        let cleared = self.schema_budget.seen.len();
        if cause == RebuildCause::SchemaBudget {
            warn!(
                cleared,
                refused = self.schema_budget.refused,
                "ov-genai cb: rebuilding the pipeline to clear the response_format schema \
                 budget (GenAI frees compiled grammars only with the pipeline)"
            );
        }
        self.rebuild.draining_since = None;
        // GenAI frees a cut or cancelled request's KV blocks only on its next
        // step; a pipeline dropped before one logs them as leaked
        // ("BlockManager leaked sequence block tables"). One step with
        // nothing running lets it release them first. Its failure changes
        // nothing: the pipeline is dropped next either way. Not after a
        // failed step: that pipeline is dropped as it is, as before, and its
        // requests were already cancelled.
        if cause == RebuildCause::SchemaBudget {
            let _ = self.pipe.step();
        }
        // The old pipeline goes first: a GPU may not hold two.
        drop(std::mem::replace(&mut self.pipe, Box::new(NoPipe)));
        match ((self.build_pipe)(), cause) {
            (Ok(pipe), _) => {
                self.pipe = pipe;
                self.unusable = None;
                self.rebuild_failures = 0;
            }
            (Err(err), RebuildCause::SchemaBudget) => {
                self.rebuild.fail(err);
                return;
            }
            (Err(err), RebuildCause::FailedStep) => {
                self.rebuild_failures += 1;
                warn!(
                    error = %err,
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    consecutive = self.rebuild_failures,
                    "cb pipeline rebuild failed"
                );
                self.unusable = Some(format!(
                    "rebuild after a failed scheduler iteration failed: {err}"
                ));
                return;
            }
        }
        self.schema_budget = SchemaBudget::default();
        self.idle_steps = 0;
        if cause == RebuildCause::FailedStep {
            warn!(
                elapsed_ms = started.elapsed().as_millis() as u64,
                consecutive_step_failures = self.step_failures,
                cleared,
                "cb pipeline rebuilt after a failed scheduler iteration"
            );
            return;
        }
        self.quarantined = QuarantineSet::default();
        self.strikes = StrikeSet::default();
        self.compiled = QuarantineSet::default();
        self.blamed_in_run.clear();
        self.canary_failed_in_run = false;
        self.step_failures = 0;
        self.suspect_failures = 0;
        self.structured_unavailable = None;
        self.warmup();
        self.rebuild.rebuilt();
        warn!(
            duration_s = started.elapsed().as_secs_f64(),
            cleared,
            rebuilds = self.rebuild.rebuilds,
            "ov-genai cb: pipeline rebuilt; the response_format schema budget is reset"
        );
    }

    /// Check the device with an internal canary: a short plain request (no
    /// schema), run on its own, as the warmup does. True when it finishes.
    /// Only ever called with nothing else in flight.
    fn run_canary(&mut self) -> bool {
        let cfg = build_gen_config(
            0,
            0,
            self.prompt_pretemplated,
            CANARY_MAX_TOKENS,
            0.0,
            false,
            &SamplingParams::default(),
            None,
        );
        // A sequential id: a canary abandoned by a failed step can never
        // collide with the next one.
        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        let mut handle = match self.pipe.add_request(request_id, "Hi", &cfg) {
            Ok(h) => h,
            Err(err) => {
                warn!(error = %err, "cb health check could not start");
                return false;
            }
        };
        for _ in 0..WARMUP_MAX_STEPS {
            if let Err(err) = self.pipe.step() {
                warn!(error = %err, "cb health check step failed");
                let _ = handle.cancel();
                // A failed iteration poisons the pipeline like any other:
                // rebuild it, so the next request does not fail on it.
                drop(handle);
                self.rebuild_pipeline(RebuildCause::FailedStep);
                return false;
            }
            match handle.read() {
                Ok(r) if r.status == CbStatus::Running => {}
                Ok(r) if r.status == CbStatus::Finished => return true,
                Ok(r) => {
                    warn!(status = ?r.status, "cb health check did not finish");
                    return false;
                }
                Err(err) => {
                    warn!(error = %err, "cb health check read failed");
                    let _ = handle.cancel();
                    return false;
                }
            }
        }
        warn!(
            max_steps = WARMUP_MAX_STEPS,
            "cb health check never finished"
        );
        let _ = handle.cancel();
        false
    }

    /// The key the schema sets above use for `body`. Keyed with this
    /// engine's random keys, so a client cannot craft a schema that collides
    /// with another's. Kept in memory only: never logged, stored or sent.
    fn schema_hash(&self, body: &str) -> u64 {
        self.schema_keys.hash_one(body)
    }

    /// End the current run of failures: a step or canary succeeded. With
    /// `release` (the device was at fault during the run) the schemas blamed
    /// in it are released; otherwise they stay refused.
    fn end_failure_run(&mut self, release: bool) {
        if release {
            for (h, strikes) in self.blamed_in_run.drain() {
                self.quarantined.remove(h);
                self.strikes.take_back(h, strikes);
            }
        }
        self.blamed_in_run.clear();
        self.canary_failed_in_run = false;
        self.step_failures = 0;
        self.suspect_failures = 0;
    }

    /// Run the warmup structured-output probe: one request under the probe
    /// schema, driven to a terminal status within [`WARMUP_MAX_STEPS`].
    /// Returns the text it produced, or nothing when the scheduler dropped
    /// or cancelled it (an incomplete probe proves nothing).
    fn run_structured_probe(&mut self, request_id: u64) -> Result<String, OvError> {
        let cfg = build_gen_config(
            0,
            0,
            self.prompt_pretemplated,
            PROBE_MAX_TOKENS,
            0.0,
            false,
            &SamplingParams::default(),
            Some(PROBE_SCHEMA.to_owned()),
        );
        let mut handle = self.pipe.add_request(request_id, PROBE_PROMPT, &cfg)?;
        let mut text = String::new();
        for _ in 0..WARMUP_MAX_STEPS {
            if let Err(err) = self.pipe.step() {
                let _ = handle.cancel();
                return Err(err);
            }
            let r = match handle.read() {
                Ok(r) => r,
                Err(err) => {
                    let _ = handle.cancel();
                    return Err(err);
                }
            };
            text.push_str(&r.text_delta);
            match r.status {
                CbStatus::Running => {}
                CbStatus::Finished => return Ok(text),
                CbStatus::Ignored | CbStatus::Cancelled => {
                    warn!(
                        status = ?r.status,
                        "structured output probe did not complete; treating it as inconclusive"
                    );
                    return Ok(String::new());
                }
            }
        }
        // Not finished in time: judge what it produced so far, and free it.
        let _ = handle.cancel();
        Ok(text)
    }
}

/// Shared `GenConfig` assembly for both ov-genai engines (the CB engine
/// passes 0 for the speculative knobs — the CB scheduler owns batching).
/// `json_schema` constrains the output to that schema; `None` leaves it free.
#[allow(clippy::too_many_arguments)]
fn build_gen_config(
    speculative_k: u32,
    prompt_lookup_ngram: u32,
    prompt_pretemplated: bool,
    max_tokens: u32,
    temperature: f32,
    _enable_thinking: bool,
    sampling: &SamplingParams,
    json_schema: Option<String>,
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
        json_schema,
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
    /// A new schema on a full budget. Past the rebuild floor the pipeline
    /// is rebuilt (`None`: the caller admits the request on the new
    /// pipeline if its check and budget allow): nothing is in flight
    /// between steps (one generation runs per `step()`, the rest wait in
    /// `pending`), so no answer is cut. A failed rebuild answers the
    /// request with the failure.
    fn budget_full(&mut self) -> Option<EngineError> {
        if let Some(wait) = self.rebuild.wait() {
            return Some(budget_full_error(RebuildNote::Wait {
                wait,
                floor: self.rebuild.floor,
            }));
        }
        self.rebuild_pipeline();
        self.rebuild.refusal()
    }

    /// Drop the pipeline, build it again from the recipe, start a new
    /// schema budget (the queued tasks' schemas count against it) and run
    /// the warmup, structured-output check included, again. On failure the
    /// engine has no pipeline and refuses everything.
    fn rebuild_pipeline(&mut self) {
        let started = Instant::now();
        let cleared = self.schema_budget.seen.len();
        warn!(
            cleared,
            refused = self.schema_budget.refused,
            queued = self.pending.len(),
            "ov-genai: rebuilding the pipeline to clear the response_format schema budget \
             (GenAI frees compiled grammars only with the pipeline)"
        );
        // The old pipeline goes first: a GPU may not hold two.
        drop(std::mem::replace(&mut self.pipe, Box::new(NoPipe)));
        match (self.build_pipe)() {
            Ok(pipe) => self.pipe = pipe,
            Err(err) => {
                self.rebuild.fail(err);
                return;
            }
        }
        self.schema_budget = SchemaBudget::default();
        for t in &self.pending {
            self.schema_budget.record(t);
        }
        self.structured_unavailable = None;
        self.warmup();
        self.rebuild.rebuilt();
        warn!(
            duration_s = started.elapsed().as_secs_f64(),
            cleared,
            rebuilds = self.rebuild.rebuilds,
            "ov-genai: pipeline rebuilt; the response_format schema budget is reset"
        );
    }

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
        json_schema: Option<String>,
    ) -> GenConfig {
        stateful_gen_config(
            self.speculative_k,
            self.prompt_lookup_ngram,
            self.prompt_pretemplated,
            max_tokens,
            temperature,
            enable_thinking,
            sampling,
            json_schema,
        )
    }
}

/// The stateful engine's `GenConfig` (see [`OvGenaiEngine::gen_config`]); a
/// free function so it is testable without a pipeline.
#[allow(clippy::too_many_arguments)]
fn stateful_gen_config(
    speculative_k: u32,
    prompt_lookup_ngram: u32,
    prompt_pretemplated: bool,
    max_tokens: u32,
    temperature: f32,
    enable_thinking: bool,
    sampling: &SamplingParams,
    json_schema: Option<String>,
) -> GenConfig {
    build_gen_config(
        speculative_k,
        prompt_lookup_ngram,
        prompt_pretemplated,
        max_tokens,
        temperature,
        enable_thinking,
        sampling,
        json_schema,
    )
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
    struct MockStatefulPipe {
        limits: Arc<Mutex<Vec<u32>>>,
        finish: CbFinish,
    }

    impl StatefulPipe for MockStatefulPipe {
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
        fn validate_json_schema(&self, _schema: &str) -> Result<(), OvError> {
            Ok(())
        }
    }

    /// The recipe `load` keeps for a plain `LLMPipeline`, for builders whose
    /// pipe a test sets without loading.
    fn plain_recipe() -> PipelineRecipe {
        PipelineRecipe {
            model_path: "no-model".into(),
            device: "CPU".into(),
            plugin: PluginConfig::new(),
            kind: PipelineKind::Plain,
            disable_prefix_caching: false,
            keep: Vec::new(),
        }
    }

    /// The window set on the builder reaches the pipeline as the token limit,
    /// and an answer cut there says `length`.
    #[test]
    fn stateful_step_caps_generate_at_the_builder_window() {
        for (window, want) in [(Some(4096), 3096), (None, 4096)] {
            let limits = Arc::new(Mutex::new(Vec::new()));
            let mut b = OvGenaiBuilder::new("no-model", "CPU").with_context_window(window);
            b.pipe = Some(Box::new(MockStatefulPipe {
                limits: limits.clone(),
                finish: CbFinish::Unknown,
            }));
            b.recipe = Some(plain_recipe());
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
            b.pipe = Some(Box::new(MockStatefulPipe {
                limits: Arc::default(),
                finish,
            }));
            b.recipe = Some(plain_recipe());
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
        /// The failed step's backend text, when not the default.
        step_err: Option<String>,
        /// With `step_fails`, fail a step only when the request added last
        /// carries a schema: bad schemas on a healthy device.
        fail_only_with_grammar: bool,
        last_added_grammar: bool,
        /// The schema text the last added request handed to GenAI.
        last_schema: Option<String>,
        steps: usize,
        added: Vec<u64>,
        cancelled: Vec<u64>,
        /// Returned by `validate_json_schema` when set.
        validate_err: Option<String>,
        validate_calls: usize,
        /// Pipelines dropped and built, in order: "drop", "build".
        events: Vec<&'static str>,
        /// `steps` when each request was cancelled, and when each pipeline
        /// was dropped: GenAI frees a cancelled request's KV blocks only on a
        /// later step.
        steps_at_cancel: Vec<usize>,
        steps_at_drop: Vec<usize>,
        /// The next rebuild fails with this.
        build_err: Option<String>,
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
            cfg: &GenConfig,
        ) -> Result<Box<dyn CbReq>, OvError> {
            let mut st = self.st.lock().unwrap();
            st.added.push(request_id);
            st.last_added_grammar = cfg.json_schema.is_some();
            st.last_schema = cfg.json_schema.clone();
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
            if st.step_fails && (!st.fail_only_with_grammar || st.last_added_grammar) {
                Err(OvError::Native(
                    st.step_err
                        .clone()
                        .unwrap_or_else(|| "mock step failure".into()),
                ))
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
        fn validate_json_schema(&self, _schema: &str) -> Result<(), OvError> {
            let mut st = self.st.lock().unwrap();
            st.validate_calls += 1;
            match &st.validate_err {
                Some(m) => Err(OvError::Native(m.clone())),
                None => Ok(()),
            }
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
            g.events.push("drop");
            let steps = g.steps;
            g.steps_at_drop.push(steps);
        }
    }

    /// Builds the next [`MockPipe`] on the same script; fails with
    /// `build_err`, or while `rebuild_fails_left` lasts.
    fn mock_rebuild(st: &Arc<Mutex<MockState>>) -> Rebuild<dyn CbPipe> {
        let st = st.clone();
        Box::new(move || {
            {
                let mut s = st.lock().unwrap();
                s.events.push("build");
                s.rebuilds += 1;
                if let Some(m) = s.build_err.clone() {
                    return Err(OvError::Native(m));
                }
                if s.rebuild_fails_left > 0 {
                    s.rebuild_fails_left -= 1;
                    return Err(OvError::Native("mock rebuild failure".into()));
                }
            }
            Ok(Box::new(MockPipe::new(&st)) as Box<dyn CbPipe>)
        })
    }

    /// The rebuild schedule's clock, moved by hand. Jitter is fixed.
    #[derive(Clone)]
    struct FakeClock {
        now: Arc<Mutex<Instant>>,
        jitter: Duration,
    }

    impl FakeClock {
        fn new(jitter: Duration) -> Self {
            Self {
                now: Arc::new(Mutex::new(Instant::now())),
                jitter,
            }
        }
        fn advance(&self, by: Duration) {
            *self.now.lock().unwrap() += by;
        }
    }

    /// A GenAI version whose runtime build string is `runtime`.
    fn ov_version_at(runtime: &str) -> Result<cascadia_ov_genai_shim::OvVersion, OvError> {
        Ok(cascadia_ov_genai_shim::OvVersion {
            built_genai: "2026.4.1".into(),
            built_core: "2026.4.1".into(),
            runtime_genai: runtime.into(),
            runtime_core: runtime.into(),
        })
    }

    /// The version every mock engine reads at warmup: one that can do
    /// structured output, whatever runtime the test host has.
    fn supported_ov_version() -> Result<cascadia_ov_genai_shim::OvVersion, OvError> {
        ov_version_at("2026.4.1.0-3408-ab01d1771e4")
    }

    impl RebuildClock for FakeClock {
        fn now(&self) -> Instant {
            *self.now.lock().unwrap()
        }
        fn jitter(&mut self, max: Duration) -> Duration {
            self.jitter.min(max)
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
            let mut st = self.st.lock().unwrap();
            st.cancelled.push(self.id);
            let steps = st.steps;
            st.steps_at_cancel.push(steps);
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
        mock_engine_at(st, &FakeClock::new(Duration::ZERO))
    }

    fn mock_engine_at(st: &Arc<Mutex<MockState>>, clock: &FakeClock) -> OvGenaiCbEngine {
        OvGenaiCbEngine {
            active: Vec::new(),
            pipe: Box::new(MockPipe::new(st)),
            unusable: None,
            device: "CPU".into(),
            prompt_pretemplated: false,
            prompt_token_limit: 0,
            batch_token_cap: 0,
            next_request_id: 0,
            max_tokens_default: 256,
            idle_steps: 0,
            step_failures: 0,
            rebuild_failures: 0,
            suspect_failures: 0,
            blamed_in_run: HashMap::new(),
            canary_failed_in_run: false,
            structured_unavailable: None,
            ov_version: supported_ov_version,
            quarantined: QuarantineSet::default(),
            strikes: StrikeSet::default(),
            compiled: QuarantineSet::default(),
            schema_keys: RandomState::new(),
            schema_budget: SchemaBudget::default(),
            build_pipe: mock_rebuild(st),
            rebuild: RebuildState::new(Box::new(clock.clone()), REBUILD_FLOOR),
            cut: Vec::new(),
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

    /// The rebuild after a failed step is the schema-budget rebuild's routine
    /// with the failed step's rules: the new pipeline holds no compiled
    /// grammar (a new budget), what the engine learned about schemas stays,
    /// no warmup runs, the budget rebuild's floor is untouched, and the
    /// failed pipeline is not stepped again before it is dropped.
    #[test]
    fn cb_failed_step_rebuild_resets_the_budget_and_keeps_the_quarantine() {
        let st = Arc::new(Mutex::new(MockState {
            fail_next_steps: 1,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("s", SCHEMA_A)).unwrap();
        assert_eq!(e.schema_budget.seen.len(), 1);
        let added = st.lock().unwrap().added.len();
        let out = e.step().unwrap();
        assert!(out[0].1.error.is_some(), "{out:?}");
        {
            let g = st.lock().unwrap();
            assert_eq!(g.events, vec!["drop", "build"]);
            assert_eq!(g.steps, 1, "the failed pipeline is not stepped again");
            assert_eq!(g.added.len(), added, "no warmup on the new pipeline");
        }
        assert!(
            e.schema_budget.seen.is_empty(),
            "a new pipeline, a new budget"
        );
        assert!(
            e.submit(schema_task("again", SCHEMA_A)).is_err(),
            "the one suspect of the failed step stays refused"
        );
        assert_eq!(
            e.rebuild.rebuilds, 0,
            "the budget rebuild's count and floor"
        );
        assert!(e.rebuild.wait().is_some());
    }

    /// A failed rebuild after a failed step is retried at submit (see
    /// [`MAX_REBUILD_FAILURES`]); one after a full schema budget is not
    /// (see [`RebuildState::fail`]): each trigger keeps its own rule.
    #[test]
    fn cb_only_a_failed_step_rebuild_is_retried_at_submit() {
        let st = Arc::new(Mutex::new(MockState {
            fail_next_steps: 1,
            rebuild_fails_left: 1,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("t1", 8)).unwrap();
        let _ = e.step().unwrap();
        assert!(e.unusable.is_some());
        assert!(e.rebuild.failed.is_none());
        e.submit(task("t2", 8)).expect("rebuilt at submit");
        assert!(e.unusable.is_none());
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

    // ---- structured output (JSON schema) ------------------------------------

    fn schema_task(id: &str, body: &str) -> GenerationTask {
        task(id, 8).with_grammar(cascadia_types::GrammarSpec::json_schema(body))
    }

    const SCHEMA_A: &str = r#"{"type":"object","properties":{"a":{"type":"integer"}}}"#;

    #[test]
    fn stateful_generate_failure_is_a_client_error_only_when_it_names_the_grammar() {
        for raw in [
            "xgrammar: failed to compile the schema",
            "Invalid JSON Schema: unsupported keyword",
            "bad json_schema",
            "Grammar construction failed",
        ] {
            let c = generate_failure_chunk(
                &schema_task("s", SCHEMA_A),
                OvError::Native(raw.into()),
                false,
            );
            assert!(c.invalid_request, "{raw}");
            assert_eq!(
                c.error,
                Some(format!("response_format json_schema: {raw}")),
                "{raw}"
            );
        }
        let raw = "Exception from src/plugins/intel_gpu/src/runtime/ocl/ocl_stream.cpp:1: \
                   [GPU] CL_DEVICE_NOT_AVAILABLE: device lost";
        let c = generate_failure_chunk(
            &schema_task("s", SCHEMA_A),
            OvError::Native(raw.into()),
            false,
        );
        assert!(
            !c.invalid_request,
            "a device error with a schema stays a 503"
        );
        assert_eq!(c.error, Some(OvError::Native(raw.into()).to_string()));
    }

    #[test]
    fn stateful_generate_failure_with_a_schema_is_a_client_error() {
        let err = || {
            OvError::Native(
                "Exception from src/core.cpp:1:\n[10:00:00] src/grammar.cc:42: bad schema\n".into(),
            )
        };
        let c = generate_failure_chunk(&schema_task("s", SCHEMA_A), err(), false);
        assert!(c.invalid_request);
        assert!(c.is_final);
        assert_eq!(
            c.error.as_deref(),
            Some("response_format json_schema: bad schema")
        );

        // Not the client's schema, or not the schema's fault: unchanged.
        for (t, resource) in [
            (task("p", 8), false),
            (schema_task("j", JSON_OBJECT_PROBE), false),
            (schema_task("r", SCHEMA_A), true),
        ] {
            let c = generate_failure_chunk(&t, err(), resource);
            assert!(!c.invalid_request, "{}", t.task_id);
            assert_eq!(c.error, Some(err().to_string()), "{}", t.task_id);
        }
    }
    const SCHEMA_B: &str = r#"{"type":"object","properties":{"b":{"type":"string"}}}"#;

    #[test]
    fn build_gen_config_sets_json_schema() {
        let sp = SamplingParams::default();
        let cfg = build_gen_config(0, 0, false, 8, 0.0, false, &sp, Some(SCHEMA_A.to_owned()));
        assert_eq!(cfg.json_schema.as_deref(), Some(SCHEMA_A));
        let cfg = build_gen_config(0, 0, false, 8, 0.0, false, &sp, None);
        assert_eq!(cfg.json_schema, None);
    }

    #[test]
    fn stateful_gen_config_keeps_speculative_knobs_with_a_schema() {
        let cfg = stateful_gen_config(
            3,
            2,
            false,
            16,
            0.0,
            false,
            &SamplingParams::default(),
            Some(SCHEMA_A.to_owned()),
        );
        assert_eq!(cfg.json_schema.as_deref(), Some(SCHEMA_A));
        assert_eq!(cfg.num_assistant_tokens, 5);
        assert_eq!(cfg.max_ngram_size, 2);
        assert_eq!(cfg.max_new_tokens, 16);
    }

    /// An integer with no bound goes to GenAI with the `i64` range, so a
    /// small model can't repeat digits until max_tokens; a bound the client set is
    /// kept, nested and `$ref`'d integers and `["integer","null"]` are bounded,
    /// and key order stays the client's.
    #[test]
    fn a_schema_with_too_many_integers_goes_to_genai_as_written() {
        // Each bounded integer is a range xgrammar compiles on its own: 1000
        // of them took 1.37 s against 0.10 s unbounded (xgrammar 0.1.31,
        // Qwen2.5 tokenizer, one thread). The cap keeps that extra compile
        // small; past it the client's schema goes as written.
        let many = |n: usize| {
            let props: Vec<String> = (0..n)
                .map(|i| format!(r#""p{i}":{{"type":"integer"}}"#))
                .collect();
            format!(
                r#"{{"type":"object","properties":{{{}}}}}"#,
                props.join(",")
            )
        };
        let at_cap = many(GENAI_MAX_BOUNDED_INTEGERS);
        assert_ne!(
            genai_json_schema(&schema_task("s", &at_cap)).unwrap(),
            at_cap,
            "up to the cap, integers are bounded"
        );
        let over = many(GENAI_MAX_BOUNDED_INTEGERS + 1);
        assert_eq!(genai_json_schema(&schema_task("s", &over)).unwrap(), over);
    }

    #[test]
    fn the_schema_sent_to_genai_bounds_its_integers() {
        let (max, min) = (
            cascadia_grammar::ADDED_INTEGER_MAXIMUM,
            cascadia_grammar::ADDED_INTEGER_MINIMUM,
        );
        let sent = genai_json_schema(&schema_task("s", SCHEMA_A)).unwrap();
        assert_eq!(
            sent,
            r#"{"type":"object","properties":{"a":{"type":"integer","maximum":9223372036854775807,"minimum":-9223372036854775807}}}"#
        );
        let body = r##"{"type":"object","properties":{"z":{"$ref":"#/$defs/N"},"y":{"type":["integer","null"]},"x":{"type":"array","items":{"type":"integer","minimum":0}},"w":{"type":"number"}},"$defs":{"N":{"type":"integer","maximum":7}}}"##;
        let sent: serde_json::Value =
            serde_json::from_str(&genai_json_schema(&schema_task("s", body)).unwrap()).unwrap();
        assert_eq!(
            sent["$defs"]["N"],
            serde_json::json!({"type":"integer","maximum":7,"minimum":min})
        );
        assert_eq!(sent["properties"]["y"]["maximum"], max);
        assert_eq!(
            sent["properties"]["x"]["items"],
            serde_json::json!({"type":"integer","minimum":0,"maximum":max})
        );
        assert_eq!(
            sent["properties"]["w"],
            serde_json::json!({"type":"number"})
        );
        let keys: Vec<&str> = sent["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, ["z", "y", "x", "w"]);
        // Not JSON: sent as it is, for GenAI to report.
        assert_eq!(
            genai_json_schema(&schema_task("s", "{nope")).as_deref(),
            Some("{nope")
        );
        assert_eq!(genai_json_schema(&task("p", 8)), None);
    }

    /// The CB engine hands GenAI the bounded schema and checks that text,
    /// while its budget of distinct schemas counts the client's text.
    #[test]
    fn the_cb_engine_sends_and_checks_the_bounded_schema() {
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        e.submit(schema_task("s", SCHEMA_A)).unwrap();
        let sent = st.lock().unwrap().last_schema.clone().unwrap();
        assert!(sent.contains(r#""maximum":9223372036854775807"#), "{sent}");
        assert!(e.schema_budget.seen.contains(SCHEMA_A));
        let mut validated = None;
        check_grammar(&schema_task("s", SCHEMA_A), None, |s| {
            validated = Some(s.to_owned());
            Ok(())
        })
        .unwrap();
        assert_eq!(validated.as_deref(), Some(sent.as_str()));
    }

    /// The xgrammar guard prices a bounded integer per digit of its bounds
    /// and refuses a bound past `int64`: the `i64` range the bounding adds
    /// passes it, for a signed and a non-negative integer.
    #[test]
    fn a_bounded_integer_passes_the_xgrammar_guard() {
        for body in [
            r#"{"type":"object","properties":{"id":{"type":"integer"}}}"#,
            r#"{"type":"object","properties":{"id":{"type":"integer","minimum":0}}}"#,
            r#"{"type":"object","properties":{"id":{"type":["integer","null"],"exclusiveMinimum":0}}}"#,
        ] {
            let mut validated = None;
            check_grammar(&schema_task("s", body), None, |s| {
                validated = Some(s.to_owned());
                Ok(())
            })
            .unwrap_or_else(|e| panic!("{body}: {e}"));
            let sent: serde_json::Value = serde_json::from_str(&validated.unwrap()).unwrap();
            assert_eq!(
                sent["properties"]["id"]["maximum"], 9223372036854775807i64,
                "{body}"
            );
        }
    }

    #[test]
    fn check_grammar_paths() {
        // No grammar: validate must not run.
        let plain = task("p", 8);
        assert!(check_grammar(
            &plain,
            Some(&(UnenforcedReason::ProbeFailed, "x".into())),
            |_| panic!("validate called")
        )
        .is_ok());

        let t = schema_task("s", SCHEMA_A);
        let gate = (UnenforcedReason::ProbeFailed, "no xgrammar".to_owned());
        let err = check_grammar(&t, Some(&gate), |_| Ok(())).unwrap_err();
        match err {
            EngineError::InvalidConfig(m) => assert_eq!(
                m,
                "structured output is not available for this model: no xgrammar"
            ),
            other => panic!("{other:?}"),
        }

        let err =
            check_grammar(&t, None, |_| Err(OvError::Native("bad schema".into()))).unwrap_err();
        match err {
            EngineError::InvalidConfig(m) => {
                assert_eq!(m, "response_format json_schema: bad schema")
            }
            other => panic!("{other:?}"),
        }

        let mut seen = None;
        assert!(check_grammar(&t, None, |s| {
            seen = Some(s.to_owned());
            Ok(())
        })
        .is_ok());
        assert_eq!(
            seen.as_deref(),
            genai_json_schema(&t).as_deref(),
            "validates the schema GenAI is sent"
        );
    }

    fn soft_schema_task(id: &str, body: &str) -> GenerationTask {
        task(id, 8).with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(body))
    }

    fn unenforced(reason: UnenforcedReason) -> u64 {
        cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
            .with_label_values(&[reason.as_str()])
            .get()
    }

    #[test]
    fn check_grammar_drops_best_effort_when_gated() {
        let t = soft_schema_task("s", SCHEMA_A);
        for reason in [
            UnenforcedReason::Npu,
            UnenforcedReason::DraftModel,
            UnenforcedReason::GenaiVersion,
            UnenforcedReason::ProbeFailed,
        ] {
            let gate = (reason, "gated".to_owned());
            let verdict = check_grammar(&t, Some(&gate), |_| panic!("validate called")).unwrap();
            assert_eq!(verdict, GrammarVerdict::Drop(reason));
        }
        // Not gated and valid: applied.
        assert_eq!(
            check_grammar(&t, None, |_| Ok(())).unwrap(),
            GrammarVerdict::Apply
        );
        assert_eq!(
            check_grammar(&task("p", 8), None, |_| panic!("validate called")).unwrap(),
            GrammarVerdict::None
        );
    }

    #[test]
    fn check_grammar_drops_best_effort_when_validation_fails() {
        let t = soft_schema_task("s", SCHEMA_A);
        let verdict =
            check_grammar(&t, None, |_| Err(OvError::Native("bad schema".into()))).unwrap();
        assert_eq!(
            verdict,
            GrammarVerdict::Drop(UnenforcedReason::SchemaRejected)
        );
    }

    #[test]
    fn admit_grammar_clears_a_dropped_best_effort_grammar() {
        let gate = (UnenforcedReason::Npu, "npu".to_owned());
        let before = unenforced(UnenforcedReason::Npu);
        let mut t = soft_schema_task("s", SCHEMA_A);
        admit_grammar(&mut t, Some(&gate), |_| panic!("validate called")).unwrap();
        assert_eq!(t.grammar, None);
        assert!(unenforced(UnenforcedReason::Npu) > before);

        let before = unenforced(UnenforcedReason::SchemaRejected);
        let mut t = soft_schema_task("s", SCHEMA_A);
        admit_grammar(&mut t, None, |_| Err(OvError::Native("bad".into()))).unwrap();
        assert_eq!(t.grammar, None);
        assert!(unenforced(UnenforcedReason::SchemaRejected) > before);
    }

    #[test]
    fn admit_grammar_keeps_an_applicable_one() {
        let mut t = soft_schema_task("s", SCHEMA_A);
        admit_grammar(&mut t, None, |_| Ok(())).unwrap();
        assert_eq!(t.grammar.as_ref().map(|g| g.body.as_str()), Some(SCHEMA_A));
        let mut t = schema_task("s", SCHEMA_A);
        admit_grammar(&mut t, None, |_| Ok(())).unwrap();
        assert!(t.grammar.is_some());
        let mut plain = task("p", 8);
        admit_grammar(&mut plain, None, |_| panic!("validate called")).unwrap();
        assert_eq!(plain.grammar, None);
    }

    #[test]
    fn admit_grammar_refuses_non_best_effort_as_today() {
        let gate = (UnenforcedReason::Npu, "no xgrammar".to_owned());
        let mut t = schema_task("s", SCHEMA_A);
        match admit_grammar(&mut t, Some(&gate), |_| Ok(())).unwrap_err() {
            EngineError::InvalidConfig(m) => assert_eq!(
                m,
                "structured output is not available for this model: no xgrammar"
            ),
            other => panic!("{other:?}"),
        }
        assert!(t.grammar.is_some());
        let mut t = schema_task("s", SCHEMA_A);
        match admit_grammar(&mut t, None, |_| Err(OvError::Native("bad schema".into())))
            .unwrap_err()
        {
            EngineError::InvalidConfig(m) => {
                assert_eq!(m, "response_format json_schema: bad schema")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn cb_submit_drops_a_best_effort_grammar_the_model_cannot_apply() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.structured_unavailable = Some((UnenforcedReason::ProbeFailed, "probe".into()));
        let before = unenforced(UnenforcedReason::ProbeFailed);
        e.submit(soft_schema_task("a", SCHEMA_A)).unwrap();
        assert!(!st.lock().unwrap().last_added_grammar, "sent unconstrained");
        assert_eq!(e.active[0].grammar_hash, None);
        assert!(unenforced(UnenforcedReason::ProbeFailed) > before);
        // A strict one is still refused.
        assert!(matches!(
            e.submit(schema_task("b", SCHEMA_A)),
            Err(EngineError::InvalidConfig(_))
        ));
    }

    #[test]
    fn cb_submit_rejects_an_invalid_schema_before_enrolling() {
        let st = Arc::new(Mutex::new(MockState {
            validate_err: Some("unsupported keyword".into()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        let err = e.submit(schema_task("t1", SCHEMA_A)).unwrap_err();
        assert!(matches!(err, EngineError::InvalidConfig(_)), "{err:?}");
        assert!(err.to_string().contains("unsupported keyword"), "{err}");
        assert!(st.lock().unwrap().added.is_empty());
        assert!(e.active.is_empty());
        // A plain task never runs the validator.
        e.submit(task("t2", 8)).unwrap();
        assert_eq!(st.lock().unwrap().validate_calls, 1);
    }

    #[test]
    fn a_new_schema_past_the_budget_is_refused_and_a_seen_one_still_runs() {
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        let body = |i: usize| {
            format!(r#"{{"type":"object","properties":{{"f{i}":{{"type":"integer"}}}}}}"#)
        };
        for i in 0..MAX_DISTINCT_SCHEMAS {
            e.submit(schema_task(&format!("t{i}"), &body(i))).unwrap();
        }
        // One more distinct schema: refused, in the class a gateway moves to
        // another node.
        match e.submit(schema_task("over", &body(MAX_DISTINCT_SCHEMAS))) {
            Err(EngineError::InvalidConfig(m)) => assert_eq!(m, BUDGET_FULL_400),
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
        // A schema it already let through is served from GenAI's cache.
        e.submit(schema_task("again", &body(0))).unwrap();
        // Plain requests are never counted or refused.
        e.submit(GenerationTask::new("plain", "hi")).unwrap();
    }

    /// The 400 a new schema gets once the budget is full, before the
    /// rebuild floor of a pipeline built at the mock clock's start has
    /// passed (no jitter). The node maps it by its prefix, "structured
    /// output is not available".
    const BUDGET_FULL_400: &str = "structured output is not available for this model: \
        this worker has reached its limit of 64 distinct response_format schemas per pipeline \
        (GenAI keeps each compiled grammar for the pipeline's life); schemas it has already \
        served keep working, and the worker rebuilds its pipeline to clear the limit at most \
        once every 10 minutes; the next rebuild can start in 600 s, on the first new schema \
        after that";

    /// The 400 for a new schema that rebuilt the pipeline and found the
    /// new budget already filled by the schemas still queued.
    const BUDGET_FULL_REBUILT_400: &str = "structured output is not available for this model: \
        this worker has reached its limit of 64 distinct response_format schemas per pipeline \
        (GenAI keeps each compiled grammar for the pipeline's life); schemas it has already \
        served keep working, and the worker has just rebuilt its pipeline to clear the limit, \
        and the requests waiting their turn filled it again; retry the request once they \
        finish";

    /// The 400 for the new schema whose refusal starts a CB drain.
    const BUDGET_FULL_DRAIN_400: &str = "structured output is not available for this model: \
        this worker has reached its limit of 64 distinct response_format schemas per pipeline \
        (GenAI keeps each compiled grammar for the pipeline's life); schemas it has already \
        served keep working, and the worker rebuilds its pipeline to clear the limit once the \
        requests in flight finish (within 15 s); retry the request after that";

    /// A full budget refuses each new schema with the same 400, counts every
    /// refusal, and warns once, however many it refuses.
    #[test]
    fn a_full_budget_refuses_with_the_limit_counts_and_warns_once() {
        // The budget as the stateful engine's submit uses it (check, then record).
        let mut budget = SchemaBudget::default();
        for i in 0..MAX_DISTINCT_SCHEMAS {
            let t = schema_task("t", &full_budget_body(i));
            budget.check(&t).unwrap();
            budget.record(&t);
        }
        assert_eq!((budget.refused, budget.full_warnings), (0, 0));
        for n in 1..=5u64 {
            let t = schema_task("over", &full_budget_body(1000 + n as usize));
            assert_eq!(budget.check(&t), Err(BudgetFull));
            assert_eq!(budget.refused, n);
        }
        assert_eq!(budget.full_warnings, 1);
        // A schema already served is not a refusal.
        budget
            .check(&schema_task("again", &full_budget_body(0)))
            .unwrap();
        assert_eq!(budget.refused, 5);

        // The CB engine.
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        for i in 0..MAX_DISTINCT_SCHEMAS {
            e.submit(schema_task(&format!("t{i}"), &full_budget_body(i)))
                .unwrap();
        }
        for n in 1..=3u64 {
            match e.submit(schema_task("over", &full_budget_body(1000 + n as usize))) {
                Err(EngineError::InvalidConfig(m)) => assert_eq!(m, BUDGET_FULL_400),
                other => panic!("expected InvalidConfig, got {other:?}"),
            }
        }
        assert_eq!(
            (e.schema_budget.refused, e.schema_budget.full_warnings),
            (3, 1)
        );
    }

    fn full_budget_body(i: usize) -> String {
        format!(r#"{{"type":"object","properties":{{"f{i}":{{"type":"integer"}}}}}}"#)
    }

    /// json_object is one fixed grammar per pipeline: a full budget never
    /// refuses it, even as its first request, and it takes no slot. The API
    /// sends this same text for `json_object` and for a `json_schema` whose
    /// schema is missing, `null`, `true` or `{}` (pinned in cascadia-api's
    /// `every_any_object_spelling_reaches_the_engine_as_the_fixed_text`).
    #[test]
    fn a_full_schema_budget_never_refuses_json_object() {
        // The CB engine.
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        for i in 0..MAX_DISTINCT_SCHEMAS {
            e.submit(schema_task(&format!("t{i}"), &full_budget_body(i)))
                .unwrap();
        }
        e.submit(schema_task("obj", JSON_OBJECT_PROBE)).unwrap();
        assert_eq!(e.schema_budget.seen.len(), MAX_DISTINCT_SCHEMAS);
        // The budget as the stateful engine's submit uses it (check, then record).
        let mut budget = SchemaBudget::default();
        for i in 0..MAX_DISTINCT_SCHEMAS {
            let t = schema_task("t", &full_budget_body(i));
            budget.check(&t).unwrap();
            budget.record(&t);
        }
        assert!(budget
            .check(&schema_task("over", &full_budget_body(999)))
            .is_err());
        let obj = schema_task("obj", JSON_OBJECT_PROBE);
        budget.check(&obj).unwrap();
        budget.record(&obj);
        assert!(!budget.seen.contains(JSON_OBJECT_PROBE));
    }

    #[test]
    fn check_grammar_refuses_a_schema_xgrammar_would_take_minutes_on() {
        // 6000 optional properties: the schema that held a worker in
        // xgrammar's compile for over 15 minutes.
        let props: Vec<String> = (0..6000).map(|i| format!("\"p{i}\":{{}}")).collect();
        let wide = format!(
            r#"{{"type":"object","properties":{{{}}}}}"#,
            props.join(",")
        );
        let t = schema_task("w", &wide);
        let err = check_grammar(&t, None, |_| panic!("validate called")).unwrap_err();
        match err {
            EngineError::InvalidConfig(m) => assert!(
                m.starts_with(
                    "response_format json_schema: xgrammar would take too long to compile a \
                     grammar for this schema"
                ),
                "{m}"
            ),
            other => panic!("{other:?}"),
        }

        // Through submit: refused before `validate`, nothing enrolled.
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        let err = e.submit(schema_task("t1", &wide)).unwrap_err();
        assert!(
            err.to_string().contains("xgrammar would take too long"),
            "{err}"
        );
        assert_eq!(st.lock().unwrap().validate_calls, 0);
        assert!(st.lock().unwrap().added.is_empty());
        // An ordinary schema still reaches `validate`.
        e.submit(schema_task("t2", SCHEMA_A)).unwrap();
        assert_eq!(st.lock().unwrap().validate_calls, 1);
    }

    /// A forced tool call's best-effort grammar whose `arguments` object has
    /// `n` optional string properties.
    fn forced_tool_schema(n: usize) -> String {
        let props: Vec<String> = (0..n)
            .map(|i| format!("\"p{i}\":{{\"type\":\"string\"}}"))
            .collect();
        format!(
            r#"{{"type":"object","properties":{{"name":{{"const":"lookup"}},"arguments":{{"type":"object","properties":{{{}}}}}}},"required":["name","arguments"]}}"#,
            props.join(",")
        )
    }

    #[test]
    fn a_best_effort_grammar_xgrammar_would_take_minutes_on_is_dropped() {
        // ~1500 optional properties: well over xgrammar's compile limit.
        let wide = forced_tool_schema(1500);
        let t = soft_schema_task("w", &wide);
        assert_eq!(
            check_grammar(&t, None, |_| panic!("validate called")).unwrap(),
            GrammarVerdict::Drop(UnenforcedReason::TooComplex)
        );

        // Through submit: sent unconstrained, counted, never validated, and
        // not counted against the schema budget.
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        let before = unenforced(UnenforcedReason::TooComplex);
        e.submit(soft_schema_task("t1", &wide)).unwrap();
        assert!(!st.lock().unwrap().last_added_grammar, "sent unconstrained");
        assert_eq!(st.lock().unwrap().validate_calls, 0);
        assert_eq!(e.active[0].grammar_hash, None);
        assert!(unenforced(UnenforcedReason::TooComplex) > before);
        assert_eq!(e.schema_budget.len(), 0);

        // The same schema, strict: the 400 as before.
        let err = e.submit(schema_task("t2", &wide)).unwrap_err();
        assert!(
            matches!(&err, EngineError::InvalidConfig(m) if m.contains("xgrammar would take too long")),
            "{err:?}"
        );
    }

    #[test]
    fn a_best_effort_grammar_xgrammar_would_reject_is_dropped_as_rejected() {
        // An unknown `type`: xgrammar's converter refuses it, so the drop is
        // counted as schema_rejected, not too_complex.
        let odd = r#"{"type":"object","properties":{"a":{"type":"frobnicate"}}}"#;
        let t = soft_schema_task("r", odd);
        assert_eq!(
            check_grammar(&t, None, |_| panic!("validate called")).unwrap(),
            GrammarVerdict::Drop(UnenforcedReason::SchemaRejected)
        );
        let err = check_grammar(&schema_task("r2", odd), None, |_| Ok(())).unwrap_err();
        assert!(
            matches!(&err, EngineError::InvalidConfig(m) if m.contains("xgrammar would reject")),
            "{err:?}"
        );
    }

    #[test]
    fn a_best_effort_grammar_past_the_schema_budget_is_dropped() {
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        for i in 0..MAX_DISTINCT_SCHEMAS {
            e.submit(soft_schema_task(
                &format!("t{i}"),
                &forced_tool_schema(i + 1),
            ))
            .unwrap();
        }
        assert_eq!(e.schema_budget.len(), MAX_DISTINCT_SCHEMAS);
        // The 65th distinct forced-tool schema: dropped, not a 400, and the
        // budget is unchanged.
        let before = unenforced(UnenforcedReason::TooComplex);
        e.submit(soft_schema_task(
            "over",
            &forced_tool_schema(MAX_DISTINCT_SCHEMAS + 1),
        ))
        .unwrap();
        assert!(!st.lock().unwrap().last_added_grammar, "sent unconstrained");
        assert_eq!(e.active.last().unwrap().grammar_hash, None);
        assert!(unenforced(UnenforcedReason::TooComplex) > before);
        assert_eq!(e.schema_budget.len(), MAX_DISTINCT_SCHEMAS);
        // A drop is not a budget refusal: not counted, no budget-full warning.
        assert_eq!(
            (e.schema_budget.refused, e.schema_budget.full_warnings),
            (0, 0)
        );
        // A schema already let through still runs constrained.
        e.submit(soft_schema_task("again", &forced_tool_schema(1)))
            .unwrap();
        assert!(st.lock().unwrap().last_added_grammar);
        // json_object, strict or best-effort, never meets the budget: applied.
        for t in [
            schema_task("obj", JSON_OBJECT_PROBE),
            soft_schema_task("soft-obj", JSON_OBJECT_PROBE),
        ] {
            e.submit(t).unwrap();
            assert!(st.lock().unwrap().last_added_grammar, "json_object applied");
        }
        assert_eq!(
            (e.schema_budget.refused, e.schema_budget.full_warnings),
            (0, 0)
        );
        // The 65th, strict: the parent's 400, matched by its stable prefix.
        match e.submit(schema_task(
            "strict",
            &forced_tool_schema(MAX_DISTINCT_SCHEMAS + 1),
        )) {
            Err(EngineError::InvalidConfig(m)) => assert!(
                m.starts_with("structured output is not available for this model: "),
                "{m}"
            ),
            other => panic!("expected InvalidConfig, got {other:?}"),
        }
        assert_eq!(
            (e.schema_budget.refused, e.schema_budget.full_warnings),
            (1, 1)
        );
        assert_eq!(e.schema_budget.len(), MAX_DISTINCT_SCHEMAS);

        // The budget as the stateful engine's submit uses it (admit, then record).
        let mut budget = SchemaBudget::default();
        for i in 0..MAX_DISTINCT_SCHEMAS {
            let mut t = soft_schema_task("t", &forced_tool_schema(i + 1));
            budget.admit(&mut t, false).unwrap();
            budget.record(&t);
        }
        let mut over = soft_schema_task("over", &forced_tool_schema(MAX_DISTINCT_SCHEMAS + 1));
        budget.admit(&mut over, false).unwrap();
        assert_eq!(over.grammar, None, "dropped");
        budget.record(&over);
        assert_eq!(budget.len(), MAX_DISTINCT_SCHEMAS);
        assert_eq!((budget.refused, budget.full_warnings), (0, 0));
        let mut obj = soft_schema_task("obj", JSON_OBJECT_PROBE);
        budget.admit(&mut obj, false).unwrap();
        assert!(obj.grammar.is_some(), "json_object kept");
        assert_eq!((budget.refused, budget.full_warnings), (0, 0));
    }

    /// A forced tool call whose parameters have an unbounded integer: GenAI
    /// is sent the schema with it bounded, the xgrammar guard and the
    /// validate call see that bounded text, and the grammar is applied (not
    /// dropped); the budget counts the client's text.
    #[test]
    fn a_forced_tool_with_an_unbounded_integer_is_sent_bounded_and_enforced() {
        let body = r##"{"type":"array","minItems":1,"maxItems":1,"items":{"anyOf":[{"type":"object","properties":{"name":{"type":"string","enum":["f"]},"parameters":{"type":"object","properties":{"n":{"type":"integer"},"m":{"$ref":"#/$defs/t0_M"}},"required":["n","m"]}},"required":["name","parameters"],"additionalProperties":false}]},"$defs":{"t0_M":{"type":"integer"}}}"##;
        let (max, min) = (
            cascadia_grammar::ADDED_INTEGER_MAXIMUM,
            cascadia_grammar::ADDED_INTEGER_MINIMUM,
        );
        let t = soft_schema_task("f", body);
        let sent = genai_json_schema(&t).unwrap();
        let v: serde_json::Value = serde_json::from_str(&sent).unwrap();
        assert_eq!(
            v["items"]["anyOf"][0]["properties"]["parameters"]["properties"]["n"],
            serde_json::json!({"type":"integer","maximum":max,"minimum":min})
        );
        assert_eq!(
            v["$defs"]["t0_M"],
            serde_json::json!({"type":"integer","maximum":max,"minimum":min})
        );
        let mut validated = None;
        assert_eq!(
            check_grammar(&t, None, |s| {
                validated = Some(s.to_owned());
                Ok(())
            })
            .unwrap(),
            GrammarVerdict::Apply
        );
        assert_eq!(validated.as_deref(), Some(sent.as_str()));

        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        e.submit(soft_schema_task("f", body)).unwrap();
        assert_eq!(
            st.lock().unwrap().last_schema.as_deref(),
            Some(sent.as_str())
        );
        assert!(e.active[0].grammar_hash.is_some(), "enforced, not dropped");
        assert!(e.schema_budget.seen.contains(body));
    }

    #[test]
    fn a_dropped_best_effort_grammar_is_not_counted_against_the_budget() {
        // Dropped by validation and by the probe gate: neither is recorded.
        let st = Arc::new(Mutex::new(MockState {
            validate_err: Some("unsupported keyword".into()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(soft_schema_task("a", SCHEMA_A)).unwrap();
        assert_eq!(e.schema_budget.len(), 0);
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine(&st);
        e.structured_unavailable = Some((UnenforcedReason::ProbeFailed, "probe".into()));
        e.submit(soft_schema_task("b", SCHEMA_A)).unwrap();
        assert_eq!(e.schema_budget.len(), 0);
    }

    #[test]
    fn cb_submit_validates_after_queue_cap() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        for i in 0..crate::dist_spec::MAX_PENDING_TASKS {
            e.submit(task(&format!("f{i}"), 8)).unwrap();
        }
        let err = e.submit(schema_task("s", SCHEMA_A)).unwrap_err();
        assert!(matches!(err, EngineError::QueueFull { .. }), "{err:?}");
        assert_eq!(st.lock().unwrap().validate_calls, 0);
    }

    /// A new schema whose step fails beside plain requests: every request in
    /// the step fails, the failure is blamed on the schema (refused at once)
    /// and not counted as the device's, and the worker keeps admitting.
    #[test]
    fn cb_a_new_schema_failing_beside_plain_requests_is_blamed_not_counted() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        // A few rounds in a row, so each one starts after a failed step.
        for i in 0..4 {
            let schema = numbered_schema(i);
            e.submit(schema_task(&format!("s{i}"), &schema)).unwrap();
            e.submit(task(&format!("p{i}"), 8)).unwrap();
            let out = e.step().unwrap();
            assert_eq!(out.len(), 2, "every in-flight request still fails");
            assert_eq!(e.step_failures, 0, "a new schema in the step: not counted");
            let err = e.submit(schema_task("again", &schema)).unwrap_err();
            assert!(matches!(err, EngineError::InvalidConfig(_)), "{err:?}");
            assert!(err.to_string().contains("failed to compile"), "{err}");
        }
        e.submit(task("plain", 8)).unwrap();
        e.submit(schema_task("other", SCHEMA_B)).unwrap();
    }

    #[test]
    fn cb_step_failure_after_the_grammar_task_produced_still_counts() {
        let st = Arc::new(Mutex::new(MockState::default()));
        st.lock()
            .unwrap()
            .reads
            .push(VecDeque::from(vec![Ok(read_of(
                CbStatus::Running,
                1,
                "{",
                CbFinish::Unknown,
            ))]));
        let mut e = mock_engine(&st);
        e.submit(schema_task("t1", SCHEMA_A)).unwrap();
        let out = e.step().unwrap();
        assert!(out[0].1.error.is_none());
        st.lock().unwrap().step_fails = true;
        let _ = e.step().unwrap();
        assert_eq!(e.step_failures, 1);
        st.lock().unwrap().step_fails = false;
        e.submit(schema_task("t2", SCHEMA_A)).unwrap();
    }

    /// A distinct schema per `i`.
    fn numbered_schema(i: u32) -> String {
        format!(r#"{{"type":"object","properties":{{"p{i}":{{"type":"string"}}}}}}"#)
    }

    /// Failed steps in a row, each with a new schema: each failure is blamed
    /// on its schema (one alone in its failed step is refused from then on)
    /// and counted as suspect, not as the device's, and the worker keeps
    /// admitting plain and new-schema requests.
    #[test]
    fn cb_failures_with_new_schemas_quarantine_each_schema_and_keep_admitting() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("t1", SCHEMA_A)).unwrap();
        let _ = e.step().unwrap();
        e.submit(schema_task("t2", SCHEMA_B)).unwrap();
        let _ = e.step().unwrap();
        assert_eq!(e.step_failures, 0);
        // B was the only schema in its failed step: refused from then on.
        let err = e.submit(schema_task("t3", SCHEMA_B)).unwrap_err();
        assert!(err.to_string().contains("failed to compile"), "{err}");
        for (i, id) in ["t4", "t5"].into_iter().enumerate() {
            e.submit(schema_task(id, &numbered_schema(i as u32)))
                .unwrap();
            let _ = e.step().unwrap();
        }
        assert_eq!(e.step_failures, 0);
        assert_eq!(e.suspect_failures, 4);
        e.submit(task("plain", 8)).unwrap();
        e.submit(schema_task("t6", SCHEMA_C)).unwrap();
    }

    fn finished_read() -> CbRead {
        read_of(CbStatus::Finished, 1, "", CbFinish::Stop)
    }

    /// Drive `n` failed steps, each with one new plain request.
    fn fail_plain_steps(e: &mut OvGenaiCbEngine, n: u32, tag: &str) {
        for i in 0..n {
            e.submit(task(&format!("{tag}{i}"), 8)).unwrap();
            let _ = e.step().unwrap();
        }
    }

    /// Ten failed steps, each with a new schema, on a device whose canary
    /// succeeds: every schema is blamed, one canary runs at the eighth
    /// suspect failure and restarts the count, none is counted as the
    /// device's, and a plain request is still admitted.
    #[test]
    fn cb_new_schema_failures_on_a_healthy_device_blame_each_schema_and_run_one_canary() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            fail_only_with_grammar: true,
            default_read: Some(finished_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        for i in 0..10 {
            let schema = numbered_schema(i);
            e.submit(schema_task(&format!("s{i}"), &schema)).unwrap();
            let _ = e.step().unwrap();
            assert_eq!(e.step_failures, 0, "failure {}", i + 1);
            assert!(
                e.submit(schema_task("again", &schema)).is_err(),
                "schema {i} is blamed"
            );
        }
        // Ten client requests and one canary at the eighth failure.
        assert_eq!(st.lock().unwrap().added.len(), 11);
        assert_eq!(e.suspect_failures, 2);
        e.submit(task("plain", 8)).unwrap();
    }

    /// Eight failed steps with new schemas, then a failed canary: the eighth
    /// counts as the device's step failure (a log counter, nothing latches)
    /// and blames no schema: that step's schema is still admitted.
    #[test]
    fn cb_a_failed_canary_counts_the_step_and_blames_no_schema() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            default_read: Some(finished_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        for i in 0..MAX_SUSPECT_FAILURES {
            e.submit(schema_task(&format!("s{i}"), &numbered_schema(i)))
                .unwrap();
            let _ = e.step().unwrap();
        }
        assert_eq!(e.step_failures, 1, "the canary failed: the eighth counts");
        // The counted failure blamed no schema.
        let last = numbered_schema(MAX_SUSPECT_FAILURES - 1);
        st.lock().unwrap().step_fails = false;
        e.submit(schema_task("last", &last)).unwrap();
    }

    /// Failed plain steps never latch the worker and never run a canary:
    /// each one rebuilds the pipeline, and the next request is admitted.
    #[test]
    fn cb_failed_plain_steps_never_latch_or_run_a_canary() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            default_read: Some(finished_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        fail_plain_steps(&mut e, MAX_REBUILD_FAILURES + 2, "t");
        assert_eq!(e.step_failures, MAX_REBUILD_FAILURES + 2);
        let before = st.lock().unwrap().added.len();
        st.lock().unwrap().step_fails = false;
        e.submit(task("next", 8)).expect("admitted");
        assert_eq!(
            st.lock().unwrap().added.len(),
            before + 1,
            "only the client request was enrolled"
        );
        let out = e.step().unwrap();
        assert!(out[0].1.error.is_none(), "{out:?}");
        assert_eq!(e.step_failures, 0);
        assert_eq!(e.suspect_failures, 0);
    }

    #[test]
    fn cb_schemas_blamed_while_the_device_was_failing_are_released() {
        // A failed canary, then a successful one, ends the run.
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            default_read: Some(finished_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        for i in 0..MAX_SUSPECT_FAILURES {
            e.submit(schema_task(&format!("s{i}"), &numbered_schema(i)))
                .unwrap();
            let _ = e.step().unwrap();
        }
        assert!(e.submit(schema_task("x", &numbered_schema(0))).is_err());
        st.lock().unwrap().fail_only_with_grammar = true;
        e.submit(schema_task("n", SCHEMA_A)).unwrap();
        let _ = e.step().unwrap();
        assert_eq!(e.step_failures, 0, "the canary succeeded");
        e.submit(schema_task("x", &numbered_schema(0)))
            .expect("released");
        e.cancel(&"x".to_string());
        let err = e.submit(schema_task("a", SCHEMA_A)).unwrap_err();
        assert!(err.to_string().contains("failed to compile"), "{err}");
    }

    #[test]
    fn cb_ordinary_success_after_a_failed_canary_releases_the_blame() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            default_read: Some(finished_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        for i in 0..MAX_SUSPECT_FAILURES {
            e.submit(schema_task(&format!("s{i}"), &numbered_schema(i)))
                .unwrap();
            let _ = e.step().unwrap();
        }
        assert!(e.canary_failed_in_run);
        assert!(e.submit(schema_task("x", &numbered_schema(0))).is_err());
        st.lock().unwrap().step_fails = false;
        st.lock().unwrap().default_read = Some(idle_read());
        e.submit(task("p", 8)).unwrap();
        let _ = e.step().unwrap();
        e.submit(schema_task("x", &numbered_schema(0)))
            .expect("released: the device failed during that run");
        assert!(e.blamed_in_run.is_empty());
        assert!(!e.canary_failed_in_run);
    }

    #[test]
    fn cb_release_keeps_strikes_from_earlier_runs() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            default_read: Some(finished_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        let a = e.schema_hash(SCHEMA_A);
        // Earlier run, ended by an ordinary success: A keeps one strike.
        e.submit(schema_task("a1", SCHEMA_A)).unwrap();
        e.submit(schema_task("b1", SCHEMA_B)).unwrap();
        let _ = e.step().unwrap();
        st.lock().unwrap().step_fails = false;
        e.submit(task("p", 8)).unwrap();
        let _ = e.step().unwrap();
        e.cancel(&"p".to_string());
        assert_eq!(e.strikes.strikes.get(&a).map(|s| s.0), Some(1));

        // A run on a failing device: A is struck again (and refused), then a
        // failed and a successful canary release what this run added.
        st.lock().unwrap().step_fails = true;
        e.submit(schema_task("a2", SCHEMA_A)).unwrap();
        e.submit(schema_task("c2", SCHEMA_C)).unwrap();
        let _ = e.step().unwrap();
        assert!(e.submit(schema_task("a3", SCHEMA_A)).is_err());
        for i in 1..MAX_SUSPECT_FAILURES {
            e.submit(schema_task(&format!("s{i}"), &numbered_schema(i)))
                .unwrap();
            let _ = e.step().unwrap();
        }
        assert!(e.canary_failed_in_run);
        st.lock().unwrap().fail_only_with_grammar = true;
        e.submit(schema_task("n", &numbered_schema(100))).unwrap();
        let _ = e.step().unwrap();
        assert!(!e.canary_failed_in_run);
        assert_eq!(
            e.strikes.strikes.get(&a).map(|s| s.0),
            Some(1),
            "the earlier run's strike stays"
        );
        assert_eq!(e.strikes.strikes.get(&e.schema_hash(SCHEMA_C)), None);
        e.submit(schema_task("a4", SCHEMA_A)).expect("released");
    }

    #[test]
    fn cb_schemas_blamed_before_an_ordinary_success_stay_refused() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("s", SCHEMA_A)).unwrap();
        let _ = e.step().unwrap();
        st.lock().unwrap().step_fails = false;
        e.submit(task("p", 8)).unwrap();
        let _ = e.step().unwrap();
        assert!(e.submit(schema_task("s2", SCHEMA_A)).is_err());
    }

    #[test]
    fn cb_suspect_failures_count_once_the_backstop_is_reached() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        for i in 0..MAX_SUSPECT_FAILURES {
            e.submit(schema_task(&format!("t{i}"), &numbered_schema(i)))
                .unwrap();
            let _ = e.step().unwrap();
            let want = u32::from(i + 1 >= MAX_SUSPECT_FAILURES);
            assert_eq!(e.step_failures, want, "failure {}", i + 1);
        }
        assert_eq!(e.suspect_failures, MAX_SUSPECT_FAILURES);

        // A successful step resets both counters.
        st.lock().unwrap().step_fails = false;
        st.lock().unwrap().default_read = Some(idle_read());
        e.submit(task("plain", 8)).unwrap();
        let _ = e.step().unwrap();
        assert_eq!(e.step_failures, 0);
        assert_eq!(e.suspect_failures, 0);
    }

    #[test]
    fn cb_step_failure_with_json_object_counts() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("t1", JSON_OBJECT_PROBE)).unwrap();
        let _ = e.step().unwrap();
        assert_eq!(e.step_failures, 1);
        st.lock().unwrap().step_fails = false;
        e.submit(schema_task("t2", JSON_OBJECT_PROBE)).unwrap();
    }

    #[test]
    fn cb_step_failure_without_grammar_counts_but_never_latches() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        for i in 0..MAX_REBUILD_FAILURES + 1 {
            e.submit(task(&format!("t{i}"), 8)).unwrap();
            let _ = e.step().unwrap();
            assert_eq!(e.step_failures, i + 1);
        }
        e.submit(task("late", 8))
            .expect("a failed step never disables the worker");
    }

    #[test]
    fn quarantine_set_is_bounded_and_expires() {
        let now = Instant::now();
        let mut q = QuarantineSet::default();
        for h in 0..300u64 {
            q.insert(h, now);
        }
        assert_eq!(q.len(), 256);
        for h in 0..44u64 {
            assert!(!q.contains(h, now), "{h} should have been dropped");
        }
        for h in 44..300u64 {
            assert!(q.contains(h, now), "{h} should be kept");
        }

        let mut q = QuarantineSet::default();
        q.insert(7, now);
        q.insert(7, now);
        assert_eq!(q.len(), 1);
        assert!(q.contains(7, now + std::time::Duration::from_secs(9 * 60)));
        assert!(!q.contains(7, now + std::time::Duration::from_secs(11 * 60)));
        assert_eq!(q.len(), 0, "expired entries are pruned");
    }

    #[test]
    fn probe_verdict_cases() {
        assert_eq!(probe_verdict(Ok(" {\"k\": \"zq\"}\n".into())), None);
        assert_eq!(probe_verdict(Ok("   \n".into())), None, "inconclusive");
        assert_eq!(probe_verdict(Ok(String::new())), None, "inconclusive");
        // The budget ran out part-way through the one allowed answer.
        for text in [
            "{",
            "\n{ \"k\"",
            "{\"k\" :\n \"z",
            "{\"k\":\"zq\"",
            "{\"k\":\"zq\" ",
        ] {
            assert_eq!(
                probe_verdict(Ok(text.into())),
                None,
                "{text:?} is inconclusive"
            );
        }
        for text in [
            "hello",
            "{\"a\":1}",
            "{\"k\":\"zz\"}",
            "{\"k\":\"z q",
            "{\"k\":\"zq\"}}",
            "[",
        ] {
            let r = probe_verdict(Ok(text.into())).expect("must fail");
            assert_eq!(r, format!("the output constraint was not applied: {text}"));
        }
        let long = "x".repeat(100);
        let r = probe_verdict(Ok(long)).expect("must fail");
        assert_eq!(
            r,
            format!("the output constraint was not applied: {}", "x".repeat(40))
        );
        let r = probe_verdict(Err(OvError::Native(
            "Exception from src/core.cpp:1:\n[10:00:00] src/grammar.cc:42: no grammar backend\n"
                .into(),
        )))
        .expect("must fail");
        assert_eq!(r, "no grammar backend");
    }

    #[test]
    fn probe_is_retried_once_after_an_error() {
        let mut calls = 0;
        let r = probe_with_retry(|| {
            calls += 1;
            if calls == 1 {
                Err(OvError::Native("transient".into()))
            } else {
                Ok("{}".into())
            }
        });
        assert_eq!(r.unwrap(), "{}");
        assert_eq!(calls, 2);

        let mut calls = 0;
        let r = probe_with_retry(|| {
            calls += 1;
            Err(OvError::Native(format!("fail {calls}")))
        });
        assert_eq!(ov_message(r.unwrap_err()), "fail 2");
        assert_eq!(calls, 2);

        let mut calls = 0;
        let _ = probe_with_retry(|| {
            calls += 1;
            Ok(String::new())
        });
        assert_eq!(calls, 1);
    }

    #[test]
    fn structured_gate_skips_the_probe_on_npu_and_with_a_draft_model() {
        const NPU: &str = "not reliable on NPU with this OpenVINO GenAI version (the output \
                           constraint is not fully applied); use GPU or CPU for response_format";
        const DRAFT: &str = "not supported with a draft model (speculative decoding); \
                             run without --draft-model for response_format";
        let gate = |b: &OvGenaiBuilder| {
            structured_gate(&b.device, b.draft_model_path.is_some(), Err(OvError::Stub))
        };
        let builder = |device: &str| OvGenaiBuilder::new("m", device);
        for device in ["NPU", "npu", "NPU.0", "HETERO:GPU,NPU", "AUTO:NPU.1,CPU"] {
            assert_eq!(
                gate(&builder(device)),
                Some((UnenforcedReason::Npu, NPU.to_owned())),
                "{device}"
            );
        }
        for device in ["GPU", "GPU.1", "CPU", "HETERO:GPU,CPU", "AUTO"] {
            assert_eq!(gate(&builder(device)), None, "{device}: the probe runs");
        }
        assert_eq!(
            gate(&builder("GPU").with_draft("d", "GPU", 3)),
            Some((UnenforcedReason::DraftModel, DRAFT.to_owned()))
        );
        assert_eq!(
            gate(&builder("CPU").with_prompt_lookup(3)),
            None,
            "prompt lookup keeps the probe"
        );
        let old = cascadia_ov_genai_shim::OvVersion {
            built_genai: "2026.4.1".into(),
            built_core: "2026.4.1".into(),
            runtime_genai: "2026.2.0".into(),
            runtime_core: "2026.2.0".into(),
        };
        assert_eq!(
            structured_gate("GPU", false, Ok(old)),
            Some((
                UnenforcedReason::GenaiVersion,
                "needs OpenVINO GenAI 2026.4 or newer; this runtime is 2026.2.0".to_owned()
            ))
        );
    }

    #[test]
    fn runtime_version_gate() {
        assert_eq!(
            runtime_older_than_2026_4("2026.2.0.0-21903-abc"),
            Some(true)
        );
        assert_eq!(runtime_older_than_2026_4("2025.9.1"), Some(true));
        assert_eq!(
            runtime_older_than_2026_4("2026.4.1.0-3408-ab01d1771e4"),
            Some(false)
        );
        assert_eq!(runtime_older_than_2026_4("2026.4"), Some(false));
        assert_eq!(runtime_older_than_2026_4("2027.0.0"), Some(false));
        for garbage in ["", "garbage", "2026", "x.4.1", "2026.y"] {
            assert_eq!(runtime_older_than_2026_4(garbage), None, "{garbage}");
        }

        let v = |runtime: &str| cascadia_ov_genai_shim::OvVersion {
            built_genai: "2026.4.1".into(),
            built_core: "2026.4.1".into(),
            runtime_genai: runtime.into(),
            runtime_core: runtime.into(),
        };
        assert_eq!(
            version_gate(Ok(v("2026.2.0.0-21903-abc"))).as_deref(),
            Some("needs OpenVINO GenAI 2026.4 or newer; this runtime is 2026.2.0.0-21903-abc")
        );
        assert_eq!(version_gate(Ok(v("2026.4.1.0-3408-ab01d1771e4"))), None);
        assert_eq!(version_gate(Ok(v("unknown"))), None);
        assert_eq!(version_gate(Err(OvError::Stub)), None);
    }

    #[test]
    fn check_grammar_cleans_the_backend_message() {
        let t = schema_task("s", SCHEMA_A);
        let err = check_grammar(&t, None, |_| {
            Err(OvError::Native(
                "Exception from src/x.cpp:3:\n[12:00:01] src/json_schema.cc:77: bad schema\n"
                    .into(),
            ))
        })
        .unwrap_err();
        match err {
            EngineError::InvalidConfig(m) => {
                assert_eq!(m, "response_format json_schema: bad schema")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn cb_step_failure_with_two_new_schemas_quarantines_neither() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("t1", SCHEMA_A)).unwrap();
        e.submit(schema_task("t2", SCHEMA_B)).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(e.step_failures, 0, "only new schemas in the step");
        assert_eq!(e.quarantined.len(), 0);
        st.lock().unwrap().step_fails = false;
        e.submit(schema_task("t3", SCHEMA_A)).unwrap();
        e.submit(schema_task("t4", SCHEMA_B)).unwrap();
    }

    const SCHEMA_C: &str = r#"{"type":"object","properties":{"c":{"type":"boolean"}}}"#;

    #[test]
    fn cb_step_failure_with_one_schema_twice_quarantines_it() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("t1", SCHEMA_A)).unwrap();
        e.submit(schema_task("t2", SCHEMA_A)).unwrap();
        let _ = e.step().unwrap();
        assert_eq!(e.step_failures, 0);
        st.lock().unwrap().step_fails = false;
        assert!(e.submit(schema_task("t3", SCHEMA_A)).is_err());
    }

    #[test]
    fn cb_schema_failing_in_two_shared_steps_is_quarantined() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("t1", SCHEMA_A)).unwrap();
        e.submit(schema_task("t2", SCHEMA_B)).unwrap();
        let _ = e.step().unwrap();
        assert_eq!(e.quarantined.len(), 0);

        // A successful step re-arms the excuse.
        st.lock().unwrap().step_fails = false;
        e.submit(task("plain", 8)).unwrap();
        let _ = e.step().unwrap();
        assert_eq!(e.suspect_failures, 0);
        e.cancel(&"plain".to_string());

        st.lock().unwrap().step_fails = true;
        e.submit(schema_task("t3", SCHEMA_A)).unwrap();
        e.submit(schema_task("t4", SCHEMA_C)).unwrap();
        let _ = e.step().unwrap();
        assert_eq!(e.step_failures, 0);
        st.lock().unwrap().step_fails = false;
        let err = e.submit(schema_task("t5", SCHEMA_A)).unwrap_err();
        assert!(err.to_string().contains("failed to compile"), "{err}");
        e.submit(schema_task("t6", SCHEMA_C)).unwrap();
        e.submit(schema_task("t7", SCHEMA_B)).unwrap();
    }

    #[test]
    fn cb_schema_that_produced_output_loses_its_strikes() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("t1", SCHEMA_A)).unwrap();
        e.submit(schema_task("t2", SCHEMA_B)).unwrap();
        let _ = e.step().unwrap();

        // A request under schema A produces a token: A compiled fine.
        {
            let mut s = st.lock().unwrap();
            s.step_fails = false;
            assert_eq!(s.reads.len(), 2, "t3 is the third request");
            s.reads.push(VecDeque::from(vec![Ok(read_of(
                CbStatus::Running,
                1,
                "{",
                CbFinish::Unknown,
            ))]));
        }
        e.submit(schema_task("t3", SCHEMA_A)).unwrap();
        let out = e.step().unwrap();
        assert!(out.iter().all(|(_, c)| c.error.is_none()), "{out:?}");

        st.lock().unwrap().step_fails = true;
        e.submit(schema_task("t4", SCHEMA_A)).unwrap();
        e.submit(schema_task("t5", SCHEMA_C)).unwrap();
        let _ = e.step().unwrap();
        st.lock().unwrap().step_fails = false;
        // A compiled, so C was the one suspect in that step.
        e.submit(schema_task("t6", SCHEMA_A)).unwrap();
        assert!(e.submit(schema_task("t7", SCHEMA_C)).is_err());
    }

    /// One scripted read that produces a token, for request `n` (enrollment
    /// order).
    fn script_output(st: &Arc<Mutex<MockState>>, n: usize, status: CbStatus) {
        let mut s = st.lock().unwrap();
        while s.reads.len() <= n {
            s.reads.push(VecDeque::new());
        }
        s.reads[n].push_back(Ok(read_of(status, 1, "{", CbFinish::Unknown)));
    }

    #[test]
    fn cb_schema_streaming_for_one_client_is_not_blamed_for_a_failed_step() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        script_output(&st, 0, CbStatus::Running);
        e.submit(schema_task("a", SCHEMA_A)).unwrap();
        let out = e.step().unwrap();
        assert!(out.iter().all(|(_, c)| c.error.is_none()), "{out:?}");
        assert!(e.active[0].produced);

        // Client B, same schema, joins; an unrelated failure hits the step.
        e.submit(schema_task("b", SCHEMA_A)).unwrap();
        st.lock().unwrap().step_fails = true;
        let out = e.step().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(e.quarantined.len(), 0, "the schema compiled already");
        assert_eq!(e.strikes.len(), 0, "the schema compiled already");
        assert_eq!(e.suspect_failures, 0);
        assert_eq!(e.step_failures, 1, "no suspect: counts as any failure");
        st.lock().unwrap().step_fails = false;
        e.submit(schema_task("c", SCHEMA_A)).unwrap();
    }

    #[test]
    fn cb_schema_that_produced_earlier_is_not_blamed_later() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        script_output(&st, 0, CbStatus::Finished);
        e.submit(schema_task("a", SCHEMA_A)).unwrap();
        let _ = e.step().unwrap();
        assert!(e.active.is_empty(), "the first request finished");

        // Later, A and C are new together in a failed step: only C is a
        // suspect, so C alone is refused.
        st.lock().unwrap().step_fails = true;
        e.submit(schema_task("a2", SCHEMA_A)).unwrap();
        e.submit(schema_task("c", SCHEMA_C)).unwrap();
        let _ = e.step().unwrap();
        assert_eq!(e.step_failures, 0);
        assert_eq!(e.strikes.len(), 0);
        st.lock().unwrap().step_fails = false;
        e.submit(schema_task("a3", SCHEMA_A)).unwrap();
        let err = e.submit(schema_task("c2", SCHEMA_C)).unwrap_err();
        assert!(err.to_string().contains("failed to compile"), "{err}");
    }

    #[test]
    fn cb_quarantined_best_effort_schema_is_dropped() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        let h = e.schema_hash(SCHEMA_A);
        e.quarantined.insert(h, Instant::now());
        let before = unenforced(UnenforcedReason::SchemaRejected);
        e.submit(soft_schema_task("a", SCHEMA_A)).unwrap();
        let s = st.lock().unwrap();
        assert_eq!(s.added.len(), 1, "admitted");
        assert!(!s.last_added_grammar, "without its grammar");
        assert_eq!(s.validate_calls, 0, "a dropped schema is not validated");
        drop(s);
        assert_eq!(e.active[0].grammar_hash, None, "never a suspect");
        assert!(unenforced(UnenforcedReason::SchemaRejected) > before);
        // The strict form of the same schema is still refused.
        let err = e.submit(schema_task("b", SCHEMA_A)).unwrap_err();
        assert!(err.to_string().contains("failed to compile"), "{err}");
    }

    #[test]
    fn cb_schema_that_produced_leaves_quarantine() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        // A request admitted before its schema was quarantined produces.
        e.submit(schema_task("a", SCHEMA_A)).unwrap();
        let h = e.schema_hash(SCHEMA_A);
        e.quarantined.insert(h, Instant::now());
        script_output(&st, 0, CbStatus::Running);
        let _ = e.step().unwrap();
        assert_eq!(e.quarantined.len(), 0);
        e.submit(schema_task("b", SCHEMA_A)).unwrap();
    }

    #[test]
    fn cb_step_failure_message_is_cleaned_for_clients() {
        let err = OvError::Native(
            "Exception from src/core.cpp:12:\n[09:00:01] /build/xgrammar-src/cpp/grammar.cc:88: \
             bad grammar near {\"secret\":1}\n"
                .into(),
        );
        assert_eq!(
            step_failure_message(&err),
            "cb step failed: bad grammar near {\"secret\":1}"
        );
        assert_eq!(
            step_failure_message(&OvError::Native("mock step failure".into())),
            "cb step failed: mock step failure"
        );

        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(task("plain", 8)).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out[0].1.error.as_deref(), Some(CB_BATCH_FAILED));
    }

    /// Backend text naming a build path and a schema fragment.
    const RAW_STEP_ERR: &str = "Exception from src/core.cpp:12:\n[09:00:01] \
        /build/xgrammar-src/cpp/grammar.cc:88: bad grammar near {\"secret\":1}\n";

    /// Each task's error text in `out`, by task id.
    fn errors_by_task(out: &[(TaskId, Chunk)]) -> HashMap<String, String> {
        out.iter()
            .map(|(id, c)| (id.to_string(), c.error.clone().expect("an error chunk")))
            .collect()
    }

    #[test]
    fn cb_only_the_blamed_schema_sees_the_backend_reason() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        // Schema B has compiled: its task is streaming.
        script_output(&st, 0, CbStatus::Running);
        e.submit(schema_task("other", SCHEMA_B)).unwrap();
        let _ = e.step().unwrap();
        e.submit(schema_task("suspect", SCHEMA_A)).unwrap();
        e.submit(task("plain", 8)).unwrap();
        e.submit(schema_task("json", JSON_OBJECT_PROBE)).unwrap();
        {
            let mut s = st.lock().unwrap();
            s.step_fails = true;
            s.step_err = Some(RAW_STEP_ERR.into());
        }
        let errors = errors_by_task(&e.step().unwrap());
        assert_eq!(
            errors["suspect"],
            "cb step failed: bad grammar near {\"secret\":1}"
        );
        for id in ["other", "plain", "json"] {
            assert_eq!(errors[id], CB_BATCH_FAILED, "{id}");
        }
        assert_eq!(e.quarantined.len(), 1, "the suspect's schema was blamed");
    }

    #[test]
    fn cb_the_blamed_schema_sees_the_reason_only_for_a_grammar_error() {
        // A device error in the step that compiled the suspect's schema is
        // not about that schema: its client gets the suspect text, not the
        // backend's reason.
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            step_err: Some(
                "Exception from src/plugin.cpp:7:\n/build/gpu/queue.cpp:3: device lost\n".into(),
            ),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("suspect", SCHEMA_A)).unwrap();
        e.submit(task("plain", 8)).unwrap();
        let errors = errors_by_task(&e.step().unwrap());
        assert_eq!(errors["suspect"], CB_BATCH_SCHEMA_SUSPECT);
        assert_eq!(errors["plain"], CB_BATCH_FAILED);
        assert_eq!(e.quarantined.len(), 1, "the suspect's schema was blamed");
    }

    #[test]
    fn cb_two_suspects_do_not_see_the_backend_reason() {
        let st = Arc::new(Mutex::new(MockState {
            step_fails: true,
            step_err: Some(RAW_STEP_ERR.into()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        e.submit(schema_task("a", SCHEMA_A)).unwrap();
        e.submit(schema_task("b", SCHEMA_B)).unwrap();
        e.submit(task("plain", 8)).unwrap();
        let errors = errors_by_task(&e.step().unwrap());
        assert_eq!(e.strikes.len(), 2);
        // Either schema may have failed the step, so neither client is
        // shown the backend's reason: it may come from the other's schema.
        for id in ["a", "b"] {
            assert_eq!(errors[id], CB_BATCH_SCHEMA_SUSPECT, "{id}");
        }
        assert_eq!(errors["plain"], CB_BATCH_FAILED);
        assert!(
            errors.values().all(|m| !m.contains("grammar")),
            "{errors:?}"
        );
    }

    #[test]
    fn cb_failure_with_no_suspect_gives_every_client_the_fixed_text() {
        let st = Arc::new(Mutex::new(MockState {
            default_read: Some(idle_read()),
            ..Default::default()
        }));
        let mut e = mock_engine(&st);
        script_output(&st, 0, CbStatus::Running);
        e.submit(schema_task("compiled", SCHEMA_A)).unwrap();
        let _ = e.step().unwrap();
        e.submit(task("plain", 8)).unwrap();
        e.submit(schema_task("json", JSON_OBJECT_PROBE)).unwrap();
        e.submit(schema_task("same", SCHEMA_A)).unwrap();
        {
            let mut s = st.lock().unwrap();
            s.step_fails = true;
            s.step_err = Some(RAW_STEP_ERR.into());
        }
        let out = e.step().unwrap();
        assert_eq!(out.len(), 4);
        for (id, msg) in errors_by_task(&out) {
            assert_eq!(msg, CB_BATCH_FAILED, "{id}");
        }
        assert_eq!(e.step_failures, 1);
    }

    #[test]
    fn cb_schema_hash_is_keyed_per_engine() {
        let st = Arc::new(Mutex::new(MockState::default()));
        let (e1, e2) = (mock_engine(&st), mock_engine(&st));
        assert_eq!(e1.schema_hash(SCHEMA_A), e1.schema_hash(SCHEMA_A));
        assert_ne!(e1.schema_hash(SCHEMA_A), e1.schema_hash(SCHEMA_B));
        assert_ne!(
            e1.schema_hash(SCHEMA_A),
            e2.schema_hash(SCHEMA_A),
            "two engines must not share hash keys"
        );
        use std::hash::{Hash, Hasher};
        let mut fixed = std::hash::DefaultHasher::new();
        SCHEMA_A.hash(&mut fixed);
        assert_ne!(
            e1.schema_hash(SCHEMA_A),
            fixed.finish(),
            "not the unkeyed hash"
        );
    }

    #[test]
    fn strike_set_counts_within_the_window_and_is_bounded() {
        let now = Instant::now();
        let mut s = StrikeSet::default();
        assert_eq!(s.strike(1, now), 1);
        assert_eq!(s.strike(1, now), 2);
        let later = now + std::time::Duration::from_secs(11 * 60);
        assert_eq!(s.strike(1, later), 1, "an old strike has expired");
        let mut s = StrikeSet::default();
        for h in 0..300u64 {
            s.strike(h, now + std::time::Duration::from_millis(h));
        }
        assert_eq!(s.len(), 256);
        assert_eq!(s.strike(0, now + std::time::Duration::from_secs(1)), 1);
        assert_eq!(s.strike(299, now + std::time::Duration::from_secs(1)), 2);
    }

    /// A CB engine whose plain warmup request finishes at once, with
    /// `probe` scripted as the reads of each probe attempt in turn.
    fn cb_warmup_with(
        probe: Vec<Vec<Result<CbRead, OvError>>>,
    ) -> (OvGenaiCbEngine, Arc<Mutex<MockState>>) {
        let st = Arc::new(Mutex::new(MockState::default()));
        {
            let mut s = st.lock().unwrap();
            s.reads.push(VecDeque::from(vec![Ok(read_of(
                CbStatus::Finished,
                1,
                "hi",
                CbFinish::Stop,
            ))]));
            for reads in probe {
                s.reads.push(VecDeque::from(reads));
            }
        }
        let mut e = mock_engine(&st);
        e.warmup();
        (e, st)
    }

    #[test]
    fn cb_warmup_probe_verdicts() {
        let finished = |text: &str| Ok(read_of(CbStatus::Finished, 6, text, CbFinish::Stop));
        let (e, _) = cb_warmup_with(vec![vec![finished("{\"k\":\"zq\"}")]]);
        assert_eq!(e.structured_unavailable, None);

        let (e, _) = cb_warmup_with(vec![vec![finished("Hello there!")]]);
        assert_eq!(
            e.structured_unavailable,
            Some((
                UnenforcedReason::ProbeFailed,
                "the output constraint was not applied: Hello there!".to_owned()
            ))
        );

        // A probe the scheduler dropped proves nothing either way.
        let (e, _) = cb_warmup_with(vec![vec![Ok(read_of(
            CbStatus::Ignored,
            2,
            "{\"k",
            CbFinish::Unknown,
        ))]]);
        assert_eq!(e.structured_unavailable, None);

        // A failed attempt is retried once, under a fresh request id.
        let (e, st) = cb_warmup_with(vec![
            vec![Err(OvError::Native("transient".into()))],
            vec![finished("{\"k\":\"zq\"}")],
        ]);
        assert_eq!(e.structured_unavailable, None);
        let st = st.lock().unwrap();
        assert_eq!(
            st.added,
            vec![u64::MAX, PROBE_REQUEST_ID, PROBE_REQUEST_ID - 1]
        );
        drop(st);

        let (e, _) = cb_warmup_with(vec![
            vec![Err(OvError::Native("first".into()))],
            vec![Err(OvError::Native(
                "[01:02:03] src/x.cpp:9: second".into(),
            ))],
        ]);
        assert_eq!(
            e.structured_unavailable,
            Some((UnenforcedReason::ProbeFailed, "second".to_owned()))
        );
    }

    /// Both engines' warmup reads the runtime version through the injected
    /// source: on GenAI 2026.2 structured output is refused before the probe,
    /// on 2026.4.1 the probe decides.
    #[test]
    fn warmup_refuses_structured_output_on_a_runtime_older_than_2026_4() {
        const OLD: &str =
            "needs OpenVINO GenAI 2026.4 or newer; this runtime is 2026.2.0.0-3121-adf73e80e66";
        let old: OvVersionSource = || ov_version_at("2026.2.0.0-3121-adf73e80e66");
        for (version, want) in [(old, Some(OLD)), (supported_ov_version, None)] {
            let st = Arc::new(Mutex::new(MockState::default()));
            {
                let mut s = st.lock().unwrap();
                s.reads.push(VecDeque::from(vec![Ok(read_of(
                    CbStatus::Finished,
                    1,
                    "hi",
                    CbFinish::Stop,
                ))]));
                s.reads.push(VecDeque::from(vec![Ok(read_of(
                    CbStatus::Finished,
                    6,
                    "{\"k\":\"zq\"}",
                    CbFinish::Stop,
                ))]));
            }
            let mut e = mock_engine(&st);
            e.ov_version = version;
            e.warmup();
            assert_eq!(
                e.structured_unavailable.as_ref().map(|(_, m)| m.as_str()),
                want,
                "cb"
            );

            let st = Arc::new(Mutex::new(LlmState::default()));
            let mut e = stateful_engine_at(&st, &FakeClock::new(Duration::ZERO));
            e.ov_version = version;
            e.warmup();
            assert_eq!(
                e.structured_unavailable.as_ref().map(|(_, m)| m.as_str()),
                want,
                "stateful"
            );
        }
    }

    #[test]
    fn stateful_finish_reports_length_when_either_count_hits_the_cap() {
        // A whitespace run re-tokenises into far fewer tokens than were
        // generated: the generated count still says the cap was reached.
        let f = |text: u32, generated: u32, max_new: u32| {
            stateful_finish(CbFinish::Unknown, max_new, generated, Some(text))
        };
        assert_eq!(f(100, 4096, 4096), FinishReason::Length);
        assert_eq!(f(4096, 4096, 4096), FinishReason::Length);
        assert_eq!(f(50, 50, 4096), FinishReason::Stop);
        // No generated count (perf metrics unavailable): the tokenizer decides.
        assert_eq!(f(4096, 0, 4096), FinishReason::Length);
        assert_eq!(f(50, 0, 4096), FinishReason::Stop);
    }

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

    // ---- Rebuilding the pipeline when the schema budget is full ------------

    /// Submit `n` new schemas starting at body `from`, and finish them all.
    fn cb_fill_and_finish(e: &mut OvGenaiCbEngine, st: &Arc<Mutex<MockState>>, from: usize) {
        st.lock().unwrap().default_read = Some(finished_read());
        for i in from..from + MAX_DISTINCT_SCHEMAS {
            e.submit(schema_task(&format!("t{i}"), &full_budget_body(i)))
                .unwrap();
        }
        let out = e.step().unwrap();
        assert_eq!(out.len(), MAX_DISTINCT_SCHEMAS);
        assert!(e.active.is_empty());
    }

    /// A CB engine whose budget is full, with nothing in flight, its rebuild
    /// floor (with the clock's jitter) passed.
    fn cb_full_budget(clock: &FakeClock) -> (OvGenaiCbEngine, Arc<Mutex<MockState>>) {
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine_at(&st, clock);
        cb_fill_and_finish(&mut e, &st, 0);
        clock.advance(REBUILD_FLOOR + clock.jitter);
        (e, st)
    }

    fn refusal(r: EngineResult<()>) -> String {
        match r {
            Err(EngineError::InvalidConfig(m)) => m,
            other => panic!("expected a 400, got {other:?}"),
        }
    }

    #[test]
    fn cb_full_budget_on_an_idle_engine_rebuilds_at_once_and_admits_the_new_schema() {
        let clock = FakeClock::new(Duration::from_secs(30));
        let (mut e, st) = cb_full_budget(&clock);
        let now = Instant::now();
        e.quarantined.insert(1, now);
        e.strikes.strike(2, now);
        assert_eq!(e.compiled.len(), MAX_DISTINCT_SCHEMAS);
        let added = st.lock().unwrap().added.len();

        // The new schema that found the budget full rebuilds the pipeline
        // and is admitted on the new one: the old one dropped before the new
        // one was built, and the warmup ran again on it (the plain request,
        // then the structured-output probe), before the request was added.
        e.submit(schema_task("new", &full_budget_body(1000)))
            .unwrap();
        {
            let s = st.lock().unwrap();
            assert_eq!(s.events, vec!["drop", "build"]);
            assert_eq!(s.added[added..added + 2], [u64::MAX, PROBE_REQUEST_ID]);
            assert_eq!(s.added.len(), added + 3);
        }
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(e.active.len(), 1);
        // It counts against the new budget.
        assert_eq!(e.schema_budget.seen.len(), 1);
        assert!(e.schema_budget.seen.contains(&full_budget_body(1000)));
        assert_eq!(e.schema_budget.refused, 0);
        assert_eq!(
            (e.quarantined.len(), e.strikes.len(), e.compiled.len()),
            (0, 0, 0)
        );
        assert_eq!(e.structured_unavailable, None);

        // The next new schema is admitted.
        e.submit(schema_task("next", &full_budget_body(1001)))
            .unwrap();
        assert_eq!(e.active.len(), 2);
        assert_eq!(e.schema_budget.seen.len(), 2);
    }

    /// With requests in flight, a full budget makes the CB engine stop
    /// admitting work until they finish, then it rebuilds.
    #[test]
    fn cb_full_budget_with_requests_in_flight_admits_nothing_until_they_finish_then_rebuilds() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = cb_full_budget(&clock);
        st.lock().unwrap().default_read =
            Some(read_of(CbStatus::Running, 1, "x", CbFinish::Unknown));
        e.submit(task("a", 8)).unwrap();
        e.submit(task("b", 8)).unwrap();

        assert_eq!(
            refusal(e.submit(schema_task("new", &full_budget_body(1000)))),
            BUDGET_FULL_DRAIN_400
        );
        assert!(st.lock().unwrap().events.is_empty(), "nothing is cut");
        // Nothing is admitted meanwhile, plain or schema: a retryable 503
        // that says why, and that the API's readiness ignores.
        for t in [task("c", 8), schema_task("d", &full_budget_body(0))] {
            match e.submit(t) {
                Err(EngineError::Unavailable(m)) => {
                    assert_eq!(m, cascadia_engine::PIPELINE_REBUILDING)
                }
                other => panic!("admitted during the drain: {other:?}"),
            }
        }
        // The two keep streaming until they finish.
        clock.advance(REBUILD_DRAIN_CAP - Duration::from_secs(1));
        let out = e.step().unwrap();
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|(_, c)| c.error.is_none() && !c.is_final));
        st.lock().unwrap().default_read = Some(finished_read());
        let out = e.step().unwrap();
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|(_, c)| c.error.is_none() && c.is_final));
        assert!(e.active.is_empty());
        assert!(st.lock().unwrap().events.is_empty());

        // The next request finds nothing in flight: the pipeline is rebuilt,
        // then the request is admitted, a new schema included.
        e.submit(schema_task("next", &full_budget_body(1000)))
            .unwrap();
        assert_eq!(st.lock().unwrap().events, vec!["drop", "build"]);
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(e.rebuild.draining_since, None);
        assert_eq!(e.active.len(), 1);
        assert_eq!(e.schema_budget.seen.len(), 1);
    }

    #[test]
    fn cb_requests_still_running_at_the_drain_cap_fail_retryably_then_the_pipeline_is_rebuilt() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = cb_full_budget(&clock);
        st.lock().unwrap().default_read =
            Some(read_of(CbStatus::Running, 1, "x", CbFinish::Unknown));
        e.submit(task("a", 8)).unwrap();
        e.submit(task("b", 8)).unwrap();
        let ids: Vec<u64> = st.lock().unwrap().added[MAX_DISTINCT_SCHEMAS..].to_vec();
        refusal(e.submit(schema_task("new", &full_budget_body(1000))));

        clock.advance(REBUILD_DRAIN_CAP);
        let out = e.step().unwrap();
        let mut failed: Vec<&str> = out.iter().map(|(id, _)| id.as_str()).collect();
        failed.sort_unstable();
        assert_eq!(failed, ["a", "b"]);
        for (_, c) in &out {
            assert!(c.is_final);
            assert!(!c.invalid_request, "retryable: a 503, not a 400");
            assert_eq!(
                c.error.as_deref(),
                Some(cascadia_engine::PIPELINE_REBUILD_INTERRUPTED)
            );
        }
        assert!(e.active.is_empty());
        {
            let s = st.lock().unwrap();
            for id in &ids {
                assert!(s.cancelled.contains(id), "request {id} not aborted");
            }
            assert!(s.events.is_empty());
        }

        st.lock().unwrap().default_read = Some(finished_read());
        e.submit(task("next", 8)).unwrap();
        assert_eq!(st.lock().unwrap().events, vec!["drop", "build"]);
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(e.active.len(), 1);
        // GenAI frees a cancelled request's KV blocks on its next step; a
        // pipeline dropped before one logs them as leaked. One step runs
        // between the cut and the drop.
        let s = st.lock().unwrap();
        let last_cancel = *s.steps_at_cancel.iter().max().unwrap();
        assert!(
            s.steps_at_drop[0] > last_cancel,
            "no step between the cancels (at step {last_cancel}) and the drop (at step {})",
            s.steps_at_drop[0]
        );
    }

    /// At most one rebuild per pipeline per floor (plus its jitter), counted
    /// from when the pipeline was built: meanwhile a new schema on a full
    /// budget keeps getting the 400, with the time left.
    #[test]
    fn a_second_rebuild_waits_for_the_floor_and_the_refusal_continues_meanwhile() {
        let jitter = Duration::from_secs(30);
        let clock = FakeClock::new(jitter);
        let (mut e, st) = cb_full_budget(&clock);
        e.submit(schema_task("new", &full_budget_body(1000)))
            .unwrap();
        // "new" holds one slot of the new budget: fill the rest, and finish.
        st.lock().unwrap().default_read = Some(finished_read());
        for i in 2000..2000 + MAX_DISTINCT_SCHEMAS - 1 {
            e.submit(schema_task(&format!("t{i}"), &full_budget_body(i)))
                .unwrap();
        }
        assert_eq!(e.step().unwrap().len(), MAX_DISTINCT_SCHEMAS);

        let wait_400 =
            |secs: u64| BUDGET_FULL_400.replace("start in 600 s", &format!("start in {secs} s"));
        assert_eq!(
            refusal(e.submit(schema_task("x", &full_budget_body(3000)))),
            wait_400(630)
        );
        clock.advance(REBUILD_FLOOR + jitter - Duration::from_secs(1));
        assert_eq!(
            refusal(e.submit(schema_task("y", &full_budget_body(3001)))),
            wait_400(1)
        );
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(st.lock().unwrap().events.len(), 2);
        assert_eq!(e.schema_budget.refused, 2);

        clock.advance(Duration::from_secs(1));
        e.submit(schema_task("z", &full_budget_body(3002))).unwrap();
        assert_eq!(e.rebuild.rebuilds, 2);
        assert_eq!(
            st.lock().unwrap().events,
            vec!["drop", "build", "drop", "build"]
        );
    }

    #[test]
    fn the_rebuild_floor_env_sets_whole_seconds_between_the_minimum_and_the_maximum() {
        assert_eq!(rebuild_floor(None), REBUILD_FLOOR);
        assert_eq!(rebuild_floor(Some("")), REBUILD_FLOOR);
        assert_eq!(rebuild_floor(Some("  ")), REBUILD_FLOOR);
        assert_eq!(rebuild_floor(Some("1800")), Duration::from_secs(1800));
        assert_eq!(rebuild_floor(Some(" 90 ")), Duration::from_secs(90));
        assert_eq!(rebuild_floor(Some("60")), REBUILD_FLOOR_MIN);
        assert_eq!(rebuild_floor(Some("5")), REBUILD_FLOOR_MIN);
        assert_eq!(rebuild_floor(Some("0")), REBUILD_FLOOR_MIN);
        assert_eq!(rebuild_floor(Some("-5")), REBUILD_FLOOR);
        assert_eq!(rebuild_floor(Some("1.5")), REBUILD_FLOOR);
        assert_eq!(rebuild_floor(Some("ten")), REBUILD_FLOOR);
        // A sign with no digits is not a number: the default, not the maximum.
        assert_eq!(rebuild_floor(Some("+")), REBUILD_FLOOR);
        assert_eq!(rebuild_floor(Some(" + ")), REBUILD_FLOOR);
        assert_eq!(rebuild_floor(Some("-")), REBUILD_FLOOR);
        assert_eq!(rebuild_floor(Some("++5")), REBUILD_FLOOR);
        assert_eq!(rebuild_floor(Some("604800")), REBUILD_FLOOR_MAX);
        assert_eq!(rebuild_floor(Some("604801")), REBUILD_FLOOR_MAX);
        assert_eq!(
            rebuild_floor(Some("18446744073709551615")),
            REBUILD_FLOOR_MAX
        );
        // Too big for u64: still a whole number, above the maximum.
        assert_eq!(
            rebuild_floor(Some("99999999999999999999999")),
            REBUILD_FLOOR_MAX
        );
        assert_eq!(
            rebuild_floor(Some("+99999999999999999999999")),
            REBUILD_FLOOR_MAX
        );
        // The largest floor still adds to the clock without overflowing.
        let _ = Instant::now() + REBUILD_FLOOR_MAX + REBUILD_JITTER_MAX;
        assert_eq!(floor_text(REBUILD_FLOOR), "10 minutes");
        assert_eq!(floor_text(Duration::from_secs(60)), "1 minute");
        assert_eq!(floor_text(Duration::from_secs(90)), "90 s");
    }

    #[test]
    fn a_shorter_floor_rebuilds_sooner_and_names_itself_in_the_400() {
        let clock = FakeClock::new(Duration::ZERO);
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine_at(&st, &clock);
        let floor = Duration::from_secs(90);
        e.rebuild = RebuildState::new(Box::new(clock.clone()), floor);
        cb_fill_and_finish(&mut e, &st, 0);

        let refused = refusal(e.submit(schema_task("early", &full_budget_body(1000))));
        assert!(
            refused.contains("at most once every 90 s; the next rebuild can start in 90 s"),
            "{refused}"
        );
        assert_eq!(e.rebuild.rebuilds, 0);

        clock.advance(floor);
        e.submit(schema_task("due", &full_budget_body(1001)))
            .unwrap();
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(e.rebuild.wait(), Some(floor));
    }

    #[test]
    fn a_failed_rebuild_refuses_every_request_with_a_clear_error() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = cb_full_budget(&clock);
        st.lock().unwrap().build_err = Some("device lost".into());
        const FAILED: &str = "backend error: ov-genai pipeline rebuild failed: device lost; \
            this worker serves no requests until it is restarted";

        // A 5xx, not the 400: the API's readiness latches on it.
        let err = e
            .submit(schema_task("new", &full_budget_body(1000)))
            .unwrap_err();
        assert!(matches!(err, EngineError::Backend(_)), "{err:?}");
        assert_eq!(err.to_string(), FAILED);
        assert_eq!(st.lock().unwrap().events, vec!["drop", "build"]);
        assert_eq!(e.rebuild.rebuilds, 0);
        // Everything after it gets the same error, a seen schema too.
        for t in [task("p", 8), schema_task("s", &full_budget_body(0))] {
            assert_eq!(e.submit(t).unwrap_err().to_string(), FAILED);
        }
        assert!(e.step().unwrap().is_empty());
    }

    /// A CB engine whose budget is full and floor passed, with "a" and "b"
    /// in flight (still running) and the drain for a rebuild started.
    fn cb_draining(clock: &FakeClock) -> (OvGenaiCbEngine, Arc<Mutex<MockState>>, Vec<u64>) {
        let (mut e, st) = cb_full_budget(clock);
        st.lock().unwrap().default_read =
            Some(read_of(CbStatus::Running, 1, "x", CbFinish::Unknown));
        e.submit(task("a", 8)).unwrap();
        e.submit(task("b", 8)).unwrap();
        let ids = st.lock().unwrap().added[MAX_DISTINCT_SCHEMAS..].to_vec();
        assert_eq!(
            refusal(e.submit(schema_task("new", &full_budget_body(1000)))),
            BUDGET_FULL_DRAIN_400
        );
        st.lock().unwrap().default_read = Some(finished_read());
        (e, st, ids)
    }

    fn assert_interrupted(out: &[(TaskId, Chunk)], want: &[&str]) {
        let mut got: Vec<&str> = out.iter().map(|(id, _)| id.as_str()).collect();
        got.sort_unstable();
        assert_eq!(got, want);
        for (_, c) in out {
            assert!(c.is_final && !c.invalid_request);
            assert_eq!(
                c.error.as_deref(),
                Some(cascadia_engine::PIPELINE_REBUILD_INTERRUPTED)
            );
        }
    }

    /// `step()` runs only while some stream reads, so a client that stops
    /// reading must not hold the drain open: the cap holds on the next
    /// submit too, which cuts what still runs, rebuilds and is admitted.
    /// The cut requests get their retryable error on the next step.
    #[test]
    fn cb_drain_cap_holds_on_submit_when_nothing_steps() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st, ids) = cb_draining(&clock);
        clock.advance(REBUILD_DRAIN_CAP - Duration::from_secs(1));
        assert!(matches!(
            e.submit(task("early", 8)),
            Err(EngineError::Unavailable(_))
        ));
        clock.advance(Duration::from_secs(1));
        e.submit(schema_task("next", &full_budget_body(1000)))
            .unwrap();
        {
            let s = st.lock().unwrap();
            assert_eq!(s.events, vec!["drop", "build"]);
            for id in &ids {
                assert!(s.cancelled.contains(id), "request {id} not aborted");
            }
        }
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(e.active.len(), 1);
        assert_interrupted(&e.step().unwrap(), &["a", "b"]);
        // Then the new pipeline's request carries on.
        let out = e.step().unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "next");
    }

    #[test]
    fn cb_cancel_during_the_drain() {
        // Cancelling what runs ends the drain: the next submit rebuilds.
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st, _) = cb_draining(&clock);
        e.cancel(&"a".to_string());
        assert!(matches!(
            e.submit(task("early", 8)),
            Err(EngineError::Unavailable(_))
        ));
        e.cancel(&"b".to_string());
        e.submit(task("next", 8)).unwrap();
        assert_eq!(st.lock().unwrap().events, vec!["drop", "build"]);
        assert_eq!(e.active.len(), 1);

        // A cancel past the cap cuts the rest; the next step reports them.
        let (mut e, st, _) = cb_draining(&clock);
        clock.advance(REBUILD_DRAIN_CAP);
        e.cancel(&"a".to_string());
        assert!(e.active.is_empty());
        assert_interrupted(&e.step().unwrap(), &["b"]);
        assert!(e.step().unwrap().is_empty());
        e.submit(task("next", 8)).unwrap();
        assert_eq!(st.lock().unwrap().events, vec!["drop", "build"]);
    }

    #[test]
    fn cb_failed_rebuild_after_a_drain_refuses_everything() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st, _) = cb_draining(&clock);
        let out = e.step().unwrap();
        assert!(out.iter().all(|(_, c)| c.is_final && c.error.is_none()));
        st.lock().unwrap().build_err = Some("device lost".into());
        const FAILED: &str = "backend error: ov-genai pipeline rebuild failed: device lost; \
            this worker serves no requests until it is restarted";
        for t in [task("p", 8), schema_task("s", &full_budget_body(0))] {
            assert_eq!(e.submit(t).unwrap_err().to_string(), FAILED);
        }
        assert_eq!(st.lock().unwrap().events, vec!["drop", "build"]);
        assert_eq!(e.rebuild.rebuilds, 0);
    }

    #[test]
    fn cb_rebuild_whose_structured_check_fails_refuses_schemas_and_serves_plain() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = cb_full_budget(&clock);
        {
            // The rebuilt pipeline's warmup request finishes; its probe
            // answers without the constraint.
            let mut s = st.lock().unwrap();
            let n = s.added.len();
            s.reads.resize_with(n, VecDeque::new);
            s.reads.push(VecDeque::from(vec![Ok(finished_read())]));
            s.reads.push(VecDeque::from(vec![Ok(read_of(
                CbStatus::Finished,
                3,
                "Hello there!",
                CbFinish::Stop,
            ))]));
        }
        // Rebuilt, but the new pipeline's check failed: the request gets
        // the check's 400.
        assert_eq!(
            refusal(e.submit(schema_task("new", &full_budget_body(1000)))),
            "structured output is not available for this model: the output constraint was \
             not applied: Hello there!"
        );
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(
            e.structured_unavailable.as_ref().map(|(_, m)| m.as_str()),
            Some("the output constraint was not applied: Hello there!")
        );
        assert_eq!(
            refusal(e.submit(schema_task("next", &full_budget_body(1001)))),
            "structured output is not available for this model: the output constraint was \
             not applied: Hello there!"
        );
        e.submit(task("plain", 8)).unwrap();
    }

    // The stateful engine, through the StatefulPipe seam.

    #[derive(Default)]
    struct LlmState {
        /// "p<n>: <prompt>" per generate on pipeline n, "drop p<n>", "build".
        events: Vec<String>,
        builds: usize,
        /// The next rebuild fails with this.
        build_err: Option<String>,
        /// What the structured-output probe returns; its one answer if unset.
        probe_answer: Option<String>,
    }

    struct MockLlm {
        st: Arc<Mutex<LlmState>>,
        id: usize,
    }

    impl StatefulPipe for MockLlm {
        fn generate(&self, prompt: &str, cfg: &GenConfig) -> Result<GenResult, OvError> {
            let mut st = self.st.lock().unwrap();
            st.events.push(format!("p{}: {prompt}", self.id));
            let text = if cfg.json_schema.as_deref() == Some(PROBE_SCHEMA) {
                st.probe_answer
                    .clone()
                    .unwrap_or_else(|| PROBE_ANSWER.to_owned())
            } else {
                "ok".to_owned()
            };
            Ok(GenResult {
                text,
                generated_tokens: 1,
                finish: CbFinish::Stop,
            })
        }
        fn count_tokens(&self, _text: &str) -> Option<u32> {
            Some(1)
        }
        fn validate_json_schema(&self, _schema: &str) -> Result<(), OvError> {
            Ok(())
        }
    }

    impl Drop for MockLlm {
        fn drop(&mut self) {
            if let Ok(mut st) = self.st.lock() {
                st.events.push(format!("drop p{}", self.id));
            }
        }
    }

    fn stateful_engine_at(st: &Arc<Mutex<LlmState>>, clock: &FakeClock) -> OvGenaiEngine {
        let rebuild_st = st.clone();
        OvGenaiEngine {
            pipe: Box::new(MockLlm {
                st: st.clone(),
                id: 0,
            }),
            device: "CPU".into(),
            draft_model: false,
            speculative_k: 0,
            prompt_lookup_ngram: 0,
            prompt_pretemplated: false,
            prompt_token_limit: 0,
            context_window: None,
            pending: Vec::new(),
            max_tokens_default: 256,
            structured_unavailable: None,
            ov_version: supported_ov_version,
            schema_budget: SchemaBudget::default(),
            build_pipe: Box::new(move || {
                let mut s = rebuild_st.lock().unwrap();
                s.events.push("build".into());
                if let Some(m) = s.build_err.clone() {
                    return Err(OvError::Native(m));
                }
                s.builds += 1;
                Ok(Box::new(MockLlm {
                    st: rebuild_st.clone(),
                    id: s.builds,
                }) as Box<dyn StatefulPipe>)
            }),
            rebuild: RebuildState::new(Box::new(clock.clone()), REBUILD_FLOOR),
        }
    }

    /// A stateful engine whose budget is full, its queue empty and its
    /// rebuild floor passed.
    fn stateful_full_budget(clock: &FakeClock) -> (OvGenaiEngine, Arc<Mutex<LlmState>>) {
        let st = Arc::new(Mutex::new(LlmState::default()));
        let mut e = stateful_engine_at(&st, clock);
        for i in 0..MAX_DISTINCT_SCHEMAS {
            e.submit(schema_task(&format!("t{i}"), &full_budget_body(i)))
                .unwrap();
        }
        for _ in 0..MAX_DISTINCT_SCHEMAS {
            assert_eq!(e.step().unwrap().len(), 1);
        }
        assert!(e.pending.is_empty());
        st.lock().unwrap().events.clear();
        clock.advance(REBUILD_FLOOR + clock.jitter);
        (e, st)
    }

    /// A rebuild whose new budget the queued schemas fill at once: the new
    /// schema that started it gets the 400, and the queue proceeds.
    #[test]
    fn stateful_rebuild_whose_queue_fills_the_new_budget_refuses_the_new_schema() {
        let clock = FakeClock::new(Duration::ZERO);
        let st = Arc::new(Mutex::new(LlmState::default()));
        let mut e = stateful_engine_at(&st, &clock);
        for i in 0..MAX_DISTINCT_SCHEMAS {
            e.submit(schema_task(&format!("t{i}"), &full_budget_body(i)))
                .unwrap();
        }
        clock.advance(REBUILD_FLOOR + clock.jitter);
        assert_eq!(
            refusal(e.submit(schema_task("new", &full_budget_body(1000)))),
            BUDGET_FULL_REBUILT_400
        );
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(e.pending.len(), MAX_DISTINCT_SCHEMAS);
        assert_eq!(e.schema_budget.seen.len(), MAX_DISTINCT_SCHEMAS);
    }

    /// The stateful engine runs one generation per step and queues the
    /// rest, so it rebuilds between two answers: nothing is cut, and the
    /// queue carries on on the new pipeline.
    #[test]
    fn stateful_rebuilds_between_answers_and_the_queue_proceeds_on_the_new_pipeline() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = stateful_full_budget(&clock);
        e.submit(GenerationTask::new("q1", "first")).unwrap();
        e.submit(GenerationTask::new("q2", "second")).unwrap();
        e.submit(schema_task("q3", &full_budget_body(5))).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out[0].0, "q1");

        // Rebuilt, and admitted on the new pipeline, behind the queue.
        e.submit(schema_task("new", &full_budget_body(1000)))
            .unwrap();
        assert_eq!(e.rebuild.rebuilds, 1);
        // The schema still queued and the new one count against the new budget.
        assert_eq!(e.schema_budget.seen.len(), 2);
        assert!(e.schema_budget.seen.contains(&full_budget_body(5)));
        assert!(e.schema_budget.seen.contains(&full_budget_body(1000)));

        for want in ["q2", "q3", "new"] {
            let out = e.step().unwrap();
            assert_eq!(out[0].0, want);
            assert!(out[0].1.is_final && out[0].1.error.is_none());
        }
        assert_eq!(
            st.lock().unwrap().events,
            vec![
                "p0: first",
                "drop p0",
                "build",
                // The warmup, then the structured-output probe, again.
                "p1: Hi",
                &format!("p1: {PROBE_PROMPT}"),
                "p1: second",
                "p1: hello",
                "p1: hello",
            ]
        );
        e.submit(schema_task("next", &full_budget_body(1001)))
            .unwrap();
    }

    #[test]
    fn stateful_warmup_reruns_after_a_rebuild_and_its_verdict_holds() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = stateful_full_budget(&clock);
        // The rebuilt pipeline fails the structured-output check.
        st.lock().unwrap().probe_answer = Some("Hello".into());
        refusal(e.submit(schema_task("new", &full_budget_body(1000))));
        assert_eq!(
            e.structured_unavailable.as_ref().map(|(_, m)| m.as_str()),
            Some("the output constraint was not applied: Hello")
        );
        assert_eq!(
            refusal(e.submit(schema_task("next", &full_budget_body(1001)))),
            "structured output is not available for this model: the output constraint was \
             not applied: Hello"
        );
    }

    #[test]
    fn stateful_failed_rebuild_fails_the_queue_and_refuses_everything() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = stateful_full_budget(&clock);
        e.submit(GenerationTask::new("q1", "first")).unwrap();
        st.lock().unwrap().build_err = Some("device lost".into());
        const FAILED: &str = "ov-genai pipeline rebuild failed: device lost; this worker \
            serves no requests until it is restarted";

        let err = e
            .submit(schema_task("new", &full_budget_body(1000)))
            .unwrap_err();
        assert!(
            matches!(&err, EngineError::Backend(m) if m == FAILED),
            "{err:?}"
        );
        // The queued request fails (a 503), with the same reason.
        let out = e.step().unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].0, "q1");
        assert!(!out[0].1.invalid_request);
        assert_eq!(out[0].1.error.as_deref(), Some(FAILED));
        assert!(e.step().unwrap().is_empty());
        assert!(matches!(
            e.submit(GenerationTask::new("p", "hi")),
            Err(EngineError::Backend(m)) if m == FAILED
        ));
        assert_eq!(st.lock().unwrap().events, vec!["drop p0", "build"]);
    }

    /// A rebuild whose structured-output check fails: schema tasks queued
    /// before it are refused when their turn comes, as a new one would be at
    /// submit; plain ones still run.
    #[test]
    fn stateful_queued_schema_tasks_are_refused_when_the_rebuilt_check_fails() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = stateful_full_budget(&clock);
        e.submit(schema_task("q1", &full_budget_body(5))).unwrap();
        e.submit(GenerationTask::new("q2", "second")).unwrap();
        st.lock().unwrap().probe_answer = Some("Hello".into());
        refusal(e.submit(schema_task("new", &full_budget_body(1000))));

        let out = e.step().unwrap();
        assert_eq!(out[0].0, "q1");
        assert!(out[0].1.invalid_request, "a 400");
        assert_eq!(
            out[0].1.error.as_deref(),
            Some(
                "structured output is not available for this model: the output constraint \
                 was not applied: Hello"
            )
        );
        let out = e.step().unwrap();
        assert_eq!(out[0].0, "q2");
        assert!(out[0].1.error.is_none());
        let events = st.lock().unwrap().events.clone();
        assert_eq!(events.last().map(String::as_str), Some("p1: second"));
        assert!(!events.iter().any(|e| e == "p1: hello"), "{events:?}");
    }

    #[test]
    fn build_gen_config_skips_chat_template_when_pretemplated_even_with_thinking() {
        let sampling = SamplingParams::default();
        let cfg_think = build_gen_config(0, 0, true, 128, 0.0, true, &sampling, None);
        assert!(cfg_think.skip_chat_template);
        let cfg_nothink = build_gen_config(0, 0, true, 128, 0.0, false, &sampling, None);
        assert!(cfg_nothink.skip_chat_template);
        let cfg_raw = build_gen_config(0, 0, false, 128, 0.0, true, &sampling, None);
        assert!(!cfg_raw.skip_chat_template);
    }

    // ---- Gemma 4 tool-call markers -----------------------------------------

    /// Records every keep list handed to it, standing in for the shim.
    #[derive(Default)]
    struct KeepSpy {
        calls: Vec<Vec<(u32, String)>>,
        fail: bool,
    }

    impl KeepTokenSink for KeepSpy {
        fn set_keep_tokens(&mut self, keep: &[(u32, String)]) -> Result<(), OvError> {
            self.calls.push(keep.to_vec());
            if self.fail {
                return Err(OvError::Native("refused".into()));
            }
            Ok(())
        }
    }

    fn model_dir_with_tokenizer(tok: Option<&tokenizers::Tokenizer>) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        if let Some(tok) = tok {
            tok.save(dir.path().join("tokenizer.json"), false).unwrap();
        }
        dir
    }

    #[test]
    fn keep_list_comes_from_the_models_tokenizer_json() {
        let dir = model_dir_with_tokenizer(Some(&crate::decode_keep::tests::marker_tokenizer()));
        assert_eq!(
            tool_marker_keep_list(dir.path()),
            vec![
                (4, "<|tool_call>".to_string()),
                (5, "<tool_call|>".to_string()),
                (6, "<|\"|>".to_string()),
            ]
        );
    }

    /// The tokenizer is parsed only when its bytes hold the call-open
    /// marker: a file without it gives an empty list unparsed (here, not
    /// even JSON), one with it is parsed (and its errors are reported).
    #[test]
    fn keep_list_parses_the_tokenizer_only_when_it_has_the_marker() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, "not json, no marker").unwrap();
        assert_eq!(read_keep_list(&path), Ok(Vec::new()));
        std::fs::write(&path, "not json, but <|tool_call>").unwrap();
        assert!(read_keep_list(&path).is_err());
        crate::decode_keep::tests::marker_tokenizer()
            .save(&path, false)
            .unwrap();
        assert_eq!(read_keep_list(&path).map(|k| k.len()), Ok(3));
    }

    #[test]
    fn keep_list_is_empty_without_markers_or_without_a_tokenizer_json() {
        let none = model_dir_with_tokenizer(None);
        assert!(tool_marker_keep_list(none.path()).is_empty());

        let unreadable = tempfile::tempdir().unwrap();
        std::fs::write(unreadable.path().join("tokenizer.json"), "not json").unwrap();
        assert!(tool_marker_keep_list(unreadable.path()).is_empty());

        let plain: tokenizers::Tokenizer = r#"{"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[
              {"id":2,"content":"<turn|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
            "post_processor":null,"decoder":{"type":"Fuse"},
            "model":{"type":"WordLevel","vocab":{"a":0,"b":1,"<turn|>":2},"unk_token":"a"}}"#
            .parse()
            .unwrap();
        let dir = model_dir_with_tokenizer(Some(&plain));
        assert!(tool_marker_keep_list(dir.path()).is_empty());
    }

    #[test]
    fn keep_tokens_are_passed_once_at_creation() {
        let keep = tool_marker_ids(&crate::decode_keep::tests::marker_tokenizer());
        let mut spy = KeepSpy::default();
        install_keep_tokens(&mut spy, &keep);
        assert_eq!(spy.calls, vec![keep]);
    }

    #[test]
    fn an_empty_keep_list_never_reaches_the_shim() {
        let mut spy = KeepSpy::default();
        install_keep_tokens(&mut spy, &[]);
        assert!(spy.calls.is_empty());
    }

    #[test]
    fn a_refused_keep_list_does_not_fail_the_load() {
        let keep = tool_marker_ids(&crate::decode_keep::tests::marker_tokenizer());
        let mut spy = KeepSpy {
            fail: true,
            ..Default::default()
        };
        install_keep_tokens(&mut spy, &keep);
        assert_eq!(spy.calls.len(), 1);
    }

    // ---- A best-effort grammar past a full schema budget -------------------

    /// While the rebuild floor holds, a best-effort grammar past the budget
    /// is dropped (too_complex) and the task runs unconstrained: no 400, no
    /// refusal counted, nothing recorded. A strict one in the same state
    /// gets the budget-full 400.
    #[test]
    fn stateful_best_effort_past_the_budget_under_the_floor_is_dropped_and_strict_gets_the_400() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = stateful_full_budget(&clock);
        clock.advance(Duration::from_secs(1));
        // Back under the floor: rebuild once (the schema that triggered it
        // is admitted on the new pipeline), then fill the new budget.
        e.submit(schema_task("trigger", &full_budget_body(1000)))
            .unwrap();
        for i in 0..MAX_DISTINCT_SCHEMAS - 1 {
            e.submit(schema_task(&format!("u{i}"), &full_budget_body(2000 + i)))
                .unwrap();
        }
        while !e.pending.is_empty() {
            e.step().unwrap();
        }
        assert!(e.rebuild.wait().is_some(), "the floor holds");
        let builds = st.lock().unwrap().builds;

        let before = unenforced(UnenforcedReason::TooComplex);
        e.submit(soft_schema_task("soft", &full_budget_body(3000)))
            .unwrap();
        assert_eq!(e.pending.last().unwrap().grammar, None, "dropped");
        assert!(unenforced(UnenforcedReason::TooComplex) > before);
        assert_eq!(
            (e.schema_budget.refused, e.schema_budget.full_warnings),
            (0, 0)
        );
        assert_eq!(e.schema_budget.len(), MAX_DISTINCT_SCHEMAS);
        assert_eq!(st.lock().unwrap().builds, builds, "no rebuild");

        let m = refusal(e.submit(schema_task("strict", &full_budget_body(3001))));
        assert!(
            m.starts_with(
                "structured output is not available for this model: this worker has reached its \
                 limit of 64 distinct response_format schemas per pipeline"
            ) && m.contains("the next rebuild can start in"),
            "{m}"
        );
        assert_eq!(e.schema_budget.refused, 1);
    }

    /// Past the budget with a rebuild allowed, a best-effort grammar
    /// triggers the rebuild like a strict one, then runs constrained on the
    /// new pipeline (it is not refused: the budget has room again).
    #[test]
    fn stateful_best_effort_past_the_budget_rebuilds_then_runs_constrained() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = stateful_full_budget(&clock);
        let body = full_budget_body(1000);
        e.submit(soft_schema_task("soft", &body)).unwrap();
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(&st.lock().unwrap().events[..2], ["drop p0", "build"]);
        assert!(e.pending[0].grammar.is_some(), "still constrained");
        assert!(e.schema_budget.seen.contains(&body));
        assert_eq!(e.schema_budget.refused, 0);
        let out = e.step().unwrap();
        assert_eq!(out[0].0, "soft");
        assert!(out[0].1.is_final && out[0].1.error.is_none());
    }

    /// The rebuilt pipeline fails the structured-output check: the
    /// best-effort grammar that triggered the rebuild is dropped as
    /// probe_failed and the task runs unconstrained.
    #[test]
    fn stateful_best_effort_after_a_rebuild_whose_check_fails_runs_unconstrained() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = stateful_full_budget(&clock);
        st.lock().unwrap().probe_answer = Some("Hello".into());
        let before = unenforced(UnenforcedReason::ProbeFailed);
        e.submit(soft_schema_task("soft", &full_budget_body(1000)))
            .unwrap();
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(e.pending[0].grammar, None);
        assert!(unenforced(UnenforcedReason::ProbeFailed) > before);
        assert!(e.schema_budget.seen.is_empty());
    }

    /// A failed rebuild is a node fault: the best-effort request gets the
    /// same 5xx as everyone.
    #[test]
    fn a_failed_rebuild_fails_a_best_effort_request_too() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = stateful_full_budget(&clock);
        st.lock().unwrap().build_err = Some("device lost".into());
        assert!(matches!(
            e.submit(soft_schema_task("soft", &full_budget_body(1000))),
            Err(EngineError::Backend(_))
        ));

        let (mut e, st) = cb_full_budget(&clock);
        st.lock().unwrap().build_err = Some("device lost".into());
        assert!(matches!(
            e.submit(soft_schema_task("soft", &full_budget_body(1000))),
            Err(EngineError::Backend(_))
        ));
    }

    #[test]
    fn cb_best_effort_past_the_budget_on_an_idle_engine_rebuilds_then_runs_constrained() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = cb_full_budget(&clock);
        let body = full_budget_body(1000);
        e.submit(soft_schema_task("soft", &body)).unwrap();
        assert_eq!(st.lock().unwrap().events, vec!["drop", "build"]);
        assert_eq!(e.rebuild.rebuilds, 1);
        assert!(st.lock().unwrap().last_added_grammar, "sent constrained");
        assert!(e.active.last().unwrap().grammar_hash.is_some());
        assert!(e.schema_budget.seen.contains(&body));
        assert_eq!(e.schema_budget.refused, 0);
    }

    /// With requests in flight a rebuild would need a drain, which would
    /// cost requests a 503 for the forced tool's sake alone: a best-effort
    /// grammar past the budget is dropped (too_complex) and runs now,
    /// unconstrained. No drain starts, no refusal is counted, nothing is
    /// recorded. A strict schema in the same state still starts the drain.
    #[test]
    fn cb_best_effort_past_the_budget_with_requests_in_flight_is_dropped_and_runs_now() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, st) = cb_full_budget(&clock);
        st.lock().unwrap().default_read =
            Some(read_of(CbStatus::Running, 1, "x", CbFinish::Unknown));
        e.submit(task("a", 8)).unwrap();
        let body = full_budget_body(1000);
        let before = unenforced(UnenforcedReason::TooComplex);
        e.submit(soft_schema_task("soft", &body)).unwrap();
        assert_eq!(e.rebuild.draining_since, None, "no drain started");
        assert!(!st.lock().unwrap().last_added_grammar, "sent unconstrained");
        assert_eq!(e.active.last().unwrap().grammar_hash, None);
        assert!(unenforced(UnenforcedReason::TooComplex) > before);
        assert_eq!(
            (e.schema_budget.refused, e.schema_budget.full_warnings),
            (0, 0)
        );
        assert_eq!(e.schema_budget.len(), MAX_DISTINCT_SCHEMAS);
        assert!(!e.schema_budget.seen.contains(&body));
        assert!(st.lock().unwrap().events.is_empty(), "no rebuild");
        assert_eq!(e.active.len(), 2);

        // A strict schema in the same state: the parent's drain and 400.
        assert_eq!(
            refusal(e.submit(schema_task("strict", &full_budget_body(1001)))),
            BUDGET_FULL_DRAIN_400
        );
        assert!(e.rebuild.draining_since.is_some());
    }

    /// During a drain every submit gets the retryable 503, a best-effort
    /// one included: it is not a grammar error, nothing is dropped.
    #[test]
    fn cb_best_effort_during_a_drain_gets_unavailable_like_any_request() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, _st, _) = cb_draining(&clock);
        for body in [full_budget_body(0), full_budget_body(5000)] {
            assert!(matches!(
                e.submit(soft_schema_task("soft", &body)),
                Err(EngineError::Unavailable(_))
            ));
        }
    }

    /// CB under the floor: the best-effort grammar is dropped and runs now,
    /// a strict one gets the budget-full 400 that says when the next
    /// rebuild can start.
    #[test]
    fn cb_best_effort_past_the_budget_under_the_floor_is_dropped_and_strict_gets_the_400() {
        let clock = FakeClock::new(Duration::ZERO);
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine_at(&st, &clock);
        cb_fill_and_finish(&mut e, &st, 0);
        e.submit(soft_schema_task("soft", &full_budget_body(1000)))
            .unwrap();
        assert!(!st.lock().unwrap().last_added_grammar, "sent unconstrained");
        assert!(st.lock().unwrap().events.is_empty(), "no rebuild");
        assert_eq!(e.schema_budget.refused, 0);
        assert_eq!(
            refusal(e.submit(schema_task("strict", &full_budget_body(1001)))),
            BUDGET_FULL_400
        );
    }

    /// A best-effort grammar goes by the floor the operator set, not the
    /// default: under a 60 s floor it is dropped, and once the 60 s pass an
    /// idle CB engine rebuilds and runs it constrained, long before the
    /// default 10 minutes.
    #[test]
    fn a_best_effort_grammar_honours_a_non_default_rebuild_floor() {
        let floor = rebuild_floor(Some("60"));
        assert_eq!(floor, Duration::from_secs(60));
        let clock = FakeClock::new(Duration::ZERO);
        let st = Arc::new(Mutex::new(MockState::default()));
        let mut e = mock_engine_at(&st, &clock);
        e.rebuild = RebuildState::new(Box::new(clock.clone()), floor);
        cb_fill_and_finish(&mut e, &st, 0);

        clock.advance(floor - Duration::from_secs(1));
        e.submit(soft_schema_task("under", &full_budget_body(1000)))
            .unwrap();
        assert!(!st.lock().unwrap().last_added_grammar, "sent unconstrained");
        assert!(st.lock().unwrap().events.is_empty(), "no rebuild");
        assert_eq!(e.rebuild.rebuilds, 0);
        let out = e.step().unwrap();
        assert!(out.iter().all(|(_, c)| c.is_final));
        assert!(e.active.is_empty());

        clock.advance(Duration::from_secs(1));
        let body = full_budget_body(1001);
        e.submit(soft_schema_task("past", &body)).unwrap();
        assert_eq!(st.lock().unwrap().events, vec!["drop", "build"]);
        assert_eq!(e.rebuild.rebuilds, 1);
        assert!(st.lock().unwrap().last_added_grammar, "sent constrained");
        assert!(e.schema_budget.seen.contains(&body));
        assert_eq!(e.schema_budget.refused, 0);
        assert!(REBUILD_FLOOR > floor);
    }

    /// Every pipeline built from a recipe, a rebuilt one included, is
    /// handed the recipe's keep list.
    #[test]
    fn a_pipeline_built_from_the_recipe_gets_its_keep_tokens() {
        let keep = tool_marker_ids(&crate::decode_keep::tests::marker_tokenizer());
        let recipe = PipelineRecipe {
            model_path: "m".into(),
            device: "CPU".into(),
            plugin: PluginConfig::default(),
            kind: PipelineKind::Plain,
            disable_prefix_caching: false,
            keep: keep.clone(),
        };
        let spy = recipe.with_keep_tokens(KeepSpy::default());
        assert_eq!(spy.calls, vec![keep]);
        let recipe = PipelineRecipe {
            keep: Vec::new(),
            ..recipe
        };
        assert!(recipe.with_keep_tokens(KeepSpy::default()).calls.is_empty());
    }

    /// The stateful rebuild counts the queued tasks' schemas against the new
    /// budget, which can fill it again. A best-effort grammar whose refusal
    /// rebuilt the pipeline is then re-checked: dropped (too_complex), not
    /// recorded, so the budget never passes its limit.
    #[test]
    fn stateful_best_effort_after_a_rebuild_refilled_by_the_queue_is_dropped() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, _st) = stateful_full_budget(&clock);
        // 64 queued tasks whose schemas were let through already.
        for i in 0..MAX_DISTINCT_SCHEMAS {
            e.submit(schema_task(&format!("q{i}"), &full_budget_body(i)))
                .unwrap();
        }
        let before = unenforced(UnenforcedReason::TooComplex);
        e.submit(soft_schema_task("soft", &full_budget_body(1000)))
            .unwrap();
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(e.pending.last().unwrap().grammar, None, "dropped");
        assert!(unenforced(UnenforcedReason::TooComplex) > before);
        assert_eq!(e.schema_budget.len(), MAX_DISTINCT_SCHEMAS);
        assert!(!e.schema_budget.seen.contains(&full_budget_body(1000)));
    }

    /// The CB rebuild runs with nothing in flight and starts an empty
    /// budget: the best-effort schema that triggered it is the only one
    /// recorded.
    #[test]
    fn cb_best_effort_rebuild_starts_an_empty_budget_and_records_only_its_schema() {
        let clock = FakeClock::new(Duration::ZERO);
        let (mut e, _st) = cb_full_budget(&clock);
        assert_eq!(e.schema_budget.len(), MAX_DISTINCT_SCHEMAS);
        let body = full_budget_body(1000);
        e.submit(soft_schema_task("soft", &body)).unwrap();
        assert_eq!(e.rebuild.rebuilds, 1);
        assert_eq!(e.schema_budget.len(), 1);
        assert!(e.schema_budget.seen.contains(&body));
        assert!(e.active.last().unwrap().grammar_hash.is_some());
    }
}
