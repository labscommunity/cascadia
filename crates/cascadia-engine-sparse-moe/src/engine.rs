//! Engine + Builder wiring for the sparse-MoE runner.
//!
//! Two roles:
//! - **Single-stage** (`total == 1`): one Engine holds the full model
//!   and runs `Runner::generate` directly. The path that hit 100% on
//!   the K2.6 quality eval in PR #7.
//! - **Pipeline-parallel** (`total >= 2`): N Engines hold contiguous
//!   layer slices and exchange F32 hidden states over `cascadia-transport`.
//!   Rank 0 owns the API, layer 0, and the prefill+decode driver loop.
//!   Last rank owns the head and sampler. Middle ranks just relay.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use cascadia_engine::{Builder, Engine, EngineError, EngineResult, LoadStream};
use cascadia_metrics::UnenforcedReason;
use cascadia_ov_genai_shim::PluginConfig;
use cascadia_transport::{ActivationClient, ActivationServer};
use cascadia_types::{
    append_resume_ids, Chunk, FinishReason, GenerationTask, LoadProgress, PeerLayout, ShardSpec,
    TaskId,
};
use futures::stream;
use tokenizers::Tokenizer;
use tokio::sync::Mutex as TokioMutex;
use tracing::{info, warn};

use crate::constrained::{
    activate, drop_best_effort_grammar, drop_on_latched_link, is_best_effort, unconfirmed_step,
    BestEffort, GrammarSlot, StageMasks,
};
use crate::dist::{close_injected_links_on_latch, reattach_target};
use crate::dist::{
    forward_reset, recv_forward_batch_body_server, recv_forward_body_server, recv_key_body_server,
    recv_kind_server, recv_stream_close_body_server, recv_stream_tokens_body_client,
    recv_token_batch_body_client, send_cache_prefix, send_forward, send_forward_batch,
    send_forward_batch_prefill, send_forward_batch_prefill_nosample, send_forward_nosample,
    send_forward_prefill, send_reset, send_restore_prefix, send_stream_close, send_stream_feed,
    send_stream_tokens_upstream, send_token_batch_upstream, send_token_upstream, FrameKind,
    StageTransport, STREAM_FEED_FINAL, STREAM_FEED_OPEN,
};
#[cfg(feature = "kv_coord")]
use crate::dist::{
    recv_capture_ack_body_client, recv_capture_body_server, recv_capture_v2_body_server,
    recv_restore_body_server, recv_restore_carry_body_server, recv_restore_verdict, send_capture,
    send_capture_ack_upstream, send_restore, send_restore_ack_upstream, send_restore_carry,
    CAPTURE_ACK_TIMEOUT,
};
use crate::dist::{MaskCols, MASK_ACK};
use crate::kv_prefix_cache::KvPrefixCache;
use crate::manifest::Manifest;
use crate::ov_moe::OvMoeRunner;
use cascadia_grammar::{CompiledGrammar, GrammarMask};
use std::num::NonZeroUsize;

use crate::runner::{LayerRange, Runner, RunnerError, RunnerOptions};

#[derive(Default, Debug, Clone)]
pub struct SparseMoEBuilderConfig {
    pub model_dir: PathBuf,
    pub device: String,
    pub cache_dir: Option<String>,
    // ---- glm5 tunables, config-threaded ----------------------------------
    // Each of these is otherwise read from the process environment deep inside
    // the engine. A host that loads the engine in-process cannot set those
    // (`set_var` is `unsafe` under edition 2024, and process-global), so they
    // travel as config instead. `None` means "use the env value", preserving
    // every existing env-driven deployment byte-for-byte.
    //
    // Deliberately absent: `profile`. `CASCADIA_GLM5_PROFILE` is read from a
    // `OnceLock` process global in the decode loop, which no config can reach;
    // it stays env-only rather than becoming a field that silently does nothing.
    /// Context budget for the staged arches (glm5, dsv4, inkling). `None` or 0 → that arch's
    /// `CASCADIA_<ARCH>_MAX_SEQ`, else its default ([`crate::glm::stage::GLM5_DEFAULT_MAX_SEQ`] for glm5).
    pub max_seq: Option<usize>,
    /// The server's known context window. The Kimi K2.6 and MiniMax-M2 paths
    /// that make the whole answer in one step cut its limit to what the prompt
    /// leaves of this window.
    pub context_window: Option<u32>,
    /// KV-prefix-cache depth. `None` → `CASCADIA_GLM5_PREFIX_CACHE` (0 = off) for
    /// glm5, `CASCADIA_QWEN4_PREFIX_CACHE` for qwen4_moe (default 4 on one
    /// machine, 0 when split across machines; 0 = off).
    pub prefix_cache_depth: Option<u32>,
    /// bf16 MLA latent / k_pe KV cache. `None` → `CASCADIA_GLM5_BF16_KV` (off).
    pub bf16_kv: Option<bool>,
    /// Force exact-f32 embed + lm_head. `None` → `CASCADIA_GLM5_F32_HEAD`.
    /// Modelled as the opt-OUT: bf16 head is the default-ON production path.
    pub f32_head: Option<bool>,
    /// Async lookahead expert prefetch. `None` → `CASCADIA_GLM5_LOOKAHEAD` (off).
    pub lookahead: Option<bool>,
    /// Expert storage mode (`"eager"` | `"mmap"`). `None` → `CASCADIA_GLM5_EXPERTS`.
    pub experts_mode: Option<String>,
    /// OV expert cache count backstop. `None` → `CASCADIA_GLM5_OV_CACHE` (64).
    pub ov_cache_entries: Option<u32>,
    /// OV expert cache byte budget in MiB (primary bound). `None` →
    /// `CASCADIA_GLM5_OV_CACHE_MB` (2048).
    pub ov_cache_mb: Option<u64>,
    /// Extra `(key, value)` OV plugin properties plumbed verbatim from the CLI.
    /// Applied via the shared `PluginConfig` to every OV-compiled IR on this
    /// rank: embedding, transformer shells, head, and — for `ov_ir`-format
    /// experts — each per-expert IR. Exempt: the per-layer router subgraphs
    /// (compiled with a fresh empty plugin) and `int4_bin` experts (no OV
    /// compile at all).
    pub ov_properties: Vec<(String, String)>,
    pub max_cached_experts: u32,
    /// Expert-parallel driver: the expert workers (`host:port`) this rank
    /// dispatches MoE work to (Inkling family). Non-empty ⇒ this rank runs
    /// every layer's attention/router locally and holds NO expert weights;
    /// `total` must be 1. See `docs/perf/INKLING_SCALING.md`.
    pub ep_workers: Vec<(String, u16)>,
    /// Expert-parallel worker: `(index, count)` — this process serves the
    /// experts homed on shard `index` of `count` for every MoE layer and
    /// nothing else (no attention, no sequence state, no API).
    pub ep_worker: Option<(u32, u32)>,
    /// Optional explicit expert placement, identical on driver and workers.
    pub ep_placement: Option<PathBuf>,
    /// Pipeline stage index (0-based).
    pub rank: u32,
    /// Number of pipeline stages.
    pub total: u32,
    /// If `Some(k)` and `k < manifest.top_k`, only the first k experts per
    /// token are dispatched per shell layer. See `docs/perf/A3_TOPK_REDUCTION.md`.
    pub top_k_override: Option<u32>,
    /// Skip experts whose router weight falls below this threshold.
    /// 0.0 / None = disabled. Applied AFTER `top_k_override`.
    pub routing_threshold: Option<f32>,
    /// If `Some(k > 0)`, the engine runs n-gram (Prompt-Lookup,
    /// Yang et al. 2025) speculative decode instead of the plain greedy
    /// generate path. K is the per-round draft proposal length;
    /// see [`crate::ngram_draft::DEFAULT_DRAFT_K`] (currently 8) for the
    /// recommended default.
    ///
    /// - **Single-stage** (`total == 1`): uses
    ///   [`crate::runner::Runner::generate_speculative`] directly.
    /// - **Pipeline-parallel** (`total > 1`): rank 0 batches the K draft
    ///   verifies into one [`crate::dist::FrameKind::ForwardBatch`]
    ///   frame per round (one wire round-trip per round vs K round-trips
    ///   the per-token Forward path would pay). Worker ranks
    ///   transparently service ForwardBatch alongside the per-token
    ///   path — no per-rank flag needed.
    pub spec_decode_k: Option<u32>,
    /// Max entries in the static-prompt KV-prefix cache. `0` disables
    /// the cache (default). Each entry holds the populated K/V buffers
    /// for the cached prompt prefix — at K2.6 dimensions a 512-token
    /// snapshot is ~150 MiB, so practical caps for a chat workload
    /// are 1..8. See [`crate::kv_prefix_cache`] for the full design.
    ///
    /// Single-stage only on this PR — wiring the cache across pipeline
    /// stages requires a new transport frame for snapshot exchange,
    /// deferred to a follow-up. With `total > 1` this field is a no-op.
    pub kv_prefix_cache_size: u32,
    /// Magnitude threshold for the two-phase Gate-first FFN sparsity
    /// skip — see [`crate::runner::Runner::set_ffn_sparsity_threshold`].
    /// `0.0` = disabled (dense fallback; output bit-identical).
    /// Useful range for SwiGLU: 0.05–0.15. Higher = more skip + lower
    /// quality.
    pub ffn_sparsity_threshold: f32,
    /// Issue #35 — use the AXPY-form down kernel from
    /// [`cascadia_int4_gemm::ffn_axpy`] in the sparse FFN path. Only
    /// active when [`Self::ffn_sparsity_threshold`] > 0. Per-expert
    /// transposed-and-requantized down weights are persisted to
    /// [`Self::ffn_axpy_cache_dir`] (default
    /// `<model_dir>/.cascadia_transposed_down_v1/`) and mmap'd at
    /// runtime — this is the on-disk-cache fix that addresses PR #43's
    /// initial mmap-page-cache-eviction regression.
    pub ffn_axpy_down: bool,
    /// Override location for the AXPY-form transposed-down cache.
    /// `None` ⇒ `<model_dir>/.cascadia_transposed_down_v1/`. Set
    /// to a fast local NVMe path if the model directory is on a
    /// slow / read-only mount.
    pub ffn_axpy_cache_dir: Option<PathBuf>,
    /// When `true`, eagerly pre-build the AXPY transposed-down
    /// cache for every `(layer, expert)` this rank may dispatch,
    /// at `Builder::build` time. Avoids the in-line build cost on
    /// the first prompt that touches each expert (recommended for
    /// diverse-prompt production workloads). At K2.6 dimensions
    /// the prebuild cost is ~7 min single-threaded or ~20 s with
    /// rayon; disk cost ~190 GiB on top of the model.
    pub ffn_axpy_prebuild: bool,
    /// Issue #38 (CHESS) — load per-channel FFN sparsity thresholds
    /// from this file. The file is produced by the
    /// `calibrate_ffn_thresholds` bin from a capture run. `None`
    /// (default) keeps the scalar [`Self::ffn_sparsity_threshold`]
    /// behaviour. When set, the per-channel τ vector takes precedence
    /// over the scalar τ for any layer covered by the file.
    pub ffn_sparsity_thresholds_file: Option<PathBuf>,
    /// Issue #38 (CHESS) — when set, record per-(layer, channel)
    /// `|silu(gate[c])| / max_j |silu(gate[j])|` histograms during
    /// every routed expert call. The histograms are dumped to this
    /// directory on engine close. Used as input to
    /// `calibrate_ffn_thresholds`. `None` (default) disables capture.
    /// Only meaningful while the AXPY-form path is active — the
    /// non-AXPY (bf16 boundary) path doesn't surface `silu(gate)`.
    pub ffn_sparsity_capture_dir: Option<PathBuf>,
}

impl SparseMoEBuilderConfig {
    pub fn new(model_dir: impl Into<PathBuf>, device: impl Into<String>) -> Self {
        Self {
            model_dir: model_dir.into(),
            device: device.into(),
            cache_dir: None,
            // All `None` = "defer to env", so constructing a config changes
            // nothing for existing env-driven deployments.
            max_seq: None,
            context_window: None,
            prefix_cache_depth: None,
            bf16_kv: None,
            f32_head: None,
            lookahead: None,
            experts_mode: None,
            ov_cache_entries: None,
            ov_cache_mb: None,
            ov_properties: Vec::new(),
            // 0 = unbounded (default); positive = LRU cap. The env var
            // `CASCADIA_MAX_EXPERTS_CACHED` overrides this if set.
            // See PowerInfer SmallThinker `MAX_N_CACHED` (MIT).
            max_cached_experts: 0,
            ep_workers: Vec::new(),
            ep_worker: None,
            ep_placement: None,
            rank: 0,
            total: 1,
            top_k_override: None,
            routing_threshold: None,
            spec_decode_k: None,
            kv_prefix_cache_size: 0,
            ffn_sparsity_threshold: 0.0,
            ffn_axpy_down: false,
            ffn_axpy_cache_dir: None,
            ffn_axpy_prebuild: false,
            ffn_sparsity_thresholds_file: None,
            ffn_sparsity_capture_dir: None,
        }
    }

    pub fn with_rank(mut self, rank: u32, total: u32) -> Self {
        self.rank = rank;
        self.total = total;
        self
    }

    /// The server's known context window (see [`Self::context_window`]).
    pub fn with_context_window(mut self, window: Option<u32>) -> Self {
        self.context_window = window;
        self
    }

    /// Enable speculative decoding with the given draft K. Single-stage
    /// only; ignored on multi-stage configs.
    pub fn with_spec_decode_k(mut self, k: u32) -> Self {
        self.spec_decode_k = if k == 0 { None } else { Some(k) };
        self
    }

    /// Set the KV-prefix cache capacity (number of entries). `0`
    /// disables the cache.
    pub fn with_kv_prefix_cache_size(mut self, n: u32) -> Self {
        self.kv_prefix_cache_size = n;
        self
    }

    /// Set the LRU bound on the expert cache (number of entries). `0`
    /// = unbounded (default; preserves pre-LRU behaviour). Positive =
    /// cap on resident experts; LRU eviction when the cache is full.
    ///
    /// Inspired by PowerInfer SmallThinker's `MAX_N_CACHED` env var.
    /// At K2.6 dimensions each cached expert is ≈25 MiB so a cap of 256
    /// roughly bounds the expert pool at 6.4 GiB.
    pub fn with_max_cached_experts(mut self, n: u32) -> Self {
        self.max_cached_experts = n;
        self
    }

    /// Set the magnitude threshold for two-phase Gate-first FFN
    /// sparsity. `0.0` = dense (default; output bit-identical to the
    /// pre-port path). `0.05`–`0.15` is the useful range for SwiGLU.
    /// See [`crate::runner::Runner::set_ffn_sparsity_threshold`].
    pub fn with_ffn_sparsity_threshold(mut self, t: f32) -> Self {
        self.ffn_sparsity_threshold = if t > 0.0 { t } else { 0.0 };
        self
    }

    /// Issue #35 — enable the AXPY-form down kernel. Only has an
    /// effect when `ffn_sparsity_threshold > 0`. Lazily builds + caches
    /// transposed-and-requantized down weights per expert (~8.26 MiB
    /// extra heap per cached expert at K2.6 dimensions).
    pub fn with_ffn_axpy_down(mut self, on: bool) -> Self {
        self.ffn_axpy_down = on;
        self
    }
}

/// Build the [`RunnerOptions`] from the engine config + environment.
///
/// Env-var override order (highest precedence first):
///   1. `CASCADIA_MAX_EXPERTS_CACHED` (decimal integer; `0` = unbounded)
///   2. `config.max_cached_experts`   (`0` = unbounded)
///
/// Bad env-var values (non-integer, negative) are logged and fall
/// through to the config value.
pub(crate) fn resolve_runner_options(cfg: &SparseMoEBuilderConfig) -> RunnerOptions {
    let from_env = std::env::var("CASCADIA_MAX_EXPERTS_CACHED")
        .ok()
        .and_then(|s| {
            s.trim()
                .parse::<u32>()
                .map_err(|e| {
                    warn!(env = %s, err = %e, "ignoring invalid CASCADIA_MAX_EXPERTS_CACHED");
                })
                .ok()
        });
    let raw = from_env.unwrap_or(cfg.max_cached_experts);
    let max_cached_experts = if raw == 0 {
        None
    } else {
        // `raw > 0` ⇒ safe cast.
        Some(NonZeroUsize::new(raw as usize).expect("raw > 0"))
    };
    info!(
        from_env = ?from_env,
        from_cfg = cfg.max_cached_experts,
        resolved = ?max_cached_experts.map(NonZeroUsize::get),
        "resolved expert-cache LRU cap (None = unbounded)"
    );
    // `ffn_axpy_prebuild` is consumed in `Builder::build` after the
    // Runner is constructed, not via RunnerOptions — keeps the
    // Runner constructor side-effect-free.
    RunnerOptions {
        max_cached_experts,
        ffn_sparsity_threshold: cfg.ffn_sparsity_threshold,
        ffn_axpy_down: cfg.ffn_axpy_down,
        ffn_axpy_cache_dir: cfg.ffn_axpy_cache_dir.clone(),
        ffn_sparsity_thresholds_file: cfg.ffn_sparsity_thresholds_file.clone(),
        ffn_sparsity_capture_dir: cfg.ffn_sparsity_capture_dir.clone(),
    }
}

pub struct SparseMoEBuilder {
    pub config: SparseMoEBuilderConfig,
    runner: Option<Runner>,
    /// Set instead of `runner` when the manifest selects the OV-IR shell
    /// backend (MiniMax-M2). Single-stage only.
    ov_runner: Option<OvMoeRunner>,
    /// Set when the manifest's arch is "deepseek_v4" (Rust dsv4 shell +
    /// int4 experts; its manifest schema differs from [`Manifest`]).
    dsv4_runner: Option<crate::dsv4::stage::Dsv4Runner>,
    /// Set when the manifest's arch is "glm5" (Rust glm5 shell + int4 experts).
    glm_runner: Option<crate::glm::stage::GlmRunner>,
    /// Set when the manifest's arch is "inkling" (Rust Inkling shell + int4 experts).
    inkling_runner: Option<crate::inkling::stage::InklingRunner>,
    /// Set when the manifest's arch is "qwen4_moe" (Rust Qwen4-35B-A3B shell + int4 experts).
    qwen4_runner: Option<crate::qwen4::stage::Qwen4Runner>,
    /// Expert-parallel driver: one connection per expert worker (`ep_workers`).
    ep_clients: Vec<Arc<TokioMutex<ActivationClient>>>,
    /// Expert-parallel worker: the driver's connection (`ep_worker`).
    ep_server: Option<Arc<TokioMutex<ActivationServer>>>,
    /// Expert-parallel worker: its expert shard, loaded in `load`.
    ep_bank: Option<crate::inkling::ep::ExpertBank>,
    tokenizer: Option<Tokenizer>,
    /// Structured output: set up next to rank 0's tokenizer with the EOS ids
    /// the engine stops on; the factory is built on the first json task.
    grammar: GrammarSlot,
    listen_host: String,
    listen_port: Option<u16>,
    transport: StageTransport,
}

/// The `arch` string of `<dir>/manifest.json`, read as raw JSON (the Rust-shell
/// families each carry their own manifest schema, so the family is chosen
/// before any strict parse).
fn peek_arch(dir: &std::path::Path) -> Option<String> {
    let s = std::fs::read_to_string(dir.join("manifest.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&s).ok()?;
    v.get("arch").and_then(|a| a.as_str()).map(str::to_owned)
}

/// Outbound connect timeout for chain/star formation: a peer only starts
/// listening after it has loaded its multi-GB slice, so this must out-wait
/// the slowest cold load. Default 300 s; `CASCADIA_CONNECT_TIMEOUT_SECS`
/// overrides.
fn connect_timeout() -> std::time::Duration {
    let secs = std::env::var("CASCADIA_CONNECT_TIMEOUT_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(300);
    std::time::Duration::from_secs(secs)
}

/// `CASCADIA_<FAMILY>_MAX_SEQ` when set to a positive integer (`=0` and junk
/// fall through to `default`), so every family reads the knob the same way.
fn env_max_seq(var: &str, default: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

/// A staged arch's context budget: a non-zero configured `max_seq` wins, else
/// [`env_max_seq`]. Zero means unset, so a 0 never becomes a window that refuses
/// every prompt.
fn staged_max_seq(configured: Option<usize>, var: &str, default: usize) -> usize {
    configured
        .filter(|&n| n > 0)
        .unwrap_or_else(|| env_max_seq(var, default))
}

fn dsv4_max_seq(configured: Option<usize>) -> usize {
    staged_max_seq(
        configured,
        "CASCADIA_DSV4_MAX_SEQ",
        crate::dsv4::stage::DSV4_DEFAULT_MAX_SEQ,
    )
}

fn inkling_max_seq(configured: Option<usize>) -> usize {
    staged_max_seq(
        configured,
        "CASCADIA_INKLING_MAX_SEQ",
        crate::inkling::stage::INKLING_DEFAULT_MAX_SEQ,
    )
}

fn glm5_max_seq(configured: Option<usize>) -> usize {
    staged_max_seq(
        configured,
        "CASCADIA_GLM5_MAX_SEQ",
        crate::glm::stage::GLM5_DEFAULT_MAX_SEQ,
    )
}

/// The context budget `load` gives the model in `model_dir`, known before the
/// load: the same resolver each staged arch's load calls. `None` for the
/// archs that read no `max_seq` (Kimi K2.6, MiniMax-M2) and for a
/// single-rank qwen4_moe that sizes its budget from the free RAM at load.
pub fn context_budget(
    model_dir: &std::path::Path,
    configured: Option<usize>,
    total: u32,
) -> Option<usize> {
    match peek_arch(model_dir)?.as_str() {
        "deepseek_v4" => Some(dsv4_max_seq(configured)),
        "inkling" => Some(inkling_max_seq(configured)),
        "glm5" => Some(glm5_max_seq(configured)),
        "qwen4_moe" => crate::qwen4::stage::known_max_seq(model_dir, configured, total),
        _ => None,
    }
}

impl SparseMoEBuilder {
    /// Rank 0 (the API rank) needs the tokenizer; workers drive themselves from
    /// the hidden states on the wire. Shared by every Rust-shell family.
    /// `eos` is every id the engine stops on, for the structured-output
    /// grammar factory (built from the same file on the first json task).
    fn load_rank0_tokenizer(&mut self, rank: u32, family: &str, eos: &[u32]) -> EngineResult<()> {
        if rank != 0 {
            return Ok(());
        }
        let tok_path = self.config.model_dir.join("tokenizer.json");
        if tok_path.exists() {
            self.tokenizer = Some(
                Tokenizer::from_file(&tok_path)
                    .map_err(|e| EngineError::Backend(format!("load tokenizer.json: {e}")))?,
            );
            self.grammar = GrammarSlot::from_tokenizer_file(tok_path, eos.to_vec());
        } else {
            warn!(
                "no tokenizer.json at {} — {family} engine will only accept pre-tokenized inputs",
                tok_path.display()
            );
        }
        Ok(())
    }

    pub fn new(config: SparseMoEBuilderConfig) -> Self {
        Self {
            config,
            runner: None,
            ov_runner: None,
            dsv4_runner: None,
            glm_runner: None,
            inkling_runner: None,
            qwen4_runner: None,
            ep_clients: Vec::new(),
            ep_server: None,
            ep_bank: None,
            tokenizer: None,
            grammar: GrammarSlot::default(),
            listen_host: "0.0.0.0".into(),
            listen_port: None,
            transport: StageTransport::default(),
        }
    }
}

#[async_trait]
impl Builder for SparseMoEBuilder {
    fn configure_listen(&mut self, host: &str, port: u16) {
        self.listen_host = host.to_string();
        self.listen_port = Some(port);
    }

    async fn connect(&mut self, peers: PeerLayout) -> EngineResult<()> {
        // Expert-parallel worker: bind the listener the driver dials and wait
        // for it. Like a pipeline's upstream accept, this blocks until the
        // driver connects — start workers first, then the driver.
        if let Some((index, count)) = self.config.ep_worker {
            if self.config.total > 1 || !self.config.ep_workers.is_empty() {
                return Err(EngineError::InvalidConfig(
                    "an expert worker cannot also be a pipeline stage or a driver".into(),
                ));
            }
            let port = self.listen_port.ok_or_else(|| {
                EngineError::InvalidConfig(
                    "expert worker requires configure_listen() (--listen) before connect()".into(),
                )
            })?;
            let mut server = ActivationServer::new(self.listen_host.clone(), port);
            server.start().await.map_err(|e| {
                EngineError::Backend(format!("listen {}:{}: {}", self.listen_host, port, e))
            })?;
            info!(host = %self.listen_host, port, index, count, "expert worker bound; waiting for the driver");
            server
                .accept()
                .await
                .map_err(|e| EngineError::Backend(format!("accept driver: {e}")))?;
            info!(index, count, "expert worker: driver connected");
            self.ep_server = Some(Arc::new(TokioMutex::new(server)));
            return Ok(());
        }
        // Expert-parallel driver: dial every worker (they must already be
        // listening), then continue as a single-stage engine.
        if !self.config.ep_workers.is_empty() {
            if self.config.total > 1 {
                return Err(EngineError::InvalidConfig(
                    "--ep-workers runs the driver as a single stage (--total 1)".into(),
                ));
            }
            let timeout = connect_timeout();
            for (i, (host, port)) in self.config.ep_workers.iter().enumerate() {
                let mut client = ActivationClient::new(host.clone(), *port);
                client.connect_with_timeout(timeout).await.map_err(|e| {
                    EngineError::Backend(format!("connect expert worker {i} at {host}:{port}: {e}"))
                })?;
                info!(worker = i, host = %host, port, "expert worker connected");
                self.ep_clients.push(Arc::new(TokioMutex::new(client)));
            }
        }
        let single = self.config.total <= 1;
        let has_upstream = peers.upstream.is_some();
        let has_downstream = peers.downstream.is_some();
        if single {
            if has_upstream || has_downstream {
                return Err(EngineError::PeerRejected(
                    "sparse-moe with total=1 cannot have peers".into(),
                ));
            }
            return Ok(());
        }

        // Multi-stage: bind upstream listener first so downstream peer
        // can connect to us, then connect outbound to our downstream,
        // then accept the upstream connection. This matches the order
        // ov-runtime / ov-dist-spec use to avoid the bind-vs-connect
        // race at startup.
        if has_upstream {
            let port = self.listen_port.ok_or_else(|| {
                EngineError::InvalidConfig(
                    "non-first rank requires configure_listen() before connect()".into(),
                )
            })?;
            // The listener re-accepts after every drop, so take only the configured upstream.
            let up = peers.upstream.as_ref().expect("has_upstream");
            let mut server = ActivationServer::new(self.listen_host.clone(), port);
            if let Some(host) =
                cascadia_transport::upstream_identity(&up.host, up.port, &self.listen_host, port)
            {
                info!(upstream = %up, "sparse-moe worker accepts only its upstream");
                server.allow_upstream(&host, up.port).await;
            }
            server.start().await.map_err(|e| {
                EngineError::Backend(format!("listen {}:{}: {}", self.listen_host, port, e))
            })?;
            self.transport.upstream = Some(Arc::new(TokioMutex::new(server)));
            info!(
                host = %self.listen_host,
                port,
                "sparse-moe upstream bound"
            );
        }

        if let Some(down) = peers.downstream.as_ref() {
            let mut client = ActivationClient::new(down.host.clone(), down.port);
            // Cold pipeline start: a downstream rank only begins listening after
            // it has loaded its multi-GB slice, so this connect must out-wait the
            // slowest cold load. 60s was too short for the dsv4 ~30GB/rank load
            // off a cold page cache — the upstream gave up and the chain never
            // formed. Default 300s; override with CASCADIA_CONNECT_TIMEOUT_SECS.
            let connect_secs = std::env::var("CASCADIA_CONNECT_TIMEOUT_SECS")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(300);
            client
                .connect_with_timeout(std::time::Duration::from_secs(connect_secs))
                .await
                .map_err(|e| {
                    EngineError::Backend(format!("connect to {}:{}: {}", down.host, down.port, e))
                })?;
            self.transport.downstream = Some(Arc::new(TokioMutex::new(client)));
            info!(host = %down.host, port = down.port, "sparse-moe downstream connected");
        }

        if let Some(srv) = self.transport.upstream.as_ref() {
            let mut guard = srv.lock().await;
            guard
                .accept()
                .await
                .map_err(|e| EngineError::Backend(format!("accept upstream: {e}")))?;
            info!("sparse-moe upstream peer accepted");
        }

        Ok(())
    }

    /// Issue #76: wire this stage up with already-connected byte streams instead
    /// of dialing/listening. Mirrors `connect`'s three roles — an expert worker
    /// accepts the driver's one link; an expert-parallel driver takes one link
    /// per worker and runs as a single stage; a plain pipeline stage takes its
    /// upstream/downstream per rank/total. `configure_listen` is ignored on this
    /// path — the streams arrive connected. Streams must satisfy the contract on
    /// `cascadia_transport::InjectedStream`.
    async fn connect_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        // ---- Expert worker: one injected link from the driver, no pipeline. ----
        if let Some((index, count)) = self.config.ep_worker {
            // Same guard `connect` enforces in its expert-worker branch: a
            // worker is never also a pipeline stage or a driver.
            if self.config.total > 1 || !self.config.ep_workers.is_empty() {
                return Err(EngineError::InvalidConfig(
                    "an expert worker cannot also be a pipeline stage or a driver".into(),
                ));
            }
            cascadia_engine::check_connect_streams(
                cascadia_engine::LinkShape::ep_driver(),
                &links,
            )?;
            let driver = links.ep_driver.ok_or_else(|| {
                EngineError::Backend("connect_streams: validated ep_driver link missing".into())
            })?;
            info!(index, count, "expert worker: driver stream injected");
            self.ep_server = Some(Arc::new(TokioMutex::new(ActivationServer::from_stream(
                driver,
            ))));
            return Ok(());
        }
        // ---- Expert-parallel driver: one injected link per worker, in order. ----
        if !self.config.ep_workers.is_empty() {
            // Same guard `connect` enforces in its expert-parallel driver
            // branch: the driver runs as a single stage (`--total 1`); for
            // total == 1 there are no pipeline links, so the stage shape
            // carries only `ep_workers`.
            if self.config.total > 1 {
                return Err(EngineError::InvalidConfig(
                    "--ep-workers runs the driver as a single stage (--total 1)".into(),
                ));
            }
            cascadia_engine::check_connect_streams(
                cascadia_engine::LinkShape::ep_workers(self.config.ep_workers.len()),
                &links,
            )?;
            for (i, stream) in links.ep_workers.into_iter().enumerate() {
                let stream = stream.ok_or_else(|| {
                    EngineError::Backend(format!(
                        "connect_streams: validated ep_workers[{i}] link missing"
                    ))
                })?;
                info!(worker = i, "expert worker stream injected");
                self.ep_clients
                    .push(Arc::new(TokioMutex::new(ActivationClient::from_stream(
                        stream,
                    ))));
            }
            return Ok(());
        }
        // ---- Plain pipeline stage. ----
        // Role from rank/total exactly as the CLI derives its PeerLayout
        // (cascadia-cli/src/lib.rs): a single stage has no peers; otherwise
        // upstream iff not rank 0, downstream iff not the last rank.
        let total = self.config.total;
        let (stage_upstream, stage_downstream) = if total <= 1 {
            (false, false)
        } else {
            let rank = self.config.rank.min(total - 1);
            (rank != 0, rank != total - 1)
        };
        cascadia_engine::check_connect_streams(
            cascadia_engine::LinkShape::pipeline(stage_upstream, stage_downstream),
            &links,
        )?;
        // Pre-connected: no bind, no dial, no accept. Store each handle where
        // `connect` stores its TCP one, so `build()` sees an identical state.
        if let Some(up) = links.upstream {
            self.transport.upstream =
                Some(Arc::new(TokioMutex::new(ActivationServer::from_stream(up))));
        }
        if let Some(down) = links.downstream {
            self.transport.downstream = Some(Arc::new(TokioMutex::new(
                ActivationClient::from_stream(down),
            )));
        }
        Ok(())
    }

    async fn load(&mut self, shard: ShardSpec) -> EngineResult<LoadStream> {
        crate::init_thread_pool();
        let mut plugin = PluginConfig::new();
        if let Some(d) = &self.config.cache_dir {
            plugin = plugin.with("CACHE_DIR", d.clone());
        }
        for (key, val) in &self.config.ov_properties {
            plugin = plugin.with(key, val);
        }

        // DeepSeek-V4 (dsv4) shell backend: its manifest is a different
        // schema, so peek the arch before the strict Manifest parse. Rust
        // shell + int4 experts; token-by-token pipeline like the M2 path
        // (ids never cross the wire — hash layers live on rank 0).
        if peek_arch(&self.config.model_dir).as_deref() == Some("deepseek_v4") {
            let total = self.config.total.max(1);
            let rank = self.config.rank.min(total - 1);
            // Context budget sizes the rope table + KV/compressed/indexer
            // caches (memory scales with it).
            let max_seq = dsv4_max_seq(self.config.max_seq);
            if max_seq > 131072 {
                warn!(
                    max_seq,
                    "dsv4 context budget is large; per-layer caches scale with it"
                );
            }
            let runner = crate::dsv4::stage::Dsv4Runner::load_staged(
                &self.config.model_dir,
                max_seq,
                rank,
                total,
                shard.layer_start,
                shard.layer_end,
            )
            .map_err(|e| EngineError::Backend(format!("dsv4 load: {e}")))?;
            self.load_rank0_tokenizer(rank, "dsv4", runner.eos_token_ids())?;
            self.dsv4_runner = Some(runner);
            return Ok(Box::pin(stream::iter(vec![LoadProgress::message(
                "loaded DeepSeek-V4 stage (dsv4 Rust shell)",
            )])));
        }

        // Inkling shell backend (Thinking Machines' MoE): Rust GQA + relative-bias
        // + short-conv shells, int4 mmap experts, on the same staged pipeline as
        // glm5. Its manifest schema differs from the strict Manifest, so peek the
        // arch first.
        let arch = peek_arch(&self.config.model_dir);
        if arch.as_deref() == Some("inkling") {
            let placement = self
                .config
                .ep_placement
                .as_ref()
                .map(|path| {
                    let m = crate::inkling::loader::read_manifest(&self.config.model_dir)
                        .map_err(|e| EngineError::Backend(format!("inkling manifest: {e}")))?;
                    let count = self
                        .config
                        .ep_worker
                        .map(|(_, n)| n as usize)
                        .unwrap_or(self.ep_clients.len());
                    crate::inkling::ep_placement::EpPlacement::read(path, &m, count)
                        .map(Arc::new)
                        .map_err(EngineError::InvalidConfig)
                })
                .transpose()?;
            // Expert-parallel worker: only this shard's experts, for every MoE
            // layer. No runner, no tokenizer, no sequence state.
            if let Some((index, count)) = self.config.ep_worker {
                let mode = match self
                    .config
                    .experts_mode
                    .clone()
                    .or_else(|| std::env::var("CASCADIA_INKLING_EXPERTS").ok())
                    .as_deref()
                {
                    Some("eager") => crate::dsv4::loader::ExpertsMode::Eager,
                    _ => crate::dsv4::loader::ExpertsMode::Mmap,
                };
                let bank = crate::inkling::ep::load_expert_bank_with_placement(
                    &self.config.model_dir,
                    index,
                    count,
                    mode,
                    placement.as_deref(),
                )
                .map_err(|e| EngineError::Backend(format!("inkling expert bank load: {e}")))?;
                self.ep_bank = Some(bank);
                return Ok(Box::pin(stream::iter(vec![LoadProgress::message(
                    format!("loaded inkling expert shard {index}/{count}"),
                )])));
            }
            let total = self.config.total.max(1);
            let rank = self.config.rank.min(total - 1);
            let max_seq = inkling_max_seq(self.config.max_seq);
            // Expert-parallel driver: every layer local, experts remote.
            let remote = if self.ep_clients.is_empty() {
                None
            } else {
                let m = crate::inkling::loader::read_manifest(&self.config.model_dir)
                    .map_err(|e| EngineError::Backend(format!("inkling manifest: {e}")))?;
                let handle = tokio::runtime::Handle::try_current().map_err(|_| {
                    EngineError::Backend("Builder::load outside tokio context".into())
                })?;
                info!(
                    workers = self.ep_clients.len(),
                    "inkling expert-parallel driver: experts dispatched to workers"
                );
                let mut client = crate::inkling::ep::EpClient::new(
                    self.ep_clients.clone(),
                    handle,
                    m.hidden_size,
                    m.num_experts,
                    m.n_shared_experts,
                );
                if let Some(p) = placement {
                    client = client
                        .with_placement(p, &m)
                        .map_err(EngineError::InvalidConfig)?;
                }
                Some(Arc::new(client))
            };
            let runner = crate::inkling::stage::InklingRunner::load_staged(
                &self.config.model_dir,
                max_seq,
                rank,
                total,
                shard.layer_start,
                shard.layer_end,
                self.config.experts_mode.clone(),
                remote,
            )
            .map_err(|e| EngineError::Backend(format!("inkling load: {e}")))?;
            self.load_rank0_tokenizer(rank, "inkling", runner.eos_token_ids())?;
            self.inkling_runner = Some(runner);
            return Ok(Box::pin(stream::iter(vec![LoadProgress::message(
                "loaded inkling stage (Inkling Rust shell)",
            )])));
        }

        // glm5 shell backend: like dsv4, its manifest schema differs from the
        // strict Manifest, so peek the arch first. Rust MLA+DSA shell + int4
        // experts; 1x-width hidden on the same dist wire (no HC copies, no
        // input_ids past rank 0).
        if arch.as_deref() == Some("glm5") {
            let total = self.config.total.max(1);
            let rank = self.config.rank.min(total - 1);
            let max_seq = glm5_max_seq(self.config.max_seq);
            let runner = crate::glm::stage::GlmRunner::load_staged(
                &self.config.model_dir,
                max_seq,
                rank,
                total,
                shard.layer_start,
                shard.layer_end,
                crate::glm::stage::StageOpts::resolve(
                    self.config.f32_head,
                    self.config.bf16_kv,
                    self.config.experts_mode.clone(),
                    self.config.lookahead,
                    self.config.prefix_cache_depth,
                    self.config.ov_cache_entries,
                    self.config.ov_cache_mb,
                ),
            )
            .map_err(|e| EngineError::Backend(format!("glm5 load: {e}")))?;
            self.load_rank0_tokenizer(rank, "glm5", runner.eos_token_ids())?;
            self.glm_runner = Some(runner);
            return Ok(Box::pin(stream::iter(vec![LoadProgress::message(
                "loaded glm5 stage (glm5 Rust shell)",
            )])));
        }

        // Qwen4-MoE (`qwen4_moe`, e.g. Qwen4-35B-A3B): Rust GDN + QSA sparse
        // attention + 4x Hyper-Connections + Stage-0-confined Layer-1 PLE
        // N-gram engram + int4 mmap experts on the staged PipelineEngine.
        if arch.as_deref() == Some("qwen4_moe") {
            let total = self.config.total.max(1);
            let rank = self.config.rank.min(total - 1);
            let runner = crate::qwen4::stage::Qwen4Runner::load_staged(
                &self.config.model_dir,
                self.config.max_seq,
                rank,
                total,
                shard.layer_start,
                shard.layer_end,
                self.config.experts_mode.clone(),
                self.config.prefix_cache_depth,
            )
            .map_err(|e| EngineError::Backend(format!("qwen4_moe load: {e}")))?;
            self.load_rank0_tokenizer(rank, "qwen4_moe", runner.eos_token_ids())?;
            self.qwen4_runner = Some(runner);
            return Ok(Box::pin(stream::iter(vec![LoadProgress::message(
                "loaded Qwen4-MoE stage (qwen4_moe Rust shell)",
            )])));
        }

        // OV-IR shell backend (MiniMax-M2): the whole architecture lives in
        // the traced graphs, so we run a dedicated runner instead of the
        // K2.6 MLA kernel. Single-stage loads the whole model; multi-stage
        // (total > 1) loads a contiguous layer slice per rank and exchanges
        // F32 hidden states over the same engine-agnostic dist wire protocol
        // the K2.6 path uses (rank 0 embeds + drives, the last rank runs the
        // head + sampler).
        let is_ov = Manifest::load(&self.config.model_dir)
            .map(|m| m.is_ov_shell())
            .unwrap_or(false);
        if is_ov {
            let cfg = self.config.clone();
            let total = cfg.total.max(1);
            let rank = cfg.rank.min(total - 1);
            // Explicit per-rank layer range from the ShardSpec (CLI
            // --layer-start/--layer-end). `layer_end == 0` means "unset" →
            // load_staged falls back to the even split.
            let (layer_start, layer_end) = (shard.layer_start, shard.layer_end);
            let opts = resolve_runner_options(&cfg);
            let cap = opts.max_cached_experts;
            let plugin_for_worker = plugin.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            let join: JoinHandle<Result<OvMoeRunner, crate::ov_moe::OvMoeError>> =
                std::thread::spawn(move || {
                    tx.send(LoadProgress::message(
                        "loading MiniMax-M2 (OV-IR sparse-MoE)",
                    ))
                    .ok();
                    OvMoeRunner::load_staged(
                        cfg.model_dir.clone(),
                        &cfg.device,
                        plugin_for_worker,
                        cap,
                        rank,
                        total,
                        layer_start,
                        layer_end,
                        false, // force_split: production splits by device, not forced
                    )
                });
            let ov_runner = match join.join() {
                Ok(Ok(r)) => r,
                Ok(Err(e)) => return Err(EngineError::Backend(format!("ov-moe load: {e}"))),
                Err(_) => return Err(EngineError::Backend("ov-moe load worker panicked".into())),
            };
            // The tokenizer is only needed on rank 0 (the API rank); worker
            // ranks drive themselves from the hidden states on the wire.
            if rank == 0 {
                let tok_path = self.config.model_dir.join("tokenizer.json");
                if tok_path.exists() {
                    self.tokenizer =
                        Some(Tokenizer::from_file(&tok_path).map_err(|e| {
                            EngineError::Backend(format!("load tokenizer.json: {e}"))
                        })?);
                    self.grammar = GrammarSlot::from_tokenizer_file(
                        tok_path,
                        ov_runner.eos_token_ids().to_vec(),
                    );
                } else {
                    warn!(
                        "no tokenizer.json at {} — engine will only accept pre-tokenized inputs",
                        tok_path.display()
                    );
                }
            }
            self.ov_runner = Some(ov_runner);
            let drained: Vec<LoadProgress> = rx.try_iter().collect();
            return Ok(Box::pin(stream::iter(drained)));
        }

        // Build a LayerRange from the ShardSpec + config. For total==1
        // we keep the historical behavior (load everything). For
        // multi-stage we honor layer_start/layer_end. If they're zero
        // (e.g. the CLI hasn't computed them), derive an even split
        // from the manifest's num_layers and our rank/total.
        let total = self.config.total.max(1);
        let rank = self.config.rank.min(total - 1);
        let is_first = shard.is_first_stage || rank == 0;
        let is_last = shard.is_last_stage || rank == total - 1;
        let mut layer_start = shard.layer_start;
        let mut layer_end = shard.layer_end;
        if total > 1 && layer_start == 0 && layer_end == 0 {
            let total_moe = read_manifest_moe_count(&self.config.model_dir)?;
            // Reject splits that would leave a rank with zero MoE layers
            // — that rank is dead weight (still on the wire, still pays
            // every round-trip's latency) and almost certainly a config
            // mistake. K2.6 has 60 MoE layers, so total > 60 is silly.
            if total > total_moe {
                return Err(EngineError::InvalidConfig(format!(
                    "total={total} > num_moe_layers={total_moe}; some rank would hold zero layers"
                )));
            }
            let (s, e) = even_moe_split(total_moe, rank, total);
            layer_start = s;
            layer_end = e;
            info!(
                rank,
                total,
                total_moe_layers = total_moe,
                layer_start,
                layer_end,
                "computed even MoE-layer split"
            );
        } else if total == 1 {
            // Single-stage: load every MoE layer, regardless of what
            // ShardSpec says.
            layer_start = 0;
            layer_end = u32::MAX;
        }
        let range = LayerRange {
            layer_start,
            layer_end,
            is_first,
            is_last,
        };

        let cfg = self.config.clone();
        let plugin_for_worker = plugin.clone();
        let range_for_worker = range.clone();
        let runner_opts = resolve_runner_options(&cfg);
        let (tx, rx) = std::sync::mpsc::channel();
        let join: JoinHandle<Result<Runner, RunnerError>> = std::thread::spawn(move || {
            tx.send(LoadProgress::message("loading sparse-MoE model"))
                .ok();
            Runner::load_with_options(
                cfg.model_dir.clone(),
                &cfg.device,
                plugin_for_worker,
                range_for_worker,
                runner_opts,
            )
        });

        let mut runner = match join.join() {
            Ok(Ok(r)) => r,
            Ok(Err(e)) => {
                return Err(EngineError::Backend(format!("runner load: {e}")));
            }
            Err(_) => {
                return Err(EngineError::Backend("runner load worker panicked".into()));
            }
        };
        // Plumb per-token expert-dispatch overrides into the runner.
        runner.set_top_k_override(self.config.top_k_override);
        runner.set_routing_threshold(self.config.routing_threshold);
        runner.set_ffn_sparsity_threshold(self.config.ffn_sparsity_threshold);
        runner.set_ffn_axpy_down(self.config.ffn_axpy_down);
        if self.config.ffn_axpy_prebuild {
            runner
                .prebuild_axpy_cache()
                .map_err(|e| EngineError::Backend(format!("AXPY prebuild: {e}")))?;
        }

        // Tokenizer is only needed on rank 0 (the API rank).
        if rank == 0 {
            let tok_path = self.config.model_dir.join("tokenizer.json");
            if tok_path.exists() {
                let t = Tokenizer::from_file(&tok_path)
                    .map_err(|e| EngineError::Backend(format!("load tokenizer.json: {e}")))?;
                self.tokenizer = Some(t);
                let eos = runner.manifest.eos_token_ids.clone();
                self.grammar = GrammarSlot::from_tokenizer_file(tok_path, eos);
            } else {
                warn!(
                    "no tokenizer.json at {} — engine will only accept pre-tokenized inputs",
                    tok_path.display()
                );
            }
        }

        self.runner = Some(runner);

        let drained: Vec<LoadProgress> = rx.try_iter().collect();
        Ok(Box::pin(stream::iter(drained)))
    }

    fn build(self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        if let Some(bank) = self.ep_bank {
            let server = self.ep_server.ok_or_else(|| {
                EngineError::Backend("expert worker built without a driver connection".into())
            })?;
            let runtime_handle = tokio::runtime::Handle::try_current()
                .map_err(|_| EngineError::Backend("Builder::build outside tokio context".into()))?;
            info!("built inkling expert worker");
            return Ok(Box::new(crate::inkling::ep::ExpertWorkerEngine::new(
                bank,
                server,
                runtime_handle,
            )));
        }
        if let Some(runner) = self.dsv4_runner {
            let total = self.config.total.max(1);
            let rank = self.config.rank.min(total - 1);
            if rank == 0 && self.tokenizer.is_none() {
                return Err(EngineError::Backend(
                    "tokenizer.json missing (required for the DeepSeek-V4 API rank)".into(),
                ));
            }
            let runtime_handle = tokio::runtime::Handle::try_current()
                .map_err(|_| EngineError::Backend("Builder::build outside tokio context".into()))?;
            info!(rank, total, "built DeepSeek-V4 dsv4 engine");
            let mut engine = Dsv4Engine::new(
                runner,
                self.tokenizer,
                self.transport,
                runtime_handle,
                rank,
                total,
                // dsv4 has no config-threaded prefix cache; `None` keeps its
                // existing env-only behaviour byte-for-byte.
                None,
            );
            engine.set_grammar_slot(self.grammar);
            return Ok(Box::new(engine));
        }
        if let Some(runner) = self.inkling_runner {
            let total = self.config.total.max(1);
            let rank = self.config.rank.min(total - 1);
            if rank == 0 && self.tokenizer.is_none() {
                return Err(EngineError::Backend(
                    "tokenizer.json missing (required for the inkling API rank)".into(),
                ));
            }
            let runtime_handle = tokio::runtime::Handle::try_current()
                .map_err(|_| EngineError::Backend("Builder::build outside tokio context".into()))?;
            info!(rank, total, "built inkling engine");
            let mut engine = PipelineEngine::new(
                runner,
                self.tokenizer,
                self.transport,
                runtime_handle,
                rank,
                total,
                // No per-rank KV-prefix cache on this family yet (follow-up).
                None,
            )
            // Issue #76: the EP driver's worker links — the same Arcs `load`
            // handed `EpClient::new` — so reattach_streams can swap a dead
            // worker's stream in place. Empty when not an EP driver.
            .with_ep_links(self.ep_clients.clone());
            engine.set_grammar_slot(self.grammar);
            // `CASCADIA_STREAMS=N`: decode up to N requests together, on a
            // single stage or across the pipeline. Every rank must set the
            // same N. Off by default.
            let streams = env_count(
                "CASCADIA_STREAMS",
                std::env::var("CASCADIA_STREAMS").ok().as_deref(),
                0,
                usize::MAX,
                0,
            );
            if streams > 0 {
                // Every rank of a pipeline must configure the same slot count:
                // rank 0 picks slot ids, workers open the same ids.
                if engine.enable_streams(streams) == 0 {
                    warn!(
                        requested = streams,
                        "CASCADIA_STREAMS is set but this runner cannot batch streams; using 0"
                    );
                }
            }
            return Ok(Box::new(engine));
        }
        if let Some(runner) = self.glm_runner {
            let total = self.config.total.max(1);
            let rank = self.config.rank.min(total - 1);
            if rank == 0 && self.tokenizer.is_none() {
                return Err(EngineError::Backend(
                    "tokenizer.json missing (required for the glm5 API rank)".into(),
                ));
            }
            let runtime_handle = tokio::runtime::Handle::try_current()
                .map_err(|_| EngineError::Backend("Builder::build outside tokio context".into()))?;
            info!(rank, total, "built glm5 engine");
            let mut engine = PipelineEngine::new(
                runner,
                self.tokenizer,
                self.transport,
                runtime_handle,
                rank,
                total,
                // Same value the per-rank SliceKvCache got, so the rank-0 index
                // and the per-rank caches stay in lockstep.
                self.config.prefix_cache_depth.map(|d| d as usize),
            );
            engine.set_grammar_slot(self.grammar);
            return Ok(Box::new(engine));
        }
        if let Some(runner) = self.qwen4_runner {
            let total = self.config.total.max(1);
            let rank = self.config.rank.min(total - 1);
            if rank == 0 && self.tokenizer.is_none() {
                return Err(EngineError::Backend(
                    "tokenizer.json missing (required for the qwen4_moe API rank)".into(),
                ));
            }
            let runtime_handle = tokio::runtime::Handle::try_current()
                .map_err(|_| EngineError::Backend("Builder::build outside tokio context".into()))?;
            info!(rank, total, "built qwen4_moe engine");
            // The same resolver (and the same `total`) the per-rank slice cache
            // used at load, so the rank-0 index and the slice caches keep the
            // same depth. Always `Some` so PipelineEngine::new does not fall
            // back to `CASCADIA_GLM5_PREFIX_CACHE`.
            let cache_depth = crate::qwen4::stage::resolve_prefix_cache_depth(
                self.config.prefix_cache_depth,
                std::env::var("CASCADIA_QWEN4_PREFIX_CACHE").ok(),
                total,
            );
            let mut engine = PipelineEngine::new(
                runner,
                self.tokenizer,
                self.transport,
                runtime_handle,
                rank,
                total,
                Some(cache_depth),
            );
            engine.set_grammar_slot(self.grammar);
            return Ok(Box::new(engine));
        }
        if let Some(ov) = self.ov_runner {
            let total = self.config.total.max(1);
            let rank = self.config.rank.min(total - 1);
            // Only rank 0 (the API rank) needs a tokenizer; worker ranks
            // drive themselves from the hidden states on the wire.
            if rank == 0 && self.tokenizer.is_none() {
                return Err(EngineError::Backend(
                    "tokenizer.json missing (required for the MiniMax-M2 API rank)".into(),
                ));
            }
            let runtime_handle = tokio::runtime::Handle::try_current()
                .map_err(|_| EngineError::Backend("Builder::build outside tokio context".into()))?;
            if total > 1 {
                info!(
                    rank,
                    total, "built MiniMax-M2 OV-IR engine (pipeline-parallel)"
                );
            } else {
                info!("built MiniMax-M2 OV-IR engine (single-stage)");
            }
            // Issue-34: KV warm-resume prefix cache. Under `kv_coord`, enabled for BOTH single-stage
            // (cross-chain warm-pull + local warm-resume, Phase 2) and multi-stage (per-stage
            // CAPTURE/RESTORE over the transport, Phase 1). Without the feature there is no warm
            // plane, so the cache stays off (allocating it would only waste memory).
            #[cfg(feature = "kv_coord")]
            let ov_kv_cache_size = self.config.kv_prefix_cache_size;
            #[cfg(not(feature = "kv_coord"))]
            let ov_kv_cache_size = {
                if self.config.kv_prefix_cache_size > 0 {
                    warn!(
                        requested = self.config.kv_prefix_cache_size,
                        total, "kv-prefix-cache disabled: warm-resume needs the kv_coord feature"
                    );
                }
                0u32
            };
            let ov_kv_cache =
                crate::ov_kv_cache::OvMoeKvPrefixCache::new(ov_kv_cache_size as usize);
            if ov_kv_cache.enabled() {
                info!(
                    capacity = ov_kv_cache_size,
                    rank, total, "OvMoe kv-prefix-cache enabled (warm-resume)"
                );
            }
            let mut engine = OvMoeEngine::new(
                ov,
                self.tokenizer,
                self.transport,
                runtime_handle,
                rank,
                total,
                ov_kv_cache,
                self.config.context_window,
            );
            engine.grammar = self.grammar;
            return Ok(Box::new(engine));
        }
        let runner = self.runner.ok_or(EngineError::NotLoaded)?;
        let total = self.config.total.max(1);
        let rank = self.config.rank.min(total - 1);
        let runtime_handle = tokio::runtime::Handle::try_current()
            .map_err(|_| EngineError::Backend("Builder::build outside tokio context".into()))?;
        if rank == 0 && self.tokenizer.is_none() {
            return Err(EngineError::Backend("tokenizer.json missing".into()));
        }
        // Spec-decode is honored on both single-stage and pipeline-
        // parallel paths now that FrameKind::ForwardBatch lets rank 0
        // verify K positions per wire round-trip. The single-stage path
        // uses `Runner::generate_speculative` directly; the
        // pipeline-parallel path uses `drive_generation_first_spec`
        // (added in PR #11), which batches the verify forwards over
        // ForwardBatch frames. Worker ranks transparently service either
        // path — they handle ForwardBatch frames as they arrive.
        let spec_decode_k = self.config.spec_decode_k;
        // KV-prefix cache is single-stage only on this PR. Warn (don't
        // error) on multi-stage configs so the same CLI flag works in
        // both topologies — the multi-stage path silently ignores it.
        let kv_cache_size = if total > 1 {
            // Issue-34 Task 1.3: multi-stage capture is wired under `kv_coord` (per-stage CAPTURE@E
            // over the pipeline transport, §8). Without the feature there is no warm-pull plane, so
            // the per-stage cache stays off (allocating it would only waste memory).
            #[cfg(feature = "kv_coord")]
            let v = self.config.kv_prefix_cache_size;
            #[cfg(not(feature = "kv_coord"))]
            let v = {
                if self.config.kv_prefix_cache_size > 0 {
                    warn!(
                        requested = self.config.kv_prefix_cache_size,
                        total,
                        "kv-prefix-cache disabled: multi-stage capture needs the kv_coord feature"
                    );
                }
                0
            };
            v
        } else {
            self.config.kv_prefix_cache_size
        };
        let kv_prefix_cache = KvPrefixCache::new(kv_cache_size as usize);
        if kv_prefix_cache.enabled() {
            // Estimate footprint from the loaded runner's per-rank
            // KV layer count + manifest head dims. Assume a 512-token
            // representative prompt; the actual cost scales linearly.
            // At K2.6 single-stage (61 KV layers, 64 heads, 320 dim,
            // bf16) one 512-token snapshot is ~1.25 GiB, so even a
            // cap of 4 puts ~5 GiB on the resident set. Print a hard
            // warning above 16 entries; INFO otherwise.
            const REPRESENTATIVE_PROMPT_TOKENS: usize = 512;
            const HEAVY_ENTRY_THRESHOLD: usize = 16;
            let bytes_per_token = runner.estimated_snapshot_bytes_per_token();
            let est_per_snapshot = bytes_per_token * REPRESENTATIVE_PROMPT_TOKENS;
            let est_total = est_per_snapshot.saturating_mul(kv_prefix_cache.capacity());
            info!(
                capacity = kv_prefix_cache.capacity(),
                est_bytes_per_snapshot_512tok = est_per_snapshot,
                est_total_bytes_512tok = est_total,
                "kv-prefix-cache enabled (single-stage)"
            );
            if kv_prefix_cache.capacity() > HEAVY_ENTRY_THRESHOLD {
                warn!(
                    capacity = kv_prefix_cache.capacity(),
                    est_total_gib_512tok = est_total as f64 / (1024.0 * 1024.0 * 1024.0),
                    "kv-prefix-cache size is large; at K2.6 single-stage dims one snapshot is ~{:.0} MiB so resident-set growth is unbounded by capacity * snapshot bytes. Consider a smaller cap.",
                    est_per_snapshot as f64 / (1024.0 * 1024.0),
                );
            }
            // Spec-decode and the cache are orthogonal optimisations
            // today: the spec-decode generate path doesn't consult or
            // populate the cache (see `step_single_stage`). For greedy
            // requests with spec-decode on, the cache is silently
            // bypassed; for temp > 0 requests spec-decode falls back to
            // plain generate which does use the cache. Surface the
            // partial-coverage caveat at startup so the user isn't
            // surprised by missing hits in greedy mode.
            if let Some(k) = spec_decode_k {
                warn!(
                    spec_decode_k = k,
                    "kv-prefix-cache is bypassed on the spec-decode (greedy) generate path; only temperature>0 requests will populate / hit the cache while --spec-decode-k is active"
                );
            }
        }
        let mut engine = SparseMoEEngine::new(
            runner,
            self.tokenizer,
            self.transport,
            runtime_handle,
            rank,
            total,
            spec_decode_k,
            self.config.context_window,
            kv_prefix_cache,
        );
        engine.grammar = self.grammar;
        Ok(Box::new(engine))
    }
}

/// The message carried by a caught forward panic.
fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "forward panicked".to_string())
}

/// Build a SamplingConfig for one task from the request's `temperature` +
/// `SamplingParams` (top_p / top_k / seed / frequency & presence penalty).
/// `repetition_penalty` / `repetition_window` are K2.6-tuned defaults not
/// exposed on the OpenAI surface. Lifted out so the single-stage and
/// multi-stage entry paths can't drift.
/// Infer the OpenAI `finish_reason` for a completed decode: hitting the token
/// cap is `length`; stopping short of it (EOS / stop sequence) is `stop`. The
/// runner returns the generated ids excluding EOS, so `n >= max_new` means the
/// cap was the limiter. An EOS landing exactly at the cap reports `length`.
/// A completed structured-output grammar is a natural stop, also when its
/// last token is the last one the cap allowed.
fn finish_reason_for(n_tokens: usize, max_new: usize, grammar_finished: bool) -> FinishReason {
    if n_tokens >= max_new && !grammar_finished {
        FinishReason::Length
    } else {
        FinishReason::Stop
    }
}

/// The answer limit for a path that makes the whole answer in one step:
/// `max_new`, cut to what `prompt` tokens leave of the server's known context
/// window. The API cannot cut such an answer. Unchanged with no known window,
/// or when the prompt alone reaches it (that window is not the real limit).
fn one_shot_max_new(max_new: usize, prompt: usize, window: Option<u32>) -> usize {
    match window.map(|w| w as usize) {
        Some(window) if prompt < window => max_new.min(window - prompt),
        _ => max_new,
    }
}

/// A resumed json task on a path with no forced-prefix support: decline it
/// with the sentinel (the caller re-routes) instead of generating a fresh
/// JSON document that would be spliced after the client's partial one.
/// Plain resumed tasks keep their existing behaviour on these paths.
fn decline_resumed_grammar_task(id: &TaskId) -> (TaskId, Chunk) {
    (
        id.clone(),
        Chunk::error(
            id.clone(),
            "resume_unsupported: structured output on this engine has no forced-prefix path"
                .to_string(),
        ),
    )
}

/// Last stage, a row that arrived with mask columns: the token sampled under
/// the row's mask, or `None` when the row's mask is unusable (no mask words,
/// a frame this stage can't serve) or allows nothing in the logits row. The
/// caller answers `None` with an acknowledged `-1`.
fn sample_wire_masked(
    logits: &[f32],
    history: &[i64],
    cfg: &crate::sampling::SamplingConfig,
    rng: &mut u64,
    cols: &MaskCols,
    row: usize,
) -> Option<i64> {
    let Some(words) = cols.words(row) else {
        warn!(
            row,
            width = cols.width(),
            "masked row carries no usable mask"
        );
        return None;
    };
    match crate::sampling::sample_with_words(logits, history, cfg, rng, words) {
        Ok(t) => Some(t),
        Err(e) => {
            warn!(row, error = %e, "masked row allows no token");
            None
        }
    }
}

/// The token a last stage answers for a masked row it could not sample: the
/// mask-miss token for a repeat marker with no mask to repeat, else `-1`.
fn miss_or_nack(cols: Option<&MaskCols>) -> i64 {
    if cols.is_some_and(MaskCols::is_repeat) {
        i64::from(cascadia_grammar::MASK_MISS_TOKEN)
    } else {
        -1
    }
}

/// Rank 0: the mask columns of a `rows`-row frame whose last row picks the
/// next token of `gm`'s task, and that row's tag. A dead end is the task's
/// error.
fn stage_mask_cols(
    masks: &mut StageMasks,
    slot: &GrammarSlot,
    gm: &mut GrammarMask,
    rows: usize,
) -> Result<(MaskCols, u32), String> {
    if slot.mask_width().is_none() {
        return Err("structured output: no grammar factory on this stage".to_string());
    }
    masks.last_row(gm, rows).map_err(|e| e.to_string())
}

/// Rank 0, a masked single-row step: send the masked `Forward` and wait for
/// its acknowledged reply. The sampled token, or the task's error (the
/// latch is set on a reply without the acknowledgement, and on a failed
/// link or no reply in time only without `evidence` that every stage
/// masks).
#[allow(clippy::too_many_arguments)]
async fn masked_forward_exchange(
    down: &TokioMutex<ActivationClient>,
    masks: &StageMasks,
    past_seq_len: u32,
    cfg: &crate::sampling::SamplingConfig,
    hidden: &[f32],
    shape: [u32; 3],
    cols: &MaskCols,
    tag: u32,
    deadline: std::time::Duration,
    link: &crate::dist::MaskSendLink,
    evidence: bool,
) -> Result<i64, String> {
    crate::dist::send_forward_step(
        down,
        FrameKind::Forward,
        past_seq_len,
        cfg,
        hidden,
        shape,
        true,
        Some(cols),
        Some(link),
    )
    .await
    .map_err(|e| format!("send_forward: {e}"))?;
    let reply = crate::dist::recv_token_reply_masked(down, deadline, tag, &masks.latch).await;
    // Any failed step: the stage below may not hold this mask.
    masks.outcome(reply, evidence).inspect_err(|_| link.clear())
}

/// A json task's error when the downstream link failed at its admission:
/// a dead or out-of-step link, which says nothing about the stages' builds.
const PROBE_LINK_FAILED: &str =
    "structured output: the downstream pipeline link failed before the request started; retry it";

/// Rank 0, a json task just taken off the queue, the link idle: its
/// refusal while the latch holds, after the late probe answer already on
/// the link is read (see [`refuse_while_latched`]). `down` is the
/// downstream link (`None` on a single stage).
pub(crate) fn refuse_dequeued_json(
    handle: &tokio::runtime::Handle,
    down: Option<&Arc<TokioMutex<ActivationClient>>>,
    masks: &mut StageMasks,
    owed: &crate::dist::OwedLateReply,
) -> Result<(), String> {
    match down {
        Some(down) => cascadia_runner::run_async(handle, refuse_while_latched(down, masks, owed)),
        None => masks.refusal().map_or(Ok(()), Err),
    }
}

/// Rank 0, a json task on a multi-stage link, the link idle: read a slow
/// stage's late probe answer already on the link (an acknowledged one
/// clears the latch), then refuse while the latch holds. `Err` is the
/// task's error.
async fn refuse_while_latched(
    down: &TokioMutex<ActivationClient>,
    masks: &mut StageMasks,
    owed: &crate::dist::OwedLateReply,
) -> Result<(), String> {
    if owed.is_owed() {
        let alive = crate::dist::drain_idle_link(&mut *down.lock().await, owed).await;
        if !alive {
            // The late answer owed on the dead link never comes: the next
            // request re-dials it before its probe.
            owed.settle();
            masks.latch.forget_link();
            return Err(PROBE_LINK_FAILED.to_string());
        }
        if owed.take_acked() && masks.latch.is_set() {
            info!("a late acknowledged answer to the mask-support probe arrived; json requests accepted again");
            masks.latch.clear();
        }
    }
    masks.refusal().map_or(Ok(()), Err)
}

/// Rank 0, a json task just taken off the queue, the link idle: the late
/// probe answer already on the link is read first (see
/// [`refuse_dequeued_json`]); then, while the latch still refuses, a
/// best-effort grammar is dropped, with its compiled form, and the task runs
/// unmasked (see [`drop_on_latched_link`]), where a strict one gets the
/// refusal. `compiled` must be `Some`.
pub(crate) fn check_dequeued_json(
    handle: &tokio::runtime::Handle,
    down: Option<&Arc<TokioMutex<ActivationClient>>>,
    masks: &mut StageMasks,
    owed: &crate::dist::OwedLateReply,
    task: &mut GenerationTask,
    compiled: &mut Option<CompiledGrammar>,
) -> Result<(), String> {
    match refuse_dequeued_json(handle, down, masks, owed) {
        Err(_) if drop_on_latched_link(task, compiled, masks) => Ok(()),
        checked => checked,
    }
}

/// Rank 0, a json task's admission on a multi-stage link: read a slow
/// stage's late probe answer already on the idle link (it clears the
/// latch), refuse while the latch holds, and probe a link without
/// `evidence` that every stage masks (see
/// [`crate::dist::probe_mask_support`]), waiting `probe_timeout`. An
/// unanswered probe latches for a minute and leaves a late answer owed.
/// `Err` is the task's error. The link must be idle.
pub(crate) async fn admit_json_task(
    down: &TokioMutex<ActivationClient>,
    hidden: usize,
    probe_timeout: Duration,
    masks: &mut StageMasks,
    evidence: &mut bool,
    owed: &crate::dist::OwedLateReply,
) -> Result<(), String> {
    refuse_while_latched(down, masks, owed).await?;
    if *evidence {
        return Ok(());
    }
    let tag = masks.next_tag();
    let t0 = Instant::now();
    let probed =
        crate::dist::probe_mask_support(down, hidden, probe_timeout, tag, &masks.latch).await;
    info!(
        ok = probed.is_ok(),
        took_ms = t0.elapsed().as_millis() as u64,
        "mask-support probe answered"
    );
    match probed {
        Ok(()) => {
            *evidence = true;
            Ok(())
        }
        Err(crate::dist::ProbeFailure::Link(reason)) => {
            warn!(%reason, "the downstream link failed the mask-support probe");
            Err(format!("{PROBE_LINK_FAILED} ({reason})"))
        }
        Err(crate::dist::ProbeFailure::Unanswered(reason)) => {
            masks.latch.set_probe();
            // A slow but new stage may still answer: read that answer as a
            // late reply, not as a dead link.
            owed.owe_until(Instant::now() + cascadia_grammar::MASK_PROBE_REPROBE_AFTER);
            warn!(%reason, "mask-support probe not acknowledged; json requests refused for a while");
            Err(unconfirmed_step(&reason))
        }
        Err(crate::dist::ProbeFailure::ClosedAtProbe(reason)) => {
            // An older stage dropped its links on the probe: latched like an
            // unanswered probe, with no late answer owed (the link is gone).
            // The next request re-dials the closed link before it sends.
            masks.latch.set_probe_closed();
            owed.settle();
            warn!(%reason, "mask-support probe answered by a closed link; json requests refused for a while");
            Err(unconfirmed_step(&reason))
        }
    }
}

/// Last stage, a masked sampling row: the token to answer with (`-1` when
/// the row can't be served, see [`sample_wire_masked`]) and the row's tag.
/// A sampled token joins `history` when `push` (a kept token).
fn masked_tail_reply(
    logits: &[f32],
    history: &mut Vec<i64>,
    cfg: &crate::sampling::SamplingConfig,
    rng: &mut u64,
    cols: &MaskCols,
    row: usize,
    push: bool,
) -> (i64, u32) {
    let token = sample_wire_masked(logits, history, cfg, rng, cols, row);
    if let (Some(t), true) = (token, push) {
        history.push(t);
    }
    (token.unwrap_or(-1), cols.tag(row))
}

/// A middle stage's budget for a masked single-row `Forward`, shorter than
/// rank 0's (see [`crate::dist::mid_mask_budget`]). Rank 0 waits on the
/// prefill budget for the first sampled step after a reset (the prompt's
/// last token, behind the streamed prefill) and on the decode budget after
/// that, so `sampled` (cleared on Reset) tracks which this is; a sampling
/// frame sets it.
fn mid_forward_budget(sampled: &mut bool, sample: bool, rank: u32, total: u32) -> Duration {
    let head = if *sampled {
        decode_reply_deadline()
    } else {
        prefill_reply_deadline()
    };
    if sample {
        *sampled = true;
    }
    crate::dist::mid_mask_budget(head, rank, total)
}

/// Whether a single-stage task runs n-gram speculative decoding: configured,
/// greedy, and not a structured-output task (those decode plainly, masked).
fn use_spec_decode(spec_decode_k: Option<u32>, temperature: f32, has_grammar: bool) -> bool {
    spec_decode_k.is_some() && temperature <= 0.0 && !has_grammar
}

/// Incremental UTF-8-safe streaming delta. `full` is the whole output decoded so
/// far (`decode(generated)`), `emitted` the byte length already streamed; return
/// the new bytes to stream and advance `emitted`. A trailing U+FFFD means a
/// multi-byte char is split across tokens (the tokenizer decoded a partial code
/// unit) — return nothing and hold `emitted` until the next token completes the
/// char, so no delta ever carries a lone replacement byte. Mirrors the OV
/// pipeline engines (qwen36) and assumes `decode` is prefix-stable across a
/// growing token list (true for these BPE tokenizers).
fn utf8_safe_delta(full: &str, emitted: &mut usize) -> String {
    if full.ends_with('\u{FFFD}') {
        return String::new();
    }
    let d = full.get(*emitted..).unwrap_or("").to_string();
    *emitted = full.len();
    d
}

/// Decode a generated prefix, optionally preserving non-EOS structural special
/// tokens (`<think>`, `</think>`, `<tool_call>`, `</tool_call>` — marked
/// `special: true` in Qwen4's tokenizer) while stripping stop tokens in `eos`.
fn decode_generated_prefix(
    tok: &Tokenizer,
    ids: &[u32],
    eos: &[u32],
    preserve_special_delimiters: bool,
) -> Result<String, tokenizers::Error> {
    if !preserve_special_delimiters {
        return tok.decode(ids, true);
    }
    if ids.iter().any(|id| eos.contains(id)) {
        let filtered: Vec<u32> = ids.iter().copied().filter(|id| !eos.contains(id)).collect();
        tok.decode(&filtered, false)
    } else {
        tok.decode(ids, false)
    }
}

/// Option B resume budget: total (prefix + new) must equal `max_tokens`.
/// The single-stage whole-turn helper starts `generated` EMPTY, so this
/// subtracts K from its budget; the streamed begin paths ALSO use this value,
/// seeding `generated` with the K resume ids and counting
/// `generated.len() - resume_seed_len` against it — opposite levers, same
/// total-length result. Saturating, no `.max(1)`: an exhausted budget
/// (K >= max_tokens) must yield exactly zero new tokens.
fn resume_max_new(max_tokens: u32, resume_token_ids: Option<&[i32]>) -> usize {
    let already = resume_token_ids.map_or(0, |v| v.len());
    (max_tokens as usize).saturating_sub(already)
}

/// Option B resume seed for a streaming path. Normalizes/validates the wire
/// prefix, appends it to the prompt ids (concat, not replace), and returns the
/// accumulator seed. `Ok(None)` = not resuming (including wire-legal
/// `Some([])`). `emitted` is the BYTE LENGTH of the decoded prefix — the value
/// `utf8_safe_delta` needs so the first streamed delta starts exactly after
/// the prefix text.
#[doc(hidden)]
pub struct ResumeSeed {
    pub generated_u32: Vec<u32>,
    pub emitted: usize,
    pub seed_len: usize,
    /// Decoded prefix text, kept for the streamed paths' one-shot seam
    /// divergence check (the growing decode may render the seam region
    /// differently than the prefix-only decode that seeded `emitted`).
    pub seed_text: String,
}

/// Exclusive id bound for `validate_resume_ids`: max assigned id + 1 — NOT
/// `get_vocab_size(true)`, which returns the ENTRY COUNT and under-counts the
/// bound on a sparse vocab (added tokens with gapped ids), wrongly rejecting
/// legitimate resume ids. Falls back to the count for an empty vocab map.
fn resume_vocab_bound(tok: &tokenizers::Tokenizer) -> u32 {
    tok.get_vocab(true)
        .values()
        .max()
        .map(|&m| m.saturating_add(1))
        .unwrap_or(0)
        .max(tok.get_vocab_size(true) as u32)
}

#[doc(hidden)]
pub fn prepare_resume(
    task: &GenerationTask,
    tokenizer: &tokenizers::Tokenizer,
    prompt_ids_i64: &mut Vec<i64>,
) -> Result<Option<ResumeSeed>, String> {
    let Some(r) = task.resume_ids() else {
        return Ok(None);
    };
    let vocab = resume_vocab_bound(tokenizer);
    cascadia_types::validate_resume_ids(r, Some(vocab))
        .map_err(|e| format!("invalid resume prefix: {e}"))?;
    cascadia_types::append_resume_ids(prompt_ids_i64, Some(r));
    let generated_u32: Vec<u32> = r.iter().map(|&i| i as u32).collect();
    let prefix_text = tokenizer
        .decode(&generated_u32, true)
        .map_err(|e| format!("resume seed decode failed: {e}"))?;
    Ok(Some(ResumeSeed {
        emitted: prefix_text.len(),
        seed_len: generated_u32.len(),
        generated_u32,
        seed_text: prefix_text,
    }))
}

fn sampling_from_task(task: &GenerationTask) -> crate::sampling::SamplingConfig {
    let s = &task.sampling;
    crate::sampling::SamplingConfig {
        temperature: task.temperature.max(0.0),
        top_p: if s.top_p > 0.0 { s.top_p.min(1.0) } else { 1.0 },
        top_k: s.top_k,
        frequency_penalty: s.frequency_penalty,
        presence_penalty: s.presence_penalty,
        repetition_penalty: 1.05,
        repetition_window: 64,
        seed: s.seed,
    }
}

fn read_manifest_moe_count(model_dir: &std::path::Path) -> EngineResult<u32> {
    let m = crate::manifest::Manifest::load(model_dir)
        .map_err(|e| EngineError::Backend(format!("read manifest: {e}")))?;
    Ok(m.moe_layer_ids().len() as u32)
}

/// Even split of the MoE layer indices across `total` ranks.
/// Returns `(layer_start_inclusive, layer_end_exclusive)` in *manifest*
/// coordinates — i.e. MoE layer ids are 1..=num_moe (dense layer 0
/// excluded). The first rank's range starts at 1; the last rank's
/// range ends at `num_moe + 1` so its `layer_end` exclusive covers the
/// final MoE layer.
fn even_moe_split(total_moe: u32, rank: u32, total: u32) -> (u32, u32) {
    if total <= 1 {
        return (0, u32::MAX);
    }
    let per = total_moe / total;
    let rem = total_moe % total;
    // The first `rem` ranks get one extra layer.
    let extras_before = rank.min(rem);
    let base_count = per;
    let my_extra = if rank < rem { 1 } else { 0 };
    let my_start_idx = rank * base_count + extras_before;
    let my_count = base_count + my_extra;
    // MoE layer ids are 1-based per the manifest (layer 0 is dense).
    let start = my_start_idx + 1;
    let end = start + my_count;
    (start, end)
}

/// Whether a failed upstream receive on a pipeline worker means the link is
/// gone for good. The server reports `NotConnected` both before the previous
/// rank has dialed in (keep waiting) and after a once-live socket was dropped
/// (fatal: the worker drops its links and re-accepts, see `relink_worker`).
/// A frame-start timeout consumed nothing
/// and is retried; every other error comes off a live socket the transport
/// has already dropped, or leaves it unusable.
pub(crate) fn worker_recv_failure_is_fatal(
    err: &cascadia_transport::TransportError,
    upstream_seen: bool,
) -> bool {
    match err {
        cascadia_transport::TransportError::NotConnected => upstream_seen,
        cascadia_transport::TransportError::FrameStartTimeout(_) => false,
        _ => true,
    }
}

/// What a worker does with one upstream `recv_kind_server` result.
#[derive(Debug)]
enum WorkerRecv {
    Frame(FrameKind),
    /// Clean upstream close.
    Closed,
    /// Fatal per [`worker_recv_failure_is_fatal`]: latch `peer_disconnected`.
    LinkLost(cascadia_transport::TransportError),
    /// Transient: back off and receive again.
    Retry(cascadia_transport::TransportError),
}

/// Classify a worker's upstream receive, marking `upstream_seen` on the first
/// frame. Pure, so the workers that cannot be built in a unit test share it.
fn classify_worker_recv(
    res: cascadia_transport::TransportResult<Option<FrameKind>>,
    upstream_seen: &mut bool,
) -> WorkerRecv {
    match res {
        Ok(Some(k)) => {
            *upstream_seen = true;
            WorkerRecv::Frame(k)
        }
        Ok(None) => WorkerRecv::Closed,
        Err(e) if worker_recv_failure_is_fatal(&e, *upstream_seen) => WorkerRecv::LinkLost(e),
        Err(e) => WorkerRecv::Retry(e),
    }
}

/// Whether rank 0's stream path should surface its latched downstream
/// disconnect as a connection-fatal `Err` this call: yes exactly once, on the
/// first step after the link drops. After that the one-shot is spent so a
/// re-poll (the relay loop has already exited on the first one) doesn't flood.
/// Workers never use it: over TCP/UDS they re-link in place, and over injected
/// links (#76) they report every step instead (see `worker_step`). Pure, for
/// testing.
fn worker_should_report_disconnect(peer_disconnected: bool, already_reported: bool) -> bool {
    peer_disconnected && !already_reported
}

/// A worker waits this long per step for the previous rank to re-dial, then
/// releases the engine lock.
const REACCEPT_WAIT: Duration = Duration::from_millis(500);

/// Re-link a worker whose disconnect is latched, in place: drop both peers so
/// the next rank sees EOF and re-links too and no stale reply reaches the new
/// session, keep the listener, and wait up to `wait` for the previous rank to
/// dial in; then re-dial the downstream. `Ok(true)` once both links are up.
/// Idempotent while nobody dials in.
async fn relink_worker(
    up: &TokioMutex<ActivationServer>,
    down: Option<&TokioMutex<ActivationClient>>,
    wait: Duration,
) -> cascadia_transport::TransportResult<bool> {
    let mut srv = up.lock().await;
    // Never a silent close: the rank above may be waiting on a probe.
    crate::dist::drop_upstream_link_down(&mut srv).await;
    if let Some(d) = down {
        d.lock().await.close().await;
    }
    match tokio::time::timeout(wait, srv.accept()).await {
        Err(_) => return Ok(false),
        Ok(r) => r?,
    }
    if let Some(d) = down {
        let mut cli = d.lock().await;
        let dialed = match tokio::time::timeout(REDIAL_BUDGET, cli.try_connect()).await {
            Ok(r) => r,
            Err(_) => Err(cascadia_transport::TransportError::ConnectTimeout(
                REDIAL_BUDGET,
            )),
        };
        if let Err(e) = dialed {
            // Half a chain serves nothing: drop the new upstream so it re-dials
            // later, telling it the link below is down (it may be probing).
            crate::dist::drop_upstream_link_down(&mut srv).await;
            refuse_queued_upstreams(&mut srv).await;
            return Err(e);
        }
    }
    Ok(true)
}

/// How long [`refuse_queued_upstreams`] waits for each connection already
/// queued on the listener.
const QUEUED_ACCEPT_WAIT: Duration = Duration::from_millis(50);

/// At most this many queued connections are refused per re-link step.
const MAX_QUEUED_REFUSALS: usize = 32;

/// A worker whose re-dial below failed: tell every connection already queued
/// on its listener that the link below is down, and drop it. One re-link
/// step accepts one connection, and each step spends the whole re-dial
/// budget, so rank 0's re-dial queued behind others (a port prober's, a
/// stale one) would wait several steps; a mask-support probe it sent
/// meanwhile would then read silence, which says "upgrade every stage",
/// instead of the failed link it is.
async fn refuse_queued_upstreams(srv: &mut ActivationServer) {
    for _ in 0..MAX_QUEUED_REFUSALS {
        match tokio::time::timeout(QUEUED_ACCEPT_WAIT, srv.accept()).await {
            Ok(Ok(())) => crate::dist::drop_upstream_link_down(srv).await,
            _ => return,
        }
    }
}

/// Whether a frame that failed on a worker leaves the previous rank waiting for a
/// reply that will never come (or, for a stream frame, leaves the slots out of
/// step with rank 0), so the worker must drop its links rather than retry.
fn frame_failure_drops_links(kind: FrameKind) -> bool {
    matches!(
        kind,
        FrameKind::Forward
            | FrameKind::ForwardNoSample
            | FrameKind::ForwardBatch
            | FrameKind::ForwardBatchPrefill
            | FrameKind::ForwardBatchPrefillNoSample
            | FrameKind::Capture
            | FrameKind::CaptureV2
            | FrameKind::Restore
            | FrameKind::RestoreCarry
            | FrameKind::StreamOpen
            | FrameKind::StreamFeed
            | FrameKind::StreamDecode
            | FrameKind::StreamClose
    )
}

/// Whether the transport has dropped either of a worker's peers.
async fn worker_links_lost(
    up: &TokioMutex<ActivationServer>,
    down: Option<&TokioMutex<ActivationClient>>,
) -> bool {
    if !up.lock().await.is_connected() {
        return true;
    }
    match down {
        Some(d) => !d.lock().await.is_connected(),
        None => false,
    }
}

/// After a worker frame failed: latch a re-link (see [`relink_worker`]) when a
/// peer is already gone or the frame cannot be retried, so the previous rank
/// reads EOF now instead of waiting out its reply deadline. Mirrors the
/// ov-dist-spec worker rule (`frame_error_drops_links`). `true` when it latched.
fn latch_failed_frame(
    transport: &StageTransport,
    handle: &tokio::runtime::Handle,
    kind: Option<FrameKind>,
) -> bool {
    if kind.is_some_and(frame_failure_drops_links) {
        return true;
    }
    let Some(up) = transport.upstream.clone() else {
        return true;
    };
    let down = transport.downstream.clone();
    cascadia_runner::run_async(handle, worker_links_lost(&up, down.as_deref()))
}

/// One step of a latched worker: try [`relink_worker`]. `true` once re-linked
/// (clear the latch and serve); `false` means return empty this step.
fn relink_worker_step(
    transport: &StageTransport,
    handle: &tokio::runtime::Handle,
    rank: u32,
    below: &crate::dist::MaskLatch,
) -> bool {
    // The connection below is closed and re-dialed: the stages behind the
    // new one have acknowledged nothing yet.
    below.forget_below();
    let Some(up) = transport.upstream.clone() else {
        // Closed by the engine's own teardown.
        std::thread::sleep(WORKER_BACKOFF);
        return false;
    };
    let down = transport.downstream.clone();
    match cascadia_runner::run_async(handle, relink_worker(&up, down.as_deref(), REACCEPT_WAIT)) {
        Ok(true) => {
            info!(rank, "worker re-linked to its neighbours; resuming");
            true
        }
        Ok(false) => false,
        Err(e) => {
            warn!(rank, error = %e, "worker re-link failed; retrying");
            std::thread::sleep(WORKER_BACKOFF);
            false
        }
    }
}

/// A worker rank's `step()` result over an injected upstream (#76), once its
/// frame (if any) is served. Nothing re-links an injected link in place (the
/// embedder owns it and re-attaches a fresh one), so while the upstream link is
/// latched dead every step returns the same connection-fatal `Err`, at once and
/// without serving or sleeping. The relay loop (`run_relay_loop`, a worker's
/// only driver) parks on it until a re-attach; a wake with the link still dead
/// (a rejected re-attach) gets the error again and parks again, instead of
/// backing off under the engine lock and returning `Ok(empty)` forever. TCP/UDS
/// workers never come here: they re-link in place (`relink_worker`). Pure, for
/// testing.
fn worker_step(
    peer_disconnected: bool,
    produced: Vec<(TaskId, Chunk)>,
) -> EngineResult<Vec<(TaskId, Chunk)>> {
    if peer_disconnected {
        Err(EngineError::NotConnected)
    } else {
        Ok(produced)
    }
}

/// Rank 0, before a task's RESET: re-dial a downstream that was dropped, or
/// that reads EOF or data while idle (the next rank re-linked or restarted;
/// it never sends unsolicited bytes). `Ok(true)` when it dialed.
async fn relink_idle_downstream(
    down: &TokioMutex<ActivationClient>,
) -> cascadia_transport::TransportResult<bool> {
    let mut cli = down.lock().await;
    // An injected link (#76) cannot be peeked and is never dialed: the embedder
    // watches it and re-attaches a fresh one, so only a dropped one fails here.
    if cli.is_injected() {
        return if cli.is_connected() {
            Ok(false)
        } else {
            Err(cascadia_transport::TransportError::NotConnected)
        };
    }
    // Timing out means nothing to read: idle and alive.
    let dead = !cli.is_connected()
        || tokio::time::timeout(Duration::from_millis(1), cli.wait_readable())
            .await
            .is_ok();
    if !dead {
        return Ok(false);
    }
    cli.close().await;
    match tokio::time::timeout(REDIAL_BUDGET, cli.try_connect()).await {
        Ok(r) => r.map(|()| true),
        Err(_) => Err(cascadia_transport::TransportError::ConnectTimeout(
            REDIAL_BUDGET,
        )),
    }
}

/// Per-token reply budget: no widening. Mirrors `reply_deadline`'s body
/// (split out, same as `prefill_reply_budget` below, purely so a test can pin
/// "prefill exceeds per-token" against the real function instead of a
/// disconnected literal). Pure, for testing.
/// Hard ceiling on the decode-phase token-reply wait, independent of the
/// operator-tunable `recv_timeout` — mirror of ov-runtime's issue-#40
/// `TOKEN_RECV_DEADLINE_CEILING`. The rig certs legitimately export
/// `CASCADIA_ACTIVATION_TIMEOUT_SECS=600` for slow cold prefills; uncapped,
/// that became THIS budget, and a 600 s bound never beats the gateway's 180 s
/// inter-token deadline — the tail-kill stall surfaced as a gateway Stall
/// with nothing for the resume splicer to rescue (rig 2026-08-28, sparse-moe
/// resume cert at 021a14c2: the bound was armed but had not elapsed). A token
/// REPLY of an active generation has a tight real deadline regardless of how
/// slow prefill is allowed to be.
const TOKEN_RECV_DEADLINE_CEILING: std::time::Duration = std::time::Duration::from_secs(120);

fn per_token_reply_budget(recv_timeout: std::time::Duration) -> std::time::Duration {
    recv_timeout.min(TOKEN_RECV_DEADLINE_CEILING)
}

/// Safety margin the clamped prefill budget must stay under the frame-idle
/// ceiling by. `recv_token_reply`'s outer `tokio::time::timeout` and the
/// transport layer's OWN idle-ceiling timeout (inside
/// `recv_exact_frame_start`, guarding `recv_kind_client`) race the same
/// silent-peer wait — whichever fires first decides the outcome. If our
/// budget reaches or exceeds the ceiling, the transport-layer timeout can win
/// that race: it surfaces `TransportError::FrameIdleCeiling`, which
/// `ActivationClient::drop_connection_if_recv_fatal` treats as
/// connection-fatal and permanently drops the client socket (only
/// `Builder::connect` redials it) — the exact defect D failure mode, just
/// reached via a wide-open `PREFILL_REPLY_TIMEOUT_FACTOR` instead of an
/// unbounded recv. 30s is generous next to scheduling jitter and small next
/// to the ~900s default ceiling.
const PREFILL_BUDGET_CEILING_MARGIN: std::time::Duration = std::time::Duration::from_secs(30);

/// Widened deadline for a BATCHED prefill window's owed Token reply — see
/// `PipelineEngine::reply_deadline_prefill`. Split out as a free function
/// (rather than inline in the generic `impl<R: StagedRunner>` block) so the
/// arithmetic is unit testable without standing up a `StagedRunner`.
///
/// Clamped to stay `PREFILL_BUDGET_CEILING_MARGIN` under `frame_idle_ceiling`
/// when one is configured (`None` = disabled, nothing to stay under) — an
/// operator raising `CASCADIA_ACTIVATION_TIMEOUT_SECS` (a natural response to
/// prefills timing out on a slow fleet) widens `recv_timeout` and, with it,
/// this budget; left unclamped, a high enough setting reaches the frame-idle
/// ceiling and reinstates defect D (see `PREFILL_BUDGET_CEILING_MARGIN`). Pure,
/// for testing.
fn prefill_reply_budget(
    recv_timeout: std::time::Duration,
    frame_idle_ceiling: Option<std::time::Duration>,
) -> std::time::Duration {
    let widened = recv_timeout.saturating_mul(cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR);
    match frame_idle_ceiling {
        Some(ceiling) => widened.min(ceiling.saturating_sub(PREFILL_BUDGET_CEILING_MARGIN)),
        None => widened,
    }
}

/// Decode-phase bound on a Forward's owed Token reply. The enterprise bridge
/// PARKS a dead pipeline leg for re-pair instead of closing the engine-side
/// loopback socket, so a SIGKILLed downstream never surfaces as a transport
/// error on this wait — only a deadline can. Unbounded, the wait outlives the
/// gateway's inter-token budget and the stream dies as a Stall with no error
/// chunk for the resume splicer to rescue (rig 2026-08-27, sparse-moe +
/// sparse-moe-k26 resume certs).
fn decode_reply_deadline() -> std::time::Duration {
    per_token_reply_budget(cascadia_transport::recv_timeout())
}

/// Prefill-phase bound for the same wait (widened: a prefill step can follow
/// a heavy downstream set_state after a warm RESTORE).
fn prefill_reply_deadline() -> std::time::Duration {
    prefill_reply_budget(
        cascadia_transport::recv_timeout(),
        cascadia_transport::frame_idle_ceiling(),
    )
}

/// Hard cap on the pending-task queue. step() processes one task end-to-end
/// per call, so the OS-level backpressure of returning QueueFull is
/// preferable to silently accreting tasks the engine will not reach for
/// minutes. 8 is high enough that a small burst (e.g. a benchmark looping
/// over a few prompts) is fine without immediately rejecting.
const MAX_PENDING_TASKS: usize = 8;

/// Cool-off the worker loop hits on the run_relay_loop tight cycle when
/// either (a) the upstream peer closed and we're waiting for the runner to
/// notice we're done, or (b) we just rejected a frame and need to avoid
/// hot-spinning while a misbehaving peer keeps trying. Matches the cadence
/// dist_spec uses for the same situation.
const WORKER_BACKOFF: Duration = Duration::from_millis(200);
/// Rank 0's downstream re-dial: one bounded connect attempt per interval
/// while the link is down, so a neighbour that is still loading does not
/// stall every step for the whole connect budget.
const REDIAL_BUDGET: Duration = Duration::from_secs(2);
const REDIAL_INTERVAL: Duration = Duration::from_secs(3);
/// How long a json request may wait for an idle link to probe (streams
/// mode, no mask evidence yet) while plain requests behind it keep being
/// admitted. After that no new stream is admitted until the running ones
/// drain, so the probe goes out.
const JSON_PROBE_PATIENCE: Duration = Duration::from_secs(5);
/// How often rank 0's link keeper looks at the downstream link while no
/// request is in progress.
const IDLE_LINK_CHECK: Duration = Duration::from_secs(2);
/// At most one log line per this interval for failed idle re-dials.
const REDIAL_FAIL_LOG_EVERY: Duration = Duration::from_secs(30);

/// In-flight multi-stage generation on rank 0 (one at a time; queued tasks
/// wait in `pending`). This is the streamed replacement for the deleted
/// whole-turn `drive_generation_first`.
struct SparseActive {
    id: TaskId,
    downstream: Arc<TokioMutex<ActivationClient>>,
    cfg: crate::sampling::SamplingConfig,
    eos: Vec<i64>,
    max_new: usize,
    started: std::time::Instant,
    /// prompt ++ resume-prefix ++ generated — `forward_one_token_first`
    /// derives past_seq_len from this, so warm-skipped tokens are pushed too.
    history: Vec<i64>,
    /// Generated ids INCLUDING the resume seed (positions [0, seed_len)).
    generated: Vec<u32>,
    /// Byte length of decoded output already streamed (utf8_safe_delta cursor).
    /// Seeded to the resume prefix's decoded byte length on a resumed turn.
    emitted: usize,
    resume_seed_len: usize,
    /// One-shot seam divergence check for a resumed turn: the decoded prefix
    /// text `emitted` was seeded from. Taken on the first delta; `None` after.
    seam_check: Option<String>,
    /// The token to emit on the next decode_step (sampled by the last rank).
    next: i64,
    /// Only read by the finalize-time KV capture path (kv_coord).
    #[cfg_attr(not(feature = "kv_coord"), allow(dead_code))]
    prompt_ids: Vec<i64>,
    #[cfg_attr(not(feature = "kv_coord"), allow(dead_code))]
    tenant: String,
    /// Structured output: the task's matcher (json tasks only), advanced
    /// over each token the last rank returns, and whether the JSON is done.
    grammar: Option<GrammarMask>,
    grammar_finished: bool,
    /// Drops a best-effort grammar that fails mid-generation.
    best_effort: BestEffort,
}

pub struct SparseMoEEngine {
    pub(crate) runner: Runner,
    pub(crate) tokenizer: Option<Tokenizer>,
    pending: VecDeque<GenerationTask>,
    transport: StageTransport,
    runtime_handle: tokio::runtime::Handle,
    rank: u32,
    total: u32,
    /// Set on a worker rank when its upstream link is dead: a clean close, a
    /// once-seen link the transport dropped, or a frame failure that drops the
    /// links. Over TCP/UDS the next step re-links in place (`relink_worker`).
    /// Over an injected upstream (#76) every `step()` returns a
    /// connection-fatal `Err` at once (see `worker_step`) until
    /// `reattach_streams` clears it.
    peer_disconnected: bool,
    /// Set once a frame has arrived from the previous rank: after that, a
    /// `NotConnected` upstream is a dropped link, not a rank that has yet to dial in.
    /// Starts set for an injected upstream (#76), which arrives connected.
    upstream_seen: bool,
    /// The frame `handle_one_frame` is serving, for `step_worker`'s failure rule.
    frame_kind: Option<FrameKind>,
    /// Issue #76: the upstream is an injected stream (fixed at connect), so a
    /// latched link waits for a re-attach instead of re-linking in place.
    upstream_injected: bool,
    /// Last-rank only: tokens this rank has sampled since the last
    /// `Reset`. Used as the `history` argument to `sampling::sample` so
    /// the repetition penalty has the recent local emit-stream to
    /// reference. Prompt tokens are NOT mirrored here — the prompt
    /// flows only as hidden states through the pipeline — so the
    /// rep-penalty window covers only generated tokens. Acceptable
    /// limitation for v1; documented in dist.rs.
    last_rank_history: Vec<i64>,
    /// xorshift64* state for the last rank's sampler. Seeded lazily
    /// from the first Forward frame's `SamplingConfig.seed` after a
    /// `Reset` so deterministic-seed mode reproduces across runs.
    last_rank_rng: u64,
    /// Middle rank: a sampling Forward was relayed since the last Reset (the
    /// first one is the prompt's last token, owed the prefill budget).
    mid_sampled: bool,
    last_rank_rng_seeded: bool,
    /// If `Some(k > 0)`, single-stage path runs n-gram speculative
    /// decode with draft K. Only honored when `total == 1` — checked at
    /// engine construction. None = plain greedy / sampled generate.
    spec_decode_k: Option<u32>,
    /// The server's known context window, for the single-stage path and the
    /// multi-stage speculative driver (see [`one_shot_max_new`]).
    context_window: Option<u32>,
    /// Single-stage static-prompt KV-prefix cache. Empty + capacity=0
    /// when the user didn't pass `--kv-prefix-cache-size` (default).
    /// Holds at most `capacity` packed snapshots; on lookup we restore
    /// the longest matching prefix's snapshot into the runner so the
    /// generate path skips that portion of prefill. See
    /// [`crate::kv_prefix_cache`] for the cache semantics.
    pub(crate) kv_prefix_cache: KvPrefixCache,
    /// Issue-34 Option C: NEGOTIATE→GET correlation. A `lookup` stashes the offered `(prefix_tokens,
    /// snapshot)` keyed by its content-derived `snapshot_epoch`; the paired `export` retrieves it by
    /// that epoch (the wire `Get` carries no token_ids). Bounded by `KV_MAX_OFFERS` and
    /// `KV_MAX_OFFER_BYTES`.
    #[cfg(feature = "kv_coord")]
    pub(crate) kv_offers: crate::kv_coordination::KvOfferStash<crate::kv_prefix_cache::KvSnapshot>,
    /// Issue-34 Task 1.3 (multi-stage capture, §8): PERSISTENT per-rank capture store, keyed by the
    /// head-assigned epoch. Multi-stage `CAPTURE(E,tokens)` stashes each stage's `snapshot_kv()` here;
    /// the per-rank `GET(E)` serves from it. Unlike `kv_offers` (short-lived NEGOTIATE→GET correlation
    /// on the head), these must survive across turns — a forced move can pull a prefix captured many
    /// turns earlier. Bounded by `kv_prefix_cache.capacity()`; eviction is oldest-arbitrary.
    // Tenant carried as a VALUE, key stays epoch-only: partner-KEYING would file every legacy
    // (v1-frame) capture under a local namespace and turn the certified multi-stage cross-chain
    // warm pull cold. `""` = untagged (legacy frame or tenant-less turn) — served to any partner;
    // a non-empty tenant confines the entry (H.1a).
    #[cfg(feature = "kv_coord")]
    pub(crate) kv_capture:
        std::collections::HashMap<u64, (String, Vec<i32>, crate::kv_prefix_cache::KvSnapshot)>,
    /// Issue-34 cross-chain multi-stage: a DOWNSTREAM rank's pulled slice, staged by
    /// `stash_downstream_rank` until `forward_restore_downstream` ships it inline via
    /// RESTORE_CARRY. Epoch-keyed, bounded by the prefix-cache capacity (mirror of OvMoe's).
    #[cfg(feature = "kv_coord")]
    pub(crate) kv_downstream: std::collections::HashMap<u64, Vec<u8>>,
    /// Issue-34 Option C (holder mirror): the lock-free snapshot cache the [`crate::kv_coordination::
    /// SparseMoeKvHolder`] serves from. Populated alongside `kv_prefix_cache` / `kv_offers` /
    /// `kv_capture` so a busy engine answers cross-chain KV pulls without the engine lock.
    #[cfg(feature = "kv_coord")]
    pub(crate) kv_share: crate::kv_coordination::SharedHolderCache,
    /// Issue-34 plane warm-resume: where the node's commit path parks a pulled slice for this rank.
    /// The commit cannot reach the engine — it usually runs while the engine mutex is held inside
    /// `step()` — so it only parks bytes here and the recv loop drains them at `RESTORE`.
    #[cfg(feature = "kv_coord")]
    pub(crate) kv_handoff_mailbox: std::sync::Arc<cascadia_engine::kv_handoff::KvHandoffMailbox>,
    /// In-flight multi-stage generation, streamed one token per `step()`.
    active: Option<SparseActive>,
    /// Structured output: the grammar factory, and each queued json task's
    /// grammar (compiled at `submit`, taken when the task starts).
    grammar: GrammarSlot,
    grammars: HashMap<TaskId, CompiledGrammar>,
    /// Rank 0 of a pipeline: tags of masked steps and the "can't mask" latch.
    stage_masks: StageMasks,
    /// Middle rank: a late acknowledged reply it dropped, owed upstream.
    mid_late: crate::dist::MaskLatch,
    /// Rank 0 and middles: the last single-row mask sent downstream, so a
    /// repeat goes as the short marker.
    mask_send: crate::dist::MaskSendLink,
    /// Workers: the last single-row mask decoded from upstream, which a
    /// marker stands for.
    mask_recv: crate::dist::MaskRecvLink,
    /// Rank 0: the downstream link acknowledged a mask-support probe or a
    /// masked step, so every stage on it masks.
    mask_evidence: bool,
    /// How long rank 0 waits for the answer to a mask-support probe; a
    /// middle waits its share of it ([`crate::dist::mid_mask_budget`]).
    mask_probe_timeout: Duration,
    /// Rank 0: a late probe answer the downstream link still owes.
    owed_late: crate::dist::OwedLateReply,
}

impl SparseMoEEngine {
    #[allow(clippy::too_many_arguments)]
    fn new(
        runner: Runner,
        tokenizer: Option<Tokenizer>,
        transport: StageTransport,
        runtime_handle: tokio::runtime::Handle,
        rank: u32,
        total: u32,
        spec_decode_k: Option<u32>,
        context_window: Option<u32>,
        kv_prefix_cache: KvPrefixCache,
    ) -> Self {
        // Snapshot the holder mirror before the struct literal moves `runner` / `kv_prefix_cache`
        // (fingerprint()/capacity() are `&self`; the struct-literal field shorthands below would
        // otherwise move them first).
        #[cfg(feature = "kv_coord")]
        let kv_share = std::sync::Arc::new(std::sync::Mutex::new(
            crate::kv_coordination::SparseHolderState::new(
                kv_prefix_cache.capacity(),
                runner.fingerprint(),
            ),
        ));
        // An injected upstream (#76) arrives connected: `NotConnected` on it is a
        // dropped link, never a previous rank that has yet to dial in.
        let upstream_injected = transport.injected_sides().0;
        SparseMoEEngine {
            runner,
            tokenizer,
            pending: VecDeque::new(),
            peer_disconnected: false,
            upstream_seen: upstream_injected,
            frame_kind: None,
            upstream_injected,
            transport,
            runtime_handle,
            rank,
            total,
            last_rank_history: Vec::new(),
            last_rank_rng: 0,
            last_rank_rng_seeded: false,
            mid_sampled: false,
            spec_decode_k,
            context_window,
            kv_prefix_cache,
            #[cfg(feature = "kv_coord")]
            kv_offers: crate::kv_coordination::KvOfferStash::new(
                crate::kv_coordination::KV_MAX_OFFERS,
                crate::kv_coordination::KV_MAX_OFFER_BYTES,
                crate::kv_prefix_cache::KvSnapshot::approx_bytes,
            ),
            #[cfg(feature = "kv_coord")]
            kv_capture: std::collections::HashMap::new(),
            #[cfg(feature = "kv_coord")]
            kv_downstream: std::collections::HashMap::new(),
            #[cfg(feature = "kv_coord")]
            kv_share,
            #[cfg(feature = "kv_coord")]
            kv_handoff_mailbox: std::sync::Arc::new(
                cascadia_engine::kv_handoff::KvHandoffMailbox::new(),
            ),
            active: None,
            grammar: GrammarSlot::default(),
            grammars: HashMap::new(),
            stage_masks: StageMasks::default(),
            mid_late: crate::dist::MaskLatch::default(),
            mask_send: crate::dist::MaskSendLink::default(),
            mask_recv: crate::dist::MaskRecvLink::default(),
            mask_evidence: false,
            mask_probe_timeout: cascadia_grammar::MASK_PROBE_TIMEOUT,
            owed_late: crate::dist::OwedLateReply::default(),
        }
    }

    /// Bridge sync `Engine::step` code to an async transport future.
    /// Delegates to `cascadia_runner::run_async`, which consults the
    /// thread-local `BlockingContextGuard` flag — set by
    /// `Runner::run_relay_loop` for worker ranks — to pick the
    /// cheapest safe `block_on` variant. On a worker thread that's
    /// ~250x cheaper than wrapping in `block_in_place`.
    fn block_on<F: std::future::Future>(&self, fut: F) -> F::Output {
        cascadia_runner::run_async(&self.runtime_handle, fut)
    }

    fn is_last(&self) -> bool {
        self.transport.is_last()
    }

    /// Apply a plane-parked slice, if one is waiting. `true` ⇒ this rank is armed warm from the
    /// plane, which is what makes its `RESTORE` verdict truthful in plane mode.
    ///
    /// MUST run BEFORE the local capture branch, never as `local_ok || drain()` — see the
    /// `FrameKind::Restore` arm for why that shape silently produces a hollow warm.
    #[cfg(feature = "kv_coord")]
    pub(crate) fn drain_kv_handoff(&mut self, expected_epoch: u64) -> bool {
        // Plane fp, matching `KvCoordination::model_fingerprint` and this engine's holder.
        let model_fp = self.runner.fingerprint().plane_digest();
        let position = self.runner.kv_past_seq_len();
        let mailbox = std::sync::Arc::clone(&self.kv_handoff_mailbox);
        let runner = &mut self.runner;
        crate::kv_coordination::drain_handoff(
            &mailbox,
            model_fp,
            position,
            expected_epoch,
            |snap| runner.restore_kv(snap).is_ok(),
        )
    }

    /// Worker-side helper: if the runner's KV is AHEAD of the driver's
    /// requested `past_seq_len`, shrink it back. Used to absorb
    /// spec-decode rejections without a dedicated wire frame — the
    /// driver is the source of truth for the accepted prefix length and
    /// the worker trusts the past_seq_len carried on every Forward /
    /// ForwardBatch frame. No-op when the worker is already at or
    /// behind the target (the non-spec path).
    ///
    /// Also handles the last-rank sampling-history book-keeping: we
    /// strip the most-recently-pushed tokens off `last_rank_history`
    /// so the repetition-penalty window doesn't double-count rejected
    /// drafts. Mid-ranks have no sampling state, so this is a layers-
    /// only rewind there.
    fn maybe_rewind_to(&mut self, target_past_seq_len: usize) {
        let lens = self.runner.kv_past_seq_lens();
        let Some(&current) = lens.iter().max() else {
            return;
        };
        if target_past_seq_len < current {
            let n = current - target_past_seq_len;
            self.runner.rewind_kv(n);
            if self.is_last() {
                let pop = n.min(self.last_rank_history.len());
                let new_len = self.last_rank_history.len() - pop;
                self.last_rank_history.truncate(new_len);
            }
        }
    }
}

/// Issue #76 x structured output: a re-attach replaces whole connections,
/// possibly to a different peer (an older or an upgraded build), so the mask
/// state learned on a replaced side goes with it; a kept side keeps its own.
/// Above: the last mask decoded and a middle's late ack owed up. Below: what
/// `PipelineEngine::forget_old_connection` forgets on a re-dial (evidence,
/// a late probe answer owed, the latch unless a probe-closed one still
/// holds), an acknowledged late answer the old peer sent, a middle's
/// evidence from below, and the last mask sent. A macro
/// because the three stage engines hold the same fields.
macro_rules! forget_replaced_mask_links {
    ($eng:expr, $up:expr, $down:expr) => {{
        if $up {
            $eng.mask_recv.clear();
            let _ = $eng.mid_late.take_owed();
        }
        if $down {
            $eng.mask_evidence = false;
            $eng.owed_late.settle();
            // A late acknowledged answer read from the old peer proves
            // nothing about the fresh one.
            let _ = $eng.owed_late.take_acked();
            $eng.stage_masks.latch.forget_link();
            $eng.mid_late.forget_below();
            $eng.mask_send.clear();
        }
    }};
}

impl Engine for SparseMoEEngine {
    fn warmup(&mut self) {
        // Only rank 0 has a tokenizer and the driver loop; the workers
        // are warmed by the first real generation's prefill. Doing a
        // dedicated warmup on workers would require us to drive the
        // whole pipeline from rank 0 with a dummy task; not worth the
        // complexity for one fewer cold step per rank.
        if self.total > 1 && self.rank != 0 {
            info!("warmup: skipping on rank {}/{}", self.rank, self.total);
            return;
        }
        if let Some(tok) = self.tokenizer.as_ref() {
            info!("warmup: generating 1 token to warm caches");
            let prompt_ids = tok
                .encode("Hello", false)
                .map(|e| e.get_ids().iter().map(|&u| u as i64).collect::<Vec<_>>())
                .unwrap_or_else(|_| vec![1i64]);
            if self.total == 1 {
                let _ = self.runner.generate_argmax(&prompt_ids, 1);
            }
            // For multi-stage we skip warmup too — same reasoning as
            // workers above. A real prompt will trigger the JIT on
            // every rank in lockstep.
        }
    }

    fn submit(&mut self, mut task: GenerationTask) -> EngineResult<()> {
        if self.rank != 0 {
            return Err(EngineError::InvalidConfig(
                "only rank 0 accepts tasks; worker ranks drive themselves from upstream frames"
                    .into(),
            ));
        }
        if self.pending.len() >= MAX_PENDING_TASKS {
            return Err(EngineError::QueueFull {
                queued: self.pending.len(),
                cap: MAX_PENDING_TASKS,
            });
        }
        if let Some(compiled) = self.grammar.admit(&mut task)? {
            self.grammars.insert(task.task_id.clone(), compiled);
        }
        self.pending.push_back(task);
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        // Drop it from the queue if it hasn't started. If it's the in-flight
        // streamed task (rank 0, multi-stage), drop `active` too so decoding
        // stops at the current token boundary instead of grinding out the rest
        // of a completion no one will read — an SSE client that disconnects
        // mid-stream triggers this via `ChunkStream::drop`. The next task's
        // `begin_generation_sparse` issues a fresh reset + send_reset, so
        // abandoning mid-sequence leaves no stale KV state to clean up here.
        if self.active.as_ref().is_some_and(|a| &a.id == task_id) {
            self.active = None; // free the slot; a zombie here never trips the
                                // runner's empty-step guard (cascadia_runner's
                                // poll loop counts `produced` before filtering
                                // cancelled task-ids)
        }
        self.pending.retain(|t| &t.task_id != task_id);
        self.grammars.remove(task_id);
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.total == 1 {
            return Ok(self.step_single_stage());
        }
        // step_first handles its own errors terminally (final-marker/error
        // chunk on the driver), so rank 0 never surfaces an Err here.
        if self.rank == 0 {
            return Ok(self.step_first());
        }
        // Worker rank over TCP/UDS: a latched disconnect re-links in place (see
        // `relink_worker`), so it is never surfaced as a connection-fatal
        // Err: that would end run_relay_loop, and nothing rebuilds an
        // embedded stage.
        if !self.upstream_injected {
            return Ok(self.step_worker());
        }
        // Over an injected upstream (#76) nothing re-links in place: `worker_step`
        // reports a latched link on every step, so the relay parks for a re-attach.
        let was_latched = self.peer_disconnected;
        let produced = if was_latched {
            Vec::new()
        } else {
            self.step_worker()
        };
        close_injected_links_on_latch(
            was_latched,
            self.peer_disconnected,
            &self.transport,
            &self.runtime_handle,
        );
        worker_step(self.peer_disconnected, produced)
    }

    #[cfg(feature = "kv_coord")]
    fn kv_coordination(&mut self) -> Option<&mut dyn cascadia_engine::KvCoordination> {
        // Issue-34 Option C: the sparse-MoE engine holds a `KvPrefixCache`, so it participates.
        Some(self)
    }

    #[cfg(feature = "kv_coord")]
    fn kv_holder(&self) -> Option<std::sync::Arc<dyn cascadia_engine::KvSnapshotHolder>> {
        // Lock-free holder over the mirrored snapshot cache; a pull never contends the engine lock.
        Some(std::sync::Arc::new(
            crate::kv_coordination::SparseMoeKvHolder {
                cache: std::sync::Arc::clone(&self.kv_share),
                // Plane-level fp (model identity only): a cross-chain pull asserts the moved-to
                // head's fp for EVERY rank's GET, so this holder must match despite its layer span.
                model_fp: self.runner.fingerprint().plane_digest(),
            },
        ))
    }

    #[cfg(feature = "kv_coord")]
    fn kv_handoff(&self) -> Option<std::sync::Arc<dyn cascadia_engine::KvWarmHandoff>> {
        Some(std::sync::Arc::clone(&self.kv_handoff_mailbox)
            as std::sync::Arc<dyn cascadia_engine::KvWarmHandoff>)
    }

    /// Issue #76: replace one or both pipeline streams after a link failure and
    /// return to a clean between-requests state. A `None` link keeps that side.
    fn reattach_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        // Validate the pipeline shape + swap each supplied side in place.
        // Every error from here (`PeerRejected`, or `Backend` if a validated
        // handle were missing) is raised before any swap; nothing below fails.
        let (up, down) = (links.upstream.is_some(), links.downstream.is_some());
        self.transport.reattach(&self.runtime_handle, links)?;
        forget_replaced_mask_links!(self, up, down);
        // Clean between-requests state — unconditionally, never via cancel().
        self.peer_disconnected = false;
        // An attached upstream arrives connected (see `new`), and a kept one was
        // checked live; either way it waits for a re-attach, not a re-link.
        self.upstream_injected = self.transport.injected_sides().0;
        self.upstream_seen = true;
        self.active = None;
        self.runner.reset_kv();
        #[cfg(feature = "kv_coord")]
        {
            // A slice parked by the dead session's plane commit must not be
            // applied to the fresh one; it has no epoch to self-evict.
            self.kv_handoff_mailbox.discard_any();
        }
        Ok(())
    }

    fn close(&mut self) {
        // Issue #38: dump the gate-capture histograms before tearing
        // down the runner. A clean shutdown (SIGTERM via
        // cascadia-cli's graceful-shutdown wiring) thus persists
        // calibration data without further user action.
        match self.runner.dump_gate_capture() {
            Ok((0, _)) => {}
            Ok((n_layers, total_samples)) => {
                info!(
                    n_layers,
                    total_samples, "dumped FFN gate-capture histograms (CHESS calibration)"
                );
            }
            Err(e) => {
                warn!("failed to dump gate-capture histograms on close: {e}");
            }
        }
        // Best-effort transport teardown. We block_on each socket's close()
        // sequentially because the engine is being torn down; lock
        // contention isn't a worry. Errors are logged but swallowed —
        // close is idempotent and we want every peer to get a clean FIN.
        if let Some(srv) = self.transport.upstream.take() {
            let _ = self.block_on(async move {
                srv.lock().await.close().await;
            });
        }
        if let Some(cli) = self.transport.downstream.take() {
            let _ = self.block_on(async move {
                cli.lock().await.close().await;
            });
        }
        self.peer_disconnected = true;
    }
}

impl SparseMoEEngine {
    /// H.1b R2: file this turn's LOCAL capture under the task's tenant, on both the engine cache
    /// and the holder mirror (either can be the one a later NEGOTIATE reads). Seeded from
    /// `GenerationTask.tenant` at admission — never from a plane-asserted partner, which describes
    /// a pulled entry rather than the turn being run. Inert while nothing names a tenant.
    #[cfg(feature = "kv_coord")]
    fn kv_set_turn_tenant(&mut self, tenant: &str) {
        self.kv_prefix_cache.set_local_ns(tenant);
        self.kv_share
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefix
            .set_local_ns(tenant);
    }

    fn step_single_stage(&mut self) -> Vec<(TaskId, Chunk)> {
        let task = match self.pending.pop_front() {
            Some(t) => t,
            None => return Vec::new(),
        };
        let compiled = self.grammars.remove(&task.task_id);
        #[cfg(feature = "kv_coord")]
        self.kv_set_turn_tenant(&task.tenant);
        let tokenizer = match self.tokenizer.as_ref() {
            Some(t) => t,
            None => {
                warn!(task = %task.task_id, "single-stage engine has no tokenizer");
                let final_chunk =
                    Chunk::error(task.task_id.clone(), "engine has no tokenizer".to_string());
                return vec![(task.task_id, final_chunk)];
            }
        };
        let started = std::time::Instant::now();
        let mut prompt_ids: Vec<i64> = match tokenizer.encode(task.prompt.as_str(), true) {
            Ok(enc) => enc.get_ids().iter().map(|&u| u as i64).collect(),
            Err(e) => {
                warn!(task = %task.task_id, "tokenizer encode failed: {e}");
                let final_chunk = Chunk::error(
                    task.task_id.clone(),
                    format!("tokenizer encode failed: {e}"),
                );
                return vec![(task.task_id, final_chunk)];
            }
        };
        // Option B forced-prefix resume: append the already-emitted assistant
        // tokens after the rendered prompt (concat, not replace) so prefill
        // below carries them as context/KV history. No-op when not resuming.
        // `resume_ids()` normalizes a wire-legal `Some([])` to "not resuming" —
        // the old `is_some()` predicate forced greedy decode on such a turn.
        let resume = task.resume_ids().map(<[i32]>::to_vec);
        if let Some(r) = resume.as_deref() {
            // Peer-supplied indices reach native prefill; bound them first
            // (also makes the u32 casts below safe).
            let vocab = resume_vocab_bound(tokenizer);
            if let Err(e) = cascadia_types::validate_resume_ids(r, Some(vocab)) {
                let id = task.task_id.clone();
                return vec![(
                    id.clone(),
                    Chunk::error(id, format!("invalid resume prefix: {e}")),
                )];
            }
        }
        append_resume_ids(&mut prompt_ids, resume.as_deref());
        // Structured output: the matcher starts past the resumed prefix.
        let mut grammar = match compiled {
            Some(c) => {
                let seed: Vec<u32> = resume.iter().flatten().map(|&i| i as u32).collect();
                match activate(&c, &seed) {
                    Ok(gm) => Some(gm),
                    Err(e) => {
                        warn!(task = %task.task_id, error = %e, "structured output failed; task aborted");
                        let id = task.task_id.clone();
                        return vec![(id.clone(), Chunk::error(id, e.to_string()))];
                    }
                }
            }
            None => None,
        };
        // Non-resume keeps the base contract: max_tokens == 0 still yields one
        // token (`.max(1)`, matching gemma4/ov-runtime; qwen36 instead falls back
        // to its configured max_tokens_default). Only a RESUMED
        // turn may land at zero new tokens (budget exhausted by the prefix) —
        // review found this branch had silently flipped the plain max_tokens=0
        // behavior from 1 token to 0.
        let max_new = if resume.is_some() {
            resume_max_new(task.max_tokens, resume.as_deref())
        } else {
            task.max_tokens.max(1) as usize
        };
        let mut sampling_cfg = sampling_from_task(&task);
        // Option B: a resumed turn MUST decode greedily — sampling would let
        // the continuation diverge from what the client already has. temperature
        // <= 0.0 takes the deterministic argmax path in `sampling::sample`.
        if resume.is_some() {
            sampling_cfg.temperature = 0.0;
        }
        if max_new == 0 {
            // Budget already exhausted by the resume prefix. Both generate
            // helpers unconditionally sample one token off the last prefill
            // step regardless of `max_tokens`, so we must not call them at
            // all — the only way to guarantee zero new tokens here.
            let elapsed = started.elapsed().as_secs_f64();
            info!(task = %task.task_id, elapsed_s = elapsed, "task done (single-stage, resume budget exhausted)");
            let mut chunk = Chunk::final_marker(task.task_id.clone(), "");
            chunk.n_tokens = Some(0);
            chunk.finish_reason = Some(FinishReason::Length);
            return vec![(task.task_id, chunk)];
        }
        let max_new = one_shot_max_new(max_new, prompt_ids.len(), self.context_window);
        // Choose generate path: spec-decode if configured (and the
        // sampling config is greedy — the spec-decode helper falls
        // back to plain generate on temp>0 anyway, but this keeps the
        // log message accurate). KV-prefix cache is only consulted on
        // the plain generate path: the spec-decode helper consumes
        // KV-cache state internally, so wiring prefix-cache replay into
        // it would need extra plumbing — deferred.
        let use_spec = use_spec_decode(
            self.spec_decode_k,
            sampling_cfg.temperature,
            grammar.is_some(),
        );
        let mut grammar_finished = false;
        let generated = if use_spec {
            let k = self.spec_decode_k.unwrap();
            let mut draft = crate::ngram_draft::Draft::new().with_draft_k(k as usize);
            info!(
                task = %task.task_id,
                draft_k = k,
                "using n-gram speculative decode"
            );
            match self
                .runner
                .generate_speculative(&prompt_ids, max_new, &sampling_cfg, &mut draft)
            {
                Ok(g) => g,
                Err(e) => {
                    warn!(task = %task.task_id, "runner spec-decode failed: {e}");
                    let final_chunk =
                        Chunk::error(task.task_id.clone(), format!("spec-decode failed: {e}"));
                    return vec![(task.task_id, final_chunk)];
                }
            }
        } else {
            let cache_opt: Option<&mut KvPrefixCache> = if self.kv_prefix_cache.enabled() {
                Some(&mut self.kv_prefix_cache)
            } else {
                None
            };
            match self.runner.generate_with_cache_dropping(
                &prompt_ids,
                max_new,
                &sampling_cfg,
                cache_opt,
                grammar.as_mut(),
                &mut BestEffort::of(&task),
            ) {
                Ok((g, finished)) => {
                    grammar_finished = finished;
                    g
                }
                Err(e) => {
                    warn!(task = %task.task_id, "runner failed: {e}");
                    let final_chunk =
                        Chunk::error(task.task_id.clone(), format!("runner failed: {e}"));
                    return vec![(task.task_id, final_chunk)];
                }
            }
        };
        let n_tokens = generated.len() as u32;
        // Resumed-turn seam: decoding `generated` in isolation puts the first new
        // token at sequence-start, so SentencePiece/Metaspace strips its
        // leading space — fine for a fresh turn, but on a resumed turn the
        // tail CONTINUES the prefix and that dropped space corrupts the seam
        // ("hello" + "▁world" -> "helloworld" instead of "hello world").
        // Decode prefix+tail together and slice off the prefix's decoded
        // bytes so the tail keeps its seam spacing.
        let text = if let Some(r) = resume.as_deref() {
            let prefix_u32: Vec<u32> = r.iter().map(|&i| i as u32).collect();
            // Propagate decode errors — `unwrap_or_default()` on the PREFIX
            // decode made the slice offset 0, re-emitting the entire forced
            // prefix to the client (the exact defect dist_spec's comment warns
            // about); on the FULL decode it silently dropped the whole tail.
            let prefix_text = match tokenizer.decode(&prefix_u32, true) {
                Ok(t) => t,
                Err(e) => {
                    let id = task.task_id.clone();
                    return vec![(
                        id.clone(),
                        Chunk::error(id, format!("resume seed decode failed: {e}")),
                    )];
                }
            };
            let mut full_u32 = prefix_u32;
            full_u32.extend(generated.iter().map(|&i| i as u32));
            let full_text = match tokenizer.decode(&full_u32, true) {
                Ok(t) => t,
                Err(e) => {
                    let id = task.task_id.clone();
                    return vec![(
                        id.clone(),
                        Chunk::error(id, format!("resume tail decode failed: {e}")),
                    )];
                }
            };
            // Divergence guard: the blind byte-offset slice assumes the prefix
            // decode is a byte-prefix of the full decode. A byte-level seam
            // (chain A held back a partial UTF-8 char whose token IS in the
            // prefix) breaks that: U+FFFD bytes in `prefix_text` resolve to
            // different bytes in `full_text`, and an unlucky boundary silently
            // re-emits prefix bytes or drops seam text. Re-anchor instead —
            // emit only what provably follows the prefix (same contract as the
            // shim's `advance_emitted`).
            if full_text.as_bytes().starts_with(prefix_text.as_bytes()) {
                full_text.get(prefix_text.len()..).unwrap_or("").to_string()
            } else {
                // Whole-turn path: re-anchoring here withholds the ENTIRE
                // tail text, and the final below still reads as a clean
                // success (token_ids carries the real ids for id-based
                // splicing). This event is the only signal of that, so it
                // is structured, not just prose.
                tracing::warn!(target: "cascadia::engine",
                    event = "resume_seam_diverged_whole_turn",
                    task = %task.task_id,
                    full_len = full_text.len(), prefix_len = prefix_text.len(),
                    "resume seam diverged; whole-turn tail TEXT withheld, ids still surfaced");
                String::new()
            }
        } else {
            let ids_u32: Vec<u32> = generated.iter().map(|&i| i as u32).collect();
            let mut t = tokenizer
                .decode(&ids_u32, true)
                .unwrap_or_else(|_| String::new());
            if let Some(stripped) = t.strip_prefix(&task.prompt) {
                t = stripped.trim_start().to_string();
            }
            t
        };
        let elapsed = started.elapsed().as_secs_f64();
        info!(
            task = %task.task_id,
            tokens = n_tokens,
            elapsed_s = elapsed,
            tok_s = if elapsed > 0.0 { n_tokens as f64 / elapsed } else { 0.0 },
            "task done (single-stage)"
        );
        let mut chunk = Chunk::final_marker(task.task_id.clone(), text);
        chunk.n_tokens = Some(n_tokens);
        chunk.prompt_tokens = Some(prompt_ids.len() as u32);
        chunk.token_ids = generated;
        chunk.finish_reason = Some(finish_reason_for(
            n_tokens as usize,
            max_new,
            grammar_finished,
        ));
        vec![(task.task_id.clone(), chunk)]
    }

    /// Rank 0 driver: token-streaming state machine (PipelineEngine pattern,
    /// see `decode_step` below) — one active task at a time; queued tasks
    /// wait in `pending`. This is the streamed replacement for the deleted
    /// whole-turn `drive_generation_first`.
    fn step_first(&mut self) -> Vec<(TaskId, Chunk)> {
        if self.active.is_none() {
            if let Some(terminal) = self.begin_generation_sparse() {
                return terminal;
            }
        }
        self.decode_step_sparse()
    }

    /// Admit the next pending task and drive it through prefill. Only the
    /// LAST prefill step samples a token (the others discard their sample so
    /// the last rank's rep-penalty history isn't poisoned by prompt tokens),
    /// so prefill is unavoidably whole-turn work; decode after that streams
    /// one token per `step()` via `decode_step_sparse`. Returns `Some` for
    /// every terminal outcome that doesn't reach decode (errors, the empty
    /// prompt, the zero-budget resume case, spec-decode's burst path, EOS on
    /// the very first generated token); `None` means `self.active` is armed.
    fn begin_generation_sparse(&mut self) -> Option<Vec<(TaskId, Chunk)>> {
        let mut task = match self.pending.pop_front() {
            Some(t) => t,
            None => return Some(Vec::new()),
        };
        let mut compiled = self.grammars.remove(&task.task_id);
        // A best-effort json task runs unmasked while the pipeline's latch
        // refuses, read after any late probe answer already on the link.
        if compiled.is_some() {
            if let Err(msg) = check_dequeued_json(
                &self.runtime_handle,
                self.transport.downstream.as_ref(),
                &mut self.stage_masks,
                &self.owed_late,
                &mut task,
                &mut compiled,
            ) {
                let id = task.task_id.clone();
                return Some(vec![(id.clone(), Chunk::error(id, msg))]);
            }
        }
        #[cfg(feature = "kv_coord")]
        self.kv_set_turn_tenant(&task.tenant);
        let started = std::time::Instant::now();
        let mut prompt_ids: Vec<i64> = {
            let Some(tok) = self.tokenizer.as_ref() else {
                warn!(task = %task.task_id, "rank-0 engine has no tokenizer");
                let e = Chunk::error(task.task_id.clone(), "engine has no tokenizer".to_string());
                return Some(vec![(task.task_id, e)]);
            };
            match tok.encode(task.prompt.as_str(), true) {
                Ok(enc) => enc.get_ids().iter().map(|&u| u as i64).collect(),
                Err(e) => {
                    warn!(task = %task.task_id, "tokenizer encode failed: {e}");
                    return Some(vec![(
                        task.task_id.clone(),
                        Chunk::error(task.task_id, format!("tokenizer encode failed: {e}")),
                    )]);
                }
            }
        };
        // Option B forced-prefix resume: append the already-emitted assistant
        // tokens after the rendered prompt (concat, not replace) and seed the
        // streaming accumulator from them — the distributed prefill loop
        // below is agnostic to id origin, so the appended ids prefill
        // naturally. `Ok(None)` on a plain (non-resume) turn. Runs BEFORE the
        // empty-prompt early return so a resumed task with an empty rendered
        // prompt streams its seed instead of getting a success-shaped final
        // with the forced prefix silently ignored.
        let mut seed_opt = match self
            .tokenizer
            .as_ref()
            .map(|t| prepare_resume(&task, t, &mut prompt_ids))
            .expect("tokenizer presence checked above")
        {
            Ok(s) => s,
            Err(e) => {
                let id = task.task_id.clone();
                return Some(vec![(id.clone(), Chunk::error(id, e))]);
            }
        };
        // Structured output: the matcher starts past the resumed prefix.
        let mut grammar = match compiled.as_ref() {
            Some(c) => {
                let seed = seed_opt
                    .as_ref()
                    .map(|s| s.generated_u32.as_slice())
                    .unwrap_or(&[]);
                match activate(c, seed) {
                    Ok(gm) => Some(gm),
                    Err(e) => {
                        warn!(task = %task.task_id, error = %e, "structured output failed; task aborted");
                        let id = task.task_id.clone();
                        return Some(vec![(id.clone(), Chunk::error(id, e.to_string()))]);
                    }
                }
            }
            None => None,
        };
        let mut best_effort = BestEffort::of(&task);
        if prompt_ids.is_empty() {
            return Some(vec![(
                task.task_id.clone(),
                Chunk::final_marker(task.task_id, ""),
            )]);
        }
        if let Some(seed) = seed_opt.as_ref() {
            info!(task = %task.task_id, event = "resume_admitted",
                  seed_len = seed.seed_len,
                  "Option B resume admitted (multi-stage, streamed)");
        }
        // Non-resume keeps the base contract: max_tokens == 0 still yields one
        // token (`.max(1)`, matching gemma4/ov-runtime; qwen36 instead falls back
        // to its configured max_tokens_default). Only a RESUMED
        // turn may land at zero new tokens (budget exhausted by the prefix) —
        // review found this branch had silently flipped the plain max_tokens=0
        // behavior from 1 token to 0.
        let max_new = if seed_opt.is_some() {
            resume_max_new(task.max_tokens, task.resume_ids())
        } else {
            task.max_tokens.max(1) as usize
        };
        let mut sampling_cfg = sampling_from_task(&task);
        // Option B: force greedy decode on a resumed turn so the continuation
        // is deterministic (see step_single_stage for rationale). Only the
        // sparse-moe engines need the explicit force — the OV engine family
        // (ov-runtime/gemma4/qwen36) is argmax-only, so the same invariant
        // holds there by construction.
        if seed_opt.is_some() {
            sampling_cfg.temperature = 0.0;
        }
        if max_new == 0 {
            // Budget already exhausted by the resume prefix. The prefill loop
            // below unconditionally samples one token off the last prefill
            // step regardless of max_new, so we must not drive generation at
            // all — the only way to guarantee zero new tokens here.
            let elapsed = started.elapsed().as_secs_f64();
            info!(task = %task.task_id, elapsed_s = elapsed, "task done (rank-0 driver, resume budget exhausted)");
            let mut chunk = Chunk::final_marker(task.task_id.clone(), "");
            chunk.n_tokens = Some(0);
            chunk.finish_reason = Some(FinishReason::Length);
            return Some(vec![(task.task_id, chunk)]);
        }
        let downstream = match self.transport.downstream.clone() {
            Some(d) => d,
            None => {
                warn!("rank 0 has no downstream peer in multi-stage mode");
                return Some(vec![(
                    task.task_id.clone(),
                    Chunk::error(
                        task.task_id,
                        "rank 0 has no downstream peer in multi-stage mode".to_string(),
                    ),
                )]);
            }
        };

        // The next rank may have re-linked since the last task (it drops its
        // links on a lost upstream); a dead link here would fail this task.
        let relinked = self.block_on(relink_idle_downstream(&downstream));
        if let Ok(true) = relinked {
            // A new connection: what the old one proved does not carry over.
            self.mask_evidence = false;
            self.mask_send.clear();
        }
        if let Err(e) = relinked {
            warn!(task = %task.task_id, "downstream re-dial: {e}");
            return Some(vec![(
                task.task_id.clone(),
                Chunk::error(task.task_id, format!("downstream re-dial: {e}")),
            )]);
        }
        // Structured output: probe a link without evidence that every stage
        // masks before the task's first frame (see `admit_json_task`).
        if grammar.is_some() {
            let hidden = self.runner.manifest.hidden_size as usize;
            let admitted = cascadia_runner::run_async(
                &self.runtime_handle.clone(),
                admit_json_task(
                    &downstream,
                    hidden,
                    self.mask_probe_timeout,
                    &mut self.stage_masks,
                    &mut self.mask_evidence,
                    &self.owed_late,
                ),
            );
            if let Err(msg) = admitted {
                // An unanswered probe latched the link: a best-effort task
                // runs unmasked instead of failing.
                if self.stage_masks.latch.refuses()
                    && drop_best_effort_grammar(&mut task, UnenforcedReason::StageUnsupported)
                {
                    grammar = None;
                } else {
                    return Some(vec![(
                        task.task_id.clone(),
                        Chunk::error(task.task_id, msg),
                    )]);
                }
            }
        }

        // RESET downstream so workers clear their KV caches.
        self.runner.reset_kv();
        if let Err(e) = self.block_on(send_reset(&downstream)) {
            warn!(task = %task.task_id, "send_reset: {e}");
            return Some(vec![(
                task.task_id.clone(),
                Chunk::error(task.task_id, format!("send_reset: {e}")),
            )]);
        }

        // If spec-decode is enabled AND we're greedy (temp==0), use the
        // batched ForwardBatch path; otherwise fall back to the per-token
        // Forward driver (streamed below). A resumed turn always takes the
        // per-token streamed driver instead: resumed turns stream so the
        // forced prefix is honored; spec-decode is an optimization only.
        let use_spec = self.spec_decode_k.map(|k| k > 0).unwrap_or(false)
            && sampling_cfg.temperature <= 0.0
            && seed_opt.is_none()
            && grammar.is_none();

        // Issue-34 consume (§8): SAME-CHAIN warm-resume. On a kv-prefix-cache hit, restore the head's
        // own rank-0 slice and RESTORE the whole downstream chain (all-or-nothing); on success skip
        // re-prefilling the matched prefix (`warm_prefix`). Any rank short ⇒ discard: re-RESET local +
        // downstream and cold-run. Runs after the admission RESET above and before generation (rule §2).
        // Inert unless kv_coord + cache enabled + a hit on the non-spec path; `warm_prefix == 0` leaves
        // the prefill loop byte-identical to the cold path. Spec-decode stays cold (parity with
        // the single-stage cache bypass).
        #[cfg(feature = "kv_coord")]
        let warm_prefix: usize = if !use_spec && self.kv_prefix_cache.enabled() {
            let fp = self.runner.fingerprint();
            match self.kv_prefix_cache.lookup_local(&prompt_ids, &fp) {
                Some((snap, plane_pulled)) => {
                    let matched = snap.past_seq_len;
                    let prefix32: Vec<i32> =
                        prompt_ids[..matched].iter().map(|&t| t as i32).collect();
                    // Same epoch the chain captured under: the head stashes the FULL prior sequence in
                    // the prefix cache under the token vector it broadcast CAPTURE with, so a matched
                    // prefix of that sequence hashes to the workers' capture epoch. A partial match
                    // hashes elsewhere ⇒ workers miss ⇒ verdict 0 ⇒ safe cold fallback below.
                    let epoch = crate::kv_coordination::synth_epoch(&prefix32);
                    let local_ok = self.runner.restore_kv(&snap).is_ok();
                    if local_ok && self.forward_restore_downstream(epoch) {
                        info!(
                            task = %task.task_id,
                            warm_prefix = matched,
                            prompt_len = prompt_ids.len(),
                            plane_pulled,
                            "multi-stage warm-resumed"
                        );
                        matched
                    } else {
                        warn!(task = %task.task_id, "multi-stage restore incomplete; cold reset");
                        self.runner.reset_kv();
                        if let Err(e) = self.block_on(send_reset(&downstream)) {
                            warn!(task = %task.task_id, "cold-fallback send_reset: {e}");
                            return Some(vec![(
                                task.task_id.clone(),
                                Chunk::error(
                                    task.task_id,
                                    format!("cold-fallback send_reset: {e}"),
                                ),
                            )]);
                        }
                        0
                    }
                }
                None => 0,
            }
        } else {
            0
        };
        #[cfg(not(feature = "kv_coord"))]
        let warm_prefix: usize = 0;

        // Spec-decode: unchanged burst path (seed_opt is guaranteed None here
        // — `use_spec` requires `seed_opt.is_none()`, so a resumed turn never
        // reaches this branch).
        if use_spec {
            let k = self.spec_decode_k.unwrap();
            info!(
                task = %task.task_id,
                draft_k = k,
                "using n-gram speculative decode (pipeline-parallel)"
            );
            // The whole answer lands on one chunk here, unlike the per-token
            // driver below.
            let max_new = one_shot_max_new(max_new, prompt_ids.len(), self.context_window);
            let result_tokens = match self.drive_generation_first_spec(
                &prompt_ids,
                max_new,
                k as usize,
                &sampling_cfg,
                &downstream,
            ) {
                Ok(g) => g,
                Err(e) => {
                    warn!(task = %task.task_id, "rank-0 spec-decode driver failed: {e}");
                    return Some(vec![(
                        task.task_id.clone(),
                        Chunk::error(
                            task.task_id,
                            format!("rank-0 spec-decode driver failed: {e}"),
                        ),
                    )]);
                }
            };

            // Issue-34 (§8): whole-chain KV capture so a forced move can
            // warm-resume this turn — see `capture_multi_stage`.
            #[cfg(feature = "kv_coord")]
            if self.kv_prefix_cache.enabled() && !result_tokens.is_empty() {
                let mut full_tokens: Vec<i32> = prompt_ids.iter().map(|&t| t as i32).collect();
                full_tokens.extend(result_tokens.iter().map(|&t| t as i32));
                self.capture_multi_stage(&downstream, &task.tenant, &task.task_id, &full_tokens);
            }

            let n_tokens = result_tokens.len() as u32;
            let Some(tokenizer) = self.tokenizer.as_ref() else {
                warn!("tokenizer disappeared mid-task");
                return Some(vec![(
                    task.task_id.clone(),
                    Chunk::error(task.task_id, "tokenizer disappeared mid-task".to_string()),
                )]);
            };
            let ids_u32: Vec<u32> = result_tokens.iter().map(|&i| i as u32).collect();
            let mut text = tokenizer
                .decode(&ids_u32, true)
                .unwrap_or_else(|_| String::new());
            if let Some(stripped) = text.strip_prefix(&task.prompt) {
                text = stripped.trim_start().to_string();
            }
            let elapsed = started.elapsed().as_secs_f64();
            info!(
                task = %task.task_id,
                tokens = n_tokens,
                elapsed_s = elapsed,
                tok_s = if elapsed > 0.0 { n_tokens as f64 / elapsed } else { 0.0 },
                rank = self.rank,
                total = self.total,
                "task done (rank-0 driver)"
            );
            let mut chunk = Chunk::final_marker(task.task_id.clone(), text);
            chunk.n_tokens = Some(n_tokens);
            chunk.prompt_tokens = Some(prompt_ids.len() as u32);
            chunk.token_ids = result_tokens;
            chunk.finish_reason = Some(finish_reason_for(n_tokens as usize, max_new, false));
            return Some(vec![(task.task_id.clone(), chunk)]);
        }

        // Non-spec path: PREFILL ONLY. The very last prompt token's sampled
        // reply becomes the first generated token, stashed in `active.next`
        // — `decode_step_sparse` emits it (and drives every token after) on
        // the following `step()` calls.
        let eos: Vec<i64> = self
            .runner
            .manifest
            .eos_token_ids
            .iter()
            .map(|&x| x as i64)
            .collect();
        let mut history: Vec<i64> = Vec::with_capacity(prompt_ids.len() + max_new);

        info!(
            prompt_len = prompt_ids.len(),
            warm_prefix, "prefill (token-by-token, distributed)"
        );
        // Streamed-prefill sync window: every N intermediate tokens go as a
        // blocking ForwardNoSample (which acks) instead of a one-way
        // ForwardPrefill. This bounds the number of un-acked frames in flight
        // so rank 0's single final recv can't exceed the transport frame-idle
        // ceiling on a very long prompt, and it surfaces a mid-prefill failure
        // within one window rather than only at the very end.
        const PREFILL_SYNC_EVERY: usize = 256;
        let mut token_back: i64 = -1;
        for (i, &t) in prompt_ids.iter().enumerate() {
            history.push(t);
            if i < warm_prefix {
                // KV already restored for this token; skip its forward but keep `history` growing so
                // `forward_one_token_first`'s `past_seq_len` stays correct. The prefix-cache `lookup`
                // guarantees `warm_prefix < prompt_ids.len()`, so a suffix token always follows.
                continue;
            }
            if i + 1 == prompt_ids.len() {
                // Last prompt token: a sampling Forward; the token it returns
                // is the first generated token. A best-effort grammar that
                // can't be masked is dropped: the step goes unmasked.
                best_effort.drop_unmaskable(&mut grammar);
                match self.forward_one_token_first(
                    &history,
                    &sampling_cfg,
                    &downstream,
                    true,
                    prefill_reply_deadline(),
                    grammar.as_mut(),
                ) {
                    Ok(t) => token_back = t,
                    Err(e) => {
                        return Some(vec![(
                            task.task_id.clone(),
                            Chunk::error(task.task_id, format!("prefill final step {i}: {e}")),
                        )]);
                    }
                }
            } else if (i + 1) % PREFILL_SYNC_EVERY == 0 {
                // Periodic blocking sync (discards the dummy Token(-1) ack).
                if let Err(e) = self.forward_one_token_first(
                    &history,
                    &sampling_cfg,
                    &downstream,
                    false,
                    prefill_reply_deadline(),
                    None,
                ) {
                    return Some(vec![(
                        task.task_id.clone(),
                        Chunk::error(task.task_id, format!("prefill sync step {i}: {e}")),
                    )]);
                }
            } else {
                // Intermediate prompt tokens stream one-way (no ack) so they
                // pipeline through the ranks — the compute overlaps instead of
                // one blocking round-trip each. See FrameKind::ForwardPrefill.
                if let Err(e) =
                    self.forward_prefill_step_first(&history, &sampling_cfg, &downstream)
                {
                    return Some(vec![(
                        task.task_id.clone(),
                        Chunk::error(task.task_id, format!("prefill stream step {i}: {e}")),
                    )]);
                }
            }
        }
        if token_back < 0 {
            // Non-empty prompt (guarded above) but the sampling forward never ran —
            // the deleted burst driver returned Err here; keep that contract.
            return Some(vec![(
                task.task_id.clone(),
                Chunk::error(task.task_id, "prefill produced no token"),
            )]);
        }
        let grammar_finished = match best_effort.commit(&mut grammar, token_back) {
            Ok(f) => f,
            Err(e) => {
                warn!(task = %task.task_id, error = %e, "structured output failed; task aborted");
                let id = task.task_id.clone();
                return Some(vec![(id.clone(), Chunk::error(id, e.to_string()))]);
            }
        };

        // SparseMoE EXCLUDES the EOS token: `active` is not set yet at this
        // point, so an EOS on the very first generated token can't route
        // through `finalize_sparse` — build the empty final inline (old
        // behavior: empty `generated` → 0-token final; capture skipped, same
        // as the old block's `!result_tokens.is_empty()` gate).
        if eos.contains(&token_back) {
            let mut chunk = Chunk::final_marker(task.task_id.clone(), "");
            chunk.n_tokens = Some(0);
            chunk.finish_reason = Some(finish_reason_for(0, max_new, false));
            return Some(vec![(task.task_id, chunk)]);
        }

        let (generated, emitted, resume_seed_len, seam_check) = match seed_opt.take() {
            Some(s) => (s.generated_u32, s.emitted, s.seed_len, Some(s.seed_text)),
            None => (Vec::with_capacity(max_new), 0usize, 0usize, None),
        };
        self.active = Some(SparseActive {
            id: task.task_id.clone(),
            downstream,
            cfg: sampling_cfg,
            eos,
            max_new,
            started,
            history,
            generated,
            emitted,
            seam_check,
            resume_seed_len,
            next: token_back,
            prompt_ids,
            tenant: task.tenant.clone(),
            grammar,
            grammar_finished,
            best_effort,
        });
        None
    }

    /// Emit one token from the in-flight task, or finalize when it ends.
    /// Adapted from `PipelineEngine::decode_step` with SparseMoE's EOS
    /// EXCLUSION (test BEFORE push, emit nothing for it) and history-based
    /// forward (`forward_one_token_first` derives `past_seq_len` from
    /// `history.len()`, not a separate `pos` counter).
    fn decode_step_sparse(&mut self) -> Vec<(TaskId, Chunk)> {
        let (id, next) = {
            let a = self.active.as_ref().unwrap();
            (a.id.clone(), a.next)
        };
        // SparseMoE EXCLUDES the EOS token (runner.rs, old decode loop): test
        // BEFORE push, emit nothing for it, finalize with what we have.
        let is_eos = self.active.as_ref().unwrap().eos.contains(&next);
        if is_eos {
            return self.finalize_sparse(true);
        }
        let next_u = next as u32;
        {
            let a = self.active.as_mut().unwrap();
            a.generated.push(next_u);
            a.history.push(next);
        }
        // A decode Err must NOT fall through as "" — utf8_safe_delta would
        // reset `emitted` to 0 and the next successful decode would re-emit
        // the whole turn (on a resumed turn: the forced prefix). Terminal
        // error chunk, same shape as the forward-failure arm below.
        let full = match self
            .tokenizer
            .as_ref()
            .unwrap()
            .decode(&self.active.as_ref().unwrap().generated, true)
        {
            Ok(t) => t,
            Err(e) => {
                warn!(task = %id, "mid-stream decode failed; surfacing error: {e}");
                self.active = None;
                return vec![(
                    id.clone(),
                    Chunk::error(id, format!("mid-stream decode failed: {e}")),
                )];
            }
        };
        let delta = {
            let a = self.active.as_mut().unwrap();
            // One-shot Option-B seam guard (mirror of the single-stage
            // divergence guard): `emitted` was seeded from decode(prefix)
            // alone, and a BPE merge across the seam can make the growing
            // decode render those bytes differently — a blind byte-offset
            // then re-emits prefix bytes or garbles the seam. Diverged ⇒
            // warn and drop this step's delta (cursor jumps to the current
            // end); later tokens stream normally.
            if let Some(seed) = a.seam_check.take() {
                if !full.as_bytes().starts_with(seed.as_bytes()) {
                    warn!(task = %a.id, "resume seam diverged; re-anchoring (seam delta dropped)");
                    a.emitted = full.len();
                }
            }
            utf8_safe_delta(&full, &mut a.emitted)
        };
        let mut token_chunk = Chunk::token(id.clone(), next, delta);
        token_chunk.n_tokens = Some(1);
        // Splicer poison bypass (id-less chunks read as resume-ineligible): token_id==0 with empty token_ids
        // reads as id-less; stamp the single id explicitly.
        token_chunk.token_ids = vec![next];
        {
            // First new token: the prompt count rides it too.
            let a = self.active.as_ref().unwrap();
            if a.generated.len() == a.resume_seed_len + 1 {
                token_chunk.prompt_tokens = Some(a.prompt_ids.len() as u32);
            }
        }
        let (gen_new, max_new, grammar_finished) = {
            let a = self.active.as_ref().unwrap();
            (
                a.generated.len() - a.resume_seed_len,
                a.max_new,
                a.grammar_finished,
            )
        };
        if gen_new >= max_new || grammar_finished {
            let mut out = vec![(id, token_chunk)];
            out.extend(self.finalize_sparse(true));
            return out;
        }
        let downstream = self.active.as_ref().unwrap().downstream.clone();
        let cfg = self.active.as_ref().unwrap().cfg.clone();
        // Take, not clone: a per-token clone of the growing history is O(n^2)
        // memcpy over the turn. forward only reads the slice; put it back on
        // success (the Err arm drops the whole slot, history with it).
        let history = std::mem::take(&mut self.active.as_mut().unwrap().history);
        let a = self.active.as_mut().unwrap();
        let mut gm = a.grammar.take();
        // A best-effort grammar that can't be masked is dropped: the step
        // goes unmasked.
        a.best_effort.drop_unmaskable(&mut gm);
        match self.forward_one_token_first(
            &history,
            &cfg,
            &downstream,
            true,
            decode_reply_deadline(),
            gm.as_mut(),
        ) {
            Ok(tok_back) => {
                let a = self.active.as_mut().unwrap();
                let committed = a.best_effort.commit(&mut gm, tok_back);
                a.history = history;
                a.next = tok_back;
                a.grammar = gm;
                match committed {
                    Ok(finished) => {
                        a.grammar_finished = finished;
                        vec![(id, token_chunk)]
                    }
                    Err(e) => {
                        warn!(task = %id, error = %e, "structured output failed; task aborted");
                        self.active = None;
                        vec![
                            (id.clone(), token_chunk),
                            (id.clone(), Chunk::error(id, e.to_string())),
                        ]
                    }
                }
            }
            Err(e) => {
                // A mid-decode forward failure is the chain-death signal
                // Option B splices on. Emitting a final marker here would trip the
                // scheduler's saw_final latch and permanently block the resume —
                // surface an ERROR chunk instead (deliberate divergence from
                // PipelineEngine's partial-final, which predates Option B). No
                // capture; clear the slot.
                warn!(task = %id, "decode forward failed; surfacing error for resume: {e}");
                self.active = None;
                vec![
                    (id.clone(), token_chunk),
                    (
                        id.clone(),
                        Chunk::error(id, format!("decode forward failed: {e}")),
                    ),
                ]
            }
        }
    }

    /// Issue-34 Task 1.3 (§8): best-effort whole-chain KV capture of a
    /// completed turn. The head snapshots its own slice, mints
    /// E = synth_epoch(covered prefix), broadcasts CAPTURE(E, tokens)
    /// downstream (each stage snapshots under E and acks up — one head-side
    /// ack means every stage captured), then seeds its prefix cache so a
    /// later NEGOTIATE maps the prefix → E. Best-effort: any error skips the
    /// cache (warm-pull degrades to cold) and never affects the served
    /// output. Shared by the spec-decode burst path and the streamed
    /// finalize — they previously carried verbatim ~90-line copies, and the
    /// duplicated timeout arm is exactly where a rebase misgraft landed once.
    #[cfg(feature = "kv_coord")]
    fn capture_multi_stage(
        &mut self,
        downstream: &Arc<TokioMutex<ActivationClient>>,
        tenant: &str,
        task_id: &TaskId,
        full_tokens: &[i32],
    ) {
        // Snapshot FIRST and key the epoch over `full_tokens[..depth]` — the
        // prefix the KV actually covers. The length-capped streamed path
        // pushes its final sampled token without ever feeding it, so the
        // turn's token vector can run one LONGER than the KV (an
        // EOS-terminated turn — whose un-pushed token is the un-fed EOS —
        // lands exactly equal): an epoch over the full vector then never
        // matches a later NEGOTIATE's offer epoch (computed over
        // `tokens[..past_seq_len]`) and every worker GET answers `get_none`.
        // Mirrors the OvMoe multi-stage site.
        match self.runner.snapshot_kv() {
            Ok(snap) => {
                let depth = snap.past_seq_len;
                if depth >= 1 && depth <= full_tokens.len() {
                    let captured: Vec<i32> = full_tokens[..depth].to_vec();
                    let epoch = crate::kv_coordination::synth_epoch(&captured);
                    // Bounded: an older peer that meets CaptureV2 errors WITHOUT
                    // acking, and the only ceiling otherwise is the transport
                    // frame-idle default — reached before this turn's terminal
                    // chunk is returned (the burst path's whole output, the
                    // streamed path's final marker; token chunks already went
                    // out). Timeout ⇒ capture skipped, the turn still completes
                    // (the connection is dropped, so the NEXT turn on this
                    // chain pays the reconnect).
                    let acked = self.block_on(async {
                        match tokio::time::timeout(CAPTURE_ACK_TIMEOUT, async {
                            send_capture(downstream, epoch, &captured, tenant)
                                .await
                                .map_err(|e| format!("send_capture: {e}"))?;
                            match crate::dist::recv_kind_client_noting(
                                downstream,
                                Some(&self.stage_masks.latch),
                            )
                            .await
                            {
                                Ok(Some(FrameKind::CaptureAck)) => {
                                    recv_capture_ack_body_client(downstream)
                                        .await
                                        .map(|_| ())
                                        .map_err(|e| format!("recv_capture_ack: {e}"))
                                }
                                Ok(Some(other)) => {
                                    Err(format!("expected CaptureAck, got {other:?}"))
                                }
                                Ok(None) => Err("downstream closed during capture".to_string()),
                                Err(e) => Err(format!("recv_kind (capture): {e}")),
                            }
                        })
                        .await
                        {
                            Ok(r) => r,
                            Err(_) => {
                                // Same hazard recv_token_reply drops the socket for: the
                                // peer is usually alive and its CaptureAck (no sequence
                                // number) lands after we stopped waiting — a reused
                                // connection hands it to the NEXT exchange as its reply.
                                downstream.lock().await.close().await;
                                Err(format!(
                                    "capture ack timed out after {CAPTURE_ACK_TIMEOUT:?}; \
                                     connection dropped to avoid reading the late ack as \
                                     the next exchange's reply"
                                ))
                            }
                        }
                    });
                    match acked {
                        Ok(()) => {
                            let fp = self.runner.fingerprint();
                            let prompt64: Vec<i64> =
                                captured.iter().map(|&t| i64::from(t)).collect();
                            // Mirror into the holder cache so a busy engine still
                            // serves this prefix.
                            self.kv_share
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .prefix
                                .insert(prompt64.clone(), &fp, snap.clone());
                            self.kv_prefix_cache.insert(prompt64, &fp, snap);
                        }
                        Err(e) => warn!(task = %task_id, "kv multi-stage capture skipped: {e}"),
                    }
                } else {
                    warn!(task = %task_id, depth, full_len = full_tokens.len(),
                        "kv capture skipped: KV depth outside token range");
                }
            }
            Err(e) => warn!(task = %task_id, "kv capture: snapshot_kv failed: {e}"),
        }
    }

    /// Finalize the in-flight task: best-effort whole-chain KV capture (so a
    /// forced move can warm-resume this turn), then the empty final marker.
    /// `capture` lets a caller skip the KV round-trip on an already-dead
    /// chain (mirrors `PipelineEngine::finalize_pipeline`'s `cache` flag);
    /// every current call site passes `true`.
    fn finalize_sparse(&mut self, capture: bool) -> Vec<(TaskId, Chunk)> {
        let Some(a) = self.active.take() else {
            return Vec::new();
        };
        let n_new = (a.generated.len() - a.resume_seed_len) as u32;
        // §4.3.3: the capture key is prompt_ids ++ NEW tokens — `a.prompt_ids`
        // already contains the appended resume prefix, so slicing `generated`
        // at `resume_seed_len` prevents double-counting it. Capture mechanics
        // in `capture_multi_stage`.
        #[cfg_attr(not(feature = "kv_coord"), allow(unused_variables))]
        let should_capture = capture && n_new > 0;
        #[cfg(feature = "kv_coord")]
        if should_capture && self.kv_prefix_cache.enabled() {
            let mut full_tokens: Vec<i32> = a.prompt_ids.iter().map(|&t| t as i32).collect();
            full_tokens.extend(a.generated[a.resume_seed_len..].iter().map(|&t| t as i32));
            self.capture_multi_stage(&a.downstream, &a.tenant, &a.id, &full_tokens);
        }
        let elapsed = a.started.elapsed().as_secs_f64();
        info!(task = %a.id, tokens = n_new, elapsed_s = elapsed,
            tok_s = if elapsed > 0.0 { f64::from(n_new) / elapsed } else { 0.0 },
            rank = self.rank, total = self.total, "task done (rank-0 driver, streamed)");
        let mut chunk = Chunk::final_marker(a.id.clone(), "");
        chunk.n_tokens = Some(0);
        // Prompt as fed (resume ids included), as the first token reports it.
        chunk.prompt_tokens = Some(a.prompt_ids.len() as u32);
        chunk.finish_reason = Some(finish_reason_for(
            n_new as usize,
            a.max_new,
            a.grammar_finished,
        ));
        vec![(a.id, chunk)]
    }

    /// Rank-0 streamed-prefill step: embed + run my shells on the most
    /// recently appended history token, then fire the hidden downstream as a
    /// one-way `ForwardPrefill` and return WITHOUT waiting for a reply. Used
    /// for every prompt token except the last, so the prompt pipelines through
    /// the ranks instead of one blocking round-trip per token.
    fn forward_prefill_step_first(
        &mut self,
        history: &[i64],
        cfg: &crate::sampling::SamplingConfig,
        downstream: &Arc<TokioMutex<ActivationClient>>,
    ) -> Result<(), String> {
        let hidden = self.runner.manifest.hidden_size as usize;
        let past_seq_len: u32 = history
            .len()
            .checked_sub(1)
            .ok_or_else(|| "forward_prefill_step_first: empty history".to_string())?
            as u32;
        let last_id = *history
            .last()
            .ok_or_else(|| "forward_prefill_step_first: empty history".to_string())?;
        let h_tail = self
            .runner
            .forward_layer0_step(last_id)
            .map_err(|e| format!("layer0_step: {e}"))?;
        let h_after_shells = self
            .runner
            .forward_shells(&h_tail, &[1, 1, hidden], past_seq_len as usize)
            .map_err(|e| format!("forward_shells: {e}"))?;
        self.block_on(send_forward_prefill(
            downstream,
            past_seq_len,
            cfg,
            &h_after_shells,
            [1, 1, hidden as u32],
        ))
        .map_err(|e| format!("send_forward_prefill: {e}"))
    }

    /// Body of the `ForwardPrefill` frame handler (extracted so the caller can
    /// latch a fatal disconnect on any error — a one-way frame has no ack path,
    /// so a recoverable failure would silently skip a KV slot). Advances KV for
    /// the streamed prompt token; mid ranks relay it downstream one-way, the
    /// last rank stops here (no head / sample / record).
    fn handle_forward_prefill(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<Arc<TokioMutex<ActivationClient>>>,
    ) -> Result<(), String> {
        let (past_seq_len, sampling_cfg, _push_history, hidden_f32, in_shape) = self
            .block_on(recv_forward_body_server(upstream))
            .map_err(|e| format!("recv_forward(prefill): {e}"))?;
        let hidden = self.runner.manifest.hidden_size as usize;
        if in_shape[0] != 1 || in_shape[1] != 1 || in_shape[2] as usize != hidden {
            return Err(format!(
                "prefill shape unexpected {:?} vs hidden {}",
                in_shape, hidden
            ));
        }
        self.maybe_rewind_to(past_seq_len as usize);
        let h_after = self
            .runner
            .forward_shells(&hidden_f32, &[1, 1, hidden], past_seq_len as usize)
            .map_err(|e| format!("forward_shells(prefill): {e}"))?;
        if !self.is_last() {
            let down = downstream.ok_or_else(|| "mid rank missing downstream".to_string())?;
            self.block_on(send_forward_prefill(
                &down,
                past_seq_len,
                &sampling_cfg,
                &h_after,
                [1, 1, hidden as u32],
            ))
            .map_err(|e| format!("relay forward_prefill: {e}"))?;
        }
        Ok(())
    }

    /// Run one (prefill or decode) step on rank 0: embed via layer 0,
    /// run my shells, send hidden state downstream, receive the
    /// sampled token back along the same socket. `sample_back = false`
    /// sends ForwardNoSample (prefill-intermediate): downstream state
    /// still advances, but the last rank skips head/sample/record and
    /// acks with a dummy Token(-1).
    fn forward_one_token_first(
        &mut self,
        history: &[i64],
        cfg: &crate::sampling::SamplingConfig,
        downstream: &Arc<TokioMutex<ActivationClient>>,
        sample_back: bool,
        reply_deadline: std::time::Duration,
        grammar: Option<&mut GrammarMask>,
    ) -> Result<i64, String> {
        let hidden = self.runner.manifest.hidden_size as usize;
        let past_seq_len: u32 = history
            .len()
            .checked_sub(1)
            .ok_or_else(|| "forward_one_token_first: empty history".to_string())?
            as u32;
        // Structured output: this step's mask, computed before any KV moves.
        let masked = match grammar {
            Some(gm) => Some(stage_mask_cols(
                &mut self.stage_masks,
                &self.grammar,
                gm,
                1,
            )?),
            None => None,
        };

        // Layer 0 (stateful) on the most recently appended token.
        // The history grows by one each prefill/decode step, so each
        // step advances the layer-0 KV cache by exactly one slot.
        let last_id = *history
            .last()
            .ok_or_else(|| "forward_one_token_first: empty history".to_string())?;
        let h_tail = self
            .runner
            .forward_layer0_step(last_id)
            .map_err(|e| format!("layer0_step: {e}"))?;
        let h_after_shells = self
            .runner
            .forward_shells(&h_tail, &[1, 1, hidden], past_seq_len as usize)
            .map_err(|e| format!("forward_shells: {e}"))?;

        // Send hidden downstream and wait for token to come back.
        let wire_t0 = Instant::now();
        if let Some((cols, tag)) = masked {
            return self.block_on(masked_forward_exchange(
                downstream,
                &self.stage_masks,
                past_seq_len,
                cfg,
                &h_after_shells,
                [1, 1, hidden as u32],
                &cols,
                tag,
                reply_deadline,
                &self.mask_send,
                self.mask_evidence,
            ));
        }
        let result = self.block_on(async {
            if sample_back {
                send_forward(
                    downstream,
                    past_seq_len,
                    cfg,
                    &h_after_shells,
                    [1, 1, hidden as u32],
                    // K2.6 keeps its rep-penalty behaviour: every SAMPLED token is kept.
                    true,
                )
                .await
                .map_err(|e| format!("send_forward: {e}"))?;
            } else {
                send_forward_nosample(
                    downstream,
                    past_seq_len,
                    cfg,
                    &h_after_shells,
                    [1, 1, hidden as u32],
                )
                .await
                .map_err(|e| format!("send_forward_nosample: {e}"))?;
            }
            let send_done_us = wire_t0.elapsed().as_micros() as u64;
            // BOUNDED reply wait (closes the connection on elapse — the late
            // Token would otherwise pair with the next request). See
            // `decode_reply_deadline` for why a dead peer never errors here.
            let token = crate::dist::recv_token_reply_with(
                downstream,
                reply_deadline,
                Some(&self.stage_masks.latch),
            )
            .await?;
            Ok((token, send_done_us))
        });
        match result {
            Ok((token, send_done_us)) => {
                let total_wire_us = wire_t0.elapsed().as_micros() as u64;
                info!(
                    stage = "rank0_wire",
                    send_done_us,
                    total_wire_us,
                    downstream_compute_us = total_wire_us.saturating_sub(send_done_us),
                    "stage_timing"
                );
                Ok(token)
            }
            Err(e) => {
                // A failed step: the next masked frame goes full.
                self.mask_send.clear();
                Err(e)
            }
        }
    }

    /// Pipeline-parallel speculative-decode driver on rank 0. Mirrors
    /// [`crate::runner::Runner::generate_speculative`] but issues
    /// `FrameKind::ForwardBatch` for each verify round so K positions
    /// fit in one wire round-trip instead of K round-trips.
    ///
    /// Greedy-only by construction — temperature > 0 would change the
    /// distribution under greedy acceptance; callers must dispatch the
    /// non-greedy path to the streamed prefill loop in
    /// `begin_generation_sparse` instead.
    fn drive_generation_first_spec(
        &mut self,
        prompt_ids: &[i64],
        max_new: usize,
        draft_k: usize,
        cfg: &crate::sampling::SamplingConfig,
        downstream: &Arc<TokioMutex<ActivationClient>>,
    ) -> Result<Vec<i64>, String> {
        let mut draft = crate::ngram_draft::Draft::new().with_draft_k(draft_k);
        // Reset state on both ends. Rank-0's runner.reset_kv was
        // already called by the caller (step_first sends Reset
        // downstream and clears its own KV); we just need draft reset.
        draft.reset();

        let eos: Vec<i64> = self
            .runner
            .manifest
            .eos_token_ids
            .iter()
            .map(|&x| x as i64)
            .collect();
        let mut history: Vec<i64> = Vec::with_capacity(prompt_ids.len() + max_new);
        let mut generated: Vec<i64> = Vec::with_capacity(max_new);

        // Prefill: same shape as the non-spec driver — one Forward per
        // prompt token. Keeps the wire payload narrow during prefill
        // (no draft model is consulted until decode begins).
        info!(
            prompt_len = prompt_ids.len(),
            "spec: prefill (token-by-token, distributed)"
        );
        for (i, &t) in prompt_ids.iter().enumerate() {
            history.push(t);
            // Same as the non-spec driver: only the LAST prompt step
            // samples; intermediates go as ForwardNoSample so their
            // discarded tokens never pollute the last rank's history.
            let token_back = self
                .forward_one_token_first(
                    &history,
                    cfg,
                    downstream,
                    i + 1 == prompt_ids.len(),
                    prefill_reply_deadline(),
                    None,
                )
                .map_err(|e| format!("spec prefill step {i}: {e}"))?;
            if i + 1 == prompt_ids.len() {
                if eos.contains(&token_back) {
                    return Ok(generated);
                }
                generated.push(token_back);
                history.push(token_back);
                draft.warm_with_prompt(prompt_ids);
                draft.append(token_back);
            }
            let _ = token_back;
        }

        let mut n_rounds: u32 = 0;
        let mut n_drafts_total: u32 = 0;
        let mut n_accepted_total: u32 = 0;

        while generated.len() < max_new {
            let budget = max_new - generated.len();
            let mut drafts = draft.propose();
            if drafts.len() > budget {
                drafts.truncate(budget);
            }

            // No proposal → fall back to one standard forward step.
            if drafts.is_empty() {
                let token_back = self
                    .forward_one_token_first(
                        &history,
                        cfg,
                        downstream,
                        true,
                        decode_reply_deadline(),
                        None,
                    )
                    .map_err(|e| format!("spec fallback step: {e}"))?;
                if eos.contains(&token_back) {
                    break;
                }
                history.push(token_back);
                generated.push(token_back);
                draft.append(token_back);
                continue;
            }

            n_rounds += 1;
            n_drafts_total += drafts.len() as u32;

            // Run K verify forwards as ONE wire round-trip.
            // Each forward conditions on history+drafts[0..i] and
            // produces the target's prediction for position i.
            // past_seq_len_start = history.len() - 1 BEFORE appending
            // any draft (matches the single-token path's convention:
            // forward_one_token_first uses past_seq_len = history.len()-1
            // because it embeds the LAST history token).
            let target_samples = self
                .forward_batch_first(&drafts, &mut history, cfg, downstream)
                .map_err(|e| format!("spec batch verify (round {n_rounds}): {e}"))?;
            // Acceptance: longest matching prefix.
            let accepted = crate::spec_decode::count_accepted(&drafts, &target_samples);
            n_accepted_total += accepted as u32;

            let bonus_forward_ran = accepted == drafts.len();
            let bonus: i64 = if !bonus_forward_ran {
                target_samples[accepted]
            } else {
                // All accepted: run one extra forward (the bonus) to
                // get the next round's prev_correction. Same as the
                // single-stage path; kept as a single-token Forward so
                // we don't introduce a 1-token ForwardBatch frame.
                self.forward_one_token_first(
                    &history,
                    cfg,
                    downstream,
                    true,
                    decode_reply_deadline(),
                    None,
                )
                .map_err(|e| format!("spec bonus forward (round {n_rounds}): {e}"))?
            };

            // Reconciliation: pop rejected drafts from history, then
            // rewind KV so the next round's past_seq_len_start matches
            // the rank-0 KV state.
            //
            // We defer to `spec_decode::reconcile_after_round` with
            // `pending_token_in_history=true`, the runner / pipeline-
            // parallel convention: history pre-pushes `first_gen`
            // before the K-loop and we append `bonus` AFTER the K-loop,
            // so the post-round trail between history.len() and KV
            // must be 1 (the bonus's pending slot, which the next
            // round's first forward will fill). The helper's contract
            // documents the same K-A-1 (partial) / 0 (all-accepted)
            // arithmetic this driver historically computed inline; see
            // fix/spec-decode-reconcile-off-by-one-043 for the
            // regression tests covering this path.
            let r = crate::spec_decode::reconcile_after_round(
                drafts.len(),
                accepted,
                bonus_forward_ran,
                true,
            );
            if r.history_pop > 0 {
                history.truncate(history.len() - r.history_pop);
            }
            if r.kv_rewind > 0 {
                self.runner.rewind_kv(r.kv_rewind);
            }

            let mut hit_eos = false;
            let mut bonus_pushed_to_history = false;
            for &t in drafts.iter().take(accepted) {
                if eos.contains(&t) {
                    hit_eos = true;
                    break;
                }
                generated.push(t);
                draft.append(t);
                if generated.len() >= max_new {
                    break;
                }
            }
            if !hit_eos && generated.len() < max_new {
                if eos.contains(&bonus) {
                    hit_eos = true;
                } else {
                    history.push(bonus);
                    draft.append(bonus);
                    generated.push(bonus);
                    bonus_pushed_to_history = true;
                }
            }

            // Debug invariant — same shape as the single-stage runner's
            // generate_speculative path. After this round's reconcile,
            // every layer's past_seq_len must trail history.len() by
            // exactly 1 when the bonus rode through (the next round's
            // first verify forward will fill its KV slot), and by 0
            // when we cut the round short (EOS hit or max_new saturated
            // before the bonus push). Strip from prod paths.
            //
            // The pipeline-parallel driver uses
            // `pending_token_in_history=true` in reconcile_after_round
            // for the same reason: history pre-pushes first_gen and
            // appends each round's bonus, both riding ahead of KV by
            // one slot. See fix/spec-decode-reconcile-off-by-one-043
            // for the regression tests that pin this convention.
            let expected_drift = if bonus_pushed_to_history { 1 } else { 0 };
            debug_assert!(
                self.runner.kv_invariant_holds(&history, expected_drift),
                "KV invariant broken in distributed spec-decode (expected drift {expected_drift})"
            );

            if hit_eos {
                break;
            }
        }

        info!(
            tokens = generated.len(),
            n_rounds,
            total_drafts = n_drafts_total,
            total_accepted = n_accepted_total,
            accept_rate = if n_drafts_total > 0 {
                n_accepted_total as f32 / n_drafts_total as f32
            } else {
                0.0
            },
            "spec_decode_pipeline done"
        );
        Ok(generated)
    }

    /// Run K verify forwards through the pipeline in one batched wire
    /// round-trip. Pushes the K drafted tokens into `history` as it
    /// runs each layer-0 + shell pass (so the next forward conditions
    /// on the drafted prefix). Returns the K target-sampled tokens (one
    /// per draft position) so the caller can run `count_accepted`.
    ///
    /// Note on KV: this method ADVANCES rank-0's KV by exactly K slots
    /// (one per layer-0 + shell step). The caller is responsible for
    /// `rewind_kv(rejected_count)` after running `count_accepted`.
    fn forward_batch_first(
        &mut self,
        drafts: &[i64],
        history: &mut Vec<i64>,
        cfg: &crate::sampling::SamplingConfig,
        downstream: &Arc<TokioMutex<ActivationClient>>,
    ) -> Result<Vec<i64>, String> {
        let hidden = self.runner.manifest.hidden_size as usize;
        let k = drafts.len();
        if k == 0 {
            return Err("forward_batch_first called with empty drafts".into());
        }
        let past_seq_len_start = history
            .len()
            .checked_sub(1)
            .ok_or_else(|| "forward_batch_first: empty history".to_string())?
            as u32;

        // Run K rank-0 (layer 0 + shells) forwards locally, gathering K
        // hidden rows. After this loop:
        // - history grew by K (drafted tokens pushed in order)
        // - runner's KV grew by K slots (layer 0 + every shell)
        let mut h_batch: Vec<f32> = Vec::with_capacity(k * hidden);
        for (i, &draft_tok) in drafts.iter().enumerate() {
            // last token currently in history is what layer 0 should
            // embed for THIS step. For step 0 it's the prior bonus /
            // first generated token; for step i>0 it's drafts[i-1]
            // because we pushed it on the previous iteration.
            let last_id = *history
                .last()
                .ok_or_else(|| "forward_batch_first: empty history mid-step".to_string())?;
            let past_seq_len = past_seq_len_start as usize + i;
            let h_tail = self
                .runner
                .forward_layer0_step(last_id)
                .map_err(|e| format!("layer0_step (batch {i}): {e}"))?;
            let h_after = self
                .runner
                .forward_shells(&h_tail, &[1, 1, hidden], past_seq_len)
                .map_err(|e| format!("forward_shells (batch {i}): {e}"))?;
            h_batch.extend_from_slice(&h_after);
            // Push the drafted token AFTER computing this step's
            // hidden (which conditions on the prior history). The next
            // iteration's layer 0 will embed `draft_tok`.
            history.push(draft_tok);
        }

        let wire_t0 = Instant::now();
        let result = self.block_on(async {
            send_forward_batch(
                downstream,
                past_seq_len_start,
                k as u32,
                cfg,
                &h_batch,
                [1, k as u32, hidden as u32],
            )
            .await
            .map_err(|e| format!("send_forward_batch: {e}"))?;
            let send_done_us = wire_t0.elapsed().as_micros() as u64;
            // BOUNDED like the single-token reply (and close on elapse for the
            // same late-pairing hazard) — a parked bridge leg never errors
            // this recv on its own; see `decode_reply_deadline`.
            match tokio::time::timeout(decode_reply_deadline(), async {
                match crate::dist::recv_kind_client_noting(
                    downstream,
                    Some(&self.stage_masks.latch),
                )
                .await
                {
                    Ok(Some(FrameKind::TokenBatch)) => {
                        let tokens = recv_token_batch_body_client(downstream)
                            .await
                            .map_err(|e| format!("recv_token_batch: {e}"))?;
                        Ok((tokens, send_done_us))
                    }
                    Ok(Some(other)) => {
                        Err(format!("unexpected frame after forward_batch: {other:?}"))
                    }
                    Ok(None) => Err("downstream closed during recv_kind (batch)".into()),
                    Err(e) => Err(format!("recv_kind (batch): {e}")),
                }
            })
            .await
            {
                Ok(r) => r,
                Err(_) => {
                    downstream.lock().await.close().await;
                    Err(format!(
                        "batch reply timeout after {:?}: downstream silent (dead peer?); \
                         connection dropped to avoid reading this reply as the next request's",
                        decode_reply_deadline()
                    ))
                }
            }
        });
        match result {
            Ok((tokens, send_done_us)) => {
                let total_wire_us = wire_t0.elapsed().as_micros() as u64;
                info!(
                    stage = "rank0_wire_batch",
                    k,
                    send_done_us,
                    total_wire_us,
                    downstream_compute_us = total_wire_us.saturating_sub(send_done_us),
                    "stage_timing"
                );
                if tokens.len() != k {
                    return Err(format!(
                        "forward_batch_first: expected {k} tokens back, got {}",
                        tokens.len()
                    ));
                }
                Ok(tokens)
            }
            Err(e) => Err(e),
        }
    }

    /// Worker step: process exactly one frame from upstream and emit
    /// its response (either FORWARD downstream + TOKEN back upstream
    /// for middle ranks, or TOKEN back upstream for the last rank).
    ///
    /// Returning an empty Vec is the worker's normal idle/done signal —
    /// the runner's `run_relay_loop` calls `step()` in a tight loop, so
    /// we sleep briefly on disconnect / error to avoid pegging a core
    /// while the runner is being torn down by the operator.
    fn step_worker(&mut self) -> Vec<(TaskId, Chunk)> {
        if self.peer_disconnected {
            if !relink_worker_step(
                &self.transport,
                &self.runtime_handle,
                self.rank,
                &self.mid_late,
            ) {
                return Vec::new();
            }
            self.peer_disconnected = false;
        }
        let upstream = match self.transport.upstream.clone() {
            Some(u) => u,
            None => {
                warn!("worker rank has no upstream peer");
                self.peer_disconnected = true;
                return Vec::new();
            }
        };
        self.frame_kind = None;
        let res = self.handle_one_frame(&upstream);
        let kind = self.frame_kind.take();
        match res {
            Ok(_) => Vec::new(),
            Err(e) => {
                warn!(rank = self.rank, "worker frame failed: {e}");
                // A failed step: the next masked frame downstream goes full.
                self.mask_send.clear();
                if latch_failed_frame(&self.transport, &self.runtime_handle, kind) {
                    self.peer_disconnected = true;
                } else {
                    // Don't hot-spin on a misbehaving peer.
                    std::thread::sleep(WORKER_BACKOFF);
                }
                Vec::new()
            }
        }
    }

    /// Issue-34 Task 1.3: snapshot THIS rank's KV slice and stash it under the head-assigned `epoch`
    /// for a later per-rank `GET`. Best-effort — a snapshot error logs + skips (the turn already
    /// served; warm-pull just loses this rank → consumer degrades to cold). Bounded by the prefix
    /// cache capacity; on overflow an arbitrary older capture is evicted.
    #[cfg(feature = "kv_coord")]
    fn capture_under_epoch(&mut self, tenant: &str, epoch: u64, tokens: Vec<i32>) {
        if !self.kv_prefix_cache.enabled() {
            // The CAPTURE handler acks upstream regardless, so a skip here is otherwise invisible:
            // the head believes every stage captured while this rank stored nothing and every
            // later GET for its slice answers `get_none`.
            warn!(
                rank = self.rank,
                epoch, "kv capture skipped: prefix cache disabled (capacity 0) — ack still sent"
            );
            return;
        }
        let snap = match self.runner.snapshot_kv() {
            Ok(s) => s,
            Err(e) => {
                warn!(
                    rank = self.rank,
                    epoch, "kv capture: snapshot_kv failed: {e}"
                );
                return;
            }
        };
        let cap = self.kv_prefix_cache.capacity().max(1);
        while self.kv_capture.len() >= cap && !self.kv_capture.contains_key(&epoch) {
            let Some(k) = self.kv_capture.keys().next().copied() else {
                break;
            };
            self.kv_capture.remove(&k);
        }
        // Mirror into the holder cache, bounded by the SAME `cap` as `kv_capture` above — else the
        // holder mirror grows one ~GiB snapshot per epoch forever while the engine's map stays bounded.
        {
            let mut g = self.kv_share.lock().unwrap_or_else(|e| e.into_inner());
            while g.captures.len() >= cap && !g.captures.contains_key(&epoch) {
                let Some(k) = g.captures.keys().next().copied() else {
                    break;
                };
                g.captures.remove(&k);
            }
            g.captures
                .insert(epoch, (tenant.to_string(), tokens.clone(), snap.clone()));
        }
        tracing::info!(target: "cascadia::kv", event = "kv_capture_stored",
            rank = self.rank, epoch, n_tokens = tokens.len(), past_seq_len = snap.past_seq_len);
        self.kv_capture
            .insert(epoch, (tenant.to_string(), tokens, snap));
    }

    /// Relay CAPTURE downstream (preserving the v1/v2 form via `tenant`), await its ack bounded,
    /// then ack upstream. The bound matters: an older peer that meets CaptureV2 errors WITHOUT
    /// acking, and an unbounded wait wedges this rank while it holds the downstream lock.
    #[cfg(feature = "kv_coord")]
    fn relay_capture_and_ack(
        &mut self,
        tenant: &str,
        epoch: u64,
        tokens: &[i32],
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
    ) -> Result<(), String> {
        if let Some(down) = downstream {
            self.block_on(async {
                match tokio::time::timeout(CAPTURE_ACK_TIMEOUT, async {
                    send_capture(down, epoch, tokens, tenant)
                        .await
                        .map_err(|e| format!("send_capture: {e}"))?;
                    match crate::dist::recv_kind_client_noting(down, Some(&self.mid_late)).await {
                        Ok(Some(FrameKind::CaptureAck)) => recv_capture_ack_body_client(down)
                            .await
                            .map(|_| ())
                            .map_err(|e| format!("recv_capture_ack: {e}")),
                        Ok(Some(other)) => {
                            Err(format!("expected CaptureAck downstream, got {other:?}"))
                        }
                        Ok(None) => Err("downstream closed during capture-ack".into()),
                        Err(e) => Err(format!("recv_kind (capture-ack): {e}")),
                    }
                })
                .await
                {
                    Ok(r) => r,
                    Err(_) => {
                        // Close on elapse — the late CaptureAck has no sequence number, so a
                        // reused connection would hand it to the next exchange as its reply.
                        down.lock().await.close().await;
                        Err(format!(
                            "capture relay ack timed out after {CAPTURE_ACK_TIMEOUT:?}; \
                             connection dropped to avoid reading the late ack as the next \
                             exchange's reply"
                        ))
                    }
                }
            })?;
        }
        self.block_on(send_capture_ack_upstream(upstream, epoch))
            .map_err(|e| format!("send_capture_ack: {e}"))
    }

    /// Issue-34 consume (§8): broadcast `RESTORE(epoch)` down the chain and return the all-or-nothing
    /// verdict (true ⇒ every downstream rank restored its slice). Used by the head admission trigger
    /// (`step_first`) and the plane's `apply_warm_resume`. `total <= 1` or no downstream ⇒ nothing to
    /// restore ⇒ true. Any transport error, a non-`RestoreAck` reply, or a verdict 0 ⇒ false ⇒ the
    /// caller cold-falls-back (never a partial/corrupt warm).
    #[cfg(feature = "kv_coord")]
    pub(crate) fn forward_restore_downstream(&mut self, epoch: u64) -> bool {
        if self.total <= 1 {
            return true;
        }
        let Some(down) = self.transport.downstream.clone() else {
            return true;
        };
        // One-shot: take the carried blob (if any) before the async send. Cross-chain, the
        // downstream rank's pulled slice was staged by `stash_downstream_rank`; same-chain there is
        // nothing stashed and a bare RESTORE restores the rank from its own capture. Logged either
        // way — a bare RESTORE and a never-stashed slice are otherwise indistinguishable.
        let carried = self.kv_downstream.remove(&epoch);
        // `frame` names what is actually SENT: an oversized blob degrades to a
        // bare RESTORE (deliberate clean cold), and logging carried=true alone
        // would claim a carry that never went out.
        let oversized = carried
            .as_ref()
            .is_some_and(|b| b.len() > crate::dist::MAX_RESTORE_BLOB_BYTES as usize);
        let frame = match (&carried, oversized) {
            (Some(_), false) => "carry",
            (Some(_), true) => "bare_oversized",
            (None, _) => "bare",
        };
        tracing::info!(target: "cascadia::kv", event = "kv_carry_send", epoch, frame,
            bytes = carried.as_ref().map_or(0, |b| b.len()),
            stashed_epochs = self.kv_downstream.len());
        let verdict = self.block_on(async {
            match &carried {
                Some(blob) if !oversized => send_restore_carry(&down, epoch, blob)
                    .await
                    .map_err(|e| format!("send_restore_carry: {e}"))?,
                // None, or an oversized blob (guards the u32 len field + the peer's recv alloc) ⇒
                // bare RESTORE ⇒ the moved-to tail misses the foreign epoch ⇒ deliberate clean cold.
                _ => send_restore(&down, epoch)
                    .await
                    .map_err(|e| format!("send_restore: {e}"))?,
            }
            // Bounded + close-on-timeout: RESTORE runs at admission, so an unbounded wait
            // here stalls every warm-hit request behind a silent downstream.
            recv_restore_verdict(&down, Some(&self.stage_masks.latch)).await
        });
        match verdict {
            Ok(v) => v,
            Err(e) => {
                warn!(rank = self.rank, epoch, "restore broadcast failed: {e}");
                false
            }
        }
    }

    fn handle_one_frame(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
    ) -> Result<(), String> {
        let downstream = self.transport.downstream.clone();
        let recv = self.block_on(recv_kind_server(upstream));
        let kind = match classify_worker_recv(recv, &mut self.upstream_seen) {
            WorkerRecv::Frame(k) => {
                self.frame_kind = Some(k);
                k
            }
            WorkerRecv::Closed => {
                // Clean upstream close — the driver finished its session.
                // Latch the flag so subsequent step()s back off without
                // re-entering the (now-doomed) recv loop.
                info!(rank = self.rank, "upstream closed cleanly; worker idling");
                self.peer_disconnected = true;
                return Ok(());
            }
            WorkerRecv::LinkLost(e) => {
                // Latch: the next step() drops both links and re-accepts
                // (TCP/UDS), or reports the link dead so the relay parks for a
                // re-attach (an injected link, #76).
                warn!(
                    rank = self.rank,
                    "worker upstream link lost: {e}; re-linking"
                );
                self.peer_disconnected = true;
                return Ok(());
            }
            WorkerRecv::Retry(e) => return Err(format!("recv_kind: {e}")),
        };
        match kind {
            FrameKind::Reset => {
                self.runner.reset_kv();
                // Last-rank sampling state belongs to this session;
                // also wipe it so the next prompt starts with empty
                // rep-penalty history + an unseeded RNG.
                self.last_rank_history.clear();
                self.last_rank_rng_seeded = false;
                self.mid_sampled = false;
                if let Some(down) = downstream.as_ref() {
                    self.block_on(forward_reset(down))
                        .map_err(|e| format!("forward_reset: {e}"))?;
                }
                Ok(())
            }
            FrameKind::ForwardPrefill => {
                // A streamed prefill frame is ONE-WAY (no ack), so a failure
                // here has no return path: left recoverable it would be
                // silently skipped, leaving a KV hole (wrong output for the
                // whole generation) or hanging rank 0's final recv. Make any
                // error fatal — latch peer_disconnected so the stage drops its
                // links and re-links, and rank 0's final Forward surfaces the failure
                // instead of the run completing with corrupt state.
                let res = self.handle_forward_prefill(upstream, downstream);
                if res.is_err() {
                    self.peer_disconnected = true;
                }
                res
            }
            k @ (FrameKind::Forward | FrameKind::ForwardNoSample) => {
                // ForwardNoSample (prefill-intermediate): identical body and
                // state advance, but the last rank skips head+sample+history
                // and acks with a dummy Token(-1) — keeps phantom prefill
                // samples out of the penalty history.
                let sample = matches!(k, FrameKind::Forward);
                let (past_seq_len, sampling_cfg, push_history, step) = self
                    .block_on(crate::dist::recv_forward_step_body_server(upstream))
                    .map_err(|e| format!("recv_forward: {e}"))?;
                let hidden = self.runner.manifest.hidden_size as usize;
                // Structured output: a masked step carries mask columns after
                // the hidden (sampling frames only).
                let (hidden_f32, in_shape, cols) =
                    step.split(hidden).inspect_err(|_| self.mask_recv.clear())?;
                if cols.is_some() && !sample {
                    self.mask_recv.clear();
                    return Err(format!("{k:?} frame carries a mask; only sampling frames may"));
                }
                // A repeat marker resolves here, before any layer runs; one
                // with no mask to repeat is answered at once.
                let cols = cols.map(|c| self.mask_recv.resolve(c));
                if let Some(c) = cols.as_ref().filter(|c| c.is_repeat()) {
                    return self
                        .block_on(crate::dist::send_mask_miss_upstream(upstream, c.tag(0)))
                        .map_err(|e| format!("send_token_ack (mask miss): {e}"));
                }
                // The mask-support probe: answered (the last rank) or passed
                // on (a middle) before any layer runs or any state moves.
                if let Some(c) = cols.as_ref().filter(|c| crate::dist::is_mask_probe(c)) {
                    let down = if self.is_last() {
                        None
                    } else {
                        Some(downstream.ok_or("mid rank missing downstream")?)
                    };
                    let budget =
                        crate::dist::mid_mask_budget(self.mask_probe_timeout, self.rank, self.total);
                    return self.block_on(crate::dist::answer_mask_probe(
                        upstream,
                        down.as_deref(),
                        c,
                        past_seq_len,
                        &sampling_cfg,
                        &hidden_f32,
                        push_history,
                        budget,
                        &self.mid_late,
                    ));
                }
                if in_shape[0] != 1 || in_shape[1] != 1 || in_shape[2] as usize != hidden {
                    return Err(format!(
                        "forward shape unexpected {:?} vs hidden {}",
                        in_shape, hidden
                    ));
                }
                // Self-rewind if the driver's past_seq_len is behind our
                // local KV (spec-decode rejection in the prior round —
                // see drive_generation_first_spec). The driver is the
                // source of truth for the accepted prefix length; the
                // worker trusts it and shrinks its KV before this
                // forward writes its slot. No-op when past_seq_len is
                // current (the normal non-spec path).
                self.maybe_rewind_to(past_seq_len as usize);
                let h_after = self
                    .runner
                    .forward_shells(&hidden_f32, &[1, 1, hidden], past_seq_len as usize)
                    .map_err(|e| format!("forward_shells: {e}"))?;

                if self.is_last() {
                    if !sample {
                        return self
                            .block_on(send_token_upstream(upstream, -1))
                            .map_err(|e| format!("send_token (nosample ack): {e}"));
                    }
                    // Run head, sample with the caller's config, send
                    // TOKEN upstream. The first Forward of a session
                    // seeds our RNG so deterministic seeds reproduce
                    // across runs.
                    let logits = self
                        .runner
                        .forward_head_last(&h_after, 1)
                        .map_err(|e| format!("forward_head: {e}"))?;
                    if !self.last_rank_rng_seeded {
                        self.last_rank_rng = crate::sampling::init_rng(sampling_cfg.seed);
                        self.last_rank_rng_seeded = true;
                    }
                    if let Some(cols) = cols.as_ref() {
                        let (token, tag) = masked_tail_reply(
                            &logits,
                            &mut self.last_rank_history,
                            &sampling_cfg,
                            &mut self.last_rank_rng,
                            cols,
                            0,
                            true,
                        );
                        return self
                            .block_on(crate::dist::send_token_ack_upstream(
                                upstream, token, tag, MASK_ACK,
                            ))
                            .map_err(|e| format!("send_token_ack: {e}"));
                    }
                    let token = crate::sampling::sample_unmasked(
                        &logits,
                        &self.last_rank_history,
                        &sampling_cfg,
                        &mut self.last_rank_rng,
                    );
                    self.last_rank_history.push(token);
                    self.block_on(send_token_upstream(upstream, token))
                        .map_err(|e| format!("send_token: {e}"))?;
                    Ok(())
                } else {
                    let down =
                        downstream.ok_or_else(|| "mid rank missing downstream".to_string())?;
                    // A masked step's wait here must end before the one upstream does,
                    // so an unacknowledged step reaches rank 0 as such: the head's
                    // budget for this step, shortened by this rank's place.
                    let mid_budget = mid_forward_budget(
                        &mut self.mid_sampled,
                        sample,
                        self.rank,
                        self.total,
                    );
                    if let Some(cols) = cols {
                        // Relay the mask; pass the reply up only as acknowledged
                        // by the stages below.
                        return self.block_on(async {
                            crate::dist::send_forward_step(
                                &down,
                                FrameKind::Forward,
                                past_seq_len,
                                &sampling_cfg,
                                &h_after,
                                [1, 1, hidden as u32],
                                push_history,
                                Some(&cols),
                                Some(&self.mask_send),
                            )
                            .await
                            .map_err(|e| format!("send_forward: {e}"))?;
                            crate::dist::relay_masked_token_reply(
                                upstream,
                                &down,
                                mid_budget,
                                cols.tag(0),
                                &self.mid_late,
                                Some(&self.mask_send),
                            )
                            .await
                        });
                    }
                    self.block_on(async {
                        if sample {
                            send_forward(
                                &down,
                                past_seq_len,
                                &sampling_cfg,
                                &h_after,
                                [1, 1, hidden as u32],
                                push_history,
                            )
                            .await
                            .map_err(|e| format!("send_forward: {e}"))?;
                        } else {
                            send_forward_nosample(
                                &down,
                                past_seq_len,
                                &sampling_cfg,
                                &h_after,
                                [1, 1, hidden as u32],
                            )
                            .await
                            .map_err(|e| format!("send_forward_nosample: {e}"))?;
                        }
                        let token =
                            crate::dist::recv_token_relay(&down, Some(&self.mid_late)).await?;
                        crate::dist::send_owed_late_ack(upstream, &self.mid_late)
                    .await
                    .map_err(|e| format!("relay late ack: {e}"))?;
                        send_token_upstream(upstream, token)
                            .await
                            .map_err(|e| format!("send_token: {e}"))
                    })?;
                    Ok(())
                }
            }
            FrameKind::ForwardBatch => self.handle_forward_batch_frame(upstream, downstream),
            FrameKind::Token | FrameKind::TokenAck | FrameKind::StreamTokensAck => Err(format!(
                "rank {} received unexpected TOKEN from upstream",
                self.rank
            )),
            FrameKind::TokenBatch => Err(format!(
                "rank {} received unexpected TOKEN_BATCH from upstream",
                self.rank
            )),
            FrameKind::ForwardBatchPrefill | FrameKind::ForwardBatchPrefillNoSample => {
                Err(format!(
                    "rank {} received ForwardBatchPrefill (Rust-shell prefill batching only)",
                    self.rank
                ))
            }
            FrameKind::RestorePrefix | FrameKind::CachePrefix => Err(format!(
                "rank {} received a KV-prefix-cache frame (glm5 pipeline engine only)",
                self.rank
            )),
            // Issue-34 Task 1.3 (§8): snapshot this stage's KV under the head-assigned epoch, propagate
            // CAPTURE downstream, and ack upstream only after the downstream ack (so the head's single
            // ack == every stage captured). Best-effort: capture failure degrades the consumer to cold.
            #[cfg(feature = "kv_coord")]
            FrameKind::Capture => {
                let (epoch, tokens) = self
                    .block_on(recv_capture_body_server(upstream))
                    .map_err(|e| format!("recv_capture: {e}"))?;
                self.capture_under_epoch("", epoch, tokens.clone());
                self.relay_capture_and_ack("", epoch, &tokens, upstream, downstream.as_ref())
            }
            // H.1a: CAPTURE carrying the head's turn tenant; the stash entry is tagged so `export`
            // confines it to that tenant. Relay preserves the v2 form downstream.
            FrameKind::ExpertDispatch | FrameKind::FusedExpertDispatch | FrameKind::ExpertResult => Err(format!(
                "pipeline stage received expert-parallel frame {kind:?} (that is an expert worker's frame)"
            )),
            FrameKind::StreamOpen
            | FrameKind::StreamDecode
            | FrameKind::StreamClose
            | FrameKind::StreamTokens
            | FrameKind::StreamFeed => Err(format!(
                "sparse-moe stage received multi-stream frame {kind:?} (only the staged pipeline engine serves streams)"
            )),
            #[cfg(feature = "kv_coord")]
            FrameKind::CaptureV2 => {
                let (epoch, tokens, tenant) = self
                    .block_on(recv_capture_v2_body_server(upstream))
                    .map_err(|e| format!("recv_capture_v2: {e}"))?;
                self.capture_under_epoch(&tenant, epoch, tokens.clone());
                self.relay_capture_and_ack(&tenant, epoch, &tokens, upstream, downstream.as_ref())
            }
            // Issue-34 consume (§8): restore THIS rank's KV from its own CAPTURE stash under `epoch`,
            // chain RESTORE downstream, then ack upstream with the all-or-nothing verdict (local && down).
            // Any miss ⇒ verdict 0 ⇒ the head cold-resets the whole chain (never a partial restore).
            #[cfg(feature = "kv_coord")]
            FrameKind::Restore => {
                let epoch = self
                    .block_on(recv_restore_body_server(upstream))
                    .map_err(|e| format!("recv_restore: {e}"))?;
                // Drain the plane mailbox FIRST — never `local_ok || self.drain_kv_handoff()`. A
                // cross-chain pull parks this rank's slice in the mailbox while the head may ALSO
                // hold a same-chain capture under the same epoch, so a trailing `||` short-circuits
                // the drain away: the rank warms from its own stale capture, the pulled slice is
                // never applied, and the verdict still reads true — a silent hollow warm that
                // nothing aborts. That exact bug shipped in three OV engines and cost a full cert
                // cycle (fixed in 07d9bf2 / a8fc4b4).
                //
                // Fallback is same-chain: restore from this rank's own capture stash. `.get`+clone
                // (not remove) — a repeat warm-resume over the same epoch may legitimately restore
                // again.
                let local_ok = if self.drain_kv_handoff(epoch) {
                    true
                } else {
                    match self.kv_capture.get(&epoch).cloned() {
                        Some((_ns, _toks, snap)) => self.runner.restore_kv(&snap).is_ok(),
                        None => false,
                    }
                };
                // Chain downstream unless we're the last rank. A transport error folds into verdict 0
                // (all-or-nothing) rather than aborting — the head still gets a definite NAK and cold-runs.
                let down_ok = if self.is_last() {
                    true
                } else if let Some(down) = downstream.as_ref() {
                    self.block_on(async {
                        send_restore(down, epoch)
                            .await
                            .map_err(|e| format!("send_restore: {e}"))?;
                        recv_restore_verdict(down, Some(&self.mid_late)).await
                    })
                    .unwrap_or_else(|e| {
                        warn!(
                            rank = self.rank,
                            epoch, "downstream restore chain failed: {e}"
                        );
                        false
                    })
                } else {
                    false
                };
                self.block_on(send_restore_ack_upstream(
                    upstream,
                    epoch,
                    u8::from(local_ok && down_ok),
                ))
                .map_err(|e| format!("send_restore_ack: {e}"))?;
                Ok(())
            }
            #[cfg(not(feature = "kv_coord"))]
            FrameKind::Capture | FrameKind::CaptureV2 => Err(format!(
                "rank {} received CAPTURE but kv_coord is not built",
                self.rank
            )),
            #[cfg(not(feature = "kv_coord"))]
            FrameKind::Restore => Err(format!(
                "rank {} received RESTORE but kv_coord is not built",
                self.rank
            )),
            FrameKind::CaptureAck => Err(format!(
                "rank {} received unexpected CAPTURE_ACK from upstream",
                self.rank
            )),
            FrameKind::RestoreAck => Err(format!(
                "rank {} received unexpected RESTORE_ACK from upstream",
                self.rank
            )),
            // Issue-34 cross-chain carried-slice restore: the moved-to head pulled THIS rank's
            // slice from the prior chain and ships it inline (this rank has no local capture for a
            // foreign chain's epoch). Apply, then relay a bare RESTORE downstream and ack the
            // all-or-nothing verdict. Only the FIRST downstream rank ever receives a carry frame
            // today — the head's stash rejects a second rank's blob on epoch collision, so a
            // 3+-stage cross-chain move deliberately degrades to a clean cold (see
            // `stash_downstream_rank`). Mirror of the OvMoe handler.
            #[cfg(feature = "kv_coord")]
            FrameKind::RestoreCarry => {
                let (epoch, blob) = self
                    .block_on(recv_restore_carry_body_server(upstream))
                    .map_err(|e| format!("recv_restore_carry: {e}"))?;
                // Differentiate the two failure classes: wire corruption
                // (decode) vs an apply failure (restore) — this is the one
                // path where the blob crossed chains, so shape/version skew
                // is the most likely and the least diagnosable.
                let (local_ok, fail) = match crate::kv_coordination::blob_decode(&blob) {
                    Some(snap) => match self.runner.restore_kv(&snap) {
                        Ok(()) => (true, String::new()),
                        Err(e) => (false, format!("restore: {e:?}")),
                    },
                    None => (false, "decode".to_string()),
                };
                tracing::info!(target: "cascadia::kv", event = "sparse_tail_restore_carried",
                    rank = self.rank, epoch, ok = local_ok, blob_len = blob.len(),
                    reason = %fail);
                let down_ok = if let Some(down) = downstream.as_ref() {
                    self.block_on(async {
                        send_restore(down, epoch)
                            .await
                            .map_err(|e| format!("send_restore: {e}"))?;
                        recv_restore_verdict(down, Some(&self.mid_late)).await
                    })
                    .unwrap_or_else(|e| {
                        // Verdict-0 cold fallback is the designed outcome, but the
                        // CAUSE must not vanish — mirror the OvMoe handler's warn.
                        warn!(
                            rank = self.rank,
                            epoch, "downstream restore chain failed: {e}"
                        );
                        false
                    })
                } else {
                    // No downstream socket: verdict-true only when this genuinely
                    // IS the last rank — mirror of the OvMoe handler, so the two
                    // never disagree on the all-or-nothing verdict.
                    self.is_last()
                };
                self.block_on(send_restore_ack_upstream(
                    upstream,
                    epoch,
                    u8::from(local_ok && down_ok),
                ))
                .map_err(|e| format!("send_restore_ack: {e}"))?;
                Ok(())
            }
            #[cfg(not(feature = "kv_coord"))]
            FrameKind::RestoreCarry => Err(format!(
                "rank {} received RESTORE_CARRY but kv_coord is not built",
                self.rank
            )),
        }
    }

    /// Worker-side ForwardBatch handler. Drives K sequential shell
    /// forwards over the K hidden rows received in one frame, then
    /// either runs head+sample × K on the last rank (TokenBatch back
    /// upstream) or relays the K hiddens downstream and waits for a
    /// TokenBatch to forward upstream on a mid rank.
    ///
    /// The wire savings vs K separate Forward frames is one round-trip
    /// of latency per K verifies. At a measured 22 ms cross-host RTT,
    /// K=8 saves ~7 round-trips per spec-decode round (~154 ms). The
    /// per-token shell compute is unchanged — `shell_forward_decode_int4`
    /// still only accepts seq=1, so this is a wire-batching unlock, not
    /// a kernel-batching one.
    fn handle_forward_batch_frame(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<Arc<TokioMutex<ActivationClient>>>,
    ) -> Result<(), String> {
        let (past_seq_len_start, batch_count, sampling_cfg, hidden_f32, in_shape) = self
            .block_on(recv_forward_batch_body_server(upstream))
            .map_err(|e| format!("recv_forward_batch: {e}"))?;
        let hidden = self.runner.manifest.hidden_size as usize;
        if in_shape[0] != 1 || in_shape[1] != batch_count || in_shape[2] as usize != hidden {
            return Err(format!(
                "forward_batch shape unexpected {:?} (expected [1, {batch_count}, {hidden}])",
                in_shape
            ));
        }
        let k = batch_count as usize;

        // Self-rewind if the driver's past_seq_len_start is behind our
        // local KV (spec-decode rejection in the prior round). Trusting
        // the driver here lets us skip a dedicated RewindBatch frame.
        self.maybe_rewind_to(past_seq_len_start as usize);

        // Run K sequential shell forwards. Each forward consumes one
        // hidden row and advances the per-layer KV cache by 1 slot.
        // We accumulate the per-position post-shell hidden states so
        // mid-ranks can relay them downstream as a single ForwardBatch.
        let mut h_post_batch: Vec<f32> = if !self.is_last() {
            Vec::with_capacity(k * hidden)
        } else {
            Vec::new()
        };
        let mut tokens_out: Vec<i64> = Vec::with_capacity(k);

        // Last-rank-only: lazily seed RNG from the FIRST forward batch's
        // sampling config.
        if self.is_last() && !self.last_rank_rng_seeded {
            self.last_rank_rng = crate::sampling::init_rng(sampling_cfg.seed);
            self.last_rank_rng_seeded = true;
        }

        for i in 0..k {
            let h_row = &hidden_f32[i * hidden..(i + 1) * hidden];
            let past_seq_len = past_seq_len_start as usize + i;
            let h_after = self
                .runner
                .forward_shells(h_row, &[1, 1, hidden], past_seq_len)
                .map_err(|e| format!("forward_shells (batch step {i}): {e}"))?;
            if self.is_last() {
                let logits = self
                    .runner
                    .forward_head_last(&h_after, 1)
                    .map_err(|e| format!("forward_head (batch step {i}): {e}"))?;
                let token = crate::sampling::sample_unmasked(
                    &logits,
                    &self.last_rank_history,
                    &sampling_cfg,
                    &mut self.last_rank_rng,
                );
                // Mirror the existing per-token Forward path: push into
                // last_rank_history so the rep-penalty window includes
                // this token in subsequent forwards. The caller is
                // responsible for any rewind on rejection — the worker
                // does not know which drafts were accepted.
                self.last_rank_history.push(token);
                tokens_out.push(token);
            } else {
                h_post_batch.extend_from_slice(&h_after);
            }
        }

        if self.is_last() {
            self.block_on(send_token_batch_upstream(upstream, &tokens_out))
                .map_err(|e| format!("send_token_batch: {e}"))?;
            Ok(())
        } else {
            let down = downstream.ok_or_else(|| "mid rank missing downstream".to_string())?;
            self.block_on(async {
                send_forward_batch(
                    &down,
                    past_seq_len_start,
                    batch_count,
                    &sampling_cfg,
                    &h_post_batch,
                    [1, batch_count, hidden as u32],
                )
                .await
                .map_err(|e| format!("send_forward_batch: {e}"))?;
                let tokens =
                    match crate::dist::recv_kind_client_noting(&down, Some(&self.mid_late)).await {
                        Ok(Some(FrameKind::TokenBatch)) => recv_token_batch_body_client(&down)
                            .await
                            .map_err(|e| format!("recv_token_batch: {e}"))?,
                        Ok(Some(other)) => {
                            return Err(format!(
                                "unexpected mid-rank frame after ForwardBatch: {other:?}"
                            ));
                        }
                        Ok(None) => return Err("downstream closed mid-batch".into()),
                        Err(e) => return Err(format!("recv_kind (batch): {e}")),
                    };
                send_token_batch_upstream(upstream, &tokens)
                    .await
                    .map_err(|e| format!("send_token_batch (relay): {e}"))
            })?;
            Ok(())
        }
    }
}

const OV_MAX_PENDING: usize = 64;

/// Engine for the OV-IR shell backend (MiniMax-M2).
///
/// - **Single-stage** (`total == 1`): one engine holds the whole model and
///   drives [`OvMoeRunner::generate`] end-to-end (the path the tiny
///   correctness test and the 230B smoke exercise).
/// - **Pipeline-parallel** (`total > 1`): each rank holds a contiguous
///   layer slice. Rank 0 embeds the token, runs its shells, and ships the
///   F32 hidden state downstream over `cascadia-transport`; middle ranks
///   relay; the last rank runs the head + sampler and returns the token
///   upstream. The wire protocol is the engine-agnostic [`crate::dist`]
///   one the K2.6 path uses (Forward / Reset / Token frames). No
///   spec-decode (M2 sends only per-token Forward frames).
/// In-flight OvMoe (MiniMax-M2) multi-stage generation, streamed one token
/// per `step()`. Mirrors `SparseActive`, but `forward_one_token_first` here
/// takes `(token, pos)` rather than a `history` slice, so we track `pos`
/// directly instead of replaying history.
struct OvMoeActive {
    id: TaskId,
    downstream: Arc<TokioMutex<ActivationClient>>,
    cfg: crate::sampling::SamplingConfig,
    eos: Vec<u32>,
    max_new: usize,
    started: Instant,
    /// Generated ids INCLUDING the resume seed (positions [0, seed_len)).
    /// OvMoe INCLUDES EOS in this accumulator (push-then-test).
    generated: Vec<u32>,
    emitted: usize,
    resume_seed_len: usize,
    /// One-shot seam divergence check for a resumed turn (see `SparseActive`).
    seam_check: Option<String>,
    /// The token to feed on the next decode_step (sampled by the last rank).
    next: i64,
    pos: usize,
    /// prompt ++ resume-prefix (already includes the appended seed). Only
    /// read by the finalize-time KV capture path (kv_coord).
    #[cfg_attr(not(feature = "kv_coord"), allow(dead_code))]
    prompt_ids: Vec<u32>,
    #[cfg_attr(not(feature = "kv_coord"), allow(dead_code))]
    tenant: String,
    /// Structured output: the task's matcher (json tasks only), advanced
    /// over each token the last rank returns, and whether the JSON is done.
    grammar: Option<GrammarMask>,
    grammar_finished: bool,
    /// Drops a best-effort grammar that fails mid-generation.
    best_effort: BestEffort,
}

pub struct OvMoeEngine {
    runner: OvMoeRunner,
    tokenizer: Option<Tokenizer>,
    pending: VecDeque<GenerationTask>,
    transport: StageTransport,
    runtime_handle: tokio::runtime::Handle,
    rank: u32,
    total: u32,
    /// Set on a worker rank when its upstream link is dead: a clean close, a
    /// once-seen link the transport dropped, or a frame failure that drops the
    /// links. Over TCP/UDS the next step re-links in place (`relink_worker`).
    /// Over an injected upstream (#76) every `step()` returns a
    /// connection-fatal `Err` at once (see `worker_step`) until
    /// `reattach_streams` clears it.
    peer_disconnected: bool,
    /// Set once a frame has arrived from the previous rank: after that, a
    /// `NotConnected` upstream is a dropped link, not a rank that has yet to dial in.
    /// Starts set for an injected upstream (#76), which arrives connected.
    upstream_seen: bool,
    /// Issue #76: the upstream is an injected stream (fixed at connect), so a
    /// latched link waits for a re-attach instead of re-linking in place.
    upstream_injected: bool,
    /// Last-rank only: tokens this rank has sampled since the last `Reset`,
    /// used as the repetition-penalty `history`. Like the K2.6 path, prompt
    /// tokens are not mirrored here (they flow only as hidden states), so
    /// the rep-penalty window covers generated tokens only. Greedy
    /// (`repetition_penalty == 1.0`) is unaffected, so a greedy pipeline
    /// run matches the single-stage greedy output exactly.
    last_rank_history: Vec<i64>,
    /// Middle rank: a sampling Forward was relayed since the last Reset (the
    /// first one is the prompt's last token, owed the prefill budget).
    mid_sampled: bool,
    last_rank_rng: u64,
    last_rank_rng_seeded: bool,
    /// Multi-stage warm-resume (Issue-34 §8): head (rank 0) maps a prompt
    /// prefix → its own KV snapshot; a hit restores locally and broadcasts
    /// RESTORE@epoch downstream. Disabled (capacity 0) on single-stage or
    /// without `kv_coord`. f32-native (`ov_kv_cache`) — the OV-IR KV is
    /// host-held `f32`, so the snapshot is byte-identical to a cold prefill.
    kv_prefix_cache: crate::ov_kv_cache::OvMoeKvPrefixCache,
    /// The server's known context window, for the single-stage path (see
    /// [`one_shot_max_new`]).
    context_window: Option<u32>,
    /// Worker ranks: `epoch → (prompt tokens, this rank's KV snapshot)`,
    /// stashed on a CAPTURE frame and restored on a matching RESTORE. Bounded
    /// by the prefix-cache capacity.
    #[cfg(feature = "kv_coord")]
    // Tenant as value, epoch-only key — same rule as SparseMoEEngine::kv_capture ("" = untagged).
    kv_capture:
        std::collections::HashMap<u64, (String, Vec<i32>, crate::ov_kv_cache::OvMoeKvSnapshot)>,
    /// Cross-chain (Issue-34 Option C) head/single-stage NEGOTIATE→GET offers:
    /// `epoch → (prefix tokens, snapshot)`, short-lived (created on NEGOTIATE, consumed on GET).
    #[cfg(feature = "kv_coord")]
    kv_offers: crate::kv_coordination::KvOfferStash<crate::ov_kv_cache::OvMoeKvSnapshot>,
    /// Holder-side mirror of the prefix/offer/capture caches, served lock-free by
    /// [`crate::ov_kv_coordination::OvMoeKvHolder`] for cross-chain NEGOTIATE/GET.
    #[cfg(feature = "kv_coord")]
    kv_share: crate::ov_kv_coordination::OvSharedHolderCache,
    /// Issue-34 cross-chain multi-stage: a moved-to head (rank 0) stashes each PULLED downstream
    /// rank's slice as an opaque blob keyed by content epoch, then ships it inline in `RESTORE_CARRY`
    /// so the moved-to tail — which has NO local capture for a FOREIGN chain's epoch — applies it.
    /// One-shot: removed on send. Bounded by the prefix-cache capacity.
    #[cfg(feature = "kv_coord")]
    kv_downstream: std::collections::HashMap<u64, Vec<u8>>,
    /// Issue-34 plane warm-resume: where the node's commit path parks a pulled slice for this rank.
    /// The commit cannot reach the engine — it usually runs while the engine mutex is held inside
    /// `step()` — so it only parks bytes here and the recv loop drains them at `RESTORE`.
    #[cfg(feature = "kv_coord")]
    kv_handoff_mailbox: std::sync::Arc<cascadia_engine::kv_handoff::KvHandoffMailbox>,
    /// In-flight multi-stage generation, streamed one token per `step()`.
    active_ov: Option<OvMoeActive>,
    /// Structured output: the grammar factory, and each queued json task's
    /// grammar (compiled at `submit`, taken when the task starts).
    grammar: GrammarSlot,
    grammars: HashMap<TaskId, CompiledGrammar>,
    /// Rank 0 of a pipeline: tags of masked steps and the "can't mask" latch.
    stage_masks: StageMasks,
    /// Middle rank: a late acknowledged reply it dropped, owed upstream.
    mid_late: crate::dist::MaskLatch,
    /// Rank 0 and middles: the last single-row mask sent downstream, so a
    /// repeat goes as the short marker.
    mask_send: crate::dist::MaskSendLink,
    /// Workers: the last single-row mask decoded from upstream, which a
    /// marker stands for.
    mask_recv: crate::dist::MaskRecvLink,
    /// Rank 0: the downstream link acknowledged a mask-support probe, so
    /// every stage on it masks.
    mask_evidence: bool,
    /// How long rank 0 waits for the answer to a mask-support probe; a
    /// middle waits its share of it ([`crate::dist::mid_mask_budget`]).
    mask_probe_timeout: Duration,
    /// Rank 0: a late probe answer the downstream link still owes.
    owed_late: crate::dist::OwedLateReply,
}

impl OvMoeEngine {
    fn new(
        runner: OvMoeRunner,
        tokenizer: Option<Tokenizer>,
        transport: StageTransport,
        runtime_handle: tokio::runtime::Handle,
        rank: u32,
        total: u32,
        kv_prefix_cache: crate::ov_kv_cache::OvMoeKvPrefixCache,
        context_window: Option<u32>,
    ) -> Self {
        // Build the holder mirror before `runner`/`kv_prefix_cache` move into the struct literal
        // (fingerprint()/capacity() are `&self`).
        #[cfg(feature = "kv_coord")]
        let kv_share = std::sync::Arc::new(std::sync::Mutex::new(
            crate::ov_kv_coordination::OvHolderState::new(
                kv_prefix_cache.capacity(),
                runner.fingerprint(),
            ),
        ));
        // See `SparseMoEEngine::new`.
        let upstream_injected = transport.injected_sides().0;
        Self {
            runner,
            tokenizer,
            pending: VecDeque::new(),
            transport,
            runtime_handle,
            rank,
            total,
            peer_disconnected: false,
            upstream_seen: upstream_injected,
            upstream_injected,
            last_rank_history: Vec::new(),
            last_rank_rng: 0,
            mid_sampled: false,
            last_rank_rng_seeded: false,
            kv_prefix_cache,
            context_window,
            #[cfg(feature = "kv_coord")]
            kv_capture: std::collections::HashMap::new(),
            #[cfg(feature = "kv_coord")]
            kv_offers: crate::kv_coordination::KvOfferStash::new(
                crate::ov_kv_coordination::KV_MAX_OFFERS,
                crate::ov_kv_coordination::KV_MAX_OFFER_BYTES,
                crate::ov_kv_cache::OvMoeKvSnapshot::approx_bytes,
            ),
            #[cfg(feature = "kv_coord")]
            kv_share,
            #[cfg(feature = "kv_coord")]
            kv_downstream: std::collections::HashMap::new(),
            #[cfg(feature = "kv_coord")]
            kv_handoff_mailbox: std::sync::Arc::new(
                cascadia_engine::kv_handoff::KvHandoffMailbox::new(),
            ),
            active_ov: None,
            grammar: GrammarSlot::default(),
            grammars: HashMap::new(),
            stage_masks: StageMasks::default(),
            mid_late: crate::dist::MaskLatch::default(),
            mask_send: crate::dist::MaskSendLink::default(),
            mask_recv: crate::dist::MaskRecvLink::default(),
            mask_evidence: false,
            mask_probe_timeout: cascadia_grammar::MASK_PROBE_TIMEOUT,
            owed_late: crate::dist::OwedLateReply::default(),
        }
    }

    /// Bridge sync `Engine::step` code to an async transport future (same
    /// thread-local fast path the K2.6 engine uses on worker ranks).
    fn block_on<F: std::future::Future>(&self, fut: F) -> F::Output {
        cascadia_runner::run_async(&self.runtime_handle, fut)
    }

    fn is_last(&self) -> bool {
        self.transport.is_last()
    }

    /// Apply a plane-parked slice, if one is waiting. `true` ⇒ this rank is armed warm from the
    /// plane, which is what makes its `RESTORE` verdict truthful in plane mode.
    ///
    /// MUST run BEFORE the local capture branch, never as `local_ok || drain()` — see
    /// `handle_restore` for why that shape silently produces a hollow warm.
    #[cfg(feature = "kv_coord")]
    fn drain_kv_handoff(&mut self, expected_epoch: u64) -> bool {
        // PLANE-level fp, matching this engine's `KvCoordination::model_fingerprint` and its holder:
        // a cross-chain pull asserts the moved-to head's single fp for every rank, so validating a
        // parked slice against the per-stage `digest()` would reject every pull this rank receives.
        let model_fp = self.runner.fingerprint().plane_digest();
        let position = self.runner.kv_past_seq_len();
        let mailbox = std::sync::Arc::clone(&self.kv_handoff_mailbox);
        let runner = &mut self.runner;
        crate::ov_kv_coordination::ov_drain_handoff(
            &mailbox,
            model_fp,
            position,
            expected_epoch,
            |snap| runner.restore_kv(snap).is_ok(),
        )
    }

    /// Single-stage path: tokenize, run the whole model, decode.
    /// H.1b R2: file this turn's LOCAL capture under the task's tenant, on both the engine cache
    /// and the holder mirror (either can be the one a later NEGOTIATE reads). Seeded from
    /// `GenerationTask.tenant` at admission — never from a plane-asserted partner, which describes
    /// a pulled entry rather than the turn being run. Inert while nothing names a tenant.
    #[cfg(feature = "kv_coord")]
    fn kv_set_turn_tenant(&mut self, tenant: &str) {
        self.kv_prefix_cache.set_local_ns(tenant);
        self.kv_share
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefix
            .set_local_ns(tenant);
    }

    fn step_single_stage(&mut self) -> Vec<(TaskId, Chunk)> {
        let task = match self.pending.pop_front() {
            Some(t) => t,
            None => return Vec::new(),
        };
        let compiled = self.grammars.remove(&task.task_id);
        #[cfg(feature = "kv_coord")]
        self.kv_set_turn_tenant(&task.tenant);
        let Some(tok) = self.tokenizer.as_ref() else {
            warn!(task = %task.task_id, "MiniMax-M2 engine has no tokenizer");
            let e = Chunk::error(task.task_id.clone(), "engine has no tokenizer".to_string());
            return vec![(task.task_id, e)];
        };
        if task.resume_ids().is_some() {
            // Option B: this path has no resume implementation — silently dropping
            // the prefix would regenerate from scratch and the gateway would splice
            // that after the client's prefix (silent regeneration presented as a resume). Decline; the caller
            // excludes this peer and re-routes.
            let id = task.task_id.clone();
            return vec![(
                id.clone(),
                Chunk::error(
                    id,
                    "resume_unsupported: minimax single-stage has no forced-prefix path"
                        .to_string(),
                ),
            )];
        }
        let started = Instant::now();
        let prompt_ids: Vec<u32> = match tok.encode(task.prompt.as_str(), true) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => {
                warn!(task = %task.task_id, "tokenizer encode failed: {e}");
                return vec![(
                    task.task_id.clone(),
                    Chunk::error(task.task_id, format!("tokenizer encode failed: {e}")),
                )];
            }
        };
        let max_new = one_shot_max_new(
            task.max_tokens.max(1) as usize,
            prompt_ids.len(),
            self.context_window,
        );
        let sampling_cfg = sampling_from_task(&task);
        // Warm-resume + capture via the prefix cache (Issue-34 Phase 2). Disabled cache ⇒
        // byte-identical to a plain `generate`. On a fresh prompt, `_cached` is the prompt's KV
        // snapshot — mirror it into the lock-free holder so a cross-chain GET can serve this prefix.
        let cache_opt: Option<&mut crate::ov_kv_cache::OvMoeKvPrefixCache> =
            if self.kv_prefix_cache.enabled() {
                Some(&mut self.kv_prefix_cache)
            } else {
                None
            };
        // Structured output: a fresh matcher (this path declines resumed turns above).
        let mut grammar = match compiled.as_ref().map(|c| activate(c, &[])).transpose() {
            Ok(g) => g,
            Err(e) => {
                warn!(task = %task.task_id, error = %e, "structured output failed; task aborted");
                return vec![(
                    task.task_id.clone(),
                    Chunk::error(task.task_id, e.to_string()),
                )];
            }
        };
        let crate::ov_moe::OvMoeGeneration {
            tokens: generated,
            cached: _cached,
            grammar_finished,
        } = match self.runner.generate_with_cache_dropping(
            &prompt_ids,
            max_new,
            &sampling_cfg,
            cache_opt,
            grammar.as_mut(),
            &mut BestEffort::of(&task),
        ) {
            Ok(g) => g,
            Err(e) => {
                warn!(task = %task.task_id, "MiniMax-M2 generate failed: {e}");
                return vec![(
                    task.task_id.clone(),
                    Chunk::error(task.task_id, format!("MiniMax-M2 generate failed: {e}")),
                )];
            }
        };
        #[cfg(feature = "kv_coord")]
        if let Some(snap) = _cached {
            let fp = self.runner.fingerprint();
            let prompt64: Vec<i64> = prompt_ids.iter().map(|&t| i64::from(t)).collect();
            self.kv_share
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prefix
                .insert(prompt64, &fp, snap);
        }
        let n_tokens = generated.len() as u32;
        let text = tok.decode(&generated, true).unwrap_or_default();
        let elapsed = started.elapsed().as_secs_f64();
        info!(
            task = %task.task_id,
            tokens = n_tokens,
            elapsed_s = elapsed,
            tok_s = if elapsed > 0.0 { n_tokens as f64 / elapsed } else { 0.0 },
            "task done (MiniMax-M2 single-stage)"
        );
        let mut chunk = Chunk::final_marker(task.task_id.clone(), text);
        chunk.n_tokens = Some(n_tokens);
        chunk.prompt_tokens = Some(prompt_ids.len() as u32);
        chunk.finish_reason = Some(finish_reason_for(
            n_tokens as usize,
            max_new,
            grammar_finished,
        ));
        vec![(task.task_id.clone(), chunk)]
    }

    /// Rank-0 driver: embed + run my shells, ship hidden downstream, await
    /// the sampled token back. Returns the token the last rank sampled.
    /// `sample_back = false` sends ForwardNoSample (prefill-intermediate):
    /// the last rank advances state but skips head/sample/record so
    /// discarded prefill tokens never pollute its penalty history.
    #[allow(clippy::too_many_arguments)]
    fn forward_one_token_first(
        &mut self,
        token: u32,
        pos: usize,
        cfg: &crate::sampling::SamplingConfig,
        downstream: &Arc<TokioMutex<ActivationClient>>,
        sample_back: bool,
        reply_deadline: std::time::Duration,
        grammar: Option<&mut GrammarMask>,
    ) -> Result<i64, String> {
        // Structured output: this step's mask, computed before any KV moves.
        let masked = match grammar {
            Some(gm) => Some(stage_mask_cols(
                &mut self.stage_masks,
                &self.grammar,
                gm,
                1,
            )?),
            None => None,
        };
        let hidden = self
            .runner
            .embed_token(token)
            .map_err(|e| format!("embed: {e}"))?;
        let hidden = self
            .runner
            .forward_layers(hidden, pos)
            .map_err(|e| format!("forward: {e}"))?;
        let h = self.runner.hidden_size() as u32;
        if let Some((cols, tag)) = masked {
            return self.block_on(masked_forward_exchange(
                downstream,
                &self.stage_masks,
                pos as u32,
                cfg,
                &hidden,
                [1, 1, h],
                &cols,
                tag,
                reply_deadline,
                &self.mask_send,
                self.mask_evidence,
            ));
        }
        let plain = self.block_on(async {
            if sample_back {
                send_forward(downstream, pos as u32, cfg, &hidden, [1, 1, h], true)
                    .await
                    .map_err(|e| format!("send_forward: {e}"))?;
            } else {
                send_forward_nosample(downstream, pos as u32, cfg, &hidden, [1, 1, h])
                    .await
                    .map_err(|e| format!("send_forward_nosample: {e}"))?;
            }
            // BOUNDED reply wait — see `decode_reply_deadline` for why a dead
            // peer never errors this recv on its own (bridge parks the leg).
            crate::dist::recv_token_reply_with(
                downstream,
                reply_deadline,
                Some(&self.stage_masks.latch),
            )
            .await
        });
        // A failed step: the next masked frame goes full.
        plain.inspect_err(|_| self.mask_send.clear())
    }

    /// Rank 0 driver: token-streaming state machine (mirrors
    /// `SparseMoEEngine::step_first`/`begin_generation_sparse`/
    /// `decode_step_sparse`) — one active task at a time; queued tasks wait
    /// in `pending`. Streamed replacement for the deleted whole-turn
    /// pipeline driver.
    fn step_first(&mut self) -> Vec<(TaskId, Chunk)> {
        if self.active_ov.is_none() {
            if let Some(terminal) = self.begin_generation_ovmoe() {
                return terminal;
            }
        }
        self.decode_step_ovmoe()
    }

    /// Admit the next pending task and drive it through prefill. Only the
    /// LAST prefill step samples a token (others go as ForwardNoSample so
    /// discarded prefill tokens never pollute the last rank's penalty
    /// history), so prefill is unavoidably whole-turn work; decode after that
    /// streams one token per `step()` via `decode_step_ovmoe`. Returns `Some`
    /// for every terminal outcome that doesn't reach decode (errors, empty
    /// prompt, the zero-budget resume case); `None` means `self.active_ov` is
    /// now armed.
    fn begin_generation_ovmoe(&mut self) -> Option<Vec<(TaskId, Chunk)>> {
        let mut task = match self.pending.pop_front() {
            Some(t) => t,
            None => return Some(Vec::new()),
        };
        let mut compiled = self.grammars.remove(&task.task_id);
        // A best-effort json task runs unmasked while the pipeline's latch
        // refuses, read after any late probe answer already on the link.
        if compiled.is_some() {
            if let Err(msg) = check_dequeued_json(
                &self.runtime_handle,
                self.transport.downstream.as_ref(),
                &mut self.stage_masks,
                &self.owed_late,
                &mut task,
                &mut compiled,
            ) {
                let id = task.task_id.clone();
                return Some(vec![(id.clone(), Chunk::error(id, msg))]);
            }
        }
        #[cfg(feature = "kv_coord")]
        self.kv_set_turn_tenant(&task.tenant);
        let id = task.task_id.clone();
        let Some(downstream) = self.transport.downstream.clone() else {
            warn!(task = %id, "rank 0 has no downstream; cannot drive pipeline");
            return Some(vec![(
                id.clone(),
                Chunk::error(id, "rank 0 missing downstream"),
            )]);
        };
        if self.tokenizer.is_none() {
            warn!(task = %id, "MiniMax-M2 rank 0 has no tokenizer");
            let e = Chunk::error(id.clone(), "engine has no tokenizer".to_string());
            return Some(vec![(id, e)]);
        }
        let started = Instant::now();
        let prompt_ids: Vec<u32> = match self
            .tokenizer
            .as_ref()
            .unwrap()
            .encode(task.prompt.as_str(), true)
        {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => {
                warn!(task = %id, "tokenizer encode failed: {e}");
                return Some(vec![(
                    id.clone(),
                    Chunk::error(id, format!("tokenizer encode failed: {e}")),
                )]);
            }
        };
        // Option B forced-prefix resume: append the already-emitted assistant
        // tokens after the rendered prompt (concat, not replace) and seed the
        // streaming accumulator from them. `prepare_resume` works in i64 —
        // OvMoe's prompt ids are u32, so round-trip at this boundary. Runs
        // BEFORE the empty-prompt early return so a resumed task with an
        // empty rendered prompt streams its seed instead of getting a
        // success-shaped final with the forced prefix silently ignored.
        let mut prompt64: Vec<i64> = prompt_ids.iter().map(|&t| i64::from(t)).collect();
        let mut seed_opt = match self
            .tokenizer
            .as_ref()
            .map(|t| prepare_resume(&task, t, &mut prompt64))
            .expect("tokenizer presence checked above")
        {
            Ok(s) => s,
            Err(e) => {
                let id = task.task_id.clone();
                return Some(vec![(id.clone(), Chunk::error(id, e))]);
            }
        };
        // Structured output: the matcher starts past the resumed prefix.
        let mut grammar = match compiled.as_ref() {
            Some(c) => {
                let seed = seed_opt
                    .as_ref()
                    .map(|s| s.generated_u32.as_slice())
                    .unwrap_or(&[]);
                match activate(c, seed) {
                    Ok(gm) => Some(gm),
                    Err(e) => {
                        warn!(task = %id, error = %e, "structured output failed; task aborted");
                        return Some(vec![(id.clone(), Chunk::error(id, e.to_string()))]);
                    }
                }
            }
            None => None,
        };
        let mut best_effort = BestEffort::of(&task);
        if prompt64.is_empty() {
            return Some(vec![(id.clone(), Chunk::final_marker(id, ""))]);
        }
        if let Some(seed) = seed_opt.as_ref() {
            info!(task = %id, event = "resume_admitted",
                  seed_len = seed.seed_len,
                  "Option B resume admitted (MiniMax-M2 pipeline-parallel, streamed)");
        }
        let prompt_ids: Vec<u32> = prompt64.iter().map(|&t| t as u32).collect(); // validated in-vocab

        // Non-resume keeps the base contract: max_tokens == 0 still yields one
        // token (`.max(1)`). Only a RESUMED turn may land at zero new tokens
        // (budget exhausted by the prefix).
        let max_new = if seed_opt.is_some() {
            resume_max_new(task.max_tokens, task.resume_ids())
        } else {
            task.max_tokens.max(1) as usize
        };
        let mut cfg = sampling_from_task(&task);
        // Option B: a resumed turn MUST decode greedily — sampling would let
        // the continuation diverge from what the client already has.
        if seed_opt.is_some() {
            cfg.temperature = 0.0;
        }
        if max_new == 0 {
            // Budget exhausted by the resume prefix. The decode loop below pushes
            // BEFORE testing (silent regeneration presented as a resume): entering it would emit one token.
            let mut chunk = Chunk::final_marker(id.clone(), "");
            chunk.n_tokens = Some(0);
            chunk.finish_reason = Some(FinishReason::Length);
            return Some(vec![(id, chunk)]);
        }
        let eos = self.runner.eos_token_ids().to_vec();

        // The next rank may have re-linked since the last task (it drops its
        // links on a lost upstream); a dead link here would fail this task.
        let relinked = self.block_on(relink_idle_downstream(&downstream));
        if let Ok(true) = relinked {
            // A new connection: what the old one proved does not carry over.
            self.mask_evidence = false;
            self.mask_send.clear();
        }
        if let Err(e) = relinked {
            warn!(task = %id, "downstream re-dial: {e}");
            return Some(vec![(
                id.clone(),
                Chunk::error(id, format!("downstream re-dial: {e}")),
            )]);
        }
        // Structured output: probe a link without evidence that every stage
        // masks before the task's first frame (see `admit_json_task`).
        if grammar.is_some() {
            let hidden = self.runner.hidden_size();
            let admitted = cascadia_runner::run_async(
                &self.runtime_handle.clone(),
                admit_json_task(
                    &downstream,
                    hidden,
                    self.mask_probe_timeout,
                    &mut self.stage_masks,
                    &mut self.mask_evidence,
                    &self.owed_late,
                ),
            );
            if let Err(msg) = admitted {
                // An unanswered probe latched the link: a best-effort task
                // runs unmasked instead of failing.
                if self.stage_masks.latch.refuses()
                    && drop_best_effort_grammar(&mut task, UnenforcedReason::StageUnsupported)
                {
                    grammar = None;
                } else {
                    return Some(vec![(id.clone(), Chunk::error(id, msg))]);
                }
            }
        }

        // Reset KV across the whole pipeline before the new generation.
        self.runner.reset();
        if let Err(e) = self.block_on(send_reset(&downstream)) {
            warn!(task = %id, "send_reset failed: {e}");
            return Some(vec![(id.clone(), Chunk::error(id, format!("reset: {e}")))]);
        }

        // Issue-34 consume (§8): same-chain warm-resume. On a kv-prefix-cache hit, restore the head's
        // rank-0 slice and RESTORE the whole downstream chain (all-or-nothing); on success skip
        // re-prefilling the matched prefix (`warm_prefix`). Any rank short ⇒ cold-reset local +
        // downstream and cold-run. Runs after the admission RESET, before prefill. Inert unless
        // kv_coord + cache enabled + a hit; `warm_prefix == 0` leaves prefill byte-identical to cold.
        #[cfg(feature = "kv_coord")]
        let warm_prefix: usize = if self.kv_prefix_cache.enabled() {
            let prompt64: Vec<i64> = prompt_ids.iter().map(|&t| i64::from(t)).collect();
            let fp = self.runner.fingerprint();
            match self.kv_prefix_cache.lookup_local(&prompt64, &fp) {
                Some((snap, plane_pulled)) => {
                    let matched = snap.past_seq_len;
                    // The workers stashed their slices under E = synth_epoch(the captured token
                    // vector), and that captured vector is exactly this matched prefix (capture keys
                    // on `full_tokens[..past_seq_len]`, see below). So the matched prefix hashes to
                    // the workers' capture epoch; a partial/other match hashes elsewhere ⇒ verdict 0.
                    let prefix32: Vec<i32> =
                        prompt_ids[..matched].iter().map(|&t| t as i32).collect();
                    let epoch = crate::kv_coordination::synth_epoch(&prefix32);
                    let local_ok = self.runner.restore_kv(&snap).is_ok();
                    if local_ok && self.forward_restore_downstream(epoch) {
                        info!(
                            task = %id,
                            warm_prefix = matched,
                            prompt_len = prompt_ids.len(),
                            plane_pulled,
                            "multi-stage warm-resumed"
                        );
                        matched
                    } else {
                        warn!(task = %id, "multi-stage restore incomplete; cold reset");
                        self.runner.reset();
                        if let Err(e) = self.block_on(send_reset(&downstream)) {
                            warn!(task = %id, "cold-fallback send_reset: {e}");
                            return Some(vec![(
                                id.clone(),
                                Chunk::error(id, format!("cold-fallback send_reset: {e}")),
                            )]);
                        }
                        0
                    }
                }
                None => 0,
            }
        } else {
            0
        };
        #[cfg(not(feature = "kv_coord"))]
        let warm_prefix: usize = 0;

        // Prefill: feed every prompt token past the warm-resumed prefix
        // (which now includes the appended resume prefix — the prefill loop
        // is agnostic to id origin, so it force-prefills the resume ids
        // naturally). The sample produced after the LAST prompt token is the
        // first generated token — matching `OvMoeRunner::generate_timed`.
        // Intermediate steps go as ForwardNoSample so their discarded tokens
        // never enter the last rank's penalty history (see
        // FrameKind::ForwardNoSample). The cache lookup guarantees
        // `warm_prefix < prompt_ids.len()`, so a suffix token always follows.
        let mut pos = warm_prefix;
        let mut next: i64 = -1;
        let n_prompt = prompt_ids.len();
        for (i, &t) in prompt_ids.iter().enumerate().skip(warm_prefix) {
            let sample_back = i + 1 == n_prompt;
            if sample_back {
                best_effort.drop_unmaskable(&mut grammar);
            }
            let gm = if sample_back { grammar.as_mut() } else { None };
            match self.forward_one_token_first(
                t,
                pos,
                &cfg,
                &downstream,
                sample_back,
                prefill_reply_deadline(),
                gm,
            ) {
                Ok(tok_back) => next = tok_back,
                Err(e) => {
                    warn!(task = %id, "prefill forward failed: {e}");
                    return Some(vec![(id.clone(), Chunk::error(id, e))]);
                }
            }
            pos += 1;
        }

        let grammar_finished = match best_effort.commit(&mut grammar, next) {
            Ok(f) => f,
            Err(e) => {
                warn!(task = %id, error = %e, "structured output failed; task aborted");
                return Some(vec![(id.clone(), Chunk::error(id, e.to_string()))]);
            }
        };

        // Non-spec path: PREFILL ONLY. `next` is the first generated token
        // (stashed below); `decode_step_ovmoe` pushes it (OvMoe INCLUDES
        // EOS — push-then-test) and drives every token after on the
        // following `step()` calls.
        let (generated, emitted, resume_seed_len, seam_check) = match seed_opt.take() {
            Some(s) => (s.generated_u32, s.emitted, s.seed_len, Some(s.seed_text)),
            None => (Vec::with_capacity(max_new), 0usize, 0usize, None),
        };
        self.active_ov = Some(OvMoeActive {
            id: id.clone(),
            downstream,
            cfg,
            eos,
            max_new,
            started,
            generated,
            emitted,
            seam_check,
            resume_seed_len,
            next,
            pos,
            prompt_ids,
            tenant: task.tenant.clone(),
            grammar,
            grammar_finished,
            best_effort,
        });
        None
    }

    /// Emit one token from the in-flight task, or finalize when it ends.
    /// OvMoe INCLUDES the EOS token (push-then-test, old monolithic decode
    /// loop's `generated.push(next_u)` BEFORE the `eos.contains` check) —
    /// deliberately the opposite order from `decode_step_sparse`'s exclusion.
    fn decode_step_ovmoe(&mut self) -> Vec<(TaskId, Chunk)> {
        let (id, next) = {
            let a = self.active_ov.as_ref().unwrap();
            (a.id.clone(), a.next)
        };
        let next_u = next as u32;
        {
            let a = self.active_ov.as_mut().unwrap();
            a.generated.push(next_u);
        }
        // A decode Err must NOT fall through as "" — utf8_safe_delta would
        // reset `emitted` to 0 and the next successful decode would re-emit
        // the whole turn (on a resumed turn: the forced prefix). Terminal
        // error chunk, same shape as the forward-failure arm below.
        let full = match self
            .tokenizer
            .as_ref()
            .unwrap()
            .decode(&self.active_ov.as_ref().unwrap().generated, true)
        {
            Ok(t) => t,
            Err(e) => {
                warn!(task = %id, "mid-stream decode failed; surfacing error: {e}");
                self.active_ov = None;
                return vec![(
                    id.clone(),
                    Chunk::error(id, format!("mid-stream decode failed: {e}")),
                )];
            }
        };
        let delta = {
            let a = self.active_ov.as_mut().unwrap();
            // One-shot Option-B seam guard (mirror of the single-stage
            // divergence guard): `emitted` was seeded from decode(prefix)
            // alone, and a BPE merge across the seam can make the growing
            // decode render those bytes differently — a blind byte-offset
            // then re-emits prefix bytes or garbles the seam. Diverged ⇒
            // warn and drop this step's delta (cursor jumps to the current
            // end); later tokens stream normally.
            if let Some(seed) = a.seam_check.take() {
                if !full.as_bytes().starts_with(seed.as_bytes()) {
                    warn!(task = %a.id, "resume seam diverged; re-anchoring (seam delta dropped)");
                    a.emitted = full.len();
                }
            }
            utf8_safe_delta(&full, &mut a.emitted)
        };
        let mut token_chunk = Chunk::token(id.clone(), next, delta);
        token_chunk.n_tokens = Some(1);
        // Splicer poison bypass (id-less chunks read as resume-ineligible): token_id==0 with empty token_ids
        // reads as id-less; stamp the single id explicitly.
        token_chunk.token_ids = vec![next];
        {
            // First new token: the prompt count rides it too.
            let a = self.active_ov.as_ref().unwrap();
            if a.generated.len() == a.resume_seed_len + 1 {
                token_chunk.prompt_tokens = Some(a.prompt_ids.len() as u32);
            }
        }
        let (gen_new, max_new, is_eos, pos, grammar_finished) = {
            let a = self.active_ov.as_ref().unwrap();
            (
                a.generated.len() - a.resume_seed_len,
                a.max_new,
                a.eos.contains(&next_u),
                a.pos,
                a.grammar_finished,
            )
        };
        if gen_new >= max_new || is_eos || grammar_finished {
            let mut out = vec![(id, token_chunk)];
            out.extend(self.finalize_ovmoe(true));
            return out;
        }
        let downstream = self.active_ov.as_ref().unwrap().downstream.clone();
        let cfg = self.active_ov.as_ref().unwrap().cfg.clone();
        let a = self.active_ov.as_mut().unwrap();
        let mut gm = a.grammar.take();
        // A best-effort grammar that can't be masked is dropped: the step
        // goes unmasked.
        a.best_effort.drop_unmaskable(&mut gm);
        match self.forward_one_token_first(
            next_u,
            pos,
            &cfg,
            &downstream,
            true,
            decode_reply_deadline(),
            gm.as_mut(),
        ) {
            Ok(tok_back) => {
                let a = self.active_ov.as_mut().unwrap();
                let committed = a.best_effort.commit(&mut gm, tok_back);
                a.next = tok_back;
                a.pos += 1;
                a.grammar = gm;
                match committed {
                    Ok(finished) => {
                        a.grammar_finished = finished;
                        vec![(id, token_chunk)]
                    }
                    Err(e) => {
                        warn!(task = %id, error = %e, "structured output failed; task aborted");
                        self.active_ov = None;
                        vec![
                            (id.clone(), token_chunk),
                            (id.clone(), Chunk::error(id, e.to_string())),
                        ]
                    }
                }
            }
            Err(e) => {
                // Same rationale as decode_step_sparse: an error chunk, never a
                // final (a final would trip the scheduler's saw_final latch and
                // permanently block the resume) — deliberate divergence from the
                // old break-to-partial-success decode loop above. No capture;
                // clear the slot.
                warn!(task = %id, "decode forward failed; surfacing error for resume: {e}");
                self.active_ov = None;
                vec![
                    (id.clone(), token_chunk),
                    (
                        id.clone(),
                        Chunk::error(id, format!("decode forward failed: {e}")),
                    ),
                ]
            }
        }
    }

    /// Finalize the in-flight task: best-effort whole-chain KV capture (so a
    /// forced move can warm-resume this turn), then the empty final marker.
    /// `capture` lets a caller skip the KV round-trip on an already-dead
    /// chain; every current call site passes `true`.
    fn finalize_ovmoe(&mut self, capture: bool) -> Vec<(TaskId, Chunk)> {
        let Some(a) = self.active_ov.take() else {
            return Vec::new();
        };
        let n_new = (a.generated.len() - a.resume_seed_len) as u32;
        // Issue-34 §8: capture the post-turn KV across the whole chain so a later request extending
        // this sequence can warm-resume. Snapshot the head's slice FIRST to learn the true KV depth —
        // the final sampled token is never fed, so depth == (prompt + generated) - 1 — and key the
        // capture epoch + prefix cache on exactly `full_tokens[..depth]`, so the workers' capture epoch
        // and a future restore epoch agree (avoids the off-by-one that would silently NAK every warm
        // resume). The head mints E = synth_epoch(captured), broadcasts CAPTURE(E, captured); each stage
        // snapshots its slice under E and acks up; the head's single ack ⇒ every stage captured. Then
        // seed the head's prefix cache. Best-effort: any error skips the cache (warm-pull degrades to
        // cold) and never touches the already-served output.
        // The capture key is prompt_ids ++ NEW tokens — `a.prompt_ids` already contains the
        // appended resume prefix, so slicing generated at `resume_seed_len` prevents double-counting it.
        #[cfg_attr(not(feature = "kv_coord"), allow(unused_variables))]
        let should_capture = capture && n_new > 0;
        #[cfg(feature = "kv_coord")]
        if should_capture && self.kv_prefix_cache.enabled() {
            match self.runner.snapshot_kv() {
                Ok(snap) => {
                    let depth = snap.past_seq_len;
                    let mut full_tokens: Vec<i32> =
                        a.prompt_ids.iter().map(|&t| t as i32).collect();
                    full_tokens.extend(a.generated[a.resume_seed_len..].iter().map(|&t| t as i32));
                    tracing::debug!(target: "cascadia::kv", event = "ovmoe_ms_capture_attempt",
                        depth, full_len = full_tokens.len(), gen = n_new,
                        in_range = (depth >= 1 && depth <= full_tokens.len()));
                    if depth >= 1 && depth <= full_tokens.len() {
                        let captured: Vec<i32> = full_tokens[..depth].to_vec();
                        let epoch = crate::kv_coordination::synth_epoch(&captured);
                        // Bounded ack — same rationale as the SparseMoE head site: an older
                        // peer errors on CaptureV2 without acking; never withhold the turn.
                        let acked = self.block_on(async {
                            match tokio::time::timeout(CAPTURE_ACK_TIMEOUT, async {
                                send_capture(&a.downstream, epoch, &captured, &a.tenant)
                                    .await
                                    .map_err(|e| format!("send_capture: {e}"))?;
                                match crate::dist::recv_kind_client_noting(
                                    &a.downstream,
                                    Some(&self.stage_masks.latch),
                                )
                                .await
                                {
                                    Ok(Some(FrameKind::CaptureAck)) => {
                                        recv_capture_ack_body_client(&a.downstream)
                                            .await
                                            .map(|_| ())
                                            .map_err(|e| format!("recv_capture_ack: {e}"))
                                    }
                                    Ok(Some(other)) => {
                                        Err(format!("expected CaptureAck, got {other:?}"))
                                    }
                                    Ok(None) => Err("downstream closed during capture".into()),
                                    Err(e) => Err(format!("recv_kind (capture): {e}")),
                                }
                            })
                            .await
                            {
                                Ok(r) => r,
                                Err(_) => {
                                    // Close on elapse — the late CaptureAck has no sequence
                                    // number, so a reused connection would hand it to the
                                    // next exchange as its reply.
                                    a.downstream.lock().await.close().await;
                                    Err(format!(
                                        "capture ack timed out after {CAPTURE_ACK_TIMEOUT:?}; \
                                         connection dropped to avoid reading the late ack as \
                                         the next exchange's reply"
                                    ))
                                }
                            }
                        });
                        match acked {
                            Ok(()) => {
                                let fp = self.runner.fingerprint();
                                let captured64: Vec<i64> =
                                    captured.iter().map(|&t| i64::from(t)).collect();
                                // Mirror into the holder cache (kv_share) so an ejected/busy engine
                                // still serves this prefix over the cross-chain KV plane — matches the
                                // single-stage path + SparseMoEEngine. Without it the holder is empty
                                // and every cross-chain NEGOTIATE misses (warm-pull degrades to cold).
                                self.kv_share
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .prefix
                                    .insert(captured64.clone(), &fp, snap.clone());
                                tracing::debug!(target: "cascadia::kv", event = "ovmoe_ms_holder_mirror",
                                    captured_len = captured64.len(),
                                    "mirrored multi-stage capture into holder");
                                self.kv_prefix_cache.insert(captured64, &fp, snap);
                            }
                            Err(e) => warn!(task = %a.id, "kv multi-stage capture skipped: {e}"),
                        }
                    }
                }
                Err(e) => warn!(task = %a.id, "kv capture: snapshot_kv failed: {e}"),
            }
        }

        let elapsed = a.started.elapsed().as_secs_f64();
        info!(
            task = %a.id,
            tokens = n_new,
            total = self.total,
            elapsed_s = elapsed,
            tok_s = if elapsed > 0.0 { f64::from(n_new) / elapsed } else { 0.0 },
            "task done (MiniMax-M2 pipeline-parallel, streamed)"
        );
        let mut chunk = Chunk::final_marker(a.id.clone(), "");
        chunk.n_tokens = Some(0);
        // Prompt as fed (resume ids included), as the first token reports it.
        chunk.prompt_tokens = Some(a.prompt_ids.len() as u32);
        chunk.finish_reason = Some(finish_reason_for(
            n_new as usize,
            a.max_new,
            a.grammar_finished,
        ));
        vec![(a.id, chunk)]
    }

    /// Snapshot this rank's KV under `epoch` for a later RESTORE. Bounded by the prefix-cache
    /// capacity; on overflow an arbitrary older capture is evicted. Best-effort — a snapshot failure
    /// just skips it (that rank's warm-pull degrades to cold).
    #[cfg(feature = "kv_coord")]
    fn capture_under_epoch(&mut self, tenant: &str, epoch: u64, tokens: Vec<i32>) {
        if !self.kv_prefix_cache.enabled() {
            // The CAPTURE handler acks upstream regardless, so a skip here is
            // otherwise invisible: the head believes every stage captured while
            // this rank stored nothing and every later GET answers `get_none`.
            warn!(
                rank = self.rank,
                epoch, "kv capture skipped: prefix cache disabled (capacity 0) — ack still sent"
            );
            return;
        }
        let snap = match self.runner.snapshot_kv() {
            Ok(s) => s,
            Err(e) => {
                warn!(
                    rank = self.rank,
                    epoch, "kv capture: snapshot_kv failed: {e}"
                );
                return;
            }
        };
        let cap = self.kv_prefix_cache.capacity().max(1);
        while self.kv_capture.len() >= cap && !self.kv_capture.contains_key(&epoch) {
            let Some(k) = self.kv_capture.keys().next().copied() else {
                break;
            };
            self.kv_capture.remove(&k);
        }
        // Mirror into the holder cache (epoch-keyed) so a cross-chain GET for THIS rank's slice
        // resolves — the moved-to head fetches each downstream rank by epoch. Matches
        // SparseMoEEngine; bounded by the same cap so the mirror can't grow unbounded.
        {
            let mut g = self.kv_share.lock().unwrap_or_else(|e| e.into_inner());
            while g.captures.len() >= cap && !g.captures.contains_key(&epoch) {
                let Some(k) = g.captures.keys().next().copied() else {
                    break;
                };
                g.captures.remove(&k);
            }
            g.captures
                .insert(epoch, (tenant.to_string(), tokens.clone(), snap.clone()));
        }
        tracing::info!(target: "cascadia::kv", event = "ovmoe_tail_capture_mirror",
            rank = self.rank, epoch, "mirrored tail capture into holder");
        self.kv_capture
            .insert(epoch, (tenant.to_string(), tokens, snap));
    }

    /// Broadcast RESTORE(epoch) down the chain; return the all-or-nothing verdict (true ⇒ every
    /// downstream rank restored its slice). `total <= 1` or no downstream ⇒ true. Any transport error,
    /// a non-`RestoreAck` reply, or verdict 0 ⇒ false ⇒ the caller cold-falls-back (never a partial
    /// warm). Used by the head admission trigger in `step_first`. Cross-chain: if this rank stashed a
    /// pulled downstream slice under `epoch` (`stash_downstream_rank`), ship it INLINE via RESTORE_CARRY
    /// (the moved-to tail has no local capture for a foreign chain's epoch); else a bare RESTORE
    /// (same-chain, byte-identical to before).
    #[cfg(feature = "kv_coord")]
    fn forward_restore_downstream(&mut self, epoch: u64) -> bool {
        if self.total <= 1 {
            return true;
        }
        let Some(down) = self.transport.downstream.clone() else {
            return true;
        };
        // One-shot: take the carried blob (if any) before the async send.
        let carried = self.kv_downstream.remove(&epoch);
        // Whether a downstream slice is riding along is the difference between a warm tail and a
        // cold one, and every site that could drop it was previously silent — a bare RESTORE and a
        // never-stashed slice look identical from the logs. `frame` names what is actually SENT:
        // an oversized blob degrades to a bare RESTORE (deliberate clean cold), and logging
        // carried=true alone would claim a carry that never went out.
        let oversized = carried
            .as_ref()
            .is_some_and(|b| b.len() > crate::dist::MAX_RESTORE_BLOB_BYTES as usize);
        let frame = match (&carried, oversized) {
            (Some(_), false) => "carry",
            (Some(_), true) => "bare_oversized",
            (None, _) => "bare",
        };
        tracing::info!(target: "cascadia::kv", event = "kv_carry_send", epoch, frame,
            bytes = carried.as_ref().map_or(0, |b| b.len()),
            stashed_epochs = self.kv_downstream.len());
        let verdict = self.block_on(async {
            match &carried {
                Some(blob) if !oversized => send_restore_carry(&down, epoch, blob)
                    .await
                    .map_err(|e| format!("send_restore_carry: {e}"))?,
                // None, or an oversized blob (guards the u32 len field + the peer's recv alloc) ⇒ bare
                // RESTORE ⇒ the moved-to tail misses the foreign epoch ⇒ deliberate clean cold.
                _ => send_restore(&down, epoch)
                    .await
                    .map_err(|e| format!("send_restore: {e}"))?,
            }
            // Bounded + close-on-timeout: RESTORE runs at admission, so an unbounded wait
            // here stalls every warm-hit request behind a silent downstream.
            recv_restore_verdict(&down, Some(&self.stage_masks.latch)).await
        });
        match verdict {
            Ok(v) => v,
            Err(e) => {
                warn!(rank = self.rank, epoch, "restore broadcast failed: {e}");
                false
            }
        }
    }

    /// Worker CAPTURE handler: snapshot this stage's KV under the head-assigned `epoch`, relay CAPTURE
    /// downstream (awaiting its ack), then ack upstream — so the head's single ack means every stage
    /// captured.
    #[cfg(feature = "kv_coord")]
    fn handle_capture(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
        v2: bool,
    ) -> Result<(), String> {
        // v2 carries the head's turn tenant so this rank can tag its stash (H.1a); v1 stays
        // untagged (""). Relay preserves the form it received.
        let (epoch, tokens, tenant) = if v2 {
            self.block_on(recv_capture_v2_body_server(upstream))
                .map_err(|e| format!("recv_capture_v2: {e}"))?
        } else {
            let (epoch, tokens) = self
                .block_on(recv_capture_body_server(upstream))
                .map_err(|e| format!("recv_capture: {e}"))?;
            (epoch, tokens, String::new())
        };
        self.capture_under_epoch(&tenant, epoch, tokens.clone());
        if let Some(down) = downstream {
            self.block_on(async {
                // Bounded — an older peer that meets CaptureV2 errors WITHOUT acking, and an
                // unbounded wait wedges this rank while it holds the downstream lock.
                match tokio::time::timeout(CAPTURE_ACK_TIMEOUT, async {
                    send_capture(down, epoch, &tokens, &tenant)
                        .await
                        .map_err(|e| format!("send_capture: {e}"))?;
                    match crate::dist::recv_kind_client_noting(down, Some(&self.mid_late)).await {
                        Ok(Some(FrameKind::CaptureAck)) => recv_capture_ack_body_client(down)
                            .await
                            .map(|_| ())
                            .map_err(|e| format!("recv_capture_ack: {e}")),
                        Ok(Some(other)) => {
                            Err(format!("expected CaptureAck downstream, got {other:?}"))
                        }
                        Ok(None) => Err("downstream closed during capture-ack".into()),
                        Err(e) => Err(format!("recv_kind (capture-ack): {e}")),
                    }
                })
                .await
                {
                    Ok(r) => r,
                    Err(_) => {
                        // Close on elapse — the late CaptureAck has no sequence number, so a
                        // reused connection would hand it to the next exchange as its reply.
                        down.lock().await.close().await;
                        Err(format!(
                            "capture relay ack timed out after {CAPTURE_ACK_TIMEOUT:?}; \
                             connection dropped to avoid reading the late ack as the next \
                             exchange's reply"
                        ))
                    }
                }
            })?;
        }
        self.block_on(send_capture_ack_upstream(upstream, epoch))
            .map_err(|e| format!("send_capture_ack: {e}"))
    }

    /// Worker RESTORE handler: restore THIS rank's KV from its own capture stash under `epoch`, chain
    /// RESTORE downstream, then ack upstream with the all-or-nothing verdict (local && downstream). Any
    /// miss ⇒ verdict 0 ⇒ the head cold-resets the whole chain (never a partial restore).
    #[cfg(feature = "kv_coord")]
    fn handle_restore(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
    ) -> Result<(), String> {
        let epoch = self
            .block_on(recv_restore_body_server(upstream))
            .map_err(|e| format!("recv_restore: {e}"))?;
        // Drain the plane mailbox FIRST — never `local_ok || self.drain_kv_handoff()`. A cross-chain
        // pull parks this rank's slice in the mailbox while a same-epoch local capture may also
        // exist, so a trailing `||` short-circuits the drain away: the rank warms from its own stale
        // capture, the pulled slice is never applied, and the verdict still reads true — a silent
        // hollow warm that nothing aborts (07d9bf2 / a8fc4b4).
        //
        // Fallback is same-chain. `.get`+clone (not remove) — a repeat warm-resume over the same
        // epoch may restore again.
        let local_ok = if self.drain_kv_handoff(epoch) {
            true
        } else {
            match self.kv_capture.get(&epoch).cloned() {
                Some((_ns, _toks, snap)) => self.runner.restore_kv(&snap).is_ok(),
                None => false,
            }
        };
        let down_ok = if self.is_last() {
            true
        } else if let Some(down) = downstream {
            self.block_on(async {
                send_restore(down, epoch)
                    .await
                    .map_err(|e| format!("send_restore: {e}"))?;
                recv_restore_verdict(down, Some(&self.mid_late)).await
            })
            .unwrap_or_else(|e| {
                warn!(
                    rank = self.rank,
                    epoch, "downstream restore chain failed: {e}"
                );
                false
            })
        } else {
            false
        };
        self.block_on(send_restore_ack_upstream(
            upstream,
            epoch,
            u8::from(local_ok && down_ok),
        ))
        .map_err(|e| format!("send_restore_ack: {e}"))
    }

    /// Cross-chain worker RESTORE handler: the moved-to head shipped THIS rank's pulled slice inline
    /// (the tail has no local capture for a foreign chain's epoch). Decode + restore, chain downstream
    /// for 3+ stages (bare RESTORE — those ranks carry their own slice; 2-stage never hits this), then
    /// ack the all-or-nothing verdict upstream.
    #[cfg(feature = "kv_coord")]
    fn handle_restore_carry(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
    ) -> Result<(), String> {
        let (epoch, blob) = self
            .block_on(recv_restore_carry_body_server(upstream))
            .map_err(|e| format!("recv_restore_carry: {e}"))?;
        // Differentiate the two failure classes: wire corruption (decode) vs
        // an apply failure (restore) — this is the one path where the blob
        // crossed chains, so shape/version skew is the most likely and the
        // least diagnosable. Mirror of the SparseMoE handler.
        let (local_ok, fail) = match crate::ov_kv_coordination::ov_blob_decode(&blob) {
            Some(snap) => match self.runner.restore_kv(&snap) {
                Ok(()) => (true, String::new()),
                Err(e) => (false, format!("restore: {e:?}")),
            },
            None => (false, "decode".to_string()),
        };
        tracing::info!(target: "cascadia::kv", event = "ovmoe_tail_restore_carried",
            rank = self.rank, epoch, ok = local_ok, blob_len = blob.len(),
            reason = %fail);
        let down_ok = if self.is_last() {
            true
        } else if let Some(down) = downstream {
            self.block_on(async {
                send_restore(down, epoch)
                    .await
                    .map_err(|e| format!("send_restore: {e}"))?;
                recv_restore_verdict(down, Some(&self.mid_late)).await
            })
            .unwrap_or_else(|e| {
                warn!(
                    rank = self.rank,
                    epoch, "downstream restore chain failed: {e}"
                );
                false
            })
        } else {
            false
        };
        self.block_on(send_restore_ack_upstream(
            upstream,
            epoch,
            u8::from(local_ok && down_ok),
        ))
        .map_err(|e| format!("send_restore_ack: {e}"))
    }

    /// Worker rank (rank > 0): service one frame from upstream per call.
    fn step_worker(&mut self) -> Vec<(TaskId, Chunk)> {
        if self.peer_disconnected {
            if !relink_worker_step(
                &self.transport,
                &self.runtime_handle,
                self.rank,
                &self.mid_late,
            ) {
                return Vec::new();
            }
            self.peer_disconnected = false;
        }
        let Some(upstream) = self.transport.upstream.clone() else {
            warn!("worker rank has no upstream socket");
            self.peer_disconnected = true;
            std::thread::sleep(WORKER_BACKOFF);
            return Vec::new();
        };
        let downstream = self.transport.downstream.clone();
        let recv = self.block_on(recv_kind_server(&upstream));
        let kind = match classify_worker_recv(recv, &mut self.upstream_seen) {
            WorkerRecv::Frame(k) => k,
            WorkerRecv::Closed => {
                self.peer_disconnected = true;
                return Vec::new();
            }
            WorkerRecv::LinkLost(e) => {
                // Latch: the next step() drops both links and re-accepts
                // (TCP/UDS), or reports the link dead so the relay parks for a
                // re-attach (an injected link, #76).
                warn!("worker upstream link lost: {e}; re-linking");
                self.peer_disconnected = true;
                return Vec::new();
            }
            WorkerRecv::Retry(e) => {
                warn!("worker recv_kind failed: {e}");
                std::thread::sleep(WORKER_BACKOFF);
                return Vec::new();
            }
        };
        let res = match kind {
            FrameKind::Reset => {
                self.runner.reset();
                self.last_rank_history.clear();
                self.last_rank_rng_seeded = false;
                self.mid_sampled = false;
                match downstream.as_ref() {
                    Some(down) => self
                        .block_on(forward_reset(down))
                        .map_err(|e| format!("forward_reset: {e}")),
                    None => Ok(()),
                }
            }
            FrameKind::Forward => self.handle_forward(&upstream, downstream.as_ref(), true),
            FrameKind::ForwardNoSample => {
                self.handle_forward(&upstream, downstream.as_ref(), false)
            }
            // Issue-34 §8: multi-stage capture/restore. CAPTURE snapshots this stage's KV under the
            // head-assigned epoch and relays downstream; RESTORE restores it from the local stash and
            // acks the all-or-nothing verdict upstream. Reuses the engine-agnostic `dist` codec (the
            // frame carries only the epoch + token vector — KV bytes stay per-rank).
            #[cfg(feature = "kv_coord")]
            FrameKind::Capture => self.handle_capture(&upstream, downstream.as_ref(), false),
            #[cfg(feature = "kv_coord")]
            FrameKind::CaptureV2 => self.handle_capture(&upstream, downstream.as_ref(), true),
            #[cfg(feature = "kv_coord")]
            FrameKind::Restore => self.handle_restore(&upstream, downstream.as_ref()),
            #[cfg(feature = "kv_coord")]
            FrameKind::RestoreCarry => self.handle_restore_carry(&upstream, downstream.as_ref()),
            other => Err(format!(
                "worker received unsupported frame {other:?} (MiniMax-M2 has no spec-decode batching)"
            )),
        };
        if let Err(e) = res {
            warn!("worker frame failed: {e}");
            // A failed step: the next masked frame downstream goes full.
            self.mask_send.clear();
            if latch_failed_frame(&self.transport, &self.runtime_handle, Some(kind)) {
                self.peer_disconnected = true;
            } else {
                std::thread::sleep(WORKER_BACKOFF);
            }
        }
        Vec::new()
    }

    /// Handle one Forward frame on a worker rank: run my shells, then
    /// either (last rank) head + sample + Token upstream, or (middle rank)
    /// relay the hidden downstream and pass the returned Token back up.
    /// `sample = false` (ForwardNoSample, prefill-intermediate): still run
    /// my shells (state must advance), but the last rank skips
    /// head+sample+history and returns a dummy Token(-1).
    fn handle_forward(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
        sample: bool,
    ) -> Result<(), String> {
        let (past_seq_len, sampling_cfg, push_history, step) = self
            .block_on(crate::dist::recv_forward_step_body_server(upstream))
            .map_err(|e| format!("recv_forward_body: {e}"))?;
        // Structured output: a masked step carries mask columns after the
        // hidden (sampling frames only).
        let (hidden_f32, _shape, cols) = step
            .split(self.runner.hidden_size())
            .inspect_err(|_| self.mask_recv.clear())?;
        if cols.is_some() && !sample {
            self.mask_recv.clear();
            return Err("a ForwardNoSample frame carries a mask; only sampling frames may".into());
        }
        // A repeat marker resolves here, before any layer runs; one with no
        // mask to repeat is answered at once.
        let cols = cols.map(|c| self.mask_recv.resolve(c));
        if let Some(c) = cols.as_ref().filter(|c| c.is_repeat()) {
            return self
                .block_on(crate::dist::send_mask_miss_upstream(upstream, c.tag(0)))
                .map_err(|e| format!("send_token_ack (mask miss): {e}"));
        }
        // The mask-support probe: answered (the last rank) or passed on (a
        // middle) before any layer runs or any state moves.
        if let Some(c) = cols.as_ref().filter(|c| crate::dist::is_mask_probe(c)) {
            let down = if self.is_last() {
                None
            } else {
                Some(downstream.ok_or("mid rank missing downstream")?)
            };
            let budget =
                crate::dist::mid_mask_budget(self.mask_probe_timeout, self.rank, self.total);
            return self.block_on(crate::dist::answer_mask_probe(
                upstream,
                down.map(|d| &**d),
                c,
                past_seq_len,
                &sampling_cfg,
                &hidden_f32,
                push_history,
                budget,
                &self.mid_late,
            ));
        }
        let pos = past_seq_len as usize;
        let hidden = self
            .runner
            .forward_layers(hidden_f32, pos)
            .map_err(|e| format!("forward: {e}"))?;
        if self.is_last() {
            if !sample {
                return self
                    .block_on(send_token_upstream(upstream, -1))
                    .map_err(|e| format!("send_token (nosample ack): {e}"));
            }
            let logits = self
                .runner
                .head_logits(&hidden)
                .map_err(|e| format!("head: {e}"))?;
            if !self.last_rank_rng_seeded {
                self.last_rank_rng = crate::sampling::init_rng(sampling_cfg.seed);
                self.last_rank_rng_seeded = true;
            }
            if let Some(cols) = cols.as_ref() {
                let (token, tag) = masked_tail_reply(
                    &logits,
                    &mut self.last_rank_history,
                    &sampling_cfg,
                    &mut self.last_rank_rng,
                    cols,
                    0,
                    push_history,
                );
                return self
                    .block_on(crate::dist::send_token_ack_upstream(
                        upstream, token, tag, MASK_ACK,
                    ))
                    .map_err(|e| format!("send_token_ack: {e}"));
            }
            // A DISCARDED prefill sample must not advance the RNG. `sample` draws one uniform per
            // call when temperature > 0, and a warm-resumed run skips `warm_prefix` of these
            // forwards — so drawing here left the warm run's RNG at a different offset and made
            // warm != cold for every temperature > 0 request (invisible to the greedy cert). The
            // head throws these tokens away, so take the deterministic argmax via a temperature-0
            // config, which returns before touching the RNG.
            let token = if push_history {
                crate::sampling::sample_unmasked(
                    &logits,
                    &self.last_rank_history,
                    &sampling_cfg,
                    &mut self.last_rank_rng,
                )
            } else {
                let mut discard_cfg = sampling_cfg.clone();
                discard_cfg.temperature = 0.0;
                crate::sampling::sample_unmasked(
                    &logits,
                    &self.last_rank_history,
                    &discard_cfg,
                    &mut self.last_rank_rng,
                )
            };
            // Only kept (generated) tokens enter the rep-penalty history — discarded prefill samples
            // do not. Keeps the window generated-only (matching single-stage) so a warm-resumed run,
            // which skips the prefill forwards, is byte-identical to a cold one.
            if push_history {
                self.last_rank_history.push(token);
            }
            self.block_on(send_token_upstream(upstream, token))
                .map_err(|e| format!("send_token: {e}"))?;
            Ok(())
        } else {
            let down = downstream.ok_or("mid rank missing downstream")?;
            let h = self.runner.hidden_size() as u32;
            // A masked step's wait here must end before the one upstream does,
            // so an unacknowledged step reaches rank 0 as such: the head's
            // budget for this step, shortened by this rank's place.
            let mid_budget =
                mid_forward_budget(&mut self.mid_sampled, sample, self.rank, self.total);
            if let Some(cols) = cols {
                // Relay the mask; pass the reply up only as acknowledged by
                // the stages below.
                return self.block_on(async {
                    crate::dist::send_forward_step(
                        down,
                        FrameKind::Forward,
                        past_seq_len,
                        &sampling_cfg,
                        &hidden,
                        [1, 1, h],
                        push_history,
                        Some(&cols),
                        Some(&self.mask_send),
                    )
                    .await
                    .map_err(|e| format!("send_forward: {e}"))?;
                    crate::dist::relay_masked_token_reply(
                        upstream,
                        down,
                        mid_budget,
                        cols.tag(0),
                        &self.mid_late,
                        Some(&self.mask_send),
                    )
                    .await
                });
            }
            self.block_on(async {
                if sample {
                    send_forward(
                        down,
                        past_seq_len,
                        &sampling_cfg,
                        &hidden,
                        [1, 1, h],
                        push_history,
                    )
                    .await
                    .map_err(|e| format!("send_forward: {e}"))?;
                } else {
                    send_forward_nosample(down, past_seq_len, &sampling_cfg, &hidden, [1, 1, h])
                        .await
                        .map_err(|e| format!("send_forward_nosample: {e}"))?;
                }
                let t = crate::dist::recv_token_relay(down, Some(&self.mid_late)).await?;
                crate::dist::send_owed_late_ack(upstream, &self.mid_late)
                    .await
                    .map_err(|e| format!("relay late ack: {e}"))?;
                send_token_upstream(upstream, t)
                    .await
                    .map_err(|e| format!("relay token: {e}"))?;
                Ok(())
            })
        }
    }
}

impl Engine for OvMoeEngine {
    fn warmup(&mut self) {
        // Only rank 0 (single-stage or the API rank) self-warms; worker
        // ranks are warmed by the first real generation's prefill, which
        // drives the whole ring in lockstep.
        if self.total == 1 {
            if let Some(tok) = self.tokenizer.as_ref() {
                let ids: Vec<u32> = tok
                    .encode("Hello", false)
                    .map(|e| e.get_ids().to_vec())
                    .unwrap_or_else(|_| vec![1]);
                let _ = self.runner.generate_argmax(&ids, 1);
                info!("warmup: generated 1 token (MiniMax-M2)");
            }
        }
    }

    fn submit(&mut self, mut task: GenerationTask) -> EngineResult<()> {
        if self.rank != 0 {
            return Err(EngineError::InvalidConfig(
                "only rank 0 accepts tasks; worker ranks drive themselves from upstream frames"
                    .into(),
            ));
        }
        if self.pending.len() >= OV_MAX_PENDING {
            return Err(EngineError::QueueFull {
                queued: self.pending.len(),
                cap: OV_MAX_PENDING,
            });
        }
        if let Some(compiled) = self.grammar.admit(&mut task)? {
            self.grammars.insert(task.task_id.clone(), compiled);
        }
        self.pending.push_back(task);
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        // Same as SparseMoEEngine: drop queued tasks; free the active slot if
        // it belongs to this task (a zombie here never trips the runner's
        // empty-step guard — produced is counted before the cancelled-filter).
        if self.active_ov.as_ref().is_some_and(|a| &a.id == task_id) {
            self.active_ov = None;
        }
        self.pending.retain(|t| &t.task_id != task_id);
        self.grammars.remove(task_id);
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        // step_single_stage / step_first handle their own errors terminally
        // (the driver emits a final-marker chunk), so they never surface Err.
        if self.total <= 1 {
            return Ok(self.step_single_stage());
        }
        if self.rank == 0 {
            return Ok(self.step_first());
        }
        // Worker rank over TCP/UDS: a latched disconnect re-links in place, as
        // SparseMoEEngine::step's does.
        if !self.upstream_injected {
            return Ok(self.step_worker());
        }
        // Over an injected upstream (#76): `worker_step` reports a latched link on
        // every step, so the relay parks for a re-attach.
        let was_latched = self.peer_disconnected;
        let produced = if was_latched {
            Vec::new()
        } else {
            self.step_worker()
        };
        close_injected_links_on_latch(
            was_latched,
            self.peer_disconnected,
            &self.transport,
            &self.runtime_handle,
        );
        worker_step(self.peer_disconnected, produced)
    }

    /// Issue #76: see `SparseMoEEngine::reattach_streams`. OvMoe resets KV via
    /// `OvMoeRunner::reset` (the same call its Reset-frame handler uses).
    fn reattach_streams(&mut self, links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        let (up, down) = (links.upstream.is_some(), links.downstream.is_some());
        self.transport.reattach(&self.runtime_handle, links)?;
        forget_replaced_mask_links!(self, up, down);
        self.peer_disconnected = false;
        // See `SparseMoEEngine::reattach_streams`.
        self.upstream_injected = self.transport.injected_sides().0;
        self.upstream_seen = true;
        self.active_ov = None;
        self.runner.reset();
        #[cfg(feature = "kv_coord")]
        {
            self.kv_handoff_mailbox.discard_any();
        }
        Ok(())
    }

    #[cfg(feature = "kv_coord")]
    fn kv_coordination(&mut self) -> Option<&mut dyn cascadia_engine::KvCoordination> {
        Some(self)
    }

    #[cfg(feature = "kv_coord")]
    fn kv_holder(&self) -> Option<std::sync::Arc<dyn cascadia_engine::KvSnapshotHolder>> {
        Some(std::sync::Arc::new(
            crate::ov_kv_coordination::OvMoeKvHolder {
                cache: std::sync::Arc::clone(&self.kv_share),
                // Plane-level fp (model-identity only): a cross-chain pull asserts the moved-to head's fp
                // for EVERY rank's GET, so this tail holder must match despite its per-stage layer span.
                model_fp: self.runner.fingerprint().plane_digest(),
            },
        ))
    }

    #[cfg(feature = "kv_coord")]
    fn kv_handoff(&self) -> Option<std::sync::Arc<dyn cascadia_engine::KvWarmHandoff>> {
        Some(std::sync::Arc::clone(&self.kv_handoff_mailbox)
            as std::sync::Arc<dyn cascadia_engine::KvWarmHandoff>)
    }
}

/// Cross-chain (Issue-34 Option C) warm-pull for OvMoe: NEGOTIATE→GET→insert, mirroring
/// `SparseMoEEngine` but over the OPAQUE f32 wire (see `ov_kv_coordination`).
#[cfg(feature = "kv_coord")]
impl cascadia_engine::KvCoordination for OvMoeEngine {
    fn model_fingerprint(&self) -> u64 {
        // Plane-level (model-identity only) so a moved-to head's single asserted fp matches EVERY
        // prior-chain rank's holder/export (each rank has a different per-stage layer span).
        self.runner.fingerprint().plane_digest()
    }

    fn layout_version(&self) -> u16 {
        cascadia_kv_wire::OPAQUE_KV_LAYOUT
    }

    fn engine_rev(&self) -> u64 {
        crate::ov_kv_coordination::KV_ENGINE_REV
    }

    fn tokenize(&self, text: &str) -> Option<Vec<i32>> {
        let enc = self.tokenizer.as_ref()?.encode(text, true).ok()?;
        Some(enc.get_ids().iter().map(|&u| u as i32).collect())
    }

    fn lookup(&mut self, partner: &str, token_ids: &[i32]) -> Option<(u64, u32)> {
        if !self.kv_prefix_cache.enabled() {
            return None;
        }
        let fp = self.runner.fingerprint();
        let prompt: Vec<i64> = token_ids.iter().map(|&t| i64::from(t)).collect();
        // Namespaced (issue-34 H.1a): a cross-tenant NEGOTIATE reads as an empty cache, not a
        // truncated length — see `OvMoeKvPrefixCache::lookup_ns`.
        let (snap, _) = self.kv_prefix_cache.lookup_ns(partner, &prompt, &fp)?;
        let len = snap.past_seq_len;
        let prefix = token_ids.get(..len)?.to_vec();
        let epoch = crate::kv_coordination::synth_epoch(&prefix);
        self.kv_offers.stash(partner, epoch, prefix, snap);
        Some((epoch, len as u32))
    }

    fn export(
        &mut self,
        partner: &str,
        expected_epoch: u64,
        expected_len: u32,
    ) -> Option<(cascadia_kv_wire::Manifest, Vec<(Vec<u8>, Vec<u8>)>)> {
        // Plane-level fp so a cross-chain consumer validating against the moved-to head's fp accepts
        // this (differently-sliced) rank's manifest.
        let model_fp = self.runner.fingerprint().plane_digest();
        let (prefix, snap) = if let Some(off) = self.kv_offers.take(partner, expected_epoch) {
            off
        } else if let Some((cap_ns, tokens, snap)) = self.kv_capture.get(&expected_epoch) {
            // Tagged captures are confined to their tenant; untagged ("" — legacy v1 frames and
            // tenant-less turns) serve any partner, keeping the certified cross-chain pull
            // unchanged. See `SparseMoEEngine::export`.
            if !cap_ns.is_empty() && cap_ns != partner {
                tracing::info!(target: "cascadia::kv", event = "kv_serve_ns_mismatch",
                    epoch = expected_epoch);
                return None;
            }
            (tokens.clone(), snap.clone())
        } else {
            return None;
        };
        if snap.past_seq_len as u32 != expected_len {
            return None;
        }
        Some(crate::ov_kv_coordination::ov_snapshot_to_wire(
            &prefix,
            &snap,
            partner,
            model_fp,
            expected_epoch,
        ))
    }

    fn insert(
        &mut self,
        partner: &str,
        manifest: &cascadia_kv_wire::Manifest,
        payloads: &[(Vec<u8>, Vec<u8>)],
    ) -> Result<(), ()> {
        let snap = crate::ov_kv_coordination::ov_wire_to_snapshot(manifest, payloads).ok_or(())?;
        // Stage under the CONTENT EPOCH too. `apply_warm_resume` — the plane's commit — reads
        // `kv_capture[epoch]`, but this only wrote the prefix cache (keyed by tokens), so a plane
        // consumer-insert staged a slice the commit could never find and EVERY plane warm-resume
        // silently voted cold. Done before the `enabled()` early-return: the plane path needs the
        // staging even where the prefix cache is off (sharded/total>1). Bounded by the same cap as
        // `capture_under_epoch` so staging cannot grow unbounded.
        {
            let epoch = crate::kv_coordination::synth_epoch(&manifest.token_ids);
            let cap = self.kv_prefix_cache.capacity().max(1);
            while self.kv_capture.len() >= cap && !self.kv_capture.contains_key(&epoch) {
                let Some(k) = self.kv_capture.keys().next().copied() else {
                    break;
                };
                self.kv_capture.remove(&k);
            }
            // Tagged with the ASSERTED partner, never `manifest.partner` — see
            // `SparseMoEEngine::insert` for the full rationale (§12.10.0a).
            self.kv_capture.insert(
                epoch,
                (
                    partner.to_string(),
                    manifest.token_ids.clone(),
                    snap.clone(),
                ),
            );
        }
        if !self.kv_prefix_cache.enabled() {
            return Ok(());
        }
        let fp = self.runner.fingerprint();
        let prefix: Vec<i64> = manifest.token_ids.iter().map(|&t| i64::from(t)).collect();
        // Mirror into the holder cache so a busy engine still serves this prefix lock-free. Tagged
        // with the ASSERTED partner (H.1b §12.10.0a) — never manifest.partner, which the serving
        // holder stamps and nothing validates.
        self.kv_share
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prefix
            .insert_pulled(partner, prefix.clone(), &fp, snap.clone());
        self.kv_prefix_cache
            .insert_pulled(partner, prefix, &fp, snap);
        Ok(())
    }

    fn stash_downstream_rank(
        &mut self,
        _rank: u16,
        manifest: &cascadia_kv_wire::Manifest,
        payloads: &[(Vec<u8>, Vec<u8>)],
    ) -> Result<(), ()> {
        // Issue-34 cross-chain multi-stage: a DOWNSTREAM rank's pulled slice can't be applied on this
        // (head) rank locally; stash it under the content epoch so `forward_restore_downstream` ships it
        // inline via RESTORE_CARRY. Decode eagerly so a corrupt pull votes fail here (not mid-restore).
        let Some(snap) = crate::ov_kv_coordination::ov_wire_to_snapshot(manifest, payloads) else {
            tracing::warn!(target: "cascadia::kv", event = "kv_carry_stash_rejected",
                reason = "decode", rank = _rank, n_payloads = payloads.len());
            return Err(());
        };
        let blob = crate::ov_kv_coordination::ov_blob_encode(&snap);
        let epoch = crate::kv_coordination::synth_epoch(&manifest.token_ids);
        tracing::info!(target: "cascadia::kv", event = "kv_carry_stash", epoch, rank = _rank,
            bytes = blob.len(), n_tokens = manifest.token_ids.len());
        // Carried-slice RESTORE addresses each downstream rank BY EPOCH, and every rank's manifest in
        // one pull shares the same token_ids ⇒ the same epoch. With >1 downstream rank (a 3+-stage
        // chain) a second rank's blob would overwrite the first, and `restore_kv` checks only layer
        // COUNT — so a rank could restore ANOTHER rank's KV (silent wrong output). Reject a colliding
        // stash of a DIFFERENT blob ⇒ that rank votes cold ⇒ clean all-or-nothing cold, never a
        // wrong-rank restore. A 2-stage chain has one downstream rank and never collides; an idempotent
        // same-blob re-stash (retry) is allowed. (3+-stage carried restore needs per-rank keying — a
        // follow-up; today it degrades to a safe cold.)
        if let Some(existing) = self.kv_downstream.get(&epoch) {
            let same = existing == &blob;
            if !same {
                tracing::warn!(target: "cascadia::kv", event = "kv_carry_stash_rejected",
                    reason = "epoch_collision", epoch, rank = _rank);
            }
            return if same { Ok(()) } else { Err(()) };
        }
        let cap = self.kv_prefix_cache.capacity().max(1);
        // (`epoch` is never already present here — the collision guard above
        // returned for that case.) Eviction silently downgrades the dropped
        // epoch's future cross-chain restore to cold, so it must be visible.
        while self.kv_downstream.len() >= cap {
            let Some(k) = self.kv_downstream.keys().next().copied() else {
                break;
            };
            self.kv_downstream.remove(&k);
            tracing::warn!(target: "cascadia::kv", event = "kv_carry_stash_evicted",
                evicted_epoch = k, for_epoch = epoch, cap);
        }
        self.kv_downstream.insert(epoch, blob);
        Ok(())
    }

    fn apply_warm_resume(&mut self, epoch: u64) -> bool {
        // Drain FIRST — the node parks EVERY rank's slice, rank 0 included, so a `||` here would let
        // a stale local capture mask the pulled one. See `handle_restore`.
        let local_ok = if self.drain_kv_handoff(epoch) {
            true
        } else {
            match self.kv_capture.get(&epoch).cloned() {
                Some((_ns, _t, snap)) => self.runner.restore_kv(&snap).is_ok(),
                None => false,
            }
        };
        if !local_ok {
            return false;
        }
        self.forward_restore_downstream(epoch)
    }
}

// ---------------------------------------------------------------------
// DeepSeek-V4 (dsv4) engine — same pipeline shape as the MiniMax-M2
// engine above: rank 0 tokenizes + drives one wire round-trip per token
// (prompt included; validated equivalent to batch prefill), workers run
// their layer slice, the last rank samples and returns the token. The
// hidden on the wire is the flattened HC copies (hc * dim f32); token
// ids never leave rank 0 (hash-gate layers are always in stage 0).
// ---------------------------------------------------------------------

use crate::staged::StagedRunner;

/// dsv4's concrete engine (historical name kept for its tests + build()).
pub type Dsv4Engine = PipelineEngine<crate::dsv4::stage::Dsv4Runner>;

/// Arch-agnostic pipeline engine over a [`StagedRunner`]: rank 0 tokenizes +
/// drives one wire round-trip per token (prompt included), workers run their
/// layer slice, the last rank samples. Shared by the dsv4 and glm5 Rust shells
/// (minimax keeps its own engine — different disconnect semantics).
pub struct PipelineEngine<R: StagedRunner> {
    runner: R,
    tokenizer: Option<Tokenizer>,
    pending: VecDeque<GenerationTask>,
    transport: StageTransport,
    runtime_handle: tokio::runtime::Handle,
    rank: u32,
    total: u32,
    /// Set on a worker rank when its upstream link is dead (a clean close, a
    /// link the transport dropped, or a protocol violation escalated to one).
    /// Over TCP/UDS the next step re-links in place (`relink_worker`). Over an
    /// injected upstream (#76) every `step()` returns a connection-fatal `Err`
    /// at once (see `worker_step`) until `reattach_streams` clears it.
    peer_disconnected: bool,
    /// Set once a frame has arrived from the previous rank: after that, a
    /// `NotConnected` upstream is a dropped link, not a rank that has yet to dial in.
    /// Starts set for an injected upstream (#76), which arrives connected.
    upstream_seen: bool,
    /// Issue #76: the upstream is an injected stream (fixed at connect), so a
    /// latched link waits for a re-attach instead of re-linking in place.
    upstream_injected: bool,
    /// Rank 0 only: earliest time for the next downstream re-dial while the
    /// link is down (see `redial_downstream`).
    redial_next: Option<Instant>,
    /// Rank 0 only: tasks this engine is handling (queued, streaming, frames in
    /// flight). The link keeper touches the downstream socket only at zero.
    link_busy: Arc<std::sync::atomic::AtomicUsize>,
    /// Bumped by the link keeper each time it re-dialed; lets `step` see that
    /// a failure it latched has already been repaired.
    link_epoch: Arc<std::sync::atomic::AtomicU64>,
    seen_link_epoch: u64,
    /// Dropping this (with the engine) ends the link keeper task.
    link_keeper: Option<Arc<()>>,
    disconnect_reported: bool,
    last_rank_history: Vec<i64>,
    last_rank_rng: u64,
    last_rank_rng_seeded: bool,
    /// Rank-0 KV-prefix index: `((tenant, cached prompt prefix tokens), its
    /// key)`. Insertion-ordered LRU capped at `prefix_cap` (counted across all
    /// tenants), in lockstep with every rank's `SliceKvCache`, so a rank-0 index
    /// hit is guaranteed still cached on all ranks. An entry is only reused by a
    /// request of the same `GenerationTask::tenant`, so one tenant never
    /// resumes from (or times a hit on) another's prompt. Unused unless the
    /// runner enables prefix caching.
    prefix_index: Vec<((String, Vec<u32>), u64)>,
    prefix_next_key: u64,
    prefix_cap: usize,
    /// In-flight streamed generation for rank 0. `None` between tasks; `Some`
    /// while a task is decoding token-by-token (one `Chunk::token` per `step`).
    /// Rank 0 serves ONE task at a time (as the monolithic driver did): a new
    /// task is popped from `pending` only when this is `None`.
    active: Option<PipeActive>,
    /// Multi-stream decode (single stage or pipeline): up to `stream_cap`
    /// tasks decode together, one token each per `step`, the runner batching
    /// their MoE rows. Empty / 0 = the one-task path above.
    streams: Vec<StreamActive>,
    stream_cap: usize,
    /// Last rank of a multi-stream pipeline: one sampler per open slot.
    stream_samplers: HashMap<usize, StreamSampler>,
    /// Rank 0: id of the last stream frame sent (replies must echo it).
    stream_batch_seq: u32,
    /// Rank 0 of a pipeline: streams are split into this many groups, each
    /// with its own micro-batch frame in flight, so every rank works on a
    /// different group's frame at once. One `step` serves every group in
    /// turn, in a fixed order, which keeps the single reply FIFO in order.
    /// 1 = one frame in flight (no overlap). Pays off because a rank's cost
    /// per frame is a fixed part plus a per-row part: G smaller frames in
    /// flight finish sooner than one big one through R ranks in series.
    stream_groups: usize,
    /// Rank 0: frames sent and not yet answered, per group, in send order.
    stream_inflight: Vec<VecDeque<StreamInFlight>>,
    /// New streams admitted (prefilled) per `step`, so a burst of prompts
    /// cannot stall the streams already decoding for many prefills at once.
    stream_admit_per_step: usize,
    /// Aggregate-throughput window: tokens emitted and wall time since the
    /// last multi-stream log line.
    stream_log: (u64, Duration, u64),
    /// Per-window time account of this rank (`CASCADIA_STAGE_PROFILE_SECS`).
    stage_profile: Option<StageProfile>,
    /// Issue #76: the EP driver's per-worker connections — a clone of the same
    /// `ep_clients` Vec handed to `EpClient::new` at build, so `reattach_streams`
    /// can swap a dead worker's link inside the `Arc` the `EpClient` holds.
    /// Empty on every non-EP-driver stage.
    ep_links: Vec<Arc<TokioMutex<ActivationClient>>>,
    /// Structured output: the grammar factory, and each queued json task's
    /// grammar (compiled at `submit`, taken when the task starts).
    grammar: GrammarSlot,
    grammars: HashMap<TaskId, CompiledGrammar>,
    /// Rank 0 of a pipeline: tags of masked steps and the "can't mask" latch.
    stage_masks: StageMasks,
    /// Middle rank: a late acknowledged reply it dropped, owed upstream.
    mid_late: crate::dist::MaskLatch,
    /// Rank 0 and middles: the last single-row mask sent downstream, so a
    /// repeat goes as the short marker.
    mask_send: crate::dist::MaskSendLink,
    /// Workers: the last single-row mask decoded from upstream, which a
    /// marker stands for.
    mask_recv: crate::dist::MaskRecvLink,
    /// Rank 0: the current downstream link acknowledged a masked single-row
    /// `Forward`, so every stage on it masks. Until then only that frame
    /// carries a mask: a stage on an older build survives a masked `Forward`
    /// it can't decode, but exits on a batched or stream frame it can't
    /// decode, and its stage reloads. Cleared on every re-dial.
    mask_evidence: bool,
    /// Rank 0 with streams: since when the json request at the front of
    /// `pending` has waited for an idle link to probe (see
    /// [`JSON_PROBE_PATIENCE`]).
    probe_wait_since: Option<Instant>,
    /// How long rank 0 waits for the answer to a mask-support probe; a
    /// middle waits its share of it ([`crate::dist::mid_mask_budget`]).
    mask_probe_timeout: Duration,
    /// Rank 0: a late answer its downstream link still owes after a probe
    /// went unanswered, which the idle checks read instead of taking the
    /// link for dead. Shared with the link keeper.
    owed_late: Arc<crate::dist::OwedLateReply>,
    /// How often the link keeper looks at an idle downstream link.
    link_check_every: Duration,
}

/// Per-slot sampling state on the last rank (the driver keeps the tokens).
struct StreamSampler {
    cfg: crate::sampling::SamplingConfig,
    history: Vec<i64>,
    rng: u64,
}

/// Header of one prompt window on a worker: a whole `StreamOpen`
/// (`flags: None`) or a `StreamFeed` window with its flags.
struct StreamWindow {
    batch_id: u32,
    slot: u32,
    rows: u32,
    flags: Option<u32>,
    sampling_cfg: crate::sampling::SamplingConfig,
}

/// Prompt rows per prefill frame of the multi-stream pipeline
/// (`CASCADIA_STREAMS_PREFILL_WINDOW`, default 128, at most
/// [`crate::dist::MAX_STREAM_ROWS`]). A longer prompt travels as several
/// windows back to back, so the ranks work on it at the same time, and other
/// streams' decode frames pass between its windows.
fn stream_prefill_window_rows() -> usize {
    use std::sync::OnceLock;
    static W: OnceLock<usize> = OnceLock::new();
    *W.get_or_init(|| {
        env_count(
            "CASCADIA_STREAMS_PREFILL_WINDOW",
            std::env::var("CASCADIA_STREAMS_PREFILL_WINDOW")
                .ok()
                .as_deref(),
            1,
            crate::dist::MAX_STREAM_ROWS as usize,
            128,
        )
    })
}

/// Parse a count from the env value `raw` of `name`. Unset or empty gives
/// `default`. A value that is not a number or is below `min` gives `default`;
/// a value above `max` gives `max`. Both cases log a warning.
fn env_count(name: &str, raw: Option<&str>, min: usize, max: usize, default: usize) -> usize {
    let raw = match raw.map(str::trim) {
        None | Some("") => return default,
        Some(r) => r,
    };
    let used = match raw.parse::<usize>() {
        Ok(v) if v < min => default,
        Ok(v) if v > max => max,
        Ok(v) => return v,
        Err(_) => default,
    };
    warn!(env = name, value = raw, used, "ignoring invalid env value");
    used
}

/// A stream frame rank 0 has sent and is owed a `StreamTokens` reply for.
struct StreamInFlight {
    batch_id: u32,
    /// Slots in row order (one for a `StreamOpen`).
    slots: Vec<usize>,
    open: bool,
    sent_at: Instant,
    /// The frame carried masks: its reply must be acknowledged.
    masked: bool,
}

/// Where a multi-stream pipeline rank's wall time goes, logged once per
/// window while frames flow (`CASCADIA_STAGE_PROFILE_SECS=<n>`; unset or 0 =
/// off). A pipeline runs at the pace of its slowest stage, and from outside
/// every rank looks equally "busy serving": this is how to tell the rank that
/// computes all the time from the ranks that wait for it, and compute from
/// I/O (expert cache misses) from the wire.
///
/// `wait` is time blocked with nothing to do: a worker on its sockets, rank 0
/// on the reply of the group whose turn it is. `round trip` (rank 0) is frame
/// sent to reply read, i.e. the ring's latency under load, which exceeds the
/// ranks' summed compute by whatever the frame spent queued behind other
/// groups' frames and the reply spent behind a busy mid rank.
struct StageProfile {
    every: Duration,
    since: Instant,
    wait: Duration,
    recv: Duration,
    compute: Duration,
    max_compute: Duration,
    prefill: Duration,
    head: Duration,
    send: Duration,
    relay: Duration,
    emit: Duration,
    round_trip: Duration,
    max_round_trip: Duration,
    frames: u64,
    rows: u64,
    opens: u64,
    open_rows: u64,
    relays: u64,
    replies: u64,
    runner: crate::staged::RunnerProfile,
}

impl StageProfile {
    fn from_env() -> Option<Self> {
        let secs = std::env::var("CASCADIA_STAGE_PROFILE_SECS")
            .ok()?
            .parse::<u64>()
            .ok()
            .filter(|&s| s > 0)?;
        Some(Self::new(Duration::from_secs(secs)))
    }

    fn new(every: Duration) -> Self {
        Self {
            every,
            since: Instant::now(),
            wait: Duration::ZERO,
            recv: Duration::ZERO,
            compute: Duration::ZERO,
            max_compute: Duration::ZERO,
            prefill: Duration::ZERO,
            head: Duration::ZERO,
            send: Duration::ZERO,
            relay: Duration::ZERO,
            emit: Duration::ZERO,
            round_trip: Duration::ZERO,
            max_round_trip: Duration::ZERO,
            frames: 0,
            rows: 0,
            opens: 0,
            open_rows: 0,
            relays: 0,
            replies: 0,
            runner: crate::staged::RunnerProfile::default(),
        }
    }

    /// A wait longer than a window is the pipeline idling between requests,
    /// not a stage waiting for work: report what the window held before the
    /// gap (the tail of the last request would otherwise be logged minutes
    /// later with the idle time in it) and start over after it.
    fn waited(
        &mut self,
        d: Duration,
        rank: u32,
        total: u32,
        runner: impl FnOnce() -> Option<crate::staged::RunnerProfile>,
    ) {
        if d < self.every {
            self.wait += d;
            return;
        }
        if self.active() {
            self.since += d;
            self.log(rank, total, runner());
        }
        self.restart();
    }

    fn active(&self) -> bool {
        self.frames + self.opens + self.relays > 0
    }

    fn decoded(&mut self, rows: usize, compute: Duration) {
        self.frames += 1;
        self.rows += rows as u64;
        self.compute += compute;
        self.max_compute = self.max_compute.max(compute);
    }

    fn replied(&mut self, round_trip: Duration) {
        self.replies += 1;
        self.round_trip += round_trip;
        self.max_round_trip = self.max_round_trip.max(round_trip);
    }

    fn restart(&mut self) {
        let runner = self.runner;
        *self = Self::new(self.every);
        self.runner = runner;
    }

    fn flush(&mut self, rank: u32, total: u32, now: Option<crate::staged::RunnerProfile>) {
        if self.since.elapsed() < self.every {
            return;
        }
        if self.active() {
            self.log(rank, total, now);
        } else if let Some(now) = now {
            self.runner = now;
        }
        self.restart();
    }

    fn log(&mut self, rank: u32, total: u32, now: Option<crate::staged::RunnerProfile>) {
        let window = self.since.elapsed();
        let now = now.unwrap_or(self.runner);
        let was = self.runner;
        self.runner = now;
        let ms = |d: Duration| (d.as_secs_f64() * 1e3).round() as u64;
        let ns_ms = |a: u64, b: u64| a.saturating_sub(b) / 1_000_000;
        info!(
            rank,
            total,
            window_ms = ms(window),
            frames = self.frames,
            rows = self.rows,
            opens = self.opens,
            open_rows = self.open_rows,
            wait_ms = ms(self.wait),
            recv_ms = ms(self.recv),
            compute_ms = ms(self.compute),
            max_compute_ms = ms(self.max_compute),
            prefill_ms = ms(self.prefill),
            head_ms = ms(self.head),
            send_ms = ms(self.send),
            relay_ms = ms(self.relay),
            relays = self.relays,
            emit_ms = ms(self.emit),
            replies = self.replies,
            round_trip_ms = ms(self.round_trip),
            max_round_trip_ms = ms(self.max_round_trip),
            attn_ms = ns_ms(now.decode_attn_ns, was.decode_attn_ns),
            mlp_ms = ns_ms(now.decode_mlp_ns, was.decode_mlp_ns),
            prefill_attn_ms = ns_ms(now.prefill_attn_ns, was.prefill_attn_ns),
            prefill_mlp_ms = ns_ms(now.prefill_mlp_ns, was.prefill_mlp_ns),
            ov_attn_ms = ns_ms(now.ov_attn_ns, was.ov_attn_ns),
            ov_attn_calls = now.ov_attn_calls.saturating_sub(was.ov_attn_calls),
            ov_head_ms = ns_ms(now.ov_head_ns, was.ov_head_ns),
            cache_hits = now.cache_hits.saturating_sub(was.cache_hits),
            cache_misses = now.cache_misses.saturating_sub(was.cache_misses),
            cache_mib = now.cache_retained_mib,
            cache_cap_mib = now.cache_capacity_mib,
            "stage profile"
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StreamState {
    /// A long prompt whose windows are still being sent (`feed` holds the
    /// rest); nothing is owed for it yet (pipeline only).
    Feeding,
    /// `StreamOpen` sent, first token not back yet (pipeline only).
    Prefilling,
    /// `next` holds a token to emit and forward.
    Ready,
    /// A decode frame carrying this stream is in flight (pipeline only).
    InFlight,
}

/// One task inside the multi-stream scheduler: its slot in the runner, its
/// own sampling state, and the token sampled but not yet emitted (`next`),
/// mirroring `PipeActive` per stream.
struct StreamActive {
    id: TaskId,
    slot: usize,
    /// Pipeline: the micro-batch group this stream rides in.
    group: usize,
    state: StreamState,
    /// Cancelled while a frame was in flight: retire silently once it lands.
    cancelled: bool,
    cfg: crate::sampling::SamplingConfig,
    history: Vec<i64>,
    rng: u64,
    max_new: usize,
    started: Instant,
    prefill_s: f64,
    decode_started: Instant,
    prompt_len: usize,
    next: i64,
    /// Absolute position the next forward of this stream occupies.
    pos: usize,
    generated: Vec<u32>,
    emitted: usize,
    /// Pipeline, long prompts: the prompt tokens not sent yet (`Feeding`).
    feed: VecDeque<u32>,
    /// Structured output: the stream's matcher (json tasks only), advanced
    /// over `next` when it is sampled, and whether the JSON is complete.
    grammar: Option<GrammarMask>,
    grammar_finished: bool,
    /// Drops a best-effort grammar that fails mid-generation.
    best_effort: BestEffort,
}

/// Rank-0 per-token streaming state: everything the decode loop threaded as
/// locals in the old monolithic `step_first`, persisted across `step()` calls
/// so each call emits exactly one token. `next` is the token to emit on the
/// NEXT `step` (the prefill sample seeds it); `pos` is the KV position the last
/// forwarded token occupied; `emitted` is the byte length of the decoded output
/// already streamed (for UTF-8-safe delta slicing).
struct PipeActive {
    id: TaskId,
    downstream: Arc<TokioMutex<ActivationClient>>,
    cfg: crate::sampling::SamplingConfig,
    eos: Vec<u32>,
    max_new: usize,
    max_seq: usize,
    started: Instant,
    /// The prompt tokens actually prefilled (`prompt_ids[..n_prefill]`), kept
    /// for the post-decode prefix-cache key.
    prompt_ids: Vec<u32>,
    /// The task's tenant: the post-decode prefix-cache entry is filed under it.
    tenant: String,
    n_prefill: usize,
    next: i64,
    pos: usize,
    generated: Vec<u32>,
    emitted: usize,
    hit_context_cap: bool,
    /// Structured output: the task's matcher (json tasks only), advanced
    /// over each token the last rank returns, and whether the JSON is done.
    grammar: Option<GrammarMask>,
    grammar_finished: bool,
    /// Drops a best-effort grammar that fails mid-generation.
    best_effort: BestEffort,
}

impl<R: StagedRunner> PipelineEngine<R> {
    /// `prefix_cap`: rank-0 KV-prefix-cache depth. `None` defers to
    /// `CASCADIA_GLM5_PREFIX_CACHE`, preserving the env-only behaviour. This
    /// index must stay in lockstep with every rank's `SliceKvCache`, so the
    /// value threaded here is the same one handed to `StageOpts`.
    pub fn new(
        runner: R,
        tokenizer: Option<Tokenizer>,
        transport: StageTransport,
        runtime_handle: tokio::runtime::Handle,
        rank: u32,
        total: u32,
        prefix_cap: Option<usize>,
    ) -> Self {
        // An injected upstream (#76) arrives connected: `NotConnected` on it
        // is a dropped link, never a previous rank that has yet to dial in.
        let upstream_injected = transport.injected_sides().0;
        // The link keeper and `redial_downstream` bump this under the
        // client's lock on every new connection.
        let link_epoch = Arc::new(std::sync::atomic::AtomicU64::new(0));
        Self {
            runner,
            tokenizer,
            pending: VecDeque::new(),
            transport,
            runtime_handle,
            rank,
            total,
            peer_disconnected: false,
            upstream_seen: upstream_injected,
            upstream_injected,
            redial_next: None,
            link_busy: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            link_epoch: link_epoch.clone(),
            seen_link_epoch: 0,
            link_keeper: None,
            disconnect_reported: false,
            last_rank_history: Vec::new(),
            last_rank_rng: 0,
            last_rank_rng_seeded: false,
            prefix_index: Vec::new(),
            prefix_next_key: 0,
            prefix_cap: prefix_cap
                .or_else(|| {
                    std::env::var("CASCADIA_GLM5_PREFIX_CACHE")
                        .ok()
                        .and_then(|s| s.trim().parse::<usize>().ok())
                })
                .unwrap_or(0),
            active: None,
            streams: Vec::new(),
            stream_cap: 0,
            stream_samplers: HashMap::new(),
            stream_batch_seq: 0,
            stream_groups: 1,
            stream_inflight: Vec::new(),
            stream_admit_per_step: 1,
            stream_log: (0, Duration::ZERO, 0),
            stage_profile: None,
            ep_links: Vec::new(),
            grammar: GrammarSlot::default(),
            grammars: HashMap::new(),
            stage_masks: StageMasks::default(),
            mid_late: crate::dist::MaskLatch::default(),
            mask_send: crate::dist::MaskSendLink::on_link(link_epoch.clone()),
            mask_recv: crate::dist::MaskRecvLink::default(),
            mask_evidence: false,
            probe_wait_since: None,
            mask_probe_timeout: cascadia_grammar::MASK_PROBE_TIMEOUT,
            owed_late: Arc::default(),
            link_check_every: IDLE_LINK_CHECK,
        }
    }

    /// Issue #76: the EP driver's worker links, so `reattach_streams` can swap
    /// a dead worker's stream in place: the same Arcs `load` handed
    /// `EpClient::new`. Unset on every other stage.
    pub(crate) fn with_ep_links(
        mut self,
        ep_links: Vec<Arc<TokioMutex<ActivationClient>>>,
    ) -> Self {
        self.ep_links = ep_links;
        self
    }

    /// Structured output: the factory built from rank 0's tokenizer.
    pub(crate) fn set_grammar_slot(&mut self, slot: GrammarSlot) {
        self.grammar = slot;
    }

    /// Enable multi-stream decode with up to `n` concurrent tasks, on a single
    /// stage or on any rank of a pipeline. Returns the capacity actually
    /// configured (0 if the runner cannot batch streams).
    pub fn enable_streams(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        // The multi-stream relay and the rank-0 link keeper peek a link for
        // readiness and re-dial it over TCP; an injected stream (#76) can do
        // neither, and the embedder, not this engine, re-attaches it, which
        // `reattach_streams` refuses while streams are on.
        let (up, down) = self.transport.injected_sides();
        let ep = self
            .ep_links
            .iter()
            .any(|l| l.try_lock().is_ok_and(|c| c.is_injected()));
        if up || down || ep {
            warn!(
                requested = n,
                "multi-stream decode does not run over injected streams; using 0"
            );
            return 0;
        }
        if !self.runner.configure_streams(n) {
            return 0;
        }
        self.stream_cap = self.runner.stream_capacity().min(n);
        self.stream_admit_per_step = env_count(
            "CASCADIA_STREAMS_ADMIT",
            std::env::var("CASCADIA_STREAMS_ADMIT").ok().as_deref(),
            1,
            usize::MAX,
            1,
        );
        // Frames in flight = ranks (rank 0 computes too), unless overridden;
        // never more groups than slots.
        let default_groups = (self.total.max(1) as usize).max(1);
        self.stream_groups = env_count(
            "CASCADIA_STREAMS_INFLIGHT",
            std::env::var("CASCADIA_STREAMS_INFLIGHT").ok().as_deref(),
            1,
            usize::MAX,
            default_groups,
        )
        .min(self.stream_cap)
        .max(1);
        self.stream_inflight = (0..self.stream_groups).map(|_| VecDeque::new()).collect();
        self.stage_profile = StageProfile::from_env();
        if self.stage_profile.is_some() {
            self.runner.enable_profile();
        }
        info!(
            streams = self.stream_cap,
            admit_per_step = self.stream_admit_per_step,
            groups_in_flight = self.stream_groups,
            rank = self.rank,
            total = self.total,
            "multi-stream decode enabled ({})",
            self.runner.arch_name()
        );
        self.spawn_link_keeper();
        self.stream_cap
    }

    /// Rank 0: whether a stream for `id` is still open (for tests).
    #[doc(hidden)]
    pub fn has_stream(&self, id: &TaskId) -> bool {
        self.streams.iter().any(|st| &st.id == id)
    }

    /// Rank 0 of a multi-stream pipeline: keep the downstream link alive while
    /// idle. `step` only runs while a request is being served, so without this
    /// a link that died between requests (the ranks behind restarted) stays
    /// dead until the next request, and until then rank 1 waits for a dial
    /// that never comes, unloaded, and every rank that restarts after it waits
    /// on the one before: seen on an 11-box fleet as ranks 1-5 all "waiting
    /// for the previous rank to dial in" behind a rank 0 that reported
    /// "serving". The keeper only touches the socket while no task is queued,
    /// streaming or in flight (the downstream never sends unsolicited bytes,
    /// so EOF, an error or data on an idle link means dead or out of sync),
    /// holds the client's lock while it probes and re-dials, and resolves the
    /// peer's name again on every attempt.
    fn spawn_link_keeper(&mut self) {
        if self.rank != 0 || self.total <= 1 || self.link_keeper.is_some() {
            return;
        }
        let Some(down) = self.transport.downstream.clone() else {
            return;
        };
        let token = Arc::new(());
        let alive = Arc::downgrade(&token);
        self.link_keeper = Some(token);
        let busy = self.link_busy.clone();
        let epoch = self.link_epoch.clone();
        let owed = self.owed_late.clone();
        let every = self.link_check_every;
        self.runtime_handle.spawn(async move {
            use std::sync::atomic::Ordering::SeqCst;
            let mut tick = tokio::time::interval(every);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut down_since: Option<Instant> = None;
            // Last time a failed re-dial was logged (rate limit).
            let mut last_fail_log: Option<Instant> = None;
            loop {
                tick.tick().await;
                if alive.upgrade().is_none() {
                    return;
                }
                if busy.load(SeqCst) != 0 {
                    continue;
                }
                let mut client = down.lock().await;
                // A request may have arrived while this waited for the lock.
                if busy.load(SeqCst) != 0 {
                    continue;
                }
                // A late reply still owed is read, not taken for a dead link.
                if crate::dist::drain_idle_link(&mut client, &owed).await {
                    continue;
                }
                if down_since.is_none() {
                    warn!("downstream link is dead while idle; re-dialing until the next rank is back");
                    down_since = Some(Instant::now());
                }
                client.close().await;
                let down_s = down_since.map(|t| t.elapsed().as_secs()).unwrap_or(0);
                match tokio::time::timeout(REDIAL_BUDGET, client.try_connect()).await {
                    Ok(Ok(())) => {
                        epoch.fetch_add(1, SeqCst);
                        info!(down_s, "downstream link re-dialed while idle");
                        down_since = None;
                        last_fail_log = None;
                    }
                    res => {
                        if last_fail_log.is_none_or(|t| t.elapsed() >= REDIAL_FAIL_LOG_EVERY) {
                            let err = match res {
                                Ok(Err(e)) => e.to_string(),
                                _ => format!("timed out after {REDIAL_BUDGET:?}"),
                            };
                            warn!(down_s, err = %err, "idle re-dial of the downstream link failed");
                            last_fail_log = Some(Instant::now());
                        }
                    }
                }
            }
        });
    }

    /// Tell the link keeper whether a task is being handled (see `link_busy`).
    fn note_link_busy(&self) {
        let n = self.pending.len()
            + self.streams.len()
            + self.stream_inflight.iter().map(|q| q.len()).sum::<usize>();
        self.link_busy.store(n, std::sync::atomic::Ordering::SeqCst);
    }

    /// Rank 0 of a multi-stream pipeline: one round over every group. In each
    /// group's turn, receive the group's outstanding replies (the oldest
    /// frames on the wire — groups are serviced round-robin, so the single
    /// reply FIFO stays in order), admit new streams into this group (their
    /// `StreamOpen` goes out now),
    /// emit the group's ready tokens, retire finished streams, and send one
    /// decode micro-batch for the survivors. With G groups and G frames in
    /// flight, each downstream rank is busy on a different group's rows.
    fn step_streams_pipeline(&mut self) -> Vec<(TaskId, Chunk)> {
        // One `step` = one round over every group, so each active stream
        // emits exactly one token per step (the runner's no-progress guard
        // closes a task that sees three chunk-less steps). Between rounds
        // every group's frame is in flight at once, which is the overlap.
        let mut out: Vec<(TaskId, Chunk)> = Vec::new();
        let groups = self.stream_groups.max(1);
        let was_down = self.peer_disconnected;
        loop {
            for g in 0..groups {
                let done = self.step_stream_group(g, &mut out);
                if !done {
                    return out;
                }
                // A link a json admission found dead in this turn takes
                // nothing more: the next step re-dials it first. (While a
                // re-dial is still failing, requests fail fast as before.)
                if self.peer_disconnected && !was_down {
                    return out;
                }
            }
            // A long prompt with no other stream emits nothing while its
            // windows go down (one per group turn). Keep feeding until a
            // chunk comes out or the last window is sent; else the guard
            // closes the task after three rounds of windows.
            if !out.is_empty()
                || !self
                    .streams
                    .iter()
                    .any(|st| st.state == StreamState::Feeding)
            {
                return out;
            }
        }
    }

    /// Serve group `g` (see [`Self::step_streams_pipeline`]); `false` once
    /// the streams were aborted.
    fn step_stream_group(&mut self, g: usize, out: &mut Vec<(TaskId, Chunk)>) -> bool {
        let step_started = Instant::now();
        let groups = self.stream_groups.max(1);
        let Some(down) = self.transport.downstream.clone() else {
            self.fail_streams_into(out, "rank 0 missing downstream".into(), true);
            return false;
        };
        // ---- 1. replies for this group's frames ----
        while let Some(f) = self.stream_inflight[g].pop_front() {
            let deadline = if f.open {
                Self::reply_deadline_prefill()
            } else {
                Self::reply_deadline() * groups as u32
            };
            let wait_started = Instant::now();
            let reply = match self.block_on(crate::dist::recv_stream_reply(
                &down,
                deadline,
                f.batch_id,
                Some(&self.stage_masks.latch),
            )) {
                Ok(r) => r,
                Err(e) => {
                    // A masked frame's link is dropped like any other on a
                    // failed reply (other groups' frames share the reply
                    // order); without mask evidence on the link, json
                    // requests are refused for a while.
                    let msg = if f.masked {
                        self.stage_masks.stream_failure(e, self.mask_evidence)
                    } else {
                        e
                    };
                    self.fail_streams_into(out, msg, true);
                    return false;
                }
            };
            // Every frame in flight went down after the last probe (it needs
            // the idle link), so its late answer was in front of this reply:
            // read and dropped by the wait (an acknowledged one cleared the
            // latch), or never coming.
            self.owed_late.settle();
            if let Some(p) = self.stage_profile.as_mut() {
                p.wait += wait_started.elapsed();
                p.replied(f.sent_at.elapsed());
            }
            let (bid, toks) = (reply.batch_id, reply.tokens);
            if bid != f.batch_id || toks.len() != f.slots.len() {
                let msg = format!(
                    "stream reply mismatch: batch {bid} vs {}, {} rows vs {}",
                    f.batch_id,
                    toks.len(),
                    f.slots.len()
                );
                self.fail_streams_into(out, msg, true);
                return false;
            }
            // Structured output: a masked frame's reply must be acknowledged
            // by every stage, and only a masked frame's may be.
            match (f.masked, reply.ack) {
                (true, Some(MASK_ACK)) | (false, None) => {}
                (true, other) => {
                    self.stage_masks.latch.set();
                    let reason = match other {
                        None => "a reply without acknowledgement".to_string(),
                        Some(s) => format!("acknowledgement status 0x{s:08x}"),
                    };
                    self.fail_streams_into(out, unconfirmed_step(&reason), true);
                    return false;
                }
                (false, Some(_)) => {
                    let msg = "stream reply acknowledges a frame without masks".to_string();
                    self.fail_streams_into(out, msg, true);
                    return false;
                }
            }
            let mut failed: Vec<(usize, String)> = Vec::new();
            for (&slot, &(wslot, token)) in f.slots.iter().zip(&toks) {
                if wslot as usize != slot {
                    let msg = format!("stream reply row names slot {wslot}, expected {slot}");
                    self.fail_streams_into(out, msg, true);
                    return false;
                }
                if let Some(st) = self.streams.iter_mut().find(|s| s.slot == slot) {
                    if token == i64::from(cascadia_grammar::MASK_MISS_TOKEN) {
                        // A stage lost its mask state: this stream fails, no
                        // latch (the others keep going).
                        failed.push((slot, cascadia_grammar::MASK_MISS_MESSAGE.to_string()));
                        continue;
                    }
                    if token < 0 {
                        // An acknowledged row the last stage could not serve.
                        failed.push((slot, crate::constrained::REFUSED_STEP.to_string()));
                        continue;
                    }
                    match st.best_effort.commit(&mut st.grammar, token) {
                        Ok(finished) => st.grammar_finished = finished,
                        Err(e) => {
                            failed.push((slot, e.to_string()));
                            continue;
                        }
                    }
                    st.next = token;
                    if !f.open {
                        st.pos += 1;
                    }
                    st.state = StreamState::Ready;
                }
            }
            for (slot, msg) in failed {
                self.fail_stream_slot(slot, msg, &down, out);
            }
        }
        // ---- 2. admissions into this group ----
        let mut admitted = 0usize;
        // A long prompt goes down one window per group turn, whichever group's
        // turn it is: the decode frames of the other streams keep flowing
        // between its windows instead of waiting for the whole prompt.
        if let Some(i) = self
            .streams
            .iter()
            .position(|st| st.state == StreamState::Feeding)
        {
            admitted += 1;
            let feed_started = Instant::now();
            let rows = match self.feed_stream_window(i, g, &down) {
                Ok(rows) => rows,
                Err((id, chunk)) => {
                    out.push((id, chunk));
                    0
                }
            };
            if let Some(p) = self.stage_profile.as_mut() {
                p.opens += 1;
                p.open_rows += rows as u64;
                p.prefill += feed_started.elapsed();
            }
        }
        while admitted < self.stream_admit_per_step
            && self.streams.len() < self.stream_cap
            && !self.pending.is_empty()
            && self.group_is_emptiest(g)
        {
            // Structured output: a stream frame carries a mask only on a link
            // with evidence that every stage masks. Get it with the probe,
            // which needs the link to itself: a json request waits until no
            // frame is in flight. Plain requests behind it keep being
            // admitted for up to `JSON_PROBE_PATIENCE`; after that no new
            // stream is admitted, so the running ones drain.
            //
            // A latch an unanswered probe set, its late answer still owed,
            // waits the same way: that answer is read off the idle link
            // here, or by the first stream reply's wait (it is in front of
            // that reply), and an acknowledged one clears the latch.
            let latched = self.stage_masks.refusal().is_some();
            let owed = latched && self.owed_late.is_owed();
            let probing = !self.mask_evidence && !latched;
            // (While the latch refuses nothing probes: once any owed answer
            // is read, a best-effort request is admitted and runs unmasked.)
            let waits =
                |t: &GenerationTask| (probing || owed) && self.grammars.contains_key(&t.task_id);
            let mut at = 0;
            if self.pending.front().is_some_and(waits) {
                let idle =
                    self.streams.is_empty() && self.stream_inflight.iter().all(|q| q.is_empty());
                if idle {
                    self.probe_wait_since = None;
                    if owed && !self.read_idle_replies() {
                        let task = self.pending.pop_front().expect("non-empty");
                        self.grammars.remove(&task.task_id);
                        let msg = PROBE_LINK_FAILED.to_string();
                        out.push((task.task_id.clone(), Chunk::error(task.task_id, msg)));
                        // Dead: the next step re-dials before anything
                        // else goes down it.
                        warn!(
                            rank = self.rank,
                            "downstream link found dead at a json admission; re-dialing"
                        );
                        self.peer_disconnected = true;
                        self.redial_next = None;
                        break;
                    }
                    // Still latched: refused at its admission below (a
                    // best-effort grammar is dropped there instead).
                    let probe = !self.mask_evidence && self.stage_masks.refusal().is_none();
                    let probed = if probe {
                        self.probe_link(&down)
                    } else {
                        Ok(())
                    };
                    if let Err(msg) = probed {
                        // An unanswered probe latched the link: a best-effort
                        // request is admitted unmasked below instead. A dead
                        // link admits nothing more this step.
                        let falls_back = !self.peer_disconnected
                            && self.stage_masks.latch.refuses()
                            && self.pending.front().is_some_and(is_best_effort);
                        if !falls_back {
                            let task = self.pending.pop_front().expect("non-empty");
                            admitted += 1;
                            self.grammars.remove(&task.task_id);
                            out.push((task.task_id.clone(), Chunk::error(task.task_id, msg)));
                            if self.peer_disconnected {
                                break;
                            }
                            continue;
                        }
                    }
                } else {
                    let since = *self.probe_wait_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= JSON_PROBE_PATIENCE {
                        break;
                    }
                    match self.pending.iter().position(|t| !waits(t)) {
                        Some(i) => at = i,
                        None => break,
                    }
                }
            } else {
                self.probe_wait_since = None;
            }
            let task = self.pending.remove(at).expect("non-empty");
            admitted += 1;
            let admit_started = Instant::now();
            let compiled = self.grammars.remove(&task.task_id);
            let prompt_rows = match self.admit_stream_pipeline(task, g, &down, compiled) {
                Ok(rows) => rows,
                Err((id, chunk)) => {
                    out.push((id, chunk));
                    0
                }
            };
            if let Some(p) = self.stage_profile.as_mut() {
                p.opens += 1;
                p.open_rows += prompt_rows as u64;
                p.prefill += admit_started.elapsed();
            }
        }
        // ---- 3. emission for this group's ready streams ----
        let emit_started = Instant::now();
        let tok = self
            .tokenizer
            .as_ref()
            .expect("multi-stream step needs a tokenizer");
        let max_seq = self.runner.max_seq();
        let eos: Vec<u32> = self.runner.eos_token_ids().to_vec();
        let arch = self.runner.arch_name();
        let mut finished: Vec<usize> = Vec::new();
        for (i, st) in self.streams.iter_mut().enumerate() {
            if st.group != g || st.state != StreamState::Ready {
                continue;
            }
            if st.cancelled {
                finished.push(i);
                continue;
            }
            let t = st.next as u32;
            st.generated.push(t);
            // On a decode error, send no text now: `emitted` stays, so the
            // next good decode carries this token's text once.
            let delta = match decode_generated_prefix(
                tok,
                &st.generated,
                &eos,
                self.runner.preserve_special_delimiters(),
            ) {
                Ok(full) => utf8_safe_delta(&full, &mut st.emitted),
                Err(e) => {
                    warn!(task = %st.id, "token decode failed; text held back: {e}");
                    String::new()
                }
            };
            let mut c = Chunk::token(st.id.clone(), st.next, delta);
            c.n_tokens = Some(1);
            c.token_ids = vec![st.next];
            // The prompt count rides the first token too, so a consumer that
            // stops early still has it; the final chunk repeats it.
            if st.generated.len() == 1 {
                c.prompt_tokens = Some(st.prompt_len as u32);
            }
            out.push((st.id.clone(), c));
            let n = st.generated.len();
            let natural_stop = n >= st.max_new || eos.contains(&t) || st.grammar_finished;
            let cap_stop = !natural_stop && st.pos >= max_seq;
            if natural_stop || cap_stop {
                let mut chunk = Chunk::final_marker(st.id.clone(), String::new());
                chunk.n_tokens = Some(0);
                chunk.prompt_tokens = Some(st.prompt_len as u32);
                chunk.finish_reason = Some(if cap_stop {
                    FinishReason::Length
                } else {
                    finish_reason_for(n, st.max_new, st.grammar_finished)
                });
                out.push((st.id.clone(), chunk));
                let decode_s = st.decode_started.elapsed().as_secs_f64();
                let steps = n.saturating_sub(1);
                info!(
                    task = %st.id,
                    tokens = n,
                    elapsed_s = st.started.elapsed().as_secs_f64(),
                    prefill_s = st.prefill_s,
                    decode_s,
                    decode_steps = steps,
                    decode_tok_s = if decode_s > 0.0 { steps as f64 / decode_s } else { 0.0 },
                    "task done ({arch} multi-stream pipeline)"
                );
                finished.push(i);
            }
        }
        for &i in finished.iter().rev() {
            let st = self.streams.swap_remove(i);
            self.runner.close_stream(st.slot);
            if let Err(e) = self.block_on(send_stream_close(&down, st.slot as u32)) {
                warn!(slot = st.slot, "stream close not relayed: {e}");
            }
        }
        // ---- 4. one decode micro-batch for this group's survivors ----
        // Structured output: each json row's mask for its token after `next`;
        // a stream at a grammar dead end ends here.
        let mut row_masks: HashMap<usize, Vec<u32>> = HashMap::new();
        let mut dead: Vec<(usize, String)> = Vec::new();
        for st in self
            .streams
            .iter_mut()
            .filter(|st| st.group == g && st.state == StreamState::Ready)
        {
            if let Some(gm) = st.grammar.as_mut() {
                match crate::constrained::mask_words(gm) {
                    Ok(w) => {
                        row_masks.insert(st.slot, w);
                    }
                    // A best-effort grammar is dropped: the row goes unmasked.
                    Err(e) if st.best_effort.drop_failed(&mut st.grammar, &e) => {}
                    Err(e) => dead.push((st.slot, e.to_string())),
                }
            }
        }
        for (slot, msg) in dead {
            self.fail_stream_slot(slot, msg, &down, out);
        }
        let rows_idx: Vec<usize> = self
            .streams
            .iter()
            .enumerate()
            .filter(|(_, st)| st.group == g && st.state == StreamState::Ready)
            .map(|(i, _)| i)
            .collect();
        if let Some(p) = self.stage_profile.as_mut() {
            p.emit += emit_started.elapsed();
        }
        if rows_idx.is_empty() {
            if self.streams.is_empty() && self.pending.is_empty() {
                // The last stream just finished: report the window now, not
                // when the next request arrives.
                if let Some(p) = self.stage_profile.as_mut() {
                    if p.active() {
                        p.log(self.rank, self.total, self.runner.profile());
                        p.restart();
                    }
                }
            }
            self.flush_stage_profile();
            return true;
        }
        let compute_started = Instant::now();
        let hs = self.runner.hidden_size();
        let slots: Vec<usize> = rows_idx.iter().map(|&i| self.streams[i].slot).collect();
        let wire_rows: Vec<(u32, u32)> = rows_idx
            .iter()
            .map(|&i| (self.streams[i].slot as u32, self.streams[i].pos as u32))
            .collect();
        let mut hidden = Vec::with_capacity(slots.len() * hs);
        for &i in &rows_idx {
            let st = &self.streams[i];
            debug_assert_eq!(Some(st.pos), self.runner.stream_pos(st.slot));
            hidden.extend(self.runner.embed_token(st.next as u32));
        }
        let runner = &mut self.runner;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runner.decode_streams(hidden, &slots)
        }));
        let h = match outcome {
            Ok(h) => h,
            Err(payload) => {
                self.fail_streams_into(out, panic_message(payload), false);
                return false;
            }
        };
        let cols = if row_masks.is_empty() {
            None
        } else {
            // Every json row's words come from the same factory.
            let words = row_masks.values().next().map_or(0, Vec::len);
            let mut c = MaskCols::new(rows_idx.len(), words);
            for (r, &i) in rows_idx.iter().enumerate() {
                if let Some(w) = row_masks.get(&self.streams[i].slot) {
                    let tag = self.stage_masks.next_tag();
                    c.set(r, tag, w);
                }
            }
            Some(c)
        };
        self.stream_batch_seq = self.stream_batch_seq.wrapping_add(1);
        let batch_id = self.stream_batch_seq;
        let send_started = Instant::now();
        if let Err(e) = self.block_on(crate::dist::send_stream_decode_step(
            &down,
            batch_id,
            &wire_rows,
            &h,
            hs as u32,
            cols.as_ref(),
            Some(&self.mask_send),
        )) {
            self.fail_streams_into(out, format!("send_stream_decode: {e}"), true);
            return false;
        }
        if let Some(p) = self.stage_profile.as_mut() {
            p.decoded(rows_idx.len(), send_started - compute_started);
            p.send += send_started.elapsed();
        }
        for &i in &rows_idx {
            self.streams[i].state = StreamState::InFlight;
        }
        self.stream_inflight[g].push_back(StreamInFlight {
            batch_id,
            slots,
            open: false,
            sent_at: Instant::now(),
            masked: cols.is_some(),
        });
        // ---- aggregate log ----
        let rows = rows_idx.len();
        let (ref mut toks, ref mut wall, ref mut steps) = self.stream_log;
        *toks += rows as u64;
        *wall += step_started.elapsed();
        *steps += 1;
        if *steps >= 16 * groups as u64 {
            let secs = wall.as_secs_f64();
            info!(
                streams = self.streams.len(),
                groups,
                steps = *steps,
                step_ms = secs * 1e3 / *steps as f64,
                aggregate_tok_s = if secs > 0.0 { *toks as f64 / secs } else { 0.0 },
                "{arch} multi-stream pipeline decode"
            );
            self.stream_log = (0, Duration::ZERO, 0);
        }
        self.flush_stage_profile();
        true
    }

    /// Rank 0: get evidence that every stage on the link masks, with the
    /// mask-support probe (see [`crate::dist::probe_mask_support`]). `Err`
    /// is the json task's error; the latch is set then.
    fn probe_link(&mut self, down: &Arc<TokioMutex<ActivationClient>>) -> Result<(), String> {
        let tag = self.stage_masks.next_tag();
        let h = self.runner.hidden_size();
        let t0 = Instant::now();
        let probed = self.block_on(crate::dist::probe_mask_support(
            down,
            h,
            self.mask_probe_timeout,
            tag,
            &self.stage_masks.latch,
        ));
        info!(
            ok = probed.is_ok(),
            took_ms = t0.elapsed().as_millis() as u64,
            "mask-support probe answered"
        );
        match probed {
            Ok(()) => {
                self.mask_evidence = true;
                Ok(())
            }
            Err(crate::dist::ProbeFailure::Link(reason)) => {
                warn!(%reason, "the downstream link failed the mask-support probe");
                // On the stream path the next step re-dials before anything
                // else goes down it; the one-task path re-dials it at the
                // next task's start (`relink_idle_downstream`).
                self.peer_disconnected = true;
                self.redial_next = None;
                Err(format!("{PROBE_LINK_FAILED} ({reason})"))
            }
            Err(crate::dist::ProbeFailure::Unanswered(reason)) => {
                self.stage_masks.latch.set_probe();
                // A slow but new stage may still answer: read that answer
                // as a late reply, not as a dead link.
                self.owed_late
                    .owe_until(Instant::now() + cascadia_grammar::MASK_PROBE_REPROBE_AFTER);
                warn!(%reason, "mask-support probe not acknowledged; json requests refused for a while");
                Err(unconfirmed_step(&reason))
            }
            Err(crate::dist::ProbeFailure::ClosedAtProbe(reason)) => {
                // An older stage dropped its links on the probe: latched like
                // an unanswered probe (the latch outlives the re-dial), with
                // no late answer owed; the link is re-dialed as after any
                // close, so plain requests go on.
                self.stage_masks.latch.set_probe_closed();
                self.owed_late.settle();
                self.peer_disconnected = true;
                self.redial_next = None;
                warn!(%reason, "mask-support probe answered by a closed link; json requests refused for a while");
                Err(unconfirmed_step(&reason))
            }
        }
    }

    /// End one pipeline stream with an error (its slot freed here and on the
    /// ranks behind), leaving the others running.
    fn fail_stream_slot(
        &mut self,
        slot: usize,
        msg: String,
        down: &Arc<TokioMutex<ActivationClient>>,
        out: &mut Vec<(TaskId, Chunk)>,
    ) {
        let Some(i) = self.streams.iter().position(|s| s.slot == slot) else {
            return;
        };
        let st = self.streams.swap_remove(i);
        warn!(task = %st.id, error = %msg, "stream aborted");
        // A failed step on the link: the next masked frame goes full.
        self.mask_send.clear();
        self.runner.close_stream(st.slot);
        if let Err(e) = self.block_on(send_stream_close(down, st.slot as u32)) {
            warn!(slot = st.slot, "stream close not relayed: {e}");
        }
        if !st.cancelled {
            out.push((st.id.clone(), Chunk::error(st.id, msg)));
        }
    }

    /// Whether a new stream may join group `g` now: only the emptiest group
    /// admits. Every round starts at group 0, and requests reach `pending` a
    /// few at a time (a submit needs the engine lock, which a round holds for
    /// seconds), so "whichever group's turn it is" filled the first groups
    /// and starved the rest: 48 streams on an 11-rank fleet sat in 7 groups of
    /// 15, 10, 8, 6, 4, 4 and 2 rows. Four frames fewer than ranks in flight,
    /// and the 15-row frame held every rank five times longer than the 2-row
    /// one behind it. A pending request waits at most one round for the
    /// emptiest group's turn.
    fn group_is_emptiest(&self, g: usize) -> bool {
        let mut rows = vec![0usize; self.stream_groups.max(1)];
        for st in &self.streams {
            if let Some(n) = rows.get_mut(st.group) {
                *n += 1;
            }
        }
        rows.get(g).copied() == rows.iter().copied().min()
    }

    fn flush_stage_profile(&mut self) {
        if let Some(p) = self.stage_profile.as_mut() {
            if p.since.elapsed() >= p.every {
                p.flush(self.rank, self.total, self.runner.profile());
            }
        }
    }

    /// Pipeline admission: tokenize, take a slot, run my layers over the
    /// prompt and send `StreamOpen` for group `g` without waiting; the first
    /// token arrives with the group's next turn.
    #[allow(clippy::result_large_err)]
    fn admit_stream_pipeline(
        &mut self,
        mut task: GenerationTask,
        g: usize,
        down: &Arc<TokioMutex<ActivationClient>>,
        mut compiled: Option<CompiledGrammar>,
    ) -> Result<usize, (TaskId, Chunk)> {
        let started = Instant::now();
        // Structured output: no forced-prefix path here, refused at once
        // while the pipeline is known not to mask (a best-effort request
        // runs unmasked instead), else a fresh matcher.
        drop_on_latched_link(&mut task, &mut compiled, &self.stage_masks);
        if compiled.is_some() {
            if task.resume_ids().is_some() {
                return Err(decline_resumed_grammar_task(&task.task_id));
            }
            if let Some(msg) = self.stage_masks.refusal() {
                return Err((task.task_id.clone(), Chunk::error(task.task_id, msg)));
            }
        }
        let mut grammar = match compiled.as_ref().map(|c| activate(c, &[])).transpose() {
            Ok(g) => g,
            Err(e) => {
                warn!(task = %task.task_id, error = %e, "structured output failed; task aborted");
                return Err((
                    task.task_id.clone(),
                    Chunk::error(task.task_id, e.to_string()),
                ));
            }
        };
        let Some(tok) = self.tokenizer.as_ref() else {
            let e = Chunk::error(task.task_id.clone(), "engine has no tokenizer".to_string());
            return Err((task.task_id, e));
        };
        let mut prompt_ids: Vec<u32> = match tok.encode(task.prompt.as_str(), true) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => {
                let c = Chunk::error(
                    task.task_id.clone(),
                    format!("tokenizer encode failed: {e}"),
                );
                return Err((task.task_id, c));
            }
        };
        if prompt_ids.is_empty() {
            let c = Chunk::final_marker(task.task_id.clone(), "");
            return Err((task.task_id, c));
        }
        let max_seq = self.runner.max_seq();
        if prompt_ids.len() > max_seq {
            warn!(
                task = %task.task_id,
                prompt_tokens = prompt_ids.len(),
                context_budget = max_seq,
                "prompt exceeds context budget; dropping the tail (newest tokens)"
            );
            prompt_ids.truncate(max_seq);
        }
        let Some(slot) = self.runner.open_stream() else {
            let c = Chunk::error(task.task_id.clone(), "no free stream slot".to_string());
            return Err((task.task_id, c));
        };
        let hs = self.runner.hidden_size();
        let prompt_len = prompt_ids.len();
        // A prompt longer than one window goes down as `StreamFeed` windows:
        // the first here, the rest one per group turn (`feed_stream_window`).
        let window = stream_prefill_window_rows();
        let windowed = prompt_len > window;
        let mut feed: VecDeque<u32> = VecDeque::new();
        if windowed {
            feed.extend(prompt_ids.drain(window..));
        }
        let rows = prompt_ids.len();
        // A whole prompt in one `StreamOpen` samples its last row: masked for
        // a json task (a windowed prompt masks its final window instead).
        let mut best_effort = BestEffort::of(&task);
        if !windowed {
            best_effort.drop_unmaskable(&mut grammar);
        }
        let cols = match grammar.as_mut().filter(|_| !windowed) {
            Some(gm) => match stage_mask_cols(&mut self.stage_masks, &self.grammar, gm, rows) {
                Ok((c, _)) => Some(c),
                Err(e) => {
                    self.runner.close_stream(slot);
                    return Err((task.task_id.clone(), Chunk::error(task.task_id, e)));
                }
            },
            None => None,
        };
        let mut hidden = Vec::with_capacity(rows * hs);
        for &t in &prompt_ids {
            hidden.extend(self.runner.embed_token(t));
        }
        let cfg = sampling_from_task(&task);
        let runner = &mut self.runner;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runner.prefill_stream(slot, hidden, rows)
        }));
        let h = match outcome {
            Ok(h) => h,
            Err(payload) => {
                let msg = panic_message(payload);
                warn!(task = %task.task_id, error = %msg, "stream prefill failed; task aborted");
                self.runner.close_stream(slot);
                return Err((task.task_id.clone(), Chunk::error(task.task_id, msg)));
            }
        };
        self.stream_batch_seq = self.stream_batch_seq.wrapping_add(1);
        let batch_id = self.stream_batch_seq;
        let sent = if windowed {
            self.block_on(send_stream_feed(
                down,
                batch_id,
                slot as u32,
                STREAM_FEED_OPEN,
                &cfg,
                &h,
                rows as u32,
                hs as u32,
            ))
        } else {
            self.block_on(crate::dist::send_stream_open_step(
                down,
                batch_id,
                slot as u32,
                &cfg,
                &h,
                rows as u32,
                hs as u32,
                cols.as_ref(),
                Some(&self.mask_send),
            ))
        };
        if let Err(e) = sent {
            warn!(task = %task.task_id, "send_stream_open failed: {e}");
            self.peer_disconnected = true;
            self.runner.close_stream(slot);
            return Err((
                task.task_id.clone(),
                Chunk::error(task.task_id, format!("send_stream_open: {e}")),
            ));
        }
        if !windowed {
            self.stream_inflight[g].push_back(StreamInFlight {
                batch_id,
                slots: vec![slot],
                open: true,
                sent_at: Instant::now(),
                masked: cols.is_some(),
            });
        }
        let prefill_s = started.elapsed().as_secs_f64();
        info!(
            task = %task.task_id,
            slot,
            group = g,
            prompt_tokens = prompt_len,
            first_window = rows,
            rank0_prefill_s = prefill_s,
            streams = self.streams.len() + 1,
            "stream admitted (pipeline)"
        );
        self.streams.push(StreamActive {
            id: task.task_id,
            slot,
            group: g,
            state: if windowed {
                StreamState::Feeding
            } else {
                StreamState::Prefilling
            },
            cancelled: false,
            cfg,
            history: Vec::new(),
            rng: 0,
            max_new: task.max_tokens.max(1) as usize,
            started,
            prefill_s,
            decode_started: Instant::now(),
            prompt_len,
            next: -1,
            pos: prompt_len,
            generated: Vec::new(),
            emitted: 0,
            feed,
            grammar,
            grammar_finished: false,
            best_effort,
        });
        Ok(rows)
    }

    /// Send the next window of `streams[i]`'s prompt (state `Feeding`) during
    /// group `turn`'s turn. Only the last window is answered: its in-flight
    /// record goes on `turn`'s queue, because replies come back in the order
    /// the frames were sent and are read at the turn that sent them (the
    /// reply names the slot, so the stream's own group does not matter).
    /// A stream cancelled while feeding is closed here: nothing is owed for it.
    #[allow(clippy::result_large_err)]
    fn feed_stream_window(
        &mut self,
        i: usize,
        turn: usize,
        down: &Arc<TokioMutex<ActivationClient>>,
    ) -> Result<usize, (TaskId, Chunk)> {
        let started = Instant::now();
        let slot = self.streams[i].slot;
        if self.streams[i].cancelled {
            let st = self.streams.swap_remove(i);
            self.runner.close_stream(st.slot);
            if let Err(e) = self.block_on(send_stream_close(down, st.slot as u32)) {
                warn!(slot = st.slot, "stream close not relayed: {e}");
            }
            return Ok(0);
        }
        let window = stream_prefill_window_rows();
        let rows = self.streams[i].feed.len().min(window);
        let ids: Vec<u32> = self.streams[i].feed.drain(..rows).collect();
        let last = self.streams[i].feed.is_empty();
        let hs = self.runner.hidden_size();
        let mut hidden = Vec::with_capacity(rows * hs);
        for &t in &ids {
            hidden.extend(self.runner.embed_token(t));
        }
        let runner = &mut self.runner;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runner.prefill_stream(slot, hidden, rows)
        }));
        let id = self.streams[i].id.clone();
        let fail = |this: &mut Self, msg: String| {
            let st = this.streams.swap_remove(i);
            this.runner.close_stream(st.slot);
            (st.id.clone(), Chunk::error(st.id, msg))
        };
        let h = match outcome {
            Ok(h) => h,
            Err(payload) => {
                let msg = panic_message(payload);
                warn!(task = %id, error = %msg, "stream prefill window failed; task aborted");
                // The ranks behind hold the windows sent so far: free the slot there too.
                if let Err(e) = self.block_on(send_stream_close(down, slot as u32)) {
                    warn!(slot, "stream close not relayed: {e}");
                }
                return Err(fail(self, msg));
            }
        };
        // Structured output: a json prompt's final window samples its last
        // row under the mask (a best-effort grammar that can't be masked is
        // dropped, the window goes unmasked).
        if last {
            let st = &mut self.streams[i];
            st.best_effort.drop_unmaskable(&mut st.grammar);
        }
        let cols = match self.streams[i].grammar.as_mut().filter(|_| last) {
            Some(gm) => match stage_mask_cols(&mut self.stage_masks, &self.grammar, gm, rows) {
                Ok((c, _)) => Some(c),
                Err(msg) => {
                    if let Err(e) = self.block_on(send_stream_close(down, slot as u32)) {
                        warn!(slot, "stream close not relayed: {e}");
                    }
                    return Err(fail(self, msg));
                }
            },
            None => None,
        };
        self.stream_batch_seq = self.stream_batch_seq.wrapping_add(1);
        let batch_id = self.stream_batch_seq;
        let cfg = self.streams[i].cfg.clone();
        let flags = if last { STREAM_FEED_FINAL } else { 0 };
        if let Err(e) = self.block_on(crate::dist::send_stream_feed_step(
            down,
            batch_id,
            slot as u32,
            flags,
            &cfg,
            &h,
            rows as u32,
            hs as u32,
            cols.as_ref(),
            Some(&self.mask_send),
        )) {
            warn!(task = %id, "send_stream_feed failed: {e}");
            self.peer_disconnected = true;
            return Err(fail(self, format!("send_stream_feed: {e}")));
        }
        let st = &mut self.streams[i];
        st.prefill_s += started.elapsed().as_secs_f64();
        if last {
            st.state = StreamState::Prefilling;
            st.decode_started = Instant::now();
            self.stream_inflight[turn].push_back(StreamInFlight {
                batch_id,
                slots: vec![slot],
                open: true,
                sent_at: Instant::now(),
                masked: cols.is_some(),
            });
        }
        Ok(rows)
    }

    /// Rank 0 only, and only while no stream is open: the downstream rank never
    /// sends unsolicited bytes, so an idle link that reads EOF, an error, or
    /// data is dead (the neighbour restarted) or out of sync (a reply that
    /// outlived its aborted stream). Found before admitting, the request that
    /// would have hit the dead socket is served on a fresh one instead of
    /// failing; on Linux a send to a peer that closed even succeeds, and the
    /// failure would only surface on the reply.
    ///
    /// A late reply still owed after an unanswered probe is read instead
    /// (see [`crate::dist::drain_idle_link`]); an acknowledged one clears
    /// the latch.
    fn downstream_idle_dead(&mut self) -> bool {
        !self.read_idle_replies()
    }

    /// Rank 0, the link idle: read the late replies already on it (see
    /// [`crate::dist::drain_idle_link`]), clearing the latch when one was
    /// acknowledged, a slow but new stage's. Returns whether the link is
    /// alive.
    fn read_idle_replies(&mut self) -> bool {
        let Some(down) = self.transport.downstream.clone() else {
            return true;
        };
        let owed = self.owed_late.clone();
        let alive = self.block_on(async {
            let mut c = down.lock().await;
            crate::dist::drain_idle_link(&mut c, &owed).await
        });
        if owed.take_acked() && self.stage_masks.latch.is_set() {
            info!("a late acknowledged answer to the mask-support probe arrived; json requests accepted again");
            self.stage_masks.latch.clear();
        }
        alive
    }

    /// A new downstream connection: what the old one proved does not carry
    /// over, and a late probe answer owed on the old one never arrives on
    /// it, so the latch that answer would have cleared goes too (the next
    /// json request probes the new connection). A latch a stage set by
    /// closing the link at the probe stays for its time: the re-dial is that
    /// close's own.
    fn forget_old_connection(&mut self) {
        self.mask_evidence = false;
        self.owed_late.settle();
        self.stage_masks.latch.forget_link();
    }

    /// Rank 0 only. The downstream link dropped: a neighbour restarted, or the
    /// connect raced a rank that was exiting. Workers re-accept in place (see
    /// `relink_worker`); the driver is a client, so it dials again and the API stays up
    /// (requests made while the link is down fail fast with `not connected`).
    /// Streams still open belonged to the old connection and are aborted with
    /// an error chunk. Returns true once the link is back.
    fn redial_downstream(&mut self, out: &mut Vec<(TaskId, Chunk)>) -> bool {
        let Some(down) = self.transport.downstream.clone() else {
            return false;
        };
        let now = Instant::now();
        if self.redial_next.is_some_and(|t| now < t) {
            return false;
        }
        self.redial_next = Some(now + REDIAL_INTERVAL);
        if !self.streams.is_empty() || self.stream_inflight.iter().any(|q| !q.is_empty()) {
            self.fail_streams_into(out, "downstream link lost; stream aborted".into(), true);
        }
        let epoch = self.link_epoch.clone();
        let res = self.block_on(async {
            let mut c = down.lock().await;
            c.close().await;
            let res = c.connect_with_timeout(REDIAL_BUDGET).await;
            // A new connection, counted under the lock like the keeper's:
            // the next masked frame on it goes full. A failed dial is no
            // connection (counting it would read as the keeper's re-dial and
            // drop this retry's backoff).
            if res.is_ok() {
                epoch.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
            res
        });
        match res {
            Ok(()) => {
                info!(rank = self.rank, "downstream link re-dialed; resuming");
                self.forget_old_connection();
                self.peer_disconnected = false;
                self.disconnect_reported = false;
                self.redial_next = None;
                true
            }
            Err(e) => {
                warn!(rank = self.rank, error = %e, "downstream re-dial failed; retrying");
                false
            }
        }
    }

    /// Abort every stream (wire or local failure): error chunks, slots
    /// freed, in-flight bookkeeping cleared. `wire` says the downstream link
    /// itself failed (send/receive error, no link, timeout, or a reply that
    /// does not match its frame, so the reply FIFO is out of sync); only then
    /// is `peer_disconnected` latched so rank 0 re-dials the downstream rank
    /// in place on a later step (see [`Self::redial_downstream`]). A local
    /// failure (a panic inside the forward) must NOT re-dial: a re-dial into a
    /// healthy neighbour re-links the whole chain for what was one bad
    /// request. A local failure first reads and drops the reply that the
    /// downstream still owes for each in-flight frame, then sends
    /// `StreamClose` for each aborted slot, so no stale reply stays on the
    /// link for the idle check or the next request to find. If one of these
    /// reads or sends fails, the failure is a wire failure.
    fn fail_streams_into(&mut self, out: &mut Vec<(TaskId, Chunk)>, msg: String, wire: bool) {
        // Failed steps on the link: the next masked frame goes full.
        self.mask_send.clear();
        let wire = wire || !self.drain_stream_link();
        if wire {
            self.peer_disconnected = true;
        }
        warn!(error = %msg, streams = self.streams.len(), "multi-stream pipeline failed; aborting all streams");
        for q in &mut self.stream_inflight {
            q.clear();
        }
        for st in self.streams.drain(..) {
            self.runner.close_stream(st.slot);
            if !st.cancelled {
                out.push((st.id.clone(), Chunk::error(st.id, msg.clone())));
            }
        }
    }

    /// Local failure only (see [`Self::fail_streams_into`]): read and drop
    /// the reply of each in-flight frame, oldest first, then send
    /// `StreamClose` for each open stream. `false` if a read or a send fails,
    /// or a reply does not match its frame.
    fn drain_stream_link(&mut self) -> bool {
        let Some(down) = self.transport.downstream.clone() else {
            return false;
        };
        let groups = self.stream_groups.max(1) as u32;
        let seq = self.stream_batch_seq;
        let mut frames: Vec<StreamInFlight> = self
            .stream_inflight
            .iter_mut()
            .flat_map(|q| q.drain(..))
            .collect();
        // Batch ids grow in send order: the oldest frame is the furthest behind `seq`.
        frames.sort_by_key(|f| std::cmp::Reverse(seq.wrapping_sub(f.batch_id)));
        for f in frames {
            let deadline = if f.open {
                Self::reply_deadline_prefill()
            } else {
                Self::reply_deadline() * groups
            };
            match self.block_on(crate::dist::recv_stream_reply(
                &down,
                deadline,
                f.batch_id,
                Some(&self.stage_masks.latch),
            )) {
                Ok(r) if r.batch_id == f.batch_id => {
                    if f.masked && r.ack != Some(MASK_ACK) {
                        self.stage_masks.latch.set();
                    }
                }
                Ok(crate::dist::StreamReply { batch_id: bid, .. }) => {
                    warn!(
                        batch = bid,
                        expected = f.batch_id,
                        "stale stream reply mismatch"
                    );
                    return false;
                }
                Err(e) => {
                    let e = if f.masked {
                        self.stage_masks.stream_failure(e, self.mask_evidence)
                    } else {
                        e
                    };
                    warn!(error = %e, "stale stream reply not read");
                    return false;
                }
            }
        }
        for st in &self.streams {
            if let Err(e) = self.block_on(send_stream_close(&down, st.slot as u32)) {
                warn!(slot = st.slot, "stream close not relayed: {e}");
                return false;
            }
        }
        true
    }

    /// Multi-stream single stage: admit up to `stream_admit_per_step` pending
    /// tasks (prefill each, sample its first token), emit every active
    /// stream's pending token, retire finished streams, then decode one token
    /// for all survivors as one batch and sample their next tokens. Each
    /// `step` therefore yields exactly one `Chunk::token` per active stream —
    /// the runner fans them out by task id.
    fn step_streams(&mut self) -> Vec<(TaskId, Chunk)> {
        if self.total > 1 {
            return self.step_streams_pipeline();
        }
        let mut out: Vec<(TaskId, Chunk)> = Vec::new();
        let step_started = Instant::now();
        // ---- admission (prefill-first) ----
        let mut admitted = 0usize;
        while admitted < self.stream_admit_per_step
            && self.streams.len() < self.stream_cap
            && !self.pending.is_empty()
        {
            let task = self.pending.pop_front().expect("non-empty");
            admitted += 1;
            let compiled = self.grammars.remove(&task.task_id);
            match self.admit_stream(task, compiled) {
                Ok(()) => {}
                Err((id, chunk)) => out.push((id, chunk)),
            }
        }
        if self.streams.is_empty() {
            return out;
        }
        // ---- emission: each stream's pending token, stop checks ----
        let tok = self
            .tokenizer
            .as_ref()
            .expect("multi-stream step needs a tokenizer");
        let max_seq = self.runner.max_seq();
        let eos: Vec<u32> = self.runner.eos_token_ids().to_vec();
        let arch = self.runner.arch_name();
        let mut finished: Vec<usize> = Vec::new();
        for (i, st) in self.streams.iter_mut().enumerate() {
            let t = st.next as u32;
            st.generated.push(t);
            st.history.push(st.next);
            // On a decode error, send no text now: `emitted` stays, so the
            // next good decode carries this token's text once.
            let delta = match decode_generated_prefix(
                tok,
                &st.generated,
                &eos,
                self.runner.preserve_special_delimiters(),
            ) {
                Ok(full) => utf8_safe_delta(&full, &mut st.emitted),
                Err(e) => {
                    warn!(task = %st.id, "token decode failed; text held back: {e}");
                    String::new()
                }
            };
            let mut c = Chunk::token(st.id.clone(), st.next, delta);
            c.n_tokens = Some(1);
            c.token_ids = vec![st.next];
            // The prompt count rides the first token too, so a consumer that
            // stops early still has it; the final chunk repeats it.
            if st.generated.len() == 1 {
                c.prompt_tokens = Some(st.prompt_len as u32);
            }
            out.push((st.id.clone(), c));
            let n = st.generated.len();
            let natural_stop = n >= st.max_new || eos.contains(&t) || st.grammar_finished;
            // The cache cannot hold position `max_seq`: stop before forwarding
            // there (the token sampled at the last in-range position is still
            // emitted) and report `length`, as the one-task path does.
            let cap_stop = !natural_stop && st.pos >= max_seq;
            if natural_stop || cap_stop {
                let mut chunk = Chunk::final_marker(st.id.clone(), String::new());
                chunk.n_tokens = Some(0);
                chunk.prompt_tokens = Some(st.prompt_len as u32);
                chunk.finish_reason = Some(if cap_stop {
                    FinishReason::Length
                } else {
                    finish_reason_for(n, st.max_new, st.grammar_finished)
                });
                out.push((st.id.clone(), chunk));
                let decode_s = st.decode_started.elapsed().as_secs_f64();
                let steps = n.saturating_sub(1);
                info!(
                    task = %st.id,
                    tokens = n,
                    elapsed_s = st.started.elapsed().as_secs_f64(),
                    prefill_s = st.prefill_s,
                    decode_s,
                    decode_steps = steps,
                    decode_tok_s = if decode_s > 0.0 { steps as f64 / decode_s } else { 0.0 },
                    "task done ({arch} multi-stream)"
                );
                finished.push(i);
            }
        }
        for &i in finished.iter().rev() {
            let st = self.streams.swap_remove(i);
            self.runner.close_stream(st.slot);
            if let Some(down) = self.transport.downstream.clone() {
                if let Err(e) = self.block_on(send_stream_close(&down, st.slot as u32)) {
                    warn!(slot = st.slot, "stream close not relayed: {e}");
                }
            }
        }
        if self.streams.is_empty() {
            return out;
        }
        // ---- decode: one batched forward over every surviving stream ----
        let hs = self.runner.hidden_size();
        let slots: Vec<usize> = self.streams.iter().map(|s| s.slot).collect();
        let mut hidden = Vec::with_capacity(slots.len() * hs);
        for st in &self.streams {
            debug_assert_eq!(Some(st.pos), self.runner.stream_pos(st.slot));
            hidden.extend(self.runner.embed_token(st.next as u32));
        }
        let rows = slots.len();
        let fail_batch = |this: &mut Self, out: &mut Vec<(TaskId, Chunk)>, msg: String| {
            warn!(error = %msg, streams = rows, "multi-stream forward failed; aborting the batch");
            for st in this.streams.drain(..) {
                this.runner.close_stream(st.slot);
                out.push((st.id.clone(), Chunk::error(st.id, msg.clone())));
            }
        };
        let runner = &mut self.runner;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let h = runner.decode_streams(hidden, &slots);
            runner.head_logits_rows(&h, rows)
        }));
        let logits = match outcome {
            Ok(l) => l,
            Err(payload) => {
                fail_batch(self, &mut out, panic_message(payload));
                return out;
            }
        };
        let vocab = logits.len() / rows;
        let mut failed: Vec<(usize, String)> = Vec::new();
        for (i, st) in self.streams.iter_mut().enumerate() {
            let l = &logits[i * vocab..(i + 1) * vocab];
            if st.grammar.is_some() {
                // A json stream: masked pick, committed now (the next
                // emission always sends it); a failure ends this stream only
                // (a best-effort grammar is dropped instead).
                let (history, cfg, rng) = (&st.history, &st.cfg, &mut st.rng);
                let picked = st
                    .best_effort
                    .pick(&mut st.grammar, |mask| {
                        crate::sampling::sample(l, history, cfg, rng, mask)
                    })
                    .and_then(|next| Ok((next, st.best_effort.commit(&mut st.grammar, next)?)));
                match picked {
                    Ok((next, finished)) => {
                        st.next = next;
                        st.grammar_finished = finished;
                    }
                    Err(e) => failed.push((i, e.to_string())),
                }
            } else {
                st.next = crate::sampling::sample_unmasked(l, &st.history, &st.cfg, &mut st.rng);
            }
            st.pos += 1;
        }
        for (i, msg) in failed.into_iter().rev() {
            let st = self.streams.swap_remove(i);
            warn!(task = %st.id, error = %msg, "structured output failed; stream aborted");
            self.runner.close_stream(st.slot);
            out.push((st.id.clone(), Chunk::error(st.id, msg)));
        }
        // ---- aggregate log every ~16 steps ----
        let (ref mut toks, ref mut wall, ref mut steps) = self.stream_log;
        *toks += rows as u64;
        *wall += step_started.elapsed();
        *steps += 1;
        if *steps >= 16 {
            let secs = wall.as_secs_f64();
            info!(
                streams = rows,
                steps = *steps,
                step_ms = secs * 1e3 / *steps as f64,
                aggregate_tok_s = if secs > 0.0 { *toks as f64 / secs } else { 0.0 },
                "{arch} multi-stream decode"
            );
            self.stream_log = (0, Duration::ZERO, 0);
        }
        out
    }

    /// Tokenize, prefill and seed one task as a stream. On failure the task's
    /// terminal chunk is returned instead.
    #[allow(clippy::result_large_err)]
    fn admit_stream(
        &mut self,
        task: GenerationTask,
        compiled: Option<CompiledGrammar>,
    ) -> Result<(), (TaskId, Chunk)> {
        let started = Instant::now();
        if compiled.is_some() && task.resume_ids().is_some() {
            return Err(decline_resumed_grammar_task(&task.task_id));
        }
        let Some(tok) = self.tokenizer.as_ref() else {
            let e = Chunk::error(task.task_id.clone(), "engine has no tokenizer".to_string());
            return Err((task.task_id, e));
        };
        let mut prompt_ids: Vec<u32> = match tok.encode(task.prompt.as_str(), true) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => {
                let c = Chunk::error(
                    task.task_id.clone(),
                    format!("tokenizer encode failed: {e}"),
                );
                return Err((task.task_id, c));
            }
        };
        if prompt_ids.is_empty() {
            let c = Chunk::final_marker(task.task_id.clone(), "");
            return Err((task.task_id, c));
        }
        let max_seq = self.runner.max_seq();
        if prompt_ids.len() > max_seq {
            warn!(
                task = %task.task_id,
                prompt_tokens = prompt_ids.len(),
                context_budget = max_seq,
                "prompt exceeds context budget; dropping the tail (newest tokens)"
            );
            prompt_ids.truncate(max_seq);
        }
        let Some(slot) = self.runner.open_stream() else {
            // Capacity is checked by the caller; a runner refusing anyway is a bug.
            let c = Chunk::error(task.task_id.clone(), "no free stream slot".to_string());
            return Err((task.task_id, c));
        };
        let hs = self.runner.hidden_size();
        let rows = prompt_ids.len();
        let mut hidden = Vec::with_capacity(rows * hs);
        for &t in &prompt_ids {
            hidden.extend(self.runner.embed_token(t));
        }
        let cfg = sampling_from_task(&task);
        let mut rng = crate::sampling::init_rng(cfg.seed);
        let history: Vec<i64> = Vec::new();
        let runner = &mut self.runner;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let h = runner.prefill_stream(slot, hidden, rows);
            runner.head_logits(&h[(rows - 1) * hs..rows * hs])
        }));
        let logits = match outcome {
            Ok(l) => l,
            Err(payload) => {
                let msg = panic_message(payload);
                warn!(task = %task.task_id, error = %msg, "stream prefill failed; task aborted");
                self.runner.close_stream(slot);
                return Err((task.task_id.clone(), Chunk::error(task.task_id, msg)));
            }
        };
        // Structured output: the first token is masked and committed here,
        // every later one in `step_streams`.
        let mut grammar = None;
        let mut grammar_finished = false;
        let mut best_effort = BestEffort::of(&task);
        let next = if let Some(compiled) = compiled {
            let picked = activate(&compiled, &[]).and_then(|gm| {
                grammar = Some(gm);
                let next = best_effort.pick(&mut grammar, |mask| {
                    crate::sampling::sample(&logits, &history, &cfg, &mut rng, mask)
                })?;
                grammar_finished = best_effort.commit(&mut grammar, next)?;
                Ok(next)
            });
            match picked {
                Ok(next) => next,
                Err(e) => {
                    warn!(task = %task.task_id, error = %e, "structured output failed; task aborted");
                    self.runner.close_stream(slot);
                    return Err((
                        task.task_id.clone(),
                        Chunk::error(task.task_id, e.to_string()),
                    ));
                }
            }
        } else {
            crate::sampling::sample_unmasked(&logits, &history, &cfg, &mut rng)
        };
        let prefill_s = started.elapsed().as_secs_f64();
        info!(
            task = %task.task_id,
            slot,
            prompt_tokens = rows,
            prefill_s,
            streams = self.streams.len() + 1,
            "stream admitted"
        );
        self.streams.push(StreamActive {
            id: task.task_id,
            slot,
            group: 0,
            state: StreamState::Ready,
            cancelled: false,
            cfg,
            history,
            rng,
            max_new: task.max_tokens.max(1) as usize,
            started,
            prefill_s,
            decode_started: Instant::now(),
            prompt_len: rows,
            next,
            pos: rows,
            generated: Vec::new(),
            emitted: 0,
            feed: VecDeque::new(),
            grammar,
            grammar_finished,
            best_effort,
        });
        Ok(())
    }

    /// Longest prompt prefix cached for `tenant` that is a STRICT prefix of
    /// `prompt` (length `< prompt.len()`, so at least the last token is always
    /// prefilled to produce logits). Returns `(key, len)`. Another tenant's
    /// entries never match, however identical their tokens.
    fn prefix_reuse(&self, tenant: &str, prompt: &[u32]) -> Option<(u64, usize)> {
        let mut best: Option<(u64, usize)> = None;
        for ((owner, toks), key) in &self.prefix_index {
            let k = toks.len();
            if owner == tenant
                && k < prompt.len()
                && prompt[..k] == toks[..]
                && best.is_none_or(|(_, b)| k > b)
            {
                best = Some((*key, k));
            }
        }
        best
    }

    /// Record `prompt`'s KV (LRU-evicting in lockstep with the ranks'
    /// `SliceKvCache`). Returns the key to cache under — the existing one when
    /// `prompt` is already indexed, a fresh one otherwise.
    ///
    /// Reusing the key on a repeat is what keeps the lockstep claim true. This
    /// index dedups by token sequence; every rank's `SliceKvCache` dedups by
    /// key. Minting a fresh key for an already-indexed sequence dropped the old
    /// index entry without evicting anything, while the ranks saw an unfamiliar
    /// key, appended it, and evicted their oldest — so the two sides drifted
    /// apart and `prefix_reuse` could hand out a key no rank still held. With
    /// the key reused, `cache_prefix` hits the key-dedup branch in
    /// `SliceKvCache::insert` and both sides refresh the same entry to MRU.
    ///
    /// Entries dedup by `(tenant, tokens)`: two tenants with the same tokens get
    /// two keys. Keys stay unique across tenants and eviction is by count over
    /// the whole index, so the ranks (keyed by u64 alone) still see the same
    /// inserts and evictions in the same order.
    fn prefix_remember(&mut self, tenant: &str, prompt: &[u32]) -> u64 {
        if let Some(i) = self
            .prefix_index
            .iter()
            .position(|((owner, t), _)| owner == tenant && t == prompt)
        {
            // Refresh to MRU without changing the set; no trim can be due.
            let entry = self.prefix_index.remove(i);
            let key = entry.1;
            self.prefix_index.push(entry);
            return key;
        }
        let key = self.prefix_next_key;
        self.prefix_next_key += 1;
        self.prefix_index
            .push(((tenant.to_string(), prompt.to_vec()), key));
        while self.prefix_index.len() > self.prefix_cap {
            self.prefix_index.remove(0);
        }
        key
    }

    /// Whether rank 0 saves a prefix state whose key is `len` tokens long: no
    /// when it exceeds the runner's `max_prefix_tokens`. Called before
    /// `prefix_remember`, so a skipped save touches neither the index, the
    /// local slice cache nor the downstream ranks (all stay in lockstep). The
    /// key length is the same on every rank, so only rank 0 needs to decide.
    fn prefix_save_fits(&self, task: &TaskId, len: usize) -> bool {
        match self.runner.max_prefix_tokens() {
            Some(cap) if len > cap => {
                info!(
                    task = %task,
                    key_tokens = len,
                    max_prefix_tokens = cap,
                    "kv-prefix cache save skipped: key longer than the cap"
                );
                false
            }
            _ => true,
        }
    }

    /// Forget every indexed prefix after a prefix-cache frame may not have
    /// reached every rank: a failed `send_cache_prefix`, or a failure after a
    /// hit (`send_restore_prefix` or the suffix prefill). Left in place, a key
    /// some downstream rank lacks is restored again on rank 0 by the next turn
    /// of that chat, the downstream misses it and drops its links, and every
    /// retry of the chat fails the same way until the key is evicted.
    ///
    /// The whole index goes, not just the one key, because only the whole
    /// index puts the lockstep back for every rank whatever it did or did not
    /// receive. Lockstep here means rank 0's index is the newest-end suffix of
    /// every rank's slice cache, in the same order: then a key rank 0 hands out
    /// is held by every rank, and every insert evicts a key the index no longer
    /// names or the same key on both sides. Dropping one key breaks that on a
    /// rank that did receive it (it now holds a newer key the index lacks, so it
    /// evicts an indexed key one insert early), and the next hit on that
    /// evicted key fails the same way. An empty index is a suffix of anything,
    /// keys are never reused, and the stale entries left in rank 0's and the
    /// ranks' slice caches are older than every key inserted after this, so they
    /// are evicted first and never restored. Costs one full prefill per cached
    /// chat, only after a link failure.
    fn prefix_index_forget_all(&mut self, task: &TaskId, why: &str) {
        if !self.prefix_index.is_empty() {
            warn!(
                task = %task,
                dropped = self.prefix_index.len(),
                "kv-prefix cache index cleared ({why}); the next turns prefill in full"
            );
            self.prefix_index.clear();
        }
    }

    fn block_on<F: std::future::Future>(&self, fut: F) -> F::Output {
        cascadia_runner::run_async(&self.runtime_handle, fut)
    }

    fn is_last(&self) -> bool {
        self.transport.is_last()
    }

    fn step_single_stage(&mut self) -> Vec<(TaskId, Chunk)> {
        let task = match self.pending.pop_front() {
            Some(t) => t,
            None => return Vec::new(),
        };
        let compiled = self.grammars.remove(&task.task_id);
        if compiled.is_some() && task.resume_ids().is_some() {
            return vec![decline_resumed_grammar_task(&task.task_id)];
        }
        let Some(tok) = self.tokenizer.as_ref() else {
            warn!(task = %task.task_id, "dsv4 engine has no tokenizer");
            let e = Chunk::error(task.task_id.clone(), "engine has no tokenizer".to_string());
            return vec![(task.task_id, e)];
        };
        let started = Instant::now();
        let prompt_ids: Vec<u32> = match tok.encode(task.prompt.as_str(), true) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => {
                warn!(task = %task.task_id, "tokenizer encode failed: {e}");
                return vec![(
                    task.task_id.clone(),
                    Chunk::error(task.task_id, format!("tokenizer encode failed: {e}")),
                )];
            }
        };
        if prompt_ids.is_empty() {
            return vec![(task.task_id.clone(), Chunk::final_marker(task.task_id, ""))];
        }
        let max_new = task.max_tokens.max(1) as usize;
        let sampling_cfg = sampling_from_task(&task);
        // Mirror step_first: an over-budget prompt is truncated (head kept, tail
        // dropped) inside generate — never silently, so log it loudly.
        let max_seq = self.runner.max_seq();
        if prompt_ids.len() > max_seq {
            warn!(
                task = %task.task_id,
                prompt_tokens = prompt_ids.len(),
                context_budget = max_seq,
                dropped = prompt_ids.len() - max_seq,
                "prompt exceeds context budget; dropping the tail (newest tokens) — \
                 the response answers only the first {max_seq} tokens"
            );
        }
        // A failure inside the forward (an expert-parallel worker that errored
        // or dropped, an assertion in a shell) unwinds through the runner, which
        // has no error channel: catch it here, reset the sequence state the
        // half-finished turn left behind, and fail THIS task instead of the
        // process. The panic message carries the worker/layer diagnostics.
        //
        // KV-prefix cache (on by default for single-machine qwen4, opt-in
        // otherwise), the same one the multi-rank path uses: on a hit the
        // runner restores the longest cached strict prefix and only the suffix
        // is prefilled; the prompt-end state (runners that ask for it) and the
        // prompt+answer state are saved under keys `prefix_remember` hands out,
        // keeping this index and the runner's slice cache in lockstep. A state
        // whose key is longer than `max_prefix_tokens` is not saved. Off
        // (`prefix_cache_enabled() == false`): base 0 and no snapshot, the
        // original full-prefill path.
        let n_prefill = prompt_ids.len().min(max_seq);
        let use_cache = self.runner.prefix_cache_enabled();
        let mut base = 0usize;
        if use_cache {
            match self.prefix_reuse(&task.tenant, &prompt_ids[..n_prefill]) {
                Some((key, k)) if self.runner.restore_prefix(key) == Some(k) => {
                    info!(
                        task = %task.task_id,
                        arch = self.runner.arch_name(),
                        reused = k,
                        prompt = n_prefill,
                        suffix = n_prefill - k,
                        "kv-prefix cache HIT: prefilling suffix only"
                    );
                    base = k;
                }
                Some((key, k)) => {
                    warn!(
                        task = %task.task_id,
                        arch = self.runner.arch_name(),
                        expected = k,
                        "kv-prefix cache index/slice disagreement; full prefill"
                    );
                    // Drop the stale entry so the next turn of this
                    // conversation does not re-miss on the same key. The
                    // base-0 generate below resets whatever the restore set.
                    self.prefix_index.retain(|(_, k2)| *k2 != key);
                }
                None => {}
            }
        }
        // Indexed before the forward, cached by the runner right after the
        // prefill; a panic in between is handled by forgetting the index below.
        let prompt_end_key = (use_cache
            && self.runner.save_prompt_end_prefix()
            && self.prefix_save_fits(&task.task_id, n_prefill))
        .then(|| self.prefix_remember(&task.tenant, &prompt_ids[..n_prefill]));
        // Whether the runner cached the prompt-end key: a structured-output
        // failure before the prefill (the grammar not activating) leaves it
        // indexed but not cached.
        let mut prompt_end_cached = false;
        let mut after_prefill = |r: &mut R| {
            if let Some(key) = prompt_end_key {
                r.cache_prefix(key);
                prompt_end_cached = true;
            }
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            match compiled.as_ref() {
                // Structured output: a masked run that ends when the JSON does.
                Some(c) => activate(c, &[]).and_then(|mut gm| {
                    crate::staged::run_generation(
                        &mut self.runner,
                        &prompt_ids,
                        base,
                        max_new,
                        &sampling_cfg,
                        &mut after_prefill,
                        Some(&mut gm),
                        &mut BestEffort::of(&task),
                    )
                }),
                None => {
                    let (tokens, hit_context_cap, timing) = self.runner.generate_reason_timed_from(
                        &prompt_ids,
                        base,
                        max_new,
                        &sampling_cfg,
                        &mut after_prefill,
                    );
                    Ok(crate::staged::Generation {
                        tokens,
                        hit_context_cap,
                        grammar_finished: false,
                        timing,
                    })
                }
            }
        }));
        let (generated, hit_context_cap, grammar_finished, timing) = match outcome {
            Ok(Ok(g)) => (g.tokens, g.hit_context_cap, g.grammar_finished, g.timing),
            Ok(Err(e)) => {
                warn!(task = %task.task_id, error = %e, "structured output failed; task aborted");
                self.runner.reset();
                // A prompt-end key indexed but never cached breaks the
                // index/slice lockstep; see `prefix_index_forget_all`.
                if prompt_end_key.is_some() && !prompt_end_cached {
                    self.prefix_index_forget_all(&task.task_id, "structured output failed");
                }
                return vec![(
                    task.task_id.clone(),
                    Chunk::error(task.task_id, e.to_string()),
                )];
            }
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "forward panicked".to_string());
                warn!(task = %task.task_id, error = %msg, "single-stage forward failed; task aborted");
                self.runner.reset();
                // The prompt-end key may be indexed without the runner having
                // cached it; see `prefix_index_forget_all` for why the whole
                // index goes.
                self.prefix_index_forget_all(&task.task_id, "single-stage forward failed");
                return vec![(task.task_id.clone(), Chunk::error(task.task_id, msg))];
            }
        };
        // Save the prompt+answer state as `finalize_pipeline` does: the key is
        // exactly the tokens the runner holds, positions [0, n_prefill +
        // decode_steps) — the last sampled token is never forwarded.
        if use_cache {
            let gen_cached = timing.decode_steps.min(generated.len());
            if self.prefix_save_fits(&task.task_id, n_prefill + gen_cached) {
                let mut key_tokens = prompt_ids[..n_prefill].to_vec();
                key_tokens.extend_from_slice(&generated[..gen_cached]);
                let key = self.prefix_remember(&task.tenant, &key_tokens);
                self.runner.cache_prefix(key);
            }
        }
        let n_tokens = generated.len() as u32;
        let elapsed = started.elapsed().as_secs_f64();
        info!(
            task = %task.task_id,
            tokens = n_tokens,
            elapsed_s = elapsed,
            tok_s = if elapsed > 0.0 { n_tokens as f64 / elapsed } else { 0.0 },
            prefill_s = timing.prefill_s,
            decode_s = timing.decode_s,
            decode_steps = timing.decode_steps,
            decode_tok_s = timing.decode_tok_s(),
            "task done ({} single-stage)",
            self.runner.arch_name()
        );
        // One chunk per token (id + UTF-8-safe text delta), exactly what the
        // pipeline path streams, then an empty final marker — not one
        // whole-turn text: the API's marker translation (Inkling's
        // special-token framing → <think>/<tool_call> delimiters) reads the
        // token ids off each chunk, and a single chunk carrying the whole turn
        // has no ids to align its text with. Same text, same count.
        // Re-borrowed here: the prefix-cache bookkeeping above takes `&mut self`.
        let tok = self
            .tokenizer
            .as_ref()
            .expect("checked at the top of step_single_stage");
        let eos_ids = self.runner.eos_token_ids();
        let preserve = self.runner.preserve_special_delimiters();
        let mut out = Vec::with_capacity(generated.len() + 1);
        let mut emitted = 0usize;
        for i in 0..generated.len() {
            let full = decode_generated_prefix(tok, &generated[..=i], eos_ids, preserve)
                .unwrap_or_default();
            let delta = utf8_safe_delta(&full, &mut emitted);
            let mut c = Chunk::token(task.task_id.clone(), generated[i] as i64, delta);
            c.n_tokens = Some(1);
            c.token_ids = vec![generated[i] as i64];
            if i == 0 {
                // First chunk carries the prompt count too.
                c.prompt_tokens = Some(prompt_ids.len() as u32);
            }
            out.push((task.task_id.clone(), c));
        }
        let mut chunk = Chunk::final_marker(task.task_id.clone(), String::new());
        // The token chunks carry the count; the marker adds none.
        chunk.n_tokens = Some(0);
        // Same omission as the pipeline path: the API reads this and reported 0.
        // `prompt_ids` is already truncated to the context budget above, so its
        // length is the count actually processed.
        chunk.prompt_tokens = Some(prompt_ids.len() as u32);
        chunk.finish_reason = Some(if hit_context_cap {
            FinishReason::Length
        } else {
            finish_reason_for(n_tokens as usize, max_new, grammar_finished)
        });
        out.push((task.task_id.clone(), chunk));
        out
    }

    /// Rank-0 driver: embed + my layers (with the token id for the hash
    /// gates), ship hidden downstream, await the sampled token back.
    /// `sample_back = false` sends ForwardNoSample (prefill-intermediate):
    /// the last rank advances state but must NOT head/sample/record, so
    /// discarded prefill tokens never pollute its penalty history.
    #[allow(clippy::too_many_arguments)]
    fn forward_one_token_first(
        &mut self,
        token: u32,
        pos: usize,
        cfg: &crate::sampling::SamplingConfig,
        downstream: &Arc<TokioMutex<ActivationClient>>,
        sample_back: bool,
        reply_deadline: std::time::Duration,
        grammar: Option<&mut GrammarMask>,
    ) -> Result<i64, String> {
        // Structured output: this step's mask, computed before any KV moves.
        let masked = match grammar {
            Some(gm) => Some(stage_mask_cols(
                &mut self.stage_masks,
                &self.grammar,
                gm,
                1,
            )?),
            None => None,
        };
        let hidden = self.runner.embed_token(token);
        let hidden = self.runner.forward_layers(hidden, pos, Some(token));
        let h = self.runner.hidden_size() as u32;
        if let Some((cols, tag)) = masked {
            let token = self.block_on(masked_forward_exchange(
                downstream,
                &self.stage_masks,
                pos as u32,
                cfg,
                &hidden,
                [1, 1, h],
                &cols,
                tag,
                reply_deadline,
                &self.mask_send,
                self.mask_evidence,
            ))?;
            // An acknowledged single-row step: every stage of this link
            // masks, so batched and stream frames may carry masks too.
            self.mask_evidence = true;
            return Ok(token);
        }
        let plain = self.block_on(async {
            if sample_back {
                send_forward(downstream, pos as u32, cfg, &hidden, [1, 1, h], true)
                    .await
                    .map_err(|e| format!("send_forward: {e}"))?;
            } else {
                send_forward_nosample(downstream, pos as u32, cfg, &hidden, [1, 1, h])
                    .await
                    .map_err(|e| format!("send_forward_nosample: {e}"))?;
            }
            // The Token reply is owed to a frame we just sent — bound the wait on
            // a strict deadline (never the idle ceiling) so a downstream that dies
            // mid-request surfaces as a fast error instead of wedging the task and
            // every upstream rank; see [`crate::dist::recv_token_reply`].
            crate::dist::recv_token_reply_with(
                downstream,
                reply_deadline,
                Some(&self.stage_masks.latch),
            )
            .await
        });
        // A failed step: the next masked frame goes full.
        plain.inspect_err(|_| self.mask_send.clear())
    }

    /// Strict deadline for the Token reply owed to one forwarded token.
    ///
    /// dsv4 forwards the prompt one token at a time (no batched-prefill frame),
    /// so a prefill reply and a decode reply carry the same single-token compute
    /// through the chain — there is no whole-prompt tail to wait out, and hence
    /// no reason to apply the batched `PREFILL_REPLY_TIMEOUT_FACTOR` widening
    /// here. A healthy per-token reply lands well inside the observed TTFT
    /// (~seconds); `recv_timeout` (default 60 s, env/config tunable) is a wide
    /// margin over that yet short enough that a black-holed peer — one that dies
    /// without a clean FIN/RST, the failure mode seen on this fleet — surfaces
    /// as a fast error inside a client's request window instead of a wedge.
    fn reply_deadline() -> std::time::Duration {
        per_token_reply_budget(cascadia_transport::recv_timeout())
    }

    /// Strict deadline for the Token reply owed to a BATCHED prefill window
    /// (`forward_prompt_batch_first` / the mid-rank relay in
    /// `handle_forward_batch_prefill`): unlike dsv4's per-token forwarding,
    /// every remaining downstream stage must run the WHOLE window (up to
    /// `MAX_BATCH_COUNT` rows) through compute before replying, so the
    /// per-token `reply_deadline` above is far too tight — the same widening
    /// `recv_token_from_downstream` in cascadia-engine-openvino applies for
    /// its chunked-prefill path, so the two crates agree on what "a prefill
    /// budget" means. Clamped under the frame-idle ceiling — see
    /// `prefill_reply_budget`.
    fn reply_deadline_prefill() -> std::time::Duration {
        prefill_reply_budget(
            cascadia_transport::recv_timeout(),
            cascadia_transport::frame_idle_ceiling(),
        )
    }

    fn step_first(&mut self) -> Vec<(TaskId, Chunk)> {
        // Token-streaming state machine. When idle, `begin_generation` pops the
        // next task, runs prefill (batched or per-token), and stashes the
        // in-flight state in `self.active`; it returns `Some(chunks)` only on a
        // terminal outcome (no pending task -> empty, or an encode / reset /
        // prefill failure -> a final / error chunk) and leaves `active` unset.
        // On success it returns `None` and we fall through to `decode_step`,
        // which emits the first token this same call. Every subsequent `step`
        // decodes and emits exactly one token, finalizing (post-decode prefix
        // cache + final marker) when the task ends. This mirrors the OV
        // pipeline engines (qwen36) so glm5 + dsv4 stream per-token instead of
        // returning the whole completion on one final marker — the client sees
        // the first token after TTFT, not after the full (slow, I/O-bound)
        // decode.
        if self.active.is_none() {
            if let Some(terminal) = self.begin_generation() {
                return terminal;
            }
        }
        self.decode_step()
    }

    /// Pop + prefill the next task, seeding `self.active` with the first token
    /// to emit. Returns `Some(chunks)` on a terminal outcome (no pending task,
    /// or a setup failure) with `active` left `None`; `None` once streaming has
    /// begun (`active` is `Some` and `active.next` is the first generated
    /// token). This is the old monolithic `step_first` up to — but not
    /// including — the decode loop, which is now `decode_step`.
    fn begin_generation(&mut self) -> Option<Vec<(TaskId, Chunk)>> {
        let mut task = match self.pending.pop_front() {
            Some(t) => t,
            None => return Some(Vec::new()),
        };
        let mut compiled = self.grammars.remove(&task.task_id);
        // No forced-prefix path here: silently ignoring the ids would regenerate
        // from scratch and the caller would splice that after the client's
        // already-received prefix as if it were the resumed tail. Decline with the
        // sentinel first chunk so the caller excludes this peer and re-routes —
        // same shape as the MiniMax single-stage decline above.
        if task.resume_ids().is_some() {
            let id = task.task_id.clone();
            return Some(vec![(
                id.clone(),
                Chunk::error(
                    id,
                    "resume_unsupported: pipeline engine has no forced-prefix path".to_string(),
                ),
            )]);
        }
        let id = task.task_id.clone();
        let Some(downstream) = self.transport.downstream.clone() else {
            warn!(task = %id, "rank 0 has no downstream; cannot drive pipeline");
            return Some(vec![(
                id.clone(),
                Chunk::error(id, "rank 0 missing downstream"),
            )]);
        };
        if self.tokenizer.is_none() {
            warn!(task = %id, "dsv4 rank 0 has no tokenizer");
            return Some(vec![(
                id.clone(),
                Chunk::error(id, "dsv4 rank 0 has no tokenizer".to_string()),
            )]);
        }
        let started = Instant::now();
        let prompt_ids: Vec<u32> = match self
            .tokenizer
            .as_ref()
            .unwrap()
            .encode(task.prompt.as_str(), true)
        {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => {
                warn!(task = %id, "tokenizer encode failed: {e}");
                return Some(vec![(
                    id.clone(),
                    Chunk::error(id, format!("tokenizer encode failed: {e}")),
                )]);
            }
        };
        if prompt_ids.is_empty() {
            return Some(vec![(id.clone(), Chunk::final_marker(id, ""))]);
        }
        // Structured output: refused at once while the pipeline is known not
        // to mask (after reading a slow stage's late answer, which clears
        // that); probed first on a link without evidence that it masks; else
        // a fresh matcher (this path declines resumed turns).
        if compiled.is_some() {
            if self.owed_late.is_owed() && !self.read_idle_replies() {
                // A dead link, not an older stage: say so. The late answer
                // owed on it never comes; the next request re-dials it below
                // (a json one before its probe).
                self.forget_old_connection();
                self.peer_disconnected = true;
                return Some(vec![(
                    id.clone(),
                    Chunk::error(id, PROBE_LINK_FAILED.to_string()),
                )]);
            }
            // A best-effort request runs unmasked on a latched link: it never
            // fails on the latch nor pays for the re-probe.
            drop_on_latched_link(&mut task, &mut compiled, &self.stage_masks);
        }
        if compiled.is_some() {
            if let Some(msg) = self.stage_masks.refusal() {
                return Some(vec![(id.clone(), Chunk::error(id, msg))]);
            }
            if !self.mask_evidence {
                // A link the last probe found dead is re-dialed first (as
                // below for every task), or json-only traffic would probe
                // the dead link forever.
                if self.peer_disconnected {
                    if let Ok(true) = self.block_on(relink_idle_downstream(&downstream)) {
                        self.mask_send.clear();
                        self.peer_disconnected = false;
                    }
                }
                if let Err(msg) = self.probe_link(&downstream) {
                    // An unanswered probe latched the link: a best-effort
                    // request runs unmasked instead of failing.
                    if !drop_on_latched_link(&mut task, &mut compiled, &self.stage_masks) {
                        return Some(vec![(id.clone(), Chunk::error(id, msg))]);
                    }
                }
            }
        }
        let mut grammar = match compiled.as_ref().map(|c| activate(c, &[])).transpose() {
            Ok(g) => g,
            Err(e) => {
                warn!(task = %id, error = %e, "structured output failed; task aborted");
                return Some(vec![(id.clone(), Chunk::error(id, e.to_string()))]);
            }
        };
        let mut best_effort = BestEffort::of(&task);
        let max_new = task.max_tokens.max(1) as usize;
        let cfg = sampling_from_task(&task);
        let eos = self.runner.eos_token_ids().to_vec();

        // The next rank may have re-linked since the last task (it drops its
        // links on a lost upstream); a dead link here would fail this task.
        let relinked = self.block_on(relink_idle_downstream(&downstream));
        if let Ok(true) = relinked {
            // A new connection: what the old one proved does not carry over.
            self.mask_evidence = false;
            self.mask_send.clear();
        }
        if let Err(e) = relinked {
            warn!(task = %id, "downstream re-dial: {e}");
            return Some(vec![(
                id.clone(),
                Chunk::error(id, format!("downstream re-dial: {e}")),
            )]);
        }
        self.runner.reset();
        if let Err(e) = self.block_on(send_reset(&downstream)) {
            warn!(task = %id, "send_reset failed: {e}");
            return Some(vec![(id.clone(), Chunk::error(id, format!("reset: {e}")))]);
        }

        // Prefill: only the LAST prompt step asks the last rank to sample
        // (that sample is the first generated token). Intermediate steps go
        // as ForwardNoSample so their discarded tokens never enter the last
        // rank's penalty history — recording them poisoned the first real
        // token (rep-penalty demoted the true continuation) and was the
        // 4-node "deterministic garbage while single-stage is coherent" bug.
        let max_seq = self.runner.max_seq();
        let mut pos = 0usize;
        let mut next: i64 = -1;
        let n_prompt = prompt_ids.len();
        // Truncate an over-long prompt to the context budget; the last forwarded
        // token is the one that asks the last rank to sample (its sampled result
        // is the first generated token). take() keeps the HEAD, so truncation
        // drops the tail — i.e. the newest turn. Never do this silently: a
        // caller whose prompt overflowed the budget is served an answer to a
        // prompt it did not send, so log loudly with the numbers. `PipelineEngine`
        // refuses an over-budget prompt at submit, so this guards other callers.
        let n_prefill = n_prompt.min(max_seq);
        if n_prompt > max_seq {
            warn!(
                task = %id,
                prompt_tokens = n_prompt,
                context_budget = max_seq,
                dropped = n_prompt - max_seq,
                "prompt exceeds context budget; dropping the tail (newest tokens) — \
                 the response answers only the first {max_seq} tokens"
            );
        }
        if self.runner.supports_batched_prefill() && n_prefill > 0 {
            // KV-prefix cache (opt-in here: qwen4 turns it on by default only
            // on one machine): restore the longest cached prefix on every rank,
            // then batch-prefill only the suffix (base = reused length).
            // Skipping the shared prefix skips re-streaming its experts — ~78% of
            // decode time on this NVMe-bound workload. `reuse == 0` (disabled or a
            // miss) is the original full-prefill behaviour.
            let reuse = if self.runner.prefix_cache_enabled() {
                match self.prefix_reuse(&task.tenant, &prompt_ids[..n_prefill]) {
                    // Only reuse when this rank actually restored, and to the
                    // length the index promised. A miss means the index and the
                    // slice caches disagree; a different length means the cached
                    // snapshot does not describe `k` tokens. Either way the peers
                    // have not been told to restore yet, so falling back to a full
                    // prefill is safe — but `restore_prefix` sets `pos` on a hit,
                    // so undo it before prefilling from base 0.
                    Some((key, k)) if self.runner.restore_prefix(key) == Some(k) => {
                        if let Err(e) = self.block_on(send_restore_prefix(&downstream, key)) {
                            warn!(task = %id, "send_restore_prefix failed: {e}");
                            self.prefix_index_forget_all(&id, "restore_prefix send failed");
                            return Some(vec![(
                                id.clone(),
                                Chunk::error(id, format!("restore_prefix: {e}")),
                            )]);
                        }
                        info!(
                            task = %id,
                            arch = self.runner.arch_name(),
                            reused = k,
                            prompt = n_prefill,
                            suffix = n_prefill - k,
                            "kv-prefix cache HIT: prefilling suffix only"
                        );
                        k
                    }
                    Some((key, k)) => {
                        warn!(
                            task = %id,
                            arch = self.runner.arch_name(),
                            expected = k,
                            "kv-prefix cache index/slice disagreement; full prefill"
                        );
                        // Drop the stale entry so the next turn of this
                        // conversation does not re-miss on the same key.
                        self.prefix_index.retain(|(_, k2)| *k2 != key);
                        self.runner.reset();
                        0
                    }
                    None => 0,
                }
            } else {
                0
            };
            // Prefill the suffix in windows of at most MAX_BATCH_COUNT rows (the
            // wire caps one ForwardBatch at MAX_BATCH_COUNT, since it was built for
            // spec-decode K). KV accumulates across windows exactly as it would
            // token-by-token; every window but the last is NoSample, and only the
            // final ForwardBatchPrefill samples the first generated token — so no
            // mid-prompt row is recorded into the last rank's rep-penalty history.
            let suffix = &prompt_ids[reuse..n_prefill];
            // Structured output on a link without evidence that it masks:
            // the batch carries every row but the last unmasked and unsampled,
            // and the last row goes as a masked single-row `Forward` (see
            // `mask_evidence`).
            let row_last = grammar.is_some() && !self.mask_evidence && !suffix.is_empty();
            let (suffix, last_row) = if row_last {
                let (body, last) = suffix.split_at(suffix.len() - 1);
                (body, Some(last[0]))
            } else {
                (suffix, None)
            };
            let win = crate::dist::MAX_BATCH_COUNT as usize;
            let n_windows = suffix.len().div_ceil(win);
            let mut wbase = reuse;
            for (wi, chunk) in suffix.chunks(win).enumerate() {
                let is_last = wi + 1 == n_windows && last_row.is_none();
                if is_last {
                    best_effort.drop_unmaskable(&mut grammar);
                }
                let gm = if is_last { grammar.as_mut() } else { None };
                match self.forward_prompt_batch_first(chunk, wbase, &cfg, &downstream, is_last, gm)
                {
                    Ok(tok_back) => {
                        if is_last {
                            next = tok_back;
                        }
                    }
                    Err(e) => {
                        warn!(task = %id, "batched prefill window {wi} failed: {e}");
                        if reuse > 0 {
                            // A downstream that lacked the restored key drops its
                            // links, which surfaces here.
                            self.prefix_index_forget_all(&id, "prefill failed after a hit");
                        }
                        return Some(vec![(id.clone(), Chunk::error(id, e))]);
                    }
                }
                wbase += chunk.len();
            }
            if let Some(t) = last_row {
                best_effort.drop_unmaskable(&mut grammar);
                match self.forward_one_token_first(
                    t,
                    n_prefill - 1,
                    &cfg,
                    &downstream,
                    true,
                    Self::reply_deadline(),
                    grammar.as_mut(),
                ) {
                    Ok(tok_back) => next = tok_back,
                    Err(e) => {
                        warn!(task = %id, "prefill final row failed: {e}");
                        return Some(vec![(id.clone(), Chunk::error(id, e))]);
                    }
                }
            }
            pos = n_prefill;
        } else {
            for (i, &t) in prompt_ids.iter().take(n_prefill).enumerate() {
                let sample_back = i + 1 == n_prefill;
                if sample_back {
                    best_effort.drop_unmaskable(&mut grammar);
                }
                let gm = if sample_back { grammar.as_mut() } else { None };
                match self.forward_one_token_first(
                    t,
                    pos,
                    &cfg,
                    &downstream,
                    sample_back,
                    Self::reply_deadline(),
                    gm,
                ) {
                    Ok(tok_back) => next = tok_back,
                    Err(e) => {
                        warn!(task = %id, "prefill forward failed: {e}");
                        return Some(vec![(id.clone(), Chunk::error(id, e))]);
                    }
                }
                pos += 1;
            }
        }

        // KV-prefix cache: also snapshot the state at the END OF THE PROMPT (KV
        // positions [0, n_prefill)), not only at the end of the answer
        // (`finalize_pipeline`). A thinking chat template (Qwen4) ends the
        // generation prompt with `<|im_start|>assistant\n<think>` but renders the
        // same turn in the next request's history as `<think></think>` + answer
        // (or `<think>` + reasoning + `</think>` + answer), so the saved
        // prompt+answer key stops matching the follow-up right after `<think>`
        // and every follow-up misses. The prompt itself is still an exact prefix
        // of the follow-up, and recurrent (GDN) state cannot be rolled back to an
        // arbitrary token, so this point has to be saved while we are at it.
        // `prefix_remember` + `cache_prefix` on every rank, in the same order as
        // finalize, keeps the index and the ranks' slice caches in lockstep.
        // Each request can therefore use up to 2 of the `prefix_cap` slots.
        // A failed send leaves a rank without the key: forget the index (see
        // `prefix_index_forget_all`).
        // Only for runners that ask for it (`save_prompt_end_prefix`): where
        // the prompt+answer snapshot already matches a follow-up (glm5) this
        // point would only spend a slot and a snapshot before the first token.
        if self.runner.prefix_cache_enabled()
            && self.runner.save_prompt_end_prefix()
            && n_prefill > 0
            && self.prefix_save_fits(&id, n_prefill)
        {
            let key = self.prefix_remember(&task.tenant, &prompt_ids[..n_prefill]);
            self.runner.cache_prefix(key);
            if let Err(e) = self.block_on(send_cache_prefix(&downstream, key)) {
                warn!(task = %id, "prompt-end send_cache_prefix failed: {e}");
                self.prefix_index_forget_all(&id, "cache_prefix send failed");
            }
        }

        let grammar_finished = match best_effort.commit(&mut grammar, next) {
            Ok(f) => f,
            Err(e) => {
                warn!(task = %id, error = %e, "structured output failed; task aborted");
                return Some(vec![(id.clone(), Chunk::error(id, e.to_string()))]);
            }
        };

        // Prefill produced the first token (`next`) at KV position `pos`. Stash
        // the in-flight state; `decode_step` emits `next` on the next (this)
        // call and drives one token per `step` from here.
        self.active = Some(PipeActive {
            id,
            downstream,
            cfg,
            eos,
            max_new,
            max_seq,
            started,
            prompt_ids: prompt_ids[..n_prefill].to_vec(),
            tenant: task.tenant,
            n_prefill,
            next,
            pos,
            generated: Vec::with_capacity(max_new),
            emitted: 0,
            hit_context_cap: false,
            grammar,
            grammar_finished,
            best_effort,
        });
        None
    }

    /// Emit one token from the in-flight task, or finalize when it ends. This is
    /// one iteration of the old monolithic decode loop: push `next` to
    /// `generated`, stream its UTF-8-safe delta, then — in the SAME post-push
    /// order the loop used — stop on max_new / EOS / context-cap, or forward the
    /// token to obtain the next one. Preserving that order keeps the emitted
    /// token set, text, count, and finish_reason bit-identical to the batch
    /// driver. A finalizing step returns `[token, final_marker]`; the runner
    /// buffers the marker and drains it on the next poll (see
    /// `cascadia_runner::ChunkStream::poll_next`).
    fn decode_step(&mut self) -> Vec<(TaskId, Chunk)> {
        let id = self.active.as_ref().unwrap().id.clone();
        let next = self.active.as_ref().unwrap().next;
        let next_u = next as u32;

        // Push first (mirrors the old loop: the token sampled from the last
        // in-range position is always emitted, even when it triggers the stop).
        self.active.as_mut().unwrap().generated.push(next_u);

        // UTF-8-safe delta: decode the whole output so far and stream the bytes
        // past what we've already emitted. A trailing U+FFFD means a multi-byte
        // char is split across tokens — hold the delta until the next token
        // completes it (matches qwen36). The token is still counted (n_tokens=1)
        // so the completion total equals `generated.len()` as the batch driver
        // reported it.
        let full = decode_generated_prefix(
            self.tokenizer.as_ref().unwrap(),
            &self.active.as_ref().unwrap().generated,
            self.runner.eos_token_ids(),
            self.runner.preserve_special_delimiters(),
        )
        .unwrap_or_default();
        let delta = {
            let a = self.active.as_mut().unwrap();
            utf8_safe_delta(&full, &mut a.emitted)
        };
        let mut token_chunk = Chunk::token(id.clone(), next, delta);
        token_chunk.n_tokens = Some(1);
        // Splicer poison bypass (same stamp as the sparse/ovmoe
        // decode paths): token_id==0 with empty token_ids reads as id-less and
        // makes the stream resume-ineligible; token 0 is a legal sample.
        token_chunk.token_ids = vec![next];
        {
            // First token: the prompt count rides it too.
            let a = self.active.as_ref().unwrap();
            if a.generated.len() == 1 {
                token_chunk.prompt_tokens = Some(a.n_prefill as u32);
            }
        }

        let (gen_len, max_new, is_eos, pos, max_seq, grammar_finished) = {
            let a = self.active.as_ref().unwrap();
            (
                a.generated.len(),
                a.max_new,
                a.eos.contains(&next_u),
                a.pos,
                a.max_seq,
                a.grammar_finished,
            )
        };
        // Stop on the token cap, an EOS or a completed JSON (checked after the
        // push, as the loop did): the just-emitted token was the last one.
        if gen_len >= max_new || is_eos || grammar_finished {
            let mut out = vec![(id, token_chunk)];
            out.extend(self.finalize_pipeline(true));
            return out;
        }
        // Stop before forwarding at pos == max_seq (the caches can't hold that
        // absolute position); the token sampled from the last in-range position
        // was already emitted above. `length`, not `stop`.
        if pos >= max_seq {
            self.active.as_mut().unwrap().hit_context_cap = true;
            let mut out = vec![(id, token_chunk)];
            out.extend(self.finalize_pipeline(true));
            return out;
        }

        // Forward the emitted token to sample the next one.
        let downstream = self.active.as_ref().unwrap().downstream.clone();
        let cfg = self.active.as_ref().unwrap().cfg.clone();
        let a = self.active.as_mut().unwrap();
        let mut gm = a.grammar.take();
        // A best-effort grammar that can't be masked is dropped: the step
        // goes unmasked.
        a.best_effort.drop_unmaskable(&mut gm);
        let json = gm.is_some();
        match self.forward_one_token_first(
            next_u,
            pos,
            &cfg,
            &downstream,
            true,
            Self::reply_deadline(),
            gm.as_mut(),
        ) {
            Ok(tok_back) => {
                let a = self.active.as_mut().unwrap();
                let committed = a.best_effort.commit(&mut gm, tok_back);
                a.next = tok_back;
                a.pos += 1;
                a.grammar = gm;
                match committed {
                    Ok(finished) => {
                        a.grammar_finished = finished;
                        vec![(id, token_chunk)]
                    }
                    Err(e) => {
                        warn!(task = %id, error = %e, "structured output failed; task aborted");
                        self.active = None;
                        vec![
                            (id.clone(), token_chunk),
                            (id.clone(), Chunk::error(id, e.to_string())),
                        ]
                    }
                }
            }
            Err(e) if json => {
                // A json task never ends as a clean completion on a failed
                // step: its output is an unfinished JSON document.
                warn!(task = %id, "decode forward failed: {e}");
                self.active = None;
                vec![(id.clone(), token_chunk), (id.clone(), Chunk::error(id, e))]
            }
            Err(e) => {
                // A mid-decode wire failure emits the partial output as a clean
                // completion (matches the old loop's `break`): the streamed
                // tokens stand, finish_reason falls out of the token count.
                warn!(task = %id, "decode forward failed; emitting partial output: {e}");
                let mut out = vec![(id, token_chunk)];
                out.extend(self.finalize_pipeline(false));
                out
            }
        }
    }

    /// Finish the in-flight task: log throughput, cache the full
    /// [prompt + response] KV prefix (when the cache is on, only when `cache`,
    /// and only when the key fits `max_prefix_tokens`), and emit
    /// the final marker with the OpenAI finish_reason. Consumes `self.active`.
    /// The final marker carries no text — every visible byte already streamed
    /// as a token delta.
    ///
    /// `cache` is false when finalizing from a failed forward. `a.pos` only
    /// advances on the `Ok` arm, but `forward_one_token_first` mutates the
    /// runner's KV before it touches the wire — so after a failure the runner
    /// holds one position more than `a.pos` describes. Caching there would
    /// store a snapshot one longer than the key naming it, and the next turn
    /// restoring that key would land every rank at a position rank 0 does not
    /// prefill from. Skipping it also avoids inserting into the index while a
    /// `send_cache_prefix` down the just-failed wire drops the peers' copy.
    fn finalize_pipeline(&mut self, cache: bool) -> Vec<(TaskId, Chunk)> {
        let Some(a) = self.active.take() else {
            return Vec::new();
        };
        let n_tokens = a.generated.len() as u32;
        let elapsed = a.started.elapsed().as_secs_f64();
        info!(
            task = %a.id,
            tokens = n_tokens,
            total = self.total,
            elapsed_s = elapsed,
            tok_s = if elapsed > 0.0 { n_tokens as f64 / elapsed } else { 0.0 },
            "task done (dsv4 pipeline-parallel)"
        );
        // Cache the full [prompt + generated] KV (positions [0, pos)) on every
        // rank, so the NEXT turn — which resends this response as an assistant
        // message — reuses the whole conversation (prompt AND response), not just
        // the prompt. The key is exactly the tokens whose KV is now cached (pos
        // covers the prompt plus every forwarded generated token).
        let gen_cached = a.pos.saturating_sub(a.n_prefill).min(a.generated.len());
        if cache
            && self.runner.prefix_cache_enabled()
            && self.prefix_save_fits(&a.id, a.prompt_ids.len() + gen_cached)
        {
            let mut key_tokens = a.prompt_ids.clone();
            key_tokens.extend_from_slice(&a.generated[..gen_cached]);
            let key = self.prefix_remember(&a.tenant, &key_tokens);
            self.runner.cache_prefix(key);
            if let Err(e) = self.block_on(send_cache_prefix(&a.downstream, key)) {
                warn!(task = %a.id, "post-decode send_cache_prefix failed: {e}");
                self.prefix_index_forget_all(&a.id, "cache_prefix send failed");
            }
        }
        let mut chunk = Chunk::final_marker(a.id.clone(), "");
        // The completion's tokens all rode the streamed token chunks (each
        // n_tokens=1); the final marker carries none. Set it explicitly to 0 so
        // an orchestrator summing the per-frame SSE `n_tokens` field (which
        // renders `n_tokens.unwrap_or(1)`) doesn't count a phantom token here.
        chunk.n_tokens = Some(0);
        // Without this the API reports `prompt_tokens: 0` on every response —
        // it reads `chunk.prompt_tokens`, and this engine never set it (the OV
        // engines do). `n_prefill`, not `prompt_ids.len()`, because an
        // over-budget prompt is truncated and the count should describe the
        // tokens actually processed.
        chunk.prompt_tokens = Some(a.n_prefill as u32);
        chunk.finish_reason = Some(if a.hit_context_cap {
            FinishReason::Length
        } else {
            finish_reason_for(n_tokens as usize, a.max_new, a.grammar_finished)
        });
        vec![(a.id, chunk)]
    }

    fn step_worker(&mut self) -> Vec<(TaskId, Chunk)> {
        if self.peer_disconnected {
            if !relink_worker_step(
                &self.transport,
                &self.runtime_handle,
                self.rank,
                &self.mid_late,
            ) {
                return Vec::new();
            }
            self.peer_disconnected = false;
        }
        let Some(upstream) = self.transport.upstream.clone() else {
            warn!("worker rank has no upstream socket");
            self.peer_disconnected = true;
            return Vec::new();
        };
        let downstream = self.transport.downstream.clone();
        // Multi-stream mid rank: frames from upstream and replies from
        // downstream are independent events — serve whichever is ready, so a
        // frame for the next group is not stuck behind this group's reply.
        // The last rank has nothing to relay but waits for its frame the same
        // way (a peek, without the transport's frame-start idle ceiling): a
        // pipeline that idles between requests for longer than that ceiling
        // (900 s by default) must not lose its links and rebuild itself.
        if self.stream_cap > 0 {
            let relay = downstream.clone().filter(|_| !self.is_last());
            {
                enum Ready {
                    Up,
                    Down,
                }
                let wait_started = Instant::now();
                let ready = match relay.as_ref() {
                    Some(down) => self.block_on(async {
                        tokio::select! {
                            r = async { upstream.lock().await.wait_readable().await } => r.map(|_| Ready::Up),
                            r = async { down.lock().await.wait_readable().await } => r.map(|_| Ready::Down),
                        }
                    }),
                    None => self
                        .block_on(async { upstream.lock().await.wait_readable().await })
                        .map(|_| Ready::Up),
                };
                if let Some(p) = self.stage_profile.as_mut() {
                    let runner = &self.runner;
                    p.waited(wait_started.elapsed(), self.rank, self.total, || {
                        runner.profile()
                    });
                }
                match ready {
                    Ok(Ready::Up) => {}
                    Ok(Ready::Down) => {
                        let relay_started = Instant::now();
                        let down = relay.as_ref().expect("Ready::Down only with a downstream");
                        let mid_late = &self.mid_late;
                        let mid_send = &self.mask_send;
                        let res = self.block_on(async {
                            match crate::dist::recv_kind_client_raw(down).await {
                                Ok(Some(FrameKind::StreamTokens)) => {
                                    let (bid, toks) = recv_stream_tokens_body_client(down)
                                        .await
                                        .map_err(|e| format!("recv_stream_tokens: {e}"))?;
                                    crate::dist::send_owed_late_ack(&upstream, mid_late)
                                        .await
                                        .map_err(|e| format!("relay late ack: {e}"))?;
                                    send_stream_tokens_upstream(&upstream, bid, &toks)
                                        .await
                                        .map_err(|e| format!("relay stream tokens: {e}"))
                                }
                                // A masked frame's reply goes up as it came:
                                // acknowledged only by the stages that masked.
                                Ok(Some(FrameKind::StreamTokensAck)) => {
                                    let (bid, status, toks) =
                                        crate::dist::recv_stream_tokens_ack_body_client(down)
                                            .await
                                            .map_err(|e| format!("recv_stream_tokens_ack: {e}"))?;
                                    // A row below failed (a mask miss included):
                                    // the next masked frame goes full.
                                    if status != MASK_ACK || toks.iter().any(|&(_, t)| t < 0) {
                                        mid_send.clear();
                                    }
                                    crate::dist::send_owed_late_ack(&upstream, mid_late)
                                        .await
                                        .map_err(|e| format!("relay late ack: {e}"))?;
                                    crate::dist::send_stream_tokens_ack_upstream(
                                        &upstream, bid, status, &toks,
                                    )
                                    .await
                                    .map_err(|e| format!("relay stream tokens ack: {e}"))
                                }
                                // The late reply to a probe or masked step
                                // this stage already answered upstream: the
                                // stage behind it does mask. Dropped here and
                                // passed on before the next stream reply.
                                Ok(Some(FrameKind::TokenAck)) => {
                                    let (stale_token, _, status) =
                                        crate::dist::recv_token_ack_body_client(down)
                                            .await
                                            .map_err(|e| format!("recv_token_ack: {e}"))?;
                                    crate::dist::note_stale_ack(
                                        Some(mid_late),
                                        status,
                                        &[stale_token],
                                    );
                                    Ok(())
                                }
                                Ok(Some(other)) => Err(format!(
                                    "expected StreamTokens from downstream, got {other:?}"
                                )),
                                Ok(None) => Err("downstream closed".into()),
                                Err(e) => Err(format!("recv_kind (downstream): {e}")),
                            }
                        });
                        if let Err(e) = res {
                            warn!("worker reply relay failed: {e}");
                            self.peer_disconnected = true;
                        }
                        if let Some(p) = self.stage_profile.as_mut() {
                            p.relays += 1;
                            p.relay += relay_started.elapsed();
                        }
                        self.flush_stage_profile();
                        return Vec::new();
                    }
                    // Upstream not accepted yet (the previous rank has not dialed
                    // in): fall through to the blocking receive, which retries
                    // with a backoff exactly as the one-task path does.
                    Err(cascadia_transport::TransportError::NotConnected) => {}
                    Err(e) => {
                        warn!("worker socket closed while idle: {e}");
                        self.peer_disconnected = true;
                        return Vec::new();
                    }
                }
            }
        }
        let kind = match self.block_on(recv_kind_server(&upstream)) {
            Ok(Some(k)) => {
                self.upstream_seen = true;
                k
            }
            Ok(None) => {
                self.peer_disconnected = true;
                return Vec::new();
            }
            Err(e) if worker_recv_failure_is_fatal(&e, self.upstream_seen) => {
                // Latch: the next step() drops both links and re-accepts
                // (TCP/UDS), or reports the link dead so the relay parks for a
                // re-attach (an injected link, #76).
                warn!("worker upstream link lost: {e}; re-linking");
                self.peer_disconnected = true;
                return Vec::new();
            }
            Err(e) => {
                warn!("worker recv_kind failed: {e}");
                std::thread::sleep(WORKER_BACKOFF);
                return Vec::new();
            }
        };
        let res = match kind {
            FrameKind::Reset => {
                self.runner.reset();
                self.last_rank_history.clear();
                self.last_rank_rng_seeded = false;
                match downstream.as_ref() {
                    Some(down) => self
                        .block_on(forward_reset(down))
                        .map_err(|e| format!("forward_reset: {e}")),
                    None => Ok(()),
                }
            }
            FrameKind::Forward => self.handle_forward(&upstream, downstream.as_ref(), true),
            FrameKind::ForwardNoSample => {
                self.handle_forward(&upstream, downstream.as_ref(), false)
            }
            FrameKind::ForwardBatchPrefill => {
                // Batched prompt prefill (Rust shell). Fatal on error, like the
                // other prefill frames: a KV hole would corrupt the whole run.
                let res = self.handle_forward_batch_prefill(&upstream, downstream.as_ref(), true);
                if res.is_err() {
                    self.peer_disconnected = true;
                }
                res
            }
            FrameKind::ForwardBatchPrefillNoSample => {
                // An intermediate window of a prompt longer than MAX_BATCH_COUNT:
                // advance KV over the rows, sample nothing. Same fatal-on-error.
                let res = self.handle_forward_batch_prefill(&upstream, downstream.as_ref(), false);
                if res.is_err() {
                    self.peer_disconnected = true;
                }
                res
            }
            FrameKind::RestorePrefix => match self.block_on(recv_key_body_server(&upstream)) {
                Ok(key) => {
                    // Rank 0 only sends this after restoring the key itself, so a
                    // miss here means this rank's slice cache has diverged from the
                    // driver's index — every rank is meant to hold the same keys.
                    // Continuing would leave this rank at position 0 while rank 0
                    // prefills from the reused length, which trips the batch
                    // position assert one frame later with a generic message.
                    // Latch instead, the same way a malformed frame does, so the
                    // stage drops its links at the point of divergence. Don't relay: the
                    // ranks below us must not restore either.
                    if self.runner.restore_prefix(key).is_none() {
                        self.peer_disconnected = true;
                        Err(format!(
                            "restore_prefix: key {key} absent from this rank's slice cache \
                             (kv-prefix cache diverged from rank 0)"
                        ))
                    } else {
                        match downstream.as_ref() {
                            Some(down) => self
                                .block_on(send_restore_prefix(down, key))
                                .map_err(|e| format!("relay restore_prefix: {e}")),
                            None => Ok(()),
                        }
                    }
                }
                Err(e) => {
                    self.peer_disconnected = true;
                    Err(format!("recv restore_prefix key: {e}"))
                }
            },
            FrameKind::CachePrefix => match self.block_on(recv_key_body_server(&upstream)) {
                Ok(key) => {
                    self.runner.cache_prefix(key);
                    match downstream.as_ref() {
                        Some(down) => self
                            .block_on(send_cache_prefix(down, key))
                            .map_err(|e| format!("relay cache_prefix: {e}")),
                        None => Ok(()),
                    }
                }
                Err(e) => {
                    self.peer_disconnected = true;
                    Err(format!("recv cache_prefix key: {e}"))
                }
            },
            FrameKind::StreamOpen => self.handle_stream_open(&upstream, downstream.as_ref()),
            FrameKind::StreamFeed => self.handle_stream_feed(&upstream, downstream.as_ref()),
            FrameKind::StreamDecode => self.handle_stream_decode(&upstream, downstream.as_ref()),
            FrameKind::StreamClose => self.handle_stream_close(&upstream, downstream.as_ref()),
            other => Err(format!(
                "worker received unsupported frame {other:?} (dsv4 has no spec-decode batching)"
            )),
        };
        if let Err(e) = res {
            warn!("worker frame failed: {e}");
            // A failed step: the next masked frame downstream goes full.
            self.mask_send.clear();
            if latch_failed_frame(&self.transport, &self.runtime_handle, Some(kind)) {
                // No reply goes up for the failed frame: latch, so the link
                // closes and rank 0 reads EOF now instead of waiting out its
                // reply deadline.
                self.peer_disconnected = true;
            } else if !self.peer_disconnected {
                // A latched link needs no cool-off: `step` reports it at once.
                std::thread::sleep(WORKER_BACKOFF);
            }
        }
        self.flush_stage_profile();
        Vec::new()
    }

    // ---- multi-stream pipeline: worker side ------------------------------

    /// Last rank, a masked sampling frame: sample `row` under its mask and
    /// answer `TokenAck` (an acknowledged `-1` when the row can't be served).
    fn answer_masked_row(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        logits: &[f32],
        cfg: &crate::sampling::SamplingConfig,
        cols: &MaskCols,
        row: usize,
    ) -> Result<(), String> {
        let (token, tag) = masked_tail_reply(
            logits,
            &mut self.last_rank_history,
            cfg,
            &mut self.last_rank_rng,
            cols,
            row,
            true,
        );
        self.block_on(crate::dist::send_token_ack_upstream(
            upstream, token, tag, MASK_ACK,
        ))
        .map_err(|e| format!("send_token_ack: {e}"))
    }

    /// A stream frame whose repeat marker this rank can't resolve. The last
    /// rank answers that row with the mask-miss token (the others in the
    /// frame are served as usual). A middle can't pass the row on without a
    /// mask, nor serve the rows next to it without running them, so the frame
    /// fails like a malformed one: the link closes and rank 0 fails the
    /// streams on it. Neither can happen while the two ends of the link stay
    /// in step.
    fn stream_mask_miss(&mut self, cols: Option<&MaskCols>) -> Result<(), String> {
        if self.is_last() || !cols.is_some_and(MaskCols::is_repeat) {
            return Ok(());
        }
        self.peer_disconnected = true;
        Err(cascadia_grammar::MASK_MISS_MESSAGE.to_string())
    }

    /// A stream frame that names a slot this rank cannot hold is a protocol
    /// violation (rank 0 and the workers must share `CASCADIA_STREAMS`).
    fn stream_slot_ok(&mut self, slot: u32) -> Result<usize, String> {
        let cap = self.runner.stream_capacity();
        if (slot as usize) < cap {
            return Ok(slot as usize);
        }
        self.peer_disconnected = true;
        Err(format!(
            "stream slot {slot} beyond this rank's capacity {cap} (set CASCADIA_STREAMS on every rank)"
        ))
    }

    /// `StreamOpen`: open the slot, prefill its prompt rows through my layers;
    /// the last rank samples the final row with a fresh per-slot sampler and
    /// replies, a mid relays the rows down and the reply up.
    fn handle_stream_open(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
    ) -> Result<(), String> {
        let recv_started = Instant::now();
        let (batch_id, slot, rows, sampling_cfg, step) = self
            .block_on(crate::dist::recv_stream_open_step_body_server(upstream))
            .map_err(|e| format!("recv_stream_open: {e}"))?;
        let window = StreamWindow {
            batch_id,
            slot,
            rows,
            flags: None,
            sampling_cfg,
        };
        self.stream_prefill_window(upstream, downstream, window, step, recv_started)
    }

    /// `StreamFeed`: one window of a long prompt (see [`FrameKind::StreamFeed`]).
    fn handle_stream_feed(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
    ) -> Result<(), String> {
        let recv_started = Instant::now();
        let (batch_id, slot, rows, flags, sampling_cfg, step) = self
            .block_on(crate::dist::recv_stream_feed_step_body_server(upstream))
            .map_err(|e| format!("recv_stream_feed: {e}"))?;
        let window = StreamWindow {
            batch_id,
            slot,
            rows,
            flags: Some(flags),
            sampling_cfg,
        };
        self.stream_prefill_window(upstream, downstream, window, step, recv_started)
    }

    /// Prompt rows of one slot through my layers. A `StreamOpen` is the whole
    /// prompt (open, prefill, sample); a `StreamFeed` window opens only when
    /// flagged, appends at the slot's position, and is sampled and answered
    /// only when it is the last one. Relayed downstream as the frame it came as.
    fn stream_prefill_window(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
        w: StreamWindow,
        step: crate::dist::StepTensor,
        recv_started: Instant,
    ) -> Result<(), String> {
        let received = Instant::now();
        let StreamWindow {
            batch_id,
            slot,
            rows,
            flags,
            sampling_cfg,
        } = w;
        let (open, last_window) = match flags {
            None => (true, true),
            Some(f) => (f & STREAM_FEED_OPEN != 0, f & STREAM_FEED_FINAL != 0),
        };
        let s = self.stream_slot_ok(slot)?;
        let hs = self.runner.hidden_size();
        // Structured output: a json prompt's sampled window carries mask
        // columns after the hidden.
        let (hidden_f32, _, cols) = match step.split(hs) {
            Ok(parts) => parts,
            Err(e) => {
                self.mask_recv.clear();
                self.peer_disconnected = true;
                return Err(format!("stream prefill: {e}"));
            }
        };
        // A repeat marker resolves here, before any layer runs (see
        // `stream_mask_miss`).
        let cols = cols.map(|c| self.mask_recv.resolve(c));
        self.stream_mask_miss(cols.as_ref())?;
        // The last rank: the window's only masked row is its sampled one, so a
        // miss is answered at once, with the slot left as it was and no layer
        // run (rank 0 fails this stream and closes the slot).
        if self.is_last() && cols.as_ref().is_some_and(MaskCols::is_repeat) {
            let row = [(slot, i64::from(cascadia_grammar::MASK_MISS_TOKEN))];
            warn!(
                slot,
                "a repeat token mask arrived with no mask to repeat; answering a mask miss"
            );
            return self
                .block_on(crate::dist::send_stream_tokens_ack_upstream(
                    upstream, batch_id, MASK_ACK, &row,
                ))
                .map_err(|e| format!("send_stream_tokens_ack (mask miss): {e}"));
        }
        let have = if open {
            Some(0)
        } else {
            self.runner.stream_pos(s)
        };
        let Some(have) = have else {
            // A later window of a prompt whose first window never opened the
            // slot here: this rank's KV would start mid-prompt.
            self.peer_disconnected = true;
            return Err(format!("stream feed: slot {s} is not open on this rank"));
        };
        if hidden_f32.len() != rows as usize * hs || have + rows as usize > self.runner.max_seq() {
            self.peer_disconnected = true;
            return Err(format!(
                "stream prefill: {} floats for {rows} rows of width {hs} at position {have} (budget {})",
                hidden_f32.len(),
                self.runner.max_seq()
            ));
        }
        if open && !self.runner.open_stream_at(s) {
            self.peer_disconnected = true;
            return Err(format!("stream open: slot {s} refused by the runner"));
        }
        let hidden = self.runner.prefill_stream(s, hidden_f32, rows as usize);
        let computed = Instant::now();
        if let Some(p) = self.stage_profile.as_mut() {
            p.opens += 1;
            p.open_rows += rows as u64;
            p.recv += received - recv_started;
            p.prefill += computed - received;
        }
        if self.is_last() {
            if !last_window {
                return Ok(());
            }
            let logits = self
                .runner
                .head_logits(&hidden[(rows as usize - 1) * hs..rows as usize * hs]);
            let rng = crate::sampling::init_rng(sampling_cfg.seed);
            let mut sampler = StreamSampler {
                cfg: sampling_cfg,
                history: Vec::new(),
                rng,
            };
            let token = match cols.as_ref() {
                Some(c) => sample_wire_masked(
                    &logits,
                    &sampler.history,
                    &sampler.cfg,
                    &mut sampler.rng,
                    c,
                    rows as usize - 1,
                ),
                None => Some(crate::sampling::sample_unmasked(
                    &logits,
                    &sampler.history,
                    &sampler.cfg,
                    &mut sampler.rng,
                )),
            };
            if let Some(t) = token {
                sampler.history.push(t);
            }
            self.stream_samplers.insert(s, sampler);
            let send_started = Instant::now();
            let row = [(slot, token.unwrap_or(-1))];
            let sent = match cols {
                Some(_) => self
                    .block_on(crate::dist::send_stream_tokens_ack_upstream(
                        upstream, batch_id, MASK_ACK, &row,
                    ))
                    .map_err(|e| format!("send_stream_tokens_ack: {e}")),
                None => self
                    .block_on(send_stream_tokens_upstream(upstream, batch_id, &row))
                    .map_err(|e| format!("send_stream_tokens: {e}")),
            };
            if let Some(p) = self.stage_profile.as_mut() {
                p.head += send_started - computed;
                p.send += send_started.elapsed();
            }
            sent
        } else {
            let down = downstream.ok_or("mid rank missing downstream")?;
            // Send on; the reply comes back through the readiness loop in
            // `step_worker` and is relayed upstream there.
            let sent = match flags {
                None => self
                    .block_on(crate::dist::send_stream_open_step(
                        down,
                        batch_id,
                        slot,
                        &sampling_cfg,
                        &hidden,
                        rows,
                        hs as u32,
                        cols.as_ref(),
                        Some(&self.mask_send),
                    ))
                    .map_err(|e| format!("send_stream_open: {e}")),
                Some(f) => self
                    .block_on(crate::dist::send_stream_feed_step(
                        down,
                        batch_id,
                        slot,
                        f,
                        &sampling_cfg,
                        &hidden,
                        rows,
                        hs as u32,
                        cols.as_ref(),
                        Some(&self.mask_send),
                    ))
                    .map_err(|e| format!("send_stream_feed: {e}")),
            };
            if let Some(p) = self.stage_profile.as_mut() {
                p.send += computed.elapsed();
            }
            sent
        }
    }

    /// `StreamDecode`: one token per listed stream through my layers as one
    /// batch; the last rank samples each row with its slot's sampler.
    fn handle_stream_decode(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
    ) -> Result<(), String> {
        let recv_started = Instant::now();
        let (batch_id, rows, step) = self
            .block_on(crate::dist::recv_stream_decode_step_body_server(upstream))
            .map_err(|e| format!("recv_stream_decode: {e}"))?;
        let received = Instant::now();
        let hs = self.runner.hidden_size();
        // Structured output: json rows carry mask columns after the hidden.
        let (hidden_f32, _, cols) = match step.split(hs) {
            Ok(parts) => parts,
            Err(e) => {
                self.mask_recv.clear();
                self.peer_disconnected = true;
                return Err(format!("stream decode: {e}"));
            }
        };
        // A repeat marker resolves here, before any layer runs (see
        // `stream_mask_miss`).
        // The last rank still runs this frame's layers on a miss: the other
        // rows share the batch. Only the missed row goes unsampled (-2).
        let cols = cols.map(|c| self.mask_recv.resolve(c));
        self.stream_mask_miss(cols.as_ref())?;
        if hidden_f32.len() != rows.len() * hs {
            self.peer_disconnected = true;
            return Err(format!(
                "stream decode: {} floats for {} rows of width {hs}",
                hidden_f32.len(),
                rows.len()
            ));
        }
        let mut slots = Vec::with_capacity(rows.len());
        for &(slot, pos) in &rows {
            let s = self.stream_slot_ok(slot)?;
            // A free slot (`None`) or a slot listed twice would panic the
            // runner's batched decode.
            let have = self.runner.stream_pos(s);
            if have != Some(pos as usize)
                || pos as usize >= self.runner.max_seq()
                || slots.contains(&s)
            {
                self.peer_disconnected = true;
                return Err(format!(
                    "stream decode: slot {s} at position {have:?}, frame says {pos} \
                     (budget {}, each slot listed once)",
                    self.runner.max_seq()
                ));
            }
            slots.push(s);
        }
        let hidden = self.runner.decode_streams(hidden_f32, &slots);
        let computed = Instant::now();
        if let Some(p) = self.stage_profile.as_mut() {
            p.recv += received - recv_started;
            p.decoded(slots.len(), computed - received);
        }
        if self.is_last() {
            let logits = self.runner.head_logits_rows(&hidden, slots.len());
            let vocab = logits.len() / slots.len();
            let mut toks = Vec::with_capacity(slots.len());
            for (i, &s) in slots.iter().enumerate() {
                let sampler = self.stream_samplers.get_mut(&s).ok_or_else(|| {
                    format!("stream decode: slot {s} has no sampler (no StreamOpen seen)")
                })?;
                let l = &logits[i * vocab..(i + 1) * vocab];
                let token = match cols.as_ref().filter(|c| c.tag(i) != 0) {
                    // A marker with no mask to repeat: the mask-miss token
                    // for this row only.
                    Some(c) if c.is_repeat() => None,
                    Some(c) => sample_wire_masked(
                        l,
                        &sampler.history,
                        &sampler.cfg,
                        &mut sampler.rng,
                        c,
                        i,
                    ),
                    None => Some(crate::sampling::sample_unmasked(
                        l,
                        &sampler.history,
                        &sampler.cfg,
                        &mut sampler.rng,
                    )),
                };
                if let Some(t) = token {
                    sampler.history.push(t);
                }
                let miss = cols.as_ref().filter(|c| c.tag(i) != 0);
                toks.push((s as u32, token.unwrap_or(miss_or_nack(miss))));
            }
            let send_started = Instant::now();
            let sent = match cols {
                Some(_) => self
                    .block_on(crate::dist::send_stream_tokens_ack_upstream(
                        upstream, batch_id, MASK_ACK, &toks,
                    ))
                    .map_err(|e| format!("send_stream_tokens_ack: {e}")),
                None => self
                    .block_on(send_stream_tokens_upstream(upstream, batch_id, &toks))
                    .map_err(|e| format!("send_stream_tokens: {e}")),
            };
            if let Some(p) = self.stage_profile.as_mut() {
                p.head += send_started - computed;
                p.send += send_started.elapsed();
            }
            sent
        } else {
            let down = downstream.ok_or("mid rank missing downstream")?;
            let sent = self
                .block_on(crate::dist::send_stream_decode_step(
                    down,
                    batch_id,
                    &rows,
                    &hidden,
                    hs as u32,
                    cols.as_ref(),
                    Some(&self.mask_send),
                ))
                .map_err(|e| format!("send_stream_decode: {e}"));
            if let Some(p) = self.stage_profile.as_mut() {
                p.send += computed.elapsed();
            }
            sent
        }
    }

    /// `StreamClose` (one-way): free the slot here and downstream.
    fn handle_stream_close(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
    ) -> Result<(), String> {
        let slot = self
            .block_on(recv_stream_close_body_server(upstream))
            .map_err(|e| format!("recv_stream_close: {e}"))?;
        if (slot as usize) < self.runner.stream_capacity() {
            self.runner.close_stream(slot as usize);
            self.stream_samplers.remove(&(slot as usize));
        }
        match downstream {
            Some(down) => self
                .block_on(send_stream_close(down, slot))
                .map_err(|e| format!("relay stream close: {e}")),
            None => Ok(()),
        }
    }

    /// `sample = false` (ForwardNoSample, prefill-intermediate): still run
    /// my layers (KV/compressor state must advance), but the last rank
    /// skips head+sample+history and returns a dummy Token(-1) — rank 0
    /// discards it. Keeps phantom prefill samples out of the penalty
    /// history and skips the vocab-width head GEMV per prompt token.
    fn handle_forward(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
        sample: bool,
    ) -> Result<(), String> {
        let (past_seq_len, sampling_cfg, push_history, step) = self
            .block_on(crate::dist::recv_forward_step_body_server(upstream))
            .map_err(|e| format!("recv_forward_body: {e}"))?;
        let pos = past_seq_len as usize;
        // Structured output: a masked step carries mask columns after the
        // hidden (sampling frames only).
        let (hidden_f32, _shape, cols) = match step.split(self.runner.hidden_size()) {
            Ok(parts) => parts,
            Err(e) => {
                self.mask_recv.clear();
                self.peer_disconnected = true;
                return Err(format!("forward frame: {e}"));
            }
        };
        if cols.is_some() && !sample {
            self.mask_recv.clear();
            self.peer_disconnected = true;
            return Err("a ForwardNoSample frame carries a mask; only sampling frames may".into());
        }
        // A repeat marker resolves here, before any layer runs; one with no
        // mask to repeat is answered at once. The probe passes untouched.
        let cols = cols.map(|c| self.mask_recv.resolve(c));
        if let Some(c) = cols.as_ref().filter(|c| c.is_repeat()) {
            return self
                .block_on(crate::dist::send_mask_miss_upstream(upstream, c.tag(0)))
                .map_err(|e| format!("send_token_ack (mask miss): {e}"));
        }
        // The mask-support probe: acknowledged without running any layer or
        // touching any state; a middle passes it on unchanged.
        if let Some(c) = cols.as_ref().filter(|c| crate::dist::is_mask_probe(c)) {
            let down = if self.is_last() {
                None
            } else {
                Some(downstream.ok_or("mid rank missing downstream")?)
            };
            let budget =
                crate::dist::mid_mask_budget(self.mask_probe_timeout, self.rank, self.total);
            return self.block_on(crate::dist::answer_mask_probe(
                upstream,
                down.map(|d| &**d),
                c,
                past_seq_len,
                &sampling_cfg,
                &hidden_f32,
                push_history,
                budget,
                &self.mid_late,
            ));
        }
        // A malformed or over-range frame is a protocol violation we cannot
        // serve: forwarding a wrong-width hidden, or one at a position the
        // caches can't hold, would panic (OOB) mid-pipeline. Latch the peer as
        // disconnected and return Err: the next step() drops both links and
        // re-links (see `relink_worker`), and rank 0 unblocks on the closed
        // socket. Do NOT reply a token here: an ack of
        // -1 would OOB-panic rank 0's embed, and staying silent would hang it.
        let expect_w = self.runner.hidden_size();
        if hidden_f32.len() != expect_w {
            self.peer_disconnected = true;
            return Err(format!(
                "forward frame hidden width {} != expected {expect_w}",
                hidden_f32.len()
            ));
        }
        if pos >= self.runner.max_seq() {
            self.peer_disconnected = true;
            return Err(format!(
                "forward position {pos} exceeds context budget {}",
                self.runner.max_seq()
            ));
        }
        let hidden = self.runner.forward_layers(hidden_f32, pos, None);
        if self.is_last() {
            if !sample {
                return self
                    .block_on(send_token_upstream(upstream, -1))
                    .map_err(|e| format!("send_token (nosample ack): {e}"));
            }
            let logits = self.runner.head_logits(&hidden);
            if !self.last_rank_rng_seeded {
                self.last_rank_rng = crate::sampling::init_rng(sampling_cfg.seed);
                self.last_rank_rng_seeded = true;
            }
            if let Some(cols) = cols.as_ref() {
                return self.answer_masked_row(upstream, &logits, &sampling_cfg, cols, 0);
            }
            let token = crate::sampling::sample_unmasked(
                &logits,
                &self.last_rank_history,
                &sampling_cfg,
                &mut self.last_rank_rng,
            );
            self.last_rank_history.push(token);
            self.block_on(send_token_upstream(upstream, token))
                .map_err(|e| format!("send_token: {e}"))?;
            Ok(())
        } else {
            let down = downstream.ok_or("mid rank missing downstream")?;
            let h = self.runner.hidden_size() as u32;
            if let Some(cols) = cols {
                // Relay the mask; pass the reply up only as acknowledged by
                // the stages below.
                return self.block_on(async {
                    crate::dist::send_forward_step(
                        down,
                        FrameKind::Forward,
                        past_seq_len,
                        &sampling_cfg,
                        &hidden,
                        [1, 1, h],
                        push_history,
                        Some(&cols),
                        Some(&self.mask_send),
                    )
                    .await
                    .map_err(|e| format!("send_forward: {e}"))?;
                    crate::dist::relay_masked_token_reply(
                        upstream,
                        down,
                        crate::dist::mid_mask_budget(Self::reply_deadline(), self.rank, self.total),
                        cols.tag(0),
                        &self.mid_late,
                        Some(&self.mask_send),
                    )
                    .await
                });
            }
            // Same design rule as rank 0's head: the Token reply is owed to a frame
            // we just forwarded, so bound the wait on the strict deadline. If our
            // own downstream is dead, the error makes step_worker drop both links
            // (`latch_failed_frame`), so the ranks above read EOF instead of
            // waiting on our reply.
            let reply_deadline = Self::reply_deadline();
            self.block_on(async {
                if sample {
                    send_forward(
                        down,
                        past_seq_len,
                        &sampling_cfg,
                        &hidden,
                        [1, 1, h],
                        push_history,
                    )
                    .await
                    .map_err(|e| format!("send_forward: {e}"))?;
                } else {
                    send_forward_nosample(down, past_seq_len, &sampling_cfg, &hidden, [1, 1, h])
                        .await
                        .map_err(|e| format!("send_forward_nosample: {e}"))?;
                }
                let t =
                    crate::dist::recv_token_reply_with(down, reply_deadline, Some(&self.mid_late))
                        .await?;
                crate::dist::send_owed_late_ack(upstream, &self.mid_late)
                    .await
                    .map_err(|e| format!("relay late ack: {e}"))?;
                send_token_upstream(upstream, t)
                    .await
                    .map_err(|e| format!("relay token: {e}"))
            })
        }
    }

    /// Worker-side ForwardBatchPrefill handler: run ALL `rows` prompt positions
    /// through my layers as one batch (batch-union MoE dedups their experts),
    /// then — on the last rank — head+sample ONLY the final row (the first
    /// generated token; earlier prompt rows are neither sampled nor recorded,
    /// matching ForwardNoSample) and reply with a single Token. Mid ranks relay
    /// the batch downstream and pass the single Token back upstream. Only the
    /// Rust shell (which needs no per-position token id) drives this path.
    fn handle_forward_batch_prefill(
        &mut self,
        upstream: &Arc<TokioMutex<ActivationServer>>,
        downstream: Option<&Arc<TokioMutex<ActivationClient>>>,
        sample: bool,
    ) -> Result<(), String> {
        let (base, batch_count, sampling_cfg, step) = self
            .block_on(crate::dist::recv_forward_batch_step_body_server(upstream))
            .map_err(|e| format!("recv_forward_batch(prefill): {e}"))?;
        let hidden = self.runner.hidden_size();
        // Structured output: a masked final window carries mask columns after
        // the hidden; only its last row is masked.
        let (hidden_f32, in_shape, cols) = match step.split(hidden) {
            Ok(parts) => parts,
            Err(e) => {
                self.peer_disconnected = true;
                return Err(format!("forward_batch_prefill: {e}"));
            }
        };
        if cols.is_some() && !sample {
            self.peer_disconnected = true;
            return Err(
                "a ForwardBatchPrefillNoSample frame carries a mask; only sampling frames may"
                    .into(),
            );
        }
        let rows = batch_count as usize;
        let base = base as usize;
        if in_shape[0] != 1 || in_shape[1] != batch_count || in_shape[2] as usize != hidden {
            self.peer_disconnected = true;
            return Err(format!(
                "forward_batch_prefill shape {in_shape:?} (expected [1, {batch_count}, {hidden}])"
            ));
        }
        if hidden_f32.len() != rows * hidden {
            self.peer_disconnected = true;
            return Err(format!(
                "forward_batch_prefill hidden len {} != {rows}*{hidden}",
                hidden_f32.len()
            ));
        }
        if base + rows > self.runner.max_seq() {
            self.peer_disconnected = true;
            return Err(format!(
                "forward_batch_prefill positions {base}..{} exceed context budget {}",
                base + rows,
                self.runner.max_seq()
            ));
        }
        let h = self.runner.forward_layers_batch(hidden_f32, base, rows);
        if self.is_last() {
            if !sample {
                // Intermediate window: KV is advanced above; sample nothing and
                // record nothing (recording mid-prompt rows would poison the
                // rep-penalty history). Reply with a dummy Token(-1) ack so the
                // driver can pipeline the next window.
                return self
                    .block_on(send_token_upstream(upstream, -1))
                    .map_err(|e| format!("send_token (batch prefill nosample): {e}"));
            }
            let last = (rows - 1) * hidden;
            let logits = self.runner.head_logits(&h[last..last + hidden]);
            if !self.last_rank_rng_seeded {
                self.last_rank_rng = crate::sampling::init_rng(sampling_cfg.seed);
                self.last_rank_rng_seeded = true;
            }
            if let Some(cols) = cols.as_ref() {
                return self.answer_masked_row(upstream, &logits, &sampling_cfg, cols, rows - 1);
            }
            let token = crate::sampling::sample_unmasked(
                &logits,
                &self.last_rank_history,
                &sampling_cfg,
                &mut self.last_rank_rng,
            );
            self.last_rank_history.push(token);
            self.block_on(send_token_upstream(upstream, token))
                .map_err(|e| format!("send_token (batch prefill): {e}"))
        } else {
            let down = downstream.ok_or("mid rank missing downstream")?;
            if let Some(cols) = cols {
                // Relay the mask; pass the reply up only as acknowledged by
                // the stages below.
                return self.block_on(async {
                    crate::dist::send_forward_batch_step(
                        FrameKind::ForwardBatchPrefill,
                        down,
                        base as u32,
                        batch_count,
                        &sampling_cfg,
                        &h,
                        [1, batch_count, hidden as u32],
                        Some(&cols),
                    )
                    .await
                    .map_err(|e| format!("send_forward_batch_prefill: {e}"))?;
                    crate::dist::relay_masked_token_reply(
                        upstream,
                        down,
                        crate::dist::mid_mask_budget(
                            Self::reply_deadline_prefill(),
                            self.rank,
                            self.total,
                        ),
                        cols.tag(rows - 1),
                        &self.mid_late,
                        // Batched frames never record a mask; a failed one
                        // still clears this link's.
                        Some(&self.mask_send),
                    )
                    .await
                });
            }
            self.block_on(async {
                // Relay with the matching kind so the last rank knows whether to
                // sample this window.
                if sample {
                    send_forward_batch_prefill(
                        down,
                        base as u32,
                        batch_count,
                        &sampling_cfg,
                        &h,
                        [1, batch_count, hidden as u32],
                    )
                    .await
                    .map_err(|e| format!("send_forward_batch_prefill: {e}"))?;
                } else {
                    send_forward_batch_prefill_nosample(
                        down,
                        base as u32,
                        batch_count,
                        &sampling_cfg,
                        &h,
                        [1, batch_count, hidden as u32],
                    )
                    .await
                    .map_err(|e| format!("send_forward_batch_prefill_nosample: {e}"))?;
                }
                // This window's Token reply is owed only after every downstream
                // stage finishes the WHOLE window, not one token — the per-token
                // `reply_deadline` above would read a merely-busy peer as dead.
                // An unbounded recv here (the prior bug) falls through to the
                // 900s frame-idle ceiling, which is connection-fatal and drops
                // `ActivationClient::sock` for good (only `Builder::connect`
                // redials it) — killing this link, and every rank upstream of
                // it, for the rest of the process.
                let t = crate::dist::recv_token_reply_with(
                    down,
                    Self::reply_deadline_prefill(),
                    Some(&self.mid_late),
                )
                .await?;
                crate::dist::send_owed_late_ack(upstream, &self.mid_late)
                    .await
                    .map_err(|e| format!("relay late ack: {e}"))?;
                send_token_upstream(upstream, t)
                    .await
                    .map_err(|e| format!("relay token: {e}"))
            })
        }
    }

    /// Rank-0 batched prefill: embed the whole prompt, run my layer slice as one
    /// batch, ship it downstream as a single ForwardBatchPrefill, and get back
    /// the first generated token. Advances `self.runner` KV by `rows`. Used only
    /// when the runner supports batched prefill (no per-position token id needed).
    fn forward_prompt_batch_first(
        &mut self,
        prompt: &[u32],
        base: usize,
        cfg: &crate::sampling::SamplingConfig,
        downstream: &Arc<TokioMutex<ActivationClient>>,
        sample: bool,
        grammar: Option<&mut GrammarMask>,
    ) -> Result<i64, String> {
        let hidden = self.runner.hidden_size();
        let rows = prompt.len();
        // Structured output: the final row's mask (only the final window of
        // a json task's prompt samples).
        let masked = match grammar {
            Some(gm) => Some(stage_mask_cols(
                &mut self.stage_masks,
                &self.grammar,
                gm,
                rows,
            )?),
            None => None,
        };
        let mut batch = vec![0.0f32; rows * hidden];
        for (r, &t) in prompt.iter().enumerate() {
            batch[r * hidden..(r + 1) * hidden].copy_from_slice(&self.runner.embed_token(t));
        }
        // `base` is the KV position this window starts at (0 = full prefill; > 0
        // for a restored prefix or a later window of a >MAX_BATCH_COUNT prompt).
        // Each rank appends rows at [base, ..). `sample=false` windows advance KV
        // without sampling and reply with a dummy Token(-1).
        let h = self
            .runner
            .forward_layers_batch_with_tokens(batch, base, rows, Some(prompt));
        let cfg = cfg.clone();
        if let Some((cols, tag)) = masked {
            let stage_masks = &self.stage_masks;
            let evidence = self.mask_evidence;
            return self.block_on(async {
                crate::dist::send_forward_batch_step(
                    FrameKind::ForwardBatchPrefill,
                    downstream,
                    base as u32,
                    rows as u32,
                    &cfg,
                    &h,
                    [1, rows as u32, hidden as u32],
                    Some(&cols),
                )
                .await
                .map_err(|e| format!("send_forward_batch_prefill: {e}"))?;
                let reply = crate::dist::recv_token_reply_masked(
                    downstream,
                    Self::reply_deadline_prefill(),
                    tag,
                    &stage_masks.latch,
                )
                .await;
                stage_masks.outcome(reply, evidence)
            });
        }
        self.block_on(async {
            if sample {
                send_forward_batch_prefill(
                    downstream,
                    base as u32,
                    rows as u32,
                    &cfg,
                    &h,
                    [1, rows as u32, hidden as u32],
                )
                .await
                .map_err(|e| format!("send_forward_batch_prefill: {e}"))?;
            } else {
                send_forward_batch_prefill_nosample(
                    downstream,
                    base as u32,
                    rows as u32,
                    &cfg,
                    &h,
                    [1, rows as u32, hidden as u32],
                )
                .await
                .map_err(|e| format!("send_forward_batch_prefill_nosample: {e}"))?;
            }
            // Same rule as the mid-rank relay: this window's Token reply is
            // owed only after every downstream stage finishes the whole
            // window, so it needs the widened prefill deadline, not the
            // per-token one — and never the raw, unbounded recv (see the
            // comment on the mid-rank relay above `handle_forward_batch_prefill`
            // for why that's connection-fatal, not just slow).
            crate::dist::recv_token_reply_with(
                downstream,
                Self::reply_deadline_prefill(),
                Some(&self.stage_masks.latch),
            )
            .await
        })
    }
}

impl<R: StagedRunner> Engine for PipelineEngine<R> {
    fn warmup(&mut self) {
        if self.total == 1 {
            if let Some(tok) = self.tokenizer.as_ref() {
                let ids: Vec<u32> = tok
                    .encode("Hello", false)
                    .map(|e| e.get_ids().to_vec())
                    .unwrap_or_else(|_| vec![1]);
                // The forward can panic if an expert-parallel worker is not yet
                // ready or has died (the dispatch path panics on any transport
                // error). Warmup is best-effort priming and is called uncaught
                // from the runner, so catch it here — reset the sequence state
                // the half-finished forward left behind and stay up, so the
                // failure surfaces cleanly on the first real task
                // (step_single_stage) instead of crashing the driver process.
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.runner.generate_argmax(&ids, 1)
                }));
                match outcome {
                    Ok(_) => {
                        info!(arch = self.runner.arch_name(), "warmup: generated 1 token")
                    }
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                            .unwrap_or_else(|| "warmup forward panicked".to_string());
                        warn!(
                            arch = self.runner.arch_name(),
                            error = %msg,
                            "warmup forward failed (expert worker not ready or dropped?); \
                             continuing — the error will surface on the first task"
                        );
                        self.runner.reset();
                    }
                }
            }
        }
    }

    fn submit(&mut self, mut task: GenerationTask) -> EngineResult<()> {
        if self.rank != 0 {
            return Err(EngineError::InvalidConfig(
                "only rank 0 accepts tasks; worker ranks drive themselves from upstream frames"
                    .into(),
            ));
        }
        if self.pending.len() >= OV_MAX_PENDING {
            return Err(EngineError::QueueFull {
                queued: self.pending.len(),
                cap: OV_MAX_PENDING,
            });
        }
        // Refuse here, synchronously with the request, rather than let prefill
        // drop the prompt's tail and answer from its head with a normal finish.
        // Counted the way admission encodes it (special tokens included).
        if let Some(tok) = self.tokenizer.as_ref() {
            let n = tok
                .encode(task.prompt.as_str(), true)
                .map_err(|e| EngineError::Backend(format!("tokenizer encode: {e}")))?
                .get_ids()
                .len();
            let max_seq = self.runner.max_seq();
            if n > max_seq {
                warn!(task = %task.task_id, prompt_tokens = n, context_budget = max_seq,
                      "refusing over-budget prompt");
                return Err(EngineError::PromptTooLong(format!(
                    "prompt is {n} tokens but this model's context budget is {max_seq}"
                )));
            }
        }
        if let Some(compiled) = self.grammar.admit(&mut task)? {
            self.grammars.insert(task.task_id.clone(), compiled);
        }
        self.pending.push_back(task);
        self.note_link_busy();
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        // Drop it from the queue if it hasn't started. If it's the in-flight
        // streamed task (rank 0, pipeline mode), drop `active` too so decoding
        // stops at the current token boundary instead of grinding out the rest
        // of a completion no one will read — an SSE client that disconnects
        // mid-stream triggers this via `ChunkStream::drop`. The next task's
        // `begin_generation` issues a fresh reset + send_reset, so abandoning
        // mid-sequence leaves no stale KV state to clean up here.
        self.pending.retain(|t| &t.task_id != task_id);
        self.grammars.remove(task_id);
        if self.active.as_ref().is_some_and(|a| &a.id == task_id) {
            self.active = None;
        }
        if let Some(i) = self.streams.iter().position(|s| &s.id == task_id) {
            if self.total > 1 {
                // A pipeline stream may have a frame in flight whose reply names
                // its slot: keep the bookkeeping until that lands, then retire
                // it silently at its group's next turn.
                self.streams[i].cancelled = true;
            } else {
                let st = self.streams.swap_remove(i);
                self.runner.close_stream(st.slot);
            }
        }
        self.note_link_busy();
    }

    /// Issue #76: replace one or more links after a link failure and return to a
    /// clean between-requests state. A `None` pipeline link (or `None` / absent
    /// `ep_workers` entry) keeps that link. Validates the combined pipeline +
    /// EP-worker shape itself — an EP driver (`total == 1`) carries its worker
    /// links here, not on `StageTransport` — then swaps each supplied side in
    /// place via the shared helpers. EP dispatch is stateless per frame (one
    /// ExpertDispatch in, one result out; no KV) and the driver keeps no EP
    /// latch — a dead worker's link is closed on timeout (`EpClient::round_trip`)
    /// and the request fails — so there is nothing to reset for EP beyond the
    /// pipeline-engine reset below.
    fn reattach_streams(&mut self, mut links: cascadia_engine::StreamLinks) -> EngineResult<()> {
        // Multi-stream decode never runs over injected streams (see
        // `enable_streams`), and its open streams and in-flight frames are
        // not part of the clean state restored below.
        if self.stream_cap > 0 {
            return Err(EngineError::PeerRejected(
                "reattach_streams: not supported with multi-stream decode (CASCADIA_STREAMS)"
                    .into(),
            ));
        }
        // Combined shape: pipeline links this stage has + one slot per EP worker
        // the driver holds (empty on a non-driver). Validation first, so a
        // rejection (PeerRejected) leaves the engine untouched.
        let mut stage = cascadia_engine::LinkShape::pipeline(
            self.transport.upstream.is_some(),
            self.transport.downstream.is_some(),
        );
        stage.ep_workers = self.ep_links.len();
        cascadia_engine::check_reattach_streams(stage, &links)?;
        self.transport
            .check_closed_links_replaced(&self.runtime_handle, &links)?;
        // A kept EP worker link must be live too (an empty `ep_workers` keeps
        // them all).
        let kept_ep: Vec<(usize, Arc<TokioMutex<ActivationClient>>)> = self
            .ep_links
            .iter()
            .enumerate()
            .filter(|(i, _)| links.ep_workers.get(*i).is_none_or(|s| s.is_none()))
            .map(|(i, l)| (i, Arc::clone(l)))
            .collect();
        if let Some(i) = cascadia_runner::run_async(&self.runtime_handle, async move {
            for (i, l) in kept_ep {
                if !l.lock().await.is_connected() {
                    return Some(i);
                }
            }
            None
        }) {
            return Err(cascadia_engine::kept_link_dead(&format!("ep_workers[{i}]")));
        }
        // Resolve every swap target before swapping anything, so even a
        // (validation-excluded) missing handle fails with nothing swapped.
        let up = match links.upstream.take() {
            Some(s) => Some((reattach_target(&self.transport.upstream, "upstream")?, s)),
            None => None,
        };
        let down = match links.downstream.take() {
            Some(s) => Some((
                reattach_target(&self.transport.downstream, "downstream")?,
                s,
            )),
            None => None,
        };
        // `check_reattach_streams` guarantees `ep_workers` is empty (keep all)
        // or exactly `self.ep_links.len()` long; a `None` entry keeps that
        // worker's stream.
        let ep = self.ep_links.iter().zip(links.ep_workers);
        let (up_replaced, down_replaced) = (up.is_some(), down.is_some());
        // Swap in place through the shared transport helpers.
        cascadia_runner::run_async(&self.runtime_handle, async move {
            if let Some((srv, s)) = up {
                cascadia_transport::attach_server(srv, s).await;
            }
            if let Some((cli, s)) = down {
                cascadia_transport::attach_client(cli, s).await;
            }
            for (slot, stream) in ep {
                if let Some(stream) = stream {
                    cascadia_transport::attach_client(slot, stream).await;
                }
            }
        });
        forget_replaced_mask_links!(self, up_replaced, down_replaced);
        // Clean between-requests state — unconditionally, never via cancel().
        self.peer_disconnected = false;
        // The attached upstream arrived connected (see `new`); see
        // `SparseMoEEngine::reattach_streams`.
        self.upstream_injected = self.transport.injected_sides().0;
        self.upstream_seen = true;
        self.active = None;
        // The rank-0 head holds the KV-prefix index; clearing it stops a
        // restarted worker's next prefix hit from latching "kv-prefix cache
        // diverged" forever. Worker ranks keep an empty index (no-op there).
        self.prefix_index.clear();
        self.runner.reset();
        Ok(())
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if self.total <= 1 {
            if self.stream_cap > 0 {
                return Ok(self.step_streams());
            }
            return Ok(self.step_single_stage());
        }
        // step_first handles its own errors terminally (final-marker/error
        // chunk on the driver), so rank 0 never surfaces an Err here.
        if self.rank == 0 {
            if self.stream_cap > 0 {
                let mut produced = Vec::new();
                // Work is present for the whole step, whatever the last count said.
                self.link_busy
                    .fetch_max(1, std::sync::atomic::Ordering::SeqCst);
                let epoch = self.link_epoch.load(std::sync::atomic::Ordering::SeqCst);
                if self.peer_disconnected && epoch != self.seen_link_epoch {
                    // The link keeper re-dialed after this failure was latched.
                    self.peer_disconnected = false;
                    self.disconnect_reported = false;
                    self.redial_next = None;
                }
                if epoch != self.seen_link_epoch {
                    self.forget_old_connection();
                }
                self.seen_link_epoch = epoch;
                let idle =
                    self.streams.is_empty() && self.stream_inflight.iter().all(|q| q.is_empty());
                if !self.peer_disconnected
                    && idle
                    && !self.pending.is_empty()
                    && self.downstream_idle_dead()
                {
                    warn!(
                        rank = self.rank,
                        "downstream link found dead while idle; re-dialing"
                    );
                    self.peer_disconnected = true;
                    self.redial_next = None;
                }
                if self.peer_disconnected {
                    // The driver re-dials in place (its neighbour's listener
                    // accepts a fresh connection once the neighbour is back);
                    // the one-shot Err below is for drivers that are stepped
                    // by a relay loop.
                    self.redial_downstream(&mut produced);
                }
                produced.extend(self.step_streams());
                self.note_link_busy();
                if produced.is_empty()
                    && worker_should_report_disconnect(
                        self.peer_disconnected,
                        self.disconnect_reported,
                    )
                {
                    // The error chunks went out on the step that failed; now
                    // hand the relay loop the connection-fatal error so the
                    // stage is rebuilt (re-dials the downstream rank).
                    self.disconnect_reported = true;
                    return Err(EngineError::NotConnected);
                }
                return Ok(produced);
            }
            return Ok(self.step_first());
        }
        // Worker rank over TCP/UDS: a latched disconnect (a dropped upstream, or
        // a protocol violation escalated to one in handle_forward) re-links in
        // place (see `relink_worker`), so it is never surfaced as a
        // connection-fatal Err.
        if !self.upstream_injected {
            return Ok(self.step_worker());
        }
        // Over an injected upstream (#76): `worker_step` reports a latched link on
        // every step, so the relay parks for a re-attach.
        let was_latched = self.peer_disconnected;
        let produced = if was_latched {
            Vec::new()
        } else {
            self.step_worker()
        };
        close_injected_links_on_latch(
            was_latched,
            self.peer_disconnected,
            &self.transport,
            &self.runtime_handle,
        );
        worker_step(self.peer_disconnected, produced)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unset, empty, non-numeric and below-min values give the default; a
    /// value above max gives max; a valid value is used as is.
    #[test]
    fn env_count_rejects_bad_values() {
        let f = |raw| env_count("X", raw, 1, 512, 128);
        assert_eq!(f(None), 128);
        assert_eq!(f(Some("")), 128);
        assert_eq!(f(Some("abc")), 128);
        assert_eq!(f(Some("-1")), 128);
        assert_eq!(f(Some("0")), 128);
        assert_eq!(f(Some(" 3 ")), 3);
        assert_eq!(f(Some("9999")), 512);
        // `CASCADIA_STREAMS` accepts 0 (off).
        assert_eq!(env_count("X", Some("0"), 0, usize::MAX, 0), 0);
    }

    /// The per-token streaming deltas (PipelineEngine::decode_step) must
    /// reconstruct the full text exactly, never emit a lone U+FFFD, and hold a
    /// multi-byte char that a tokenizer decodes across two tokens (the partial
    /// step surfaces as a trailing replacement char) until it completes. `full`
    /// is `decode(generated)` growing one token per step.
    #[test]
    fn utf8_safe_delta_streams_full_text_across_multibyte_split() {
        // Steps: "Hi" -> partial emoji (trailing U+FFFD) -> completed "Hi 🚀"
        // -> "Hi 🚀!". The rocket is 4 bytes; its first token decodes to a
        // partial code unit (U+FFFD), the second completes it.
        let steps = ["Hi", "Hi \u{FFFD}", "Hi 🚀", "Hi 🚀!"];
        let mut emitted = 0usize;
        let mut streamed = String::new();
        for full in steps {
            let d = utf8_safe_delta(full, &mut emitted);
            assert!(
                !d.contains('\u{FFFD}'),
                "a streamed delta must never carry a replacement char: {d:?}"
            );
            streamed.push_str(&d);
        }
        assert_eq!(
            streamed, "Hi 🚀!",
            "concatenated deltas must reconstruct the final decoded text"
        );
        // The held step emitted nothing; the completing step emitted the whole
        // rocket at once.
        assert_eq!(emitted, "Hi 🚀!".len());
    }

    /// Steady-state (no multi-byte split): each step emits exactly the newly
    /// decoded suffix, and an EOS/empty final decode adds no phantom bytes.
    #[test]
    fn utf8_safe_delta_ascii_is_one_suffix_per_step() {
        let steps = ["The", "The quick", "The quick brown"];
        let mut emitted = 0usize;
        let mut out = String::new();
        for full in steps {
            out.push_str(&utf8_safe_delta(full, &mut emitted));
        }
        assert_eq!(out, "The quick brown");
        // A final decode identical to the last (e.g. an EOS skipped by
        // skip_special_tokens) yields an empty delta.
        assert_eq!(utf8_safe_delta("The quick brown", &mut emitted), "");
    }

    #[test]
    fn resume_max_new_is_unchanged_when_not_resuming() {
        assert_eq!(resume_max_new(256, None), 256);
    }

    #[test]
    fn resume_max_new_subtracts_prefix_len() {
        assert_eq!(resume_max_new(256, Some(&[1, 2, 3])), 253);
    }

    /// Mirrors the mock engine's `resume_at_full_budget_emits_zero_new_tokens`
    /// contract: a resume prefix that already meets/exceeds max_tokens must
    /// leave zero budget for new tokens (not `.max(1)`'d back up to 1).
    #[test]
    fn resume_max_new_at_full_budget_is_zero() {
        let prefix: Vec<i32> = (0..8).collect();
        assert_eq!(resume_max_new(8, Some(&prefix)), 0);
    }

    #[test]
    fn resume_max_new_saturates_when_prefix_exceeds_budget() {
        let prefix: Vec<i32> = (0..10).collect();
        assert_eq!(resume_max_new(8, Some(&prefix)), 0);
    }

    /// Minimal `StagedRunner` for tests that never reach a forward pass.
    struct StubRunner;
    impl StagedRunner for StubRunner {
        fn arch_name(&self) -> &'static str {
            "stub"
        }
        fn hidden_size(&self) -> usize {
            8
        }
        fn max_seq(&self) -> usize {
            32
        }
        fn eos_token_ids(&self) -> &[u32] {
            &[]
        }
        fn reset(&mut self) {}
        fn embed_token(&self, _token: u32) -> Vec<f32> {
            vec![0.0; 8]
        }
        fn forward_layers(
            &mut self,
            hidden: Vec<f32>,
            _pos: usize,
            _token: Option<u32>,
        ) -> Vec<f32> {
            hidden
        }
        fn head_logits(&self, _hidden: &[f32]) -> Vec<f32> {
            vec![0.0]
        }
    }

    /// A worker on an injected upstream (#76) never re-links in place: once the
    /// embedder's end is gone, every step reports the dead link as
    /// connection-fatal, promptly, so the relay parks for a re-attach instead
    /// of retrying an accept that an injected server always refuses.
    #[test]
    fn an_injected_worker_reports_its_dead_upstream_on_every_step() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (near, far) = tokio::io::duplex(64);
        let transport = StageTransport {
            upstream: Some(Arc::new(TokioMutex::new(ActivationServer::from_stream(
                Box::new(near),
            )))),
            downstream: None,
        };
        let mut eng =
            PipelineEngine::new(StubRunner, None, transport, rt.handle().clone(), 1, 2, None);
        assert!(eng.upstream_injected && eng.upstream_seen);
        drop(far);
        for i in 0..3 {
            let t0 = Instant::now();
            let r = eng.step();
            assert!(
                matches!(&r, Err(e) if e.is_connection_fatal()),
                "step {i}: got {:?}",
                r.map(|v| v.len())
            );
            assert!(t0.elapsed() < WORKER_BACKOFF, "step {i} must not back off");
        }
    }

    /// The staged shells (glm5 / dsv4) have no forced-prefix path: a resumed
    /// task must be declined with the sentinel FIRST chunk, never silently
    /// regenerated — the caller would splice the regeneration after the
    /// client's prefix as a fake resumed tail. Un-gated (no model dir): the
    /// decline fires before any runner or transport work.
    #[test]
    fn pipeline_engine_declines_seeded_task_with_sentinel_first_chunk() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let mut eng = PipelineEngine::new(
            StubRunner,
            None,
            StageTransport {
                upstream: None,
                downstream: None,
            },
            rt.handle().clone(),
            0,
            2,
            None,
        );
        let mut task = GenerationTask::new("t", "hi").with_max_tokens(4);
        task.resume_token_ids = Some(vec![3]);
        eng.pending.push_back(task);
        let chunks = eng.begin_generation().expect("decline is terminal");
        assert_eq!(chunks.len(), 1, "decline must be the FIRST and only chunk");
        let reason = chunks[0].1.error.as_deref().expect("error chunk");
        assert!(
            reason.starts_with("resume_unsupported:"),
            "sentinel must PREFIX the reason (callers match with starts_with): {reason}"
        );
    }

    #[test]
    fn staged_max_seq_prefers_a_nonzero_config_value() {
        // An env var no test sets, so the fallback is the default.
        let var = "CASCADIA_TEST_UNSET_MAX_SEQ";
        assert_eq!(super::staged_max_seq(Some(2048), var, 4096), 2048);
        assert_eq!(
            super::staged_max_seq(Some(0), var, 4096),
            4096,
            "0 means unset"
        );
        assert_eq!(super::staged_max_seq(None, var, 4096), 4096);
    }

    #[test]
    fn one_shot_answer_ends_where_prompt_and_answer_fill_the_window() {
        // The default limit is the whole window: 3000 of 4096 leave 1096.
        assert_eq!(one_shot_max_new(4096, 3000, Some(4096)), 1096);
        assert_eq!(
            finish_reason_for(1096, one_shot_max_new(4096, 3000, Some(4096)), false),
            FinishReason::Length
        );
        assert_eq!(one_shot_max_new(100, 3000, Some(4096)), 100);
        // A prompt that reaches the window, or no known window, cuts nothing.
        assert_eq!(one_shot_max_new(4096, 4096, Some(4096)), 4096);
        assert_eq!(one_shot_max_new(4096, 5000, Some(4096)), 4096);
        assert_eq!(one_shot_max_new(4096, 3000, None), 4096);
    }

    #[test]
    fn context_budget_is_what_each_arch_loads_with() {
        let dir = tempfile::tempdir().unwrap();
        let budget = |manifest: &str, configured, total| {
            std::fs::write(dir.path().join("manifest.json"), manifest).unwrap();
            super::context_budget(dir.path(), configured, total)
        };
        for arch in ["deepseek_v4", "inkling", "glm5"] {
            let m = format!(r#"{{"arch":"{arch}"}}"#);
            assert_eq!(budget(&m, Some(8192), 1), Some(8192), "{arch}");
            assert_eq!(budget(&m, None, 1), Some(4096), "{arch}");
        }
        // Kimi K2.6 and MiniMax-M2 read no max_seq.
        for m in [r#"{"arch":"kimi_k2.6"}"#, r#"{"arch":"minimax_m2"}"#] {
            assert_eq!(budget(m, Some(8192), 1), None, "{m}");
        }
        // qwen4_moe: capped at the native window, fixed across ranks, and
        // unknown when one rank sizes it from its RAM.
        let m = crate::qwen4::loader::test_manifest_json(16, 8, 1_048_576).to_string();
        assert_eq!(budget(&m, Some(262_144), 2), Some(262_144));
        assert_eq!(budget(&m, Some(4_000_000), 1), Some(1_048_576));
        assert_eq!(budget(&m, None, 2), Some(32_768));
        assert_eq!(budget(&m, None, 1), None);
        // No manifest at all.
        std::fs::remove_file(dir.path().join("manifest.json")).unwrap();
        assert_eq!(super::context_budget(dir.path(), Some(8192), 1), None);
    }

    /// A prompt over the runner's context budget is refused at submit, where the
    /// caller can still be told (PromptTooLong is a 4xx before any stream), instead
    /// of being truncated during prefill and answered from its head. A prompt that
    /// exactly fills the budget (StubRunner: 32) is accepted. The tokenizer adds a
    /// BOS on `encode(.., true)`, so submit must count it as admission does.
    #[test]
    fn pipeline_engine_refuses_over_budget_prompt_at_submit() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let tok = Tokenizer::from_bytes(
            br#"{"version":"1.0","truncation":null,"padding":null,
                "added_tokens":[{"id":1,"content":"<s>","single_word":false,"lstrip":false,
                    "rstrip":false,"normalized":false,"special":true}],
                "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
                "post_processor":{"type":"TemplateProcessing",
                    "single":[{"SpecialToken":{"id":"<s>","type_id":0}},
                              {"Sequence":{"id":"A","type_id":0}}],
                    "pair":[{"SpecialToken":{"id":"<s>","type_id":0}},
                            {"Sequence":{"id":"A","type_id":0}},
                            {"Sequence":{"id":"B","type_id":1}}],
                    "special_tokens":{"<s>":{"id":"<s>","ids":[1],"tokens":["<s>"]}}},
                "decoder":null,
                "model":{"type":"WordLevel","vocab":{"hi":0,"<s>":1},"unk_token":"hi"}}"#,
        )
        .expect("build tiny tokenizer");
        let mut eng = PipelineEngine::new(
            StubRunner,
            Some(tok),
            StageTransport {
                upstream: None,
                downstream: None,
            },
            rt.handle().clone(),
            0,
            1,
            None,
        );
        let words = |n: usize| vec!["hi"; n].join(" ");
        // 31 words + BOS = 32 ids: exactly fills max_seq.
        eng.submit(GenerationTask::new("fits", words(31)))
            .expect("a prompt that exactly fills max_seq is accepted");
        // 32 words + BOS = 33 ids: over by the BOS alone.
        match eng.submit(GenerationTask::new("over", words(32))) {
            Err(EngineError::PromptTooLong(msg)) => {
                assert!(msg.contains("33") && msg.contains("32"), "{msg}")
            }
            other => panic!("expected PromptTooLong, got {other:?}"),
        }
        assert_eq!(eng.pending.len(), 1, "a refused prompt is never queued");
    }

    #[test]
    fn even_moe_split_uniform() {
        assert_eq!(even_moe_split(60, 0, 2), (1, 31));
        assert_eq!(even_moe_split(60, 1, 2), (31, 61));
    }

    #[test]
    fn even_moe_split_with_remainder() {
        // 60 across 7 ranks: 60/7 = 8 remainder 4. Ranks 0..3 get 9
        // each; ranks 4..6 get 8 each.
        let mut prev_end = 1u32;
        let mut total = 0u32;
        for r in 0..7 {
            let (s, e) = even_moe_split(60, r, 7);
            assert_eq!(s, prev_end, "rank {r}: start={s} prev_end={prev_end}");
            assert!(e > s);
            total += e - s;
            prev_end = e;
        }
        assert_eq!(total, 60);
        assert_eq!(prev_end, 61);
    }

    #[test]
    fn single_stage_yields_full_range() {
        let (s, e) = even_moe_split(60, 0, 1);
        assert_eq!((s, e), (0, u32::MAX));
    }

    #[test]
    fn stage_profile_counts_work_and_drops_idle_gaps() {
        let mut p = StageProfile::new(Duration::from_millis(50));
        // Idle between requests: a wait longer than the window, nothing done yet.
        p.waited(Duration::from_secs(300), 1, 3, || None);
        assert_eq!(p.wait, Duration::ZERO, "an idle gap is not stage wait time");
        p.waited(Duration::from_millis(7), 1, 3, || None);
        p.decoded(3, Duration::from_millis(20));
        p.decoded(1, Duration::from_millis(30));
        p.replied(Duration::from_millis(400));
        assert_eq!((p.frames, p.rows, p.replies), (2, 4, 1));
        assert_eq!(p.compute, Duration::from_millis(50));
        assert_eq!(p.max_compute, Duration::from_millis(30));
        assert_eq!(p.wait, Duration::from_millis(7));
        // A short wait in a window that already has work is real waiting.
        p.waited(Duration::from_millis(40), 1, 3, || None);
        assert_eq!(p.wait, Duration::from_millis(47));
        // Not due yet: nothing is reset.
        p.flush(1, 3, None);
        assert_eq!(p.frames, 2);
        std::thread::sleep(Duration::from_millis(60));
        let runner = crate::staged::RunnerProfile {
            decode_mlp_ns: 5_000_000,
            ..Default::default()
        };
        p.flush(1, 3, Some(runner));
        assert_eq!((p.frames, p.rows, p.wait), (0, 0, Duration::ZERO));
        assert_eq!(p.runner, runner, "the next window reports deltas from here");
        // The request ends and the pipeline idles: the work done so far is
        // reported before the gap, and the gap is not counted as waiting.
        p.decoded(2, Duration::from_millis(9));
        p.waited(Duration::from_secs(120), 1, 3, || Some(runner));
        assert_eq!((p.frames, p.wait), (0, Duration::ZERO));
    }

    /// A failed frame drops the links when the previous rank is waiting on it;
    /// a failed one-way frame is retried on the same links.
    #[test]
    fn failed_frame_drops_links_only_when_a_reply_or_stream_state_is_owed() {
        for k in [
            FrameKind::Forward,
            FrameKind::ForwardNoSample,
            FrameKind::ForwardBatch,
            FrameKind::ForwardBatchPrefill,
            FrameKind::ForwardBatchPrefillNoSample,
            FrameKind::Capture,
            FrameKind::CaptureV2,
            FrameKind::Restore,
            FrameKind::RestoreCarry,
            FrameKind::StreamOpen,
            FrameKind::StreamFeed,
            FrameKind::StreamDecode,
            FrameKind::StreamClose,
        ] {
            assert!(frame_failure_drops_links(k), "{k:?}");
        }
        for k in [
            FrameKind::Reset,
            FrameKind::ForwardPrefill,
            FrameKind::RestorePrefix,
            FrameKind::CachePrefix,
        ] {
            assert!(!frame_failure_drops_links(k), "{k:?}");
        }
    }

    /// A one-way frame that failed still drops the links when the transport
    /// already dropped a peer.
    #[tokio::test]
    async fn worker_links_lost_sees_a_dropped_downstream() {
        let (up_srv, _rank0) = {
            let (mut s, port) = listening().await;
            let mut c = ActivationClient::new("127.0.0.1", port);
            c.connect().await.unwrap();
            s.accept().await.unwrap();
            (s, c)
        };
        let (mut next, port) = listening().await;
        let mut down_cli = ActivationClient::new("127.0.0.1", port);
        down_cli.connect().await.unwrap();
        next.accept().await.unwrap();
        let up = TokioMutex::new(up_srv);
        let down = TokioMutex::new(down_cli);
        assert!(!worker_links_lost(&up, Some(&down)).await);
        down.lock().await.close().await;
        assert!(worker_links_lost(&up, Some(&down)).await);
        assert!(!worker_links_lost(&up, None).await);
        up.lock().await.disconnect().await;
        assert!(worker_links_lost(&up, None).await);
    }

    /// Rank 0's latched stream-path disconnect surfaces a connection-fatal Err
    /// exactly once. The Err step() emits (EngineError::NotConnected) must be
    /// recognized as fatal.
    #[test]
    fn rank0_stream_disconnect_reports_fatal_once() {
        assert!(!worker_should_report_disconnect(false, false));
        assert!(worker_should_report_disconnect(true, false));
        assert!(!worker_should_report_disconnect(true, true));
        assert!(EngineError::NotConnected.is_connection_fatal());
    }

    /// A latched disconnect on an injected worker (#76) surfaces a
    /// connection-fatal Err on every step, not once: the stream-mode relay
    /// parks on each, including after a wake that left the link dead. (TCP/UDS
    /// workers never reach `worker_step`: they re-link in place.)
    #[test]
    fn worker_step_reports_a_latched_disconnect_every_time() {
        assert_eq!(worker_step(false, Vec::new()).unwrap().len(), 0);
        for _ in 0..2 {
            let e = worker_step(true, Vec::new()).unwrap_err();
            assert!(e.is_connection_fatal(), "{e:?}");
        }
    }

    /// The last rank has no downstream to select on, so a dropped upstream
    /// surfaces only through recv_kind_server. NotConnected after the link
    /// was live must be fatal (the listener never re-accepts, so the worker
    /// would otherwise spin at the backoff rate forever — seen on a 4-box
    /// pipeline when a middle rank restarted); the same error before the
    /// previous rank dialed in is just "keep waiting", and a hard reset is
    /// fatal either way.
    #[test]
    fn worker_recv_failure_fatal_only_after_link_was_live() {
        use cascadia_transport::TransportError;
        let reset =
            || TransportError::Io(std::io::Error::from(std::io::ErrorKind::ConnectionReset));
        assert!(!worker_recv_failure_is_fatal(
            &TransportError::NotConnected,
            false
        ));
        assert!(worker_recv_failure_is_fatal(
            &TransportError::NotConnected,
            true
        ));
        assert!(!worker_recv_failure_is_fatal(
            &TransportError::FrameStartTimeout(std::time::Duration::from_secs(1)),
            true
        ));
        assert!(worker_recv_failure_is_fatal(&reset(), false));
        assert!(worker_recv_failure_is_fatal(&reset(), true));
    }

    /// Feeds receive results through the latch the SparseMoEEngine,
    /// OvMoeEngine and PipelineEngine workers use (none can be built without a
    /// model); `true` is a step that latched a re-link.
    fn worker_step_latches(
        recvs: Vec<cascadia_transport::TransportResult<Option<FrameKind>>>,
    ) -> Vec<bool> {
        let mut seen = false;
        recvs
            .into_iter()
            .map(|r| {
                matches!(
                    classify_worker_recv(r, &mut seen),
                    WorkerRecv::Closed | WorkerRecv::LinkLost(_)
                )
            })
            .collect()
    }

    #[test]
    fn moe_worker_latches_a_relink_when_live_upstream_drops() {
        use cascadia_transport::TransportError;
        let latches = worker_step_latches(vec![
            Ok(Some(FrameKind::Reset)),
            Err(TransportError::NotConnected),
            Ok(None),
        ]);
        assert_eq!(latches, [false, true, true]);
        let mut seen = false;
        assert!(matches!(
            classify_worker_recv(Ok(Some(FrameKind::Reset)), &mut seen),
            WorkerRecv::Frame(FrameKind::Reset)
        ));
        assert!(seen);
        assert!(matches!(
            classify_worker_recv(Err(TransportError::NotConnected), &mut seen),
            WorkerRecv::LinkLost(TransportError::NotConnected)
        ));
    }

    #[test]
    fn moe_worker_keeps_waiting_before_upstream_dials_and_on_frame_start_timeout() {
        use cascadia_transport::TransportError;
        let timeout = || TransportError::FrameStartTimeout(std::time::Duration::from_secs(1));
        let latches = worker_step_latches(vec![
            Err(TransportError::NotConnected),
            Err(TransportError::NotConnected),
            Ok(Some(FrameKind::Reset)),
            Err(timeout()),
            Err(timeout()),
            Ok(Some(FrameKind::Reset)),
        ]);
        assert!(latches.iter().all(|l| !l), "{latches:?}");
        let mut seen = false;
        assert!(matches!(
            classify_worker_recv(Err(TransportError::NotConnected), &mut seen),
            WorkerRecv::Retry(TransportError::NotConnected)
        ));
        assert!(!seen);
    }

    async fn listening() -> (ActivationServer, u16) {
        let mut srv = ActivationServer::new("127.0.0.1", 0);
        srv.start().await.unwrap();
        let port = srv.port();
        (srv, port)
    }

    /// A middle worker whose upstream (rank 0) drops: it keeps its listener,
    /// drops its downstream so the next rank re-links too, re-accepts rank 0's
    /// re-dial, re-dials the next rank, and relays a RESET over the new links.
    #[tokio::test]
    async fn moe_worker_relinks_in_place_after_its_upstream_drops() {
        let (worker_srv, worker_port) = listening().await;
        let (mut next, next_port) = listening().await;
        let up = TokioMutex::new(worker_srv);
        let mut down_cli = ActivationClient::new("127.0.0.1", next_port);
        down_cli.connect().await.unwrap();
        next.accept().await.unwrap();
        let down = TokioMutex::new(down_cli);
        let mut rank0 = ActivationClient::new("127.0.0.1", worker_port);
        rank0.connect().await.unwrap();
        up.lock().await.accept().await.unwrap();

        // Rank 0 goes away: the worker reads a clean close and latches.
        rank0.close().await;
        let mut seen = true;
        assert!(matches!(
            classify_worker_recv(recv_kind_server(&up).await, &mut seen),
            WorkerRecv::Closed
        ));

        // Nobody dials yet: the step returns, and the next rank sees EOF.
        let wait = Duration::from_millis(100);
        assert!(!relink_worker(&up, Some(&down), wait).await.unwrap());
        assert!(matches!(
            tokio::time::timeout(Duration::from_secs(5), next.recv_raw(4)).await,
            Ok(Err(cascadia_transport::TransportError::SocketClosed))
        ));

        // Rank 0 re-dials: the worker re-accepts and re-dials the next rank.
        let mut rank0 = ActivationClient::new("127.0.0.1", worker_port);
        rank0.try_connect().await.unwrap();
        assert!(relink_worker(&up, Some(&down), wait).await.unwrap());
        next.accept().await.unwrap();

        let rank0 = TokioMutex::new(rank0);
        send_reset(&rank0).await.unwrap();
        let mut seen = true;
        assert!(matches!(
            classify_worker_recv(recv_kind_server(&up).await, &mut seen),
            WorkerRecv::Frame(FrameKind::Reset)
        ));
        forward_reset(&down).await.unwrap();
        let kb = next.recv_raw(4).await.unwrap();
        assert_eq!(
            u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]),
            FrameKind::Reset as u32
        );
    }

    /// The next rank is gone: a half chain serves nothing, so the re-accepted
    /// upstream is dropped again and rank 0 re-dials later.
    #[tokio::test]
    async fn moe_worker_relink_drops_the_upstream_when_the_next_rank_is_gone() {
        let (worker_srv, worker_port) = listening().await;
        let next_port = listening().await.1; // bound, then dropped
        let up = TokioMutex::new(worker_srv);
        let down = TokioMutex::new(ActivationClient::new("127.0.0.1", next_port));
        let rank0 = TokioMutex::new(ActivationClient::new("127.0.0.1", worker_port));
        rank0.lock().await.try_connect().await.unwrap();
        assert!(relink_worker(&up, Some(&down), Duration::from_secs(1))
            .await
            .is_err());
        assert!(!up.lock().await.is_connected());
        // Rank 0 is told the link below is down before the close, so a probe
        // it sent is never read as answered by a close.
        let kind = rank0.lock().await.recv_raw(4).await.unwrap();
        assert_eq!(
            u32::from_be_bytes([kind[0], kind[1], kind[2], kind[3]]),
            FrameKind::TokenAck as u32
        );
        let (token, tag, status) = crate::dist::recv_token_ack_body_client(&rank0)
            .await
            .unwrap();
        assert_eq!((token, tag, status), (-1, 0, crate::dist::MASK_LINK_DOWN));
        assert!(matches!(
            rank0.lock().await.recv_raw(4).await,
            Err(cascadia_transport::TransportError::SocketClosed)
        ));
    }

    /// The next rank is gone and rank 0's re-dial is queued behind another
    /// connection on the listener (one the worker accepts first, as a port
    /// prober's): rank 0 is still told the link below is down in the same
    /// re-link step, so the mask-support probe it sends reads a failed link,
    /// not silence ("upgrade every stage") once a few re-link steps outlast
    /// its probe wait (hardware run 2026-12-15, sparse-moe 3-stage drop row).
    #[tokio::test]
    async fn moe_worker_relink_tells_every_queued_upstream_the_link_below_is_down() {
        let (worker_srv, worker_port) = listening().await;
        let next_port = listening().await.1; // bound, then dropped
        let up = TokioMutex::new(worker_srv);
        let down = TokioMutex::new(ActivationClient::new("127.0.0.1", next_port));
        let mut other = ActivationClient::new("127.0.0.1", worker_port);
        other.try_connect().await.unwrap();
        let rank0 = TokioMutex::new(ActivationClient::new("127.0.0.1", worker_port));
        rank0.lock().await.try_connect().await.unwrap();
        assert!(relink_worker(&up, Some(&down), Duration::from_secs(1))
            .await
            .is_err());
        let latch = crate::dist::MaskLatch::default();
        let got =
            crate::dist::probe_mask_support(&rank0, 4, Duration::from_millis(500), 3, &latch).await;
        assert!(
            matches!(got, Err(crate::dist::ProbeFailure::Link(_))),
            "{got:?}"
        );
    }

    /// Rank 0 before a task: an idle live link is kept; one whose peer
    /// re-linked (EOF) or that was dropped is re-dialed.
    #[tokio::test]
    async fn rank0_redials_a_downstream_that_died_while_idle() {
        let (mut worker, port) = listening().await;
        let down = TokioMutex::new(ActivationClient::new("127.0.0.1", port));
        down.lock().await.connect().await.unwrap();
        worker.accept().await.unwrap();
        assert!(!relink_idle_downstream(&down).await.unwrap());

        worker.disconnect().await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(relink_idle_downstream(&down).await.unwrap());
        worker.accept().await.unwrap();
        send_reset(&down).await.unwrap();
        let kb = worker.recv_raw(4).await.unwrap();
        assert_eq!(
            u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]),
            FrameKind::Reset as u32
        );

        down.lock().await.close().await;
        assert!(relink_idle_downstream(&down).await.unwrap());
        assert!(down.lock().await.is_connected());
    }

    /// An injected downstream (#76) is neither probed nor dialed before a task: a
    /// live one is kept as is, a dropped one fails the task for a re-attach.
    #[tokio::test]
    async fn rank0_never_redials_an_injected_downstream() {
        let (near, far) = tokio::io::duplex(1 << 16);
        let down = TokioMutex::new(ActivationClient::from_stream(Box::new(near)));
        assert!(!relink_idle_downstream(&down).await.unwrap());
        assert!(down.lock().await.is_connected(), "the live stream is kept");
        let mut worker = ActivationServer::from_stream(Box::new(far));
        send_reset(&down).await.unwrap();
        let kb = worker.recv_raw(4).await.unwrap();
        assert_eq!(
            u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]),
            FrameKind::Reset as u32
        );
        down.lock().await.close().await;
        assert!(matches!(
            relink_idle_downstream(&down).await,
            Err(cascadia_transport::TransportError::NotConnected)
        ));
    }

    // -------- batched-prefill reply deadline (regression for the unbounded
    // recv_kind_client/recv_token_body_client pair — see `prefill_reply_budget`
    // and its two call sites in `handle_forward_batch_prefill` /
    // `forward_prompt_batch_first` — AND for the follow-up bug where an
    // unclamped widened budget could reach the frame-idle ceiling and
    // reinstate the same failure mode via a different path) --------

    #[test]
    fn prefill_reply_budget_widens_by_the_documented_factor() {
        // Pins the concrete factor (10) and a concrete expected duration —
        // NOT the implementation's own multiplication echoed back at itself,
        // which would pass even if the multiplication were wrong.
        assert_eq!(cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR, 10);
        let recv_timeout = std::time::Duration::from_secs(60);
        assert_eq!(
            prefill_reply_budget(recv_timeout, None),
            std::time::Duration::from_secs(600)
        );
    }

    #[test]
    fn per_token_budget_beats_the_gateway_inter_token_deadline() {
        // The rig resume certs export CASCADIA_ACTIVATION_TIMEOUT_SECS=600
        // for slow cold prefills. The DECODE reply bound must stay under the
        // gateway's 180 s inter-token deadline anyway, or a dead downstream
        // stalls to a gateway Stall with nothing for the resume splicer to
        // rescue (rig 2026-08-28: 600 s armed-but-unelapsed == the pre-fix
        // signature, byte for byte).
        let rig = std::time::Duration::from_secs(600);
        assert_eq!(per_token_reply_budget(rig), TOKEN_RECV_DEADLINE_CEILING);
        assert!(per_token_reply_budget(rig) < std::time::Duration::from_secs(180));
        // The default stays untouched below the ceiling.
        let dflt = std::time::Duration::from_secs(60);
        assert_eq!(per_token_reply_budget(dflt), dflt);
    }

    #[test]
    fn prefill_reply_budget_exceeds_the_per_token_reply_deadline() {
        // The defect under test: a batched prefill window waits on every
        // remaining stage's WHOLE window of compute, not one token, so its
        // budget must be strictly wider than the per-token reply deadline.
        // Compares against `per_token_reply_budget` (the real function
        // `reply_deadline` delegates to) rather than a disconnected literal,
        // so it pins the actual relationship between the two, not a copy of it.
        let recv_timeout = std::time::Duration::from_secs(60);
        assert!(prefill_reply_budget(recv_timeout, None) > per_token_reply_budget(recv_timeout));
    }

    #[test]
    fn prefill_reply_budget_saturates_instead_of_panicking() {
        // saturating_mul must not panic on an absurd configured recv_timeout;
        // Duration's `*` would.
        let huge = std::time::Duration::MAX;
        assert_eq!(prefill_reply_budget(huge, None), std::time::Duration::MAX);
    }

    #[test]
    fn prefill_reply_budget_unclamped_when_no_ceiling_is_configured() {
        // `None` == the operator disabled the ceiling entirely
        // (`set_frame_idle_ceiling_secs(0)`) — nothing to stay under.
        let recv_timeout = std::time::Duration::from_secs(60);
        assert_eq!(
            prefill_reply_budget(recv_timeout, None),
            recv_timeout.saturating_mul(cascadia_transport::PREFILL_REPLY_TIMEOUT_FACTOR)
        );
    }

    #[test]
    fn prefill_reply_budget_clamps_below_the_frame_idle_ceiling() {
        // The exact review scenario: CASCADIA_ACTIVATION_TIMEOUT_SECS=90 (a
        // natural operator response to prefills timing out on a slow fleet)
        // widens the naive budget to 900s == DEFAULT_FRAME_IDLE_CEILING. Left
        // unclamped, the transport layer's own idle-ceiling timeout can then
        // win the race inside `recv_token_reply` and drop the socket for
        // good — reinstating defect D via a different path. The clamped
        // budget must land strictly under the ceiling.
        let recv_timeout = std::time::Duration::from_secs(90);
        let ceiling = std::time::Duration::from_secs(900);
        let budget = prefill_reply_budget(recv_timeout, Some(ceiling));
        assert!(
            budget < ceiling,
            "budget {budget:?} must stay strictly under the frame-idle ceiling {ceiling:?}"
        );
        assert_eq!(budget, ceiling - PREFILL_BUDGET_CEILING_MARGIN);
    }

    #[test]
    fn prefill_reply_budget_ceiling_clamp_never_underflows() {
        // A ceiling configured at or below the margin must clamp to zero
        // (fails prefill windows fast) rather than panicking on subtraction
        // underflow — an operator can set an unusually small idle ceiling.
        let recv_timeout = std::time::Duration::from_secs(60);
        let tiny_ceiling = std::time::Duration::from_secs(5);
        assert_eq!(
            prefill_reply_budget(recv_timeout, Some(tiny_ceiling)),
            std::time::Duration::ZERO
        );
    }

    #[test]
    fn prefill_reply_budget_leaves_the_default_config_unclamped() {
        // With the fleet's actual defaults (60s recv_timeout, 900s ceiling)
        // the widened budget (600s) must NOT be affected by the clamp — the
        // clamp is a safety net for high operator-configured recv_timeout,
        // not a silent shrink of the common case.
        let recv_timeout = std::time::Duration::from_secs(60);
        let ceiling = cascadia_transport::DEFAULT_FRAME_IDLE_CEILING;
        assert_eq!(
            prefill_reply_budget(recv_timeout, Some(ceiling)),
            std::time::Duration::from_secs(600)
        );
    }

    /// Run a stage's `connect()` with `upstream` and dial it once from 127.0.0.1.
    /// Returns whether `connect()` took the dial, and whether the dialer saw the
    /// stage close the link.
    async fn dial_stage_from_loopback(listen_host: &str, upstream: &str) -> (bool, bool) {
        use tokio::io::AsyncReadExt;
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut b = SparseMoEBuilder::new(
            SparseMoEBuilderConfig::new("/nonexistent", "CPU").with_rank(1, 2),
        );
        b.configure_listen(listen_host, port);
        let peers = PeerLayout::last_of(cascadia_types::PeerEndpoint::new(upstream, 9));
        // Keep the builder alive after `connect()` so an admitted link stays open.
        let task = tokio::spawn(async move {
            let r = b.connect(peers).await;
            (r, b)
        });
        let mut sock = loop {
            match tokio::net::TcpStream::connect(("127.0.0.1", port)).await {
                Ok(s) => break s,
                Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
            }
        };
        let mut buf = [0u8; 1];
        let closed = matches!(
            tokio::time::timeout(Duration::from_secs(2), sock.read(&mut buf)).await,
            Ok(Ok(0)) | Ok(Err(_))
        );
        let accepted = match tokio::time::timeout(Duration::from_secs(2), task).await {
            Ok(joined) => {
                joined.unwrap().0.unwrap();
                true
            }
            Err(_) => false,
        };
        (accepted, closed)
    }

    /// A multi-stage worker's `connect()` takes a TCP peer only from its
    /// configured upstream host: a dial from any other host is closed and the
    /// wait goes on.
    #[tokio::test]
    async fn worker_connect_accepts_only_its_upstream() {
        // TEST-NET-1 never resolves to the dialer's 127.0.0.1.
        assert_eq!(
            dial_stage_from_loopback("127.0.0.1", "192.0.2.1").await,
            (false, true)
        );
        assert_eq!(
            dial_stage_from_loopback("0.0.0.0", "127.0.0.1").await,
            (true, false)
        );
    }

    // ---- injected streams: connect_streams (#76) ----
    //
    // connect_streams never touches the filesystem (unlike load/connect's TCP
    // dance), so a dummy model dir is fine and no manifest is written — and the
    // EP paths need neither load() nor build() (both require real weights/IR), so
    // these drive connect_streams alone and read the builder's private fields.

    fn injected_builder(rank: u32, total: u32) -> SparseMoEBuilder {
        SparseMoEBuilder::new(
            SparseMoEBuilderConfig::new("/nonexistent", "CPU").with_rank(rank, total),
        )
    }

    fn duplex_byte_stream() -> cascadia_engine::ByteStream {
        Box::new(tokio::io::duplex(64).0)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_wires_a_middle_stage_both_sides() {
        let mut b = injected_builder(1, 3); // middle: upstream + downstream
        b.connect_streams(cascadia_engine::StreamLinks::pipeline(
            Some(duplex_byte_stream()),
            Some(duplex_byte_stream()),
        ))
        .await
        .expect("a middle stage accepts both streams");
        assert!(b.transport.upstream.is_some());
        assert!(b.transport.downstream.is_some());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_wires_head_downstream_only() {
        let mut b = injected_builder(0, 2); // head (rank 0): downstream only
        b.connect_streams(cascadia_engine::StreamLinks::pipeline(
            None,
            Some(duplex_byte_stream()),
        ))
        .await
        .expect("a head accepts a downstream stream");
        assert!(b.transport.upstream.is_none());
        assert!(b.transport.downstream.is_some());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_wires_tail_upstream_only() {
        let mut b = injected_builder(1, 2); // tail (rank total-1): upstream only
        b.connect_streams(cascadia_engine::StreamLinks::pipeline(
            Some(duplex_byte_stream()),
            None,
        ))
        .await
        .expect("a tail accepts an upstream stream");
        assert!(b.transport.upstream.is_some());
        assert!(b.transport.downstream.is_none());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_standalone_takes_no_streams() {
        let mut b = injected_builder(0, 1); // single stage
        b.connect_streams(cascadia_engine::StreamLinks::default())
            .await
            .expect("a standalone stage wires nothing");
        assert!(b.transport.upstream.is_none());
        assert!(b.transport.downstream.is_none());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_rejects_pipeline_shape_mismatch() {
        // Head given an upstream it does not have.
        let mut b = injected_builder(0, 2);
        assert!(matches!(
            b.connect_streams(cascadia_engine::StreamLinks::pipeline(
                Some(duplex_byte_stream()),
                Some(duplex_byte_stream()),
            ))
            .await,
            Err(EngineError::PeerRejected(_))
        ));
        // Middle missing its downstream.
        let mut b = injected_builder(1, 3);
        assert!(matches!(
            b.connect_streams(cascadia_engine::StreamLinks::pipeline(
                Some(duplex_byte_stream()),
                None,
            ))
            .await,
            Err(EngineError::PeerRejected(_))
        ));
        // Standalone handed a stream.
        let mut b = injected_builder(0, 1);
        assert!(matches!(
            b.connect_streams(cascadia_engine::StreamLinks::pipeline(
                None,
                Some(duplex_byte_stream()),
            ))
            .await,
            Err(EngineError::PeerRejected(_))
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_wires_an_expert_worker_driver_link() {
        // An EP worker (ep_worker set, total == 1) accepts exactly one driver
        // link via `ep_driver` and stores an injected ActivationServer.
        let mut cfg = SparseMoEBuilderConfig::new("/nonexistent", "CPU");
        cfg.ep_worker = Some((0, 1));
        let mut b = SparseMoEBuilder::new(cfg);
        b.connect_streams(cascadia_engine::StreamLinks::ep_driver(duplex_byte_stream()))
            .await
            .expect("an expert worker accepts a driver link");
        assert!(
            b.ep_server.is_some(),
            "the driver link is stored as ep_server"
        );
        assert!(b.transport.upstream.is_none() && b.transport.downstream.is_none());
        assert!(b.ep_clients.is_empty());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_wires_expert_driver_worker_links_in_order() {
        // An EP driver (ep_workers non-empty, total == 1) takes one link per
        // worker, in order, as injected ActivationClients.
        let mut cfg = SparseMoEBuilderConfig::new("/nonexistent", "CPU");
        cfg.ep_workers = vec![("a".into(), 1), ("b".into(), 2)];
        let mut b = SparseMoEBuilder::new(cfg);
        b.connect_streams(cascadia_engine::StreamLinks::ep_workers(vec![
            Some(duplex_byte_stream()),
            Some(duplex_byte_stream()),
        ]))
        .await
        .expect("an expert driver accepts one link per worker");
        assert_eq!(
            b.ep_clients.len(),
            2,
            "one injected client per worker, in order"
        );
        assert!(b.ep_server.is_none());
        assert!(b.transport.upstream.is_none() && b.transport.downstream.is_none());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_rejects_ep_shape_mismatches() {
        // Driver with 2 workers handed the wrong count.
        let mut cfg = SparseMoEBuilderConfig::new("/nonexistent", "CPU");
        cfg.ep_workers = vec![("a".into(), 1), ("b".into(), 2)];
        let mut b = SparseMoEBuilder::new(cfg);
        assert!(matches!(
            b.connect_streams(cascadia_engine::StreamLinks::ep_workers(vec![Some(
                duplex_byte_stream()
            )]))
            .await,
            Err(EngineError::PeerRejected(_))
        ));
        assert!(b.ep_clients.is_empty(), "a rejected connect wires nothing");

        // Driver with a None entry in ep_workers (every entry must be Some).
        let mut cfg = SparseMoEBuilderConfig::new("/nonexistent", "CPU");
        cfg.ep_workers = vec![("a".into(), 1), ("b".into(), 2)];
        let mut b = SparseMoEBuilder::new(cfg);
        assert!(matches!(
            b.connect_streams(cascadia_engine::StreamLinks::ep_workers(vec![
                Some(duplex_byte_stream()),
                None
            ]))
            .await,
            Err(EngineError::PeerRejected(_))
        ));

        // An EP link on a plain pipeline stage.
        let mut b = injected_builder(0, 2); // head: downstream only
        assert!(matches!(
            b.connect_streams({
                let mut l =
                    cascadia_engine::StreamLinks::pipeline(None, Some(duplex_byte_stream()));
                l.ep_driver = Some(duplex_byte_stream());
                l
            })
            .await,
            Err(EngineError::PeerRejected(_))
        ));

        // A pipeline link on an EP worker.
        let mut cfg = SparseMoEBuilderConfig::new("/nonexistent", "CPU");
        cfg.ep_worker = Some((0, 1));
        let mut b = SparseMoEBuilder::new(cfg);
        assert!(matches!(
            b.connect_streams({
                let mut l =
                    cascadia_engine::StreamLinks::pipeline(Some(duplex_byte_stream()), None);
                l.ep_driver = Some(duplex_byte_stream());
                l
            })
            .await,
            Err(EngineError::PeerRejected(_))
        ));
        assert!(b.ep_server.is_none(), "a rejected connect wires nothing");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn connect_streams_keeps_ep_invalidconfig_guards() {
        // An expert worker cannot also be a pipeline stage (total > 1): the
        // guard fires before any shape check, so the links are irrelevant.
        let mut cfg = SparseMoEBuilderConfig::new("/nonexistent", "CPU").with_rank(0, 2);
        cfg.ep_worker = Some((0, 1));
        let mut b = SparseMoEBuilder::new(cfg);
        assert!(matches!(
            b.connect_streams(cascadia_engine::StreamLinks::default())
                .await,
            Err(EngineError::InvalidConfig(_))
        ));

        // An expert-parallel driver runs as a single stage (total == 1).
        let mut cfg = SparseMoEBuilderConfig::new("/nonexistent", "CPU").with_rank(0, 2);
        cfg.ep_workers = vec![("127.0.0.1".into(), 9000)];
        let mut b = SparseMoEBuilder::new(cfg);
        assert!(matches!(
            b.connect_streams(cascadia_engine::StreamLinks::default())
                .await,
            Err(EngineError::InvalidConfig(_))
        ));
    }

    // ---- injected streams: reattach_streams (#76) ----
    //
    // PipelineEngine takes a weight-free StubRunner; SparseMoEEngine and
    // OvMoeEngine get weightless runners (see the dead-link section below).
    // The shared swap logic is also covered by dist.rs's `reattach_tests`.
    //
    // reattach_streams is SYNC and block_on's internally via the stored runtime
    // handle; a plain #[test] with a multi-thread `Runtime::new()` handle makes
    // run_async take its `handle.block_on` branch (no current runtime on this
    // thread) without deadlock. A #[tokio::test] would deadlock re-entering its
    // own runtime — the same pattern tests/sparse_streaming.rs uses.

    #[test]
    fn pipeline_reattach_swaps_downstream_in_place_and_clears_state() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (near, far) = tokio::io::duplex(1 << 16);
        let down = Arc::new(TokioMutex::new(ActivationClient::from_stream(Box::new(
            near,
        ))));
        let down_clone = Arc::clone(&down); // what a PipeActive holds
        let mut eng = PipelineEngine::new(
            StubRunner,
            None,
            StageTransport {
                upstream: None,
                downstream: Some(down),
            },
            rt.handle().clone(),
            0, // head: downstream only
            2,
            None,
        );
        // Dirty, post-outage state.
        eng.peer_disconnected = true;
        eng.prefix_index.push(((String::new(), vec![1, 2, 3]), 7));
        drop(far); // old link dead (contract item 3)

        let (near2, far2) = tokio::io::duplex(1 << 16);
        eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            None,
            Some(Box::new(near2)),
        ))
        .expect("downstream-only reattach on a head");

        assert!(!eng.peer_disconnected);
        assert!(eng.prefix_index.is_empty(), "head must clear prefix_index");
        assert!(
            Arc::ptr_eq(&down_clone, eng.transport.downstream.as_ref().unwrap()),
            "the Arc must be swapped in place, never replaced"
        );
        rt.block_on(async {
            let mut peer = cascadia_transport::ActivationServer::from_stream(Box::new(far2));
            let t = cascadia_transport::Tensor::from_2d(
                cascadia_transport::DType::F32,
                1,
                2,
                vec![0, 0, 128, 63, 0, 0, 0, 64],
            );
            down_clone.lock().await.send(&t).await.unwrap();
            let (got, _) = peer.recv().await.unwrap();
            assert_eq!(got.data, t.data);
        });
    }

    #[test]
    fn pipeline_reattach_rejects_bad_shape_without_touching_state() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (near, _far) = tokio::io::duplex(64);
        let mut eng = PipelineEngine::new(
            StubRunner,
            None,
            StageTransport {
                upstream: None,
                downstream: Some(Arc::new(TokioMutex::new(ActivationClient::from_stream(
                    Box::new(near),
                )))),
            },
            rt.handle().clone(),
            0,
            2,
            None,
        );
        eng.peer_disconnected = true; // sentinel: must survive a rejected call
                                      // Replacing nothing.
        assert!(matches!(
            eng.reattach_streams(cascadia_engine::StreamLinks::default()),
            Err(EngineError::PeerRejected(_))
        ));
        // An upstream this head lacks.
        assert!(matches!(
            eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(tokio::io::duplex(64).0)),
                None,
            )),
            Err(EngineError::PeerRejected(_))
        ));
        // An EP worker link a plain pipeline stage does not have.
        assert!(matches!(
            eng.reattach_streams(cascadia_engine::StreamLinks::ep_workers(vec![Some(
                Box::new(tokio::io::duplex(64).0)
            )])),
            Err(EngineError::PeerRejected(_))
        ));
        assert!(
            eng.peer_disconnected,
            "a rejected reattach must leave engine state untouched"
        );
    }

    /// The EP driver is a single-stage `PipelineEngine` whose `ep_links` is a
    /// clone of the same `ep_clients` Vec `EpClient::new` was handed at build.
    /// Re-attaching a worker link must reach the `ActivationClient` the EpClient
    /// dispatches through.
    #[test]
    fn ep_driver_reattach_reaches_the_arc_epclient_holds() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (near, far) = tokio::io::duplex(1 << 16);
        // One EP worker connection. The EpClient (held inside the inkling runner)
        // and the driver PipelineEngine's `ep_links` are BOTH clones of this same
        // Arc — exactly as `build()` wires them: EpClient::new(ep_clients.clone())
        // in `load`, ep_links = ep_clients.clone() in `build`.
        let worker0 = Arc::new(TokioMutex::new(ActivationClient::from_stream(Box::new(
            near,
        ))));
        let probe = Arc::clone(&worker0); // third clone, to drive I/O after the swap
        let ep = crate::inkling::ep::EpClient::new(
            vec![Arc::clone(&worker0)],
            rt.handle().clone(),
            8, // hidden
            1, // n_routed
            0, // n_shared
        );
        assert_eq!(ep.n_workers(), 1);
        let mut eng = PipelineEngine::new(
            StubRunner,
            None,
            StageTransport {
                upstream: None,
                downstream: None,
            },
            rt.handle().clone(),
            0, // the driver runs as a single stage
            1,
            None,
        )
        .with_ep_links(vec![worker0]); // moves the Arc; probe + ep keep clones
        eng.peer_disconnected = true;
        drop(far); // the dead worker link's far end (contract item 3)

        let (near2, far2) = tokio::io::duplex(1 << 16);
        eng.reattach_streams(cascadia_engine::StreamLinks::ep_workers(vec![Some(
            Box::new(near2),
        )]))
        .expect("ep-driver reattach of worker 0");

        assert!(!eng.peer_disconnected);
        assert!(
            Arc::ptr_eq(&probe, &eng.ep_links[0]),
            "the worker Arc must be swapped in place, never replaced"
        );
        // The swap reached the shared ActivationClient (the one the EpClient also
        // holds): drive the fresh stream through `probe` and read it on far2.
        rt.block_on(async {
            let mut peer = cascadia_transport::ActivationServer::from_stream(Box::new(far2));
            let t = cascadia_transport::Tensor::from_2d(
                cascadia_transport::DType::F32,
                1,
                2,
                vec![0, 0, 128, 63, 0, 0, 0, 64],
            );
            probe.lock().await.send(&t).await.unwrap();
            let (got, _) = peer.recv().await.unwrap();
            assert_eq!(got.data, t.data);
        });
        drop(ep); // keep the EpClient alive until here so the shared wiring is explicit
    }

    // ---- injected streams: dead-link latching + engine-level re-attach (#76) ----
    //
    // Weightless engines: `Runner::weightless_for_test` / `OvMoeRunner::
    // weightless_for_test` build runners with no compiled graphs, enough for
    // every path that never runs a forward (step latching, re-attach). Same
    // plain-#[test] + `Runtime::new()` pattern as the reattach tests above.

    /// A stream whose reads fail with an I/O kind the transport does not
    /// recognise as a dead link (an opaque p2p stream reporting peer death as
    /// `Other`). The injected handle normalizes that to `StreamFailed`.
    struct FailingStream;

    impl tokio::io::AsyncRead for FailingStream {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            _buf: &mut tokio::io::ReadBuf<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Err(std::io::Error::other("p2p link lost")))
        }
    }

    impl tokio::io::AsyncWrite for FailingStream {
        fn poll_write(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
            buf: &[u8],
        ) -> std::task::Poll<std::io::Result<usize>> {
            std::task::Poll::Ready(Ok(buf.len()))
        }
        fn poll_flush(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
        fn poll_shutdown(
            self: std::pin::Pin<&mut Self>,
            _cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<()>> {
            std::task::Poll::Ready(Ok(()))
        }
    }

    fn injected_server(s: cascadia_engine::ByteStream) -> Arc<TokioMutex<ActivationServer>> {
        Arc::new(TokioMutex::new(ActivationServer::from_stream(s)))
    }

    fn injected_client(s: cascadia_engine::ByteStream) -> Arc<TokioMutex<ActivationClient>> {
        Arc::new(TokioMutex::new(ActivationClient::from_stream(s)))
    }

    fn duplex() -> (tokio::io::DuplexStream, tokio::io::DuplexStream) {
        tokio::io::duplex(1 << 16)
    }

    /// The pipeline transport of rank `rank` of `total`, each link an injected
    /// duplex end. Returns the far ends (upstream, downstream) so the test
    /// controls when each link dies.
    fn injected_transport(
        rank: u32,
        total: u32,
    ) -> (
        StageTransport,
        Option<tokio::io::DuplexStream>,
        Option<tokio::io::DuplexStream>,
    ) {
        let (mut t, mut far_up, mut far_down) = (StageTransport::default(), None, None);
        if rank > 0 {
            let (near, far) = duplex();
            t.upstream = Some(injected_server(Box::new(near)));
            far_up = Some(far);
        }
        if rank + 1 < total {
            let (near, far) = duplex();
            t.downstream = Some(injected_client(Box::new(near)));
            far_down = Some(far);
        }
        (t, far_up, far_down)
    }

    fn sparse_engine(
        rt: &tokio::runtime::Runtime,
        transport: StageTransport,
        rank: u32,
        total: u32,
    ) -> SparseMoEEngine {
        SparseMoEEngine::new(
            Runner::weightless_for_test(),
            None,
            transport,
            rt.handle().clone(),
            rank,
            total,
            None,
            None,
            KvPrefixCache::new(0),
        )
    }

    fn ov_engine(
        rt: &tokio::runtime::Runtime,
        transport: StageTransport,
        rank: u32,
        total: u32,
    ) -> OvMoeEngine {
        OvMoeEngine::new(
            OvMoeRunner::weightless_for_test(2, 0),
            None,
            transport,
            rt.handle().clone(),
            rank,
            total,
            crate::ov_kv_cache::OvMoeKvPrefixCache::new(0),
            None,
        )
    }

    fn pipeline_engine(
        rt: &tokio::runtime::Runtime,
        transport: StageTransport,
        rank: u32,
        total: u32,
    ) -> PipelineEngine<StubRunner> {
        PipelineEngine::new(
            StubRunner,
            None,
            transport,
            rt.handle().clone(),
            rank,
            total,
            None,
        )
    }

    /// Every step on a dead upstream link must return a connection-fatal
    /// error, promptly. A stream-mode relay parks on that error; a later wake
    /// with the link still dead (a rejected re-attach bumps the generation)
    /// must park again rather than sleep `WORKER_BACKOFF` holding the engine
    /// lock and return `Ok(empty)` forever.
    fn assert_steps_fail_fast_and_fatal(
        mut step: impl FnMut() -> EngineResult<Vec<(TaskId, Chunk)>>,
    ) {
        for i in 0..3 {
            let t0 = Instant::now();
            let r = step();
            let took = t0.elapsed();
            assert!(
                matches!(&r, Err(e) if e.is_connection_fatal()),
                "step {i} on a dead upstream link must be connection-fatal, got {:?}",
                r.map(|v| v.len())
            );
            assert!(
                took < WORKER_BACKOFF,
                "step {i} must not back off while the link is latched dead (took {took:?})"
            );
        }
    }

    #[test]
    fn sparse_worker_keeps_failing_fast_after_upstream_eof() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, far_up, _far_down) = injected_transport(1, 2);
        let mut eng = sparse_engine(&rt, t, 1, 2);
        drop(far_up); // the head closed its end
        assert_steps_fail_fast_and_fatal(|| eng.step());
    }

    #[test]
    fn ov_moe_worker_keeps_failing_fast_after_upstream_eof() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, far_up, _far_down) = injected_transport(1, 2);
        let mut eng = ov_engine(&rt, t, 1, 2);
        drop(far_up);
        assert_steps_fail_fast_and_fatal(|| eng.step());
    }

    #[test]
    fn pipeline_worker_keeps_failing_fast_after_upstream_eof() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, far_up, _far_down) = injected_transport(1, 2);
        let mut eng = pipeline_engine(&rt, t, 1, 2);
        drop(far_up);
        assert_steps_fail_fast_and_fatal(|| eng.step());
    }

    /// An injected upstream that fails without a clean EOF (the transport
    /// normalizes the error to `StreamFailed` and drops the stream, so every
    /// later recv is `NotConnected`) is just as dead: the worker must latch it
    /// and park, not warn-and-retry forever.
    #[test]
    fn workers_latch_a_failed_injected_upstream() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let upstream = || StageTransport {
            upstream: Some(injected_server(Box::new(FailingStream))),
            downstream: None,
        };
        let mut sparse = sparse_engine(&rt, upstream(), 1, 2);
        assert_steps_fail_fast_and_fatal(|| sparse.step());
        let mut ov = ov_engine(&rt, upstream(), 1, 2);
        assert_steps_fail_fast_and_fatal(|| ov.step());
        let mut pipe = pipeline_engine(&rt, upstream(), 1, 2);
        assert_steps_fail_fast_and_fatal(|| pipe.step());
    }

    /// An injected upstream arrives connected, so `NotConnected` on it before
    /// any frame is a dropped link, not a previous rank that has yet to dial
    /// in (the TCP case `worker_recv_failure_is_fatal` waits out).
    #[test]
    fn pipeline_worker_latches_an_injected_upstream_dropped_before_any_frame() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, _far_up, _far_down) = injected_transport(1, 2);
        let up = t.upstream.clone().unwrap();
        rt.block_on(async { up.lock().await.close().await });
        let mut eng = pipeline_engine(&rt, t, 1, 2);
        assert!(eng.upstream_seen);
        assert_steps_fail_fast_and_fatal(|| eng.step());

        // A re-attach hands over a connected upstream too.
        let (t, _far_up, _far_down) = injected_transport(1, 2);
        let mut eng = pipeline_engine(&rt, t, 1, 2);
        eng.upstream_seen = false;
        let (fresh, _fresh_far) = duplex();
        eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(fresh)),
            None,
        ))
        .unwrap();
        assert!(eng.upstream_seen);
    }

    /// A staged runner that can batch streams, so `enable_streams` reaches
    /// its link checks.
    struct StreamingStubRunner;
    impl StagedRunner for StreamingStubRunner {
        fn arch_name(&self) -> &'static str {
            "stub"
        }
        fn hidden_size(&self) -> usize {
            8
        }
        fn max_seq(&self) -> usize {
            32
        }
        fn eos_token_ids(&self) -> &[u32] {
            &[]
        }
        fn reset(&mut self) {}
        fn embed_token(&self, _token: u32) -> Vec<f32> {
            vec![0.0; 8]
        }
        fn forward_layers(
            &mut self,
            hidden: Vec<f32>,
            _pos: usize,
            _token: Option<u32>,
        ) -> Vec<f32> {
            hidden
        }
        fn head_logits(&self, _hidden: &[f32]) -> Vec<f32> {
            vec![0.0]
        }
        fn stream_capacity(&self) -> usize {
            4
        }
        fn configure_streams(&mut self, _n: usize) -> bool {
            true
        }
    }

    /// Multi-stream decode peeks its links and re-dials them over TCP, so it
    /// stays off on any injected link (pipeline or EP worker) and on when no
    /// link is injected.
    #[test]
    fn multi_stream_decode_stays_off_on_injected_links() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let streaming = |t: StageTransport, rank: u32, total: u32| {
            PipelineEngine::new(
                StreamingStubRunner,
                None,
                t,
                rt.handle().clone(),
                rank,
                total,
                None,
            )
        };
        let mut single = streaming(StageTransport::default(), 0, 1);
        assert_eq!(single.enable_streams(4), 4, "no injected link: on");

        for (rank, total) in [(0, 2), (1, 2), (1, 3)] {
            let (t, _far_up, _far_down) = injected_transport(rank, total);
            let mut eng = streaming(t, rank, total);
            assert_eq!(eng.enable_streams(4), 0, "rank {rank} of {total}");
            assert_eq!(eng.stream_cap, 0);
            assert!(
                eng.link_keeper.is_none(),
                "no TCP re-dial of an injected link"
            );
        }

        let (near, _far) = duplex();
        let mut driver = streaming(StageTransport::default(), 0, 1)
            .with_ep_links(vec![injected_client(Box::new(near))]);
        assert_eq!(driver.enable_streams(4), 0, "injected EP worker link");
    }

    /// A multi-stream engine's open streams are not part of the clean state a
    /// re-attach restores, so it refuses before touching anything.
    #[test]
    fn reattach_refuses_while_multi_stream_decode_is_on() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, _far_up, _far_down) = injected_transport(1, 2);
        let up = t.upstream.clone().unwrap();
        let mut eng = pipeline_engine(&rt, t, 1, 2);
        eng.stream_cap = 2;
        eng.peer_disconnected = true; // sentinel: must survive the refusal
        let (fresh, _fresh_far) = duplex();
        assert!(matches!(
            eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(fresh)),
                None,
            )),
            Err(EngineError::PeerRejected(_))
        ));
        assert!(eng.peer_disconnected);
        assert!(
            rt.block_on(async { up.lock().await.is_connected() }),
            "the upstream was not swapped"
        );
    }

    /// Asserts `far` sees EOF promptly: the near end was closed.
    fn assert_far_end_sees_eof(rt: &tokio::runtime::Runtime, far: &mut tokio::io::DuplexStream) {
        use tokio::io::AsyncReadExt;
        let mut buf = [0u8; 1];
        let n = rt
            .block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(5), far.read(&mut buf)).await
            })
            .expect("the latched worker must close this link, not leave it open")
            .unwrap();
        assert_eq!(n, 0, "EOF");
    }

    /// Asserts `far` sees NO EOF within a short window: the near end is open.
    fn assert_far_end_stays_open(rt: &tokio::runtime::Runtime, far: &mut tokio::io::DuplexStream) {
        use tokio::io::AsyncReadExt;
        let mut buf = [0u8; 1];
        let res = rt.block_on(async {
            tokio::time::timeout(std::time::Duration::from_millis(200), far.read(&mut buf)).await
        });
        assert!(res.is_err(), "the link must stay open, got {res:?}");
    }

    /// Stream mode: a worker whose UPSTREAM died latches but leaves its
    /// healthy downstream open (no cascade to the tail), so a re-attach that
    /// replaces only the upstream is accepted.
    #[test]
    fn a_dead_upstream_latch_leaves_the_downstream_open() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        for which in ["sparse", "ov_moe", "pipeline"] {
            let (t, far_up, far_down) = injected_transport(1, 3);
            let mut far_down = far_down.unwrap();
            let mut eng: Box<dyn Engine> = match which {
                "sparse" => Box::new(sparse_engine(&rt, t, 1, 3)),
                "ov_moe" => Box::new(ov_engine(&rt, t, 1, 3)),
                _ => Box::new(pipeline_engine(&rt, t, 1, 3)),
            };
            drop(far_up);
            assert!(eng.step().is_err(), "{which}: latched");
            assert_far_end_stays_open(&rt, &mut far_down);
            let (up, _up_far) = duplex();
            eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(up)),
                None,
            ))
            .unwrap_or_else(|e| panic!("{which}: keeping the healthy downstream: {e}"));
        }
    }

    /// Stream mode: a PROTOCOL latch (here a real one: a RestorePrefix for a
    /// key this rank does not hold, i.e. a diverged prefix cache) leaves the
    /// links healthy, so the worker closes them: both neighbours see EOF at
    /// once, and a re-attach that keeps the closed downstream is refused.
    #[test]
    fn a_protocol_latch_closes_the_workers_injected_links() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, far_up, far_down) = injected_transport(1, 3);
        let (far_up, mut far_down) = (far_up.unwrap(), far_down.unwrap());
        let mut eng = pipeline_engine(&rt, t, 1, 3);
        let head = TokioMutex::new(ActivationClient::from_stream(Box::new(far_up)));
        rt.block_on(crate::dist::send_restore_prefix(&head, 42))
            .unwrap();
        assert!(eng.step().is_err(), "a restore miss latches the worker");
        assert!(eng.peer_disconnected);
        assert_far_end_sees_eof(&rt, &mut far_down);
        let up_eof = rt.block_on(async {
            tokio::time::timeout(
                std::time::Duration::from_secs(5),
                head.lock().await.recv_raw(1),
            )
            .await
        });
        assert!(
            matches!(
                up_eof,
                Ok(Err(cascadia_transport::TransportError::SocketClosed))
            ),
            "the upstream peer sees EOF, got {up_eof:?}"
        );
        // Keeping the closed downstream is refused, nothing swapped.
        let (up, _up_far) = duplex();
        let res = eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up)),
            None,
        ));
        assert!(
            matches!(&res, Err(EngineError::PeerRejected(m)) if m.contains("kept downstream link is dead")),
            "got {res:?}"
        );
        assert!(eng.peer_disconnected, "a rejected reattach touches nothing");
        let (up, _up_far) = duplex();
        let (down, _down_far) = duplex();
        eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up)),
            Some(Box::new(down)),
        ))
        .unwrap();
        assert!(!eng.peer_disconnected);
    }

    /// An unknown frame kind on an injected worker's live upstream is not
    /// retried: the rest of the frame would be read as a header, so (as over
    /// TCP since #187) `classify_worker_recv` takes it as a lost link. The
    /// upstream is still live, so this is a protocol latch: the worker closes
    /// both injected links (each neighbour sees EOF), and every step returns
    /// connection-fatal `NotConnected`, promptly, until a re-attach of both.
    #[test]
    fn an_unknown_frame_kind_latches_an_injected_worker_and_closes_its_links() {
        use tokio::io::AsyncWriteExt;
        let rt = tokio::runtime::Runtime::new().unwrap();
        let check = |eng: &mut dyn Engine,
                     mut far_up: tokio::io::DuplexStream,
                     mut far_down: tokio::io::DuplexStream,
                     which: &str| {
            rt.block_on(async {
                far_up
                    .write_all(&0xDEAD_BEEFu32.to_be_bytes())
                    .await
                    .unwrap();
                far_up.flush().await.unwrap();
            });
            let first = eng.step();
            assert!(
                matches!(first, Err(EngineError::NotConnected)),
                "{which}: an unknown kind latches the worker, got {:?}",
                first.map(|v| v.len())
            );
            assert_far_end_sees_eof(&rt, &mut far_down);
            assert_far_end_sees_eof(&rt, &mut far_up);
            assert_steps_fail_fast_and_fatal(|| eng.step());
            let (up, _up_far) = duplex();
            let (down, _down_far) = duplex();
            eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(up)),
                Some(Box::new(down)),
            ))
            .unwrap_or_else(|e| panic!("{which}: re-attach of both links: {e}"));
        };
        let (t, up, down) = injected_transport(1, 3);
        let mut sparse = sparse_engine(&rt, t, 1, 3);
        check(&mut sparse, up.unwrap(), down.unwrap(), "sparse");
        assert!(
            !sparse.peer_disconnected,
            "sparse: re-attach clears the latch"
        );
        let (t, up, down) = injected_transport(1, 3);
        let mut ov = ov_engine(&rt, t, 1, 3);
        check(&mut ov, up.unwrap(), down.unwrap(), "ov");
        assert!(!ov.peer_disconnected, "ov: re-attach clears the latch");
        let (t, up, down) = injected_transport(1, 3);
        let mut pipe = pipeline_engine(&rt, t, 1, 3);
        check(&mut pipe, up.unwrap(), down.unwrap(), "pipeline");
        assert!(
            !pipe.peer_disconnected,
            "pipeline: re-attach clears the latch"
        );
    }

    /// An EP driver may keep a worker's link only while it is live.
    #[test]
    fn keeping_a_dead_ep_worker_link_is_rejected() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (live, _live_far) = duplex();
        let (dead, _dead_far) = duplex();
        let dead = injected_client(Box::new(dead));
        rt.block_on(async { dead.lock().await.close().await });
        let mut eng = PipelineEngine::new(
            StubRunner,
            None,
            StageTransport::default(),
            rt.handle().clone(),
            0,
            1,
            None,
        )
        .with_ep_links(vec![injected_client(Box::new(live)), dead]);
        let (fresh, _fresh_far) = duplex();
        let res = eng.reattach_streams(cascadia_engine::StreamLinks::ep_workers(vec![
            Some(Box::new(fresh)),
            None,
        ]));
        assert!(
            matches!(&res, Err(EngineError::PeerRejected(m)) if m.contains("ep_workers[1]")),
            "got {res:?}"
        );
        let (a, _af) = duplex();
        let (b, _bf) = duplex();
        eng.reattach_streams(cascadia_engine::StreamLinks::ep_workers(vec![
            Some(Box::new(a)),
            Some(Box::new(b)),
        ]))
        .unwrap();
    }

    /// TCP/UDS links are never closed by the latch hook (a TCP worker exits
    /// and is rebuilt instead).
    #[test]
    fn closing_on_latch_leaves_tcp_links_alone() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let t = StageTransport {
            upstream: None,
            downstream: Some(Arc::new(TokioMutex::new(ActivationClient::new(
                "127.0.0.1",
                1,
            )))),
        };
        assert_eq!(t.close_injected_links(rt.handle()), 0);
    }

    /// Reads one 4-byte frame kind off `far` after `send` pushes it through
    /// `near`, proving `near` is live on the stream whose far end is `far`.
    fn assert_client_reaches(
        rt: &tokio::runtime::Runtime,
        near: &Arc<TokioMutex<ActivationClient>>,
        far: tokio::io::DuplexStream,
    ) {
        rt.block_on(async {
            near.lock()
                .await
                .send_raw(&(FrameKind::Reset as u32).to_be_bytes())
                .await
                .unwrap();
            let mut peer = ActivationServer::from_stream(Box::new(far));
            let kb = peer.recv_raw(4).await.unwrap();
            assert_eq!(
                u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]),
                FrameKind::Reset as u32
            );
        });
    }

    /// Same as [`assert_client_reaches`] in the other direction.
    fn assert_server_reaches(
        rt: &tokio::runtime::Runtime,
        near: &Arc<TokioMutex<ActivationServer>>,
        far: tokio::io::DuplexStream,
    ) {
        rt.block_on(async {
            let mut peer = ActivationClient::from_stream(Box::new(far));
            peer.send_raw(&(FrameKind::Reset as u32).to_be_bytes())
                .await
                .unwrap();
            let kb = near.lock().await.recv_raw(4).await.unwrap();
            assert_eq!(
                u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]),
                FrameKind::Reset as u32
            );
        });
    }

    fn sparse_active(down: Arc<TokioMutex<ActivationClient>>) -> SparseActive {
        SparseActive {
            id: "t".into(),
            downstream: down,
            cfg: crate::sampling::SamplingConfig::default(),
            eos: Vec::new(),
            max_new: 4,
            started: Instant::now(),
            history: vec![1, 2],
            generated: vec![2],
            emitted: 0,
            resume_seed_len: 0,
            seam_check: None,
            next: 3,
            prompt_ids: vec![1],
            tenant: String::new(),
            grammar: None,
            grammar_finished: false,
            best_effort: BestEffort::default(),
        }
    }

    fn ov_active(down: Arc<TokioMutex<ActivationClient>>) -> OvMoeActive {
        OvMoeActive {
            id: "t".into(),
            downstream: down,
            cfg: crate::sampling::SamplingConfig::default(),
            eos: Vec::new(),
            max_new: 4,
            started: Instant::now(),
            generated: vec![2],
            emitted: 0,
            resume_seed_len: 0,
            seam_check: None,
            next: 3,
            pos: 2,
            prompt_ids: vec![1],
            tenant: String::new(),
            grammar: None,
            grammar_finished: false,
            best_effort: BestEffort::default(),
        }
    }

    /// Head: the downstream is swapped inside the Arc the in-flight request
    /// held, and the engine returns to a clean between-requests state (no
    /// active request, KV reset, latches cleared).
    #[test]
    fn sparse_head_reattach_swaps_in_place_and_resets() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, _, far_down) = injected_transport(0, 2);
        let mut eng = sparse_engine(&rt, t, 0, 2);
        let down = Arc::clone(eng.transport.downstream.as_ref().unwrap());
        eng.active = Some(sparse_active(Arc::clone(&down)));
        eng.runner.push_dirty_kv_layer_for_test(5);
        eng.peer_disconnected = true;
        drop(far_down);

        let (near2, far2) = duplex();
        eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            None,
            Some(Box::new(near2)),
        ))
        .expect("head downstream reattach");

        assert!(eng.active.is_none(), "the in-flight request is dropped");
        assert_eq!(eng.runner.kv_past_seq_lens(), vec![0], "KV reset");
        assert!(!eng.peer_disconnected);
        assert!(Arc::ptr_eq(
            &down,
            eng.transport.downstream.as_ref().unwrap()
        ));
        assert_client_reaches(&rt, &down, far2);
    }

    /// Relay: keeping the upstream is rejected (the relay rule) without
    /// touching anything; replacing both links swaps both in place and resets.
    #[test]
    fn sparse_relay_reattach_enforces_the_relay_rule() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, _far_up, _far_down) = injected_transport(1, 3);
        let mut eng = sparse_engine(&rt, t, 1, 3);
        let up = Arc::clone(eng.transport.upstream.as_ref().unwrap());
        let down = Arc::clone(eng.transport.downstream.as_ref().unwrap());
        eng.runner.push_dirty_kv_layer_for_test(5);
        eng.peer_disconnected = true;

        for links in [
            cascadia_engine::StreamLinks::default(),
            cascadia_engine::StreamLinks::pipeline(None, Some(Box::new(duplex().0))),
            cascadia_engine::StreamLinks::ep_driver(Box::new(duplex().0)),
        ] {
            assert!(matches!(
                eng.reattach_streams(links),
                Err(EngineError::PeerRejected(_))
            ));
        }
        assert!(eng.peer_disconnected, "a rejected reattach touches nothing");
        assert_eq!(eng.runner.kv_past_seq_lens(), vec![5]);

        let ((up2, far_up2), (down2, far_down2)) = (duplex(), duplex());
        eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up2)),
            Some(Box::new(down2)),
        ))
        .expect("relay replaces both links");
        assert!(!eng.peer_disconnected);
        assert_eq!(eng.runner.kv_past_seq_lens(), vec![0]);
        assert!(Arc::ptr_eq(&up, eng.transport.upstream.as_ref().unwrap()));
        assert!(Arc::ptr_eq(
            &down,
            eng.transport.downstream.as_ref().unwrap()
        ));
        assert_server_reaches(&rt, &up, far_up2);
        assert_client_reaches(&rt, &down, far_down2);
        // Back on a live link: a step blocks on the next frame instead of
        // failing, so drive one Reset through it.
        assert_steps_resume_after_reattach(&rt, &mut eng);
    }

    /// After a successful re-attach the latched worker serves frames again:
    /// a Reset on the fresh upstream is consumed and relayed downstream.
    fn assert_steps_resume_after_reattach(rt: &tokio::runtime::Runtime, eng: &mut SparseMoEEngine) {
        let ((up3, far_up3), (down3, far_down3)) = (duplex(), duplex());
        eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up3)),
            Some(Box::new(down3)),
        ))
        .expect("second reattach");
        rt.block_on(async {
            let mut head = ActivationClient::from_stream(Box::new(far_up3));
            head.send_raw(&(FrameKind::Reset as u32).to_be_bytes())
                .await
                .unwrap();
        });
        assert!(eng.step().is_ok(), "a live link serves the frame");
        rt.block_on(async {
            let mut tail = ActivationServer::from_stream(Box::new(far_down3));
            let kb = tail.recv_raw(4).await.unwrap();
            assert_eq!(
                u32::from_be_bytes([kb[0], kb[1], kb[2], kb[3]]),
                FrameKind::Reset as u32
            );
        });
    }

    #[test]
    fn ov_moe_head_reattach_swaps_in_place_and_resets() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, _, far_down) = injected_transport(0, 2);
        let mut eng = OvMoeEngine::new(
            OvMoeRunner::weightless_for_test(2, 5),
            None,
            t,
            rt.handle().clone(),
            0,
            2,
            crate::ov_kv_cache::OvMoeKvPrefixCache::new(0),
            None,
        );
        let down = Arc::clone(eng.transport.downstream.as_ref().unwrap());
        eng.active_ov = Some(ov_active(Arc::clone(&down)));
        eng.peer_disconnected = true;
        drop(far_down);

        let (near2, far2) = duplex();
        eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            None,
            Some(Box::new(near2)),
        ))
        .expect("head downstream reattach");

        assert!(eng.active_ov.is_none(), "the in-flight request is dropped");
        assert_eq!(eng.runner.kv_past_seq_len(), 0, "KV reset");
        assert!(!eng.peer_disconnected);
        assert!(Arc::ptr_eq(
            &down,
            eng.transport.downstream.as_ref().unwrap()
        ));
        assert_client_reaches(&rt, &down, far2);
    }

    #[test]
    fn ov_moe_relay_reattach_enforces_the_relay_rule() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, _far_up, _far_down) = injected_transport(1, 3);
        let mut eng = OvMoeEngine::new(
            OvMoeRunner::weightless_for_test(2, 5),
            None,
            t,
            rt.handle().clone(),
            1,
            3,
            crate::ov_kv_cache::OvMoeKvPrefixCache::new(0),
            None,
        );
        let up = Arc::clone(eng.transport.upstream.as_ref().unwrap());
        let down = Arc::clone(eng.transport.downstream.as_ref().unwrap());
        eng.peer_disconnected = true;

        for links in [
            cascadia_engine::StreamLinks::default(),
            cascadia_engine::StreamLinks::pipeline(None, Some(Box::new(duplex().0))),
            cascadia_engine::StreamLinks::ep_workers(vec![Some(Box::new(duplex().0))]),
        ] {
            assert!(matches!(
                eng.reattach_streams(links),
                Err(EngineError::PeerRejected(_))
            ));
        }
        assert!(eng.peer_disconnected, "a rejected reattach touches nothing");
        assert_eq!(eng.runner.kv_past_seq_len(), 5);

        let ((up2, far_up2), (down2, far_down2)) = (duplex(), duplex());
        eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(up2)),
            Some(Box::new(down2)),
        ))
        .expect("relay replaces both links");
        assert!(!eng.peer_disconnected);
        assert_eq!(eng.runner.kv_past_seq_len(), 0);
        assert!(Arc::ptr_eq(&up, eng.transport.upstream.as_ref().unwrap()));
        assert!(Arc::ptr_eq(
            &down,
            eng.transport.downstream.as_ref().unwrap()
        ));
        assert_server_reaches(&rt, &up, far_up2);
        assert_client_reaches(&rt, &down, far_down2);
    }

    /// The PipelineEngine prefix-cache latch: `prefix_index` lives on the head
    /// and is cleared only by the head's own re-attach. A middle stage cannot
    /// re-attach its downstream alone — the relay rule forces it to replace
    /// its upstream too, whose far end is the next stage up, and so on until
    /// the head re-attaches and clears its index.
    #[test]
    fn pipeline_relay_reattach_without_its_upstream_is_rejected() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, _far_up, _far_down) = injected_transport(1, 3);
        let mut eng = pipeline_engine(&rt, t, 1, 3);
        eng.peer_disconnected = true;
        let r = eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            None,
            Some(Box::new(duplex().0)),
        ));
        assert!(
            matches!(&r, Err(EngineError::PeerRejected(m)) if m.contains("upstream")),
            "a middle stage keeping its upstream must be rejected, got {r:?}"
        );
        assert!(eng.peer_disconnected, "a rejected reattach touches nothing");
        eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
            Some(Box::new(duplex().0)),
            Some(Box::new(duplex().0)),
        ))
        .expect("replacing both links is accepted");
        assert!(!eng.peer_disconnected);
    }

    /// A TCP worker whose upstream socket the transport dropped (a frame idle
    /// ceiling, a reset, a mid-frame stall) latches it, but since #187 it
    /// re-links in place instead of exiting: it keeps its listener and waits
    /// for the previous rank to dial in again, and `step()` never returns a
    /// connection-fatal error for the lost socket (an embedded stage has no
    /// supervisor). A started-but-unaccepted server is that state (listener
    /// bound, no client), so every recv is `NotConnected`. Before any frame
    /// arrived that only means the previous rank has not dialed in yet, and
    /// the worker waits. (An injected upstream is the opposite case: see
    /// `workers_latch_a_failed_injected_upstream`.)
    #[test]
    fn tcp_workers_latch_a_dropped_upstream_socket() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let upstream = || {
            let mut srv = ActivationServer::new("127.0.0.1", 0);
            rt.block_on(srv.start()).expect("bind");
            StageTransport {
                upstream: Some(Arc::new(TokioMutex::new(srv))),
                downstream: None,
            }
        };
        fn waits(r: EngineResult<Vec<(TaskId, Chunk)>>, what: &str) {
            assert!(
                matches!(&r, Ok(v) if v.is_empty()),
                "{what}: a TCP worker waits for a dial, never fails the relay, got {:?}",
                r.map(|v| v.len())
            );
        }
        let mut sparse = sparse_engine(&rt, upstream(), 1, 2);
        waits(sparse.step(), "sparse before any frame");
        sparse.upstream_seen = true; // the link carried frames, then dropped
        waits(sparse.step(), "sparse latch");
        assert!(
            sparse.peer_disconnected,
            "sparse latches the dropped socket"
        );
        waits(sparse.step(), "sparse re-accept");

        let mut ov = ov_engine(&rt, upstream(), 1, 2);
        waits(ov.step(), "ov before any frame");
        ov.upstream_seen = true;
        waits(ov.step(), "ov latch");
        assert!(ov.peer_disconnected, "ov latches the dropped socket");
        waits(ov.step(), "ov re-accept");

        let mut pipe = pipeline_engine(&rt, upstream(), 1, 2);
        waits(pipe.step(), "pipeline before any frame");
        assert!(!pipe.peer_disconnected);
        pipe.upstream_seen = true;
        waits(pipe.step(), "pipeline latch");
        assert!(
            pipe.peer_disconnected,
            "pipeline latches the dropped socket"
        );
        waits(pipe.step(), "pipeline re-accept");
    }

    /// The mask state belongs to one connection: a re-attach that replaces
    /// the upstream forgets the last mask decoded from it and the late ack
    /// owed to it; one that replaces the downstream forgets the evidence, the
    /// latch, the late probe answer owed, a middle's evidence from below and
    /// the last mask sent. A kept downstream keeps all of it. Every stage
    /// engine of the crate, as a relay.
    #[test]
    fn reattach_forgets_the_mask_state_of_a_replaced_link() {
        macro_rules! check {
            ($eng:expr) => {{
                let eng = &mut $eng;
                let mut cols = crate::dist::MaskCols::new(1, 2);
                cols.set(0, 1, &[1, 2]);
                macro_rules! soil {
                    () => {{
                        eng.mask_recv.resolve(cols.clone());
                        crate::dist::note_stale_ack(
                            Some(&eng.mid_late),
                            crate::dist::MASK_ACK,
                            &[1],
                        );
                        eng.mid_late.note_below_masks();
                        eng.mask_send.record_for_tests(&[3, 4]);
                        eng.mask_evidence = true;
                        eng.stage_masks.latch.set();
                        eng.owed_late
                            .owe_until(Instant::now() + Duration::from_secs(60));
                        eng.owed_late.note(crate::dist::MASK_ACK, &[1]);
                    }};
                }
                soil!();
                eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
                    Some(Box::new(duplex().0)),
                    None,
                ))
                .expect("a relay may keep its live downstream");
                assert!(
                    eng.mask_recv.resolve(cols.to_repeat()).is_repeat(),
                    "no mask decoded on the fresh upstream"
                );
                assert!(
                    !eng.mid_late.take_owed(),
                    "nothing owed to the fresh upstream"
                );
                assert!(
                    eng.mid_late.below_masks(),
                    "the kept downstream keeps its evidence"
                );
                assert!(
                    !eng.mask_send.is_empty(),
                    "the kept downstream's peer keeps its mask"
                );
                assert!(eng.mask_evidence);
                assert!(eng.stage_masks.latch.refuses());
                assert!(eng.owed_late.is_owed());
                assert!(
                    eng.owed_late.has_acked(),
                    "the kept link's late answer stays"
                );

                soil!();
                eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
                    Some(Box::new(duplex().0)),
                    Some(Box::new(duplex().0)),
                ))
                .expect("a relay replacing both links re-attaches");
                assert!(
                    !eng.mid_late.below_masks(),
                    "the fresh chain below proved nothing"
                );
                assert!(
                    eng.mask_send.is_empty(),
                    "the fresh peer has no mask to repeat"
                );
                assert!(!eng.mask_evidence);
                assert!(
                    !eng.stage_masks.latch.refuses(),
                    "the old peer's latch is gone"
                );
                assert!(
                    !eng.owed_late.is_owed(),
                    "the fresh link owes no late answer"
                );
                assert!(
                    !eng.owed_late.has_acked(),
                    "the old peer's late answer proves nothing about the fresh one"
                );

                // A latch a stage set by closing the link at the probe is about
                // its build, not the connection: like a re-dial, a re-attach
                // keeps it for its time (`MaskLatch::forget_link`).
                eng.stage_masks.latch.set_probe_closed();
                eng.reattach_streams(cascadia_engine::StreamLinks::pipeline(
                    Some(Box::new(duplex().0)),
                    Some(Box::new(duplex().0)),
                ))
                .expect("a relay replacing both links re-attaches");
                assert!(
                    eng.stage_masks.latch.refuses(),
                    "a probe-closed latch outlives the re-attach"
                );
            }};
        }
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (t, _far_up, _far_down) = injected_transport(1, 3);
        check!(sparse_engine(&rt, t, 1, 3));
        let (t, _far_up, _far_down) = injected_transport(1, 3);
        check!(ov_engine(&rt, t, 1, 3));
        let (t, _far_up, _far_down) = injected_transport(1, 3);
        check!(pipeline_engine(&rt, t, 1, 3));
    }

    /// A slice the plane parked for the dead session must not survive a
    /// re-attach: it has no epoch the fresh session will ask for, and applying
    /// it would warm the new session with the old one's KV. Both engines that
    /// hold a mailbox discard it (`PipelineEngine` has none).
    #[cfg(feature = "kv_coord")]
    #[test]
    fn reattach_discards_a_parked_kv_slice() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let park = |mailbox: &cascadia_engine::kv_handoff::KvHandoffMailbox| {
            let snap = crate::ov_kv_cache::OvMoeKvSnapshot {
                past_seq_len: 0,
                layers: Vec::new(),
            };
            let (m, pl) =
                crate::ov_kv_coordination::ov_snapshot_to_wire(&[1, 2], &snap, "peer", 7, 0xE0);
            mailbox.put(0xE0, m, pl);
        };
        let both = || {
            cascadia_engine::StreamLinks::pipeline(
                Some(Box::new(duplex().0)),
                Some(Box::new(duplex().0)),
            )
        };

        let (t, _far_up, _far_down) = injected_transport(1, 3);
        let mut sparse = sparse_engine(&rt, t, 1, 3);
        park(&sparse.kv_handoff_mailbox);
        // A rejected re-attach touches nothing, the parked slice included.
        assert!(sparse
            .reattach_streams(cascadia_engine::StreamLinks::pipeline(
                None,
                Some(Box::new(duplex().0))
            ))
            .is_err());
        assert!(sparse.kv_handoff_mailbox.discard_any(), "kept on reject");
        park(&sparse.kv_handoff_mailbox);
        sparse.reattach_streams(both()).expect("sparse reattach");
        assert!(
            !sparse.kv_handoff_mailbox.discard_any(),
            "SparseMoE re-attach must discard the parked slice"
        );

        let (t, _far_up, _far_down) = injected_transport(1, 3);
        let mut ov = ov_engine(&rt, t, 1, 3);
        park(&ov.kv_handoff_mailbox);
        ov.reattach_streams(both()).expect("ov reattach");
        assert!(
            !ov.kv_handoff_mailbox.discard_any(),
            "OvMoe re-attach must discard the parked slice"
        );
    }

    /// Synthetic stage for the prefix-cache tests: its state is a running hash
    /// of every row it has forwarded (like recurrent state, it depends on the
    /// whole history), so a wrong restore changes the sampled tokens. Its slice
    /// cache is an insertion-order LRU (no refresh on restore), like the real
    /// ranks', and is shared with the test so it can check the key order.
    /// `(key, (pos, acc))` per cached state, oldest first.
    type HashCache = Arc<std::sync::Mutex<Vec<(u64, (usize, u64))>>>;

    struct HashRunner {
        acc: u64,
        pos: usize,
        cap: usize,
        cache: HashCache,
        /// `(base, rows)` of every batched-prefill call (rank 0 reads it).
        batches: Arc<std::sync::Mutex<Vec<(usize, usize)>>>,
        opts: HashOpts,
        /// Rank 0's downstream link, which `HashOpts::cut_link` closes.
        link: Option<(Arc<TokioMutex<ActivationClient>>, tokio::runtime::Handle)>,
    }

    /// Where rank 0 closes its downstream link, once, so that the next frame
    /// send fails.
    #[derive(Clone, Copy)]
    enum CutLink {
        /// After rank 0 restores this key, before `send_restore_prefix`.
        Restore(u64),
        /// After rank 0 caches this key, before `send_cache_prefix`.
        Cache(u64),
    }

    /// Behaviour switches for [`HashRunner`] (the same on every rank, except
    /// `lose_key`, which only rank 1 applies).
    #[derive(Clone, Copy)]
    struct HashOpts {
        /// The `save_prompt_end_prefix` hook (qwen4: true, glm5: false).
        prompt_end: bool,
        /// Move a restored key to MRU, like the old qwen4 take+reinsert.
        refresh_on_restore: bool,
        /// Rank 1 ignores the `CachePrefix` for this key, as if the frame was
        /// lost on the wire.
        lose_key: Option<u64>,
        /// The `max_prefix_tokens` hook (qwen4: 65,536, glm5: none).
        max_prefix: Option<usize>,
        /// Rank 0 closes its downstream link once at this point.
        cut_link: Option<CutLink>,
        /// The runner panics once in a batched forward from this base.
        panic_at_base: Option<usize>,
    }

    const QWEN_LIKE: HashOpts = HashOpts {
        prompt_end: true,
        refresh_on_restore: false,
        lose_key: None,
        max_prefix: None,
        cut_link: None,
        panic_at_base: None,
    };

    const HASH_VOCAB: usize = 16;

    impl HashRunner {
        fn new(cap: usize, opts: HashOpts) -> Self {
            Self {
                acc: 0,
                pos: 0,
                cap,
                cache: Default::default(),
                batches: Default::default(),
                opts,
                link: None,
            }
        }

        /// Close rank 0's downstream link once when `at` is the cut point.
        fn cut_link_at(&mut self, at: fn(CutLink) -> Option<u64>, key: u64) {
            let Some((link, handle)) = &self.link else {
                return;
            };
            if self.opts.cut_link.and_then(at) == Some(key) {
                self.opts.cut_link = None;
                cascadia_runner::run_async(handle, async { link.lock().await.close().await });
            }
        }
    }

    impl StagedRunner for HashRunner {
        fn arch_name(&self) -> &'static str {
            "hash"
        }
        fn hidden_size(&self) -> usize {
            2
        }
        fn max_seq(&self) -> usize {
            64
        }
        fn eos_token_ids(&self) -> &[u32] {
            &[]
        }
        fn reset(&mut self) {
            self.acc = 0;
            self.pos = 0;
        }
        fn embed_token(&self, token: u32) -> Vec<f32> {
            vec![token as f32, 0.0]
        }
        fn forward_layers(
            &mut self,
            hidden: Vec<f32>,
            pos: usize,
            _token: Option<u32>,
        ) -> Vec<f32> {
            assert_eq!(pos, self.pos, "row forwarded at the wrong position");
            for v in [hidden[0] as u64, hidden[1] as u64, pos as u64] {
                self.acc = (self.acc ^ v).wrapping_mul(0x100000001b3);
            }
            self.pos += 1;
            vec![hidden[0], ((self.acc >> 20) % 997) as f32]
        }
        fn forward_layers_batch(&mut self, hidden: Vec<f32>, base: usize, rows: usize) -> Vec<f32> {
            self.batches.lock().unwrap().push((base, rows));
            if self.opts.panic_at_base == Some(base) {
                self.opts.panic_at_base = None;
                panic!("hash runner: injected forward panic at base {base}");
            }
            let mut out = Vec::with_capacity(hidden.len());
            for (r, h) in hidden.chunks(2).enumerate() {
                out.extend(self.forward_layers(h.to_vec(), base + r, None));
            }
            out
        }
        fn supports_batched_prefill(&self) -> bool {
            true
        }
        fn head_logits(&self, hidden: &[f32]) -> Vec<f32> {
            let mut logits = vec![0.0; HASH_VOCAB];
            logits[hidden[1] as usize % HASH_VOCAB] = 10.0;
            logits
        }
        fn prefix_cache_enabled(&self) -> bool {
            self.cap > 0
        }
        fn save_prompt_end_prefix(&self) -> bool {
            self.opts.prompt_end
        }
        fn max_prefix_tokens(&self) -> Option<usize> {
            self.opts.max_prefix
        }
        fn restore_prefix(&mut self, key: u64) -> Option<usize> {
            let mut cache = self.cache.lock().unwrap();
            let i = cache.iter().position(|(k, _)| *k == key)?;
            let (pos, acc) = cache[i].1;
            if self.opts.refresh_on_restore {
                let entry = cache.remove(i);
                cache.push(entry);
            }
            self.pos = pos;
            self.acc = acc;
            drop(cache);
            self.cut_link_at(
                |c| match c {
                    CutLink::Restore(k) => Some(k),
                    CutLink::Cache(_) => None,
                },
                key,
            );
            Some(pos)
        }
        fn cache_prefix(&mut self, key: u64) {
            self.cut_link_at(
                |c| match c {
                    CutLink::Cache(k) => Some(k),
                    CutLink::Restore(_) => None,
                },
                key,
            );
            if self.opts.lose_key == Some(key) {
                return;
            }
            let mut cache = self.cache.lock().unwrap();
            cache.retain(|(k, _)| *k != key);
            cache.push((key, (self.pos, self.acc)));
            while cache.len() > self.cap {
                cache.remove(0);
            }
        }
    }

    /// Tokenizer with words `w0`..`w15` mapped to ids 0..15, no special tokens.
    fn hash_tokenizer() -> Tokenizer {
        let vocab: Vec<String> = (0..HASH_VOCAB).map(|i| format!("\"w{i}\":{i}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],
                "normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},
                "post_processor":null,"decoder":null,
                "model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"w0"}}}}"#,
            vocab.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).expect("build tiny tokenizer")
    }

    struct TurnRun {
        /// Generated token ids per turn (empty for a turn that errored).
        outputs: Vec<Vec<i64>>,
        /// The error chunk's message per turn, `None` when the turn finished.
        errors: Vec<Option<String>>,
        /// Rank 0's `(base, rows)` batched-prefill calls per turn.
        batches: Vec<Vec<(usize, usize)>>,
        /// Rank 0's index keys, rank 0's slice-cache keys and rank 1's, in
        /// LRU order, after the last turn.
        index_keys: Vec<u64>,
        /// The tenant of each `index_keys` entry, same order.
        index_tenants: Vec<String>,
        /// The length of rank 0's index after each turn.
        index_lens: Vec<usize>,
        rank_keys: [Vec<u64>; 2],
    }

    /// Run `prompts` in order (greedy, 4 new tokens each) through a 2-rank
    /// loopback pipeline of `HashRunner`s with a prefix cache of `cap` slots.
    /// `follow_up(prev_prompt, prev_answer)` builds each prompt after the
    /// first (`prev_answer` is empty when the previous turn errored).
    async fn run_turns(
        cap: usize,
        opts: HashOpts,
        first: &str,
        follow_up: fn(&str, &[i64]) -> String,
        turns: usize,
    ) -> TurnRun {
        run_turns_as(cap, opts, first, follow_up, &vec![""; turns]).await
    }

    /// [`run_turns`] with turn `i` submitted as tenant `tenants[i]`.
    async fn run_turns_as(
        cap: usize,
        opts: HashOpts,
        first: &str,
        follow_up: impl Fn(&str, &[i64]) -> String + Send + 'static,
        tenants: &[&str],
    ) -> TurnRun {
        let tenants: Vec<String> = tenants.iter().map(|t| t.to_string()).collect();
        let handle = tokio::runtime::Handle::current();
        let (mut srv, port) = listening().await;
        let mut cli = ActivationClient::new("127.0.0.1", port);
        cli.connect().await.unwrap();
        srv.accept().await.unwrap();
        let up = Arc::new(TokioMutex::new(srv));
        let down = Arc::new(TokioMutex::new(cli));

        let mut r0 = HashRunner::new(
            cap,
            HashOpts {
                lose_key: None,
                ..opts
            },
        );
        r0.link = Some((down.clone(), handle.clone()));
        let r1 = HashRunner::new(cap, opts);
        let (batches0, cache0, cache1) = (r0.batches.clone(), r0.cache.clone(), r1.cache.clone());
        let mut e0 = PipelineEngine::new(
            r0,
            Some(hash_tokenizer()),
            StageTransport {
                upstream: None,
                downstream: Some(down.clone()),
            },
            handle.clone(),
            0,
            2,
            Some(cap),
        );
        let mut e1 = PipelineEngine::new(
            r1,
            None,
            StageTransport {
                upstream: Some(up),
                downstream: None,
            },
            handle.clone(),
            1,
            2,
            Some(cap),
        );
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_w = stop.clone();
        let worker = std::thread::spawn(move || {
            while !stop_w.load(std::sync::atomic::Ordering::Relaxed) {
                if e1.step().is_err() {
                    break;
                }
            }
        });

        let first = first.to_string();
        let (outputs, errors, batches, index, lens) = tokio::task::spawn_blocking(move || {
            let mut outputs: Vec<Vec<i64>> = Vec::new();
            let mut errors = Vec::new();
            let mut batches = Vec::new();
            let mut lens = Vec::new();
            let mut prompt = first;
            for (turn, tenant) in tenants.into_iter().enumerate() {
                if turn > 0 {
                    prompt = follow_up(&prompt, outputs.last().unwrap());
                }
                batches0.lock().unwrap().clear();
                let mut task = GenerationTask::new(format!("t{turn}"), prompt.clone());
                task.max_tokens = 4;
                task.temperature = 0.0;
                task.tenant = tenant;
                e0.submit(task).unwrap();
                let mut toks = Vec::new();
                let mut error = None;
                for _ in 0..50 {
                    let chunks = e0.step().expect("step");
                    let done = chunks.iter().any(|(_, c)| c.is_final || c.error.is_some());
                    for (_, c) in chunks {
                        if c.error.is_some() {
                            error = c.error;
                        } else if !c.is_final {
                            toks.push(c.token_id);
                        }
                    }
                    if done {
                        break;
                    }
                }
                if error.is_some() {
                    toks.clear();
                } else if opts.cut_link.is_none() {
                    // A cut link can end a turn early with a partial answer.
                    assert_eq!(toks.len(), 4, "turn {turn} did not finish");
                }
                outputs.push(toks);
                errors.push(error);
                batches.push(batches0.lock().unwrap().clone());
                lens.push(e0.prefix_index.len());
            }
            let index: Vec<(String, u64)> = e0
                .prefix_index
                .iter()
                .map(|((t, _), k)| (t.clone(), *k))
                .collect();
            (outputs, errors, batches, index, lens)
        })
        .await
        .unwrap();
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        // Closing rank 0's link ends the worker's blocking recv.
        down.lock().await.close().await;
        worker.join().unwrap();
        let keys = |c: &HashCache| {
            c.lock()
                .unwrap()
                .iter()
                .map(|(k, _)| *k)
                .collect::<Vec<_>>()
        };
        let (index_tenants, index_keys) = index.into_iter().unzip();
        TurnRun {
            outputs,
            errors,
            batches,
            index_keys,
            index_tenants,
            index_lens: lens,
            rank_keys: [keys(&cache0), keys(&cache1)],
        }
    }

    /// [`run_turns`] on one machine (`total == 1`, the `step_single_stage`
    /// path): same turns, same outputs. `rank_keys[1]` stays empty.
    async fn run_turns_single(
        cap: usize,
        opts: HashOpts,
        first: &str,
        follow_up: fn(&str, &[i64]) -> String,
        turns: usize,
    ) -> TurnRun {
        run_turns_single_as(cap, opts, first, follow_up, &vec![""; turns]).await
    }

    /// [`run_turns_single`] with turn `i` submitted as tenant `tenants[i]`.
    async fn run_turns_single_as(
        cap: usize,
        opts: HashOpts,
        first: &str,
        follow_up: impl Fn(&str, &[i64]) -> String + Send + 'static,
        tenants: &[&str],
    ) -> TurnRun {
        let r0 = HashRunner::new(cap, opts);
        let (batches0, cache0) = (r0.batches.clone(), r0.cache.clone());
        let mut e0 = PipelineEngine::new(
            r0,
            Some(hash_tokenizer()),
            StageTransport {
                upstream: None,
                downstream: None,
            },
            tokio::runtime::Handle::current(),
            0,
            1,
            Some(cap),
        );
        let mut outputs: Vec<Vec<i64>> = Vec::new();
        let mut errors = Vec::new();
        let mut batches = Vec::new();
        let mut index_lens = Vec::new();
        let mut prompt = first.to_string();
        for (turn, tenant) in tenants.iter().enumerate() {
            if turn > 0 {
                prompt = follow_up(&prompt, outputs.last().unwrap());
            }
            batches0.lock().unwrap().clear();
            let mut task = GenerationTask::new(format!("t{turn}"), prompt.clone());
            task.max_tokens = 4;
            task.temperature = 0.0;
            task.tenant = tenant.to_string();
            e0.submit(task).unwrap();
            let chunks = e0.step().expect("step");
            batches.push(batches0.lock().unwrap().clone());
            index_lens.push(e0.prefix_index.len());
            // Only a run with an injected panic may fail a turn.
            let error = chunks.iter().find_map(|(_, c)| c.error.clone());
            if error.is_some() && opts.panic_at_base.is_some() {
                outputs.push(Vec::new());
                errors.push(error);
                continue;
            }
            assert!(chunks.iter().all(|(_, c)| c.error.is_none()));
            assert!(chunks.last().is_some_and(|(_, c)| c.is_final));
            let toks: Vec<i64> = chunks
                .iter()
                .filter(|(_, c)| !c.is_final)
                .map(|(_, c)| c.token_id)
                .collect();
            assert_eq!(toks.len(), 4, "turn {turn} did not finish");
            outputs.push(toks);
            errors.push(None);
        }
        let index_keys = e0.prefix_index.iter().map(|(_, k)| *k).collect::<Vec<_>>();
        let index_tenants = e0
            .prefix_index
            .iter()
            .map(|((t, _), _)| t.clone())
            .collect();
        let rank0 = cache0.lock().unwrap().iter().map(|(k, _)| *k).collect();
        TurnRun {
            errors,
            outputs,
            batches,
            index_keys,
            index_tenants,
            index_lens,
            rank_keys: [rank0, Vec::new()],
        }
    }

    /// The next chat turn as a thinking template renders it: the earlier
    /// prompt, then something that is NOT the earlier answer (its first word
    /// differs from the answer's first token), then the new user message.
    fn rewritten_history(prev_prompt: &str, prev_answer: &[i64]) -> String {
        let other = (0..HASH_VOCAB as i64)
            .find(|t| *t != prev_answer[0])
            .unwrap();
        format!("{prev_prompt} w{other} w7 w8")
    }

    /// A chat follow-up whose prompt starts with the earlier prompt but not
    /// with the earlier answer reuses the prompt-end snapshot: rank 0 prefills
    /// only the new suffix, from exactly the earlier prompt's length, on every
    /// turn. The tokens equal a run with the cache off, and rank 0's index and
    /// both ranks' slice caches hold the same keys in the same LRU order.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_reuses_prompt_end_on_rewritten_follow_up() {
        let first = "w1 w2 w3 w4 w5";
        let on = run_turns(3, QWEN_LIKE, first, rewritten_history, 3).await;
        let off = run_turns(0, QWEN_LIKE, first, rewritten_history, 3).await;
        assert!(on.errors.iter().chain(&off.errors).all(Option::is_none));

        // Turn 1 is cold; turn 2 starts at turn 1's 5 prompt tokens, turn 3 at
        // turn 2's 8.
        assert_eq!(on.batches[0], vec![(0, 5)]);
        assert_eq!(
            on.batches[1],
            vec![(5, 3)],
            "turn 2 must reuse turn 1's prompt"
        );
        assert_eq!(
            on.batches[2],
            vec![(8, 3)],
            "turn 3 must reuse turn 2's prompt"
        );
        assert_eq!(off.batches[1], vec![(0, 8)], "cache off: full prefill");

        assert_eq!(
            on.outputs, off.outputs,
            "cache on must not change the tokens"
        );

        // 3 turns x 2 snapshots each, capped at 3; all three sides agree.
        assert_eq!(on.index_keys.len(), 3);
        assert_eq!(
            on.rank_keys[0], on.index_keys,
            "rank 0 slice cache vs index"
        );
        assert_eq!(
            on.rank_keys[1], on.index_keys,
            "rank 1 slice cache vs index"
        );
        assert!(off.index_keys.is_empty() && off.rank_keys.iter().all(Vec::is_empty));
    }

    /// The "slice caches == index" checks above can see a broken restore: a
    /// runner that moves a restored key to MRU (the old qwen4 take+reinsert)
    /// ends the same 3 turns with the ranks evicting a different key from the
    /// index. Keys: P1=0, P1A1=1, P2=2, P2A2=3, P3=4, P3A3=5; turns 2 and 3
    /// restore P1 and P2.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_refresh_on_restore_breaks_lockstep() {
        let refresh = HashOpts {
            refresh_on_restore: true,
            ..QWEN_LIKE
        };
        let run = run_turns(3, refresh, "w1 w2 w3 w4 w5", rewritten_history, 3).await;
        assert!(run.errors.iter().all(Option::is_none));
        assert_eq!(run.index_keys, vec![3, 4, 5], "index: P2A2, P3, P3A3");
        assert_eq!(
            run.rank_keys[0],
            vec![2, 4, 5],
            "ranks kept P2, dropped P2A2"
        );
        assert_eq!(run.rank_keys[1], vec![2, 4, 5]);
    }

    /// The next chat turn as glm5's template renders it: the earlier prompt,
    /// the earlier answer as generated, then the new user message.
    fn appended_history(prev_prompt: &str, prev_answer: &[i64]) -> String {
        let answer: Vec<String> = prev_answer.iter().map(|t| format!("w{t}")).collect();
        format!("{prev_prompt} {} w7 w8", answer.join(" "))
    }

    /// A runner whose `save_prompt_end_prefix` is false (glm5) saves only the
    /// prompt+answer state: one key per request, and the follow-up still
    /// reuses the prompt plus the 3 forwarded answer tokens.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_skips_prompt_end_when_runner_opts_out() {
        let glm_like = HashOpts {
            prompt_end: false,
            ..QWEN_LIKE
        };
        let run = run_turns(3, glm_like, "w1 w2 w3 w4 w5", appended_history, 2).await;
        assert!(run.errors.iter().all(Option::is_none));
        assert_eq!(run.index_keys, vec![0, 1], "one snapshot per request");
        assert_eq!(run.rank_keys[0], run.index_keys);
        assert_eq!(run.rank_keys[1], run.index_keys);
        assert_eq!(
            run.batches[1],
            vec![(8, 3)],
            "turn 2 reuses prompt + answer"
        );
    }

    /// Retry the same prompt after a failed turn, otherwise the rewritten
    /// follow-up.
    fn retry_or_rewritten(prev_prompt: &str, prev_answer: &[i64]) -> String {
        if prev_answer.is_empty() {
            prev_prompt.to_string()
        } else {
            rewritten_history(prev_prompt, prev_answer)
        }
    }

    /// Rank 1 never got turn 1's prompt-end key (P1 = key 0). Turn 2 hits it
    /// on rank 0, rank 1 misses the restore and drops its links, and turn 2
    /// fails. The failure clears rank 0's index, so the retry prefills in
    /// full and answers like a run with the cache off, instead of hitting the
    /// same key and failing until it is evicted. Afterwards the index (P2=2,
    /// P2A2=3) is again the newest end of both ranks' slice caches.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_failure_after_hit_forgets_the_index() {
        let first = "w1 w2 w3 w4 w5";
        let lossy = HashOpts {
            lose_key: Some(0),
            ..QWEN_LIKE
        };
        let run = run_turns(3, lossy, first, retry_or_rewritten, 3).await;
        let off = run_turns(0, QWEN_LIKE, first, rewritten_history, 2).await;

        assert!(run.errors[0].is_none(), "turn 1: {:?}", run.errors[0]);
        assert!(run.errors[1].is_some(), "turn 2 must fail on the lost key");
        assert!(run.errors[2].is_none(), "retry failed: {:?}", run.errors[2]);
        assert_eq!(run.batches[2], vec![(0, 8)], "retry prefills in full");
        assert_eq!(run.outputs[2], off.outputs[1]);
        assert_eq!(run.index_keys, vec![2, 3]);
        assert_eq!(run.rank_keys[0], vec![1, 2, 3]);
        assert_eq!(run.rank_keys[1], vec![1, 2, 3]);
    }

    /// Keys: P1=0, P1A1=1. Turn 2 hits P1, and the link fails at the
    /// `RestorePrefix` send. The failure clears rank 0's index, so the retry
    /// prefills in full and answers like a run with the cache off.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_restore_send_failure_forgets_the_index() {
        let first = "w1 w2 w3 w4 w5";
        let cut = HashOpts {
            cut_link: Some(CutLink::Restore(0)),
            ..QWEN_LIKE
        };
        let run = run_turns(3, cut, first, retry_or_rewritten, 3).await;
        let off = run_turns(0, QWEN_LIKE, first, rewritten_history, 2).await;

        assert!(run.errors[0].is_none(), "turn 1: {:?}", run.errors[0]);
        assert!(run.errors[1].is_some(), "turn 2 must fail at the restore");
        assert_eq!(run.index_lens[1], 0, "the failure clears the index");
        assert!(run.errors[2].is_none(), "retry failed: {:?}", run.errors[2]);
        assert_eq!(run.batches[2], vec![(0, 8)], "retry prefills in full");
        assert_eq!(run.outputs[2], off.outputs[1]);
    }

    /// The link fails at turn 1's prompt-end `CachePrefix` send (P1 = key 0),
    /// so rank 1 never gets P1. The failure clears rank 0's index. The
    /// follow-up prefills in full instead of a hit on P1 that rank 1 cannot
    /// restore.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_prompt_end_send_failure_forgets_the_index() {
        let first = "w1 w2 w3 w4 w5";
        let cut = HashOpts {
            cut_link: Some(CutLink::Cache(0)),
            ..QWEN_LIKE
        };
        let run = run_turns(3, cut, first, rewritten_history, 2).await;
        let off = run_turns(0, QWEN_LIKE, first, rewritten_history, 2).await;

        assert_eq!(run.index_lens[0], 0, "the failure clears the index");
        assert!(run.errors[1].is_none(), "turn 2: {:?}", run.errors[1]);
        assert_eq!(run.batches[1], vec![(0, 8)], "turn 2 prefills in full");
        assert_eq!(run.outputs[1], off.outputs[1]);
    }

    /// The link fails at turn 1's post-decode `CachePrefix` send (P1A1 =
    /// key 1). The turn still finishes, and the failure clears rank 0's
    /// index. The follow-up prefills in full and answers like a run with the
    /// cache off.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_post_decode_send_failure_forgets_the_index() {
        let first = "w1 w2 w3 w4 w5";
        let cut = HashOpts {
            cut_link: Some(CutLink::Cache(1)),
            ..QWEN_LIKE
        };
        let run = run_turns(3, cut, first, rewritten_history, 2).await;
        let off = run_turns(0, QWEN_LIKE, first, rewritten_history, 2).await;

        assert!(run.errors.iter().all(Option::is_none), "{:?}", run.errors);
        assert_eq!(run.outputs[0], off.outputs[0]);
        assert_eq!(run.index_lens[0], 0, "the failure clears the index");
        assert_eq!(run.batches[1], vec![(0, 8)], "turn 2 prefills in full");
        assert_eq!(run.outputs[1], off.outputs[1]);
    }

    /// One machine: turn 2 hits P1 (key 0) and the forward panics in the
    /// suffix prefill. The panic clears the index, so the retry prefills in
    /// full and answers like a run with the cache off.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_stage_forward_panic_forgets_the_index() {
        let first = "w1 w2 w3 w4 w5";
        let panics = HashOpts {
            panic_at_base: Some(5),
            ..QWEN_LIKE
        };
        let run = run_turns_single_as(3, panics, first, retry_or_rewritten, &[""; 3]).await;
        let off = run_turns_single(0, QWEN_LIKE, first, rewritten_history, 2).await;

        assert!(run.errors[0].is_none(), "turn 1: {:?}", run.errors[0]);
        assert_eq!(run.batches[1], vec![(5, 3)], "turn 2 hits P1");
        assert!(run.errors[1].is_some(), "turn 2 must fail on the panic");
        assert_eq!(run.index_lens[1], 0, "the panic clears the index");
        assert!(run.errors[2].is_none(), "retry failed: {:?}", run.errors[2]);
        assert_eq!(run.batches[2], vec![(0, 8)], "retry prefills in full");
        assert_eq!(run.outputs[2], off.outputs[1]);
    }

    /// One machine (`total == 1`) uses the same prefix cache: each rewritten
    /// follow-up prefills only its suffix, from the earlier prompt's length,
    /// the tokens equal a cache-off run, and the index equals the runner's
    /// slice cache in LRU order.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_stage_prefix_cache_reuses_prompt_end() {
        let first = "w1 w2 w3 w4 w5";
        let on = run_turns_single(3, QWEN_LIKE, first, rewritten_history, 3).await;
        let off = run_turns_single(0, QWEN_LIKE, first, rewritten_history, 3).await;
        assert_eq!(on.batches[0], vec![(0, 5)]);
        assert_eq!(
            on.batches[1],
            vec![(5, 3)],
            "turn 2 must reuse turn 1's prompt"
        );
        assert_eq!(
            on.batches[2],
            vec![(8, 3)],
            "turn 3 must reuse turn 2's prompt"
        );
        assert_eq!(off.batches[1], vec![(0, 8)], "cache off: full prefill");
        assert_eq!(
            on.outputs, off.outputs,
            "cache on must not change the tokens"
        );
        assert_eq!(on.index_keys.len(), 3);
        assert_eq!(on.rank_keys[0], on.index_keys, "slice cache vs index");
        assert!(off.index_keys.is_empty() && off.rank_keys[0].is_empty());
    }

    /// One machine, prompt-end save off (glm5): the follow-up that starts with
    /// prompt + answer reuses the prompt plus the 3 forwarded answer tokens.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_stage_prefix_cache_reuses_prompt_and_answer() {
        let glm_like = HashOpts {
            prompt_end: false,
            ..QWEN_LIKE
        };
        let run = run_turns_single(3, glm_like, "w1 w2 w3 w4 w5", appended_history, 2).await;
        assert_eq!(run.index_keys, vec![0, 1], "one snapshot per request");
        assert_eq!(run.rank_keys[0], run.index_keys);
        assert_eq!(
            run.batches[1],
            vec![(8, 3)],
            "turn 2 reuses prompt + answer"
        );
        let off = run_turns_single(0, glm_like, "w1 w2 w3 w4 w5", appended_history, 2).await;
        assert_eq!(run.outputs, off.outputs);
    }

    /// Tenant A's prompt is not reused by tenant B's follow-up that starts with
    /// it (B prefills in full), but is by A's next follow-up (from A's 5
    /// prompt tokens, not B's 8). Cap 6 holds all six snapshots; the index
    /// still equals both ranks' slice caches.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_is_not_shared_across_tenants() {
        let run = run_turns_as(
            6,
            QWEN_LIKE,
            "w1 w2 w3 w4 w5",
            rewritten_history,
            &["a", "b", "a"],
        )
        .await;
        assert!(run.errors.iter().all(Option::is_none));
        assert_eq!(
            run.batches[1],
            vec![(0, 8)],
            "tenant b must not reuse a's prompt"
        );
        assert_eq!(
            run.batches[2],
            vec![(5, 6)],
            "tenant a reuses its own prompt"
        );
        assert_eq!(run.index_keys.len(), 6);
        assert_eq!(
            run.rank_keys[0], run.index_keys,
            "rank 0 slice cache vs index"
        );
        assert_eq!(
            run.rank_keys[1], run.index_keys,
            "rank 1 slice cache vs index"
        );
        let off = run_turns_as(
            0,
            QWEN_LIKE,
            "w1 w2 w3 w4 w5",
            rewritten_history,
            &["a", "b", "a"],
        )
        .await;
        assert!(off.errors.iter().all(Option::is_none));
        assert_eq!(
            run.outputs, off.outputs,
            "cache on must not change the tokens"
        );
    }

    /// [`prefix_cache_is_not_shared_across_tenants`] on one machine.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_stage_prefix_cache_is_not_shared_across_tenants() {
        let run = run_turns_single_as(
            6,
            QWEN_LIKE,
            "w1 w2 w3 w4 w5",
            rewritten_history,
            &["a", "b", "a"],
        )
        .await;
        assert_eq!(
            run.batches[1],
            vec![(0, 8)],
            "tenant b must not reuse a's prompt"
        );
        assert_eq!(
            run.batches[2],
            vec![(5, 6)],
            "tenant a reuses its own prompt"
        );
        assert_eq!(run.index_keys.len(), 6);
        assert_eq!(run.rank_keys[0], run.index_keys, "slice cache vs index");
        let off = run_turns_single_as(
            0,
            QWEN_LIKE,
            "w1 w2 w3 w4 w5",
            rewritten_history,
            &["a", "b", "a"],
        )
        .await;
        assert_eq!(
            run.outputs, off.outputs,
            "cache on must not change the tokens"
        );
    }

    /// Turn 2 repeats turn 1's prompt word for word; every later turn is the
    /// rewritten follow-up of the turn before.
    fn repeat_once_then_rewritten() -> impl Fn(&str, &[i64]) -> String + Send + 'static {
        let repeated = std::sync::atomic::AtomicBool::new(false);
        move |prev_prompt, prev_answer| {
            if repeated.swap(true, std::sync::atomic::Ordering::Relaxed) {
                rewritten_history(prev_prompt, prev_answer)
            } else {
                prev_prompt.to_string()
            }
        }
    }

    /// Tenants a and b send the same prompt P1, then a and b each send a
    /// follow-up that starts with P1. b's identical P1 (and identical answer)
    /// get keys of b's own instead of refreshing a's entries: P1a=0, P1A1a=1,
    /// P1b=2, P1A1b=3; a's follow-up P3 then saves P3=4, P3A3=5 and b's P4
    /// saves P4=6, P4A4=7. Each follow-up resumes from its own tenant's P1 (5
    /// tokens): a's 8-token P3 prefills 3, b's 11-token P4 (P3 plus another
    /// rewrite) prefills 6. The index equals both ranks' slice caches and the
    /// tokens equal a cache-off run.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_same_prompt_under_two_tenants_keeps_two_states() {
        let tenants = ["a", "b", "a", "b"];
        let first = "w1 w2 w3 w4 w5";
        let run = run_turns_as(8, QWEN_LIKE, first, repeat_once_then_rewritten(), &tenants).await;
        let off = run_turns_as(0, QWEN_LIKE, first, repeat_once_then_rewritten(), &tenants).await;
        assert!(run.errors.iter().chain(&off.errors).all(Option::is_none));
        assert_eq!(run.batches[0], vec![(0, 5)]);
        assert_eq!(run.batches[1], vec![(0, 5)], "b has nothing cached yet");
        assert_eq!(run.batches[2], vec![(5, 3)], "a reuses its own P1");
        assert_eq!(run.batches[3], vec![(5, 6)], "b reuses its own P1");
        assert_eq!(run.index_keys, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(run.index_tenants, ["a", "a", "b", "b", "a", "a", "b", "b"]);
        assert_eq!(
            run.rank_keys[0], run.index_keys,
            "rank 0 slice cache vs index"
        );
        assert_eq!(
            run.rank_keys[1], run.index_keys,
            "rank 1 slice cache vs index"
        );
        assert_eq!(
            run.outputs, off.outputs,
            "cache on must not change the tokens"
        );
    }

    /// [`prefix_cache_same_prompt_under_two_tenants_keeps_two_states`] on one
    /// machine.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_stage_prefix_cache_same_prompt_under_two_tenants_keeps_two_states() {
        let tenants = ["a", "b", "a", "b"];
        let first = "w1 w2 w3 w4 w5";
        let run =
            run_turns_single_as(8, QWEN_LIKE, first, repeat_once_then_rewritten(), &tenants).await;
        let off =
            run_turns_single_as(0, QWEN_LIKE, first, repeat_once_then_rewritten(), &tenants).await;
        assert_eq!(run.batches[0], vec![(0, 5)]);
        assert_eq!(run.batches[1], vec![(0, 5)], "b has nothing cached yet");
        assert_eq!(run.batches[2], vec![(5, 3)], "a reuses its own P1");
        assert_eq!(run.batches[3], vec![(5, 6)], "b reuses its own P1");
        assert_eq!(run.index_keys, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(run.index_tenants, ["a", "a", "b", "b", "a", "a", "b", "b"]);
        assert_eq!(run.rank_keys[0], run.index_keys, "slice cache vs index");
        assert_eq!(
            run.outputs, off.outputs,
            "cache on must not change the tokens"
        );
    }

    /// A runner with a key-length cap (qwen4: 65,536; 8 here) saves no state
    /// whose key is longer. A 9-token chat saves nothing, so its follow-up
    /// prefills in full and the index stays empty. A 5-token chat still saves
    /// its prompt (5) and prompt+answer (8, at the cap), and its follow-up
    /// hits; that follow-up's prompt (8) is saved, its prompt+answer (11) not.
    /// The tokens equal a cache-off run.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_stage_prefix_cache_skips_saves_longer_than_the_cap() {
        let capped = HashOpts {
            max_prefix: Some(8),
            ..QWEN_LIKE
        };
        let long = "w1 w2 w3 w4 w5 w6 w7 w8 w9";
        let over = run_turns_single(3, capped, long, rewritten_history, 2).await;
        let over_off = run_turns_single(0, capped, long, rewritten_history, 2).await;
        assert_eq!(
            over.batches[1],
            vec![(0, 12)],
            "nothing saved: full prefill"
        );
        assert!(over.index_keys.is_empty() && over.rank_keys[0].is_empty());
        assert_eq!(over.outputs, over_off.outputs);

        let short = "w1 w2 w3 w4 w5";
        let under = run_turns_single(3, capped, short, rewritten_history, 2).await;
        let under_off = run_turns_single(0, capped, short, rewritten_history, 2).await;
        assert_eq!(
            under.batches[1],
            vec![(5, 3)],
            "turn 2 must reuse turn 1's prompt"
        );
        assert_eq!(under.index_keys, vec![0, 1, 2], "P1, P1A1, P2; not P2A2");
        assert_eq!(under.rank_keys[0], under.index_keys, "slice cache vs index");
        assert_eq!(under.outputs, under_off.outputs);
    }

    /// [`single_stage_prefix_cache_skips_saves_longer_than_the_cap`] across 2
    /// ranks: a 9-token turn sends no `cache_prefix` (no key is handed out),
    /// then a new 5-token chat and its follow-up hit as usual. Keys: P=0,
    /// PA=1, P2=2 (P2A2, 11 tokens, skipped); rank 0's index and both ranks'
    /// slice caches hold exactly those.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn prefix_cache_skips_saves_longer_than_the_cap() {
        let capped = HashOpts {
            max_prefix: Some(8),
            ..QWEN_LIKE
        };
        let new_chat_then_rewritten = |prev: &str, answer: &[i64]| {
            if prev.split_whitespace().count() > 8 {
                "w1 w2 w3 w4 w5".to_string()
            } else {
                rewritten_history(prev, answer)
            }
        };
        let long = "w1 w2 w3 w4 w5 w6 w7 w8 w9";
        let tenants = ["", "", ""];
        let run = run_turns_as(3, capped, long, new_chat_then_rewritten, &tenants).await;
        let off = run_turns_as(0, capped, long, new_chat_then_rewritten, &tenants).await;
        assert!(run.errors.iter().chain(&off.errors).all(Option::is_none));
        assert_eq!(run.batches[0], vec![(0, 9)]);
        assert_eq!(run.batches[1], vec![(0, 5)], "new chat: nothing to reuse");
        assert_eq!(run.batches[2], vec![(5, 3)], "follow-up reuses its prompt");
        assert_eq!(
            run.index_keys,
            vec![0, 1, 2],
            "the 9-token turn saved nothing"
        );
        assert_eq!(
            run.rank_keys[0], run.index_keys,
            "rank 0 slice cache vs index"
        );
        assert_eq!(
            run.rank_keys[1], run.index_keys,
            "rank 1 slice cache vs index"
        );
        assert_eq!(
            run.outputs, off.outputs,
            "cache on must not change the tokens"
        );
    }
}

#[cfg(test)]
mod grammar_tests;
