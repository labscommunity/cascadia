//! cascadia CLI.
//!
//! Mirrors `python -m cascadia worker` from `cascadia/cli.py`. Only the
//! subset needed for this session's MVP — single-node inference + API
//! server. Multi-stage / discovery flags are accepted but enforced
//! against engine support.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use cascadia_engine::Builder;
use cascadia_engine_llamacpp::{
    probe_stream_weights, resolve_llama_bin, validate_extra_args, ElasticVram, LlamaCppBuilder,
    LlamaCppConfig, StreamWeightsSupport,
};
use cascadia_engine_mock::MockBuilder;
use cascadia_engine_openvino::{
    Gemma4Builder, OvDistSpecBuilder, OvDistSpecWorkerBuilder, OvGenaiBuilder, OvRuntimeBuilder,
    Qwen36Builder,
};
use cascadia_engine_sparse_moe::{SparseMoEBuilder, SparseMoEBuilderConfig};
use cascadia_runner::Runner;
use cascadia_transport::TransportAddr;
use cascadia_types::{GenerationTask, PeerEndpoint, PeerLayout, ShardSpec};
use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use clap_complete::Shell;
use futures::StreamExt;
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

pub mod discover;
pub mod doctor;
pub mod placement;
pub mod profile;
pub mod profile_stage;
pub mod run_placement;
pub mod wddm;
use discover::{cmd_discover, DiscoverArgs};
use doctor::{cmd_doctor, DoctorArgs};
use placement::{cmd_place, PlaceArgs};
use profile::{cmd_profile_devices, ProfileDevicesArgs};
use profile_stage::{cmd_profile_per_stage, PerStageArgs};
use run_placement::{cmd_run_placement, RunPlacementArgs};

/// String form of an engine kind, used in NodeInfo.engines for discovery
/// and in the dashboard's "Engines" pill list. Stable wire format —
/// matches the strings `cascadia engines` already prints.
fn engine_name(kind: EngineKind) -> &'static str {
    match kind {
        EngineKind::Mock => "mock",
        EngineKind::OvGenai => "ov-genai",
        EngineKind::OvRuntime => "ov-runtime",
        EngineKind::OvDistSpec => "ov-dist-spec",
        EngineKind::Gemma4 => "gemma4",
        EngineKind::SparseMoe => "sparse-moe",
        EngineKind::Qwen36Moe => "qwen35",
        EngineKind::SyclLlama => "sycl-llama",
    }
}

/// Measure round-trip time to a peer via a 1 s-timeout TCP connect.
/// Returns `None` if the peer is unreachable or the connect timed out.
/// The connect handshake gives the best low-overhead RTT signal we can
/// take without speaking the activation-relay protocol.
async fn probe_peer(host: &str, port: u16) -> Option<f64> {
    let start = std::time::Instant::now();
    let addr = format!("{host}:{port}");
    let connect = tokio::net::TcpStream::connect(&addr);
    match tokio::time::timeout(std::time::Duration::from_secs(1), connect).await {
        Ok(Ok(_stream)) => Some(start.elapsed().as_secs_f64() * 1000.0),
        _ => None,
    }
}

/// Local node identity + hardware specs for the dashboard node card.
/// Gathered once at worker startup. Read off the main async path via
/// `spawn_blocking` (see `cmd_worker`) because `sysinfo` does blocking
/// syscalls. Falls back to empty/0/"node" for anything undeterminable.
struct NodeSpecs {
    hostname: String,
    memory_mb: u64,
    cpu_model: String,
    cpu_cores: u32,
    os: String,
}

impl Default for NodeSpecs {
    fn default() -> Self {
        Self {
            hostname: "node".to_owned(),
            memory_mb: 0,
            cpu_model: String::new(),
            cpu_cores: 0,
            os: String::new(),
        }
    }
}

/// Blocking: probe RAM + CPU + OS + hostname via `sysinfo` in one pass.
/// Uses a narrow `RefreshKind` (RAM + CPU only) rather than `new_all()`,
/// which would also enumerate every process/disk/network just to read
/// three fields. `hostname` comes from `sysinfo` too (no `hostname`
/// subprocess that would yield "node" — and a node_id collision — when
/// the binary isn't on PATH).
fn gather_node_specs() -> NodeSpecs {
    use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};
    let sys = System::new_with_specifics(
        RefreshKind::nothing()
            .with_memory(MemoryRefreshKind::nothing().with_ram())
            .with_cpu(CpuRefreshKind::nothing()),
    );
    // sysinfo reports total_memory() in bytes (0.30+).
    let memory_mb = sys.total_memory() / 1024 / 1024;
    let cpu_model = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_default();
    let cpu_cores = sys.cpus().len() as u32;
    let os = match (System::name(), System::os_version()) {
        (Some(n), Some(v)) if !v.is_empty() => format!("{n} {v}"),
        (Some(n), _) => n,
        _ => System::long_os_version().unwrap_or_default(),
    };
    let hostname = System::host_name()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "node".to_owned());
    NodeSpecs {
        hostname,
        memory_mb,
        cpu_model,
        cpu_cores,
        os,
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "cascadia",
    version,
    about = "Distributed LLM inference for Intel hardware",
    long_about = "Distributed LLM inference for Intel hardware.\n\n\
        SECURITY: cascadia's HTTP API and inter-stage TCP relay are \
        plaintext and unauthenticated. Bind only to trusted networks \
        (LAN, loopback) or terminate TLS + auth at a reverse proxy in \
        front of `--api`. See SECURITY.md in the repository root \
        for the full threat model."
)]
pub struct Cli {
    #[command(subcommand)]
    pub cmd: Command,

    /// Logging level (overrides RUST_LOG).
    #[arg(long, default_value = "info", global = true)]
    pub log_level: String,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Check the environment + hardware and report what's ready. Run
    /// this FIRST — it catches the silent OpenVINO CPU-only fallback
    /// that otherwise shows up as mysterious slowness. See `cascadia
    /// doctor --help`.
    Doctor(DoctorArgs),
    /// Run a model on a single machine (sugar for a one-stage worker with an
    /// OpenAI API). Takes a local model directory — a whole-model OpenVINO IR,
    /// or a `cascadia shard` tree. See `cascadia run --help`.
    Run(RunArgs),
    /// Run a pipeline-stage worker.
    Worker(WorkerArgs),
    /// List Cascadia peers advertising on the local network. See
    /// `cascadia discover --help`.
    Discover(DiscoverArgs),
    /// List registered inference engines.
    Engines,
    /// Shard a HuggingFace causal-LM model into per-stage OpenVINO IRs
    /// for distributed inference. See `cascadia shard --help`.
    ///
    /// Model-specific dispatch happens inside the embedded exporter: a
    /// gemma-4 OpenVINO-IR dir (`openvino_language_model.xml` present) routes
    /// to the text-surgery path (`tools/gemma4_surgery/export_gemma4_text.py`),
    /// while safetensors gemma-4 still uses the torch `export_gemma4.py`.
    Shard(ShardArgs),
    /// Profile available OV devices on this host against a single
    /// model. Writes `device_profile.json`. See `cascadia
    /// profile-devices --help`. Step 1 of issue #41 (three-tier
    /// {iGPU, NPU, CPU} ILP placement).
    ProfileDevices(ProfileDevicesArgs),
    /// Profile each stage of a multi-stage shard on each device (latency +
    /// memory + op-support) and write `placement_profile.json` — the cost
    /// table for `cascadia place`. Step 1.5 of issue #41.
    ProfileStages(PerStageArgs),
    /// Solve three-tier {iGPU, NPU, CPU} placement from a per-stage cost
    /// profile and write `placement.json`. Step 2 of issue #41 — the ILP
    /// over `profile-stages` output.
    Place(PlaceArgs),
    /// Launch a heterogeneous pipeline from a `placement.json`: one worker
    /// per stage, each pinned to its assigned device. Step 3 of issue #41.
    RunPlacement(RunPlacementArgs),
    /// Generate a shell completion script (bash, zsh, fish, …). See
    /// `cascadia completions --help`.
    Completions(CompletionsArgs),
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineKind {
    Mock,
    OvGenai,
    OvRuntime,
    OvDistSpec,
    /// Gemma 4 multi-stage engine. Drives `gemma4_cached_v1.x` shards
    /// (per-layer-type asymmetric attention, KV-sharing, per-layer
    /// embeddings, baked softcap) produced by `tools/export_gemma4.py`.
    Gemma4,
    /// CPU sparse-MoE engine: routes only the top-k experts per token. The
    /// family is read from the export's `manifest.json`: Kimi K2.6 (AVX-512
    /// int4 GEMM + Rust MLA shells), MiniMax-M2 (OV-IR shells), and the
    /// Rust-shell + int4-mmap-expert families GLM-5, DeepSeek-V4, Inkling,
    /// and Qwen4-MoE (`qwen4_moe`, N-rank pipeline).
    SparseMoe,
    /// Qwen3.5-family staged engine (`qwen35`; `qwen36-moe` kept as an
    /// alias). Runs the IR-surgery shard chain
    /// (`tools/qwen36_surgery/export_qwen36_moe.py` output dir with
    /// manifest.json) in-process for both `qwen3_5_moe` (Qwen3.5/3.6-35B-A3B)
    /// and dense `qwen3_5` (Qwen3.8-27B); greedy-only, batch=1 (see
    /// docs/architectures/qwen36-moe-support.md and qwen3.8.md).
    #[value(name = "qwen35", alias = "qwen36-moe")]
    Qwen36Moe,
    /// External llama.cpp SYCL engine: spawns a llama-server child and
    /// proxies its OpenAI API. Single-stage, batch=1. On this engine,
    /// `--elastic` maps to GGML_STREAM_WEIGHTS=1 on the child — device-side
    /// weight streaming (disk-tier O1), orthogonal to the host interposer.
    #[value(name = "sycl-llama")]
    SyclLlama,
}

#[derive(Parser, Debug, Clone)]
pub struct WorkerArgs {
    /// 0-based stage index.
    #[arg(long)]
    pub rank: u32,

    /// Total number of stages.
    #[arg(long)]
    pub total: u32,

    /// First transformer layer this stage holds (global, 0-based, inclusive).
    /// Together with --layer-end, pins an explicit asymmetric layer split
    /// instead of the default even split across ranks — e.g. a high-RAM CPU
    /// node holding most layers while small iGPU nodes hold a few each.
    /// `0/0` (both default) = even split. Staged sparse-moe engines only.
    #[arg(long, default_value_t = 0)]
    pub layer_start: u32,

    /// One-past-the-last transformer layer this stage holds (global,
    /// exclusive). `0` = unset (even split). See --layer-start.
    #[arg(long, default_value_t = 0)]
    pub layer_end: u32,

    /// Local model directory: a whole-model OpenVINO IR for ov-genai, or a
    /// `cascadia shard` tree for the staged engines. NOT an HF repo id — the
    /// worker never downloads or converts models; only `cascadia shard` does.
    #[arg(long)]
    pub model: String,

    /// Path to a llama-server binary — sycl-llama engine only. Optional:
    /// resolved as --llama-bin > $CASCADIA_LLAMA_BIN > `llama-server` on
    /// PATH. With `--elastic` the resolved build is probed for
    /// weight-streaming support (GGML_STREAM_WEIGHTS) and a stock build is
    /// rejected — see scripts/build-llama-stream.sh.
    #[arg(long)]
    pub llama_bin: Option<String>,

    /// Context size for the spawned llama-server (-c). sycl-llama only.
    #[arg(long, default_value_t = 4096)]
    pub llama_ctx: u32,

    /// Context window budget for staged sparse-moe engines (e.g. qwen4_moe,
    /// glm5, dsv4, inkling). Omit to let the engine choose the largest context
    /// fitting available memory (up to native 1,048,576 for qwen4_moe).
    #[arg(long)]
    pub max_seq: Option<usize>,

    /// GPU layers for the spawned llama-server (-ngl). sycl-llama only.
    #[arg(long, default_value_t = 99)]
    pub llama_ngl: u32,

    /// Extra raw arguments appended to the llama-server command line,
    /// verbatim. One value per occurrence, split on spaces — quote args
    /// that contain spaces: `--llama-args "-ctk q8_0 -fa on"`. Repeatable.
    /// sycl-llama only.
    #[arg(long, allow_hyphen_values = true, value_delimiter = ' ')]
    pub llama_args: Vec<String>,

    /// Experimental (sycl-llama): regex of layer tensors to keep in pinned
    /// host memory that the GPU reads in place, e.g. `blk\.(6[2-4])\..*`.
    /// Needs a llama-server built with patch 0003. Discrete cards: the
    /// overflow is read over the link each token instead of streamed; UMA
    /// iGPUs: slower than device placement, frees no device memory.
    #[arg(long, value_name = "REGEX")]
    pub llama_host_layers: Option<String>,

    /// Per-attempt health deadline for the spawned llama-server, in
    /// seconds. Default: auto = 60 + 8 per GiB of model file (300 when the
    /// file is unreadable). sycl-llama only.
    #[arg(long, value_name = "SECS")]
    pub llama_load_timeout: Option<u64>,

    /// Extra load attempts when llama-server exits or hangs during load
    /// (xe copy-engine resets intermittently hang the load path; the next
    /// attempt nearly always succeeds). sycl-llama only.
    #[arg(long, default_value_t = 1)]
    pub llama_load_retries: u32,

    /// Name reported by `/v1/models` and accepted as the `model` field in
    /// requests. Defaults to the basename of `--model` (so a local path like
    /// `C:\models\dsv4-4stage` is served as `dsv4-4stage`, not the raw path,
    /// which is ugly and breaks clients that build request JSON naively).
    #[arg(long)]
    pub served_model_name: Option<String>,

    /// Bind address for the upstream-receiving socket (default :9100).
    #[arg(long, default_value = ":9100")]
    pub listen: String,

    /// Downstream peer (host:port) — required for non-last stages.
    #[arg(long)]
    pub next: Option<String>,

    /// API bind address (e.g. :8000) — only valid for rank 0.
    #[arg(long)]
    pub api: Option<String>,

    /// Expert-parallel driver (`sparse-moe`, Inkling): comma-separated
    /// `host:port` of the expert workers to dispatch MoE work to. This rank
    /// then runs every layer's attention locally and holds no expert weights;
    /// start the workers first. Implies `--total 1`.
    #[arg(long, value_delimiter = ',')]
    pub ep_workers: Vec<String>,

    /// Expert-parallel worker: serve expert shard N (0-based) of
    /// `--ep-worker-count` for every MoE layer on `--listen`, and nothing
    /// else — no API, no attention. Experts homed on this shard are those with
    /// `expert_id % count == N`, unless --ep-placement supplies owners.
    #[arg(long)]
    pub ep_worker_index: Option<u32>,

    /// Expert-parallel worker: number of expert shards (= workers).
    #[arg(long)]
    pub ep_worker_count: Option<u32>,

    /// Capacity-checked expert placement JSON, identical on the driver and
    /// workers. Enables replica selection; omitted uses expert_id % count.
    #[arg(long)]
    pub ep_placement: Option<PathBuf>,

    /// OpenVINO device target. Forwarded verbatim to ov::Core::compile_model.
    ///
    /// Valid forms:
    ///   CPU                       host CPU
    ///   GPU, GPU.0, GPU.1, ...    a specific GPU (iGPU is .0 by convention)
    ///   NPU, NPU.0, ...           Neural Processing Unit (Lunar Lake / later)
    ///   AUTO                      let OpenVINO pick
    ///   MULTI:GPU.1,GPU.0,CPU     round-robin across devices
    ///   HETERO:GPU.1,CPU          split the graph by op affinity
    ///   BATCH:GPU                 auto-batch (throughput-favored)
    ///
    /// Run `cascadia doctor` to see which devices OpenVINO can see on this host.
    #[arg(long, default_value = "CPU", verbatim_doc_comment)]
    pub device: String,

    /// Inference engine.
    #[arg(long, value_enum, default_value_t = EngineKind::Mock)]
    pub engine: EngineKind,

    /// OpenVINO compiled-blob cache dir (sets plugin CACHE_DIR).
    /// Used by ov-genai (and ov-runtime / ov-dist-spec when ported).
    ///
    /// When unset (the CLI default), the engine builders default to
    /// `<cache_root>/cascadia/ov-cache` where `<cache_root>` is the
    /// platform user-cache dir (`~/.cache` on Linux, `~/Library/Caches`
    /// on macOS, `%LOCALAPPDATA%` on Windows). This converts the
    /// ~20-second cold-start GPU compile of a fresh Qwen3-1.7B IR into
    /// a ~1-second warm load on every subsequent invocation — the
    /// single biggest operator-facing latency win for the ov-genai
    /// path. Pass `--ov-cache-dir ""` (empty string) to disable.
    #[arg(long)]
    pub ov_cache_dir: Option<String>,

    /// OV GPU KV-cache precision (u8 / f16). Defaults already optimal.
    #[arg(long)]
    pub ov_kv_precision: Option<String>,

    /// OV GPU dynamic-quantization group size.
    #[arg(long)]
    pub ov_dyn_quant_group: Option<String>,

    /// `qwen35` only: byte budget (GiB) of the in-process prefix cache that
    /// snapshots the chain state at chat-turn boundaries and restores it for
    /// a prompt that extends a cached prefix (TTFT ≈ restore + the new tail
    /// instead of a full re-prefill). Default: the smaller of 16 GiB and a
    /// quarter of physical RAM. 0 disables. Single-process (`--total 1`) only;
    /// a Qwen3.8-27B snapshot is ~130 KB per context token as serialised
    /// (1.2 GB at 8 K, 4.45 GB at 32 K). The cache is process-wide and not
    /// tenant-scoped, so a multi-tenant deployment should run one process per
    /// tenant or pass 0.
    #[arg(long)]
    pub prefix_cache_gb: Option<f64>,

    /// `qwen35` pipeline ranks only (`--total` ≥ 2): keep the GPU busy with a
    /// tiny model while this rank waits on other ranks; on Intel iGPUs an idle
    /// device holding a large stage is charged ~0.5 s on its next steps; 2 is
    /// the measured setting (the 122B 3-stage chain went 3.0 → 10.6 tok/s).
    /// Period in ms between the synthetic infers; 0 = off, then the
    /// `CASCADIA_QWEN36_GPU_KEEPALIVE_MS` env var is the fallback. No
    /// synthetic infer starts during this rank's own stage inference. The rank
    /// waits up to 1 s for one that is still running, then continues. A
    /// single-process worker (`--total 1`) never starts it.
    #[arg(long, default_value_t = 0, value_name = "N")]
    pub gpu_keepalive_ms: u64,

    /// Largest request body on every API route (MiB): chat/completions,
    /// completions, /v1/decisions and /v1/systemone; a long decision state
    /// needs it raised. The rendered chat prompt is capped at the same size.
    /// 1 MiB ≈ 250 K tokens of English, the window of the largest served
    /// models. Engines with a fixed window also bound the prompt in TOKENS
    /// (`qwen35`, `ov-genai`, `ov-runtime`, `gemma4`, `ov-dist-spec`, the
    /// staged sparse-MoE arches); on the others this byte cap is the whole
    /// guard, so lower it on an exposed endpoint.
    #[arg(long, default_value_t = 1.0)]
    pub api_max_body_mb: f64,

    /// Append every decision pass (/v1/decisions and /v1/systemone; codec token ids + head
    /// layout) as JSONL to FILE, mode 0600. FILE must be a regular file (or absent).
    /// For parity checks only: the file holds request-derived data.
    #[arg(long)]
    pub decision_dump: Option<PathBuf>,

    /// Close --decision-dump for good once a request's lines would take the file past BYTES:
    /// neither that request nor any later one is written (whole lines only; a failed write closes
    /// it too). Default: unlimited.
    #[arg(long, value_name = "BYTES")]
    pub decision_dump_max_bytes: Option<u64>,

    /// Decision requests (/v1/decisions and /v1/systemone) admitted at once; one more is a 503
    /// `engine at capacity`. A pool of its own: decisions and chat never take each other's
    /// permits, so up to C chat + N decision requests are admitted at once, where C is chat's
    /// pool (16, unless CASCADIA_API_MAX_CONCURRENT sets it). The engine still runs one pass at a
    /// time, so N sets queue depth, not parallelism. With Kev and the prefix cache, more admitted
    /// requests (chat included) evict more shared-prefix snapshots, and an evicted one is also a
    /// 503. 1 to 240: C plus N must fit the engine's 256-task pending queue, and a server that
    /// serves decisions refuses to start when it does not.
    #[arg(long, value_name = "N", default_value_t = cascadia_api::DEFAULT_MAX_CONCURRENT_DECISIONS, value_parser = parse_max_decision_requests)]
    pub max_decision_requests: usize,

    /// Keep serving after the engine fails for good (qwen35 only: a stage that cannot be
    /// recovered), refusing every request with a 5xx and `/health` degraded. Default off: the
    /// process exits non-zero after a short grace so the supervisor restarts it. For debugging a
    /// failed engine in place.
    #[arg(long)]
    pub keep_serving_on_engine_failure: bool,
    /// Output-token limit for a request that sets none (`max_tokens` and
    /// `max_completion_tokens` absent or null). Default: one context window
    /// (sycl-llama `--llama-ctx`; ov-genai on NPU `--npu-max-prompt-len` +
    /// `--npu-min-response-len`; an ov-runtime NPU export's `static_context`;
    /// staged sparse-moe `--max-seq` or the family's own default; else
    /// `config.json`; else 4096). `256` restores the old cap.
    #[arg(long, value_name = "N")]
    pub default_max_tokens: Option<u32>,

    /// Temperature for a request that sets none (0..=2). Default: the
    /// model's `generation_config.json`, else 1.0. `0` restores the old
    /// greedy default (and keeps sparse-moe speculative decoding on).
    /// ov-runtime, ov-dist-spec, gemma4 and qwen35 decode greedily and read
    /// no temperature or top_p. sycl-llama finds no `generation_config.json`
    /// next to a GGUF file, so without this flag an unset temperature is left
    /// to llama-server's own default.
    #[arg(long, value_name = "T")]
    pub default_temperature: Option<f32>,

    /// top_p for a request that sets none (0 < P <= 1). Default: the model's
    /// `generation_config.json`, else 1.0. With `--default-max-tokens 256
    /// --default-temperature 0` it restores the old defaults: `1`.
    #[arg(long, value_name = "P")]
    pub default_top_p: Option<f32>,

    /// OV performance hint (PERFORMANCE_HINT). LATENCY suits single-user
    /// decode; THROUGHPUT enables NUM_STREAMS auto-tuning. See OpenVINO
    /// high-level-performance-hints docs (2026).
    #[arg(long, value_enum, value_name = "MODE")]
    pub ov_performance_mode: Option<OvPerformanceMode>,

    /// OV inference precision hint: f16, bf16, or f32. Strongly recommended
    /// on Xe2/Battlemage GPUs, where f16/bf16 share XMX throughput but the
    /// default can silently fall back to f32. See OpenVINO gpu-device docs.
    #[arg(long, value_name = "PREC")]
    pub ov_inference_precision: Option<String>,

    /// OV number of parallel inference streams (NUM_STREAMS).
    /// See OpenVINO optimizing-throughput (streams-and-threads) docs (2026).
    #[arg(long, value_name = "N")]
    pub ov_num_streams: Option<u32>,

    /// OV host CPU inference thread cap (INFERENCE_NUM_THREADS). CPU plugin
    /// only. See OpenVINO CPU-device docs (2026).
    #[arg(long, value_name = "N")]
    pub ov_num_threads: Option<u32>,

    /// OV: allow internal auto-batching on the GPU plugin (ALLOW_AUTO_BATCHING).
    /// See OpenVINO automatic-batching docs (2026).
    #[arg(long)]
    pub ov_allow_auto_batching: bool,

    /// OV execution mode (EXECUTION_MODE_HINT). PERFORMANCE trades a little
    /// accuracy for throughput. See OpenVINO precision-control
    /// (execution-mode) docs (2026).
    #[arg(long, value_enum, value_name = "MODE")]
    pub ov_execution_mode: Option<OvExecutionMode>,

    /// OV plugin property passthrough, `KEY=VALUE`, repeatable. Forwarded
    /// verbatim to the OpenVINO plugin alongside the typed `--ov-*` flags —
    /// the escape hatch for memory/runtime knobs that have no dedicated flag
    /// yet (e.g. `--ov-config ENABLE_MMAP=YES`,
    /// `--ov-config KV_CACHE_PRECISION=u8`,
    /// `--ov-config CACHE_MODE=OPTIMIZE_SIZE`). Applied LAST so it overrides a
    /// typed flag setting the same key. No allowlist: OV validates and rejects
    /// unknown/ill-typed keys itself. NPU-only keys still require an NPU device
    /// + ov-genai (same gate as the typed NPU flags); a `KEY=VALUE` with no
    /// `=`, or an empty key, is rejected at parse time.
    #[arg(long = "ov-config", value_name = "KEY=VALUE", value_parser = validate_ov_config)]
    pub ov_config: Vec<String>,

    /// Elastic memory posture: serve large allocations from file-backed
    /// mappings so the engine's weight copies, KV state and scratch become
    /// kernel-reclaimable instead of anonymous/committed. Measured in-tree
    /// (ramlab exp 199): 2064→506 MB committed at −1% decode on an unmodified
    /// OpenVINO CPU worker. Linux re-execs the worker once with an allocator
    /// interposer preloaded; Windows inline-hooks the UCRT allocation family
    /// in-process via Detours (built only when DETOURS_DIR was set — otherwise
    /// the flag parses but reports inactive). The OV knobs cannot substitute:
    /// they cannot disable oneDNN's dirty repacked copies (D-004).
    ///
    /// On `--engine sycl-llama` this instead maps to GGML_STREAM_WEIGHTS=1
    /// on the spawned llama-server (device-side weight streaming — O1
    /// posture); the resolved binary (see --llama-bin) is probed for
    /// streaming support before spawn and a stock build is rejected.
    #[arg(long)]
    pub elastic: bool,

    /// Elastic threshold in MB: route allocations at least this large through
    /// the file-backed pool. 1 = maximum RAM cut; 16 = weights-only, zero
    /// measured speed cost (ramlab exp 198 threshold sweep). Ignored without
    /// `--elastic`.
    #[arg(long, value_name = "MB", default_value_t = 1)]
    pub elastic_min_mb: u32,

    /// Elastic retained-mapping pool cap in MB: freed big mappings kept for
    /// zero-cost reuse (0 disables the pool — reverts to the −35% eager-return
    /// tax). Ignored without `--elastic`.
    #[arg(long, value_name = "MB", default_value_t = 8192)]
    pub elastic_pool_mb: u32,

    /// Resident-weight VRAM budget for `--elastic` on sycl-llama, in GiB:
    /// `auto` keeps whatever fits resident on the GPU, `0` streams every
    /// layer (maximum packing). Passed to the child as
    /// GGML_STREAM_VRAM_MB. sycl-llama only; ignored without `--elastic`.
    #[arg(long, value_name = "auto|GiB", default_value_t = ElasticVram::Auto)]
    pub elastic_vram: ElasticVram,

    /// Expected co-tenant count for `--elastic` on sycl-llama: caps the
    /// child's automatic resident-weight budget at a 1/N share of the card
    /// (GGML_STREAM_VRAM_SHARE), so N co-loaded instances get an equal
    /// share instead of first-come-takes-all. Only applies to
    /// `--elastic-vram auto`; explicit budgets and
    /// GGML_STREAM_RESIDENT_LAYERS win. sycl-llama only; ignored without
    /// `--elastic`.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub elastic_share: Option<u32>,

    /// sycl-llama: speculative decoding with the model's own MTP (nextn)
    /// head (`--spec-type draft-mtp`). The target verifies every drafted
    /// token; needs a GGUF with nextn layers (e.g. Qwen3.8-27B). Biggest
    /// gain when `--elastic` streams weights: one pass yields several tokens.
    #[arg(long)]
    pub llama_mtp: bool,

    /// sycl-llama: optional draft model GGUF path (`--model-draft <PATH>`)
    /// for speculative decoding (e.g. DFlash-2 or small drafter GGUF).
    #[arg(long, value_name = "PATH")]
    pub llama_draft_model: Option<PathBuf>,

    /// sycl-llama: explicit speculative decoding type (`--spec-type <TYPE>`),
    /// e.g. `draft`, `draft-mtp`, `draft-dflash2`, `ngram-mod`.
    #[arg(long, value_name = "TYPE")]
    pub llama_spec_type: Option<String>,

    /// sycl-llama: maximum tokens drafted per step (`--spec-draft-n-max <N>`).
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub llama_draft_max: Option<u32>,

    /// sycl-llama: flash attention mode (`--flash-attn <auto|on|off>`).
    #[arg(long, value_name = "MODE")]
    pub llama_fa: Option<String>,

    /// sycl-llama: K cache quantization type (`--cache-type-k <f16|q8_0|q4_0|...>`).
    #[arg(long, value_name = "TYPE")]
    pub llama_kv_k: Option<String>,

    /// sycl-llama: V cache quantization type (`--cache-type-v <f16|q8_0|q4_0|...>`).
    #[arg(long, value_name = "TYPE")]
    pub llama_kv_v: Option<String>,

    /// sycl-llama: directory for disk-backed KV slot cache save/restore
    /// (`--slot-save-path <DIR>`), e.g. a high-endurance NVMe volume at
    /// `/var/cache/cascadia/kv`.
    #[arg(long, value_name = "DIR")]
    pub llama_slot_save_path: Option<PathBuf>,

    /// NPU LLM prefill chunk size (NPUW_LLM_PREFILL_CHUNK_SIZE, OV 2025.3+).
    /// Applied only with --engine ov-genai on an NPU device; dropped with a
    /// warning otherwise (only ov-genai routes it through an ov::genai
    /// LLMPipeline).
    #[arg(long, value_name = "TOKS")]
    pub npu_prefill_chunk_size: Option<u32>,

    /// NPU max prompt length (MAX_PROMPT_LEN, static-shape constraint).
    /// Applied only with --engine ov-genai on an NPU device; dropped with a
    /// warning otherwise (only ov-genai routes it through an ov::genai
    /// LLMPipeline).
    #[arg(long, value_name = "TOKS")]
    pub npu_max_prompt_len: Option<u32>,

    /// NPU min response length (MIN_RESPONSE_LEN, static-shape constraint).
    /// Applied only with --engine ov-genai on an NPU device; dropped with a
    /// warning otherwise (only ov-genai routes it through an ov::genai
    /// LLMPipeline).
    #[arg(long, value_name = "TOKS")]
    pub npu_min_response_len: Option<u32>,

    /// Device for the chunked-prefill IR variant (default: same as
    /// --device). ov-runtime engine on a stateless static export
    /// (tools/export_shards.py --target npu --static-prefill-seq N) only.
    /// The phase split: e.g. `--device CPU --prefill-device NPU` runs the
    /// compute-bound wide prefill on the NPU and the bandwidth-bound seq=1
    /// decode on the CPU, sharing one host-side KV ring. Accepts the same
    /// OpenVINO device forms as --device. Note both compilations hold their
    /// own copy of the stage weights (~2x weight RSS when the devices
    /// differ); KV is not duplicated.
    #[arg(long)]
    pub prefill_device: Option<String>,

    /// Ignore the export's chunked-prefill IR variant and prefill one token
    /// per step (ov-runtime static path only; conflicts with
    /// --prefill-device). Escape hatch / A-B baseline knob.
    #[arg(long, default_value_t = false)]
    pub no_chunked_prefill: bool,

    /// Park the chunked-prefill model between prefills (ov-runtime static
    /// path only): after each task's prefill phase the prefill CompiledModel
    /// is dropped — freeing its resident stage-weight copy, the structural
    /// memory cost of the two-model split — and re-created from the compile
    /// cache at the next prefill. Trades a per-task reload (logged as
    /// reload_ms) for ~1x steady-state weight residency; for memory-tight
    /// stages. Composes with --prefill-device.
    #[arg(long, default_value_t = false)]
    pub park_prefill: bool,

    /// SPIKE: execute the decode model's sym-INT4 weight matmuls through the
    /// CascadiaInt4Gemv extension op straight from the mmapped IR .bin — the
    /// CPU plugin never makes its own resident repacked weight copy, so a
    /// hybrid stage's decode side costs ~0 extra weight RAM. ov-runtime,
    /// stateless static exports, --device CPU only. Numeric note: the op's
    /// accumulation order differs from oneDNN's, so output parity vs the
    /// stock kernel is validated empirically, not guaranteed bit-for-bit.
    #[arg(long, default_value_t = false)]
    pub gemv_offload: bool,

    /// Speculative-decode draft model path (FastDraft companion).
    #[arg(long)]
    pub draft_model: Option<String>,

    /// Device for the draft model (default: same as --device).
    /// Accepts the same OpenVINO device forms as --device.
    #[arg(long)]
    pub draft_device: Option<String>,

    /// Speculative-decode draft length per round.
    #[arg(long, default_value_t = 5)]
    pub spec_k: u32,

    /// Enable Prompt Lookup decoding with n-gram size N. Mutually
    /// exclusive with --draft-model.
    #[arg(long, default_value_t = 0)]
    pub prompt_lookup: u32,

    /// Packed multi-slot continuous batching (NPU, ov-runtime static exports):
    /// serve N concurrent requests in ONE inference by packing them into the
    /// sequence dimension with a per-row mask. Requires a packed variant beside
    /// the decode IR (`tools/packed_variant.py --slots N`). 0 = off.
    #[arg(long, default_value_t = 0)]
    pub packed_slots: u32,

    /// Reserve N KV slots as a read-only SHARED prefix that every packed slot
    /// may attend to — prefix caching without paged attention. The first
    /// admitted request populates it; later requests sharing that prompt prefix
    /// skip re-prefilling those tokens. Taken from the same window, so it costs
    /// per-slot context. Requires --packed-slots. 0 = off.
    #[arg(long, default_value_t = 0)]
    pub packed_prefix: u32,

    /// Continuous batching (#20, ov-genai only): serve concurrent requests
    /// through one ContinuousBatchingPipeline (paged attention; CPU/GPU
    /// plugins) instead of one generation at a time. Incompatible with
    /// --draft-model / --prompt-lookup.
    #[arg(long)]
    pub cb: bool,

    /// KV-cache size in GB for --cb (0 = ov-genai dynamic allocation).
    #[arg(long, default_value_t = 0)]
    pub cb_cache_size: u64,

    /// Max sequences batched per iteration for --cb (0 = ov-genai default,
    /// 256).
    #[arg(long, default_value_t = 0)]
    pub cb_max_num_seqs: u64,

    /// Max tokens batched per iteration for --cb (0 = ov-genai default,
    /// 256).
    #[arg(long, default_value_t = 0)]
    pub cb_max_batched_tokens: u64,

    /// Override the dynamic-split-fuse scheduler toggle for --cb
    /// (unset = ov-genai default, on).
    #[arg(long)]
    pub cb_dynamic_split_fuse: Option<bool>,

    /// Enable KV-block prefix caching across requests for --cb
    /// (unset = ov-genai default, off).
    #[arg(long)]
    pub cb_prefix_caching: Option<bool>,

    /// Max new tokens for stdin mode.
    #[arg(long, default_value_t = 64)]
    pub max_tokens: u32,

    /// Override the engines list advertised in the mDNS NodeInfo (comma-
    /// separated, e.g. "ov-genai,ov-runtime"). Decouples what shows in the
    /// dashboard from the actually-loaded engine — useful when running a
    /// mock worker for discovery testing but you want the card to look
    /// real. Default: derived from --engine.
    #[arg(long, value_delimiter = ',')]
    pub advertise_engines: Vec<String>,

    /// Override the device label advertised in mDNS NodeInfo. Distinct
    /// from --device, which selects the OpenVINO target device; this is
    /// purely a dashboard cosmetic. Default: copies --device.
    #[arg(long)]
    pub advertise_device: Option<String>,

    /// Override the MoE top-K dispatch (sparse-moe engine only).
    /// If set and < manifest top_k, dispatch only the first K' experts
    /// per token. K2.6 manifest default is 8; K=4 gives +146% tok/s on
    /// 10-prompt eval with matched quality. See docs/perf/A3_TOPK_REDUCTION.md.
    #[arg(long)]
    pub top_k_override: Option<u32>,

    /// Skip experts whose router weight falls below this threshold
    /// (sparse-moe engine only). 0.0 = disabled. Applied after
    /// top_k_override, so the effective set is the routed top-K whose
    /// routing weight >= threshold.
    #[arg(long)]
    pub routing_threshold: Option<f32>,

    /// KV-prefix cache size (sparse-moe engine only). `0` = disabled
    /// (default). When > 0, the engine caches the post-prefill KV
    /// snapshot for each unique prompt-token sequence; subsequent
    /// requests whose prompt starts with a cached prefix skip the
    /// matched portion of prefill. Best fit: chat workloads where the
    /// system prompt is shared across requests.
    ///
    /// Single-stage only on this PR; ignored on `--total > 1` configs
    /// (would require a transport frame to exchange snapshots across
    /// stages). One snapshot at K2.6 dimensions for a 512-token prompt
    /// is ~150 MiB, so practical caps are 1..8.
    ///
    /// Not read by `glm5`, `qwen4_moe`, `dsv4` or `inkling` models: GLM-5
    /// and Qwen4 keep their own chat cache, set with
    /// `CASCADIA_GLM5_PREFIX_CACHE` / `CASCADIA_QWEN4_PREFIX_CACHE`.
    #[arg(long, default_value_t = 0)]
    pub kv_prefix_cache_size: u32,

    /// LRU bound on the expert cache (sparse-moe engine only). `0` =
    /// unbounded (default; preserves pre-LRU behaviour). Positive =
    /// max number of resident experts; least-recently-used is dropped
    /// to make room on miss. At K2.6 dimensions ≈25 MiB per expert
    /// (int4_bin path) or ≈75 MiB (ov_ir path), so a cap of 256 caps
    /// resident expert RAM at ~6–20 GiB depending on backend.
    ///
    /// Inspired by PowerInfer SmallThinker's `MAX_N_CACHED` env var
    /// (MIT-licensed). The env var `CASCADIA_MAX_EXPERTS_CACHED`
    /// overrides this flag at runtime.
    #[arg(long, default_value_t = 0, env = "CASCADIA_MAX_EXPERTS_CACHED")]
    pub max_cached_experts: u32,

    /// Two-phase Gate-first FFN sparsity threshold (sparse-moe engine
    /// only). `0.0` = dense fallback (default; output bit-identical to
    /// pre-port path). Positive = skip up/down lanes where
    /// `|silu(gate)|` falls below `threshold · max_i|silu(gate_i)|`
    /// per token.
    ///
    /// Useful range for SwiGLU (K2.6): `0.05`–`0.15`. Higher = more
    /// skip + lower quality. Validate quality regressions against
    /// dense before deploying.
    ///
    /// Inspired by PowerInfer-2 §4.4 (skip Up/Down when Gate=0; ReLU)
    /// adapted to SwiGLU via the CATS / CHESS magnitude-threshold
    /// approach.
    #[arg(long, default_value_t = 0.0, env = "CASCADIA_FFN_SPARSITY_THRESHOLD")]
    pub ffn_sparsity_threshold: f32,

    /// Issue #35 — use the AXPY-form down kernel for the sparse FFN
    /// path. Only meaningful when `--ffn-sparsity-threshold > 0`.
    ///
    /// In the AXPY form, the down projection becomes
    /// `y += silu(gate)[r] * up[r] * down_t[r]` accumulated over only
    /// the active intermediate lanes `r`. Inactive lanes are skipped
    /// entirely — no FMA, no weight load. Kernel speedup ceiling
    /// `1 / active_frac` vs the dense down projection.
    ///
    /// Cost: each cached expert builds a transposed-and-requantized
    /// down weight on first use (~5 ms CPU + ~8.26 MiB extra heap
    /// per cached expert at K2.6 dimensions). The transposed cache
    /// shares `--max-cached-experts` as its capacity.
    ///
    /// Ports PowerInfer SmallThinker `fused_sparse_moe.cpp:174-186`
    /// (MIT).
    #[arg(long, default_value_t = false, env = "CASCADIA_FFN_AXPY_DOWN")]
    pub ffn_axpy_down: bool,

    /// Pre-build the AXPY transposed-down cache for every
    /// `(layer, expert)` at Runner construction (slow one-time
    /// cost; avoids per-prompt build latency thereafter). Only
    /// meaningful with `--ffn-axpy-down` enabled. K2.6 prebuild
    /// is ~20 s with rayon; disk: ~190 GiB on top of the model.
    /// Recommended for production deployments with diverse prompts.
    #[arg(long, default_value_t = false, env = "CASCADIA_FFN_AXPY_PREBUILD")]
    pub ffn_axpy_prebuild: bool,

    /// Issue #38 (CHESS) — load per-channel FFN sparsity thresholds
    /// from this JSON file (produced by the `calibrate_ffn_thresholds`
    /// tool). Takes precedence over `--ffn-sparsity-threshold` for
    /// any layer covered by the file; uncovered layers fall back to
    /// the scalar value.
    ///
    /// Per-channel τ typically achieves 2× the sparsity-at-quality of
    /// a single global τ — some channels reliably dominate the
    /// magnitude distribution, others are reliably negligible. See
    /// `docs/perf/CHESS_PER_CHANNEL.md` for the calibration workflow.
    #[arg(long, env = "CASCADIA_FFN_SPARSITY_THRESHOLDS_FILE")]
    pub ffn_sparsity_thresholds_file: Option<std::path::PathBuf>,

    /// Issue #38 (CHESS) — capture per-(layer, channel) `silu(gate)`
    /// histograms during routed expert calls and dump them to this
    /// directory on shutdown. Feed the dump into
    /// `calibrate_ffn_thresholds` to produce a per-channel threshold
    /// file. Only effective when `--ffn-axpy-down` is also on (the
    /// non-AXPY path doesn't surface `silu(gate)` to the runner).
    ///
    /// Memory cost: 60 layers × 2048 channels × 128 bins × 4 B
    /// ≈ 60 MiB resident on K2.6 single-stage; bounded.
    #[arg(long, env = "CASCADIA_FFN_SPARSITY_CAPTURE_DIR")]
    pub ffn_sparsity_capture_dir: Option<std::path::PathBuf>,
}

/// `cascadia run` — single-machine inference with sane defaults.
///
/// This is the "Ollama-style" first-run path: point it at a model and
/// it serves an OpenAI-compatible API, no rank/total/listen bookkeeping.
/// It maps onto a one-stage [`WorkerArgs`]. For multi-machine pipeline
/// parallelism, use `cascadia worker` directly.
#[derive(Parser, Debug, Clone)]
pub struct RunArgs {
    /// Local model directory: a whole-model OpenVINO IR (`optimum-cli export
    /// openvino`, or a pre-exported `*-int4-ov` download) or a `cascadia shard`
    /// tree. Not an HF repo id — `run` does not download or convert models.
    pub model: String,

    /// Device hint: GPU / CPU / NPU. Defaults to GPU — run `cascadia
    /// doctor` first to confirm the iGPU is visible to OpenVINO.
    /// Also accepts indexed/compound OpenVINO forms (GPU.N, AUTO,
    /// MULTI:, HETERO:, BATCH:) — see `cascadia worker --help`.
    #[arg(long, default_value = "GPU")]
    pub device: String,

    /// Inference engine. Defaults to `ov-genai` (single-stage, whole-model
    /// OpenVINO IR). Use `--engine ov-runtime` for a `cascadia shard` tree.
    #[arg(long, value_enum, default_value_t = EngineKind::OvGenai)]
    pub engine: EngineKind,

    /// API bind address. Defaults to `:8000` (all interfaces, port
    /// 8000). Pass e.g. `127.0.0.1:8000` to bind loopback only.
    #[arg(long, default_value = ":8000")]
    pub api: String,

    /// `--engine qwen35` only: prefix-cache budget in GiB (0 disables; default
    /// min(16 GiB, RAM/4)). See `cascadia worker --help`.
    #[arg(long)]
    pub prefix_cache_gb: Option<f64>,

    /// Expert-parallel driver (`sparse-moe`, Inkling): comma-separated
    /// `host:port` of running expert workers (`cascadia worker
    /// --ep-worker-index N --ep-worker-count W --listen :port`). See
    /// `cascadia worker --help`.
    #[arg(long, value_delimiter = ',')]
    pub ep_workers: Vec<String>,

    /// Largest request body on every API route in MiB, /v1/decisions and
    /// /v1/systemone included (rendered chat prompt capped alike). See
    /// `cascadia worker --help`.
    #[arg(long, default_value_t = 1.0)]
    pub api_max_body_mb: f64,

    /// Append every decision pass (/v1/decisions and /v1/systemone; codec token ids + head
    /// layout) as JSONL to FILE, mode 0600. FILE must be a regular file (or absent).
    /// For parity checks only: the file holds request-derived data.
    #[arg(long)]
    pub decision_dump: Option<PathBuf>,

    /// Close --decision-dump for good once a request's lines would take the file past BYTES:
    /// neither that request nor any later one is written (whole lines only; a failed write closes
    /// it too). Default: unlimited.
    #[arg(long, value_name = "BYTES")]
    pub decision_dump_max_bytes: Option<u64>,

    /// Decision requests admitted at once, a pool separate from chat's; chat's pool plus N must
    /// fit the engine's 256-task pending queue. See `cascadia worker --help`. 1 to 240.
    #[arg(long, value_name = "N", default_value_t = cascadia_api::DEFAULT_MAX_CONCURRENT_DECISIONS, value_parser = parse_max_decision_requests)]
    pub max_decision_requests: usize,

    /// Stay up after the engine fails, refusing with a 5xx, instead of exiting for a restart.
    /// See `cascadia worker --help`.
    #[arg(long)]
    pub keep_serving_on_engine_failure: bool,
    /// Output-token limit for a request that sets none. Default: one context
    /// window. See `cascadia worker --help`.
    #[arg(long, value_name = "N")]
    pub default_max_tokens: Option<u32>,

    /// Temperature for a request that sets none (0..=2). Default: the model's
    /// `generation_config.json`, else 1.0; sycl-llama leaves it to
    /// llama-server, and ov-runtime, ov-dist-spec, gemma4 and qwen35 decode
    /// greedily. See `cascadia worker --help`.
    #[arg(long, value_name = "T")]
    pub default_temperature: Option<f32>,

    /// top_p for a request that sets none (0 < P <= 1). Default: the model's
    /// `generation_config.json`, else 1.0. See `cascadia worker --help`.
    #[arg(long, value_name = "P")]
    pub default_top_p: Option<f32>,

    /// Expert placement JSON (requires --ep-workers). See worker --help.
    #[arg(long)]
    pub ep_placement: Option<PathBuf>,

    /// Elastic memory posture — serve large allocations from file-backed
    /// mappings so RAM stays kernel-reclaimable (ramlab exp 198). See
    /// `cascadia worker --help` for `--elastic-min-mb` / `--elastic-pool-mb`
    /// tuning; `run` uses the measured defaults (1 MB threshold, pool on).
    /// On `--engine sycl-llama` this maps to GGML_STREAM_WEIGHTS=1 on the
    /// spawned llama-server (device-side weight streaming — O1 posture);
    /// the resolved llama-server build is probed for streaming support
    /// first (see --llama-bin).
    #[arg(long)]
    pub elastic: bool,

    /// Resident-weight VRAM budget for `--elastic` on sycl-llama, in GiB:
    /// `auto` keeps whatever fits resident on the GPU, `0` streams every
    /// layer (maximum packing). Passed to the child as
    /// GGML_STREAM_VRAM_MB. sycl-llama only; ignored without `--elastic`.
    #[arg(long, value_name = "auto|GiB", default_value_t = ElasticVram::Auto)]
    pub elastic_vram: ElasticVram,

    /// Expected co-tenant count for `--elastic` on sycl-llama: caps the
    /// child's automatic resident-weight budget at a 1/N share of the card
    /// (GGML_STREAM_VRAM_SHARE), so N co-loaded instances get an equal
    /// share instead of first-come-takes-all. Only applies to
    /// `--elastic-vram auto`; explicit budgets and
    /// GGML_STREAM_RESIDENT_LAYERS win. sycl-llama only; ignored without
    /// `--elastic`.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub elastic_share: Option<u32>,

    /// sycl-llama: speculative decoding with the model's own MTP (nextn)
    /// head (`--spec-type draft-mtp`). The target verifies every drafted
    /// token; needs a GGUF with nextn layers (e.g. Qwen3.8-27B). Biggest
    /// gain when `--elastic` streams weights: one pass yields several tokens.
    #[arg(long)]
    pub llama_mtp: bool,

    /// sycl-llama: optional draft model GGUF path (`--model-draft <PATH>`)
    /// for speculative decoding (e.g. DFlash-2 or small drafter GGUF).
    #[arg(long, value_name = "PATH")]
    pub llama_draft_model: Option<PathBuf>,

    /// sycl-llama: explicit speculative decoding type (`--spec-type <TYPE>`),
    /// e.g. `draft`, `draft-mtp`, `draft-dflash2`, `ngram-mod`.
    #[arg(long, value_name = "TYPE")]
    pub llama_spec_type: Option<String>,

    /// sycl-llama: maximum tokens drafted per step (`--spec-draft-n-max <N>`).
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..))]
    pub llama_draft_max: Option<u32>,

    /// sycl-llama: flash attention mode (`--flash-attn <auto|on|off>`).
    #[arg(long, value_name = "MODE")]
    pub llama_fa: Option<String>,

    /// sycl-llama: K cache quantization type (`--cache-type-k <f16|q8_0|q4_0|...>`).
    #[arg(long, value_name = "TYPE")]
    pub llama_kv_k: Option<String>,

    /// sycl-llama: V cache quantization type (`--cache-type-v <f16|q8_0|q4_0|...>`).
    #[arg(long, value_name = "TYPE")]
    pub llama_kv_v: Option<String>,

    /// sycl-llama: directory for disk-backed KV slot cache save/restore
    /// (`--slot-save-path <DIR>`), e.g. a high-endurance NVMe volume at
    /// `/var/cache/cascadia/kv`.
    #[arg(long, value_name = "DIR")]
    pub llama_slot_save_path: Option<PathBuf>,

    /// Path to a llama-server binary — sycl-llama engine only. Optional:
    /// resolved as --llama-bin > $CASCADIA_LLAMA_BIN > `llama-server` on
    /// PATH. See `cascadia worker --help`.
    #[arg(long)]
    pub llama_bin: Option<String>,

    /// Context size for the spawned llama-server (-c). sycl-llama only.
    #[arg(long, default_value_t = 4096)]
    pub llama_ctx: u32,

    /// Context window budget for staged sparse-moe engines (e.g. qwen4_moe,
    /// glm5, dsv4, inkling). Omit to let the engine choose the largest context
    /// fitting available memory (up to native 1,048,576 for qwen4_moe).
    #[arg(long)]
    pub max_seq: Option<usize>,

    /// GPU layers for the spawned llama-server (-ngl). sycl-llama only.
    #[arg(long, default_value_t = 99)]
    pub llama_ngl: u32,

    /// Extra raw arguments for the spawned llama-server. One value per
    /// occurrence, split on spaces: `--llama-args "-ctk q8_0 -fa on"`.
    /// Repeatable. sycl-llama only.
    #[arg(long, allow_hyphen_values = true, value_delimiter = ' ')]
    pub llama_args: Vec<String>,

    /// Experimental (sycl-llama): regex of layer tensors kept in pinned host
    /// memory the GPU reads in place (needs patch 0003; see --llama-args).
    #[arg(long, value_name = "REGEX")]
    pub llama_host_layers: Option<String>,

    /// Per-attempt llama-server health deadline (seconds). Default: auto =
    /// 60 + 8 per GiB of model file. sycl-llama only.
    #[arg(long, value_name = "SECS")]
    pub llama_load_timeout: Option<u64>,

    /// Extra load attempts when llama-server exits or hangs during load.
    /// sycl-llama only.
    #[arg(long, default_value_t = 1)]
    pub llama_load_retries: u32,
}

#[derive(Parser, Debug, Clone)]
pub struct CompletionsArgs {
    /// Shell to generate a completion script for.
    #[arg(value_enum)]
    pub shell: Shell,
}

impl WorkerArgs {
    /// Build a single-stage (`--rank 0 --total 1`) worker config from the
    /// reduced `cascadia run` surface, leaving every advanced knob at its
    /// `worker` default. Keeping this here (rather than spreading defaults
    /// into `cmd_run`) means `run` and `worker` can't silently drift.
    ///
    /// The knobs `run` also exposes are parameters, not post-construction
    /// patches: `cmd_run` overwriting them afterwards meant deleting a line
    /// here silently turned `cascadia run --prefix-cache-gb 0` back on.
    #[allow(clippy::too_many_arguments)]
    fn single_node(
        model: String,
        device: String,
        engine: EngineKind,
        api: String,
        prefix_cache_gb: Option<f64>,
        api_max_body_mb: f64,
        ep_workers: Vec<String>,
        ep_placement: Option<PathBuf>,
        decision_dump: Option<PathBuf>,
    ) -> Self {
        WorkerArgs {
            rank: 0,
            total: 1,
            layer_start: 0,
            layer_end: 0,
            model,
            served_model_name: None,
            listen: ":9100".into(),
            next: None,
            api: Some(api),
            device,
            engine,
            prefix_cache_gb,
            // `cascadia run` is single-process: the keep-alive only exists between pipeline ranks.
            gpu_keepalive_ms: 0,
            api_max_body_mb,
            decision_dump,
            decision_dump_max_bytes: None,
            max_decision_requests: cascadia_api::DEFAULT_MAX_CONCURRENT_DECISIONS,
            keep_serving_on_engine_failure: false,
            default_max_tokens: None,
            default_temperature: None,
            default_top_p: None,
            ep_workers,
            ep_worker_index: None,
            ep_worker_count: None,
            ep_placement,
            ov_cache_dir: None,
            ov_kv_precision: None,
            ov_dyn_quant_group: None,
            ov_performance_mode: None,
            ov_inference_precision: None,
            ov_num_streams: None,
            ov_num_threads: None,
            ov_allow_auto_batching: false,
            ov_execution_mode: None,
            ov_config: Vec::new(),
            elastic: false,
            elastic_min_mb: 1,
            elastic_pool_mb: 8192,
            npu_prefill_chunk_size: None,
            npu_max_prompt_len: None,
            npu_min_response_len: None,
            prefill_device: None,
            no_chunked_prefill: false,
            park_prefill: false,
            gemv_offload: false,
            draft_model: None,
            draft_device: None,
            spec_k: 5,
            prompt_lookup: 0,
            packed_slots: 0,
            packed_prefix: 0,
            cb: false,
            cb_cache_size: 0,
            cb_max_num_seqs: 0,
            cb_max_batched_tokens: 0,
            cb_dynamic_split_fuse: None,
            cb_prefix_caching: None,
            max_tokens: 64,
            advertise_engines: Vec::new(),
            advertise_device: None,
            top_k_override: None,
            routing_threshold: None,
            kv_prefix_cache_size: 0,
            max_cached_experts: 0,
            ffn_sparsity_threshold: 0.0,
            ffn_axpy_down: false,
            ffn_axpy_prebuild: false,
            ffn_sparsity_thresholds_file: None,
            ffn_sparsity_capture_dir: None,
            llama_bin: None,
            llama_ctx: 4096,
            max_seq: None,
            llama_ngl: 99,
            llama_args: Vec::new(),
            llama_host_layers: None,
            llama_load_timeout: None,
            llama_load_retries: 1,
            elastic_vram: ElasticVram::Auto,
            elastic_share: None,
            llama_mtp: false,
            llama_draft_model: None,
            llama_spec_type: None,
            llama_draft_max: None,
            llama_fa: None,
            llama_kv_k: None,
            llama_kv_v: None,
            llama_slot_save_path: None,
        }
    }
}

/// Default fixed total context length for NPU static-shape shards. Shared by
/// the clap default and the cpu-gpu "ignored" guard so they can't drift.
const DEFAULT_STATIC_CONTEXT: u32 = 1024;

#[derive(Parser, Debug, Clone)]
pub struct ShardArgs {
    /// HuggingFace repo id (e.g. unsloth/Meta-Llama-3.1-8B-Instruct), a local
    /// directory with safetensors + config.json, or — for the Gemma-4 /
    /// Qwen3.5-family (3.6 MoE, 3.8 dense) surgery paths — an
    /// already-exported OpenVINO IR directory.
    #[arg(long)]
    pub model: String,

    /// Output directory for the shard tree (will be created).
    #[arg(long, short = 'o')]
    pub output_dir: String,

    /// Number of pipeline stages to split the model into.
    #[arg(long)]
    pub num_stages: u32,

    /// Weight quantization. INT4 is the typical choice for Intel
    /// hardware; FP16 if NNCF is unavailable or you want max quality.
    #[arg(long, value_enum, default_value_t = ShardQuant::Int4)]
    pub quantization: ShardQuant,

    /// Deployment target. `npu` emits a stateless static-shape shard
    /// (no make_stateful, fixed seq/KV) that the NPU compiler accepts;
    /// `cpu-gpu` (default) emits the stateful dynamic-shape shard.
    #[arg(long, value_enum, default_value_t = ShardTarget::CpuGpu)]
    pub target: ShardTarget,

    /// NPU only: fixed query-window length. Must be 1 for `--target npu`
    /// (the runtime decodes one token per step); ignored otherwise.
    #[arg(long, default_value_t = 1)]
    pub static_seq: u32,

    /// NPU only: fixed total context length (past-KV length =
    /// static_context - static_seq); ignored without `--target npu`.
    #[arg(long, default_value_t = DEFAULT_STATIC_CONTEXT)]
    pub static_context: u32,

    /// NPU only: also emit a chunked-prefill IR variant with a fixed seq=N
    /// query window (openvino_prefill_model.xml). Enables `cascadia worker
    /// --prefill-device` phase-split execution (e.g. prefill on NPU, decode
    /// on CPU) and ~N× fewer prefill forwards even single-device. 0 = off.
    #[arg(long, default_value_t = 0)]
    pub static_prefill_seq: u32,

    /// torch default dtype during export. FP16 reduces memory and is
    /// required for `--target npu` (the runtime feeds KV as f16).
    #[arg(long, value_enum, default_value_t = ShardDtype::Fp16)]
    pub default_dtype: ShardDtype,

    /// Explicit per-stage layer boundaries, comma-separated. With
    /// `--num-stages 3 --layer-split 16,24` on a 32-layer model:
    /// stage 0 = [0,16), stage 1 = [16,24), stage 2 = [24,32).
    /// If omitted, layers are split uniformly.
    #[arg(long)]
    pub layer_split: Option<String>,

    /// Export only this stage index (debug). Useful for re-exporting
    /// one stage after a config tweak without re-running the others.
    #[arg(long)]
    pub stage: Option<u32>,

    /// Override the python interpreter used to run the bundled exporter.
    /// Defaults to `python3` then `python` on PATH.
    #[arg(long)]
    pub python: Option<String>,

    /// Skip the Python interpreter detection check (assumes the chosen
    /// interpreter has nncf, openvino, transformers, torch, safetensors
    /// installed). Use this if you know your env is good and want a
    /// faster start.
    #[arg(long)]
    pub skip_check: bool,
}

#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum ShardQuant {
    Fp16,
    Int4,
    Int4Asym,
    Int8,
}

impl ShardQuant {
    fn as_arg(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int4 => "int4",
            Self::Int4Asym => "int4_asym",
            Self::Int8 => "int8",
        }
    }
}

/// Deployment target for a shard. `npu` emits a stateless static-shape
/// shard the NPU compiler accepts; `cpu-gpu` emits the stateful shard.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardTarget {
    #[value(name = "cpu-gpu")]
    CpuGpu,
    Npu,
}

impl ShardTarget {
    fn as_arg(self) -> &'static str {
        match self {
            Self::CpuGpu => "cpu-gpu",
            Self::Npu => "npu",
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShardDtype {
    Fp16,
    Fp32,
}

impl ShardDtype {
    fn as_arg(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
        }
    }
}

/// OpenVINO performance hint (`PERFORMANCE_HINT`). These map to
/// `ov::hint::PerformanceMode` and are device-independent, so — unlike
/// `--ov-inference-precision`, whose valid set is device-specific (`bf16` /
/// `dynamic` vary per device) and is therefore left a free string for OV to
/// validate — we enumerate them and reject typos at parse time.
#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum OvPerformanceMode {
    #[value(name = "LATENCY")]
    Latency,
    #[value(name = "THROUGHPUT")]
    Throughput,
    #[value(name = "CUMULATIVE_THROUGHPUT")]
    CumulativeThroughput,
}

impl OvPerformanceMode {
    fn as_ov(self) -> &'static str {
        match self {
            Self::Latency => "LATENCY",
            Self::Throughput => "THROUGHPUT",
            Self::CumulativeThroughput => "CUMULATIVE_THROUGHPUT",
        }
    }
}

/// OpenVINO execution mode (`EXECUTION_MODE_HINT`). Maps to
/// `ov::hint::ExecutionMode`; device-independent, so enumerated like
/// [`OvPerformanceMode`].
#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum OvExecutionMode {
    #[value(name = "ACCURACY")]
    Accuracy,
    #[value(name = "PERFORMANCE")]
    Performance,
}

impl OvExecutionMode {
    fn as_ov(self) -> &'static str {
        match self {
            Self::Accuracy => "ACCURACY",
            Self::Performance => "PERFORMANCE",
        }
    }
}

/// Turn on the elastic memory posture if the subcommand asked for it, BEFORE
/// the async runtime starts. On Linux success this re-executes the process (the
/// call does not return); otherwise it returns and the run continues, with the
/// OV memory knobs still seeded via [`ov_perf_properties`]. Kept out of [`run`]
/// so `main` can call it while the process is still single-threaded — env
/// mutation and `execv` are only safe there.
pub fn activate_elastic_if_requested(cli: &Cli) {
    // sycl-llama's --elastic is the child's own device-side streaming
    // (GGML_STREAM_WEIGHTS); the host interposer would only intercept the
    // tiny cascadia parent's allocations and must not be inherited by
    // llama-server (its staging buffer needs plain anonymous pages).
    let (min_mb, pool_mb) = match &cli.cmd {
        Command::Worker(a) if a.elastic && a.engine != EngineKind::SyclLlama => {
            (a.elastic_min_mb, a.elastic_pool_mb)
        }
        Command::Run(a) if a.elastic && a.engine != EngineKind::SyclLlama => (1, 8192),
        _ => return,
    };
    if cascadia_elastic::is_active() {
        eprintln!("cascadia: elastic posture active (min={min_mb}MB pool={pool_mb}MB)");
        return;
    }
    let opts = cascadia_elastic::ElasticOpts {
        min_mb,
        pool_mb,
        dir: None,
    };
    match cascadia_elastic::activate(&opts) {
        // On Linux success execv never returns; AlreadyActive is handled above.
        Ok(cascadia_elastic::Activation::AlreadyActive) => {}
        // Windows in-process hook installed this call.
        Ok(cascadia_elastic::Activation::Activated) => {
            eprintln!(
                "cascadia: elastic posture active (in-process; min={min_mb}MB pool={pool_mb}MB)"
            );
        }
        Ok(cascadia_elastic::Activation::UnsupportedPlatform(why)) => {
            eprintln!("cascadia: --elastic interposer unavailable on this build: {why}");
        }
        Err(e) => {
            eprintln!(
                "cascadia: --elastic activation failed ({e}); continuing without the interposer"
            );
        }
    }
}

pub async fn run(cli: Cli) -> Result<()> {
    init_tracing(&cli.log_level);
    match cli.cmd {
        Command::Doctor(args) => cmd_doctor(args),
        Command::Run(args) => cmd_run(args).await,
        Command::Engines => cmd_engines(),
        Command::Worker(args) => cmd_worker(args).await,
        Command::Discover(args) => cmd_discover(args).await,
        Command::Shard(args) => cmd_shard(args).await,
        Command::ProfileDevices(args) => cmd_profile_devices(args),
        Command::ProfileStages(args) => cmd_profile_per_stage(args),
        Command::Place(args) => cmd_place(args),
        Command::RunPlacement(args) => cmd_run_placement(args).await,
        Command::Completions(args) => cmd_completions(args),
    }
}

async fn cmd_run(args: RunArgs) -> Result<()> {
    info!(model = %args.model, device = %args.device, engine = ?args.engine, "cascadia run (single machine)");
    cmd_worker(worker_from_run(args)).await
}

/// The one-stage worker `cascadia run` starts. Pure, so a `run` flag that
/// stops reaching the worker fails a test instead of being silently dropped.
fn worker_from_run(args: RunArgs) -> WorkerArgs {
    let mut worker = WorkerArgs::single_node(
        args.model,
        args.device,
        args.engine,
        args.api,
        args.prefix_cache_gb,
        args.api_max_body_mb,
        args.ep_workers,
        args.ep_placement,
        args.decision_dump,
    );
    worker.decision_dump_max_bytes = args.decision_dump_max_bytes;
    worker.max_decision_requests = args.max_decision_requests;
    worker.keep_serving_on_engine_failure = args.keep_serving_on_engine_failure;
    // Carry the elastic posture onto the worker so the OV memory-knob seeding
    // (ov_perf_properties) fires; the interposer itself was already activated
    // in main before the async runtime started.
    worker.elastic = args.elastic;
    worker.llama_bin = args.llama_bin;
    worker.llama_ctx = args.llama_ctx;
    worker.max_seq = args.max_seq;
    worker.llama_ngl = args.llama_ngl;
    worker.llama_args = args.llama_args;
    worker.llama_host_layers = args.llama_host_layers;
    worker.llama_load_timeout = args.llama_load_timeout;
    worker.llama_load_retries = args.llama_load_retries;
    worker.elastic_vram = args.elastic_vram;
    worker.elastic_share = args.elastic_share;
    worker.llama_mtp = args.llama_mtp;
    worker.llama_draft_model = args.llama_draft_model;
    worker.llama_spec_type = args.llama_spec_type;
    worker.llama_draft_max = args.llama_draft_max;
    worker.llama_fa = args.llama_fa;
    worker.llama_kv_k = args.llama_kv_k;
    worker.llama_kv_v = args.llama_kv_v;
    worker.llama_slot_save_path = args.llama_slot_save_path;
    worker.default_max_tokens = args.default_max_tokens;
    worker.default_temperature = args.default_temperature;
    worker.default_top_p = args.default_top_p;
    worker
}

fn cmd_completions(args: CompletionsArgs) -> Result<()> {
    let mut cmd = Cli::command();
    let bin = cmd.get_name().to_string();
    clap_complete::generate(args.shell, &mut cmd, bin, &mut std::io::stdout());
    Ok(())
}

fn init_tracing(level: &str) {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new(level));
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(true)
        .init();
}

fn cmd_engines() -> Result<()> {
    println!("  mock           deterministic word-echo engine for tests");
    println!("  ov-genai       single-stage openvino_genai.LLMPipeline; FastDraft + Prompt Lookup");
    println!("  ov-runtime     multi-stage stateful KV cache; pre-exported per-stage v3+ shards");
    println!("  ov-dist-spec   multi-stage spec decode (mask-based KV rewind); v5 shards");
    println!("  gemma4         Gemma 4 multi-stage (per-layer-type attn, KV-sharing, PLI, sliding window); gemma4_cached_v1.x shards");
    println!("  sparse-moe     sparse mixture-of-experts on CPU: Kimi K2.6 (AVX-512 int4 GEMM), MiniMax-M2 (OV-IR shells), GLM-5 / DeepSeek-V4 / Inkling / Qwen4-MoE (Rust shells + int4 mmap experts, N-rank pipeline)");
    println!("  sycl-llama     external llama.cpp SYCL server (GGUF, spawned subprocess); bin via --llama-bin / CASCADIA_LLAMA_BIN / PATH; --elastic = GGML_STREAM_WEIGHTS device-side streaming (needs a streaming build, scripts/build-llama-stream.sh)");
    println!("  qwen35         Qwen3.5-family staged chain (GatedDeltaNet; 3.5/3.6 MoE or 3.8 dense); qwen3_5* IR-surgery shards (alias: qwen36-moe)");
    Ok(())
}

/// Unix-domain-socket address form (#17): `unix:/path.sock`, an absolute
/// path, or a `.sock`-suffixed name. Valid for --listen/--next (in-host
/// pipeline hand-offs); NOT for --api (HTTP stays TCP). The rule itself is
/// owned by the transport (`TransportAddr`).
fn is_unix_addr(s: &str) -> bool {
    TransportAddr::from_host_port(s, 0).is_unix()
}

fn parse_addr(s: &str, default_host: &str) -> Result<(String, u16)> {
    // A UDS address travels whole in the host slot with port 0 — the
    // transport layer classifies it again (TransportAddr::from_host_port).
    // Parsing through TransportAddr rejects an empty `unix:` path here,
    // up front, instead of at bind/connect time.
    match s.parse::<TransportAddr>()? {
        TransportAddr::Unix(_) => Ok((s.to_string(), 0)),
        TransportAddr::Tcp { host, port } if host.is_empty() => {
            Ok((default_host.to_string(), port))
        }
        TransportAddr::Tcp { host, port } => Ok((host, port)),
    }
}

/// Pick the OV plugin's CACHE_DIR for this worker.
///
/// Resolution order:
/// 1. If `arg` is `Some("")`, return `None` (explicit disable).
/// 2. If `arg` is `Some(path)`, return `Some(path)` (operator override).
/// 3. If `arg` is `None`, return the platform user-cache dir +
///    `cascadia/ov-cache` (Linux: `~/.cache/cascadia/ov-cache`,
///    macOS: `~/Library/Caches/cascadia/ov-cache`, Windows:
///    `%LOCALAPPDATA%/cascadia/ov-cache`).
/// 4. If even the platform default isn't resolvable, return `None`
///    (the OV plugin then runs without a cache — pre-PR behaviour).
///
/// The implicit default exists because a cold ov-genai LLMPipeline
/// compile on Intel iGPU takes ~20 s for a 1.7 B model (measured on
/// Lunar Lake), versus ~1 s when the cache is warm. PowerInfer's
/// SmallThinker fork ships an equivalent default in `llama-cli`. We
/// match that operator UX.
fn resolve_ov_cache_dir(arg: Option<&str>) -> Option<String> {
    match arg {
        Some("") => None,
        Some(p) => Some(p.to_string()),
        None => dirs::cache_dir().map(|p| {
            p.join("cascadia")
                .join("ov-cache")
                .to_string_lossy()
                .into_owned()
        }),
    }
}

/// Byte budget for the qwen35 prefix cache: the flag when given (0 = off), else the smaller
/// of 16 GiB and a quarter of physical RAM (a 64 GB box gets 16 GiB, a 32 GB UMA box 8 GiB —
/// the weights already take 16-28 GB there).
fn resolve_prefix_cache_bytes(flag: Option<f64>) -> Result<usize> {
    resolve_prefix_cache_bytes_with(physical_ram_bytes(), flag)
}

/// Physical RAM in bytes, or `None` when the platform does not report it
/// (containers, unsupported targets) — a figure of 0 is "unreadable", not
/// "no memory".
fn physical_ram_bytes() -> Option<u64> {
    use sysinfo::{MemoryRefreshKind, RefreshKind, System};
    let total = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    )
    .total_memory();
    (total > 0).then_some(total)
}

/// [`resolve_prefix_cache_bytes`] with the RAM figure injected (`None` =
/// unreadable), so the sizing decisions are testable off the host's memory.
fn resolve_prefix_cache_bytes_with(ram: Option<u64>, flag: Option<f64>) -> Result<usize> {
    const GIB: f64 = (1u64 << 30) as f64;
    let default = cascadia_engine_openvino::prefix_cache::DEFAULT_PREFIX_CACHE_BYTES;
    match flag {
        Some(gb) if !gb.is_finite() || gb < 0.0 => Err(anyhow!(
            "--prefix-cache-gb must be a finite, non-negative number (got {gb})"
        )),
        // `as usize` saturates, so an unbounded value would become usize::MAX
        // and the LRU would never evict. Physical RAM is the ceiling — the
        // weights and the OS live in the same RAM as the snapshots.
        Some(gb) if ram.is_some_and(|r| gb * GIB > r as f64) => {
            let ram_gib = ram.unwrap_or(0) as f64 / GIB;
            Err(anyhow!(
                "--prefix-cache-gb {gb} exceeds this machine's physical RAM ({ram_gib:.1} GiB), \
                 which the model weights already share — pick a smaller budget (0 disables)"
            ))
        }
        Some(gb) => {
            if ram.is_none() {
                warn!(
                    "physical RAM is unreadable here; accepting --prefix-cache-gb {gb} unvalidated"
                );
            }
            Ok((gb * GIB) as usize)
        }
        None => match ram {
            Some(ram) => Ok((default as f64).min(ram as f64 / 4.0) as usize),
            None => {
                warn!(
                    default_gib = default >> 30,
                    "physical RAM is unreadable here; using the full default prefix-cache budget"
                );
                Ok(default)
            }
        },
    }
}

/// `--api-max-body-mb` → bytes; 0/negative/non-finite are configuration errors (0 would make
/// every real request a 413, inf would remove the cap).
fn resolve_api_max_body_bytes(mb: f64) -> Result<usize> {
    if !mb.is_finite() || mb <= 0.0 || mb > 4096.0 {
        return Err(anyhow!(
            "--api-max-body-mb must be a finite number in (0, 4096] (got {mb})"
        ));
    }
    Ok((mb * (1u64 << 20) as f64) as usize)
}

/// The `--default-max-tokens` / `--default-temperature` / `--default-top-p`
/// flags, as one value so `run-placement` can forward them to the API head.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenerationDefaultFlags {
    pub max_tokens: Option<u32>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
}

impl GenerationDefaultFlags {
    /// The worker flags that reproduce this value (empty when both unset).
    pub fn to_argv(self) -> Vec<String> {
        let mut a = Vec::new();
        if let Some(n) = self.max_tokens {
            a.extend(["--default-max-tokens".to_string(), n.to_string()]);
        }
        if let Some(t) = self.temperature {
            a.extend(["--default-temperature".to_string(), t.to_string()]);
        }
        if let Some(p) = self.top_p {
            a.extend(["--default-top-p".to_string(), p.to_string()]);
        }
        a
    }
}

/// `--default-temperature` outside 0..=2 and `--default-top-p` outside
/// (0, 1] (the OpenAI ranges), and `--default-max-tokens 0`, are
/// configuration errors, reported before the model loads.
fn validate_generation_default_flags(flags: GenerationDefaultFlags) -> Result<()> {
    let GenerationDefaultFlags {
        max_tokens,
        temperature,
        top_p,
    } = flags;
    if let Some(p) = top_p {
        if !(p > 0.0 && p <= 1.0) {
            return Err(anyhow!(
                "--default-top-p must be a number in (0, 1] (got {p})"
            ));
        }
    }
    if let Some(t) = temperature {
        if !(0.0..=2.0).contains(&t) {
            return Err(anyhow!(
                "--default-temperature must be a number in [0, 2] (got {t})"
            ));
        }
    }
    if max_tokens == Some(0) {
        return Err(anyhow!("--default-max-tokens must be at least 1 (got 0)"));
    }
    Ok(())
}

/// ov-genai's NPU static-shape defaults (OpenVINO GenAI NPU guide): the
/// pipeline's context is `MAX_PROMPT_LEN + MIN_RESPONSE_LEN`.
const OVGENAI_NPU_MAX_PROMPT_LEN: u32 = 1024;
const OVGENAI_NPU_MIN_RESPONSE_LEN: u32 = 128;

/// The source label of an ov-genai NPU window.
const NPU_WINDOW_SOURCE: &str =
    "MAX_PROMPT_LEN + MIN_RESPONSE_LEN (--npu-max-prompt-len, --npu-min-response-len, --ov-config)";

/// The source label of an ov-runtime `--packed-slots` window.
const PACKED_WINDOW_SOURCE: &str =
    "per-slot KV region ((static_context - 1 - packed_prefix) / packed_slots)";

/// The source label of a staged sparse-moe context budget.
const SPARSE_MOE_WINDOW_SOURCE: &str =
    "sparse-moe context budget (--max-seq, CASCADIA_<FAMILY>_MAX_SEQ, else the family's default)";

/// Where a resolved [`cascadia_api::GenerationDefaults`] value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DefaultSource {
    /// The `--default-*` flag named.
    Flag(&'static str),
    /// The engine's own window, named by what sets it.
    EngineWindow(&'static str),
    /// `config.json`'s context window.
    ConfigJson,
    /// `generation_config.json`'s sampling value.
    GenerationConfig,
    /// None of the above: 4096 tokens, or the OpenAI default 1.
    Fallback,
}

impl DefaultSource {
    /// The name in the startup log line.
    fn label(self) -> &'static str {
        match self {
            Self::Flag(name) | Self::EngineWindow(name) => name,
            Self::ConfigJson => "config.json",
            Self::GenerationConfig => "generation_config.json",
            Self::Fallback => "fallback",
        }
    }
}

/// Where each resolved [`cascadia_api::GenerationDefaults`] value came from,
/// for the startup log line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GenerationDefaultSources {
    max_tokens: DefaultSource,
    temperature: DefaultSource,
    top_p: DefaultSource,
}

/// The engine's own window, when it has one tighter than `config.json`:
/// sycl-llama's child runs with `-c --llama-ctx`; ov-genai on NPU compiles
/// `MAX_PROMPT_LEN + MIN_RESPONSE_LEN` (each from the plugin properties the
/// engine gets, so `--npu-*` or a later `--ov-config` entry, last write wins
/// and the key matched without regard to case; else ov-genai's default, so
/// 1024 + 128 when neither is set); an ov-runtime NPU export has a fixed
/// `static_context` KV; a staged sparse-moe model (qwen4_moe, glm5,
/// deepseek_v4, inkling) has the context budget its engine resolves.
///
/// Returns the default answer limit, the context window and its source. They
/// are the same number except with `--packed-slots`, where the limit is one
/// slot's region and the window adds the shared prefix (see below).
fn engine_window(
    args: &WorkerArgs,
    info: &cascadia_api::ModelGenerationInfo,
) -> Option<(u32, u32, &'static str)> {
    let same = |(w, src): (u32, &'static str)| (w, w, src);
    match args.engine {
        EngineKind::SyclLlama => {
            (args.llama_ctx > 0).then_some(same((args.llama_ctx, "--llama-ctx")))
        }
        EngineKind::OvGenai if device_is_npu(&args.device) => {
            let props = ov_perf_properties(args);
            let prop = |key: &str| {
                props
                    .iter()
                    .rev()
                    .find(|(k, _)| k.eq_ignore_ascii_case(key))
                    .and_then(|(_, v)| v.trim().parse::<u32>().ok())
            };
            let prompt = prop("MAX_PROMPT_LEN")
                .or(args.npu_max_prompt_len)
                .unwrap_or(OVGENAI_NPU_MAX_PROMPT_LEN);
            let response = prop("MIN_RESPONSE_LEN")
                .or(args.npu_min_response_len)
                .unwrap_or(OVGENAI_NPU_MIN_RESPONSE_LEN);
            // A computed 0 is no window: fall through (and clamp nothing).
            let window = prompt.saturating_add(response);
            (window > 0).then_some(same((window, NPU_WINDOW_SOURCE)))
        }
        // A 0 is no window. With --packed-slots each request gets one slot's
        // region of the static KV, by the engine's own formula
        // (`PackedKv::new`): the prefix is clamped to leave a row per slot.
        // The region is the default answer limit and the window. The packed
        // engine does not end a request when its region fills (it slides the
        // region, `PackedKv::absorb_row`), so the window must not pass it: a
        // slot that reuses k shared-prefix tokens could hold k more, but one
        // that reuses none starts sliding at the region. Requests that reuse
        // the prefix therefore end up to k tokens early, with `length`.
        EngineKind::OvRuntime => info.static_context.filter(|&c| c > 0).and_then(|c| {
            if args.packed_slots == 0 {
                return Some(same((c, "stage_config.json static_context")));
            }
            let slots = args.packed_slots;
            let past_len = c - 1;
            let prefix = args.packed_prefix.min(past_len.saturating_sub(slots));
            let region = (past_len - prefix) / slots;
            (region > 0).then_some((region, region, PACKED_WINDOW_SOURCE))
        }),
        // The staged families end at this budget themselves; the others read
        // no --max-seq.
        EngineKind::SparseMoe => cascadia_engine_sparse_moe::context_budget(
            std::path::Path::new(&args.model),
            args.max_seq,
            args.total,
        )
        .map(|n| {
            same((
                u32::try_from(n).unwrap_or(u32::MAX),
                SPARSE_MOE_WINDOW_SOURCE,
            ))
        }),
        _ => None,
    }
}

/// `config.json`'s window as the engine's own prompt check reads it:
/// ov-runtime, ov-dist-spec, gemma4 and qwen35 end at the stated one, without
/// the RoPE scaling that `info` applies.
fn config_window(args: &WorkerArgs, info: &cascadia_api::ModelGenerationInfo) -> Option<u32> {
    let dir = std::path::Path::new(&args.model);
    match args.engine {
        EngineKind::OvRuntime | EngineKind::OvDistSpec | EngineKind::Gemma4 => {
            cascadia_engine_openvino::pipeline_model_window(dir)
        }
        // Not read when `info` found no window: the reader warns about that,
        // and the engine has already done so.
        EngineKind::Qwen36Moe => info
            .context_window
            .and_then(|_| cascadia_engine_openvino::qwen36::read_max_ctx(dir))
            .and_then(|w| u32::try_from(w).ok()),
        _ => info.context_window,
    }
}

/// The server's values for unset `max_tokens` / `temperature` / `top_p`
/// `max_tokens = flag ?? engine window ??
/// config.json window ?? 4096`, `temperature = flag ?? generation_config.json
/// ?? 1.0`, `top_p = flag ?? generation_config.json ?? 1.0`, a file value out
/// of the OpenAI range counting as absent (see [`file_sampling_warnings`]).
/// `context_window` is the engine or config.json window only.
fn resolve_generation_defaults(
    args: &WorkerArgs,
    info: &cascadia_api::ModelGenerationInfo,
) -> (cascadia_api::GenerationDefaults, GenerationDefaultSources) {
    let window = engine_window(args, info)
        .map(|(limit, w, src)| (limit, w, DefaultSource::EngineWindow(src)))
        .or_else(|| config_window(args, info).map(|w| (w, w, DefaultSource::ConfigJson)));
    let (max_tokens, max_tokens_src) = args
        .default_max_tokens
        .map(|n| (n, DefaultSource::Flag("--default-max-tokens")))
        .or(window.map(|(limit, _, src)| (limit, src)))
        .unwrap_or((cascadia_api::DEFAULT_MAX_TOKENS, DefaultSource::Fallback));
    let (temperature, temperature_src) = args
        .default_temperature
        .map(|t| (t, DefaultSource::Flag("--default-temperature")))
        .or_else(|| {
            info.temperature
                .filter(|t| temperature_in_range(*t))
                .map(|t| (t, DefaultSource::GenerationConfig))
        })
        .unwrap_or((1.0, DefaultSource::Fallback));
    let (top_p, top_p_src) = args
        .default_top_p
        .map(|p| (p, DefaultSource::Flag("--default-top-p")))
        .or_else(|| {
            info.top_p
                .filter(|p| top_p_in_range(*p))
                .map(|p| (p, DefaultSource::GenerationConfig))
        })
        .unwrap_or((1.0, DefaultSource::Fallback));
    (
        cascadia_api::GenerationDefaults {
            max_tokens,
            temperature,
            temperature_unset: temperature_src == DefaultSource::Fallback,
            top_p,
            context_window: window.map(|(_, w, _)| w),
        },
        GenerationDefaultSources {
            max_tokens: max_tokens_src,
            temperature: temperature_src,
            top_p: top_p_src,
        },
    )
}

/// The startup log's temperature / top_p source for an engine that decodes
/// greedily (see [`sampling_log_label`]).
const GREEDY_SAMPLING_LABEL: &str = "unused: this engine decodes greedily";

/// The source the startup log names for the temperature / top_p default.
/// ov-runtime, ov-dist-spec, gemma4 and qwen35 take the argmax and read
/// neither, so for them it says so instead of naming a flag or
/// `generation_config.json` value they never apply. Pure.
fn sampling_log_label(engine: EngineKind, src: DefaultSource) -> &'static str {
    match engine {
        EngineKind::OvRuntime
        | EngineKind::OvDistSpec
        | EngineKind::Gemma4
        | EngineKind::Qwen36Moe => GREEDY_SAMPLING_LABEL,
        // Nothing sets it, so nothing is sent: llama-server's own default.
        EngineKind::SyclLlama if src == DefaultSource::Fallback => {
            "unset: llama-server's own default"
        }
        EngineKind::Mock | EngineKind::OvGenai | EngineKind::SparseMoe | EngineKind::SyclLlama => {
            src.label()
        }
    }
}

/// The temperature / top_p value the startup log shows. sycl-llama sends no
/// value nobody set, so its fallback is not what llama-server runs at: shown
/// as `unset`. Every other value prints as tracing prints an f32. Pure.
fn sampling_log_value(engine: EngineKind, src: DefaultSource, value: f32) -> String {
    if engine == EngineKind::SyclLlama && src == DefaultSource::Fallback {
        "unset".to_string()
    } else {
        format!("{:?}", value as f64)
    }
}

/// The OpenAI temperature range, 0..=2.
fn temperature_in_range(t: f32) -> bool {
    (0.0..=2.0).contains(&t)
}

/// The OpenAI top_p range, (0, 1].
fn top_p_in_range(p: f32) -> bool {
    p > 0.0 && p <= 1.0
}

/// Warnings for `generation_config.json` sampling values outside the OpenAI
/// ranges (temperature 0..=2, top_p (0, 1]) that no flag replaces: such a
/// value is ignored (the default falls back to 1.0), and the warning says so.
fn file_sampling_warnings(
    args: &WorkerArgs,
    info: &cascadia_api::ModelGenerationInfo,
) -> Vec<String> {
    let mut w = Vec::new();
    if let Some(t) = info.temperature {
        if args.default_temperature.is_none() && !temperature_in_range(t) {
            w.push(format!(
                "generation_config.json temperature {t} is outside 0..=2; ignoring it and \
                 using 1.0 (set --default-temperature to choose)"
            ));
        }
    }
    if let Some(p) = info.top_p {
        if args.default_top_p.is_none() && !top_p_in_range(p) {
            w.push(format!(
                "generation_config.json top_p {p} is outside (0, 1]; ignoring it and using \
                 1.0 (set --default-top-p to choose)"
            ));
        }
    }
    w
}

/// The startup warning when speculative decoding meets a default
/// temperature above 0, for requests that omit `temperature`:
/// sparse-moe's (`--prompt-lookup`) runs only at temperature <= 0, so it is
/// off for them; ov-genai's (`--draft-model` / `--prompt-lookup`) now
/// samples, so its output is no longer the greedy one.
fn spec_decode_sampling_warning(args: &WorkerArgs, default_temperature: f32) -> Option<String> {
    if default_temperature <= 0.0 {
        return None;
    }
    match args.engine {
        // Multi-stage sparse-moe ignores --prompt-lookup (see build_builder).
        EngineKind::SparseMoe if args.total == 1 && args.prompt_lookup > 0 => Some(format!(
            "sparse-moe speculative decoding runs only at temperature 0; requests that omit \
             temperature get {default_temperature} and decode without it. Pass \
             --default-temperature 0 to keep it on"
        )),
        EngineKind::OvGenai if args.draft_model.is_some() || args.prompt_lookup > 0 => {
            let flag = if args.draft_model.is_some() {
                "--draft-model"
            } else {
                "--prompt-lookup"
            };
            Some(format!(
                "ov-genai {flag} decoding samples at temperature {default_temperature} for \
                 requests that omit temperature (it was greedy before). Pass \
                 --default-temperature 0 for the greedy output"
            ))
        }
        _ => None,
    }
}

/// True when `device` names an OpenVINO NPU plugin (e.g. "NPU", "NPU.0").
/// NPU-only plugin properties error if passed to a non-NPU plugin, so the
/// gate below strips them unless this returns true. Matching the issue #13
/// contract, the check is a case-insensitive `starts_with("NPU")`; compound
/// AUTO/HETERO device strings that merely mention NPU are deliberately not
/// treated as NPU targets.
fn device_is_npu(device: &str) -> bool {
    device.trim().to_ascii_uppercase().starts_with("NPU")
}

/// Translate the `--ov-*` / `--npu-*` performance flags on `args` into the
/// `(key, value)` OpenVINO plugin properties fed to the OV engine builders.
/// General hints apply to any engine; the NPU-only knobs are emitted only for
/// an NPU device on the `ov-genai` engine (the sole engine that routes them
/// through an `ov::genai` LLMPipeline — see the NPU block below). Returns
/// entries in a stable order (general hints first, NPU knobs last) so callers
/// and tests see a deterministic list.
fn ov_perf_properties(args: &WorkerArgs) -> Vec<(String, String)> {
    let mut props: Vec<(String, String)> = Vec::new();

    // Elastic posture seeds memory-frugal OV props FIRST (lowest priority), so a
    // typed --ov-* flag or an explicit --ov-config for the same key still wins.
    // On Windows these knobs are the whole memory story (no interposer); on
    // Linux they stack with the preloaded allocator (cascadia-elastic).
    if args.elastic {
        props.extend(cascadia_elastic::ov_memory_props());
    }

    // General performance hints. PERFORMANCE_HINT / INFERENCE_PRECISION_HINT /
    // EXECUTION_MODE_HINT are plugin-agnostic ov::hint properties. NUM_STREAMS,
    // INFERENCE_NUM_THREADS (CPU-oriented) and ALLOW_AUTO_BATCHING (GPU/AUTO)
    // are only effective on the plugins that own them; they are opt-in, so we
    // forward the user's request verbatim and let OV accept or reject it rather
    // than second-guessing the target device here.
    if let Some(mode) = args.ov_performance_mode {
        props.push(("PERFORMANCE_HINT".into(), mode.as_ov().into()));
    }
    if let Some(prec) = &args.ov_inference_precision {
        props.push(("INFERENCE_PRECISION_HINT".into(), prec.clone()));
    }
    if let Some(n) = args.ov_num_streams {
        props.push(("NUM_STREAMS".into(), n.to_string()));
    }
    if let Some(n) = args.ov_num_threads {
        props.push(("INFERENCE_NUM_THREADS".into(), n.to_string()));
    }
    if args.ov_allow_auto_batching {
        props.push(("ALLOW_AUTO_BATCHING".into(), "true".into()));
    }
    if let Some(mode) = args.ov_execution_mode {
        props.push(("EXECUTION_MODE_HINT".into(), mode.as_ov().into()));
    }

    // NPU-only knobs. These are ov::genai LLMPipeline convenience keys — the
    // GenAI NPU path consumes MAX_PROMPT_LEN / MIN_RESPONSE_LEN and drives the
    // NPUW LLM pipeline (NPUW_LLM_PREFILL_CHUNK_SIZE). Only the ov-genai engine
    // routes properties through an LLMPipeline; every other OV engine compiles
    // via raw ov::Core::compile_model, which does not understand these keys (it
    // rejects or ignores them). So gate on BOTH the device (NPU) and the engine
    // (ov-genai). Keeping the gate here (single source of truth) means the
    // builders and the C++ shim never see an NPU key on a run that can't use it.
    let npu_ok = device_is_npu(&args.device) && matches!(args.engine, EngineKind::OvGenai);
    if npu_ok {
        if let Some(n) = args.npu_prefill_chunk_size {
            props.push(("NPUW_LLM_PREFILL_CHUNK_SIZE".into(), n.to_string()));
        }
        if let Some(n) = args.npu_max_prompt_len {
            props.push(("MAX_PROMPT_LEN".into(), n.to_string()));
        }
        if let Some(n) = args.npu_min_response_len {
            props.push(("MIN_RESPONSE_LEN".into(), n.to_string()));
        }
    }

    // Raw `--ov-config KEY=VALUE` passthrough, applied LAST. A later entry for a
    // key already present (from a typed flag or an earlier --ov-config) wins:
    // OV takes a map, so we dedupe keeping the last write. NPU-prefixed keys go
    // through the same device+engine gate as the typed NPU flags — passing one
    // on a CPU run would make OV reject the whole property set, so drop it with
    // a warning instead (parity with warn_ignored_ov_perf_flags). Malformed
    // entries are already rejected at parse time (see parse_ov_config).
    for (key, value) in parse_ov_config(&args.ov_config) {
        if key.to_ascii_uppercase().starts_with("NPU") && !npu_ok {
            eprintln!(
                "warning: ignoring --ov-config {key}={value}: NPU-prefixed keys \
                 apply only to --engine ov-genai on an NPU device"
            );
            continue;
        }
        props.retain(|(k, _)| k != &key);
        props.push((key, value));
    }

    props
}

/// Largest `--max-decision-requests`: every admitted request can have a pass queued in the
/// engine, so the decision pool plus chat's must fit its pending queue, or decisions would fill
/// it and chat would get `QueueFull` 503s. This bound assumes chat's default pool
/// ([`cascadia_api::DEFAULT_MAX_CONCURRENT`]); [`check_admission_fits`] checks the real one.
const MAX_DECISION_REQUESTS: usize =
    cascadia_engine_openvino::dist_spec::MAX_PENDING_TASKS - cascadia_api::DEFAULT_MAX_CONCURRENT;

/// `--max-decision-requests`: a whole number from 1 to [`MAX_DECISION_REQUESTS`]. Zero would
/// refuse every decision with a 503 that reads like load, so it is a startup error instead.
fn parse_max_decision_requests(s: &str) -> Result<usize, String> {
    let range = format!("a whole number from 1 to {MAX_DECISION_REQUESTS}");
    match s.parse::<usize>() {
        Ok(0) => Err("must be at least 1 (0 would refuse every decision request)".into()),
        Ok(n) if n > MAX_DECISION_REQUESTS => Err(format!(
            "must be at most {MAX_DECISION_REQUESTS}: chat's {} permits (by default) plus N must \
             fit the engine's {}-task pending queue",
            cascadia_api::DEFAULT_MAX_CONCURRENT,
            cascadia_engine_openvino::dist_spec::MAX_PENDING_TASKS,
        )),
        Ok(n) => Ok(n),
        // Past usize too: the same bound, never a panic later in `Semaphore::new`.
        Err(_) if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) => {
            Err(format!("must be at most {MAX_DECISION_REQUESTS} ({range})"))
        }
        Err(_) => Err(format!("{s:?} is not {range}")),
    }
}

/// Chat's pool (`CASCADIA_API_MAX_CONCURRENT`) plus the decision pool must fit the engine's
/// pending queue, for the same reason as [`MAX_DECISION_REQUESTS`]. Only a server that serves
/// /v1/decisions has a decision pool to fit; without one any chat pool is accepted.
fn check_admission_fits(chat: usize, decisions: usize, decisions_served: bool) -> Result<()> {
    let queue = cascadia_engine_openvino::dist_spec::MAX_PENDING_TASKS;
    if decisions_served && chat.saturating_add(decisions) > queue {
        return Err(anyhow!(
            "CASCADIA_API_MAX_CONCURRENT ({chat}) plus --max-decision-requests ({decisions}) must \
             be at most {queue}, the engine's pending-task queue, or decisions could fill it and \
             chat would get QueueFull 503s; lower one of them"
        ));
    }
    Ok(())
}

/// clap value-parser for `--ov-config`: require a `KEY=VALUE` shape with a
/// non-empty key, so `--ov-config foo` or `--ov-config =x` fail with a clear
/// message at parse time rather than being silently dropped later. The value
/// may be empty (some OV keys accept an empty string) and may contain `=`.
fn validate_ov_config(s: &str) -> Result<String, String> {
    match s.split_once('=') {
        Some((k, _)) if !k.trim().is_empty() => Ok(s.to_string()),
        Some(_) => Err("empty key before '=' (expected KEY=VALUE)".into()),
        None => Err(format!("missing '=' in {s:?} (expected KEY=VALUE)")),
    }
}

/// Split `KEY=VALUE` passthrough entries into `(key, value)` pairs. Parse
/// validation (non-empty key, an `=` present) happens in clap via
/// [`validate_ov_config`]; this is the infallible post-parse split, so a bad
/// entry here would be a validator bug, not user error. The value MAY contain
/// further `=` (e.g. a device string), so we split on the FIRST `=` only.
fn parse_ov_config(entries: &[String]) -> Vec<(String, String)> {
    entries
        .iter()
        .filter_map(|e| {
            let (k, v) = e.split_once('=')?;
            let k = k.trim();
            if k.is_empty() {
                None
            } else {
                Some((k.to_string(), v.to_string()))
            }
        })
        .collect()
}

/// The chat template the API renders for `engine` serving `model` (each
/// engine's export layout keeps it in a different place).
fn api_chat_template(engine: EngineKind, model: &str) -> cascadia_api::ChatTemplateConfig {
    match engine {
        // ov-genai: render the template API-side so enable_thinking is
        // honored; the engine sets apply_chat_template=false so ov-genai
        // doesn't double-wrap (build_builder mirrors via with_prompt_pretemplated).
        EngineKind::OvGenai => ovgenai_chat_template(model),
        // qwen36 surgery trees keep chat_template.jinja at the model
        // root with no tokenizer_config.json.
        EngineKind::Qwen36Moe => {
            cascadia_api::load_chat_template_config_at(std::path::Path::new(model))
        }
        EngineKind::SyclLlama => cascadia_api::ChatTemplateConfig::default(),
        // sparse-moe exports (dsv4) keep the tokenizer files and
        // chat_template.jinja at the model root, not in a tokenizer/
        // subdir. Read the root first; fall back to the subdir layout so
        // other sparse-moe models (MiniMax-M2) that ship a tokenizer/
        // subdir still resolve their template.
        EngineKind::SparseMoe => {
            let root = cascadia_api::load_chat_template_config_at(std::path::Path::new(model));
            if root.template.is_some() {
                root
            } else {
                cascadia_api::load_chat_template_config(std::path::Path::new(model))
            }
        }
        _ => cascadia_api::load_chat_template_config(std::path::Path::new(model)),
    }
}

/// The marker dialect the API translates for `engine` serving `model`: the
/// model's special-token message framing, read from the template the API
/// renders and its tokenizer_config.json. `cmd_worker` loads it once and uses
/// it for both the API and the engines' stop check: with a dialect the
/// engine's text isn't the text the API matches stops against, so the engine
/// must not end an answer at a `stop` match itself (a cancel still works).
fn model_marker_dialect(engine: EngineKind, model: &str) -> Option<cascadia_api::MarkerDialect> {
    let template = api_chat_template(engine, model).template;
    cascadia_api::MarkerDialect::load(std::path::Path::new(model), template.as_deref())
}

/// Load a whole-model chat template for ov-genai, tolerating both layouts:
/// `tokenizer/tokenizer_config.json` (HF subdir) and a root-level
/// `tokenizer_config.json` / `chat_template.jinja` (OV int4 exports).
fn ovgenai_chat_template(model: &str) -> cascadia_api::ChatTemplateConfig {
    let p = std::path::Path::new(model);
    let sub = cascadia_api::load_chat_template_config(p);
    if sub.template.is_some() {
        sub
    } else {
        cascadia_api::load_chat_template_config_at(p)
    }
}

/// Warn when a performance flag the user explicitly set will be silently
/// ignored for the chosen engine/device, so an ineffective flag is visible at
/// runtime instead of vanishing (mirrors the `--ffn-sparsity-capture-dir`
/// warning in `build_builder`'s sparse-moe arm).
/// `--cb` targeting the CPU plugin specifically.
///
/// Deliberately an exact match rather than a prefix: `AUTO`/`HETERO` strings
/// that may resolve to CPU are not flagged, because we cannot tell at
/// parse time what the plugin will pick.
fn cb_on_plain_cpu(args: &WorkerArgs) -> bool {
    args.cb && args.device.trim().eq_ignore_ascii_case("CPU")
}

fn warn_ignored_ov_perf_flags(args: &WorkerArgs) {
    // NPU LLM knobs apply only to ov-genai on an NPU device (see
    // `ov_perf_properties`). If the user set one but that gate won't fire, the
    // value is dropped — say so, or they chase a shape/truncation bug with no
    // signal pointing at the ignored flag.
    let npu_flag_set = args.npu_prefill_chunk_size.is_some()
        || args.npu_max_prompt_len.is_some()
        || args.npu_min_response_len.is_some();
    let npu_gate_open = device_is_npu(&args.device) && matches!(args.engine, EngineKind::OvGenai);
    if npu_flag_set && !npu_gate_open {
        tracing::warn!(
            engine = ?args.engine,
            device = %args.device,
            "ignoring --npu-* flags: NPU LLM knobs apply only with \
             --engine ov-genai on an NPU device"
        );
    }

    // The prefix cache lives in the qwen35 engine; no other builder has
    // anywhere to put a budget, so an explicit --prefix-cache-gb would be
    // dropped on the floor and the operator would keep measuring cold TTFTs.
    if args.prefix_cache_gb.is_some() && !matches!(args.engine, EngineKind::Qwen36Moe) {
        tracing::warn!(
            engine = ?args.engine,
            "ignoring --prefix-cache-gb: the prefix cache is qwen35-only"
        );
    }

    // Same shape for the GPU keep-alive: only the qwen35 staged engine has the
    // network waits it fills, and only when it runs as a pipeline.
    if args.gpu_keepalive_ms > 0 && !matches!(args.engine, EngineKind::Qwen36Moe) {
        tracing::warn!(
            engine = ?args.engine,
            "ignoring --gpu-keepalive-ms: the GPU keep-alive is qwen35-only (pipeline ranks)"
        );
    }

    // --cb on CPU is a narrow win and has a severe failure mode. Measured on
    // Lunar Lake across Phi-3.5-mini and Qwen3-8B: short prompts at concurrency
    // gain 1.6-2.1x, but a ~1200-token prompt collapses to ~0.2x — a five-fold
    // loss, on both models, and NOT recoverable by raising
    // --cb-max-batched-tokens (which does help on GPU). Nothing in the output
    // says why, so an operator serving RAG-style traffic from a CPU worker
    // would just see it get slower. Warn rather than reject: CPU + short
    // prompts is a legitimate configuration.
    if cb_on_plain_cpu(args) {
        tracing::warn!(
            device = %args.device,
            "--cb on CPU only pays off for short prompts under concurrency; \
             long-context workloads measure ~5x SLOWER than without --cb, and \
             --cb-max-batched-tokens does not recover it. Benchmark your own \
             prompt shape — see docs/engines/ov-genai.md"
        );
    }
}

/// Last path/repo segment of a model id, for the example commands below.
fn model_stem(model: &str) -> String {
    model
        .rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("model")
        .to_string()
}

/// How to produce a model this engine can serve.
fn export_hint(model: &str, engine: EngineKind) -> String {
    let stem = model_stem(model);
    match engine {
        // Whole-model IR from Intel's exporter; `cascadia shard` can't make one.
        EngineKind::OvGenai => "  download a pre-exported *-int4-ov directory, or export one with\n  \
             `optimum-cli export openvino` (see docs/engines/ov-genai.md), then:\n    \
             cascadia run <ir-dir>"
            .to_string(),
        // Staged engines read a `cascadia shard` tree; the exporter picks the
        // per-family path, so name the engine that matches this tree.
        EngineKind::Gemma4 => format!(
            "  cascadia shard --model {model} --output-dir ./{stem}-2stage --num-stages 2\n    \
             cascadia worker --engine gemma4 --model ./{stem}-2stage ..."
        ),
        EngineKind::Qwen36Moe => format!(
            "  cascadia shard --model <qwen3.6/3.8 int4-ov dir> --output-dir ./{stem}-2stage --num-stages 2\n    \
             cascadia run ./{stem}-2stage --engine qwen35"
        ),
        // sparse-moe consumes a manifest.json expert tree, not a shard tree.
        EngineKind::SparseMoe => {
            "  sparse-moe needs a manifest.json + per-expert tree — see\n  \
             docs/architectures/moe.md (tools/export_minimax_m2.py, export_glm5.py, \
             export_deepseek_v4.py, export_inkling.py, export_qwen4.py)."
                .to_string()
        }
        EngineKind::OvDistSpec => format!(
            "  cascadia shard --model {model} --output-dir ./{stem}-2stage --num-stages 2\n    \
             cascadia worker --engine ov-dist-spec --model ./{stem}-2stage --draft-model <ir-dir> ..."
        ),
        _ => format!(
            "  cascadia shard --model {model} --output-dir ./{stem}-1stage --num-stages 1\n    \
             cascadia run ./{stem}-1stage --engine ov-runtime"
        ),
    }
}

/// Why a `--model` was rejected, and what to do instead. Engines load a
/// pre-exported model from a directory; only `cascadia shard` downloads.
///
/// `org/name` is ambiguous — it is a valid HF repo id *and* a valid relative
/// path — so don't guess: say both, and give the export command either way.
fn missing_model_error(model: &str, engine: EngineKind) -> anyhow::Error {
    let hint = export_hint(model, engine);
    anyhow!(
        "no model directory at {model}\n\
         \n\
         If that is a path, it does not exist. If it is a HuggingFace repo id:\n\
         engines load a pre-exported model from disk and never download or convert\n\
         one. Export first:\n\
         \n\
         {hint}"
    )
}

/// Reject a `--model` (or, where the engine uses it, a `--draft-model`) that
/// names nothing on disk, with the command to run instead. Without this an HF
/// repo id — which the old docs told people to pass — surfaces as a bare "model
/// not found", which reads like a missing file rather than a missing export.
fn preflight_model_path(args: &WorkerArgs) -> Result<()> {
    if matches!(args.engine, EngineKind::Mock) {
        return Ok(());
    }
    if !std::path::Path::new(&args.model).exists() {
        return Err(missing_model_error(&args.model, args.engine));
    }
    // Only these read --draft-model, and ov-dist-spec only on the driver (rank 0)
    // — a relay rank launched from the same argv must not be rejected for a draft
    // IR it never opens.
    let uses_draft = match args.engine {
        EngineKind::OvGenai => true,
        EngineKind::OvDistSpec => args.rank == 0,
        _ => false,
    };
    if uses_draft {
        if let Some(draft) = &args.draft_model {
            if !std::path::Path::new(draft).exists() {
                return Err(anyhow!(
                    "no draft-model directory at {draft}\n\
                     --draft-model takes a local OpenVINO IR directory (e.g. a FastDraft\n\
                     *-int8-ov download), not an HF repo id."
                ));
            }
        }
    }
    Ok(())
}

/// The ov-genai builder for `args`, as its own type so tests can read what the
/// flags and the model directory set on it.
fn ov_genai_builder(args: &WorkerArgs, engine_stop_check: bool) -> Result<OvGenaiBuilder> {
    if args.total != 1 {
        return Err(anyhow!("ov-genai is single-stage only; use --total 1"));
    }
    if args.draft_model.is_some() && args.prompt_lookup > 0 {
        return Err(anyhow!(
            "--draft-model and --prompt-lookup are mutually exclusive"
        ));
    }
    if args.cb && (args.draft_model.is_some() || args.prompt_lookup > 0) {
        return Err(anyhow!(
            "--cb is incompatible with --draft-model / --prompt-lookup"
        ));
    }
    let mut b = OvGenaiBuilder::new(&args.model, &args.device);
    if args.cb {
        b = b.with_continuous_batching(cascadia_ov_genai_shim::CbSchedulerConfig {
            cache_size_gb: args.cb_cache_size,
            max_num_seqs: args.cb_max_num_seqs,
            max_num_batched_tokens: args.cb_max_batched_tokens,
            dynamic_split_fuse: args.cb_dynamic_split_fuse,
            enable_prefix_caching: args.cb_prefix_caching,
        });
    }
    if let Some(dir) = resolve_ov_cache_dir(args.ov_cache_dir.as_deref()) {
        b = b.with_cache_dir(&dir);
    }
    if let Some(prec) = &args.ov_kv_precision {
        b = b.with_kv_cache_precision(prec);
    }
    if let Some(group) = &args.ov_dyn_quant_group {
        b = b.with_dyn_quant_group(group);
    }
    b = b.with_ov_properties(ov_perf_properties(args));
    if let Some(draft) = &args.draft_model {
        let device = args
            .draft_device
            .clone()
            .unwrap_or_else(|| args.device.clone());
        b = b.with_draft(draft, &device, args.spec_k);
    } else if args.prompt_lookup > 0 {
        b = b.with_prompt_lookup(args.prompt_lookup);
    }
    // If the model ships a chat template that minijinja can parse, the
    // API renders it (honoring enable_thinking) and the engine tells
    // ov-genai to skip its own internal apply. No parseable template →
    // leave ov-genai's apply on as a safe fallback.
    let api_renders_template = ovgenai_chat_template(&args.model)
        .template
        .as_deref()
        .is_some_and(cascadia_api::chat_template_is_parseable);
    b = b.with_prompt_pretemplated(api_renders_template);
    b = b.with_engine_stop_check(engine_stop_check);
    // Without --cb one generate() call makes the whole answer, so the
    // engine cuts its limit to what the prompt leaves of the window.
    let info = cascadia_api::read_model_generation_info(std::path::Path::new(&args.model));
    b = b.with_context_window(resolve_generation_defaults(args, &info).0.context_window);
    Ok(b)
}

/// The sparse-moe config's model, placement and window, as its own function so
/// tests can read the window the model directory sets on it.
fn sparse_moe_base_config(args: &WorkerArgs) -> SparseMoEBuilderConfig {
    // Kimi K2.6 and MiniMax-M2 make some answers in one step, which the API
    // cannot cut, so the engine cuts its limit to what the prompt leaves.
    let info = cascadia_api::read_model_generation_info(std::path::Path::new(&args.model));
    SparseMoEBuilderConfig::new(&args.model, &args.device)
        .with_rank(args.rank, args.total)
        .with_kv_prefix_cache_size(args.kv_prefix_cache_size)
        .with_context_window(resolve_generation_defaults(args, &info).0.context_window)
}

/// The `--llama-args` the sycl-llama child is started with.
fn llama_extra_args(args: &WorkerArgs) -> Vec<String> {
    args.llama_args
        .iter()
        .filter(|a| !a.is_empty())
        .cloned()
        .collect()
}

/// What the API is told about a sycl-llama model's reasoning, read before
/// the load: the template that decides whether it reasons (the GGUF's,
/// unless the child renders another), and where llama-server puts the
/// reasoning.
struct SyclThinking {
    /// The GGUF's `tokenizer.chat_template`, `None` when unreadable or when
    /// the child renders another template.
    engine_template: Option<String>,
    /// Where a template override comes from, when there is one.
    template_override: Option<String>,
    placement: cascadia_engine_llamacpp::ReasoningPlacement,
    placement_source: String,
}

fn sycl_thinking(
    model: &std::path::Path,
    extra_args: &[String],
    env: &dyn Fn(&str) -> Option<String>,
) -> SyclThinking {
    let (placement, placement_source) = cascadia_engine_llamacpp::reasoning_placement(
        extra_args,
        env("LLAMA_ARG_THINK").as_deref(),
    );
    // the child renders another template: the GGUF's says nothing about it
    let template_override = cascadia_engine_llamacpp::chat_template_override(extra_args, env);
    SyclThinking {
        engine_template: template_override
            .is_none()
            .then(|| cascadia_engine_llamacpp::gguf::read_chat_template(model))
            .flatten(),
        template_override,
        placement,
        placement_source,
    }
}

/// The sparse-moe builder config for `args` (the `--engine sparse-moe` arm of
/// [`build_builder`]).
fn sparse_moe_config(args: &WorkerArgs, engine_stop_check: bool) -> Result<SparseMoEBuilderConfig> {
    let mut cfg = sparse_moe_base_config(args);
    if let Some(dir) = resolve_ov_cache_dir(args.ov_cache_dir.as_deref()) {
        cfg.cache_dir = Some(dir);
    }
    cfg.ov_properties = ov_perf_properties(args);
    cfg.top_k_override = args.top_k_override;
    cfg.routing_threshold = args.routing_threshold;
    cfg.max_seq = args.max_seq;
    cfg.max_cached_experts = args.max_cached_experts;
    cfg.ffn_sparsity_threshold = args.ffn_sparsity_threshold;
    cfg.ffn_axpy_down = args.ffn_axpy_down;
    cfg.ffn_axpy_prebuild = args.ffn_axpy_prebuild;
    cfg.ffn_sparsity_thresholds_file = args.ffn_sparsity_thresholds_file.clone();
    cfg.ffn_sparsity_capture_dir = args.ffn_sparsity_capture_dir.clone();
    // Expert-parallel roles (Inkling).
    cfg.ep_workers = args
        .ep_workers
        .iter()
        .map(|w| parse_addr(w, "127.0.0.1"))
        .collect::<Result<Vec<_>>>()?;
    cfg.ep_worker = match (args.ep_worker_index, args.ep_worker_count) {
        (Some(i), Some(n)) => Some((i, n)),
        _ => None,
    };
    cfg.ep_placement = args.ep_placement.clone();
    // Issue #38: capture surfaces silu(gate) via the AXPY
    // scratch — if the user asked to capture but didn't ask
    // for AXPY, warn (the capture will silently be empty
    // because the non-AXPY path doesn't expose silu(gate)).
    if args.ffn_sparsity_capture_dir.is_some() && !args.ffn_axpy_down {
        tracing::warn!(
            "--ffn-sparsity-capture-dir requires --ffn-axpy-down to surface silu(gate); \
             capture will be empty without it"
        );
    }
    // N-gram speculative decode (sparse-moe single-stage).
    // The `--prompt-lookup` flag is the canonical opt-in (it
    // already drives the ov-genai prompt-lookup path); when
    // set on sparse-moe single-stage, we enable n-gram spec
    // decode with K = max(prompt_lookup, spec_k). On
    // multi-stage configs this is ignored — see
    // `SparseMoEBuilder::build` for the warning.
    let spec_k = if args.prompt_lookup > 0 {
        Some(args.spec_k.max(args.prompt_lookup))
    } else {
        None
    };
    if let Some(k) = spec_k {
        cfg = cfg.with_spec_decode_k(k);
    }
    Ok(cfg.with_engine_stop_check(engine_stop_check))
}

/// `prefix_cache_bytes` is resolved by the caller before the model loads (see
/// [`cmd_worker`]); only the qwen35 arm has anywhere to put it.
/// `engine_stop_check`: whether a one-shot engine may end a generation at a
/// `stop` match itself (off for a marker-dialect model; see
/// [`model_marker_dialect`]).
fn build_builder(
    args: &WorkerArgs,
    prefix_cache_bytes: usize,
    engine_stop_check: bool,
) -> Result<Box<dyn Builder>> {
    warn_ignored_ov_perf_flags(args);
    match args.engine {
        EngineKind::Mock => Ok(Box::new(MockBuilder::new())),
        EngineKind::OvGenai => Ok(Box::new(ov_genai_builder(args, engine_stop_check)?)),
        EngineKind::OvRuntime => {
            let mut b = OvRuntimeBuilder::new(&args.model, args.rank, args.total, &args.device);
            if let Some(dev) = &args.prefill_device {
                b = b.with_prefill_device(dev);
            }
            b = b.with_chunked_prefill_disabled(args.no_chunked_prefill);
            b.packed_slots = args.packed_slots;
            b.packed_prefix = args.packed_prefix;
            b = b.with_prefill_parking(args.park_prefill);
            b = b.with_gemv_offload(args.gemv_offload);
            if let Some(dir) = resolve_ov_cache_dir(args.ov_cache_dir.as_deref()) {
                b = b.with_cache_dir(&dir);
            }
            if let Some(prec) = &args.ov_kv_precision {
                b = b.with_kv_cache_precision(prec);
            }
            if let Some(group) = &args.ov_dyn_quant_group {
                b = b.with_dyn_quant_group(group);
            }
            b = b.with_ov_properties(ov_perf_properties(args));
            Ok(Box::new(b))
        }
        EngineKind::Gemma4 => {
            let mut b = Gemma4Builder::new(&args.model, args.rank, args.total, &args.device);
            if let Some(dir) = resolve_ov_cache_dir(args.ov_cache_dir.as_deref()) {
                b = b.with_cache_dir(&dir);
            }
            if let Some(prec) = &args.ov_kv_precision {
                b = b.with_kv_cache_precision(prec);
            }
            if let Some(group) = &args.ov_dyn_quant_group {
                b = b.with_dyn_quant_group(group);
            }
            b = b.with_ov_properties(ov_perf_properties(args));
            Ok(Box::new(b))
        }
        EngineKind::OvDistSpec => {
            // Driver = rank 0 (needs --draft-model). Worker = rank > 0.
            if args.rank == 0 {
                let draft = args
                    .draft_model
                    .as_deref()
                    .ok_or_else(|| anyhow!("ov-dist-spec rank 0 requires --draft-model"))?;
                let mut b = OvDistSpecBuilder::new(&args.model, draft, &args.device, args.spec_k);
                if let Some(d) = &args.draft_device {
                    b = b.with_draft_device(d);
                }
                if let Some(dir) = &args.ov_cache_dir {
                    b = b.with_cache_dir(dir);
                }
                if let Some(prec) = &args.ov_kv_precision {
                    b = b.with_kv_cache_precision(prec);
                }
                if let Some(group) = &args.ov_dyn_quant_group {
                    b = b.with_dyn_quant_group(group);
                }
                b = b.with_ov_properties(ov_perf_properties(args));
                Ok(Box::new(b))
            } else {
                let mut b =
                    OvDistSpecWorkerBuilder::new(&args.model, args.rank, args.total, &args.device);
                if let Some(dir) = &args.ov_cache_dir {
                    b = b.with_cache_dir(dir);
                }
                if let Some(prec) = &args.ov_kv_precision {
                    b = b.with_kv_cache_precision(prec);
                }
                if let Some(group) = &args.ov_dyn_quant_group {
                    b = b.with_dyn_quant_group(group);
                }
                b = b.with_ov_properties(ov_perf_properties(args));
                Ok(Box::new(b))
            }
        }
        EngineKind::SparseMoe => Ok(Box::new(SparseMoEBuilder::new(sparse_moe_config(
            args,
            engine_stop_check,
        )?))),
        EngineKind::SyclLlama => {
            if args.total != 1 {
                return Err(anyhow!("sycl-llama is single-stage only; use --total 1"));
            }
            if args.llama_mtp && args.llama_spec_type.is_some() {
                return Err(anyhow!(
                    "--llama-mtp and --llama-spec-type cannot both be set; use one of them"
                ));
            }
            let extra_args = llama_extra_args(args);
            validate_extra_args(
                &extra_args,
                args.llama_mtp || args.llama_spec_type.is_some(),
            )
            .map_err(|e| anyhow!("{e}"))?;
            let bin = resolve_llama_bin(
                args.llama_bin.as_deref(),
                std::env::var_os("CASCADIA_LLAMA_BIN"),
                std::env::var_os("PATH"),
            )
            .map_err(|e| anyhow!("{e}"))?;
            // --elastic on sycl-llama = GGML_STREAM_WEIGHTS=1 on the child:
            // device-side O1 (weights stay on disk, streamed per layer).
            // The host interposer still applies to the process itself.
            if args.elastic {
                match probe_stream_weights(&bin) {
                    Ok(StreamWeightsSupport::Present) => {}
                    Ok(StreamWeightsSupport::Unknown) => {
                        warn!(
                            bin = %bin.display(),
                            "could not verify weight-streaming support in this llama-server \
                             build; --elastic may not reduce VRAM"
                        );
                    }
                    Err(e) => return Err(anyhow!("{e}")),
                }
                tracing::warn!(
                    "sycl-llama --elastic: enabling GGML_STREAM_WEIGHTS on the child \
                     (device weight streaming; ~8 GB/s / model_GB decode, KV still reserved)"
                );
            }
            Ok(Box::new(LlamaCppBuilder::new(LlamaCppConfig {
                llama_bin: bin,
                model: args.model.clone().into(),
                device: args.device.clone(),
                ctx: args.llama_ctx,
                ngl: args.llama_ngl,
                elastic: args.elastic,
                elastic_vram: args.elastic_vram,
                elastic_share: args.elastic_share,
                host_layers: args.llama_host_layers.clone(),
                mtp: args.llama_mtp,
                draft_model: args.llama_draft_model.clone(),
                spec_type: args.llama_spec_type.clone(),
                draft_max: args.llama_draft_max,
                flash_attn: args.llama_fa.clone(),
                cache_type_k: args.llama_kv_k.clone(),
                cache_type_v: args.llama_kv_v.clone(),
                slot_save_path: args.llama_slot_save_path.clone(),
                extra_args,
                load_timeout: args.llama_load_timeout.map(std::time::Duration::from_secs),
                load_retries: args.llama_load_retries,
            })))
        }
        EngineKind::Qwen36Moe => {
            // These three were added to Qwen36Builder (bd75446 / fdbc11e) but never wired HERE, so the
            // setters had no caller and the "fix" has never executed in a cert run. Every other OV arm
            // above plumbs all three. It matters for warm-resume specifically: a quantized KV cache
            // re-quantizes on set_state, so a restored state is not bit-equal to a naturally folded one
            // internally even though get_state_blob round-trips the declared bytes exactly — which is
            // what qwen36's own `qwen36_state_roundtrip_exact` diag keeps reporting while bar #1 fails.
            let mut b =
                Qwen36Builder::new(&args.model, &args.device).with_rank(args.rank, args.total);
            if let Some(dir) = resolve_ov_cache_dir(args.ov_cache_dir.as_deref()) {
                b = b.with_cache_dir(&dir);
            }
            if let Some(prec) = &args.ov_kv_precision {
                b = b.with_kv_cache_precision(prec);
            }
            if let Some(group) = &args.ov_dyn_quant_group {
                b = b.with_dyn_quant_group(group);
            }
            b = b.with_ov_properties(ov_perf_properties(args));
            info!(
                prefix_cache_gib = prefix_cache_bytes >> 30,
                "qwen35 prefix-cache budget"
            );
            b = b.with_prefix_cache_bytes(prefix_cache_bytes);
            // GPU keep-alive between pipeline steps (qwen36_keepalive). 0 here still lets the
            // builder read the CASCADIA_QWEN36_GPU_KEEPALIVE_MS fallback; the builder itself
            // declines to start it on --total 1.
            if args.gpu_keepalive_ms > 0 {
                info!(
                    period_ms = args.gpu_keepalive_ms,
                    "qwen35 GPU keep-alive requested"
                );
            }
            b = b.with_gpu_keepalive_ms(args.gpu_keepalive_ms);
            Ok(Box::new(b))
        }
    }
}

/// Per-connection accept loop that calls `set_nodelay(true)` on every
/// accepted stream and serves it via hyper directly. axum 0.7's
/// `axum::serve(TcpListener, app)` doesn't expose any TCP_NODELAY
/// hook (no `Listener` trait until axum 0.8), so we drive hyper
/// ourselves. Per-token SSE chunks then arrive on the wire as
/// individual ~220 B packets at the engine's natural ~12 tok/s
/// cadence instead of being Nagle-aggregated into ~3500 B bursts
/// every ~1 s — the original demo's bursty token feel was driven
/// almost entirely by this default.
///
/// Once `stop` reads `true`, every open connection shuts down
/// gracefully (hyper's `graceful_shutdown`): an idle keep-alive connection
/// closes at once, and one with a response in flight closes after that
/// response, so no new request is admitted while in-flight ones finish.
async fn serve_with_nodelay(
    listener: tokio::net::TcpListener,
    app: axum::Router,
    stop: tokio::sync::watch::Receiver<bool>,
) -> Result<()> {
    use hyper::server::conn::http1;
    use hyper_util::rt::TokioIo;
    use std::convert::Infallible;
    use tower::Service;

    loop {
        let (stream, _addr) = match listener.accept().await {
            Ok(v) => v,
            Err(e) => {
                tracing::warn!(error = %e, "accept failed; retrying after 50ms");
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                continue;
            }
        };
        if let Err(e) = stream.set_nodelay(true) {
            tracing::warn!(error = %e, "set_nodelay failed on accepted stream");
        }
        let io = TokioIo::new(stream);
        let app_for_conn = app.clone();
        // Adapt axum::Router (a tower::Service<Request>) to a hyper
        // service. We clone the router PER REQUEST inside the Fn
        // closure (hyper's service_fn requires Fn, not FnMut, but
        // tower::Service::call needs &mut self — clone is the cheap
        // workaround since axum::Router is Arc-backed).
        let svc = hyper::service::service_fn(move |req: hyper::Request<hyper::body::Incoming>| {
            let mut router = app_for_conn.clone();
            let req = req.map(axum::body::Body::new);
            let fut = router.call(req);
            async move {
                let res = fut.await;
                Ok::<_, Infallible>(res.unwrap_or_else(|e: Infallible| match e {}))
            }
        });
        let mut stop = stop.clone();
        tokio::spawn(async move {
            let conn = http1::Builder::new()
                .keep_alive(true)
                .serve_connection(io, svc);
            let mut conn = std::pin::pin!(conn);
            // A dropped sender never stops a connection (`false`: the arm is disabled).
            let stopped = async { stop.wait_for(|&s| s).await.is_ok() };
            let res = tokio::select! {
                res = conn.as_mut() => res,
                true = stopped => {
                    conn.as_mut().graceful_shutdown();
                    conn.await
                }
            };
            if let Err(e) = res {
                tracing::debug!(error = %e, "connection serve ended");
            }
        });
    }
}

/// Which signal triggered shutdown. Logged for postmortem context so an
/// operator looking at worker logs can distinguish an orchestrator
/// `SIGTERM` (typical) from an interactive `Ctrl-C` (rare in prod).
#[derive(Debug, Clone, Copy)]
enum ShutdownSignal {
    Sigterm,
    Sigint,
}

impl std::fmt::Display for ShutdownSignal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Sigterm => f.write_str("SIGTERM"),
            Self::Sigint => f.write_str("SIGINT"),
        }
    }
}

/// Pre-install signal handlers (SIGTERM via `tokio::signal::unix` +
/// SIGINT via `tokio::signal::ctrl_c`) and return a future that resolves
/// to whichever signal fires first.
///
/// **Why pre-install rather than install-on-poll inside `select!`**:
/// `signal(SignalKind::terminate())` registers the handler with the
/// async signal driver — until that call completes, the process uses
/// the default disposition (terminate). If we installed it on the first
/// poll of the select! arm, a signal arriving in the narrow window
/// between `listener.bind()` and the first `select!` poll would kill
/// the worker before any graceful path runs. Pre-installing closes
/// that gap.
///
/// On unix: catches both SIGTERM (operator `kill <pid>` / systemd
/// stop / k8s pod termination) and SIGINT (Ctrl-C).
///
/// On non-unix (Windows): only Ctrl-C is supported by tokio
/// (`SignalKind` is unix-only). A Windows `taskkill /F` will NOT
/// trigger graceful close — it sends SIGKILL-equivalent and the
/// process exits immediately. That's a Windows-platform limitation,
/// not a bug in this code; document accordingly so on-call doesn't
/// chase it as a leak.
#[cfg(unix)]
fn install_shutdown_signal_handler(
) -> std::io::Result<impl std::future::Future<Output = ShutdownSignal>> {
    use tokio::signal::unix::{signal, SignalKind};
    let mut sigterm = signal(SignalKind::terminate())?;
    Ok(async move {
        tokio::select! {
            _ = sigterm.recv() => ShutdownSignal::Sigterm,
            _ = tokio::signal::ctrl_c() => ShutdownSignal::Sigint,
        }
    })
}

#[cfg(not(unix))]
fn install_shutdown_signal_handler(
) -> std::io::Result<impl std::future::Future<Output = ShutdownSignal>> {
    Ok(async {
        let _ = tokio::signal::ctrl_c().await;
        ShutdownSignal::Sigint
    })
}

/// How long in-flight responses get to reach their clients once the engine has failed
/// (the failing request's 5xx, and any requests it already refused) before the process exits.
const ENGINE_FAILED_GRACE: std::time::Duration = std::time::Duration::from_secs(3);

/// How often the API serve loop reads the engine's failure handle.
const ENGINE_FAILURE_POLL: std::time::Duration = std::time::Duration::from_millis(200);

/// Resolve with the reason once the engine reports a permanent failure. `None` (the
/// `--keep-serving-on-engine-failure` opt-out) never resolves.
async fn engine_failed(failure: Option<cascadia_engine::EngineFailure>) -> String {
    let Some(failure) = failure else {
        return std::future::pending().await;
    };
    loop {
        if let Some(reason) = failure.reason() {
            return reason;
        }
        tokio::time::sleep(ENGINE_FAILURE_POLL).await;
    }
}

/// Bound on `runner.close()` at shutdown, signal or engine failure alike.
const SHUTDOWN_CLOSE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// The `--keep-serving-on-engine-failure` wiring: the failure handle the serve loop watches, or
/// `None` when the operator asked to keep a failed engine up. The handle was grabbed once at load,
/// so watching it never takes the engine lock.
fn watched_failure(args: &WorkerArgs, runner: &Runner) -> Option<cascadia_engine::EngineFailure> {
    (!args.keep_serving_on_engine_failure).then(|| runner.engine_failure())
}

/// End the process at once with a non-zero code. Used only when the close
/// overruns its bound, after an engine failure or a signal alike: returning would let
/// `main` drop the tokio runtime, and that drop waits on the still-blocked close task (after a
/// native fault a request's destructor can block forever), so the process would never exit and,
/// after an engine failure, never be restarted.
fn force_exit_after_close_overrun() {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    std::process::exit(1);
}

/// Serve the API until a SIGTERM/SIGINT (`Ok`, exit 0) or, with `failure` watched, until the
/// engine fails for good (`Err`, a non-zero exit, so systemd `Restart=on-failure` and NSSM restart
/// the server). Either way the open connections are told to stop admitting requests
/// (`stop_connections`, see [`serve_with_nodelay`]) and the same bounded `runner.close()` runs
/// last. A close that overruns `close_timeout` calls `force_exit`
/// ([`force_exit_after_close_overrun`] in production) instead of returning.
#[allow(clippy::too_many_arguments)]
async fn serve_until_shutdown(
    serve: impl std::future::Future<Output = Result<()>>,
    stop_connections: tokio::sync::watch::Sender<bool>,
    shutdown_signal: impl std::future::Future<Output = ShutdownSignal>,
    failure: Option<cascadia_engine::EngineFailure>,
    grace: std::time::Duration,
    close_timeout: std::time::Duration,
    force_exit: impl FnOnce(),
    runner: Arc<Runner>,
) -> Result<()> {
    // Race the axum serve against SIGTERM/SIGINT. Without this,
    // `kill <pid>` exits the tokio runtime before `Runner::close()`
    // runs, which silently drops any teardown work close() does
    // (flushing caches, draining transports, etc.). On signal we
    // fall through to runner.close() below.
    let mut engine_failure = None;
    tokio::select! {
        res = serve => {
            res.context("serve_with_nodelay")?;
        }
        sig = shutdown_signal => {
            info!(
                signal = %sig,
                pid = std::process::id(),
                "shutdown signal received; running graceful close"
            );
        }
        reason = engine_failed(failure) => {
            error!(
                reason = %reason,
                pid = std::process::id(),
                "engine failed; exiting so the supervisor restarts the server"
            );
            engine_failure = Some(reason);
        }
    }
    // The serve future (and its listener) is dropped: no new connection is accepted. The
    // connections already open run on their own tasks: each stops admitting requests and closes
    // once its response in flight, if any, is done. Give those responses a moment to land.
    let _ = stop_connections.send(true);
    if engine_failure.is_some() {
        tokio::time::sleep(grace).await;
    }
    // Bounded close so a stuck peer / transport doesn't force the
    // operator to escalate `kill` → `kill -9`. `Runner::close()` is
    // sync (parking_lot::Mutex) and may block_on async transport
    // teardown internally; dispatch via spawn_blocking so the timer
    // can actually fire, then await with a deadline. On timeout the
    // close task keeps its thread, and when `main` drops the tokio
    // runtime that drop waits for it, so a close that never returns
    // would hold the process up. The overrun therefore forces the exit
    // (`force_exit`), after a signal and after an engine failure alike.
    let close_task = tokio::task::spawn_blocking(move || runner.close());
    match tokio::time::timeout(close_timeout, close_task).await {
        Ok(Ok(())) => info!("runner.close() complete"),
        Ok(Err(join_err)) => tracing::warn!(
            error = %join_err,
            "runner.close() task panicked"
        ),
        Err(_) => {
            tracing::warn!(
                timeout_s = close_timeout.as_secs_f64(),
                "runner.close() exceeded timeout; abandoning teardown"
            );
            match &engine_failure {
                Some(reason) => error!(
                    reason = %reason,
                    "engine failed and runner.close() overran; forcing a non-zero exit"
                ),
                None => error!(
                    "runner.close() overran after a shutdown signal; forcing a non-zero exit"
                ),
            }
            force_exit();
        }
    }
    match engine_failure {
        Some(reason) => Err(anyhow!(
            "engine failed: {reason}; exiting so the supervisor restarts the server"
        )),
        None => Ok(()),
    }
}

/// Reject phase-split flag combinations before a worker binds any socket. Pure
/// function of the args so it is unit-testable (the guards were inline in the
/// async `cmd_worker`, reachable only by running a full worker).
fn validate_worker_runtime_flags(args: &WorkerArgs) -> Result<()> {
    // Fail loud, not silent: the phase-split flags are load-bearing when
    // given, and only the ov-runtime engine implements them.
    if (args.prefill_device.is_some()
        || args.no_chunked_prefill
        || args.park_prefill
        || args.gemv_offload)
        && args.engine != EngineKind::OvRuntime
    {
        return Err(anyhow!(
            "--prefill-device / --no-chunked-prefill / --park-prefill / --gemv-offload \
             require --engine ov-runtime (the chunked-prefill phase split lives in the \
             static-KV runtime path)"
        ));
    }
    if (args.prefill_device.is_some() || args.park_prefill) && args.no_chunked_prefill {
        return Err(anyhow!(
            "--prefill-device / --park-prefill conflict with --no-chunked-prefill"
        ));
    }
    if args.packed_prefix > 0 && args.packed_slots == 0 {
        return Err(anyhow!(
            "--packed-prefix requires --packed-slots (the shared prefix lives in the packed \
             KV window)"
        ));
    }
    // Prefix reuse is first-stage-only state. Only rank 0 admits requests, and
    // admission is what populates the shared prefix region; a relay stage never
    // admits, so its `prefix_valid` stays 0 and it clamps every plan row's reuse
    // length to 0. Rank 0 would then skip prefilling the reused tokens while the
    // downstream stages hold no KV for them — wrong tokens, no error, on any rank.
    if args.packed_prefix > 0 && args.total != 1 {
        return Err(anyhow!(
            "--packed-prefix is single-stage only (--total 1); a relay stage cannot populate the \
             shared prefix, so it would open zero shared columns for the prompt tokens rank 0 \
             skipped prefilling and silently corrupt multi-stage output. Drop --packed-prefix to \
             keep packed multi-stage decode, or run the worker as a single stage"
        ));
    }
    // Packed multi-slot decode lives in the ov-runtime static (NPU-target) path.
    if args.packed_slots > 0 {
        if args.engine != EngineKind::OvRuntime {
            return Err(anyhow!(
                "--packed-slots requires --engine ov-runtime (packed multi-slot decode is a \
                 static-KV path feature)"
            ));
        }
        if args.packed_slots < 2 {
            return Err(anyhow!("--packed-slots must be 0 (off) or >= 2"));
        }
        // Multi-stage packed is allowed again: the #122 wedge was driver
        // starvation on rank 0 (sync engine-mutex blocking pinned every
        // tokio worker, so the token-frame reply could neither be read nor
        // timed out), fixed in cascadia-runner (tokio workers never block on
        // the engine mutex: polls park on a failed try_lock, cancels/drops
        // defer, and submits go off-worker via spawn_blocking) plus
        // deadlined+poisoning reply recvs and an on-wire NACK in the packed
        // exchange. Every stage must run the same --packed-slots value
        // (baked into the packed IR shape).
    }
    // Continuous batching (#20) lives in the ov-genai CBP path only. It is a
    // different mechanism to --packed-slots above: OV's paged attention on the
    // CPU/GPU plugins, versus our sequence-packing on the NPU static path.
    if (args.cb
        || args.cb_cache_size > 0
        || args.cb_max_num_seqs > 0
        || args.cb_max_batched_tokens > 0
        || args.cb_dynamic_split_fuse.is_some()
        || args.cb_prefix_caching.is_some())
        && args.engine != EngineKind::OvGenai
    {
        return Err(anyhow!(
            "--cb / --cb-* flags require --engine ov-genai (continuous batching is \
             served by ov-genai's ContinuousBatchingPipeline)"
        ));
    }
    if !args.cb
        && (args.cb_cache_size > 0
            || args.cb_max_num_seqs > 0
            || args.cb_max_batched_tokens > 0
            || args.cb_dynamic_split_fuse.is_some()
            || args.cb_prefix_caching.is_some())
    {
        return Err(anyhow!("--cb-* tuning flags require --cb"));
    }
    // Paged attention is a CPU/GPU-plugin capability; on NPU ov-genai serves
    // the static NPUW pipeline. Without this gate the operator waits out a
    // full model compile only to get a raw OpenVINO exception. (NPU operators
    // wanting concurrency use --engine ov-runtime --packed-slots instead.)
    if args.cb && device_is_npu(&args.device) {
        return Err(anyhow!(
            "--cb requires a CPU or GPU device; NPU serves ov-genai's static NPUW \
             pipeline and cannot continuous-batch — use --engine ov-runtime with \
             --packed-slots for NPU concurrency"
        ));
    }
    Ok(())
}

/// HTTP must stay TCP: reject a unix --api up-front, before any engine
/// work, rather than failing the TcpListener bind minutes later.
fn check_api_addr_is_tcp(api: Option<&str>) -> Result<()> {
    if api.is_some_and(is_unix_addr) {
        return Err(anyhow!(
            "--api must be a TCP address (host:port); unix socket addresses are \
             supported only for --listen/--next (in-host pipeline hand-offs)"
        ));
    }
    Ok(())
}

/// Where `--decision-dump` writes, if anywhere: only when a decision model is loaded, since
/// the file would otherwise stay empty. Logs either way (the file holds request-derived data).
fn decision_dump_target(dump: Option<&std::path::Path>, decisions_loaded: bool) -> Option<PathBuf> {
    let p = dump?;
    if decisions_loaded {
        warn!(path = %p.display(), "--decision-dump records request-derived token ids to disk; use for parity checks only");
        Some(p.to_path_buf())
    } else {
        warn!(path = %p.display(), "--decision-dump ignored: no decision model is loaded");
        None
    }
}

/// Decision models: a `decision.json` beside the shard tree turns on /v1/decisions and
/// /v1/systemone, on the rank that serves the API (`serves_api`). Only qwen35 implements decision
/// passes; other engines would run them as empty chats. Reads only the tree's json files, so it
/// runs before the model load.
fn load_decisions(
    args: &WorkerArgs,
    serves_api: bool,
    prefix_cache_bytes: usize,
) -> Option<Arc<cascadia_api::decisions::DecisionService>> {
    if !serves_api {
        None
    } else if matches!(args.engine, EngineKind::Qwen36Moe) {
        match cascadia_api::decisions::DecisionService::load(std::path::Path::new(&args.model)) {
            Ok(Some(mut svc)) => {
                svc.prefix_reuse = cascadia_api::decisions::DecisionService::prefix_reuse_for(
                    args.total,
                    prefix_cache_bytes,
                );
                // The values every 413 and the docs' limits table depend on. For Clef,
                // max_tokens is the effective joint prompt cap after the head-input clamp.
                info!(
                    model = %args.model,
                    family = ?svc.family,
                    max_tokens = svc.max_tokens,
                    max_total_tokens = svc.max_total_tokens,
                    max_questions = svc.max_questions,
                    prefix_reuse = svc.prefix_reuse,
                    "decision.json loaded; /v1/decisions (OpenAI format) and /v1/systemone will be served"
                );
                Some(Arc::new(svc))
            }
            Ok(None) => None,
            Err(e) => {
                warn!(model = %args.model, error = %e, "decision.json present but unusable; /v1/decisions disabled");
                None
            }
        }
    } else {
        if cascadia_api::decisions::decision_json_present(std::path::Path::new(&args.model)) {
            warn!(engine = ?args.engine, "decision.json ignored: only --engine qwen35 serves /v1/decisions");
        }
        None
    }
}

async fn cmd_worker(args: WorkerArgs) -> Result<()> {
    if args.rank >= args.total {
        return Err(anyhow!(
            "--rank must be in [0, {}); got {}",
            args.total,
            args.rank
        ));
    }
    validate_worker_runtime_flags(&args)?;
    // Resolve the sizing flags before anything compiles or loads a model: a
    // 27B takes 40-80 s warm and minutes cold, and both of these used to be
    // validated after that (`--api-max-body-mb`) or only on the qwen35 arm
    // (`--prefix-cache-gb`, so nonsense passed silently on every other
    // engine). Cheap, pure, and the same answer either side of the load.
    let prefix_cache_bytes = resolve_prefix_cache_bytes(args.prefix_cache_gb)?;
    let max_body = resolve_api_max_body_bytes(args.api_max_body_mb)?;
    validate_generation_default_flags(GenerationDefaultFlags {
        max_tokens: args.default_max_tokens,
        temperature: args.default_temperature,
        top_p: args.default_top_p,
    })?;
    // Expert-parallel roles (Inkling): a worker relays expert work like a
    // non-first pipeline stage (listens, no API); a driver is a single stage
    // that also dials its workers.
    let ep_worker = match (args.ep_worker_index, args.ep_worker_count) {
        (Some(i), Some(n)) if n == 0 || i >= n => {
            return Err(anyhow!(
                "--ep-worker-index {i} out of range for --ep-worker-count {n}"
            ))
        }
        (Some(i), Some(n)) => Some((i, n)),
        (Some(_), None) | (None, Some(_)) => {
            return Err(anyhow!(
                "--ep-worker-index and --ep-worker-count go together"
            ))
        }
        (None, None) => None,
    };
    if ep_worker.is_some() && !args.ep_workers.is_empty() {
        return Err(anyhow!(
            "a process is either an expert worker or a driver, not both"
        ));
    }
    if args.ep_placement.is_some() && ep_worker.is_none() && args.ep_workers.is_empty() {
        return Err(anyhow!(
            "--ep-placement requires an expert-parallel driver or worker"
        ));
    }
    if (ep_worker.is_some() || !args.ep_workers.is_empty()) && args.total != 1 {
        return Err(anyhow!(
            "expert-parallel roles run with --total 1 (the driver is the whole pipeline)"
        ));
    }
    if (ep_worker.is_some() || !args.ep_workers.is_empty()) && args.engine != EngineKind::SparseMoe
    {
        return Err(anyhow!(
            "expert-parallel roles are sparse-moe (Inkling) only"
        ));
    }
    let is_first = args.rank == 0 && ep_worker.is_none();
    let is_last = args.rank == args.total - 1;

    // Only rank 0 reaches the API bind; every other rank returns from the
    // relay loop first. Say so rather than dropping the flag silently.
    if args.api.is_some() && !is_first {
        warn!(rank = args.rank, "--api is ignored on ranks other than 0");
    }

    info!(
        engine = ?args.engine,
        rank = args.rank,
        total = args.total,
        device = %args.device,
        model = %args.model,
        "cascadia worker starting"
    );

    check_api_addr_is_tcp(args.api.as_deref())?;

    let (listen_host, listen_port) = parse_addr(&args.listen, "0.0.0.0")?;
    let listen_is_unix = is_unix_addr(&listen_host);

    let upstream = if is_first {
        None
    } else {
        // An expert worker listens for its driver exactly like a pipeline
        // stage listens for its upstream.
        Some(PeerEndpoint::new(listen_host.clone(), listen_port))
    };
    let downstream = if is_last {
        None
    } else {
        let next = args
            .next
            .as_deref()
            .ok_or_else(|| anyhow!("--next is required for non-last stages"))?;
        let (h, p) = parse_addr(next, "127.0.0.1")?;
        Some(PeerEndpoint::new(h, p))
    };
    let peers = PeerLayout {
        upstream,
        downstream,
    };

    let shard = ShardSpec {
        model_id: args.model.clone(),
        layer_start: args.layer_start,
        layer_end: args.layer_end,
        total_layers: 0,
        device: args.device.clone(),
        is_first_stage: is_first,
        is_last_stage: is_last,
        tp_size: 1,
        tp_rank: 0,
    };

    preflight_model_path(&args)?;
    // Loaded before the model, like the sizing flags above: it reads only the tree's json files,
    // and whether decisions are served decides the admission check below.
    let serves_api = is_first && args.api.is_some();
    let decisions = load_decisions(&args, serves_api, prefix_cache_bytes);
    // `CASCADIA_API_MAX_CONCURRENT`: in-flight request cap (backpressure is
    // 503 beyond it). A multi-stream engine serves `CASCADIA_STREAMS` at
    // once, so a client that sends that many requests at once needs the
    // cap above it. Read only on the rank that serves the API, so no other
    // rank warns about a value it never uses.
    let max_concurrent_requests = if serves_api {
        api_max_concurrent(
            std::env::var("CASCADIA_API_MAX_CONCURRENT").ok().as_deref(),
            cascadia_api::DEFAULT_MAX_CONCURRENT,
        )
    } else {
        cascadia_api::DEFAULT_MAX_CONCURRENT
    };
    check_admission_fits(
        max_concurrent_requests,
        args.max_decision_requests,
        decisions.is_some(),
    )?;
    // Loaded once, for the API (marker translation) and for the engines'
    // in-engine stop check, which is off with a dialect.
    let marker_dialect = model_marker_dialect(args.engine, &args.model);
    let builder = build_builder(&args, prefix_cache_bytes, marker_dialect.is_none())?;
    let runner = Arc::new(Runner::new(builder));
    let listen = if !is_first {
        Some((listen_host.as_str(), listen_port))
    } else {
        None
    };
    runner.start_with_listen(peers, shard, listen).await?;

    // Probe listener: bind a TCP socket on listen_port so the
    // coordinator's latency probe loop has something to handshake
    // against. Real engines bind this port themselves (for activation
    // relay) via Engine::configure_listen, but the mock engine's impl
    // is a no-op — without this, latency probes against mock-engine
    // workers find a closed port and the matrix stays empty in the
    // dashboard demo. If the engine already bound the port, `bind`
    // fails with AddrInUse and we silently step aside (the engine's
    // listener handles probes identically at the TCP layer).
    //
    // A unix --listen has no TCP relay port: binding 0.0.0.0:0 here would
    // grab a meaningless ephemeral port, so skip it (the node also
    // advertises port 0 via mDNS — cross-host latency probes don't apply
    // to an in-host UDS stage).
    let probe_addr = format!("0.0.0.0:{listen_port}");
    if listen_is_unix {
        tracing::debug!("unix --listen; skipping TCP probe listener");
    } else {
        match tokio::net::TcpListener::bind(&probe_addr).await {
            Ok(listener) => {
                info!(addr = %probe_addr, "probe listener bound");
                tokio::spawn(async move {
                    loop {
                        match listener.accept().await {
                            Ok(_) => {
                                // Drop the connection immediately — the
                                // probe only needs the connect handshake.
                            }
                            Err(e) => {
                                tracing::debug!(error = %e, "probe accept failed");
                                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                            }
                        }
                    }
                });
            }
            Err(e) => {
                tracing::debug!(
                    error = %e,
                    addr = %probe_addr,
                    "probe listener could not bind; engine likely owns the port"
                );
            }
        }
    }

    // Every worker advertises itself via mDNS — not just rank 0 — so the
    // coordinator's dashboard /api/topology can render the full cluster
    // and not just self. Best-effort: a host without a working multicast
    // path (CI sandbox, restricted LAN) still serves; the dashboard just
    // shows fewer nodes. We bind `_discovery` for the rest of this
    // function so its Drop unregisters the mDNS record cleanly on
    // shutdown (relay loop or `serve_with_nodelay`).
    let topology = cascadia_topology::Topology::new();
    let engines = if !args.advertise_engines.is_empty() {
        args.advertise_engines.clone()
    } else {
        vec![engine_name(args.engine).to_owned()]
    };
    let device = args
        .advertise_device
        .clone()
        .unwrap_or_else(|| args.device.clone());
    // sysinfo + hostname do blocking syscalls; gather them off the async
    // runtime thread so they don't stall worker startup.
    let specs = tokio::task::spawn_blocking(gather_node_specs)
        .await
        .unwrap_or_default();
    // Advertise the API/dashboard port separately from the relay port so
    // the dashboard can show a node's reachable address (the relay `port`
    // isn't an HTTP endpoint). None for relay-only stages.
    // Only rank 0 serves an API; relay ranks return before the API block, so a
    // --api passed to them (one systemd template covers every rank) must not be
    // advertised as an endpoint the dashboard can't reach.
    let api_port = is_first
        .then_some(args.api.as_deref())
        .flatten()
        .and_then(|a| parse_addr(a, "0.0.0.0").ok())
        .map(|(_, p)| p);
    let self_node = cascadia_topology::NodeInfo {
        node_id: format!("{}-r{}", specs.hostname, args.rank),
        host: cascadia_discovery::local_ip().to_string(),
        port: listen_port,
        api_port,
        namespace: "default".to_owned(),
        device,
        memory_mb: specs.memory_mb,
        cpu_model: specs.cpu_model,
        cpu_cores: specs.cpu_cores,
        os: specs.os,
        engines,
        last_seen: 0.0,
    };
    topology.add_node(self_node.clone());
    let mut discovery = cascadia_discovery::DiscoveryService::new(topology.clone(), "default");
    if let Err(e) = discovery.start(self_node.clone()) {
        tracing::warn!(error = %e, "mDNS discovery failed to start; cluster topology may be incomplete");
    }
    let _discovery = discovery;

    // Self-heartbeat: re-insert our own NodeInfo every 2 s so last_seen
    // stays current in the local topology even when no mDNS event has
    // fired. Without this the dashboard's "live" indicator goes cold
    // after FRESH_THRESHOLD_S because add_node only sets last_seen once.
    // mDNS-discovered peers refresh on each ServiceResolved event from
    // the daemon (TTL-driven, slower); a generous freshness window on
    // the frontend covers the gap.
    let topology_for_heartbeat = topology.clone();
    let self_id_for_heartbeat = self_node.node_id.clone();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(2));
        tick.tick().await; // skip the immediate first tick — we already added the node above.
        loop {
            tick.tick().await;
            // Only the timestamp changes — touch() updates last_seen in
            // place instead of re-cloning + re-inserting the whole NodeInfo.
            topology_for_heartbeat.touch(&self_id_for_heartbeat);
        }
    });

    // Latency probe loop: every 5 s open a TCP connect to each peer's
    // advertised port and measure round-trip time. Populates the
    // dashboard's edge matrix with the cluster's actual measured
    // latencies (which is the whole topology pitch — we store edges
    // exo doesn't even have).
    //
    // Only outgoing edges from self are populated here, so the matrix
    // has one row filled per coordinator. A symmetric N×N view would
    // require cross-host measurement sharing (gossip or query-by-id);
    // out of scope for the MVP.
    let topology_for_probe = topology.clone();
    let self_id_for_probe = self_node.node_id.clone();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(std::time::Duration::from_secs(5));
        loop {
            tick.tick().await;
            // Snapshot just (id, host, port) — no full NodeInfo clone — and
            // probe all peers concurrently with join_all rather than an
            // unbounded tokio::spawn per peer per tick. Port-0 peers are
            // in-host unix stages (#17): no TCP endpoint, so dialing
            // `host:0` every tick would only ever fail.
            let peers: Vec<(String, String, u16)> = topology_for_probe
                .nodes()
                .into_iter()
                .filter(|n| n.node_id != self_id_for_probe && discover::has_tcp_relay(n.port))
                .map(|n| (n.node_id, n.host, n.port))
                .collect();
            let results = futures::future::join_all(
                peers
                    .into_iter()
                    .map(|(id, host, port)| async move { (id, probe_peer(&host, port).await) }),
            )
            .await;
            for (dst_id, latency) in results {
                if let Some(latency_ms) = latency {
                    // record_latency, not measure(.., 0.0), so a future
                    // bandwidth probe on the same edge isn't clobbered.
                    topology_for_probe.record_latency(
                        self_id_for_probe.clone(),
                        dst_id,
                        latency_ms,
                    );
                }
            }
        }
    });

    if !is_first {
        info!("entering relay loop");
        let r = runner.clone();
        let exit = tokio::task::spawn_blocking(move || r.run_relay_loop()).await;
        // A connection-fatal exit means the peer link is dead and can't be
        // re-accepted without a rebuild. Return Err so the process exits
        // non-zero and systemd's `Restart=on-failure` rebuilds the stage,
        // rather than exit 0 (a "success" systemd won't restart) and leave
        // the pipeline a stage short. A clean SlotEmpty exit returns Ok.
        match exit {
            Ok(cascadia_runner::RelayExit::ConnectionFatal) => {
                return Err(anyhow!("relay loop exited: peer link dead; rebuild needed"));
            }
            Ok(cascadia_runner::RelayExit::SlotEmpty) => return Ok(()),
            Err(join_err) => return Err(anyhow!("relay loop task panicked: {join_err}")),
        }
    }

    if let Some(api_addr) = &args.api {
        let (api_host, api_port) = parse_addr(api_addr, "0.0.0.0")?;
        // Read the model's HF chat_template + bos/eos tokens at startup
        // so /v1/chat/completions can render multi-turn prompts in the
        // exact format the model was trained on. Falls back gracefully
        // to the legacy "role: content" join if the file or fields are
        // missing.
        let chat_template = api_chat_template(args.engine, &args.model);
        if chat_template.template.is_some() {
            info!(
                model = %args.model,
                bos = chat_template.bos_token.is_some(),
                eos = chat_template.eos_token.is_some(),
                "loaded chat_template"
            );
        } else {
            info!(
                model = %args.model,
                "no chat_template found; /v1/chat/completions will use legacy formatting"
            );
        }
        let mut cfg = cascadia_api::Config {
            // Special-token message framing (Inkling): translated back into the
            // textual delimiters the API's response side understands.
            marker_dialect: marker_dialect.clone(),
            chat_template,
            decisions,
            ..Default::default()
        };
        if let Some(p) =
            decision_dump_target(args.decision_dump.as_deref(), cfg.decisions.is_some())
        {
            cfg.decision_dump = Some(p);
            cfg.decision_dump_max_bytes = args.decision_dump_max_bytes;
        }
        // Long-context serving: the 64 KiB body / 32 KiB prompt defaults hold
        // ~8 K tokens, a fraction of what the Qwen3.5-family and Llama-3.1
        // windows admit. Both caps follow one operator-facing knob.
        cfg.max_body_bytes = max_body;
        cfg.max_prompt_bytes = max_body;
        // Values for the request fields a client leaves unset.
        let model_info =
            cascadia_api::read_model_generation_info(std::path::Path::new(&args.model));
        let (defaults, sources) = resolve_generation_defaults(&args, &model_info);
        info!(
            max_tokens = defaults.max_tokens,
            max_tokens_source = sources.max_tokens.label(),
            temperature = %sampling_log_value(args.engine, sources.temperature, defaults.temperature),
            temperature_source = sampling_log_label(args.engine, sources.temperature),
            top_p = %sampling_log_value(args.engine, sources.top_p, defaults.top_p),
            top_p_source = sampling_log_label(args.engine, sources.top_p),
            context_window = ?defaults.context_window,
            "request defaults for unset max_tokens/temperature/top_p \
             (override: --default-max-tokens, --default-temperature, --default-top-p); \
             explicit limits are capped at context_window when known"
        );
        // Here only, not where build_builder reads the same files.
        for w in cascadia_api::model_file_warnings(std::path::Path::new(&args.model)) {
            warn!(model = %args.model, "{w}");
        }
        for w in file_sampling_warnings(&args, &model_info) {
            warn!(model = %args.model, "{w}");
        }
        if let Some(w) = spec_decode_sampling_warning(&args, defaults.temperature) {
            warn!(temperature = defaults.temperature, "{w}");
        }
        cfg.generation_defaults = defaults;
        // ov-genai: always render the full chat template API-side (system prompt,
        // multi-turn history, tools, enable_thinking, reasoning_effort) when a
        // template loaded; build_builder mirrors this via with_prompt_pretemplated
        // so ov-genai skips its own single-turn template apply.
        cfg.defer_template_on_thinking = false;
        // ...and when that template refuses a tool-less request, serve the
        // last user turn alone, as ov-genai did before (see the field).
        cfg.single_turn_on_template_reject = matches!(args.engine, EngineKind::OvGenai);
        // sycl-llama's child renders the GGUF template itself (the engine
        // forwards the structured turns + tools); the API-side render is
        // only a placeholder so tool requests are not refused here
        cfg.engine_applies_template = matches!(args.engine, EngineKind::SyclLlama);
        // The GGUF's own template is read only so the API knows whether the
        // model reasons before a tool call; the child still renders it.
        if args.engine == EngineKind::SyclLlama {
            let env = |k: &str| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned());
            let t = sycl_thinking(
                std::path::Path::new(&args.model),
                &llama_extra_args(&args),
                &env,
            );
            match (&t.engine_template, &t.template_override) {
                (_, Some(from)) => info!(
                    model = %args.model,
                    %from,
                    "llama-server renders a chat template other than the GGUF's; the model is \
                     assumed to reason when its reasoning stays in the text"
                ),
                (Some(tmpl), None) => info!(
                    model = %args.model,
                    bytes = tmpl.len(),
                    "read tokenizer.chat_template from the GGUF; used only to decide \
                     whether the model reasons, llama-server renders the prompt"
                ),
                (None, None) => info!(
                    model = %args.model,
                    "no tokenizer.chat_template readable in the GGUF; the model is assumed \
                     to reason when its reasoning stays in the text"
                ),
            }
            match t.placement {
                cascadia_engine_llamacpp::ReasoningPlacement::Separated => info!(
                    source = %t.placement_source,
                    "llama-server returns reasoning apart from the text: tool calls stream \
                     without waiting for </think>"
                ),
                cascadia_engine_llamacpp::ReasoningPlacement::Inline => info!(
                    source = %t.placement_source,
                    "llama-server leaves reasoning inline in the text: tool calls drafted \
                     inside <think> are guarded by the chat template's thinking rule"
                ),
            }
            cfg.engine_separates_reasoning =
                t.placement == cascadia_engine_llamacpp::ReasoningPlacement::Separated;
            cfg.engine_template = t.engine_template;
        }
        cfg.engine_name = engine_name(args.engine).to_owned();
        // Chat's pool and decision admission, sized and checked before the model load.
        cfg.max_concurrent_requests = max_concurrent_requests;
        cfg.max_concurrent_decisions = args.max_decision_requests;
        let max_concurrent = cfg.max_concurrent_requests as u64;
        // Shared live counters: the API bumps them on the chat hot path,
        // the dashboard's /api/stats reads them — same Arc, so the cluster
        // view updates as prompts run.
        let api_stats = Arc::new(cascadia_api::ApiStats::default());
        // Served model name: explicit override, else the basename of --model
        // (split on both separators so a Windows path works on any build).
        let served_model = args.served_model_name.clone().unwrap_or_else(|| {
            args.model
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or(args.model.as_str())
                .to_string()
        });
        let api_router = cascadia_api::make_router_with_stats(
            runner.clone(),
            served_model,
            cfg,
            api_stats.clone(),
        );

        // `topology` was populated above (every worker advertises +
        // browses) so by the time the dashboard binds, mDNS may already
        // have discovered other ranks on the LAN.
        let dash_state = cascadia_dashboard::DashboardState {
            topology,
            stats: api_stats,
            max_concurrent,
        };
        // Compose: OpenAI-compat routes (/v1/*, /health) stay at root for
        // backward compatibility with existing clients; dashboard-internal
        // routes live at /api/* plus the SPA (when the `dashboard-embed`
        // feature is on) at /. The dashboard router carries the SPA
        // fallback, so it must be merged second.
        let app = api_router.merge(cascadia_dashboard::make_router(dash_state));
        let listener = tokio::net::TcpListener::bind((api_host.as_str(), api_port)).await?;
        // Only claim a dashboard when this build actually embeds one — the
        // unconditional "API + dashboard serving" line sent the first
        // source-build user to a bare 404 on `/`. `SPA_EMBEDDED` comes from
        // the dashboard crate (the feature owner), not a local cfg!, so
        // feature unification can't make the log disagree with the router.
        if cascadia_dashboard::SPA_EMBEDDED {
            info!(host = %api_host, port = api_port, "API + dashboard serving");
        } else {
            info!(
                host = %api_host,
                port = api_port,
                "API serving (dashboard UI not embedded in this build; GET / explains how to enable it)"
            );
        }
        // NODELAY-on-accept wrapper. tokio's TcpStream defaults to
        // NODELAY=false (Nagle on); for SSE streaming small per-token
        // chunks, Nagle aggregates them into ~3500 B bursts every
        // ~1 s — the demo experiences this as bursty token arrival
        // in the browser. Wrap the listener so every accepted stream
        // gets set_nodelay(true). Per-event flush on the body side
        // is in cascadia_api::stream_completion (Body::from_stream of
        // raw bytes, not the axum::Sse wrapper which has its own
        // KeepAlive batching).
        // Pre-install the SIGTERM/SIGINT handler BEFORE the select! so
        // there's no window between bind() and the first poll where a
        // signal would default-terminate the worker. If install fails
        // we surface it instead of silently falling back to SIGINT-only:
        // a worker that quietly ignores SIGTERM is a graveyard for
        // orphaned processes under systemd / k8s.
        let shutdown_signal =
            install_shutdown_signal_handler().context("install_shutdown_signal_handler")?;
        // Watch the engine's failure handle unless the operator asked to keep a failed
        // engine up.
        let failure = watched_failure(&args, &runner);
        let (stop_connections, stop) = tokio::sync::watch::channel(false);
        return serve_until_shutdown(
            serve_with_nodelay(listener, app, stop),
            stop_connections,
            shutdown_signal,
            failure,
            ENGINE_FAILED_GRACE,
            SHUTDOWN_CLOSE_TIMEOUT,
            force_exit_after_close_overrun,
            runner,
        )
        .await;
    }

    // No API — read prompts from stdin.
    info!("stdin mode: type a prompt and press enter");
    use tokio::io::{AsyncBufReadExt, BufReader};
    let stdin = BufReader::new(tokio::io::stdin());
    let mut lines = stdin.lines();
    stdin_loop_then_close(&runner, &mut lines, args.max_tokens).await
}

/// Run [`stdin_loop`], then close the runner, also when the loop failed.
async fn stdin_loop_then_close<R>(
    runner: &Arc<Runner>,
    lines: &mut tokio::io::Lines<R>,
    max_tokens: u32,
) -> anyhow::Result<()>
where
    R: tokio::io::AsyncBufRead + Unpin,
{
    let result = stdin_loop(runner, lines, max_tokens).await;
    // EOF or a fatal error: run the same bounded teardown as API mode, so
    // close() is never skipped (in stream mode a parked relay only returns
    // once close() runs).
    close_runner_bounded(runner).await;
    result
}

/// Stdin mode's bounded close (API mode closes in [`serve_until_shutdown`]), so a
/// stuck peer / transport doesn't force the operator to escalate `kill` →
/// `kill -9`. `Runner::close()` is sync (parking_lot::Mutex) and may block_on
/// async transport teardown internally; dispatch via spawn_blocking so the
/// timer can actually fire, then await with [`SHUTDOWN_CLOSE_TIMEOUT`]. On
/// timeout we log loudly and return — the process exit will SIGKILL any
/// straggler threads, which is the right outcome at that point.
async fn close_runner_bounded(runner: &Arc<Runner>) {
    let r = runner.clone();
    let close_task = tokio::task::spawn_blocking(move || r.close());
    match tokio::time::timeout(SHUTDOWN_CLOSE_TIMEOUT, close_task).await {
        Ok(Ok(())) => info!("runner.close() complete"),
        Ok(Err(join_err)) => tracing::warn!(
            error = %join_err,
            "runner.close() task panicked"
        ),
        Err(_) => tracing::warn!(
            timeout_s = SHUTDOWN_CLOSE_TIMEOUT.as_secs(),
            "runner.close() exceeded timeout; abandoning teardown"
        ),
    }
}

/// Read prompts line by line and stream each completion to stdout until EOF.
async fn stdin_loop<R>(
    runner: &Arc<Runner>,
    lines: &mut tokio::io::Lines<R>,
    max_tokens: u32,
) -> anyhow::Result<()>
where
    R: tokio::io::AsyncBufRead + Unpin,
{
    let mut counter = 0usize;
    while let Some(line) = lines.next_line().await? {
        let line = line.trim().to_string();
        if line.is_empty() {
            continue;
        }
        counter += 1;
        let task = GenerationTask {
            task_id: format!("stdin-{counter}"),
            prompt: line,
            messages: Vec::new(),
            tools: None,
            tool_choice: None,
            max_tokens,
            temperature: 0.0,
            logprobs: 0,
            sampling: cascadia_types::SamplingParams::default(),
            enable_thinking: false,
            trust_remote_code: false,
            tenant: String::new(), // H.1b: single-tenant CLI path — LOCAL_NS
            resume_token_ids: None,
            decision: None,
        };
        // `generate_async`, not `generate`: this loop runs on the tokio
        // runtime, and the sync path would block a worker on the engine
        // mutex for a full step (#122). Benign while stdin is serial, but
        // it is the exact pattern the API layer had to unwind.
        let mut stream = match runner.generate_async(task).await {
            Ok(stream) => stream,
            // One bad input (e.g. a 1-token prompt on a stateful multi-stage
            // head) must not end the session: report it and read the next line.
            Err(e) if is_per_request_refusal(&e) => {
                eprintln!("request refused: {e}");
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        let stdout = std::io::stdout();
        let stderr = std::io::stderr();
        while let Some(chunk) = stream.next().await {
            write_stdin_chunk(&mut stdout.lock(), &mut stderr.lock(), &chunk)?;
        }
    }
    Ok(())
}

/// A submit error that refuses only this request (the input or the moment
/// was wrong, the engine is fine): the stdin loop reports it and continues.
/// Matches the API's 4xx/retry-later classes; anything else ends the loop.
fn is_per_request_refusal(e: &cascadia_engine::EngineError) -> bool {
    use cascadia_engine::EngineError as E;
    matches!(
        e,
        E::InvalidConfig(_) | E::PromptTooLong(_) | E::QueueFull { .. }
    )
}

/// Print one stdin-mode chunk: its text to `out`, a newline after the final
/// chunk, and a failed request's `error` to `err` (an error chunk carries no
/// text, so without this a failure looked like an empty answer).
fn write_stdin_chunk(
    out: &mut impl std::io::Write,
    err: &mut impl std::io::Write,
    chunk: &cascadia_types::Chunk,
) -> std::io::Result<()> {
    write!(out, "{}", chunk.text)?;
    if chunk.is_final {
        writeln!(out)?;
    }
    out.flush()?;
    if let Some(e) = &chunk.error {
        writeln!(err, "request failed: {e}")?;
    }
    Ok(())
}

#[cfg(test)]
mod stdin_mode_tests {
    use super::*;
    use cascadia_engine::{Engine, EngineError};
    use cascadia_types::{Chunk, TaskId};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;
    use tokio::io::AsyncBufReadExt;

    /// What the fake engine saw: the prompts it received, and its `close`.
    #[derive(Default)]
    struct Seen {
        prompts: Mutex<Vec<String>>,
        closed: AtomicBool,
    }

    /// A fake engine that refuses the prompt "bad", fails on "fatal" and
    /// answers each other prompt with one final chunk.
    struct PromptEngine {
        seen: Arc<Seen>,
        queued: Vec<TaskId>,
    }

    impl Engine for PromptEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> Result<(), EngineError> {
            self.seen.prompts.lock().unwrap().push(task.prompt.clone());
            match task.prompt.as_str() {
                "bad" => Err(EngineError::InvalidConfig("bad prompt".into())),
                "fatal" => Err(EngineError::Backend("boom".into())),
                _ => {
                    self.queued.push(task.task_id);
                    Ok(())
                }
            }
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            Ok(self
                .queued
                .drain(..)
                .map(|id| (id.clone(), Chunk::final_marker(id, "")))
                .collect())
        }
        fn close(&mut self) {
            self.seen.closed.store(true, Ordering::SeqCst);
        }
    }

    struct PromptEngineBuilder(Arc<Seen>);

    #[async_trait::async_trait]
    impl Builder for PromptEngineBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(PromptEngine {
                seen: self.0,
                queued: Vec::new(),
            }))
        }
    }

    async fn started() -> (Arc<Runner>, Arc<Seen>) {
        let seen = Arc::new(Seen::default());
        let runner = Arc::new(Runner::new(Box::new(PromptEngineBuilder(seen.clone()))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        (runner, seen)
    }

    #[tokio::test]
    async fn a_refused_request_does_not_end_the_stdin_loop() {
        let (runner, seen) = started().await;
        let mut lines = "bad\ngood\n".as_bytes().lines();
        stdin_loop(&runner, &mut lines, 4).await.unwrap();
        assert_eq!(*seen.prompts.lock().unwrap(), ["bad", "good"]);
    }

    #[tokio::test]
    async fn a_fatal_error_ends_the_stdin_loop_and_closes_the_runner() {
        let (runner, seen) = started().await;
        let mut lines = "fatal\ngood\n".as_bytes().lines();
        let err = stdin_loop_then_close(&runner, &mut lines, 4)
            .await
            .expect_err("a backend error ends the loop");
        assert!(err.to_string().contains("boom"), "{err}");
        assert_eq!(*seen.prompts.lock().unwrap(), ["fatal"]);
        assert!(seen.closed.load(Ordering::SeqCst), "the engine is closed");
    }

    #[test]
    fn client_refusals_keep_the_stdin_loop_going() {
        assert!(is_per_request_refusal(&EngineError::InvalidConfig(
            "1-token prompts are not supported".into()
        )));
        assert!(is_per_request_refusal(&EngineError::PromptTooLong(
            "x".into()
        )));
        assert!(is_per_request_refusal(&EngineError::QueueFull {
            queued: 1,
            cap: 1
        }));
        assert!(!is_per_request_refusal(&EngineError::NotConnected));
        assert!(!is_per_request_refusal(&EngineError::Backend(
            "boom".into()
        )));
        assert!(!is_per_request_refusal(&EngineError::NotLoaded));
    }

    #[test]
    fn stdin_chunks_print_text_and_report_errors() {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        write_stdin_chunk(
            &mut out,
            &mut err,
            &cascadia_types::Chunk::token("t", 1, "hi"),
        )
        .unwrap();
        write_stdin_chunk(
            &mut out,
            &mut err,
            &cascadia_types::Chunk::final_marker("t", ""),
        )
        .unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "hi\n");
        assert!(err.is_empty());

        let (mut out, mut err) = (Vec::new(), Vec::new());
        let failed = cascadia_types::Chunk::error("t", "link re-attached");
        write_stdin_chunk(&mut out, &mut err, &failed).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "\n");
        assert_eq!(
            String::from_utf8(err).unwrap(),
            "request failed: link re-attached\n"
        );
    }
}

/// The bundled Python exporter, included into the binary at build time.
/// Written to a temp file at runtime and invoked as a subprocess.
/// `CARGO_MANIFEST_DIR` is `<workspace>/crates/cascadia-cli`; jumping two
/// levels up reaches the workspace root reliably on both Unix and Windows
/// (raw `../../../tools/...` mixes path separators on Windows and breaks
/// `include_str!`).
const EXPORT_SCRIPT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/export_shards.py"
));

/// The exporter's pinned deps, compiled in beside the exporter itself so the
/// pins we print always match the exporter in *this* binary — a release bundle
/// carries no requirements.txt to point at.
const EXPORT_REQUIREMENTS: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/requirements.txt"
));

/// `pip install` line for the exporter deps, rendered from EXPORT_REQUIREMENTS
/// and aimed at `python`'s own pip — installing into whatever `pip` happens to
/// be on PATH is how you end up with the deps in the wrong interpreter.
///
/// Every entry is double-quoted: `>=`/`<`/`[extras]` need quoting, and double
/// quotes are the only form that survives sh, zsh, PowerShell and cmd.exe alike.
pub(crate) fn export_pip_install_line(python: &str) -> String {
    let pkgs: Vec<String> = EXPORT_REQUIREMENTS
        .lines()
        .map(|l| l.split('#').next().unwrap_or("").trim()) // drop comments
        .filter(|l| !l.is_empty())
        .map(|p| format!("\"{p}\""))
        .collect();
    // Quote the interpreter only when it needs it. No PowerShell `&` call
    // operator: `cfg!(windows)` is the build target, not the shell the user is
    // in, and `&` is a syntax error in cmd.exe and Git Bash. PowerShell users
    // with a spaced path add their own `&`; every other shell takes this as-is.
    let py = if python.contains(char::is_whitespace) {
        format!("\"{python}\"")
    } else {
        python.to_string()
    };
    format!("{py} -m pip install {}", pkgs.join(" "))
}

/// Sibling modules the exporter imports at runtime: the dedicated Gemma-4
/// exporter (dispatched for gemma4 models) and the short-alias registry.
/// They must be written next to export_shards.py in the temp dir so its
/// `from export_gemma4 import ...` / `from model_aliases import ...` resolve.
const GEMMA4_SCRIPT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/export_gemma4.py"
));
const ALIASES_SCRIPT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/model_aliases.py"
));
/// Qwen3.5-family exporter (IR surgery on the official int4 IR),
/// dispatched by export_shards.py for model_type qwen3_5_moe (Qwen3.5/3.6
/// MoE) and qwen3_5 (dense Qwen3.8).
const QWEN36_SCRIPT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/qwen36_surgery/export_qwen36_moe.py"
));
/// Gemma-4 VLM-IR -> text-only surgery exporter (grafts a text front-end and
/// slices at decoder boundaries on the OpenVINO IR, no torch), dispatched by
/// export_shards.py when --model is a gemma-4 OpenVINO-IR dir.
const GEMMA4_TEXT_SCRIPT: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tools/gemma4_surgery/export_gemma4_text.py"
));

/// Assemble the flag list passed to the embedded Python exporter (the args
/// after `python -u <script>`). Pure + side-effect-free so it's unit-testable
/// without spawning Python. Emits `--model --output-dir --num-stages
/// --quantization --target --default-dtype`, then `--static-seq` /
/// `--static-context` (NPU path only — on cpu-gpu they are simply not
/// forwarded; `cmd_shard` warns about the ignore), then `--layer-split` /
/// `--stage` when set.
///
/// Fails fast on the stable wire-format rule (NPU feeds KV as f16, so the
/// default dtype must be fp16); the exporter owns the static-shape rules
/// (static-seq == 1, context > seq) since it may relax them (e.g. chunked
/// prefill) without a CLI change.
fn shard_exporter_flags(args: &ShardArgs) -> Result<Vec<String>> {
    if args.target == ShardTarget::Npu && args.default_dtype != ShardDtype::Fp16 {
        return Err(anyhow!("--default-dtype must be fp16 for --target npu"));
    }
    if args.static_prefill_seq != 0 {
        if args.target != ShardTarget::Npu {
            return Err(anyhow!("--static-prefill-seq requires --target npu"));
        }
        if args.static_prefill_seq == 1 {
            return Err(anyhow!(
                "--static-prefill-seq must be 0 (off) or >= 2 (the chunked-prefill window)"
            ));
        }
        if args.static_prefill_seq > args.static_context.saturating_sub(1) {
            return Err(anyhow!(
                "--static-prefill-seq ({}) must be <= --static-context - 1 ({}) — a chunk \
                 wider than the KV window would evict its own tokens mid-chunk",
                args.static_prefill_seq,
                args.static_context.saturating_sub(1)
            ));
        }
    }
    let mut flags = vec![
        "--model".into(),
        args.model.clone(),
        "--output-dir".into(),
        args.output_dir.clone(),
        "--num-stages".into(),
        args.num_stages.to_string(),
        "--quantization".into(),
        args.quantization.as_arg().into(),
        "--target".into(),
        args.target.as_arg().into(),
        "--default-dtype".into(),
        args.default_dtype.as_arg().into(),
    ];
    if args.target == ShardTarget::Npu {
        flags.push("--static-seq".into());
        flags.push(args.static_seq.to_string());
        flags.push("--static-context".into());
        flags.push(args.static_context.to_string());
        if args.static_prefill_seq != 0 {
            flags.push("--static-prefill-seq".into());
            flags.push(args.static_prefill_seq.to_string());
        }
    }
    if let Some(s) = &args.layer_split {
        flags.push("--layer-split".into());
        flags.push(s.clone());
    }
    if let Some(s) = args.stage {
        flags.push("--stage".into());
        flags.push(s.to_string());
    }
    Ok(flags)
}

/// The imports the bundled exporter needs. Shared with `cascadia doctor` so the
/// two can't disagree about what "export packages present" means.
pub(crate) const EXPORT_IMPORTS: &str =
    "import torch, openvino, transformers, safetensors, huggingface_hub";

/// A Python interpreter and what it can do.
#[derive(Debug)]
pub(crate) struct PythonEnv {
    pub path: String,
    /// Version summary from the dependency probe; `None` if the imports failed
    /// (or `check_deps` was false), so callers can skip probing a second time.
    pub deps: Option<String>,
}

/// True only if the interpreter runs AND exits 0. Spawning is not enough: the
/// Windows Store `python3.exe` alias spawns, prints "Python was not found" and
/// exits 9009 — treating that as an interpreter is the very bug we're fixing.
fn python_runs(p: &str) -> bool {
    std::process::Command::new(p)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

/// Import the exporter's deps and report their versions. `None` if the imports
/// fail — that interpreter can't run the exporter.
fn probe_export_deps(p: &str) -> Option<String> {
    let code = format!(
        "{EXPORT_IMPORTS}; import sys; \
         print('python', sys.version.split()[0]); \
         print('torch', torch.__version__); \
         print('openvino', openvino.__version__); \
         print('transformers', transformers.__version__)"
    );
    let out = std::process::Command::new(p)
        .args(["-c", &code])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Resolve the interpreter to run the embedded exporter with: prefer one that
/// can import the deps, since on Windows `python3` is often a stub with no
/// packages while `python` is the real install. Falls back to any interpreter
/// that runs, so the caller can still surface the real `ModuleNotFoundError`.
pub(crate) fn resolve_python(explicit: Option<&str>, check_deps: bool) -> Result<PythonEnv> {
    let candidates: Vec<String> = match explicit {
        Some(p) => vec![p.to_string()],
        None => vec!["python3".to_string(), "python".to_string()],
    };
    let mut runnable: Option<String> = None;
    for p in &candidates {
        if check_deps {
            if let Some(deps) = probe_export_deps(p) {
                return Ok(PythonEnv {
                    path: p.clone(),
                    deps: Some(deps),
                });
            }
        }
        if runnable.is_none() && python_runs(p) {
            runnable = Some(p.clone());
        }
    }
    match (runnable, explicit) {
        (Some(path), _) => Ok(PythonEnv { path, deps: None }),
        (None, Some(p)) => Err(anyhow!(
            "cannot run the interpreter passed to --python: {p:?}"
        )),
        (None, None) => Err(anyhow!(
            "no Python interpreter found on PATH. Install Python 3.10+ or pass --python <path>."
        )),
    }
}

/// `--engine` that serves the shard tree at `dir`, mirroring the mapping in
/// cascadia-engine-openvino's staged-tree diagnostic: export_shards.py and the
/// gemma4 exporters write pipeline_config.json (gemma4 trees stamp a `gemma4*`
/// export_version), the surgery exporters write manifest.json.
fn shard_tree_engine(dir: &std::path::Path) -> &'static str {
    let read_key = |file: &str, key: &str| -> Option<String> {
        std::fs::read_to_string(dir.join(file))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v[key].as_str().map(str::to_owned))
    };
    if read_key("pipeline_config.json", "export_version").is_some_and(|v| v.starts_with("gemma4")) {
        return "gemma4";
    }
    if let Some(arch) = read_key("manifest.json", "arch") {
        if arch.starts_with("qwen3_5") {
            return "qwen35";
        }
        if matches!(
            arch.as_str(),
            "qwen4_moe" | "deepseek_v4" | "glm5" | "inkling" | "kimi_k2.6" | "minimax_m2"
        ) {
            return "sparse-moe";
        }
    }
    "ov-runtime"
}

async fn cmd_shard(args: ShardArgs) -> Result<()> {
    use std::process::{Command, Stdio};

    // Build (and validate) the exporter flag list up front so the NPU
    // fail-fast guard fires before we probe Python or spawn anything.
    let flags = shard_exporter_flags(&args)?;

    // static-seq/static-context are NPU-only; the exporter ignores them on the
    // cpu-gpu path. Warn if the user set them there so it isn't silent.
    if args.target != ShardTarget::Npu
        && (args.static_seq != 1 || args.static_context != DEFAULT_STATIC_CONTEXT)
    {
        eprintln!("warning: --static-seq/--static-context are ignored without --target npu");
    }

    // `--skip-check` means exactly that: don't import the deps just to pick an
    // interpreter (importing torch costs seconds).
    let env = resolve_python(args.python.as_deref(), !args.skip_check)?;
    let python = env.path.clone();

    if !args.skip_check {
        eprintln!("Checking Python environment for required packages...");
        match env.deps {
            Some(versions) => {
                for line in versions.lines() {
                    eprintln!("  {line}");
                }
                // NNCF is optional but warn if missing for INT4 quant.
                let nncf = Command::new(&python)
                    .args(["-c", "import nncf; print('nncf', nncf.__version__)"])
                    .output();
                match nncf {
                    Ok(o) if o.status.success() => {
                        eprintln!("  {}", String::from_utf8_lossy(&o.stdout).trim());
                    }
                    _ => {
                        if matches!(
                            args.quantization,
                            ShardQuant::Int4 | ShardQuant::Int4Asym | ShardQuant::Int8
                        ) {
                            eprintln!("  WARNING: nncf not installed; falls back to FP16 weights");
                        }
                    }
                }
            }
            // The chosen interpreter runs but can't import the deps: re-run the
            // import so the user sees the real ModuleNotFoundError.
            None => {
                let out = Command::new(&python)
                    .args(["-c", EXPORT_IMPORTS])
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .output();
                let stderr = out
                    .map(|o| String::from_utf8_lossy(&o.stderr).into_owned())
                    .unwrap_or_default();
                return Err(anyhow!(
                    "python environment check failed for interpreter {python:?}:\n{}\n\
                     Install: {}\n\
                     (or point at another interpreter with --python <path>)",
                    stderr.trim(),
                    export_pip_install_line(&python)
                ));
            }
        }
    }

    // Write the embedded exporter + its sibling modules into a temp dir so
    // export_shards.py's `from export_gemma4 import ...` / `from model_aliases
    // import ...` (run from that dir) resolve. `_tmpdir` is held until the end
    // of this function so the dir survives until the exporter exits.
    let _tmpdir = tempfile::Builder::new()
        .prefix("cascadia-export-")
        .tempdir()
        .context("creating temp dir for embedded exporter")?;
    let script_path = _tmpdir.path().join("export_shards.py");
    for (name, body) in [
        ("export_shards.py", EXPORT_SCRIPT),
        ("export_gemma4.py", GEMMA4_SCRIPT),
        ("model_aliases.py", ALIASES_SCRIPT),
        ("export_qwen36_moe.py", QWEN36_SCRIPT),
        ("export_gemma4_text.py", GEMMA4_TEXT_SCRIPT),
    ] {
        std::fs::write(_tmpdir.path().join(name), body)
            .with_context(|| format!("writing embedded {name} to temp dir"))?;
    }

    // Build python argv: `python -u <script> <flags…>` (flags already
    // validated + assembled by `shard_exporter_flags`).
    let mut cmd = Command::new(&python);
    cmd.arg("-u").arg(&script_path).args(&flags);
    eprintln!(
        "Running exporter: {} -u <embedded> {}",
        python,
        flags.join(" ")
    );
    let status = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .context("spawning python exporter")?;
    if !status.success() {
        return Err(anyhow!(
            "exporter exited with {} — see output above",
            status
        ));
    }
    // qwen3_5-family shards run the in-process stage chain, not the
    // per-stage worker mesh; give the right invocation per tree engine.
    let engine = shard_tree_engine(std::path::Path::new(&args.output_dir));
    if engine == "qwen35" {
        eprintln!(
            "\nShard tree written to {}. Run with:\n  cascadia run {} \
             --engine qwen35 --device CPU --api :8000",
            args.output_dir, args.output_dir
        );
    } else if args.num_stages == 1 {
        // Single stage: rank 0 is also the last stage, so there is no --next.
        eprintln!(
            "\nShard tree written to {}. Run with:\n  cascadia run {} \
             --engine {engine} --device GPU",
            args.output_dir, args.output_dir
        );
    } else {
        eprintln!(
            "\nShard tree written to {}. Run with:\n  cascadia worker --rank 0 --total {} \
             --engine {engine} --device GPU --model {} \
             --next <next-host>:9100 --api :8000",
            args.output_dir, args.num_stages, args.output_dir
        );
    }
    Ok(())
}

/// Parse `CASCADIA_API_MAX_CONCURRENT`. Unset or empty gives `default`. A
/// value that is not a positive number logs a warning and gives `default`.
fn api_max_concurrent(raw: Option<&str>, default: usize) -> usize {
    let raw = match raw.map(str::trim) {
        None | Some("") => return default,
        Some(r) => r,
    };
    match raw.parse::<usize>() {
        Ok(n) if n >= 1 => n,
        _ => {
            warn!(
                env = "CASCADIA_API_MAX_CONCURRENT",
                value = raw,
                used = default,
                "ignoring invalid env value"
            );
            default
        }
    }
}

#[cfg(test)]
mod python_tests {
    use super::*;

    fn worker(model: &str, engine: EngineKind) -> WorkerArgs {
        let mut a = WorkerArgs::single_node(
            model.into(),
            "GPU".into(),
            engine,
            ":8000".into(),
            None,
            1.0,
            Vec::new(),
            None,
            None,
        );
        a.engine = engine;
        a
    }

    /// The phase-split flags only exist in the ov-runtime static path; using
    /// one on another engine is rejected loudly (here: --gemv-offload on
    /// ov-genai), not silently ignored.
    #[test]
    fn worker_flags_reject_phase_split_without_ov_runtime() {
        let mut a = worker("m", EngineKind::OvGenai);
        a.gemv_offload = true;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("ov-runtime"), "{err}");
    }

    /// A prefill device (or parking) is meaningless with chunked prefill
    /// disabled — the two are mutually exclusive.
    #[test]
    fn worker_flags_reject_prefill_device_conflict_with_no_chunked() {
        let mut a = worker("m", EngineKind::OvRuntime);
        a.prefill_device = Some("NPU".into());
        a.no_chunked_prefill = true;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("conflict"), "{err}");
    }

    /// Packed multi-slot decode is an ov-runtime static-path feature; using it
    /// on another engine or at N<2 is rejected loudly. Multi-stage packed is
    /// ACCEPTED again — the #122 wedge (worker-thread starvation on rank 0)
    /// is fixed, so the old `--total 1` gate would only block a working
    /// configuration.
    #[test]
    fn worker_flags_gate_packed_slots() {
        let mut a = worker("m", EngineKind::OvGenai);
        a.packed_slots = 8;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("ov-runtime"), "{err}");

        let mut a = worker("m", EngineKind::OvRuntime);
        a.packed_slots = 1;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains(">= 2"), "{err}");

        let mut a = worker("m", EngineKind::OvRuntime);
        a.packed_slots = 8;
        a.total = 2;
        assert!(validate_worker_runtime_flags(&a).is_ok());

        let mut a = worker("m", EngineKind::OvRuntime);
        a.packed_slots = 8;
        assert!(validate_worker_runtime_flags(&a).is_ok());

        // the shared prefix lives inside the packed window, so it needs slots
        let mut a = worker("m", EngineKind::OvRuntime);
        a.packed_prefix = 128;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("--packed-slots"), "{err}");

        let mut a = worker("m", EngineKind::OvRuntime);
        a.packed_slots = 4;
        a.packed_prefix = 128;
        assert!(validate_worker_runtime_flags(&a).is_ok());
    }

    /// Prefix reuse is first-stage-only state: only rank 0 admits requests, and
    /// admission is what fills the shared prefix region, so a relay stage clamps
    /// every plan row's reuse to 0 and holds no KV for the tokens rank 0 skipped
    /// prefilling — wrong output with no error anywhere. Rejected at the CLI
    /// until relay-side prefix population exists. Multi-stage packed WITHOUT
    /// --packed-prefix must stay accepted (it was un-gated deliberately).
    #[test]
    fn worker_flags_gate_packed_prefix_multi_stage() {
        let mut a = worker("m", EngineKind::OvRuntime);
        a.packed_slots = 4;
        a.packed_prefix = 128;
        a.total = 2;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(
            err.contains("--packed-prefix is single-stage only"),
            "{err}"
        );
        assert!(err.contains("--total 1"), "{err}");

        // Single stage is the supported configuration.
        let mut a = worker("m", EngineKind::OvRuntime);
        a.packed_slots = 4;
        a.packed_prefix = 128;
        a.total = 1;
        assert!(validate_worker_runtime_flags(&a).is_ok());

        // Packed multi-stage decode without prefix reuse is untouched.
        let mut a = worker("m", EngineKind::OvRuntime);
        a.packed_slots = 4;
        a.total = 2;
        assert!(validate_worker_runtime_flags(&a).is_ok());
    }

    /// The two continuous-batching mechanisms target different engines, so
    /// asking for both at once is always rejected — whichever engine is named,
    /// the other flag's gate fires. Pins that the ov-genai (#116) and
    /// ov-runtime packed paths stay mutually exclusive.
    #[test]
    fn worker_flags_reject_cb_and_packed_slots_together() {
        let mut a = worker("m", EngineKind::OvGenai);
        a.cb = true;
        a.packed_slots = 8;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("ov-runtime"), "{err}");

        let mut a = worker("m", EngineKind::OvRuntime);
        a.cb = true;
        a.packed_slots = 8;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("ov-genai"), "{err}");
    }

    /// A valid phase split (ov-runtime + prefill device, chunked enabled) passes.
    #[test]
    fn worker_flags_accept_valid_phase_split() {
        let mut a = worker("m", EngineKind::OvRuntime);
        a.prefill_device = Some("NPU".into());
        assert!(validate_worker_runtime_flags(&a).is_ok());
    }

    /// Continuous batching lives in ov-genai's CBP path; --cb on any other
    /// engine is rejected loudly, not silently ignored.
    #[test]
    fn worker_flags_reject_cb_without_ov_genai() {
        let mut a = worker("m", EngineKind::OvRuntime);
        a.cb = true;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("ov-genai"), "{err}");

        // Tuning flags alone (without --cb) trip the same engine gate.
        let mut a = worker("m", EngineKind::Mock);
        a.cb_max_num_seqs = 32;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("ov-genai"), "{err}");
    }

    /// --cb-* tuning knobs without --cb are a misconfiguration, even on
    /// ov-genai — the operator believes batching is on when it is not.
    #[test]
    fn worker_flags_reject_cb_tuning_without_cb() {
        let mut a = worker("m", EngineKind::OvGenai);
        a.cb_cache_size = 4;
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("--cb"), "{err}");
    }

    /// The CPU long-prompt collapse is a documented hazard with no runtime
    /// signal of its own, so the worker says something at startup. Warn, not
    /// reject — CPU with short prompts is a real 1.6-2.1x win.
    #[test]
    fn cb_on_cpu_is_flagged_but_gpu_and_npu_are_not() {
        let mut a = worker("m", EngineKind::OvGenai);
        a.cb = true;
        for (device, want) in [
            ("CPU", true),
            ("cpu", true),
            (" CPU ", true),
            ("GPU", false),
            ("GPU.0", false),
            ("NPU", false),
            // Compound strings may resolve to CPU at runtime; we cannot know.
            ("AUTO", false),
            ("HETERO:CPU,GPU", false),
        ] {
            a.device = device.to_string();
            assert_eq!(cb_on_plain_cpu(&a), want, "device={device}");
        }
        // Without --cb there is nothing to warn about.
        a.cb = false;
        a.device = "CPU".to_string();
        assert!(!cb_on_plain_cpu(&a));
    }

    /// `--cb` on an NPU device is rejected up front. The docs say paged
    /// attention cannot work there; without the gate the operator pays a full
    /// model compile before OpenVINO throws.
    #[test]
    fn worker_flags_reject_cb_on_npu() {
        let mut a = worker("m", EngineKind::OvGenai);
        a.cb = true;
        a.device = "NPU".to_string();
        let err = validate_worker_runtime_flags(&a).unwrap_err().to_string();
        assert!(err.contains("NPU"), "{err}");

        // A compound AUTO/HETERO string that merely mentions NPU is not an
        // NPU target (matches device_is_npu's documented contract).
        let mut a = worker("m", EngineKind::OvGenai);
        a.cb = true;
        a.device = "HETERO:NPU,CPU".to_string();
        assert!(validate_worker_runtime_flags(&a).is_ok());
    }

    /// The full CB flag set on ov-genai passes validation.
    #[test]
    fn worker_flags_accept_cb_on_ov_genai() {
        let mut a = worker("m", EngineKind::OvGenai);
        a.cb = true;
        a.cb_cache_size = 4;
        a.cb_max_num_seqs = 32;
        a.cb_max_batched_tokens = 2048;
        a.cb_dynamic_split_fuse = Some(true);
        a.cb_prefix_caching = Some(true);
        assert!(validate_worker_runtime_flags(&a).is_ok());
    }

    #[test]
    fn explicit_interpreter_that_cannot_run_names_the_path() {
        // Must not tell the user to "pass --python" — they just did.
        let err = resolve_python(Some("cascadia-no-such-python"), false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("cascadia-no-such-python"), "{err}");
        assert!(!err.contains("on PATH"), "{err}");
    }

    #[test]
    fn pip_line_quotes_every_specifier_and_targets_the_interpreter() {
        let line = export_pip_install_line("python3");
        assert!(line.starts_with("python3 -m pip install "), "{line}");
        // Double quotes: the only form valid in sh, zsh, PowerShell and cmd.exe.
        assert!(line.contains("\"transformers>=5.2,<5.5\""), "{line}");
        assert!(line.contains("\"safetensors>=0.4\""), "{line}");
        // Comments and blank lines from requirements.txt never leak through.
        assert!(!line.contains('#'), "{line}");
        // An interpreter path with spaces stays one argument, and the line starts
        // with the path itself: a leading `&` would be PowerShell-only and a
        // syntax error in cmd.exe and Git Bash, which are the same target.
        let q = export_pip_install_line("C:\\Program Files\\Python\\python.exe");
        assert!(
            q.starts_with("\"C:\\Program Files\\Python\\python.exe\" -m pip"),
            "{q}"
        );
        assert!(!q.starts_with('&'), "{q}");
    }

    #[test]
    fn model_stem_handles_paths_and_repo_ids() {
        assert_eq!(model_stem("unsloth/Meta-Llama-3.1-8B"), "Meta-Llama-3.1-8B");
        assert_eq!(model_stem("C:\\models\\foo"), "foo");
        assert_eq!(model_stem("foo/"), "model");
        assert_eq!(model_stem(""), "model");
    }

    #[test]
    fn preflight_rejects_an_hf_id_with_the_command_to_run() {
        let err = preflight_model_path(&worker(
            "unsloth/Meta-Llama-3.1-8B-Instruct",
            EngineKind::OvRuntime,
        ))
        .unwrap_err()
        .to_string();
        assert!(err.contains("cascadia shard"), "{err}");
        // ov-genai cannot be fed a shard tree, so it gets different advice.
        let genai = preflight_model_path(&worker("org/name", EngineKind::OvGenai))
            .unwrap_err()
            .to_string();
        assert!(genai.contains("optimum-cli"), "{genai}");
    }

    #[test]
    fn preflight_covers_both_a_missing_path_and_an_hf_id() {
        // `out/llama-1stage` is a valid relative path AND shaped like a repo id,
        // so the message must not guess — it says both.
        let err = preflight_model_path(&worker("out/llama-1stage", EngineKind::OvRuntime))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("If that is a path, it does not exist"),
            "{err}"
        );
        assert!(err.contains("HuggingFace repo id"), "{err}");
    }

    #[test]
    fn flag_resolvers_reject_nonsense_and_size_the_cache_default() {
        assert!(resolve_api_max_body_bytes(0.0).is_err());
        assert!(resolve_api_max_body_bytes(f64::INFINITY).is_err());
        assert!(resolve_api_max_body_bytes(f64::NAN).is_err());
        assert_eq!(resolve_api_max_body_bytes(1.0).unwrap(), 1 << 20);
        // The upper bound is a bound, not decoration.
        assert_eq!(resolve_api_max_body_bytes(4096.0).unwrap(), 4096 << 20);
        assert!(resolve_api_max_body_bytes(4097.0).is_err());
        assert!(resolve_prefix_cache_bytes(Some(-1.0)).is_err());
        assert!(resolve_prefix_cache_bytes(Some(f64::INFINITY)).is_err());
        assert_eq!(resolve_prefix_cache_bytes(Some(0.0)).unwrap(), 0);
        let auto = resolve_prefix_cache_bytes(None).unwrap();
        assert!(auto <= cascadia_engine_openvino::prefix_cache::DEFAULT_PREFIX_CACHE_BYTES);
        // `auto <= DEFAULT` is also true of 0, which would disable the cache
        // the default exists to enable.
        assert!(auto > 0, "auto-sized budget must not disable the cache");
    }

    #[test]
    fn prefix_cache_budget_is_bounded_by_physical_ram() {
        const GIB: u64 = 1 << 30;
        let ram = Some(64 * GIB);
        // Saturating `as usize` used to turn this into usize::MAX, and the LRU
        // that bound never evicted anything.
        let err = resolve_prefix_cache_bytes_with(ram, Some(1e30))
            .unwrap_err()
            .to_string();
        assert!(err.contains("physical RAM"), "{err}");
        assert!(err.contains("64.0 GiB"), "{err}");
        assert!(resolve_prefix_cache_bytes_with(ram, Some(65.0)).is_err());
        // The whole of RAM is the boundary and is allowed: an operator who
        // means it can still hand the cache every byte the box has.
        assert_eq!(
            resolve_prefix_cache_bytes_with(ram, Some(64.0)).unwrap(),
            (64 * GIB) as usize
        );
        assert_eq!(
            resolve_prefix_cache_bytes_with(ram, Some(2.0)).unwrap(),
            (2 * GIB) as usize
        );
        // A quarter of RAM when it is below the 16 GiB default.
        assert_eq!(
            resolve_prefix_cache_bytes_with(Some(32 * GIB), None).unwrap(),
            (8 * GIB) as usize
        );
    }

    #[test]
    fn unreadable_ram_falls_back_to_the_default_and_accepts_explicit_values() {
        // sysinfo reports 0 in some containers; the budget must still be sane.
        assert_eq!(
            resolve_prefix_cache_bytes_with(None, None).unwrap(),
            cascadia_engine_openvino::prefix_cache::DEFAULT_PREFIX_CACHE_BYTES
        );
        // Nothing to validate an explicit value against — take the operator's
        // word for it (warned), but keep rejecting outright nonsense.
        assert_eq!(
            resolve_prefix_cache_bytes_with(None, Some(4.0)).unwrap(),
            4usize << 30
        );
        assert!(resolve_prefix_cache_bytes_with(None, Some(-1.0)).is_err());
    }

    #[test]
    fn preflight_advice_matches_the_engine() {
        // Each engine reads a different tree; don't send them all to ov-runtime.
        for (engine, needle) in [
            (EngineKind::Gemma4, "--engine gemma4"),
            (EngineKind::Qwen36Moe, "--engine qwen35"),
            (EngineKind::SparseMoe, "manifest.json"),
            (EngineKind::OvGenai, "optimum-cli"),
            (EngineKind::OvRuntime, "--engine ov-runtime"),
        ] {
            let err = preflight_model_path(&worker("org/name", engine))
                .unwrap_err()
                .to_string();
            assert!(err.contains(needle), "{engine:?}: {err}");
        }
    }

    #[test]
    fn preflight_ignores_a_draft_model_the_engine_never_reads() {
        // A relay rank launched from the same argv must not be rejected for a
        // draft IR it never opens.
        let dir = tempfile::tempdir().unwrap();
        let mut args = worker(&dir.path().to_string_lossy(), EngineKind::OvRuntime);
        args.draft_model = Some("unsloth/Llama-3.2-1B-Instruct".into());
        assert!(preflight_model_path(&args).is_ok());

        let mut relay = worker(&dir.path().to_string_lossy(), EngineKind::OvDistSpec);
        relay.draft_model = Some("unsloth/Llama-3.2-1B-Instruct".into());
        relay.rank = 1;
        relay.total = 2;
        assert!(preflight_model_path(&relay).is_ok());
        // …but the driver (rank 0) does read it.
        relay.rank = 0;
        assert!(preflight_model_path(&relay).is_err());
    }

    #[test]
    fn preflight_accepts_an_existing_dir_and_the_mock_engine() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_string_lossy().into_owned();
        assert!(preflight_model_path(&worker(&path, EngineKind::OvRuntime)).is_ok());
        assert!(preflight_model_path(&worker("mock-model", EngineKind::Mock)).is_ok());
    }

    #[test]
    fn preflight_rejects_a_draft_model_that_is_not_a_path() {
        let dir = tempfile::tempdir().unwrap();
        let mut args = worker(&dir.path().to_string_lossy(), EngineKind::OvGenai);
        args.draft_model = Some("unsloth/Llama-3.2-1B-Instruct".into());
        let err = preflight_model_path(&args).unwrap_err().to_string();
        assert!(err.contains("draft-model"), "{err}");
    }

    /// The post-shard run hint has to name the engine that actually serves the
    /// tree — a gemma4 tree told to run with `--engine ov-runtime` fails at
    /// load, minutes after the export the user just waited on.
    #[test]
    fn shard_tree_engine_matches_the_tree_shape() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(shard_tree_engine(dir.path()), "ov-runtime");

        std::fs::write(
            dir.path().join("pipeline_config.json"),
            r#"{"export_version": "gemma4_cached_v1"}"#,
        )
        .unwrap();
        assert_eq!(shard_tree_engine(dir.path()), "gemma4");

        std::fs::write(
            dir.path().join("pipeline_config.json"),
            r#"{"export_version": "v3"}"#,
        )
        .unwrap();
        assert_eq!(shard_tree_engine(dir.path()), "ov-runtime");

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("manifest.json"),
            r#"{"arch": "qwen3_5_moe"}"#,
        )
        .unwrap();
        assert_eq!(shard_tree_engine(dir.path()), "qwen35");
    }
}

#[cfg(test)]
mod ov_property_tests {
    use super::*;

    fn args_for(device: &str) -> WorkerArgs {
        args_for_engine(device, EngineKind::OvGenai)
    }

    fn args_for_engine(device: &str, engine: EngineKind) -> WorkerArgs {
        WorkerArgs::single_node(
            "model".into(),
            device.into(),
            engine,
            "127.0.0.1:8080".into(),
            None,
            1.0,
            Vec::new(),
            None,
            None,
        )
    }

    fn prop<'a>(props: &'a [(String, String)], key: &str) -> Option<&'a str> {
        props
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn device_is_npu_matches_npu_plugins_only() {
        assert!(device_is_npu("NPU"));
        assert!(device_is_npu("NPU.0"));
        assert!(device_is_npu("npu"));
        assert!(device_is_npu("  NPU  "));
        assert!(!device_is_npu("GPU"));
        assert!(!device_is_npu("CPU"));
        // Compound AUTO/HETERO strings that merely mention NPU are not NPU targets.
        assert!(!device_is_npu("AUTO:NPU,CPU"));
    }

    #[test]
    fn unset_flags_produce_no_properties() {
        let args = args_for("GPU");
        assert!(ov_perf_properties(&args).is_empty());
    }

    #[test]
    fn general_hints_map_to_ov_property_keys() {
        let mut args = args_for("GPU");
        args.ov_performance_mode = Some(OvPerformanceMode::Latency);
        args.ov_inference_precision = Some("f16".into());
        args.ov_num_streams = Some(2);
        args.ov_num_threads = Some(8);
        args.ov_allow_auto_batching = true;
        args.ov_execution_mode = Some(OvExecutionMode::Performance);

        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "PERFORMANCE_HINT"), Some("LATENCY"));
        assert_eq!(prop(&props, "INFERENCE_PRECISION_HINT"), Some("f16"));
        assert_eq!(prop(&props, "NUM_STREAMS"), Some("2"));
        assert_eq!(prop(&props, "INFERENCE_NUM_THREADS"), Some("8"));
        assert_eq!(prop(&props, "ALLOW_AUTO_BATCHING"), Some("true"));
        assert_eq!(prop(&props, "EXECUTION_MODE_HINT"), Some("PERFORMANCE"));
    }

    #[test]
    fn auto_batching_absent_when_flag_unset() {
        let args = args_for("GPU");
        assert_eq!(
            prop(&ov_perf_properties(&args), "ALLOW_AUTO_BATCHING"),
            None
        );
    }

    #[test]
    fn npu_props_dropped_on_non_npu_device() {
        let mut args = args_for("GPU");
        args.npu_prefill_chunk_size = Some(512);
        args.npu_max_prompt_len = Some(1024);
        args.npu_min_response_len = Some(128);

        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "NPUW_LLM_PREFILL_CHUNK_SIZE"), None);
        assert_eq!(prop(&props, "MAX_PROMPT_LEN"), None);
        assert_eq!(prop(&props, "MIN_RESPONSE_LEN"), None);
    }

    #[test]
    fn npu_props_included_on_npu_device() {
        let mut args = args_for("NPU.0");
        args.npu_prefill_chunk_size = Some(512);
        args.npu_max_prompt_len = Some(1024);
        args.npu_min_response_len = Some(128);

        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "NPUW_LLM_PREFILL_CHUNK_SIZE"), Some("512"));
        assert_eq!(prop(&props, "MAX_PROMPT_LEN"), Some("1024"));
        assert_eq!(prop(&props, "MIN_RESPONSE_LEN"), Some("128"));
    }

    #[test]
    fn npu_props_dropped_on_non_genai_engine_even_on_npu_device() {
        // MAX_PROMPT_LEN / MIN_RESPONSE_LEN / NPUW_LLM_PREFILL_CHUNK_SIZE are
        // ov::genai LLMPipeline convenience keys. Only ov-genai routes props
        // through the GenAI pipeline; the other OV engines hit raw
        // compile_model, which cannot consume them. So they must be gated on
        // engine == ov-genai, not device alone.
        for engine in [
            EngineKind::OvRuntime,
            EngineKind::Gemma4,
            EngineKind::OvDistSpec,
            EngineKind::SparseMoe,
            EngineKind::Qwen36Moe,
        ] {
            let mut args = args_for_engine("NPU.0", engine);
            args.npu_prefill_chunk_size = Some(512);
            args.npu_max_prompt_len = Some(1024);
            args.npu_min_response_len = Some(128);

            let props = ov_perf_properties(&args);
            assert_eq!(
                prop(&props, "NPUW_LLM_PREFILL_CHUNK_SIZE"),
                None,
                "{engine:?}"
            );
            assert_eq!(prop(&props, "MAX_PROMPT_LEN"), None, "{engine:?}");
            assert_eq!(prop(&props, "MIN_RESPONSE_LEN"), None, "{engine:?}");
        }
    }

    #[test]
    fn general_hints_still_apply_on_non_genai_engine() {
        // The engine gate is NPU-knob-specific; general hints stay engine-agnostic.
        let mut args = args_for_engine("GPU", EngineKind::OvRuntime);
        args.ov_performance_mode = Some(OvPerformanceMode::Latency);
        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "PERFORMANCE_HINT"), Some("LATENCY"));
    }

    #[test]
    fn ov_config_passthrough_forwards_arbitrary_keys() {
        let mut args = args_for("CPU");
        args.ov_config = vec!["ENABLE_MMAP=YES".into(), "KV_CACHE_PRECISION=u8".into()];
        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "ENABLE_MMAP"), Some("YES"));
        assert_eq!(prop(&props, "KV_CACHE_PRECISION"), Some("u8"));
    }

    #[test]
    fn ov_config_value_may_contain_equals() {
        // Split on the FIRST '=' only, so compound values survive.
        let mut args = args_for("CPU");
        args.ov_config = vec!["DEVICE_PROPERTIES=CPU:NUM_STREAMS=4".into()];
        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "DEVICE_PROPERTIES"), Some("CPU:NUM_STREAMS=4"));
    }

    #[test]
    fn ov_config_overrides_a_typed_flag_for_the_same_key() {
        // Passthrough is applied last and dedupes keeping the last write, so a
        // user who sets both wins with the raw value.
        let mut args = args_for("GPU");
        args.ov_num_streams = Some(2); // -> NUM_STREAMS=2
        args.ov_config = vec!["NUM_STREAMS=8".into()];
        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "NUM_STREAMS"), Some("8"));
        // and only once — the typed entry was removed, not shadowed.
        assert_eq!(props.iter().filter(|(k, _)| k == "NUM_STREAMS").count(), 1);
    }

    #[test]
    fn ov_config_npu_key_gated_off_on_cpu() {
        let mut args = args_for("CPU");
        args.ov_config = vec!["NPUW_LLM_PREFILL_CHUNK_SIZE=512".into()];
        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "NPUW_LLM_PREFILL_CHUNK_SIZE"), None);
    }

    #[test]
    fn ov_config_npu_key_passes_on_npu_genai() {
        let mut args = args_for_engine("NPU.0", EngineKind::OvGenai);
        args.ov_config = vec!["NPU_USE_NPUW=YES".into()];
        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "NPU_USE_NPUW"), Some("YES"));
    }

    #[test]
    fn ov_config_validator_rejects_malformed() {
        assert!(validate_ov_config("ENABLE_MMAP=YES").is_ok());
        assert!(validate_ov_config("EMPTY_VALUE_OK=").is_ok());
        assert!(validate_ov_config("no_equals").is_err());
        assert!(validate_ov_config("=no_key").is_err());
        assert!(validate_ov_config("   =x").is_err());
    }

    #[test]
    fn general_hints_apply_on_qwen35_engine() {
        // The qwen35 builder forwards these via `with_ov_properties`.
        let mut args = args_for_engine("GPU", EngineKind::Qwen36Moe);
        args.ov_num_threads = Some(8);
        let props = ov_perf_properties(&args);
        assert_eq!(prop(&props, "INFERENCE_NUM_THREADS"), Some("8"));
    }
}

#[cfg(test)]
mod cli_version_tests {
    use super::*;

    #[test]
    fn version_flag_reports_the_workspace_version() {
        let err = Cli::try_parse_from(["cascadia", "--version"])
            .expect_err("--version stops parsing with a DisplayVersion error");
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
        assert!(err.to_string().contains(env!("CARGO_PKG_VERSION")));
    }
}

#[cfg(test)]
mod engine_failure_tests {
    use super::*;
    use cascadia_engine::{Engine, EngineError, EngineFailure};
    use cascadia_types::{Chunk, TaskId};
    use std::time::{Duration, Instant};

    /// A fake engine whose failure handle the test sets, as qwen36 sets its own. Its `close`
    /// takes the given time, standing in for a teardown stuck on a faulted request.
    struct FailingLater(EngineFailure, Duration);

    impl Engine for FailingLater {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            Ok(Vec::new())
        }
        fn failure(&self) -> EngineFailure {
            self.0.clone()
        }
        fn close(&mut self) {
            std::thread::sleep(self.1);
        }
    }

    struct FailingLaterBuilder(EngineFailure, Duration);

    #[async_trait::async_trait]
    impl Builder for FailingLaterBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(FailingLater(self.0, self.1)))
        }
    }

    async fn started(handle: &EngineFailure) -> Arc<Runner> {
        started_with_close(handle, Duration::ZERO).await
    }

    async fn started_with_close(handle: &EngineFailure, close: Duration) -> Arc<Runner> {
        let runner = Arc::new(Runner::new(Box::new(FailingLaterBuilder(
            handle.clone(),
            close,
        ))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        runner
    }

    /// A connection-stop sender no connection watches (the serve here is a pending future).
    fn unwatched() -> tokio::sync::watch::Sender<bool> {
        tokio::sync::watch::channel(false).0
    }

    /// A shutdown future the test fires by hand, standing in for SIGTERM.
    fn signal() -> (
        tokio::sync::oneshot::Sender<()>,
        impl std::future::Future<Output = ShutdownSignal>,
    ) {
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        (tx, async move {
            let _ = rx.await;
            ShutdownSignal::Sigterm
        })
    }

    /// The default: the engine fails mid-serve, the serve loop stops, waits out the grace, closes
    /// the runner and returns `Err` (a non-zero exit) carrying the reason.
    #[tokio::test]
    async fn an_engine_failure_returns_err_after_the_grace_and_closes_the_runner() {
        let handle = EngineFailure::default();
        let runner = started(&handle).await;
        let (_tx, shutdown) = signal();
        let grace = Duration::from_millis(300);
        let setter = handle.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            setter.set("stage1 could not be recovered");
        });
        let t0 = Instant::now();
        let r = serve_until_shutdown(
            std::future::pending(),
            unwatched(),
            shutdown,
            Some(runner.engine_failure()),
            grace,
            SHUTDOWN_CLOSE_TIMEOUT,
            || panic!("the close finished in time"),
            runner.clone(),
        )
        .await;
        let took = t0.elapsed();
        let err = r.expect_err("an engine failure exits non-zero").to_string();
        assert!(
            err.contains("engine failed: stage1 could not be recovered")
                && err.contains("supervisor restarts the server"),
            "{err}"
        );
        assert!(
            took >= Duration::from_millis(50) + grace && took < Duration::from_secs(5),
            "noticed, then the grace: {took:?}"
        );
        assert!(
            runner
                .submit(GenerationTask::new("after", "hello"))
                .is_err(),
            "the runner is closed"
        );
    }

    /// `--keep-serving-on-engine-failure`: a failed engine keeps the server up (it refuses with a
    /// 5xx), and a SIGTERM still exits 0.
    #[tokio::test]
    async fn with_the_opt_out_a_failed_engine_keeps_serving_and_a_signal_exits_ok() {
        let handle = EngineFailure::default();
        let runner = started(&handle).await;
        handle.set("stage1 could not be recovered");
        let (tx, shutdown) = signal();
        let serving = tokio::spawn(serve_until_shutdown(
            std::future::pending(),
            unwatched(),
            shutdown,
            None,
            Duration::from_millis(50),
            SHUTDOWN_CLOSE_TIMEOUT,
            || panic!("the close finished in time"),
            runner,
        ));
        tokio::time::sleep(ENGINE_FAILURE_POLL * 3).await;
        assert!(!serving.is_finished(), "still serving");
        tx.send(()).unwrap();
        serving.await.unwrap().expect("a signal shutdown exits 0");
    }

    /// A healthy engine, watched: a SIGTERM exits 0 at once, with no grace.
    #[tokio::test]
    async fn a_signal_with_a_healthy_engine_exits_ok_without_the_grace() {
        let handle = EngineFailure::default();
        let runner = started(&handle).await;
        let (tx, shutdown) = signal();
        tx.send(()).unwrap();
        let t0 = Instant::now();
        serve_until_shutdown(
            std::future::pending(),
            unwatched(),
            shutdown,
            Some(runner.engine_failure()),
            Duration::from_secs(30),
            SHUTDOWN_CLOSE_TIMEOUT,
            || panic!("the close finished in time"),
            runner,
        )
        .await
        .expect("a signal shutdown exits 0");
        assert!(t0.elapsed() < Duration::from_secs(5));
    }

    /// After an engine failure, a close that overruns its bound forces the exit (`force_exit`;
    /// `process::exit(1)` in production) rather than return into a runtime drop that would wait
    /// on the stuck close forever.
    #[tokio::test]
    async fn an_overrunning_close_after_an_engine_failure_forces_the_exit() {
        let handle = EngineFailure::default();
        let runner = started_with_close(&handle, Duration::from_secs(1)).await;
        handle.set("stage1 could not be recovered");
        let (_tx, shutdown) = signal();
        let forced = std::sync::atomic::AtomicBool::new(false);
        let t0 = Instant::now();
        let r = serve_until_shutdown(
            std::future::pending(),
            unwatched(),
            shutdown,
            Some(runner.engine_failure()),
            Duration::ZERO,
            Duration::from_millis(100),
            || forced.store(true, std::sync::atomic::Ordering::SeqCst),
            runner,
        )
        .await;
        assert!(forced.load(std::sync::atomic::Ordering::SeqCst), "forced");
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "did not wait out the close"
        );
        assert!(r.is_err());
    }

    /// The signal path forces the exit on an overrun too, instead of returning into a
    /// runtime drop that would wait on the stuck close. A close in time is never forced (the
    /// tests above).
    #[tokio::test]
    async fn an_overrunning_close_after_a_signal_forces_the_exit() {
        let handle = EngineFailure::default();
        let runner = started_with_close(&handle, Duration::from_secs(1)).await;
        let (tx, shutdown) = signal();
        tx.send(()).unwrap();
        let forced = std::sync::atomic::AtomicBool::new(false);
        let t0 = Instant::now();
        serve_until_shutdown(
            std::future::pending(),
            unwatched(),
            shutdown,
            Some(runner.engine_failure()),
            Duration::ZERO,
            Duration::from_millis(100),
            || forced.store(true, std::sync::atomic::Ordering::SeqCst),
            runner,
        )
        .await
        .expect("no engine failure: the signal path returns Ok when force_exit returns");
        assert!(forced.load(std::sync::atomic::Ordering::SeqCst), "forced");
        assert!(
            t0.elapsed() < Duration::from_secs(1),
            "did not wait out the close"
        );
    }

    /// Read from `conn` until `needle` has arrived (`true`) or the peer closed (`false`).
    async fn read_until(
        conn: &mut tokio::net::TcpStream,
        seen: &mut Vec<u8>,
        needle: &str,
    ) -> bool {
        use tokio::io::AsyncReadExt;
        let mut buf = [0u8; 1024];
        loop {
            if String::from_utf8_lossy(seen).contains(needle) {
                return true;
            }
            let n = tokio::time::timeout(Duration::from_secs(5), conn.read(&mut buf))
                .await
                .expect("read timed out")
                .expect("read");
            if n == 0 {
                return false;
            }
            seen.extend_from_slice(&buf[..n]);
        }
    }

    /// Once the connections are told to stop, an idle keep-alive connection is closed
    /// at once, so it cannot send a new request into the grace, while a response in flight on
    /// another connection still streams to its end.
    #[tokio::test]
    async fn stopped_connections_admit_no_new_request_and_finish_the_one_in_flight() {
        use tokio::io::AsyncWriteExt;
        let slow = || async {
            let parts = futures::stream::unfold(0, |i| async move {
                match i {
                    0 => Some((Ok::<_, std::io::Error>("first;".to_string()), 1)),
                    1 => {
                        tokio::time::sleep(Duration::from_millis(300)).await;
                        Some((Ok("last.".to_string()), 2))
                    }
                    _ => None,
                }
            });
            axum::body::Body::from_stream(parts)
        };
        let app = axum::Router::new()
            .route("/quick", axum::routing::get(|| async { "quick." }))
            .route("/slow", axum::routing::get(slow));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop_connections, stop) = tokio::sync::watch::channel(false);
        tokio::spawn(serve_with_nodelay(listener, app, stop));

        // A keep-alive connection that has finished its request, and one streaming a response.
        let mut idle = tokio::net::TcpStream::connect(addr).await.unwrap();
        idle.write_all(b"GET /quick HTTP/1.1\r\nHost: t\r\n\r\n")
            .await
            .unwrap();
        let mut idle_seen = Vec::new();
        assert!(read_until(&mut idle, &mut idle_seen, "quick.").await);
        let mut busy = tokio::net::TcpStream::connect(addr).await.unwrap();
        busy.write_all(b"GET /slow HTTP/1.1\r\nHost: t\r\n\r\n")
            .await
            .unwrap();
        let mut busy_seen = Vec::new();
        assert!(read_until(&mut busy, &mut busy_seen, "first;").await);

        stop_connections.send(true).unwrap();
        assert!(
            !read_until(&mut idle, &mut idle_seen, "never").await,
            "the idle keep-alive connection is closed"
        );
        assert!(
            read_until(&mut busy, &mut busy_seen, "last.").await,
            "the response in flight finished"
        );
        assert!(
            !read_until(&mut busy, &mut busy_seen, "never").await,
            "then its connection closed"
        );
    }

    /// The opt-out wiring `cmd_worker` uses. With
    /// `--keep-serving-on-engine-failure` nothing is watched, and a reported failure does not end
    /// the serve; without it the same failure does.
    #[tokio::test]
    async fn the_opt_out_flag_stops_a_reported_failure_from_ending_the_serve() {
        let single = || {
            WorkerArgs::single_node(
                "m".into(),
                "GPU".into(),
                EngineKind::Mock,
                ":8000".into(),
                None,
                1.0,
                Vec::new(),
                None,
                None,
            )
        };
        let mut keep = single();
        keep.keep_serving_on_engine_failure = true;
        let handle = EngineFailure::default();
        let runner = started(&handle).await;
        handle.set("stage1 could not be recovered");

        let watched = watched_failure(&keep, &runner);
        assert!(watched.is_none(), "the opt-out watches nothing");
        let (tx, shutdown) = signal();
        let serving = tokio::spawn(serve_until_shutdown(
            std::future::pending(),
            unwatched(),
            shutdown,
            watched,
            Duration::ZERO,
            SHUTDOWN_CLOSE_TIMEOUT,
            || panic!("the close finished in time"),
            runner.clone(),
        ));
        tokio::time::sleep(ENGINE_FAILURE_POLL * 3).await;
        assert!(!serving.is_finished(), "still serving after the failure");
        tx.send(()).unwrap();
        serving.await.unwrap().expect("a signal shutdown exits 0");

        let handle = EngineFailure::default();
        let runner = started(&handle).await;
        handle.set("stage1 could not be recovered");
        let watched = watched_failure(&single(), &runner);
        assert_eq!(
            watched.as_ref().and_then(|f| f.reason()).as_deref(),
            Some("stage1 could not be recovered")
        );
        let (_tx, shutdown) = signal();
        let r = serve_until_shutdown(
            std::future::pending(),
            unwatched(),
            shutdown,
            watched,
            Duration::ZERO,
            SHUTDOWN_CLOSE_TIMEOUT,
            || panic!("the close finished in time"),
            runner,
        )
        .await;
        assert!(r.is_err(), "the default exits on the failure");
    }

    #[test]
    fn the_opt_out_flag_parses_on_worker_and_run_and_defaults_off() {
        let run = |extra: &[&str]| {
            let mut argv = vec!["cascadia", "run", "some-model-dir"];
            argv.extend_from_slice(extra);
            match Cli::try_parse_from(argv).expect("parse run argv").cmd {
                Command::Run(args) => args.keep_serving_on_engine_failure,
                _ => panic!("expected run subcommand"),
            }
        };
        assert!(!run(&[]));
        assert!(run(&["--keep-serving-on-engine-failure"]));
        let worker = |extra: &[&str]| {
            let mut argv = vec![
                "cascadia", "worker", "--rank", "0", "--total", "1", "--model", "m",
            ];
            argv.extend_from_slice(extra);
            match Cli::try_parse_from(argv).expect("parse worker argv").cmd {
                Command::Worker(args) => args.keep_serving_on_engine_failure,
                _ => panic!("expected worker subcommand"),
            }
        };
        assert!(!worker(&[]));
        assert!(worker(&["--keep-serving-on-engine-failure"]));
        let single = WorkerArgs::single_node(
            "m".into(),
            "GPU".into(),
            EngineKind::Mock,
            ":8000".into(),
            None,
            1.0,
            Vec::new(),
            None,
            None,
        );
        assert!(!single.keep_serving_on_engine_failure);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model dir whose tokenizer_config.json carries `template` and the
    /// five marker tokens a marker dialect needs.
    fn model_with_template(template: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let markers = [
            "<|message_model|>",
            "<|content_text|>",
            "<|content_thinking|>",
            "<|end_message|>",
            "<|content_invoke_tool_json|>",
        ];
        let decoder: serde_json::Map<String, serde_json::Value> = markers
            .iter()
            .enumerate()
            .map(|(i, m)| {
                (
                    (100 + i).to_string(),
                    serde_json::json!({ "content": m, "special": true }),
                )
            })
            .collect();
        let cfg = serde_json::json!({
            "chat_template": template,
            "added_tokens_decoder": decoder,
        });
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        dir
    }

    /// The engine stop check is off exactly when the API gets a marker
    /// dialect, on the builders of both engines that run one-shot
    /// generations: decided the way `cmd_worker` does (one dialect load,
    /// `is_none()`), then read back off the built ov-genai builder and the
    /// sparse-moe config.
    #[test]
    fn engine_stop_check_is_off_for_a_marker_dialect_model() {
        let marker = model_with_template(
            "{% for m in messages %}<|message_model|><|content_thinking|>{{ m.content }}<|end_message|>{% endfor %}",
        );
        let plain = model_with_template("{% for m in messages %}{{ m.content }}{% endfor %}");
        let none = tempfile::tempdir().unwrap();
        let built = |engine: EngineKind, name: &str, model: &str| -> bool {
            let argv = [
                "cascadia", "worker", "--rank", "0", "--total", "1", "--engine", name, "--model",
                model,
            ];
            let Command::Worker(args) = Cli::try_parse_from(argv).expect("parse worker argv").cmd
            else {
                panic!("expected worker subcommand");
            };
            assert_eq!(args.engine, engine);
            let check = model_marker_dialect(args.engine, &args.model).is_none();
            match engine {
                EngineKind::OvGenai => ov_genai_builder(&args, check).unwrap().engine_stop_check,
                EngineKind::SparseMoe => sparse_moe_config(&args, check).unwrap().engine_stop_check,
                _ => unreachable!(),
            }
        };
        for (engine, name) in [
            (EngineKind::OvGenai, "ov-genai"),
            (EngineKind::SparseMoe, "sparse-moe"),
        ] {
            let m = marker.path().to_str().unwrap();
            assert!(
                model_marker_dialect(engine, m).is_some(),
                "{engine:?}: the fixture must give the API a marker dialect"
            );
            assert!(!built(engine, name, m), "{engine:?}: marker model");
            assert!(
                built(engine, name, plain.path().to_str().unwrap()),
                "{engine:?}: plain template"
            );
            assert!(
                built(engine, name, none.path().to_str().unwrap()),
                "{engine:?}: no template"
            );
        }
    }

    #[test]
    fn api_max_concurrent_rejects_bad_values() {
        assert_eq!(api_max_concurrent(None, 64), 64);
        assert_eq!(api_max_concurrent(Some(""), 64), 64);
        assert_eq!(api_max_concurrent(Some("abc"), 64), 64);
        assert_eq!(api_max_concurrent(Some("0"), 64), 64);
        assert_eq!(api_max_concurrent(Some("-1"), 64), 64);
        assert_eq!(api_max_concurrent(Some("8"), 64), 8);
    }

    #[test]
    fn check_admission_fits_keeps_chat_plus_decisions_within_the_queue() {
        assert!(check_admission_fits(16, 16, true).is_ok());
        assert!(check_admission_fits(16, 240, true).is_ok());
        assert!(check_admission_fits(64, 192, true).is_ok(), "exactly 256");
        for (chat, decisions) in [(64, 193), (300, 1), (usize::MAX, 240)] {
            let err = check_admission_fits(chat, decisions, true)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains(&format!("CASCADIA_API_MAX_CONCURRENT ({chat})"))
                    && err.contains(&format!("--max-decision-requests ({decisions})"))
                    && err.contains(&format!(
                        "at most {}",
                        cascadia_engine_openvino::dist_spec::MAX_PENDING_TASKS
                    )),
                "{err}"
            );
        }
        // Without /v1/decisions there is no decision pool: any chat pool starts.
        for (chat, decisions) in [(64, 193), (300, 240), (usize::MAX, 240)] {
            assert!(check_admission_fits(chat, decisions, false).is_ok());
        }
    }

    #[test]
    fn load_decisions_serves_only_a_usable_tree_on_the_api_rank() {
        // A usable tree: a Clef decision.json (no family section needed) and a word-level
        // tokenizer.json, so only the gates can turn it off.
        let usable = tempfile::tempdir().unwrap();
        std::fs::write(
            usable.path().join("decision.json"),
            r#"{"family": "clef", "max_tokens": 64}"#,
        )
        .unwrap();
        std::fs::write(
            usable.path().join("tokenizer.json"),
            r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
                "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
                "post_processor": null, "decoder": null,
                "model": {"type": "WordLevel", "vocab": {"[unk]": 0, "a": 1},
                          "unk_token": "[unk]"}}"#,
        )
        .unwrap();
        let unusable = tempfile::tempdir().unwrap();
        std::fs::write(unusable.path().join("decision.json"), "{").unwrap();
        let worker = |engine: &str, model: &std::path::Path| {
            let cli = Cli::try_parse_from([
                "cascadia",
                "worker",
                "--rank",
                "0",
                "--total",
                "1",
                "--engine",
                engine,
                "--model",
                model.to_str().unwrap(),
            ])
            .expect("parse worker argv");
            let Command::Worker(args) = cli.cmd else {
                panic!("expected worker subcommand");
            };
            args
        };
        assert!(
            load_decisions(&worker("qwen35", usable.path()), true, 0)
                .is_some_and(|svc| !svc.prefix_reuse),
            "a usable tree on the API rank, with no prefix reuse while the cache is off"
        );
        assert!(
            load_decisions(&worker("qwen35", usable.path()), false, 0).is_none(),
            "not the API rank"
        );
        assert!(
            load_decisions(&worker("mock", usable.path()), true, 0).is_none(),
            "not qwen35"
        );
        // The admission check then sees no decision pool.
        assert!(
            load_decisions(&worker("qwen35", unusable.path()), true, 0).is_none(),
            "unusable"
        );
    }

    /// Parse a `cascadia shard …` argv into its `ShardArgs` (panics on a
    /// non-shard parse) so the flag-builder tests exercise the real clap path.
    fn parse_shard(argv: &[&str]) -> ShardArgs {
        let cli = Cli::try_parse_from(argv).expect("parse shard argv");
        match cli.cmd {
            Command::Shard(args) => args,
            _ => panic!("expected shard subcommand"),
        }
    }

    /// True if `flag` appears immediately followed by `value` in the argv.
    fn has_pair(flags: &[String], flag: &str, value: &str) -> bool {
        flags.windows(2).any(|w| w[0] == flag && w[1] == value)
    }

    /// NPU with a non-fp16 default dtype fails fast in the pure builder.
    #[test]
    fn shard_flags_npu_fp32_is_err() {
        let args = parse_shard(&[
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "2",
            "--target",
            "npu",
            "--default-dtype",
            "fp32",
        ]);
        assert!(shard_exporter_flags(&args).is_err());
    }

    /// NPU (fp16) forwards target, dtype, and the static-shape flags.
    #[test]
    fn shard_flags_npu_forwards_static() {
        let args = parse_shard(&[
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "2",
            "--target",
            "npu",
        ]);
        let flags = shard_exporter_flags(&args).expect("npu fp16 flags");
        assert!(has_pair(&flags, "--target", "npu"));
        assert!(has_pair(&flags, "--default-dtype", "fp16"));
        assert!(flags.iter().any(|f| f == "--static-seq"));
        assert!(flags.iter().any(|f| f == "--static-context"));
    }

    /// Default (cpu-gpu) forwards target + dtype but omits the static flags.
    #[test]
    fn shard_flags_cpu_gpu_omits_static() {
        let args = parse_shard(&[
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "2",
        ]);
        let flags = shard_exporter_flags(&args).expect("cpu-gpu flags");
        assert!(has_pair(&flags, "--target", "cpu-gpu"));
        assert!(has_pair(&flags, "--default-dtype", "fp16"));
        assert!(!flags.iter().any(|f| f == "--static-seq"));
        assert!(!flags.iter().any(|f| f == "--static-context"));
    }

    /// `--static-prefill-seq` needs `--target npu` (chunked prefill is a
    /// static-KV-path feature); the default cpu-gpu target rejects it.
    #[test]
    fn shard_flags_static_prefill_seq_requires_npu() {
        let args = parse_shard(&[
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "1",
            "--static-prefill-seq",
            "4",
        ]);
        let err = shard_exporter_flags(&args).unwrap_err().to_string();
        assert!(err.contains("--target npu"), "{err}");
    }

    /// `--static-prefill-seq 1` is nonsense (a 1-wide chunk is the seq=1 decode
    /// path); only 0 (off) or >= 2 is valid.
    #[test]
    fn shard_flags_static_prefill_seq_one_rejected() {
        let args = parse_shard(&[
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "1",
            "--target",
            "npu",
            "--static-prefill-seq",
            "1",
        ]);
        let err = shard_exporter_flags(&args).unwrap_err().to_string();
        assert!(err.contains(">= 2"), "{err}");
    }

    /// A chunk wider than the KV window would evict its own tokens mid-chunk:
    /// `--static-prefill-seq` must be <= `--static-context - 1`.
    #[test]
    fn shard_flags_static_prefill_seq_exceeds_context_rejected() {
        let args = parse_shard(&[
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "1",
            "--target",
            "npu",
            "--static-context",
            "8",
            "--static-prefill-seq",
            "8",
        ]);
        let err = shard_exporter_flags(&args).unwrap_err().to_string();
        assert!(err.contains("evict"), "{err}");
    }

    /// A valid `--static-prefill-seq` is forwarded to the exporter verbatim
    /// (a dropped/defaulted value would silently export a wrong-shape variant).
    #[test]
    fn shard_flags_static_prefill_seq_forwarded() {
        let args = parse_shard(&[
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "1",
            "--target",
            "npu",
            "--static-context",
            "1024",
            "--static-prefill-seq",
            "64",
        ]);
        let flags = shard_exporter_flags(&args).expect("valid prefill-seq flags");
        assert!(has_pair(&flags, "--static-prefill-seq", "64"), "{flags:?}");
    }

    /// Golden vector: pins VALUES (not just flag presence), `--quantization`
    /// forwarding, and flag/value adjacency for the whole NPU argv — a bug
    /// that pushes a default instead of the user's value passes every
    /// presence-only assertion and exports a wrong-shape shard silently.
    #[test]
    fn shard_flags_npu_golden_vector() {
        let args = parse_shard(&[
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "2",
            "--quantization",
            "int8",
            "--target",
            "npu",
            "--static-context",
            "2048",
        ]);
        let expected: Vec<String> = [
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "2",
            "--quantization",
            "int8",
            "--target",
            "npu",
            "--default-dtype",
            "fp16",
            "--static-seq",
            "1",
            "--static-context",
            "2048",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert_eq!(shard_exporter_flags(&args).expect("npu golden"), expected);
    }

    /// `--layer-split`/`--stage` are forwarded when present.
    #[test]
    fn shard_flags_forwards_layer_split_and_stage() {
        let args = parse_shard(&[
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "2",
            "--layer-split",
            "8",
            "--stage",
            "1",
        ]);
        let flags = shard_exporter_flags(&args).expect("layer-split/stage flags");
        assert!(has_pair(&flags, "--layer-split", "8"));
        assert!(has_pair(&flags, "--stage", "1"));
    }

    /// `--target npu` parses into the NPU variant.
    #[test]
    fn shard_target_npu_parses() {
        let cli = Cli::try_parse_from([
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "2",
            "--target",
            "npu",
        ])
        .expect("parse shard --target npu");
        let Command::Shard(args) = cli.cmd else {
            panic!("expected shard subcommand");
        };
        assert_eq!(args.target, ShardTarget::Npu);
    }

    /// Omitting `--target` defaults to the cpu-gpu path (backward compatible).
    #[test]
    fn shard_target_defaults_to_cpu_gpu() {
        let cli = Cli::try_parse_from([
            "cascadia",
            "shard",
            "--model",
            "m",
            "--output-dir",
            "o",
            "--num-stages",
            "2",
        ])
        .expect("parse shard without --target");
        let Command::Shard(args) = cli.cmd else {
            panic!("expected shard subcommand");
        };
        assert_eq!(args.target, ShardTarget::CpuGpu);
    }

    /// `run`'s two forwarded knobs must survive the trip into `WorkerArgs`.
    /// They used to be written over `single_node`'s hard-coded defaults after
    /// construction, so `--prefix-cache-gb 0` would have quietly left the
    /// cache on if either patch line went missing.
    #[test]
    fn run_forwards_the_prefix_cache_and_body_flags_to_the_worker() {
        let cli = Cli::try_parse_from([
            "cascadia",
            "run",
            "some-model-dir",
            "--engine",
            "qwen35",
            "--prefix-cache-gb",
            "0",
            "--api-max-body-mb",
            "2",
        ])
        .expect("parse run argv");
        let Command::Run(args) = cli.cmd else {
            panic!("expected run subcommand");
        };
        let worker = WorkerArgs::single_node(
            args.model,
            args.device,
            args.engine,
            args.api,
            args.prefix_cache_gb,
            args.api_max_body_mb,
            Vec::new(),
            args.ep_placement,
            None,
        );
        assert_eq!(worker.prefix_cache_gb, Some(0.0));
        assert_eq!(worker.api_max_body_mb, 2.0);
        assert_eq!(worker.rank, 0);
        assert_eq!(worker.total, 1);
    }

    #[test]
    fn decision_dump_is_kept_only_with_a_decision_model() {
        let p = std::path::Path::new("/tmp/dump.jsonl");
        assert_eq!(decision_dump_target(Some(p), true).as_deref(), Some(p));
        assert_eq!(decision_dump_target(Some(p), false), None);
        assert_eq!(decision_dump_target(None, true), None);
    }

    #[test]
    fn run_forwards_decision_dump() {
        let cli = Cli::try_parse_from([
            "cascadia",
            "run",
            "some-model-dir",
            "--engine",
            "qwen35",
            "--decision-dump",
            "/tmp/d.jsonl",
        ])
        .expect("parse run argv");
        let Command::Run(args) = cli.cmd else {
            panic!("expected run subcommand")
        };
        assert_eq!(
            args.decision_dump.as_deref(),
            Some(std::path::Path::new("/tmp/d.jsonl"))
        );
        let worker = WorkerArgs::single_node(
            args.model,
            args.device,
            args.engine,
            args.api,
            args.prefix_cache_gb,
            args.api_max_body_mb,
            Vec::new(),
            args.ep_placement,
            args.decision_dump,
        );
        assert_eq!(
            worker.decision_dump.as_deref(),
            Some(std::path::Path::new("/tmp/d.jsonl"))
        );
        assert_eq!(worker.decision_dump_max_bytes, None);
        let cli = Cli::try_parse_from([
            "cascadia",
            "run",
            "some-model-dir",
            "--decision-dump",
            "/tmp/d.jsonl",
            "--decision-dump-max-bytes",
            "1000000",
        ])
        .expect("parse run argv");
        let Command::Run(args) = cli.cmd else {
            panic!("expected run subcommand")
        };
        assert_eq!(args.decision_dump_max_bytes, Some(1_000_000));
    }

    #[test]
    fn max_decision_requests_parses_defaults_and_forwards() {
        let parse = |extra: &[&str]| {
            let mut argv = vec!["cascadia", "run", "some-model-dir"];
            argv.extend_from_slice(extra);
            Cli::try_parse_from(argv)
        };
        let Command::Run(args) = parse(&[]).expect("parse run argv").cmd else {
            panic!("expected run subcommand")
        };
        assert_eq!(
            args.max_decision_requests,
            cascadia_api::DEFAULT_MAX_CONCURRENT_DECISIONS
        );
        let Command::Run(args) = parse(&["--max-decision-requests", "4"])
            .expect("parse run argv")
            .cmd
        else {
            panic!("expected run subcommand")
        };
        assert_eq!(args.max_decision_requests, 4);
        let mut worker = WorkerArgs::single_node(
            args.model,
            args.device,
            args.engine,
            args.api,
            args.prefix_cache_gb,
            args.api_max_body_mb,
            Vec::new(),
            args.ep_placement,
            args.decision_dump,
        );
        assert_eq!(
            worker.max_decision_requests,
            cascadia_api::DEFAULT_MAX_CONCURRENT_DECISIONS
        );
        worker.max_decision_requests = args.max_decision_requests;
        assert_eq!(worker.max_decision_requests, 4);
        for bad in ["0", "many"] {
            let err = parse(&["--max-decision-requests", bad])
                .unwrap_err()
                .to_string();
            assert!(err.contains("--max-decision-requests"), "{bad}: {err}");
        }
        let err = parse(&["--max-decision-requests", "0"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("at least 1"), "{err}");
        let cli = Cli::try_parse_from([
            "cascadia",
            "worker",
            "--rank",
            "0",
            "--total",
            "1",
            "--model",
            "m",
            "--max-decision-requests",
            "2",
        ])
        .expect("parse worker argv");
        let Command::Worker(args) = cli.cmd else {
            panic!("expected worker subcommand");
        };
        assert_eq!(args.max_decision_requests, 2);
        // The cap keeps decisions plus chat's pool within the engine's pending queue.
        let cap = cascadia_engine_openvino::dist_spec::MAX_PENDING_TASKS
            - cascadia_api::DEFAULT_MAX_CONCURRENT;
        assert_eq!(MAX_DECISION_REQUESTS, cap);
        assert_eq!(
            parse_max_decision_requests(&cap.to_string()),
            Ok(cap),
            "a value at the cap is accepted"
        );
        let Command::Run(args) = parse(&["--max-decision-requests", &cap.to_string()])
            .expect("parse run argv at the cap")
            .cmd
        else {
            panic!("expected run subcommand")
        };
        assert_eq!(args.max_decision_requests, cap);
        // The help text spells the cap out; it must follow the constants.
        let help = <Cli as clap::CommandFactory>::command()
            .find_subcommand_mut("worker")
            .unwrap()
            .render_long_help()
            .to_string();
        assert!(help.contains(&format!("1 to {cap}")), "{help}");
        assert!(
            help.contains(&format!(
                "{}-task pending queue",
                cascadia_engine_openvino::dist_spec::MAX_PENDING_TASKS
            )),
            "{help}"
        );
        for over in [(cap + 1).to_string(), usize::MAX.to_string()] {
            let err = parse_max_decision_requests(&over).unwrap_err();
            assert!(err.contains(&format!("at most {cap}")), "{over}: {err}");
            let err = parse(&["--max-decision-requests", &over])
                .unwrap_err()
                .to_string();
            assert!(err.contains("--max-decision-requests"), "{over}: {err}");
            assert!(err.contains(&format!("at most {cap}")), "{over}: {err}");
        }
        assert!(Cli::try_parse_from([
            "cascadia",
            "worker",
            "--rank",
            "0",
            "--total",
            "1",
            "--model",
            "m",
            "--max-decision-requests",
            "0",
        ])
        .is_err());
    }

    #[test]
    fn run_forwards_expert_placement_and_worker_order() {
        let cli = Cli::try_parse_from([
            "cascadia",
            "run",
            "model",
            "--engine",
            "sparse-moe",
            "--ep-workers",
            "127.0.0.1:9201,127.0.0.1:9202",
            "--ep-placement",
            "placement.json",
        ])
        .unwrap();
        let Command::Run(args) = cli.cmd else {
            panic!("expected run");
        };
        let worker = WorkerArgs::single_node(
            args.model,
            args.device,
            args.engine,
            args.api,
            args.prefix_cache_gb,
            args.api_max_body_mb,
            args.ep_workers,
            args.ep_placement,
            None,
        );
        assert_eq!(worker.ep_placement, Some(PathBuf::from("placement.json")));
        assert_eq!(worker.ep_workers, ["127.0.0.1:9201", "127.0.0.1:9202"]);
    }

    /// The engine renamed from `qwen36-moe` to `qwen35`; the old spelling is
    /// kept as a clap alias, so both must land on the same variant.
    #[test]
    fn qwen35_and_its_qwen36_moe_alias_parse_to_one_engine() {
        for spelling in ["qwen35", "qwen36-moe"] {
            let cli = Cli::try_parse_from(["cascadia", "run", "m", "--engine", spelling])
                .unwrap_or_else(|e| panic!("parse --engine {spelling}: {e}"));
            let Command::Run(args) = cli.cmd else {
                panic!("expected run subcommand");
            };
            assert_eq!(args.engine, EngineKind::Qwen36Moe, "--engine {spelling}");
        }
    }

    /// --listen/--next/--api address forms (#17). `unix:/tmp/x.sock` is the
    /// case a plain last-colon split used to break.
    #[test]
    fn parse_addr_accepts_tcp_and_unix_forms() {
        let cases = [
            ("unix:/tmp/x.sock", "unix:/tmp/x.sock", 0),
            ("/abs/x.sock", "/abs/x.sock", 0),
            ("stage.sock", "stage.sock", 0),
            (":9100", "0.0.0.0", 9100),
            ("host:9100", "host", 9100),
        ];
        for (input, host, port) in cases {
            let got = parse_addr(input, "0.0.0.0").unwrap_or_else(|e| panic!("{input}: {e}"));
            assert_eq!(got, (host.to_string(), port), "{input}");
        }
    }

    #[test]
    fn parse_addr_rejects_bad_forms() {
        for input in ["unix:", "justahost", "host:notaport"] {
            assert!(parse_addr(input, "0.0.0.0").is_err(), "{input}");
        }
    }

    /// A worker's HTTP API must stay TCP; this runs before engine work.
    #[test]
    fn worker_rejects_unix_api_addr() {
        for api in ["unix:/x.sock", "/x.sock", "x.sock"] {
            let err = check_api_addr_is_tcp(Some(api)).unwrap_err().to_string();
            assert!(err.contains("--api must be a TCP address"), "{api}: {err}");
        }
        assert!(check_api_addr_is_tcp(Some("0.0.0.0:8000")).is_ok());
        assert!(check_api_addr_is_tcp(None).is_ok());
    }

    /// --ep-workers may mix an in-host unix worker with a TCP one.
    #[test]
    fn ep_workers_parse_mixed_unix_and_tcp() {
        let cli = Cli::try_parse_from([
            "cascadia",
            "worker",
            "--rank",
            "0",
            "--total",
            "1",
            "--model",
            "m",
            "--ep-workers",
            "unix:/a.sock,10.0.0.2:9100",
        ])
        .expect("parse worker argv");
        let Command::Worker(args) = cli.cmd else {
            panic!("expected worker subcommand");
        };
        let workers = args
            .ep_workers
            .iter()
            .map(|w| parse_addr(w, "127.0.0.1"))
            .collect::<Result<Vec<_>>>()
            .expect("parse --ep-workers");
        assert_eq!(
            workers,
            vec![
                ("unix:/a.sock".to_string(), 0),
                ("10.0.0.2".to_string(), 9100)
            ]
        );
    }

    /// The node's own server loop drops a request's handler when the client
    /// closes its socket mid-request, even while the handler is just
    /// waiting: the API relies on that to interrupt a running one-shot step
    /// on a non-streaming disconnect.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn serve_with_nodelay_drops_the_handler_on_a_client_close() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use tokio::io::AsyncWriteExt;

        struct SetOnDrop(Arc<AtomicBool>);
        impl Drop for SetOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let entered = Arc::new(AtomicBool::new(false));
        let app = {
            let (dropped, entered) = (dropped.clone(), entered.clone());
            axum::Router::new().route(
                "/hang",
                axum::routing::post(move || {
                    let guard = SetOnDrop(dropped.clone());
                    let entered = entered.clone();
                    async move {
                        let _guard = guard;
                        entered.store(true, Ordering::SeqCst);
                        std::future::pending::<()>().await;
                    }
                }),
            )
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        // Never sent: this test is about a client disconnect, not a shutdown.
        let (_no_shutdown, stop) = tokio::sync::watch::channel(false);
        tokio::spawn(serve_with_nodelay(listener, app, stop));

        let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
        sock.write_all(b"POST /hang HTTP/1.1\r\nhost: localhost\r\ncontent-length: 2\r\n\r\n{}")
            .await
            .unwrap();
        for _ in 0..500 {
            if entered.load(Ordering::SeqCst) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        assert!(entered.load(Ordering::SeqCst), "the handler never ran");
        assert!(!dropped.load(Ordering::SeqCst));
        let closed = std::time::Instant::now();
        drop(sock);
        while !dropped.load(Ordering::SeqCst)
            && closed.elapsed() < std::time::Duration::from_secs(5)
        {
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        let took = closed.elapsed();
        assert!(
            dropped.load(Ordering::SeqCst),
            "the handler was never dropped"
        );
        assert!(
            took < std::time::Duration::from_millis(100),
            "the handler was dropped {took:?} after the close"
        );
    }
}

#[cfg(test)]
mod sycl_llama_flag_tests {
    use super::*;

    /// A GGUF v3 header holding only `tokenizer.chat_template`.
    fn gguf_with_template(dir: &std::path::Path, template: &str) -> std::path::PathBuf {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        let key = "tokenizer.chat_template";
        b.extend((key.len() as u64).to_le_bytes());
        b.extend(key.as_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend((template.len() as u64).to_le_bytes());
        b.extend(template.as_bytes());
        let path = dir.join("m.gguf");
        std::fs::write(&path, b).unwrap();
        path
    }

    /// The sycl-llama wiring: `--llama-args` (as the child gets them) and
    /// `LLAMA_ARG_THINK` decide where reasoning goes, and a template the
    /// child renders instead of the GGUF's clears the engine template.
    #[test]
    fn sycl_thinking_reads_the_args_the_env_and_a_template_override() {
        use cascadia_engine_llamacpp::ReasoningPlacement::{Inline, Separated};
        let dir = tempfile::tempdir().unwrap();
        let model = gguf_with_template(dir.path(), "{{ messages }}</think>");
        let argv = |a: &[&str]| -> Vec<String> {
            let a = worker_args(
                &[
                    &[
                        "cascadia",
                        "worker",
                        "--rank",
                        "0",
                        "--total",
                        "1",
                        "--model",
                        "m.gguf",
                        "--engine",
                        "sycl-llama",
                    ][..],
                    a,
                ]
                .concat(),
            );
            llama_extra_args(&a)
        };
        let env_of = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| v.to_string())
            }
        };
        let t = sycl_thinking(&model, &argv(&[]), &env_of(&[]));
        assert_eq!(t.placement, Separated);
        assert_eq!(t.engine_template.as_deref(), Some("{{ messages }}</think>"));
        assert!(t.template_override.is_none());
        let t = sycl_thinking(&model, &argv(&[]), &env_of(&[("LLAMA_ARG_THINK", "none")]));
        assert_eq!(t.placement, Inline, "{}", t.placement_source);
        let t = sycl_thinking(
            &model,
            &argv(&["--llama-args", "--reasoning_format deepseek"]),
            &env_of(&[("LLAMA_ARG_THINK", "none")]),
        );
        assert_eq!(t.placement, Separated, "{}", t.placement_source);
        for (args, env) in [
            (
                argv(&["--llama-args", "--chat-template chatml"]),
                env_of(&[]),
            ),
            (
                argv(&["--llama-args", "--chat_template_file=t.jinja"]),
                env_of(&[]),
            ),
            (
                argv(&[]),
                env_of(&[("LLAMA_ARG_CHAT_TEMPLATE_FILE", "t.jinja")]),
            ),
        ] {
            let t = sycl_thinking(&model, &args, &env);
            assert_eq!(t.engine_template, None, "{args:?}");
            assert!(t.template_override.is_some(), "{args:?}");
        }
    }

    fn run_args(argv: &[&str]) -> RunArgs {
        let cli = Cli::try_parse_from(argv).expect("parse run argv");
        match cli.cmd {
            Command::Run(args) => args,
            _ => panic!("expected run subcommand"),
        }
    }

    fn worker_args(argv: &[&str]) -> WorkerArgs {
        let cli = Cli::try_parse_from(argv).expect("parse worker argv");
        match cli.cmd {
            Command::Worker(args) => args,
            _ => panic!("expected worker subcommand"),
        }
    }

    /// `--gpu-keepalive-ms` is off (0) unless given, parses as a period in ms, and the qwen35
    /// builder accepts it on a pipeline rank (the builder decides at load whether to start it).
    #[test]
    fn worker_gpu_keepalive_ms_defaults_off_and_parses() {
        let base = [
            "cascadia", "worker", "--rank", "1", "--total", "3", "--model", "m", "--engine",
            "qwen35",
        ];
        let a = worker_args(&base);
        assert_eq!(a.gpu_keepalive_ms, 0);
        let mut argv = base.to_vec();
        argv.extend(["--gpu-keepalive-ms", "2"]);
        let a = worker_args(&argv);
        assert_eq!(a.gpu_keepalive_ms, 2);
        assert!(build_builder(&a, 0, true).is_ok());
        let bad = Cli::try_parse_from(base.iter().copied().chain(["--gpu-keepalive-ms", "fast"]));
        assert!(bad.is_err(), "the period is an integer number of ms");
    }

    #[test]
    fn run_llama_args_split_on_spaces_and_following_flags_parse() {
        let a = run_args(&[
            "cascadia",
            "run",
            "m.gguf",
            "--engine",
            "sycl-llama",
            "--llama-args",
            "-ctk q8_0 -fa on",
            "--elastic",
        ]);
        assert_eq!(a.llama_args, ["-ctk", "q8_0", "-fa", "on"]);
        assert!(a.elastic);
    }

    #[test]
    fn worker_llama_args_split_on_spaces() {
        let a = worker_args(&[
            "cascadia",
            "worker",
            "--rank",
            "0",
            "--total",
            "1",
            "--model",
            "m.gguf",
            "--engine",
            "sycl-llama",
            "--llama-args",
            "-ctk q8_0 -fa on",
            "--elastic",
        ]);
        assert_eq!(a.llama_args, ["-ctk", "q8_0", "-fa", "on"]);
        assert!(a.elastic);
    }

    #[test]
    fn llama_args_equals_form_and_repeated() {
        let a = run_args(&[
            "cascadia",
            "run",
            "m.gguf",
            "--engine",
            "sycl-llama",
            "--llama-args=-fa on",
            "--llama-args",
            "-ctk q8_0",
        ]);
        assert_eq!(a.llama_args, ["-fa", "on", "-ctk", "q8_0"]);
    }

    #[test]
    fn llama_load_flags_parse_on_run_and_worker() {
        let r = run_args(&[
            "cascadia",
            "run",
            "m.gguf",
            "--engine",
            "sycl-llama",
            "--llama-load-timeout",
            "300",
            "--llama-load-retries",
            "3",
        ]);
        assert_eq!(r.llama_load_timeout, Some(300));
        assert_eq!(r.llama_load_retries, 3);
        let w = worker_args(&[
            "cascadia",
            "worker",
            "--rank",
            "0",
            "--total",
            "1",
            "--model",
            "m.gguf",
            "--engine",
            "sycl-llama",
        ]);
        assert_eq!(w.llama_load_timeout, None);
        assert_eq!(w.llama_load_retries, 1);
    }

    #[test]
    fn elastic_vram_parses_on_run_and_worker() {
        let r = run_args(&[
            "cascadia",
            "run",
            "m.gguf",
            "--engine",
            "sycl-llama",
            "--elastic",
            "--elastic-vram",
            "7.5",
        ]);
        assert_eq!(r.elastic_vram, ElasticVram::MiB(7680));
        assert!(
            run_args(&["cascadia", "run", "m.gguf", "--engine", "sycl-llama",]).elastic_vram
                == ElasticVram::Auto
        );
        let w = worker_args(&[
            "cascadia",
            "worker",
            "--rank",
            "0",
            "--total",
            "1",
            "--model",
            "m.gguf",
            "--engine",
            "sycl-llama",
            "--elastic-vram",
            "0",
        ]);
        assert_eq!(w.elastic_vram, ElasticVram::MiB(0));
        // garbage rejected at parse time
        let bad = Cli::try_parse_from([
            "cascadia",
            "run",
            "m.gguf",
            "--engine",
            "sycl-llama",
            "--elastic-vram",
            "lots",
        ]);
        assert!(bad.is_err());
    }

    #[test]
    fn elastic_share_parses_and_rejects_zero() {
        let r = run_args(&[
            "cascadia",
            "run",
            "m.gguf",
            "--engine",
            "sycl-llama",
            "--elastic",
            "--elastic-share",
            "3",
        ]);
        assert_eq!(r.elastic_share, Some(3));
        let w = worker_args(&[
            "cascadia",
            "worker",
            "--rank",
            "0",
            "--total",
            "1",
            "--model",
            "m.gguf",
            "--engine",
            "sycl-llama",
            "--elastic-share",
            "4294967295",
        ]);
        assert_eq!(w.elastic_share, Some(u32::MAX));
        // unset is None so an ambient GGML_STREAM_VRAM_SHARE survives
        assert_eq!(run_args(&["cascadia", "run", "m.gguf"]).elastic_share, None);
        // 0, negative, and non-numeric rejected at parse time
        for bad_n in ["0", "-1", "lots"] {
            assert!(
                Cli::try_parse_from([
                    "cascadia",
                    "run",
                    "m.gguf",
                    "--engine",
                    "sycl-llama",
                    "--elastic-share",
                    bad_n,
                ])
                .is_err(),
                "{bad_n} must not parse"
            );
        }
    }
}

#[cfg(test)]
mod generation_defaults_tests {
    use super::*;
    use cascadia_api::{GenerationDefaults, ModelGenerationInfo};

    fn worker(engine: EngineKind, device: &str) -> WorkerArgs {
        WorkerArgs::single_node(
            "model".into(),
            device.into(),
            engine,
            ":8000".into(),
            None,
            1.0,
            Vec::new(),
            None,
            None,
        )
    }

    fn parse(argv: &[&str]) -> Command {
        Cli::try_parse_from(argv)
            .unwrap_or_else(|e| panic!("parse {argv:?}: {e}"))
            .cmd
    }

    /// The documented restore recipe.
    const RESTORE: [&str; 6] = [
        "--default-max-tokens",
        "256",
        "--default-temperature",
        "0",
        "--default-top-p",
        "1",
    ];

    #[test]
    fn worker_parses_both_flags() {
        let mut argv = vec![
            "cascadia", "worker", "--rank", "0", "--total", "1", "--model", "m",
        ];
        argv.extend(RESTORE);
        let Command::Worker(w) = parse(&argv) else {
            panic!("expected worker");
        };
        assert_eq!(w.default_max_tokens, Some(256));
        assert_eq!(w.default_temperature, Some(0.0));
        assert_eq!(w.default_top_p, Some(1.0));
    }

    #[test]
    fn flags_are_unset_by_default() {
        let Command::Worker(w) = parse(&[
            "cascadia", "worker", "--rank", "0", "--total", "1", "--model", "m",
        ]) else {
            panic!("expected worker");
        };
        assert_eq!(w.default_max_tokens, None);
        assert_eq!(w.default_temperature, None);
        assert_eq!(w.default_top_p, None);
    }

    #[test]
    fn run_carries_both_flags_to_its_worker() {
        let mut argv = vec!["cascadia", "run", "m"];
        argv.extend(RESTORE);
        let Command::Run(r) = parse(&argv) else {
            panic!("expected run");
        };
        assert_eq!(r.default_max_tokens, Some(256));
        assert_eq!(r.default_temperature, Some(0.0));
        assert_eq!(r.default_top_p, Some(1.0));
        let w = worker_from_run(r);
        assert_eq!(w.default_max_tokens, Some(256));
        assert_eq!(w.default_temperature, Some(0.0));
        assert_eq!(w.default_top_p, Some(1.0));
    }

    #[test]
    fn run_placement_forwards_both_flags_to_the_api_head_only() {
        let mut argv = vec![
            "cascadia",
            "run-placement",
            "--shard",
            "/s",
            "--placement",
            "/p.json",
        ];
        argv.extend(RESTORE);
        let Command::RunPlacement(a) = parse(&argv) else {
            panic!("expected run-placement");
        };
        let flags = a.generation_default_flags();
        assert_eq!(
            flags,
            GenerationDefaultFlags {
                max_tokens: Some(256),
                temperature: Some(0.0),
                top_p: Some(1.0),
            }
        );
        let placement = crate::placement::Placement {
            assignment: vec!["GPU".into(), "NPU".into()],
            total_lat_ms: 0.0,
            per_device_mem: Default::default(),
        };
        let plans = run_placement::plan_workers(
            &placement,
            "/s",
            "127.0.0.1:8000",
            "127.0.0.1",
            9100,
            None,
            flags,
        )
        .unwrap();
        // The head's argv parses back into the same worker flags.
        let mut head = vec!["cascadia"];
        head.extend(plans[0].iter().map(String::as_str));
        let Command::Worker(w) = parse(&head) else {
            panic!("expected worker");
        };
        assert_eq!(w.default_max_tokens, Some(256));
        assert_eq!(w.default_temperature, Some(0.0));
        assert_eq!(w.default_top_p, Some(1.0));
        // Non-head stages serve no API: no request defaults to carry.
        assert!(!plans[1].join(" ").contains("--default-"));
    }

    #[test]
    fn run_placement_without_flags_adds_nothing() {
        assert!(GenerationDefaultFlags::default().to_argv().is_empty());
    }

    #[test]
    fn flag_validation_rejects_out_of_range_values() {
        let ok = |t: Option<f32>, n: Option<u32>| {
            validate_generation_default_flags(GenerationDefaultFlags {
                max_tokens: n,
                temperature: t,
                top_p: None,
            })
            .is_ok()
        };
        assert!(ok(None, None));
        assert!(ok(Some(0.0), Some(1)));
        assert!(ok(Some(2.0), Some(256)));
        assert!(!ok(Some(-0.1), None));
        assert!(!ok(Some(2.01), None));
        assert!(!ok(Some(f32::NAN), None));
        assert!(!ok(Some(f32::INFINITY), None));
        assert!(!ok(None, Some(0)));
        let top_p_ok = |p: f32| {
            validate_generation_default_flags(GenerationDefaultFlags {
                top_p: Some(p),
                ..Default::default()
            })
        };
        assert!(top_p_ok(1.0).is_ok());
        assert!(top_p_ok(0.01).is_ok());
        for bad in [0.0, -0.5, 1.01, f32::NAN] {
            let e = top_p_ok(bad).unwrap_err().to_string();
            assert!(e.contains("--default-top-p"), "{bad}: {e}");
        }
    }

    #[tokio::test]
    async fn worker_rejects_bad_flags_before_loading_a_model() {
        // The model path does not exist: an error naming the flag proves the
        // check ran before anything tried to load it.
        let mut w = worker(EngineKind::Mock, "CPU");
        w.model = "/nonexistent/model".into();
        w.default_temperature = Some(3.0);
        let e = cmd_worker(w.clone()).await.unwrap_err().to_string();
        assert!(e.contains("--default-temperature"), "{e}");
        w.default_temperature = None;
        w.default_max_tokens = Some(0);
        let e = cmd_worker(w.clone()).await.unwrap_err().to_string();
        assert!(e.contains("--default-max-tokens"), "{e}");
        w.default_max_tokens = None;
        w.default_top_p = Some(0.0);
        let e = cmd_worker(w).await.unwrap_err().to_string();
        assert!(e.contains("--default-top-p"), "{e}");
    }

    fn resolve(
        args: &WorkerArgs,
        info: ModelGenerationInfo,
    ) -> (GenerationDefaults, GenerationDefaultSources) {
        resolve_generation_defaults(args, &info)
    }

    fn info_from_dir(files: &[(&str, &str)]) -> ModelGenerationInfo {
        let d = tempfile::tempdir().unwrap();
        for (rel, body) in files {
            let p = d.path().join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, body).unwrap();
        }
        cascadia_api::read_model_generation_info(d.path())
    }

    /// A model directory whose config.json states `window`.
    fn dir_with_window(window: u32) -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        let config = format!(r#"{{"max_position_embeddings": {window}}}"#);
        std::fs::write(d.path().join("config.json"), config).unwrap();
        d
    }

    #[test]
    fn nothing_known_falls_back_to_4096_and_1() {
        let (d, s) = resolve(&worker(EngineKind::OvGenai, "GPU"), info_from_dir(&[]));
        assert_eq!(
            d,
            GenerationDefaults {
                max_tokens: 4096,
                temperature: 1.0,
                temperature_unset: true,
                top_p: 1.0,
                // The 4096 fallback is not a known window.
                context_window: None,
            }
        );
        assert_eq!(s.max_tokens, DefaultSource::Fallback);
        assert_eq!(s.temperature, DefaultSource::Fallback);
        assert_eq!(s.top_p, DefaultSource::Fallback);
    }

    #[test]
    fn sampling_comes_from_generation_config() {
        let info = info_from_dir(&[(
            "generation_config.json",
            r#"{"temperature": 0.6, "top_p": 0.95}"#,
        )]);
        let (d, s) = resolve(&worker(EngineKind::OvGenai, "GPU"), info);
        assert_eq!(d.temperature, 0.6);
        assert_eq!(d.top_p, 0.95);
        assert_eq!(s.temperature, DefaultSource::GenerationConfig);
        assert_eq!(s.top_p, DefaultSource::GenerationConfig);
    }

    #[test]
    fn temperature_flag_beats_the_file() {
        let info = info_from_dir(&[(
            "generation_config.json",
            r#"{"temperature": 0.6, "top_p": 0.95}"#,
        )]);
        let mut w = worker(EngineKind::OvGenai, "GPU");
        w.default_temperature = Some(0.0);
        let (d, s) = resolve(&w, info);
        assert_eq!(d.temperature, 0.0);
        assert_eq!(s.temperature, DefaultSource::Flag("--default-temperature"));
        // Each flag is its own: top_p still comes from the file.
        assert_eq!(d.top_p, 0.95);
    }

    #[test]
    fn top_p_flag_beats_the_file() {
        let info = info_from_dir(&[(
            "generation_config.json",
            r#"{"temperature": 0.6, "top_p": 0.95}"#,
        )]);
        let mut w = worker(EngineKind::OvGenai, "GPU");
        w.default_top_p = Some(1.0);
        let (d, s) = resolve(&w, info);
        assert_eq!(d.top_p, 1.0);
        assert_eq!(s.top_p, DefaultSource::Flag("--default-top-p"));
        assert_eq!(d.temperature, 0.6);
        assert_eq!(s.top_p.label(), "--default-top-p");
        assert_eq!(
            DefaultSource::GenerationConfig.label(),
            "generation_config.json"
        );
    }

    /// ov-runtime, ov-dist-spec, gemma4 and qwen35 take the argmax and read
    /// no temperature or top_p, so the startup log must not name a
    /// generation_config.json (or flag) value as theirs.
    #[test]
    fn greedy_engines_log_greedy_decoding_not_a_sampling_source() {
        let info = info_from_dir(&[(
            "generation_config.json",
            r#"{"temperature": 0.6, "top_p": 0.95}"#,
        )]);
        for engine in [
            EngineKind::OvRuntime,
            EngineKind::OvDistSpec,
            EngineKind::Gemma4,
            EngineKind::Qwen36Moe,
        ] {
            let w = worker(engine, "GPU");
            let (_, s) = resolve(&w, info);
            assert_eq!(s.temperature, DefaultSource::GenerationConfig);
            for src in [s.temperature, s.top_p, DefaultSource::Fallback] {
                assert_eq!(
                    sampling_log_label(engine, src),
                    GREEDY_SAMPLING_LABEL,
                    "{engine:?}"
                );
            }
        }
        for engine in [
            EngineKind::OvGenai,
            EngineKind::SyclLlama,
            EngineKind::SparseMoe,
            EngineKind::Mock,
        ] {
            assert_eq!(
                sampling_log_label(engine, DefaultSource::GenerationConfig),
                "generation_config.json",
                "{engine:?}"
            );
        }
        // sycl-llama sends no value nobody set (see the engine).
        assert_eq!(
            sampling_log_label(EngineKind::SyclLlama, DefaultSource::Fallback),
            "unset: llama-server's own default"
        );
        assert_eq!(
            sampling_log_label(EngineKind::OvGenai, DefaultSource::Fallback),
            "fallback"
        );
    }

    #[test]
    fn sycl_llama_logs_an_unset_sampling_value_as_unset() {
        // Nothing is sent, so the 1.0 fallback is not what llama-server runs at.
        assert_eq!(
            sampling_log_value(EngineKind::SyclLlama, DefaultSource::Fallback, 1.0),
            "unset"
        );
        // A value that is sent prints as tracing printed the f32 before.
        assert_eq!(
            sampling_log_value(
                EngineKind::SyclLlama,
                DefaultSource::Flag("--default-temperature"),
                0.3
            ),
            "0.30000001192092896"
        );
        assert_eq!(
            sampling_log_value(EngineKind::OvGenai, DefaultSource::Fallback, 1.0),
            "1.0"
        );
        assert_eq!(
            sampling_log_value(EngineKind::Mock, DefaultSource::GenerationConfig, 0.7),
            format!("{:?}", 0.7f32 as f64)
        );
    }

    #[test]
    fn context_window_is_known_only_from_a_real_source() {
        let config = ModelGenerationInfo {
            context_window: Some(32768),
            ..Default::default()
        };
        let gpu = worker(EngineKind::OvGenai, "GPU");
        assert_eq!(resolve(&gpu, config).0.context_window, Some(32768));
        assert_eq!(
            resolve(&gpu, ModelGenerationInfo::default())
                .0
                .context_window,
            None
        );
        // --default-max-tokens sets the unset-limit default, not the window.
        let mut flagged = gpu.clone();
        flagged.default_max_tokens = Some(256);
        let (d, _) = resolve(&flagged, config);
        assert_eq!((d.max_tokens, d.context_window), (256, Some(32768)));
        let (d, _) = resolve(&flagged, ModelGenerationInfo::default());
        assert_eq!((d.max_tokens, d.context_window), (256, None));
        // An engine window beats config.json here too.
        let mut sycl = worker(EngineKind::SyclLlama, "GPU");
        sycl.llama_ctx = 8192;
        assert_eq!(resolve(&sycl, config).0.context_window, Some(8192));
    }

    #[test]
    fn staged_sparse_moe_window_is_the_engine_budget() {
        let dir = tempfile::tempdir().unwrap();
        let manifest = |m: &str| std::fs::write(dir.path().join("manifest.json"), m).unwrap();
        let mut w = worker(EngineKind::SparseMoe, "CPU");
        w.model = dir.path().to_str().unwrap().into();
        let budget = DefaultSource::EngineWindow(SPARSE_MOE_WINDOW_SOURCE);
        let resolved = |w: &WorkerArgs| {
            // The exports carry no config.json; one beside them does not win.
            let (d, s) = resolve(
                w,
                ModelGenerationInfo {
                    context_window: Some(131_072),
                    ..Default::default()
                },
            );
            (d.max_tokens, d.context_window, s.max_tokens)
        };
        for arch in ["inkling", "glm5", "deepseek_v4"] {
            manifest(&format!(r#"{{"arch": "{arch}"}}"#));
            w.max_seq = Some(8192);
            assert_eq!(resolved(&w), (8192, Some(8192), budget), "{arch}");
            w.max_seq = None;
            assert_eq!(resolved(&w), (4096, Some(4096), budget), "{arch}");
        }
        // Kimi K2.6 and MiniMax-M2 do not read --max-seq.
        w.max_seq = Some(8192);
        for arch in ["kimi_k2.6", "minimax_m2"] {
            manifest(&format!(r#"{{"arch": "{arch}"}}"#));
            let want = (131_072, Some(131_072), DefaultSource::ConfigJson);
            assert_eq!(resolved(&w), want, "{arch}");
        }
        manifest(
            r#"{"arch": "qwen4_moe", "num_layers": 1, "hidden_size": 8, "vocab_size": 16,
                "eos_token_ids": [0], "max_position_embeddings": 1048576, "hc_count": 2,
                "hc_lowrank": 2, "rms_norm_eps": 1e-6, "full_attention_interval": 4,
                "layer_types": ["linear_attention"], "linear_num_key_heads": 1,
                "linear_key_head_dim": 4, "linear_num_value_heads": 1,
                "linear_value_head_dim": 4, "linear_conv_kernel_dim": 4,
                "num_attention_heads": 1, "num_key_value_heads": 1, "head_dim": 4,
                "partial_rotary_factor": 0.5, "rope_theta": 10000.0, "indexer_n_heads": 1,
                "indexer_kv_heads": 1, "indexer_head_dim": 4, "indexer_budget": 4,
                "indexer_compress_ratio": 1, "num_experts": 2, "num_experts_per_tok": 1,
                "moe_intermediate_size": 4, "shared_expert_intermediate_size": 4}"#,
        );
        w.total = 2;
        w.max_seq = Some(262_144);
        assert_eq!(resolved(&w), (262_144, Some(262_144), budget));
        w.max_seq = None;
        assert_eq!(resolved(&w), (32_768, Some(32_768), budget));
        // One rank sizes its budget from the free RAM at load: not known here.
        w.total = 1;
        let (d, s) = resolve(&w, ModelGenerationInfo::default());
        assert_eq!((d.max_tokens, d.context_window), (4096, None));
        assert_eq!(s.max_tokens, DefaultSource::Fallback);
    }

    #[test]
    fn window_comes_from_config_json() {
        let info = info_from_dir(&[("config.json", r#"{"max_position_embeddings": 32768}"#)]);
        let (d, s) = resolve(&worker(EngineKind::OvGenai, "GPU"), info);
        assert_eq!(d.max_tokens, 32768);
        assert_eq!(s.max_tokens, DefaultSource::ConfigJson);
    }

    /// `cascadia shard` bakes plain RoPE, so the engines that run its trees
    /// refuse prompts past the unscaled window; the API must use the same one.
    #[test]
    fn shard_engines_use_the_window_their_prompt_check_reads() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings": 32768, "rope_scaling":
                {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768}}"#,
        )
        .unwrap();
        let info = cascadia_api::read_model_generation_info(dir.path());
        let resolved = |engine| {
            let mut w = worker(engine, "GPU");
            w.model = dir.path().to_str().unwrap().into();
            let (d, s) = resolve(&w, info);
            assert_eq!(s.max_tokens, DefaultSource::ConfigJson, "{engine:?}");
            assert_eq!(Some(d.max_tokens), d.context_window, "{engine:?}");
            d.max_tokens
        };
        for engine in [
            EngineKind::OvRuntime,
            EngineKind::OvDistSpec,
            EngineKind::Gemma4,
            EngineKind::Qwen36Moe,
        ] {
            assert_eq!(resolved(engine), 32_768, "{engine:?}");
        }
        assert_eq!(resolved(EngineKind::OvGenai), 131_072);
        // tokenizer/ comes first, where the stages load their config. qwen35
        // reads the model root.
        std::fs::create_dir(dir.path().join("tokenizer")).unwrap();
        std::fs::write(
            dir.path().join("tokenizer/config.json"),
            r#"{"max_position_embeddings": 8192}"#,
        )
        .unwrap();
        assert_eq!(resolved(EngineKind::OvRuntime), 8192);
        assert_eq!(resolved(EngineKind::Qwen36Moe), 32_768);
    }

    #[test]
    fn ov_genai_builder_gets_the_served_window() {
        let dir = tempfile::tempdir().unwrap();
        let mut w = worker(EngineKind::OvGenai, "CPU");
        w.model = dir.path().to_str().unwrap().into();
        assert_eq!(ov_genai_builder(&w, true).unwrap().context_window, None);
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"max_position_embeddings": 4096}"#,
        )
        .unwrap();
        assert_eq!(
            ov_genai_builder(&w, true).unwrap().context_window,
            Some(4096)
        );
    }

    #[test]
    fn sparse_moe_config_gets_the_served_window() {
        let dir = dir_with_window(4096);
        let mut w = worker(EngineKind::SparseMoe, "CPU");
        w.model = dir.path().to_str().unwrap().into();
        assert_eq!(sparse_moe_base_config(&w).context_window, Some(4096));
        w.model = "/nonexistent/model".into();
        assert_eq!(sparse_moe_base_config(&w).context_window, None);
    }

    #[test]
    fn max_tokens_flag_beats_every_window() {
        let info = ModelGenerationInfo {
            context_window: Some(32768),
            static_context: Some(1024),
            ..Default::default()
        };
        for engine in [
            EngineKind::OvGenai,
            EngineKind::OvRuntime,
            EngineKind::SyclLlama,
        ] {
            let mut w = worker(engine, "NPU");
            w.npu_max_prompt_len = Some(2048);
            w.default_max_tokens = Some(256);
            let (d, s) = resolve(&w, info);
            assert_eq!(d.max_tokens, 256, "{engine:?}");
            assert_eq!(
                s.max_tokens,
                DefaultSource::Flag("--default-max-tokens"),
                "{engine:?}"
            );
        }
    }

    #[test]
    fn sycl_llama_uses_llama_ctx_over_config() {
        let info = ModelGenerationInfo {
            context_window: Some(32768),
            ..Default::default()
        };
        let mut w = worker(EngineKind::SyclLlama, "GPU");
        w.llama_ctx = 8192;
        let (d, s) = resolve(&w, info);
        assert_eq!(d.max_tokens, 8192);
        assert_eq!(s.max_tokens, DefaultSource::EngineWindow("--llama-ctx"));
    }

    #[test]
    fn sycl_llama_ctx_zero_is_not_a_window() {
        // llama-server reads `-c 0` as "the model's own context": unknown here.
        let mut w = worker(EngineKind::SyclLlama, "GPU");
        w.llama_ctx = 0;
        let (d, s) = resolve(&w, ModelGenerationInfo::default());
        assert_eq!(d.max_tokens, 4096);
        assert_eq!(s.max_tokens, DefaultSource::Fallback);
    }

    #[test]
    fn sycl_llama_rejects_mtp_and_spec_type_together() {
        let mut w = worker(EngineKind::SyclLlama, "GPU");
        w.llama_mtp = true;
        w.llama_spec_type = Some("draft-dflash2".into());
        let err = build_builder(&w, 0, false).err().unwrap().to_string();
        assert!(
            err.contains("--llama-mtp") && err.contains("--llama-spec-type"),
            "{err}"
        );
    }

    #[test]
    fn sycl_llama_rejects_spec_type_with_raw_llama_args_spec_type() {
        for raw in [
            vec!["--spec-type".to_string(), "ngram-mod".to_string()],
            vec!["--spec-type=ngram-mod".to_string()],
        ] {
            let mut w = worker(EngineKind::SyclLlama, "GPU");
            w.llama_spec_type = Some("draft-dflash2".into());
            w.llama_args = raw;
            let err = build_builder(&w, 0, false).err().unwrap().to_string();
            assert!(err.contains("--llama-spec-type"), "{err}");
        }
    }

    #[test]
    fn ov_genai_npu_window_is_prompt_plus_response_len() {
        let info = ModelGenerationInfo {
            context_window: Some(32768),
            ..Default::default()
        };
        let mut w = worker(EngineKind::OvGenai, "NPU");
        w.npu_max_prompt_len = Some(2048);
        w.npu_min_response_len = Some(512);
        let (d, s) = resolve(&w, info);
        assert_eq!(d.max_tokens, 2560);
        assert_eq!(s.max_tokens, DefaultSource::EngineWindow(NPU_WINDOW_SOURCE));
        // One flag set: the other takes ov-genai's NPU default (1024 / 128).
        w.npu_min_response_len = None;
        assert_eq!(resolve(&w, info).0.max_tokens, 2048 + 128);
        w.npu_max_prompt_len = None;
        w.npu_min_response_len = Some(512);
        assert_eq!(resolve(&w, info).0.max_tokens, 1024 + 512);
    }

    #[test]
    fn ov_genai_npu_flags_apply_only_on_npu_with_ov_genai() {
        let info = ModelGenerationInfo {
            context_window: Some(32768),
            ..Default::default()
        };
        // Neither flag set on NPU: the pipeline still compiles ov-genai's
        // default static shape, 1024 + 128, so that is the window.
        let (d, s) = resolve(&worker(EngineKind::OvGenai, "NPU"), info);
        assert_eq!(d.max_tokens, 1024 + 128);
        assert_eq!(s.max_tokens, DefaultSource::EngineWindow(NPU_WINDOW_SOURCE));
        // Flags on a GPU run, or on another engine, are dropped by the engine.
        let dir = dir_with_window(32768);
        for (engine, device) in [(EngineKind::OvGenai, "GPU"), (EngineKind::OvRuntime, "NPU")] {
            let mut w = worker(engine, device);
            w.model = dir.path().to_str().unwrap().into();
            w.npu_max_prompt_len = Some(2048);
            assert_eq!(resolve(&w, info).0.max_tokens, 32768, "{engine:?} {device}");
        }
    }

    #[test]
    fn ov_genai_npu_window_follows_ov_config_last_write_wins() {
        let info = ModelGenerationInfo::default();
        let mut w = worker(EngineKind::OvGenai, "NPU");
        w.ov_config = vec!["MAX_PROMPT_LEN=4096".into()];
        assert_eq!(resolve(&w, info).0.max_tokens, 4096 + 128);
        // A later --ov-config beats the typed flag; the key is matched
        // without regard to case.
        w.npu_max_prompt_len = Some(2048);
        w.ov_config = vec!["max_prompt_len=3000".into(), "MIN_RESPONSE_LEN=256".into()];
        assert_eq!(resolve(&w, info).0.max_tokens, 3000 + 256);
        // The last of several entries wins.
        w.ov_config = vec!["MIN_RESPONSE_LEN=256".into(), "min_response_len=64".into()];
        assert_eq!(resolve(&w, info).0.max_tokens, 2048 + 64);
        // An unparsable value leaves the flag / default in place.
        w.ov_config = vec!["MAX_PROMPT_LEN=lots".into()];
        assert_eq!(resolve(&w, info).0.max_tokens, 2048 + 128);
        // On a GPU run the keys are not the window.
        let mut g = worker(EngineKind::OvGenai, "GPU");
        g.ov_config = vec!["MAX_PROMPT_LEN=4096".into()];
        assert_eq!(resolve(&g, info).0.max_tokens, 4096);
        assert_eq!(resolve(&g, info).1.max_tokens, DefaultSource::Fallback);
    }

    #[test]
    fn ov_runtime_packed_slots_use_the_per_slot_region() {
        // The engine's formula (packed.rs): past_len = static_context - 1,
        // prefix = min(packed_prefix, past_len - slots), region =
        // (past_len - prefix) / slots.
        let info = info_from_dir(&[
            ("config.json", r#"{"max_position_embeddings": 131072}"#),
            (
                "stage_0/stage_config.json",
                r#"{"stateful": false, "static_context": 1025, "packed_slots": 8,
                    "packed_seq": 8, "packed_context": 1032}"#,
            ),
        ]);
        let mut w = worker(EngineKind::OvRuntime, "NPU");
        w.packed_slots = 8;
        let (d, s) = resolve(&w, info);
        assert_eq!((d.max_tokens, d.context_window), (128, Some(128)));
        assert_eq!(
            s.max_tokens,
            DefaultSource::EngineWindow(PACKED_WINDOW_SOURCE)
        );
        // With a shared prefix the window is still one region: a slot that
        // does not reuse the prefix starts sliding its region there, so the
        // region is the only bound that holds for every request (one that
        // reuses k prefix tokens ends up to k tokens early, with `length`).
        w.packed_prefix = 512;
        let d = resolve(&w, info).0;
        assert_eq!(
            (d.max_tokens, d.context_window),
            ((1024 - 512) / 8, Some((1024 - 512) / 8))
        );
        // A prefix larger than the window is clamped as the engine clamps it.
        w.packed_prefix = 5000;
        let d = resolve(&w, info).0;
        assert_eq!(
            (d.max_tokens, d.context_window),
            ((1024 - (1024 - 8)) / 8, Some((1024 - (1024 - 8)) / 8))
        );
        // Without --packed-slots the whole static context is the window.
        w.packed_slots = 0;
        w.packed_prefix = 0;
        assert_eq!(resolve(&w, info).0.max_tokens, 1025);
    }

    #[test]
    fn a_zero_static_context_is_unknown() {
        let info = ModelGenerationInfo {
            context_window: Some(32768),
            static_context: Some(0),
            ..Default::default()
        };
        let dir = dir_with_window(32768);
        let mut w = worker(EngineKind::OvRuntime, "NPU");
        w.model = dir.path().to_str().unwrap().into();
        let (d, s) = resolve(&w, info);
        assert_eq!(
            (d.max_tokens, s.max_tokens),
            (32768, DefaultSource::ConfigJson)
        );
    }

    #[test]
    fn a_zero_npu_window_is_unknown() {
        // MAX_PROMPT_LEN=0 + MIN_RESPONSE_LEN=0 is no window: fall through to
        // config.json (or the fallback), and clamp nothing.
        let mut w = worker(EngineKind::OvGenai, "NPU");
        w.ov_config = vec!["MAX_PROMPT_LEN=0".into(), "MIN_RESPONSE_LEN=0".into()];
        let info = ModelGenerationInfo {
            context_window: Some(32768),
            ..Default::default()
        };
        let (d, s) = resolve(&w, info);
        assert_eq!((d.max_tokens, d.context_window), (32768, Some(32768)));
        assert_eq!(s.max_tokens, DefaultSource::ConfigJson);
        let (d, s) = resolve(&w, ModelGenerationInfo::default());
        assert_eq!((d.max_tokens, d.context_window), (4096, None));
        assert_eq!(s.max_tokens, DefaultSource::Fallback);
    }

    #[test]
    fn ov_runtime_uses_the_static_context_of_an_npu_export() {
        let info = info_from_dir(&[
            ("config.json", r#"{"max_position_embeddings": 131072}"#),
            (
                "stage_0/stage_config.json",
                r#"{"stateful": false, "static_context": 1024}"#,
            ),
        ]);
        let (d, s) = resolve(&worker(EngineKind::OvRuntime, "NPU"), info);
        assert_eq!(d.max_tokens, 1024);
        assert_eq!(
            s.max_tokens,
            DefaultSource::EngineWindow("stage_config.json static_context")
        );
        // Other engines do not read stage configs.
        assert_eq!(
            resolve(&worker(EngineKind::OvGenai, "GPU"), info)
                .0
                .max_tokens,
            131072
        );
    }

    #[test]
    fn spec_decode_warning_fires_only_when_sampling_turns_it_off() {
        let mut w = worker(EngineKind::SparseMoe, "CPU");
        assert!(
            spec_decode_sampling_warning(&w, 1.0).is_none(),
            "spec decode not enabled"
        );
        w.prompt_lookup = 3;
        let msg = spec_decode_sampling_warning(&w, 1.0).unwrap();
        assert!(
            msg.contains("sparse-moe") && msg.contains("--default-temperature 0"),
            "{msg}"
        );
        assert!(spec_decode_sampling_warning(&w, 0.0).is_none());
        // Multi-stage sparse-moe ignores --prompt-lookup: nothing to turn off.
        w.total = 2;
        assert!(spec_decode_sampling_warning(&w, 1.0).is_none());
        // Other engines: no speculative decoding, no warning.
        let mut r = worker(EngineKind::OvRuntime, "GPU");
        r.prompt_lookup = 3;
        assert!(spec_decode_sampling_warning(&r, 1.0).is_none());
    }

    #[test]
    fn ov_genai_spec_decode_warns_that_it_now_samples() {
        let mut g = worker(EngineKind::OvGenai, "GPU");
        assert!(spec_decode_sampling_warning(&g, 1.0).is_none());
        g.prompt_lookup = 3;
        let msg = spec_decode_sampling_warning(&g, 1.0).unwrap();
        assert!(
            msg.contains("--prompt-lookup") && msg.contains("--default-temperature 0"),
            "{msg}"
        );
        assert!(spec_decode_sampling_warning(&g, 0.0).is_none());
        g.prompt_lookup = 0;
        g.draft_model = Some("/draft".into());
        let msg = spec_decode_sampling_warning(&g, 0.7).unwrap();
        assert!(msg.contains("--draft-model"), "{msg}");
    }

    #[tokio::test]
    async fn run_placement_rejects_bad_flags_before_spawning() {
        // The placement file does not exist: an error naming the flag proves
        // the check ran before anything was read or spawned.
        let mut argv = vec![
            "cascadia",
            "run-placement",
            "--shard",
            "/s",
            "--placement",
            "/nonexistent/placement.json",
            "--default-temperature",
            "5",
        ];
        let Command::RunPlacement(a) = parse(&argv) else {
            panic!("expected run-placement");
        };
        let e = run_placement::cmd_run_placement(a)
            .await
            .unwrap_err()
            .to_string();
        assert!(e.contains("--default-temperature"), "{e}");
        for (flag, bad) in [("--default-max-tokens", "0"), ("--default-top-p", "2")] {
            argv.truncate(6);
            argv.extend([flag, bad]);
            let Command::RunPlacement(a) = parse(&argv) else {
                panic!("expected run-placement");
            };
            let e = run_placement::cmd_run_placement(a)
                .await
                .unwrap_err()
                .to_string();
            assert!(e.contains(flag), "{e}");
        }
    }

    #[test]
    fn out_of_range_file_sampling_values_are_ignored_and_flagged() {
        let w = worker(EngineKind::OvGenai, "GPU");
        let run = |t: f32, p: f32| {
            let info = ModelGenerationInfo {
                temperature: Some(t),
                top_p: Some(p),
                ..Default::default()
            };
            let (d, _) = resolve(&w, info);
            (d.temperature, d.top_p, file_sampling_warnings(&w, &info))
        };
        assert_eq!(run(0.7, 0.95), (0.7, 0.95, vec![]));
        assert_eq!(run(0.0, 1.0), (0.0, 1.0, vec![]));
        assert_eq!(run(2.0, 0.01), (2.0, 0.01, vec![]));
        // Out of range: treated as absent (the fallback 1.0), and warned.
        let (t, p, w1) = run(3.0, 0.9);
        assert_eq!((t, p), (1.0, 0.9));
        assert_eq!(w1.len(), 1);
        assert!(
            w1[0].contains("temperature") && w1[0].contains("generation_config.json"),
            "{w1:?}"
        );
        let (t, p, w2) = run(-0.5, 0.0);
        assert_eq!((t, p), (1.0, 1.0));
        assert_eq!(w2.len(), 2, "{w2:?}");
        assert!(
            w2[1].contains("top_p") && w2[1].contains("--default-top-p"),
            "{w2:?}"
        );
        assert_eq!(run(0.7, 1.5).1, 1.0);
        // A flag replaces the file's value: no warning about it.
        let mut f = worker(EngineKind::OvGenai, "GPU");
        f.default_temperature = Some(0.0);
        f.default_top_p = Some(1.0);
        let info = ModelGenerationInfo {
            temperature: Some(9.0),
            top_p: Some(0.0),
            ..Default::default()
        };
        assert!(file_sampling_warnings(&f, &info).is_empty());
    }
}
