# Architecture

Cascadia is a Cargo workspace at the repo root. Each crate has a single responsibility and a stable interface; engines and discovery backends are swappable.

## Design decisions

- **Engine plurality: OpenVINO-first, pluggable.** The `Engine` + `Builder` traits live in `cascadia-engine`; seven engines ship behind them (`mock`, `ov-genai`, `ov-runtime`, `ov-dist-spec`, `gemma4`, `sparse-moe`, `qwen35`). Future engines (IPEX, OneAPI direct) plug behind the same trait.
- **Discovery: zero-config peer-to-peer.** Workers find each other over mDNS; no central control plane.
- **Topology stores measured latency + bandwidth.** Latency is the dominant placement signal on Intel fleets — a 50 ms WAN hop drops throughput 65% — so Cascadia's topology graph stores per-link measurements, not just edge types.
- **Rust-only workers.** One static binary per node; no runtime Python dependency, no pip install on workers. Python is only needed at export time (`cascadia shard`).

## `cascadia-api`

OpenAI-compatible HTTP server (axum). Routes: `/health`, `/v1/models`, `/v1/chat/completions` (non-streaming + SSE streaming), `/v1/cancel/<task_id>`. Backpressure via a concurrent-request semaphore (default 16); request body cap and rendered-prompt cap (both `--api-max-body-mb`, default 1 MiB, on every engine) enforce 413 / 503 responses on oversized or over-capacity input.

## `cascadia-runner`

Per-stage `Runner`. Connects upstream + downstream transports, loads weights, builds the engine, warms it up, and exposes `submit` / `generate` / `cancel`. Concurrent-safe — multiple `generate()` callers share one engine through a `Mutex`; chunks for other tasks emitted during one caller's `step()` are buffered for their owners.

## `cascadia-engine`

Two trait definitions — the plugin seam:

- `Engine`: `warmup`, `submit`, `step`, `cancel`, `close`. `submit` returns `EngineError::QueueFull` when the per-engine pending cap is reached.
- `Builder`: `configure_listen`, `connect`, `load`, `build`, `close`.

## `cascadia-engine-openvino`

Five engines:

- `ov-genai` — single-stage `openvino_genai.LLMPipeline` via the C++ FFI shim. FastDraft + Prompt Lookup variants.
- `ov-runtime` — multi-stage stateful KV cache. Pre-exported per-stage v3+ shards; each stage owns its layer range and runs SDPA attention with internal RoPE.
- `ov-dist-spec` — multi-stage spec decode with mask-based KV-cache rewind on rejected drafts. v5 shards (canonical optimum-style inputs).
- `gemma4` — Gemma 4 multi-stage: per-layer-type attention, KV-sharing, per-layer-input embeddings. `gemma4_cached_v1.x` shards.
- `qwen35` (alias `qwen36-moe`) — Qwen3.5-family staged chain (GatedDeltaNet; Qwen3.6 MoE or dense Qwen3.8) from `qwen3_5*` IR-surgery shards; single-box or N-rank pipeline; in-process prefix cache. See [architectures/qwen36-moe-support.md](architectures/qwen36-moe-support.md).

## `cascadia-engine-mock`

Deterministic word-echo engine — splits the prompt and emits one word per `step()`. Used by API / runner / CLI tests.

## `cascadia-engine-sparse-moe`

CPU-targeted sparse mixture-of-experts engine (Kimi K2.6-style models, MiniMax-M2). Runs attention/norm shells natively in Rust (default; OV IR shells are an optional backend) and dispatches only the top-k experts the router selects each step. Experts execute as per-(layer, expert) OV IRs by default, or through the `cascadia-int4-gemm` AVX-512 kernels against packed int4 weight binaries (`int4_bin` backend).

## `cascadia-grammar`

JSON Schema token masks for structured output (`response_format`) in the engines that decode in-process (`ov-runtime`, `ov-dist-spec`, `gemma4`, `qwen35`, `sparse-moe`). Wraps llguidance: one grammar factory per engine, built from the tokenizer the engine already loads and its EOS ids; one compiled grammar per request schema; one matcher per sequence that masks each logits row and accepts the chosen token. JSON with `json.dumps` separators (`": "` and `", "`, no other whitespace), `oneOf` treated as `anyOf`, keywords llguidance does not enforce reported as warnings. Also the two ends of a repeated mask on a pipeline stage link: the sender remembers the last full mask it wrote on a connection and sends a short marker when the next one is the same, and the receiver remembers the last mask it decoded to stand in for the marker; the sender forgets it when a step on the link fails or the connection changes, and the receiver forgets it when a masked frame fails to decode. Also the constants of the mask-support probe a pipeline's first stage sends before the first JSON request on a link with no proof that every later stage masks: the mask-width value that marks a probe, the token its answer carries, the 10 s the first stage waits for that answer (on a `gemma4` pipeline of more than two stages, 2 s more per stage beyond two), and the 60 s its "can't mask" latch holds when the answer doesn't come. Pure CPU with no OpenVINO dependency, so it unit-tests on every platform.

## `cascadia-int4-gemm`

Hand-rolled AVX-512 INT4 GEMM kernels for the sparse-MoE expert path — group-32 symmetric quantization with bf16 scales, matching the compressed-tensors on-disk format.

## `cascadia-dashboard`

Dashboard HTTP routes (`/api/topology`, `/api/stats`) and an embedded Vite SPA (behind the `embed-spa` feature) for visualizing a cluster; without the feature, `/` serves a built-in pointer page explaining how to enable the UI. Kept separate from `cascadia-api` so the OpenAI surface doesn't grow a topology dependency or bundled static assets.

## `cascadia-ov-genai-shim`

C++ FFI shim wrapping `openvino-genai`. `extern "C"` only; every entry point catches `...` so a C++ exception cannot unwind into Rust UB. Stub mode (no link) is the default for dev / CI; `--features openvino` links against the real OV GenAI 2026.2+ SDK.

## `cascadia-types`

Engine-agnostic core types (serde-serializable): generation tasks and chunks, shard descriptions, peer layout. Only `serde` + `thiserror` as dependencies, so downstream crates share vocabulary without version-lockstep.

## `cascadia-transport`

TCP activation relay between pipeline stages. Wire format: 20-byte header (`payload_len`, `dtype`, `dim0`, `dim1`, `dim2`) then row-major payload. dtype codes: `0=f32, 1=f16, 2=i8, 3=i32, 4=i64`, plus the wire-only codes `16` and `17`: `int8_rot_had128`-compressed forms of f16 and f32 prefill hidden states, decoded back to `f16`/`f32` on receive. Their payload is row 0 verbatim in the target dtype, then for each later token and each 128-channel block a little-endian FP16 scale followed by 128 int8 values; `payload_len` is that compressed length. The byte format behind 16/17 is frozen: a format change needs a new code. Opt-in via `CASCADIA_ACTIVATION_COMPRESSION` (see [SHARDING.md](SHARDING.md#compressing-inter-stage-activations)). Caps incoming payloads at 256 MiB and applies a 60 s read timeout per recv.

## `cascadia-topology`

Topology graph with per-link latency and bandwidth measurements. This is where Cascadia diverges from exo, whose topology only tracks edge type (Socket vs RDMA). Empirically, latency is the dominant placement signal on Intel fleets — a 50 ms WAN hop drops throughput 65%.

## `cascadia-discovery`

mDNS peer discovery via the `mdns-sd` crate. Advertises `_cascadia._tcp.local.` and browses for siblings in the same namespace (a TXT-record field; peers in other namespaces are ignored). Zero-config: spin up workers on the same LAN and they find each other.

## `cascadia-download`

Model registry plus on-demand HuggingFace pull. **Not wired into the CLI** — no crate depends on it; workers never download (only `cascadia shard` fetches). Registry lives at `~/.cache/cascadia/registry.json`; writes are atomic (`.tmp` + `fsync` + rename). Symlinks at the registry path are rejected to prevent path-substitution attacks.

## `cascadia-cli` + `cascadia`

`cascadia worker --rank N --total M --engine <name> --model <dir> ...` is the core serving subcommand; `run` is its single-machine sugar. Other subcommands: `shard` (bundled exporter), `doctor` (environment checks), `discover` (mDNS browse), `engines`, `completions` (shell completions), `profile-devices` / `profile-stages` / `place` / `run-placement` (placement tooling). The `cascadia` crate is the binary entry point and depends on `cascadia-cli`.
