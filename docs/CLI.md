# CLI reference

Every command and flag `cascadia` accepts. This mirrors `cascadia <command> --help`,
which is always authoritative — run it if this page and the binary disagree.

```
cascadia [--log-level <LEVEL>] <COMMAND>
```

`--log-level` is global (default `info`, overrides `RUST_LOG`) and `--help` works
on every subcommand. `--version` is only accepted on the top-level command.

> **Security.** The HTTP API and the inter-stage TCP relay are plaintext and
> unauthenticated. Bind them to trusted networks only, or put TLS + auth on a
> reverse proxy in front of `--api`. See [SECURITY.md](../SECURITY.md).

## Commands

| Command | What it does |
|---|---|
| [`doctor`](#cascadia-doctor) | Check environment + hardware. **Run this first.** |
| [`run`](#cascadia-run) | Serve a model on one machine (OpenAI API). |
| [`worker`](#cascadia-worker) | Run one stage of a distributed pipeline. |
| [`shard`](#cascadia-shard) | Export a model into per-stage OpenVINO IRs. |
| [`engines`](#cascadia-engines) | List registered inference engines. |
| [`discover`](#cascadia-discover) | List Cascadia peers on the LAN. |
| [`profile-devices`](#cascadia-profile-devices) | Benchmark each OV device against one model. |
| [`profile-stages`](#cascadia-profile-stages) | Cost table: each shard stage on each device. |
| [`place`](#cascadia-place) | Solve device placement from that cost table. |
| [`run-placement`](#cascadia-run-placement) | Launch a pipeline from a solved placement. |
| [`completions`](#cascadia-completions) | Generate a shell completion script. |

**Models are never downloaded at run time.** `run` and `worker` take a *local
directory* — either a whole-model OpenVINO IR or a `cascadia shard` tree. Only
`cascadia shard` fetches from HuggingFace. Passing an HF repo id to `run` or
`worker` is an error.

---

## `cascadia doctor`

Environment + hardware self-check. Catches the silent OpenVINO CPU-only
fallback, which otherwise shows up much later as unexplained slowness.

```
cascadia doctor [--strict]
```

| Flag | Default | Meaning |
|---|---|---|
| `--strict` | off | Exit non-zero if any check is WARN or FAIL. For CI / provisioning gates. |

Build-only checks (Rust, C++, export-time Python) report as informational, so
`--strict` still passes on a release bundle, which ships no toolchain.

---

## `cascadia run`

Single-machine serving. Sugar for a one-stage `worker` with the OpenAI API on.

```
cascadia run [OPTIONS] <MODEL>
```

`<MODEL>` — a local model directory. Either a whole-model OpenVINO IR (from
`optimum-cli export openvino`, or a pre-exported `*-int4-ov` download) or a
`cascadia shard` tree. **Not** an HF repo id.

| Flag | Default | Meaning |
|---|---|---|
| `--device <DEVICE>` | `GPU` | `GPU` / `CPU` / `NPU`. Also the indexed and compound OpenVINO forms — see [`--device` forms](#device-forms). |
| `--engine <ENGINE>` | `ov-genai` | Inference engine. Use `ov-runtime` for a `cascadia shard` tree. |
| `--api <API>` | `:8000` | API bind address. `127.0.0.1:8000` binds loopback only. |
| `--prefix-cache-gb <GB>` | min(16, RAM/4) | `qwen35` only: budget of the in-process prefix cache (system-block + chat-boundary state snapshots, restored for prompts that extend a cached prefix). `0` disables. |
| `--api-max-body-mb <MB>` | `1` | Largest request body on every API route, `/v1/decisions` and `/v1/systemone` included (MiB); the rendered prompt is capped at the same size (1 MiB ≈ 250K tokens of English). Engines with a fixed window also bound the prompt in tokens (against the model window, or a static tree's KV window), with a 400 `context_length_exceeded`: `qwen35`, `ov-genai`, `ov-runtime`, `gemma4`, `ov-dist-spec`, the staged sparse-MoE arches. On the others this byte cap is the whole guard, so lower it on an exposed endpoint. |
| `--decision-dump <FILE>` | — | Append every decision pass (`/v1/decisions` and `/v1/systemone`; codec token ids + head layout) as JSONL to FILE, mode 0600; FILE must be absent or a regular file with one link, owned by the server user. Parity checks only: the file holds request-derived data. See [DECISIONS.md](DECISIONS.md). |
| `--decision-dump-max-bytes <BYTES>` | unlimited | Close `--decision-dump` for good once a request's lines would take the file past BYTES: neither that request nor any later one is written, so the file stays a prefix of the run, in whole lines. A failed write closes it too. |
| `--max-decision-requests <N>` | `16` | Decision requests (`/v1/decisions` and `/v1/systemone`) admitted at once, in a pool separate from chat's: they never take each other's permits, so up to 16 chat + N decision requests are admitted in all. One more decision is a 503 `engine at capacity`. Sets queue depth, not parallelism: the engine still runs one pass at a time. More admitted Kev requests, and chat, evict more prefix-cache snapshots. 1 to 240, so that chat's 16 plus N fits the engine's 256-task pending queue; other values are refused at startup. See [DECISIONS.md](DECISIONS.md#limits). |
| `--ov-cache-dir <DIR>` | platform cache | Compiled-blob cache (plugin `CACHE_DIR`), as on `worker`; `""` disables. See the [`worker` note](#cascadia-worker). |

Note the defaults differ from `worker` (`GPU`/`ov-genai` here, `CPU`/`mock`
there): `run` assumes you want real inference on the accelerator.

```bash
cascadia run ~/models/qwen3-1.7b-int4-ov --device GPU
```

---

## `cascadia worker`

One stage of a pipeline. Multi-stage inference is several `worker` processes
chained by `--listen` / `--next`.

```
cascadia worker --rank <N> --total <N> --model <DIR> [OPTIONS]
```

### Topology

| Flag | Default | Meaning |
|---|---|---|
| `--rank <RANK>` | *required* | 0-based stage index. |
| `--total <TOTAL>` | *required* | Total number of stages. |
| `--model <MODEL>` | *required* | Local model directory. Not an HF repo id. |
| `--listen <LISTEN>` | `:9100` | Bind address for the upstream-receiving socket: `host:port`, `:port`, or a [unix socket](#unix-domain-sockets) `unix:/path.sock`. |
| `--next <NEXT>` | — | Downstream peer: `host:port` or `unix:/path.sock`. Required for every stage but the last. |
| `--api <API>` | — | API bind address (TCP only). **Rank 0 only** — other ranks enter the relay loop and never bind it. Passing it there logs a warning and is otherwise ignored. |
| `--engine <ENGINE>` | `mock` | Inference engine. `mock` runs without OpenVINO. |
| `--device <DEVICE>` | `CPU` | OpenVINO device target — see [below](#device-forms). |

Rank 0 serves the API and holds the first layers; the last rank produces tokens
and returns them up the chain. Start the *downstream* worker first — engines
wait 60 s for a downstream peer, then give up.

### Unix domain sockets

When two adjacent stages run on the SAME host (iGPU stage 0 → dGPU stage 1 on
one workstation, or single-box stage testing), link them over a Unix domain
socket instead of loopback TCP ([#17](https://github.com/labscommunity/cascadia/issues/17)):

```bash
# stage 1 (start first)
cascadia worker --rank 1 --total 2 --model <DIR> --listen unix:/tmp/cascadia-1.sock

# stage 0
cascadia worker --rank 0 --total 2 --model <DIR> --next unix:/tmp/cascadia-1.sock --api :8416
```

Address forms recognized for `--listen`/`--next` (and for each entry of
`--ep-workers`, the Inkling expert-parallel driver's worker list):
`unix:/path.sock` (explicit), an absolute path, or any `.sock`-suffixed path.
The wire format is identical to TCP; the two stages must simply agree on the
path.

`/tmp` is used above for brevity. For real deployments put the socket in a
private directory — `$XDG_RUNTIME_DIR` or a `0700` directory you own — so
other local users can't plant or race a file at that path. The path must fit
in `sun_path` (104 bytes on macOS, 108 on Linux); a longer one is rejected at
startup with a clear error.

Measured round-trip latency vs `127.0.0.1` TCP (Apple Silicon macOS, release
build, `cargo test -p cascadia-transport --release --test uds_vs_tcp_bench --
--ignored --nocapture`):

| Frame | TCP p50 | UDS p50 | Win |
|---|---|---|---|
| 14 KiB (decode-step hidden state) | ~32–55 µs | ~4–5 µs | ~85–92 % |
| 1 MiB (prefill/logits class) | ~145–180 µs | ~108–111 µs | ~24–40 % |

Notes:

- Unix only (Linux/macOS). On Windows a `unix:` address fails fast with a
  clear error; use TCP there.
- The socket file is set to mode `0600` (owner-only) before the listener
  accepts any connection.
- Ownership of the `--listen` path is an flock on `<path>.lock`, held for
  the worker's lifetime and released by the kernel when it exits (however it
  exits). While another worker holds it, a new worker refuses to start with
  an address-in-use error and leaves the live socket alone. With the lock
  free, a socket file left at the path (by a crash) is stale and is reclaimed
  — unlinked and re-bound. A **non-socket** file is never deleted — the
  worker refuses to start instead. The empty `.lock` file stays next to the
  socket and is reused by the next worker on that path.
- On a clean close (or when the server is dropped) the worker unlinks the
  socket file, but only if the path still refers to the socket it bound
  (inode check), so it never removes a successor's socket. Relay ranks
  (every rank without `--api`) install no SIGTERM/SIGINT handler, so `kill`
  or Ctrl-C ends them without that cleanup and the file is left behind; it
  is reclaimed by the stale-socket path above on the next start.
- `--api` stays TCP; unix addresses are for the inter-stage activation
  relay only.
- Cross-host topology probing doesn't apply: a UDS-listening stage
  advertises no TCP relay port over mDNS (port `0`), peers don't
  latency-probe it, and `cascadia discover` labels it as an in-host unix
  link rather than suggesting a `--next host:port` for it.

### Layer split

| Flag | Default | Meaning |
|---|---|---|
| `--layer-start <N>` | `0` | First transformer layer this stage holds (inclusive). |
| `--layer-end <N>` | `0` | One-past-last layer (exclusive). `0` = unset. |

Both at `0` means an even split across ranks. Setting them pins an asymmetric
split — e.g. a high-RAM CPU node holding most layers while small iGPU nodes hold
a few each. MiniMax-M2 `sparse-moe` only.

### OpenVINO tuning

| Flag | Default | Meaning |
|---|---|---|
| `--ov-cache-dir <DIR>` | platform cache | Compiled-blob cache (plugin `CACHE_DIR`). See note below. |
| `--ov-kv-precision <P>` | optimal | GPU KV-cache precision (`u8` / `f16`). |
| `--ov-dyn-quant-group <N>` | — | GPU dynamic-quantization group size. |
| `--ov-performance-mode <MODE>` | — | `LATENCY` / `THROUGHPUT` / `CUMULATIVE_THROUGHPUT`. |
| `--ov-inference-precision <PREC>` | — | `f16` / `bf16` / `f32`. |
| `--ov-num-streams <N>` | — | Parallel inference streams (`NUM_STREAMS`). |
| `--ov-num-threads <N>` | — | Host CPU thread cap (`INFERENCE_NUM_THREADS`). CPU plugin only. |
| `--ov-allow-auto-batching` | off | Allow GPU-plugin internal auto-batching. |
| `--ov-execution-mode <MODE>` | — | `ACCURACY` / `PERFORMANCE`. |
| `--prefix-cache-gb <GB>` | min(16, RAM/4) | `qwen35` only, single-process (`--total 1`): byte budget of the chain-state prefix cache; a Qwen3.8-27B snapshot is ~130 KB per context token as serialised (1.2 GB at 8 K, 4.45 GB at 32 K). `0` disables. See [qwen3.8.md](architectures/qwen3.8.md). |
| `--api-max-body-mb <MB>` | `1` | Largest request body on every API route, `/v1/responses`, `/v1/decisions` and `/v1/systemone` included (MiB); the rendered prompt is capped alike. Was a fixed 64 KiB / 32 KiB (~8K tokens) before. A prompt that fits this cap but not the model's window is a 400 `context_length_exceeded` (as OpenAI does), not a 413, on every engine that checks the window (`qwen35`, `gemma4`, `ov-genai`, `ov-runtime`, `ov-dist-spec`, the staged sparse-MoE arches); the other `sparse-moe` paths instead drop the prompt's newest tokens past their context budget (with a warning in the log), and `sycl-llama` answers `llama-server`'s own over-window refusal as the same 400 `context_length_exceeded`. See [API errors](#api-errors). A chat request is measured across **every** turn of `messages` plus the tool fields, for every engine (not just the last turn), so a long history can 413 where a last-turn-only check would have passed. |
| `--decision-dump <FILE>` | — | Append every decision pass (`/v1/decisions` and `/v1/systemone`; codec token ids + head layout) as JSONL to FILE, mode 0600; FILE must be absent or a regular file with one link, owned by the server user. Parity checks only: the file holds request-derived data. See [DECISIONS.md](DECISIONS.md). |
| `--decision-dump-max-bytes <BYTES>` | unlimited | Close `--decision-dump` for good once a request's lines would take the file past BYTES: neither that request nor any later one is written, so the file stays a prefix of the run, in whole lines. A failed write closes it too. |
| `--max-decision-requests <N>` | `16` | Decision requests (`/v1/decisions` and `/v1/systemone`) admitted at once, in a pool separate from chat's: they never take each other's permits, so up to 16 chat + N decision requests are admitted in all. One more decision is a 503 `engine at capacity`. Sets queue depth, not parallelism: the engine still runs one pass at a time. More admitted Kev requests, and chat, evict more prefix-cache snapshots. 1 to 240, so that chat's 16 plus N fits the engine's 256-task pending queue; other values are refused at startup. See [DECISIONS.md](DECISIONS.md#limits). |
| `--ep-workers <host:port,...>` | — | `sparse-moe` (Inkling) expert-parallel **driver**: dispatch each MoE layer's selected experts to these running workers (each entry may also be a [unix socket](#unix-domain-sockets) `unix:/path.sock`); this rank runs every layer's attention/router locally and holds no expert weights. Implies `--total 1`. Start the workers first. |
| `--ep-worker-index <N>` / `--ep-worker-count <W>` | — | `sparse-moe` (Inkling) expert-parallel **worker**: serve expert shard N of W (experts with `id % W == N`, shared experts included) for every MoE layer on `--listen`; no API, no attention, no sequence state. |
| `--ov-config <KEY=VALUE>` | — | Raw OV plugin property passthrough, repeatable. See below. |
| `--elastic` | off | Elastic memory posture (Linux; file-backed big allocations). On `--engine sycl-llama` it instead enables `GGML_STREAM_WEIGHTS=1` on the spawned `llama-server` (device-side weight streaming; with the default `--elastic-vram auto` a model that fits runs at stock speed) — see below and [engines/sycl-llama.md](engines/sycl-llama.md). |
| `--elastic-min-mb <MB>` | 1 | Elastic threshold; 16 = weights-only, zero speed cost. |
| `--elastic-pool-mb <MB>` | 8192 | Elastic retained-mapping pool cap (0 = off). |

**`--ov-config KEY=VALUE`** forwards any plugin property to OpenVINO verbatim,
alongside the typed `--ov-*` flags — the escape hatch for knobs without a
dedicated flag (`--ov-config KV_CACHE_PRECISION=u8`,
`--ov-config DYNAMIC_QUANTIZATION_GROUP_SIZE=0`). Repeatable; applied last, so it
overrides a typed flag setting the same key. The value may contain `=` (split on
the first only). Malformed entries (no `=`, empty key) are rejected at parse
time; OV itself validates the key/value. NPU-prefixed keys are gated to an NPU
device + `--engine ov-genai`, like the typed NPU flags. Cross-platform.

**`--elastic`** serves large allocations from file-backed mappings so the
worker's weight copies, KV state and scratch are kernel-reclaimable rather than
committed. Measured on unmodified OpenVINO CPU workers (ramlab exp 199): Linux
2064→506 MB committed at −1% decode (`--elastic-min-mb 16` → 1549 MB at parity);
Windows 1329→223 MB private commit at −6% decode. Same file-backed mechanism,
different injection vector: **Linux** re-execs the worker once with an allocator
interposer `LD_PRELOAD`ed (serving PID unchanged via execv; logs `elastic
posture active`); **Windows** inline-hooks the UCRT allocation family
(`malloc`/`free`/`realloc`/`calloc`/`_msize` + `_aligned_*`) in-process with
Microsoft Detours before the OV engine loads (logs `elastic posture active
(in-process)`). The OV-native knobs cannot substitute — they cannot disable
oneDNN's dirty repacked copies (D-004) — so `--elastic` still asserts
`ENABLE_MMAP=YES` to keep the weight blob clean but relies on the interposer for
the cut. The Windows hook is compiled in only when `cascadia-elastic` was built
with `DETOURS_DIR` set; otherwise `--elastic` reports inactive there.

On Linux the interposer serves big allocations from unlinked `O_TMPFILE` files
in `ELASTIC_DIR` (default `$TMPDIR`, else `/tmp`). A tmpfs/ramfs directory is
escaped to `/var/tmp` or `~/.cache` — those pages would be shmem, which cannot be
written back, so the posture would give no OOM protection under a memory cap —
and the escape is logged. This covers an explicit `ELASTIC_DIR` too: that
variable chooses where the files live, not whether the posture is real, and
`--elastic` claiming protection it cannot deliver is the worse surprise. Set
`ELASTIC_ALLOW_TMPFS=1` to keep the configured directory anyway — correct only
where swap actually leaves RAM, so a disk-backed swapfile or partition; with
zram, "swapped" shmem still occupies RAM. When the shim moves the directory
itself and the target is ext4 or xfs, it reserves space for each file up front
and keeps 1 GiB free there, so a full disk makes that allocation fall back to
ordinary memory instead of crashing the process. Each file is reserved at its
full size, so an allocation larger than the free space minus 1 GiB stays in
ordinary memory and is not protected under a memory cap; a workload with a
large fixed-size reserve (for example `--cb-cache-size`) should set
`ELASTIC_DIR` to a disk with room for it. The reserved space shows as used in
`df` while the server runs; a `MAP_NORESERVE` mapping is not reserved.
A directory you set with `ELASTIC_DIR` that is already disk-backed is used as
is: its files are sparse, so keep its free space above the model's working set.

**`--ov-cache-dir` is on by default and matters.** For `ov-genai`, `ov-runtime`,
`gemma4` and `sparse-moe`, leaving it unset defaults to
`<user-cache>/cascadia/ov-cache` (`~/.cache` on Linux, `~/Library/Caches` on
macOS, `%LOCALAPPDATA%` on Windows). This turns a ~20 s cold GPU compile into a
~1 s warm load on every later run — the single biggest latency win on the
`ov-genai` path. Pass `--ov-cache-dir ""` to disable.

Two engines don't get that default: `ov-dist-spec` uses the flag verbatim (so it
is off unless you pass a path), and `qwen35` ignores it entirely.

On **Xe2 / Battlemage** GPUs, set `--ov-inference-precision f16` explicitly: f16
and bf16 share XMX throughput, but the default can silently fall back to f32.

### NPU

| Flag | Meaning |
|---|---|
| `--npu-prefill-chunk-size <TOKS>` | `NPUW_LLM_PREFILL_CHUNK_SIZE` (OV 2025.3+). |
| `--npu-max-prompt-len <TOKS>` | `MAX_PROMPT_LEN` — static-shape constraint. |
| `--npu-min-response-len <TOKS>` | `MIN_RESPONSE_LEN` — static-shape constraint. |

All three apply **only** with `--engine ov-genai` on an NPU device — only that
engine routes them through an `ov::genai::LLMPipeline`. Anywhere else they are
dropped, with a warning in the log.

### Speculative decode

| Flag | Default | Meaning |
|---|---|---|
| `--draft-model <DIR>` | — | Draft model path (FastDraft companion). A local IR dir, not an HF id. |
| `--draft-device <DEVICE>` | same as `--device` | Device for the draft model. |
| `--spec-k <K>` | `5` | Draft length per round. With `--engine ov-genai` it is used only with `--draft-model` and must be at most 100 (refused at load on every OpenVINO GenAI version: 2026.5 rejects more at generate time, and older versions drafted that many tokens per round, which never pays off). `ov-dist-spec` uses it with its draft model, and `sparse-moe` with `--prompt-lookup` (K = max of the two). |
| `--prompt-lookup <N>` | `0` | Prompt Lookup decoding with n-gram size N. Mutually exclusive with `--draft-model`. |
| `--cb` | off | Continuous batching (#20, ov-genai only): concurrent requests share one `ContinuousBatchingPipeline` (paged attention, CPU/GPU plugins) instead of serializing one generation at a time. Incompatible with `--draft-model` / `--prompt-lookup`. NPU serves the static NPUW pipeline and cannot continuous-batch. |
| `--cb-cache-size <GB>` | `0` | KV-cache GB for `--cb` (0 = ov-genai dynamic allocation). |
| `--cb-max-num-seqs <N>` | `0` | Max sequences per batch iteration (0 = ov-genai default 256). |
| `--cb-max-batched-tokens <N>` | `0` | Max tokens per batch iteration (0 = ov-genai default 256). |
| `--cb-dynamic-split-fuse <BOOL>` | ov-genai default (on) | Dynamic-split-fuse scheduler toggle for `--cb`. |
| `--cb-prefix-caching <BOOL>` | ov-genai default (off) | KV-block prefix reuse across requests for `--cb`. |
| `--packed-slots <N>` | `0` | Continuous batching on static shards (`--engine ov-runtime`, static exports; built for the **NPU**, also runs on CPU and the Intel GPU): serve N concurrent requests in ONE inference by packing them into the sequence dimension with a per-row mask. Needs a packed variant beside the decode IR (`tools/packed_variant.py --slots N`; add `--decode-seq D` (static; built for the NPU and measured there, on the CPU and on the Arc 140V iGPU) or `--dynamic-seq` (CPU) so decode steps run narrower than `--packed-seq`). A different mechanism to `--cb` — the NPU has no paged attention. Works single- and multi-stage; every stage must run the same `--packed-slots` value (baked into the packed IR shape) and the same build (a decode step's plan frame carries only its live rows). See [docs/perf/NPU_PACKED_SLOTS.md](perf/NPU_PACKED_SLOTS.md). |
| `--packed-prefix <N>` | `0` | Reserve N KV slots as a read-only shared prefix every packed slot may attend to — prefix caching without paging. Costs per-slot context. Requires `--packed-slots`. Single-stage only (`--total 1`): only the first stage admits requests, so a relay stage never populates the shared prefix. |

For distributed speculative decode, every rank needs `--engine ov-dist-spec` —
they share a wire protocol. See [engines/ov-dist-spec.md](engines/ov-dist-spec.md).

### Sparse-MoE tuning

`sparse-moe` engine only. Deep-dives: [perf/A3_TOPK_REDUCTION.md](perf/A3_TOPK_REDUCTION.md),
[perf/CHESS_PER_CHANNEL.md](perf/CHESS_PER_CHANNEL.md).

| Flag | Default | Env var | Meaning |
|---|---|---|---|
| `--top-k-override <K>` | manifest | — | Dispatch only the first K experts per token. K2.6 default is 8; K=4 gives +146% tok/s at matched quality. |
| `--routing-threshold <T>` | `0.0` | — | Skip experts whose router weight is below T. Applied after `--top-k-override`. |
| `--kv-prefix-cache-size <N>` | `0` | — | Cache post-prefill KV per prompt prefix. Single-stage only. ~150 MiB per snapshot, so practical caps are 1–8. |
| `--max-cached-experts <N>` | `0` (unbounded) | `CASCADIA_MAX_EXPERTS_CACHED` | LRU bound on resident experts. ~25 MiB each (int4_bin) or ~75 MiB (ov_ir). |
| `--ffn-sparsity-threshold <T>` | `0.0` (dense) | `CASCADIA_FFN_SPARSITY_THRESHOLD` | Skip FFN lanes below `T · max|silu(gate)|`. Useful range 0.05–0.15. |
| `--ffn-axpy-down` | off | `CASCADIA_FFN_AXPY_DOWN` | AXPY-form down kernel. Only meaningful with `--ffn-sparsity-threshold > 0`. |
| `--ffn-axpy-prebuild` | off | `CASCADIA_FFN_AXPY_PREBUILD` | Prebuild the AXPY cache for every (layer, expert). ~20 s once; ~190 GiB disk at K2.6. |
| `--ffn-sparsity-thresholds-file <F>` | — | `CASCADIA_FFN_SPARSITY_THRESHOLDS_FILE` | Per-channel thresholds (CHESS). Takes precedence over the scalar. |
| `--ffn-sparsity-capture-dir <D>` | — | `CASCADIA_FFN_SPARSITY_CAPTURE_DIR` | Dump `silu(gate)` histograms for calibration. Needs `--ffn-axpy-down`. |

Raising sparsity trades quality for speed. Validate against dense before you
deploy.

### sycl-llama

`sycl-llama` engine only. Deep-dive: [engines/sycl-llama.md](engines/sycl-llama.md).
All flags exist on both `cascadia run` and `cascadia worker`.

| Flag | Default | Env var | Meaning |
|---|---|---|---|
| `--llama-bin <PATH>` | auto | `CASCADIA_LLAMA_BIN` | Path to `llama-server`. Resolution: flag > env > `llama-server` on `PATH`. |
| `--llama-ctx <N>` | `4096` | — | Context size (`-c`). |
| `--llama-ngl <N>` | `99` | — | GPU layers (`-ngl`). Forced to 0 when `--device CPU`. |
| `--llama-args <ARGS>` | — | — | Extra raw args, one value per occurrence split on spaces, repeatable: `--llama-args "-ctk q8_0 -fa on"`. |
| `--llama-load-timeout <SECS>` | auto | — | Per-attempt health deadline: `60 + 8 per GiB` of model file. |
| `--llama-load-retries <N>` | `1` | — | Extra load attempts after a child exit or health timeout. |
| `--elastic-vram <auto\|GiB>` | `auto` | `GGML_STREAM_VRAM_MB` | Resident-weight budget for `--elastic`: `auto` = free VRAM − non-streamed weights − 2× largest layer − reserve; `0` = stream every layer. |
| `--elastic-share <N>` | — | `GGML_STREAM_VRAM_SHARE` | Expected co-tenant count for `--elastic-vram auto` (sycl-llama): caps automatic resident weights at 1/N of the card so N instances load equal shares. Ignored with an explicit `--elastic-vram` or `GGML_STREAM_RESIDENT_LAYERS`. |
| `--llama-mtp` | off | — | Speculative decoding with the model's own MTP head (`--spec-type draft-mtp`; GGUF needs nextn layers, e.g. Qwen3.8-27B). Qwen3.8-27B on the B70: 19.0 → 26.5 t/s resident, 0.80 → 2.39 t/s at `--elastic-vram 8`, 0.67 → 2.02 t/s fully streamed. |
| — | `0` | `CASCADIA_EXPERT_CACHE_MB` → `GGML_STREAM_EXPERT_CACHE_MB` | MiB of hot-expert residency on MoE models under `--elastic`. Default 0: only the experts the router selects are read per token (automatic, any MoE); a budget pins the hottest expert slices on device. |

### Other

| Flag | Default | Meaning |
|---|---|---|
| `--max-tokens <N>` | `64` | Max new tokens in stdin mode. |
| `--advertise-engines <LIST>` | from `--engine` | Override the engines list in the mDNS record. Cosmetic — dashboard only. |
| `--advertise-device <LABEL>` | from `--device` | Override the device label in the mDNS record. Cosmetic. |

---

## `cascadia shard`

Export a HuggingFace causal-LM into per-stage OpenVINO IRs. **The only command
that downloads from HuggingFace.** Needs export-time Python deps (~3 GB); run
`cascadia doctor` to see the exact pinned `pip install` line for your host.

```
cascadia shard --model <MODEL> -o <DIR> --num-stages <N> [OPTIONS]
```

| Flag | Default | Meaning |
|---|---|---|
| `--model <MODEL>` | *required* | HF repo id, a local dir with safetensors + `config.json`, or — for the Gemma-4 / Qwen3.5-family (3.6 MoE, 3.8 dense) surgery paths — an already-exported OpenVINO IR dir. |
| `-o, --output-dir <DIR>` | *required* | Output shard tree (created for you). |
| `--num-stages <N>` | *required* | Pipeline stages to split into. |
| `--quantization <Q>` | `int4` | `fp16` / `int4` / `int4-asym` / `int8`. INT4 is the typical choice on Intel; FP16 if NNCF is unavailable or you want max quality. |
| `--target <T>` | `cpu-gpu` | `npu` emits a stateless static-shape shard the NPU compiler accepts; `cpu-gpu` emits the stateful dynamic-shape shard. |
| `--layer-split <LIST>` | even | Explicit per-stage boundaries. `--num-stages 3 --layer-split 16,24` on 32 layers → `[0,16) [16,24) [24,32)`. |
| `--default-dtype <D>` | `fp16` | torch dtype during export. FP16 is **required** for `--target npu`. |
| `--static-seq <N>` | `1` | NPU only: fixed query-window length. Must be 1. |
| `--static-context <N>` | `1024` | NPU only: fixed total context length. |
| `--stage <N>` | all | Export only this stage (debug) — re-export one stage without redoing the rest. |
| `--python <PATH>` | auto | Override the interpreter running the bundled exporter. |
| `--skip-check` | off | Skip interpreter/dependency detection. Faster start if you know the env is good. |

```bash
cascadia shard --model unsloth/Meta-Llama-3.1-8B-Instruct \
  -o ~/shards/llama-3.1-8b --num-stages 2 --quantization int4
```

Model-family dispatch happens inside the exporter. A Gemma-4 OpenVINO IR dir
(with `openvino_language_model.xml`) routes to the text-surgery path; Gemma-4
safetensors still use the torch exporter. Unsupported families are rejected up
front — see [SHARDING.md](SHARDING.md) for the support table.

---

## `cascadia engines`

Lists the registered inference engines. No flags.

---

## `cascadia discover`

Browse mDNS for Cascadia peers on the LAN.

```
cascadia discover [--namespace <NS>] [--timeout <SECS>]
```

| Flag | Default | Meaning |
|---|---|---|
| `--namespace <NS>` | `default` | Discovery namespace. Peers in another namespace are ignored. |
| `--timeout <SECS>` | `5` | How long to listen. Announces land in ~2.5 s in practice. |

Discovery is informational: workers still need explicit `--rank` / `--total` /
`--next`. Auto-ring formation is not wired up yet ([#89](https://github.com/labscommunity/cascadia/issues/89)).

---

## Heterogeneous placement

A four-step pipeline that measures your hardware, then solves which device each
stage should run on. Only the measuring steps (`profile-stages`, `profile-devices`)
need a real OpenVINO build — a stub binary refuses them. `place` is a pure solver
and `run-placement --dry-run` only prints commands, so both run anywhere.
Background: [perf/THREE_TIER_PLACEMENT.md](perf/THREE_TIER_PLACEMENT.md).

```
shard --target npu  →  profile-stages  →  place  →  run-placement
                       placement_profile.json      placement.json
```

`profile-devices` is a separate, simpler tool: it benchmarks *whole* models per
device and is not part of this chain.

### `cascadia profile-devices`

Benchmark each OV device on this host against one whole model. Writes
`device_profile.json`. See [perf/DEVICE_PROFILE.md](perf/DEVICE_PROFILE.md).

```
cascadia profile-devices --model <DIR> [OPTIONS]
```

| Flag | Default | Meaning |
|---|---|---|
| `--model <DIR>` | *required* | Exported OV-GenAI model dir. Same path you'd give `worker --engine ov-genai`. |
| `--output <FILE>` | `device_profile.json` | Where to write the profile. |
| `--devices <LIST>` | `auto` | `auto` enumerates every plugin OV sees. A comma list pins the set (`CPU,GPU` to skip a flaky NPU). `HETERO:` strings pass through verbatim. |
| `--prompt <TEXT>` | `"Explain Intel Lunar Lake in three sentences."` | Measurement prompt. Keep it short — the bench measures decode. |
| `--max-tokens <N>` | `32` | Tokens generated per run. |
| `--runs <N>` | `3` | Measured runs per device; best is reported as tok/s. |
| `--warmup <N>` | `1` | Warmup runs, not counted. Bump to 2 on large first-vs-second-run variance. |
| `--include-hetero-permutations` | off | Also profile every `HETERO:` priority order. Count grows factorially — 6 extra runs on a 3-device host. |
| `--ov-cache-dir <DIR>` | off | Off by default so cold-compile time is measured honestly. |
| `--no-summary` | off | Suppress the stdout table. JSON is still written. |

### `cascadia profile-stages`

Cost table: every shard stage measured on every device (latency + memory +
op-support). Writes the `placement_profile.json` that `place` consumes.

```
cascadia profile-stages --shard <DIR> [OPTIONS]
```

| Flag | Default | Meaning |
|---|---|---|
| `--shard <DIR>` | *required* | Multi-stage shard dir (`stage_0/`, `stage_1/`, …). **Must be a static export** — `cascadia shard --target npu`. |
| `--output <FILE>` | `placement_profile.json` | The input to `cascadia place`. |
| `--devices <LIST>` | `auto` | `auto`, or a comma list like `GPU,NPU,CPU`. |
| `--runs <N>` | `5` | Timed forward passes per (stage, device); the min is recorded. |
| `--warmup <N>` | `2` | Warmup passes, not counted. |
| `--mem-headroom <F>` | `0.9` | Fraction of each device's memory treated as usable — leaves room for KV cache and activations. |
| `--pool-gb <N>` | — | Usable shared UMA pool in GiB. Sets the solver's global memory gate *and* the CPU tier's budget. Omit to skip the global gate. |
| `--force` | off | Re-measure even when a cached profile with a matching fingerprint exists. |

Results are cached by fingerprint (shard, devices, pool) — NPU compiles are slow,
so a matching profile is reused unless you pass `--force`.

### `cascadia place`

Solve the three-tier {iGPU, NPU, CPU} placement ILP. Writes `placement.json`.

```
cascadia place --profile <FILE> [OPTIONS]
```

| Flag | Default | Meaning |
|---|---|---|
| `--profile <FILE>` | *required* | The `placement_profile.json` from `profile-stages`. |
| `--output <FILE>` | `placement.json` | Solved placement. |
| `--worker-overhead-gb <N>` | `1` | Resident overhead *per worker process* in GiB, beyond its weights. Used only to warn when the total footprint would exhaust the pool and swap. ~1 GiB/worker measured for a 12-stage fp16 run on Lunar Lake. |

### `cascadia run-placement`

Launch the solved pipeline: one worker per stage, each pinned to its device.

```
cascadia run-placement --shard <DIR> --placement <FILE> [OPTIONS]
```

| Flag | Default | Meaning |
|---|---|---|
| `--shard <DIR>` | *required* | The same shard dir you profiled. |
| `--placement <FILE>` | *required* | `placement.json` from `cascadia place`. |
| `--api <API>` | `127.0.0.1:8000` | API bind address for the pipeline head (rank 0). |
| `--relay-host <HOST>` | `127.0.0.1` | Host the relay sockets bind/dial. |
| `--relay-base <PORT>` | `9100` | Base relay port. Stage `r` (r≥1) listens on `relay_base + r`. Concurrent runs on one host must not overlap. |
| `--ov-cache-dir <DIR>` | — | Forwarded to every worker. |
| `--dry-run` | off | Print the worker command lines and exit without spawning. |

This launcher spawns all stages as **local** child processes. To span machines,
run `cascadia worker` per box by hand.

---

## `cascadia completions`

```
cascadia completions <SHELL>
```

`<SHELL>` is one of `bash`, `zsh`, `fish`, `elvish`, `powershell`. The script
goes to stdout.

```bash
cascadia completions zsh  > ~/.zfunc/_cascadia
cascadia completions bash > /etc/bash_completion.d/cascadia
```

---

## API errors

Every error from the OpenAI-compatible API (`run` and `worker --api`) is
OpenAI's envelope, on every `/v1/` route but `/v1/systemone`, whose body
rejections stay SystemOne's `text/plain` (see
[DECISIONS.md](DECISIONS.md)). `type` is `invalid_request_error` for
a 4xx and `server_error` for a 5xx; `param` names the request field at fault
and `code` a machine-readable reason, both `null` when unset:

```json
{"error": {"message": "temperature 2.5 is out of range; it must be between 0 and 2",
           "type": "invalid_request_error", "param": "temperature", "code": null}}
```

| Status | When |
|---|---|
| 400 | Body is not valid JSON (`request body is not valid JSON: …`), a field has the wrong type (serde's message with its JSON path), or `Content-Type` is not JSON (``request must have `Content-Type: application/json` ``). |
| 400 | A field out of range or one this server refuses (table below); `param` is that field. |
| 400 `context_length_exceeded` | The prompt does not fit the model's window; `param` is `messages`, `prompt` or `input` (the route's prompt field). On NPU, `ov-genai`'s own prompt cap (`MAX_PROMPT_LEN`, default 1024 tokens) counts as the window and is quoted. |
| 404 | Unknown `/v1/` path: `Invalid URL (POST /v1/foo)`. Also the engine not finding the model it was asked for. |
| 405 | Wrong method: `Method GET is not allowed for /v1/chat/completions`, with an `Allow` header. |
| 413 | Body over `--api-max-body-mb`, or the prompt over its byte cap (`prompt is N bytes; max allowed is M (max_prompt_bytes)`). A chat request's turns are capped too: `messages are N bytes (content + tool fields); max allowed is M (max_prompt_bytes)`, with `param: messages`. On a model that takes images, `/v1/chat/completions` and `/v1/responses` accept a larger body (the image allowance, plus the video allowance when videos are on, see [VLM.md](VLM.md)), but a chat request's text alone is still held to `--api-max-body-mb` (`request text (everything but image URLs) is N bytes; …`). |
| 503 + `Retry-After: 1` | At capacity (`engine at capacity; retry after current requests complete`), engine queue full, or engine not loaded / not connected. |
| 500 / 503 `server_error` | The engine failed the request (500), or failed it mid-generation (503). An engine refusal of the input itself (`unsupported input: …`, `invalid_request: …`, `invalid configuration: …`) is a 400 instead. |

An over-window message is OpenAI's sentence, which client libraries match to
detect context overflow, followed by the engine's own text in parentheses (on
one line, without a native source location, and cut at 300 characters):

```
This model's maximum context length is 4096 tokens. However, your messages resulted in 5000 tokens. Please reduce the length of the messages. (prompt is 5000 tokens but the model's context is 4096; send a shorter prompt)
```

Its forms, by what the engine reported (`messages` is the route's prompt field):

| Engine reported | Message |
|---|---|
| window N, prompt M > N | `This model's maximum context length is N tokens. However, your messages resulted in M tokens. Please reduce the length of the messages.` |
| window N, prompt M ≤ N | `This model's maximum context length is N tokens. However, your messages resulted in M tokens, which leaves no room for the completion. Please reduce the length of the messages.` |
| window N only | `This model's maximum context length is N tokens. However, your messages exceeded this limit. Please reduce the length of the messages.` |
| prompt M only | `This model's maximum context length is exceeded: your messages resulted in M tokens, which exceeds the available context size. Please reduce the length of the messages.` |
| neither | `This model's maximum context length is exceeded: your messages exceeded the available context size. Please reduce the length of the messages.` |

`sparse-moe` outside the staged sparse-MoE arches truncates an over-window
prompt instead. `sycl-llama` sends this
code when `llama-server` refuses the prompt as over its window (with the counts
when `llama-server` reports them, the "neither" form otherwise); any other
request `llama-server` refuses is a plain 400 with its message.

**Validated fields.** Ranges are inclusive; a value outside them, or a refused
field in any form but its no-op one, is a 400 naming the field in `param`.
Unknown fields are ignored.

| Field (`param`) | Allowed | Routes |
|---|---|---|
| `temperature` | 0 to 2 | chat, completions, responses |
| `top_p` | 0 to 1 | chat, completions, responses |
| `frequency_penalty`, `presence_penalty` | -2 to 2 | chat, completions |
| `n` | absent or 1 (this server returns one choice) | chat, completions |
| `top_logprobs` | 0 to 20 | chat |
| `reasoning_effort` (`reasoning.effort` on responses) | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` | chat, responses |
| `logit_bias` | `null` or `{}` | chat, completions |
| `modalities` | an array of strings without `"audio"` (`["text"]`, `[]`) or `null` | chat |
| `audio` | `null` | chat |
| `web_search_options` | `null` | chat |

Chat also refuses a tool or tool call whose `type` is not `function`, and a
`function` tool whose `function` is missing or not an object, with `param`
`tools` or `messages[i].tool_calls`; these are checked before `tool_choice`.
Any number of `stop` sequences is taken, and the output is cut at every one. `/v1/responses` refuses more
fields it cannot serve (`store: true`, `previous_response_id`, `tools`, `stop`,
…), each a 400 naming the field in `param`; [VLM.md](VLM.md#the-request) lists
them.

**Errors inside a stream.** A refusal before generation starts is the JSON
error above, even with `"stream": true`. Once a chat or completions stream's 200
is sent, an engine failure arrives as one SSE event with the same `error`
object, classified as for a non-streamed request (an over-window prompt is
`invalid_request_error` / `context_length_exceeded`, a pipeline failure
`server_error`), then `data: [DONE]`:

```
data: {"error":{"message":"…","type":"server_error","param":null,"code":null},"id":"chatcmpl-…","object":"error"}
```

A `/v1/responses` stream ends with a `response.failed` event instead, whose
`response.error` is that API's `{"code": "…", "message": "…"}`, classified the
same way: `code` is `context_length_exceeded` for an over-window prompt (with
the message above), `invalid_prompt` for another refusal of the input, and
`server_error` otherwise.

**Cancelled requests.** A non-streamed chat or completion whose task is
cancelled before it finishes (`POST /v1/cancel/<id>`) is a 400 with `code`
`request_cancelled` and `param` `null`, not a 200 whose partial or empty text
would read as the model's answer. `/v1/responses` answers it with `status`
`"cancelled"`, and a cancelled stream simply ends.

**Readiness.** `GET /health` answers 503 `{"status": "degraded"}` once a
completion fails with a 5xx that points at the pipeline (a peer link dropped,
the engine not loaded), or a stream ends with such an engine error (its 200
was already sent, so the error arrives as an event in the stream: the error
event, followed by `data: [DONE]`, on chat and completions; `response.failed`
on responses). It is 200 again after the next completion that succeeds (for a
stream, one that finishes), or, at a `/health` poll, once no request is in
flight and more than 60 s have passed since the last such failure, so a load balancer or readiness probe that stopped
sending traffic gets the node back; if the pipeline is still broken, the next
request fails and marks it unready again. A stream that is still running, that is cancelled,
or that the client closes before its end, does not count. Errors that are the client's fault never mark it unready, streamed
or not. A peer that stops answering makes the step waiting on it time out
(after 60 s) and fail, which marks the server unready. Capacity 503s do not
mark it, unless requests are in flight and a multi-stage pipeline is stalled: the engine has
been inside one call (a step, or a request's submit) with no bytes from another
stage for longer than the transport waits for one prefill reply (ten activation
timeouts: 10 minutes at the default 60 s, 20 minutes with
`CASCADIA_ACTIVATION_TIMEOUT_SECS=120`; never less than 10 minutes), measured
from the call's start or the last bytes that arrived during it, whichever is
later, or it
keeps stepping (calls shorter than 5 s each) but has produced no real output (a token, a final answer, or a
refusal of a request for its own fault, such as a prompt over the window; a
progress marker or a step that fails for the server's fault does not count) for
more than 60 s. This covers a step that hangs without failing while its
requests hold every slot, so every new request is a capacity 503. A stage is
stuck when it has been in one engine call with no bytes from another stage for
the longest a single reply may take: a long call that keeps hearing from
another stage (a chunked prefill gets one reply per chunk, `sparse-moe` syncs
with the next stage every 256 prompt tokens) is busy, however long the prompt, while one whose
peer has gone silent is caught one full bound after the last bytes. The stage's
own compute before a reply counts toward that bound too. The server
is then ready again as soon as the engine produces real output, or once no
request is left in flight (a load balancer that drained the node lets its
clients give up their streams), with no new request needed; if the pipeline is
still broken, the next capacity 503 under load marks it unready again. Clients
that open streams and leave them unread never count as a stall: the engine only steps while a stream is
read, and time it spent idle before a burst of requests is not counted. A
single-stage server (no `--rank`/`--total` pipeline, or `--total 1`) is never
counted as stalled: it has no peer that could hold an engine call, so a long
call is its own work, such as an answer that runs as one call (`ov-genai`
without `--cb`, single-stage `sparse-moe`) or a long prompt's prefill, and a
capacity 503 meanwhile leaves it ready. On a multi-stage pipeline, a first
stage whose own part of a prefill runs as one step counts only past that
wait; one that runs as short steps that only report progress counts after
60 s while every slot is full.

---

## Device forms

`--device` is forwarded verbatim to `ov::Core::compile_model`, so it accepts
every form OpenVINO does:

| Form | Meaning |
|---|---|
| `CPU` | Host CPU. |
| `GPU`, `GPU.0`, `GPU.1`, … | A specific GPU. The iGPU is `.0` by convention. |
| `NPU`, `NPU.0`, … | Neural Processing Unit (Lunar Lake and later). |
| `AUTO` | Let OpenVINO pick. |
| `MULTI:GPU.1,GPU.0,CPU` | Round-robin across devices. |
| `HETERO:GPU.1,CPU` | Split the graph by op affinity. |
| `BATCH:GPU` | Auto-batch (throughput-favored). |

Run `cascadia doctor` to see which devices OpenVINO can actually reach on this
host. A device that `clinfo` reports healthy is **not** necessarily one the
OpenVINO GPU plugin can see.

## Engines

| Engine | Input layout | Notes |
|---|---|---|
| `mock` | none | No OpenVINO needed. Dev / discovery testing. |
| `ov-genai` | whole-model OpenVINO IR | Default for `run`. Adds FastDraft speculative decode + prompt lookup. |
| `ov-runtime` | `cascadia shard` tree | The staged pipeline engine. |
| `ov-dist-spec` | `cascadia shard` tree | Distributed speculative decode. Every rank must use it. |
| `gemma4` | `gemma4_cached_v1.x` shards | Per-layer-type asymmetric attention, KV-sharing, baked softcap; v1.1 masks sliding layers to their window (v1 trees warn at load). |
| `sparse-moe` | `manifest.json` + expert tree | Top-k expert routing through an AVX-512 int4 GEMM. CPU-targeted; single-stage or pipeline-parallel (`--total >= 2`). |
| `qwen35` (alias `qwen36-moe`) | Qwen3.5-family surgery output (Qwen3.6 MoE, dense Qwen3.8) | Greedy-only, batch=1. CPU or iGPU decode. In-process prefix cache (`--prefix-cache-gb`, default min(16 GiB, RAM/4), 0 = off): system-block + chat-boundary state snapshots restored for prompts that extend a cached prefix. |

Per-engine deep dives: [engines/](engines/). Per-family export notes:
[architectures/](architectures/).
