# Qwen4-MoE (`Qwen/Qwen4-35B-A3B`, `qwen4_moe`)

`Qwen/Qwen4-35B-A3B` is a 40-layer hybrid Sparse-MoE architecture designed for
long-context (native `1,048,576` tokens) and heterogeneous multi-PC pipeline
serving via Cascadia's `sparse-moe` engine (`--engine sparse-moe`).

## Architecture

| Param | Value |
|---|---|
| `arch` | `qwen4_moe` |
| layers | 40 = 30 Gated DeltaNet (`linear_attention`) + 10 Qwen Sparse Attention (`full_attention` at `L3, 7, 11, 15, 19, 23, 27, 31, 35, 39`) |
| hidden / wire | `hidden_size = 2048`, 4x Hyper-Connections (`8192`-wide residual stream on the wire) |
| GDN | `Hk = 16, Dk = 128`, `Hv = 32, Dv = 128`, `conv1d(k=4)`, sigmoid-gated RMSNorm (`~63 MiB` constant recurrent state across all 30 layers) |
| QSA + Indexer | `Hq = 16, Hkv = 2, D = 256`, partial RoPE (`rot_dim = 64`, `theta = 10,000,000`), MQA indexer (`4Q x 128`, `1K x 128`, group compress 4, top-512 groups / 2048 tokens beyond `pos >= 2051`); `21,120 B/tok` (`20.625 KiB/tok`) total BF16 KV + indexer pool across all 10 QSA layers |
| MoE | 256 routed experts (top-8 softmax + renorm, `moe_intermediate_size = 512`) + 1 sigmoid-gated shared expert (`512`) |
| PLE Engram | Layer 1 only (`10,000,000` N-gram table, `20.48 B` params = `9.83 GiB` `int4_had128` / `19.37 GiB` `int8_row128` / `38.15 GiB` `bf16`), read on demand via positioned file reads (`XE4NGR1\0`), causal dilated `conv1d(k=4, dilation=3)` |
| Vocab / Context | `vocab_size = 248,320`, EOS `[248046, 248044]`, native `1,048,576` context |

## Why it fits multi-PC Cascadia pipelines

1. **Zero PLE on downstream stages:** `qwen4_layer_split` always confines
   Layer-1 PLE to Stage 0 (e.g. `[0, 20)` + `[20, 40)` for 2 stages; `[0, 16)`,
   `[16, 28)`, `[28, 40)` for 3 stages), snapping boundaries to QSA blocks
   (multiples of 4). Downstream stages `1..N-1` never open `ple/` and require
   zero PLE disk, RAM, or VRAM, and `input_ids` never cross the wire.
2. **Lazy max-fitting context window:** QSA KV caches grow lazily in chunks
   (zero upfront allocation). When `--max-seq` and `CASCADIA_QWEN4_MAX_SEQ`
   are both unset, a single-rank `Qwen4Runner` sizes the context cap from
   available host RAM up to the native `1,048,576` window. A multi-rank
   pipeline (`--total > 1`) defaults to `32,768` on every rank instead, because
   Rank 0 admits prompts against its own cap and no frame carries it
   downstream; pass the same larger `--max-seq` on every rank to raise it.
3. **INT4 shells + `u4 × s8` tiled SIMD GEMM (`qlinear.rs`):** On real-sized
   models (`hidden_size >= 512`), `Qwen4Runner` performs a one-shot parallel
   INT4 group-32 quantization of `lm_head`, GDN (`in_proj_qkv/z/out_proj`),
   QSA (`q/k/v/o/idx_qk`), and `shared_expert` projections at load time while
   keeping tiny routing/gating weights (`router`, `shared_expert_gate`,
   `in_proj_a/b`, Hyper-Connections) in BF16. Override via
   `CASCADIA_QWEN4_SHELL_QUANT=bf16|int4|auto` (default `auto`). Activations
   are dynamically quantized per-32-group to signed INT8 (`Q8Act`, toggle via
   `CASCADIA_QWEN4_Q8_ACT=1|0`, default `1`) and multiplied against unsigned
   4-bit nibbles 8 weight rows at a time: the packed rows are interleaved in
   registers so one 256-bit AVX-VNNI `_mm256_dpbusd_avx_epi32` (or AVX2
   `_mm256_maddubs_epi16` + `_mm256_madd_epi16`) yields 8 rows' exact int32
   group sums, then one FMA per group into 8 row accumulators. AVX-512 hosts
   use the AVX-VNNI kernel when the CPU has it, else 256-bit AVX-512-VNNI
   (`_mm256_dpbusd_epi32`), else AVX2; other hosts run the same arithmetic in
   portable scalar code. Every kernel, single-token
   or batched, gives the same bits. GDN prefill runs a
   single head-parallel recurrence pass keeping each head's `64 KiB` state
   matrix L1/L2 resident.
4. **Optional OpenVINO iGPU/NPU `lm_head` offload (`head_ov`):** On Intel
   laptops with an Arc iGPU, run `tools/export_qwen4.py --out <export-dir> --ov-head`
   (no PyTorch needed; defaults to per-row symmetric `int8`, `~485 MiB`,
   `cos = 0.99996` vs BF16) and start the last stage with
   `CASCADIA_QWEN4_OV_HEAD=1` (`CASCADIA_QWEN4_OV_HEAD_DEVICE=GPU` by default).
   On Intel Arc 140T 16GB iGPU (OV `2026.5.0.0`), the `248,320 × 2048` head
   runs in **`5.80 ms`** (`83.5 GB/s` effective, **3.8× faster** than 8T CPU)
   with automatic fallback to the CPU `QLinear` head if absent or unavailable.
   That is the head alone; inside the engine on a Core Ultra 7 258V (Arc 140V,
   8 threads) the offloaded head measured `~9.4 ms` per token against
   `8.2–8.6 ms` for the CPU int4 head with the AVX-VNNI kernel, so decode tok/s
   is the same with and without it there. The CPU head also stays loaded as the
   fallback, so the offload adds the IR's `~485 MiB` of memory.
5. **Batched prefill + distributed hybrid prefix caching:** Rank 0 runs
   `forward_layers_batch_with_tokens` (feeding prompt tokens to Layer-1 PLE and
   grouping MoE tokens by expert ID so each active `int4_bin` mmap expert is
   read once per batch), sending one `ForwardBatchPrefill` frame downstream.
   `StageStateSnapshot` preserves GDN `S_state` + `conv_buf`, PLE `conv_ring` +
   `prev1/prev2`, and QSA `k_cache`/`v_cache`/`idx_k_pool`/`idx_group_buf` for
   both `SliceHybridCache` prefix reuse and binary failover serialization.

### Other runtime knobs

- `CASCADIA_QWEN4_EXPERTS=mmap|eager`: how `int4_bin` routed experts are held.
  `mmap` keeps each expert file memory-mapped and reads it in place; `eager`
  reads and dequantizes every expert to f32 at load. Unset or any other value
  picks `mmap` when the model has more than 32 experts (the real 256-expert
  model) and `eager` otherwise (tiny test fixtures). The engine's
  `experts_mode` setting, when given, wins over the variable. `bf16_st`
  exports ignore it.
- `CASCADIA_QWEN4_PREPACK=1|0` (default `1`): at load, keep a second copy of
  every INT4 shell matrix in the layout the single-token decode kernel reads
  fastest. It costs memory (about 761 MiB for all 40 layers of
  Qwen4-35B-A3B; the load logs `qwen4 decode prepack … extra_mib=`) and
  gives the same bits as the row-major path. It is built only on x86_64
  hosts with AVX2 or a VNNI kernel and with `CASCADIA_QWEN4_Q8_ACT` on;
  `0` skips the copy and decode reads the row-major bytes.
- `CASCADIA_QWEN4_PREFIX_CACHE=<n>`: how many hybrid stage states each rank's
  `SliceHybridCache` keeps for prefix reuse (the oldest saved state is evicted
  first; restoring one does not refresh it, so rank 0's index and every rank
  evict the same one). On one machine (`--total 1`) it is on by default with
  `4` saved states (two chats whose follow-ups stay fast); in a pipeline
  (`--total` above 1, even with every rank on one machine) it is off by
  default.
  `CASCADIA_QWEN4_PREFIX_CACHE=0` turns it off. An empty value counts as
  unset (the default above); any other value that is not a whole number
  (`off`, `false`) turns the cache off and logs a warning. The engine's
  `prefix_cache_depth` setting, when given, wins over the variable. The
  `--kv-prefix-cache-size` flag is a different cache and does not change
  this one.
  To use it in a pipeline, set the same value on every rank and upgrade
  every rank together: a downstream rank that lacks a state rank 0 asks it
  to restore drops its links ("kv-prefix cache diverged from rank 0") and
  that request fails.
  States whose chat (the saved prompt, or prompt plus answer) is longer than
  65,536 tokens are not saved, on any rank: a saved state costs about 63 MB
  plus 21,120 bytes per token (about 1.35 GiB at 64k tokens, about 5.4 GiB for
  4, and briefly 5 while a new state is added before the oldest is dropped,
  about 6.7 GiB), and the cache limits how many it keeps, not their size: 4 states of
  128k tokens (about 10.6 GiB) would take nearly all of the ~12 GB a test
  box has free with the model loaded. These figures are for the whole model:
  on one machine (`--total 1`) that machine holds all of it; in a pipeline it
  is split across the ranks, each holding its own layers' share. Shorter
  chats are saved and reused as usual.
  It works the same on one machine (`--total 1`) and across several: a reused
  turn logs `kv-prefix cache HIT: prefilling suffix only` with the reused,
  prompt and suffix token counts.
  Each request saves up to 2 states, so uses up to 2 of the `n` slots: one at
  the end of the prompt and one at the end of the answer. The prompt-end state
  is the one a chat follow-up reuses: the thinking chat template ends the
  generation prompt with `<|im_start|>assistant\n<think>` but writes that turn
  into the next request's history as `<think></think>` + answer, so the next
  prompt starts with the earlier prompt but not with the earlier answer. GDN
  state cannot be rolled back to an arbitrary token, so only saved points can
  be restored. A reused state must be a strict prefix of the new prompt.
  So `n = 1` never reuses anything (the prompt-end state is saved, then the
  answer-end state evicts it), and `n` slots keep only about `n / 2`
  conversations reusable. Use `n >= 2`, and `n = 2 x` the number of
  conversations whose follow-ups should stay fast. If a cache save or a
  restore fails on the wire, rank 0 forgets every saved state (each rank may
  hold different ones), so the next turns prefill in full. On one machine a
  failed forward does the same.
  Saved states are only reused by requests of the same tenant (the task's
  `tenant`); the `n` slots are shared by all tenants. The API sends every
  request with the empty tenant today, so until it sets a real one all
  callers of a node share saved states, and a caller can tell from response
  time whether another caller recently sent the same prompt. Nodes shared by
  callers who must not learn each other's prompts should set
  `CASCADIA_QWEN4_PREFIX_CACHE=0`, since the cache is on by default on one
  machine (and on a pipeline where it was turned on).
- `CASCADIA_QWEN4_PROFILE=1`: per-token decode profiler (measurement only; off
  by default, and off for `0`/`false`/`no`/`off`). Each rank prints one
  `QWEN4_PROF` line on stderr every 64 decoded tokens and at the next request's
  reset (a prefix-cache hit restores instead of resetting, so that request
  prints no boundary line and its first window includes the previous
  request's last tokens), with ms per token and % of the layer loop (`WALL`) for PLE, HC mixes,
  GDN, QSA (projections; indexer scoring `qsa_score`; top-k group selection
  `qsa_select`; the rest of attention `qsa_sdpa`; o_proj), inject/residual,
  MoE (router, expert prefetch hints, routed
  experts, shared expert), the head (final mixer, OV head, CPU `lm_head`, with
  call counts), `QLinear` GEMV calls and expert read-ahead hints per token, and
  the OV head's cumulative stats when one is attached.
  Each batched prefill call prints one `QWEN4_PROF prefill` line with the same
  layer sections in total ms; its final head call is counted in the decode
  line (shown in the head's call count).

### The real-model default is lossy, and differs by CPU architecture

On real-sized models the defaults trade exactness for speed:

- `CASCADIA_QWEN4_SHELL_QUANT=auto` (the default) quantizes the shell
  projections and `lm_head` to INT4 at load (`hidden_size >= 512` and a
  multiple of 32); tiny
  fixtures stay BF16. Routed experts are INT4 in the `int4_bin` export itself.
- `CASCADIA_QWEN4_Q8_ACT` (default `1`, every host) also quantizes the
  activations of every INT4 matmul (shells, `lm_head`, and routed experts held
  as `mmap`) to per-32-group INT8. These INT4 x INT8 products give the same
  bits on every host (AVX-VNNI, AVX2 and the portable scalar code on arm64 or
  older x86_64 compute the same integer sums and the same FMAs in the same
  order).

To remove the INT8 activation step, set `CASCADIA_QWEN4_Q8_ACT=0` on every
rank: INT4 weights are then multiplied by f32 activations. To remove the INT4
shell loss as well, set `CASCADIA_QWEN4_SHELL_QUANT=bf16` on every rank (more
RAM, slower); the routed experts stay INT4 either way. The INT4 x f32 and BF16
paths match across architectures only to f32 rounding, not bit for bit: the
SIMD kernels (AVX2, AVX-512) and arm64's scalar loops sum those dot products
in a different order. The router, gates and Hyper-Connections stay BF16 in
every mode, so even by default the logits match across architectures only
to f32 rounding.

## Measured Performance (`Qwen/Qwen4-35B-A3B`)

| Topology | Load | Peak RAM | Pure Decode | Prefill (507 tok) | Prefill (2,761 tok NIAH) |
|---|---|---|---|---|---|
| 1-PC Intel Core Ultra 9 285H (Windows, AVX2+FMA, `8T`, AC, INT4 shells) | `7.3 s` | `13.5 GB` | `6.24–6.88 tok/s` | `17.35 tok/s` | `18.37 tok/s` (`16T`) |
| 2-PC Intel Core Ultra 9 285H (Windows, Stage 0+PLE, `8T`) + AMD Ryzen 7 255 (Linux, Stage 1 zero-PLE, AVX-512) | `3.8 s` | `8.5 GB` / `8.6 GiB` | `~3.45 tok/s` (`3.03` e2e over Wi-Fi) | `18.79 tok/s` | `20.6 tok/s` |

> **Hybrid Intel CPUs (P + E cores):** On Windows the engine pins its Rayon
> pool to the cores that share the P-cores' last-level cache and sizes the pool
> to those cores, so low-power E-core islands are left out. On a Core Ultra 7
> 258V that is the 4 P-cores: B512 decode went from `8.8` to `13.0 tok/s` with
> identical output. Setting `RAYON_NUM_THREADS` or `CASCADIA_RAYON_PIN=0` turns
> it off; other OSes and non-Intel CPUs are unchanged. The 285H rows above
> were not measured with pinning.

## OpenVINO Status

Cascadia pins the latest stable OpenVINO GenAI release (`2026.5.1.0`,
published `2026-12-10`), which does not include upstream `openvino.genai` PR
`#5139` (`qwen4_moe`, merged to `master` `2026-12-03`). Once Intel publishes a stable OpenVINO
GenAI release including `qwen4_moe`, `--engine ov-genai` already auto-detects
VLM-layout exports (`openvino_language_model.xml` -> `VLMPipeline`) and reads
`text_config.max_position_embeddings`. Note that `OpenVINO/Qwen4-35B-A3B-int4-ov`
stores its `20.8 GB` INT8 n-gram table alongside the `18.2 GB` INT4 LM
(`40.4 GB` total), whereas `--engine sparse-moe` streams the `XE4NGR1` n-gram
table directly from disk (`0 B` RAM) and splits cleanly across heterogeneous
16–32 GB machines.

## Exporting and Running

```bash
# Export from a local HF Qwen4-35B-A3B directory (reusing a pre-built XE4NGR1 table if available):
python tools/export_qwen4.py \
  --model /path/to/Qwen4-35B-A3B \
  --out /path/to/qwen4-35b-export \
  --ngram-bin /path/to/ngram_int4_had128.bin

# Export a slim Stage-1 slice (layers 20..39 + head, zero PLE files on disk):
python tools/export_qwen4.py \
  --model /path/to/Qwen4-35B-A3B \
  --out /path/to/qwen4-stage1 \
  --layers 20-39

# 2-PC pipeline (Stage 1 also safely ignores ple/ if pointed at a full export;
# pass matching --max-seq across heterogeneous RAM machines):
# Machine B (Stage 1: layers 20..40 + head, ZERO PLE files needed!):
cascadia worker --engine sparse-moe --model /path/to/qwen4-stage1 \
  --rank 1 --total 2 --listen 0.0.0.0:9100 --max-seq 262144

# Machine A (Stage 0: embed + layers 0..20 + PLE, OpenAI API on :8000):
cascadia worker --engine sparse-moe --model /path/to/qwen4-35b-export \
  --rank 0 --total 2 --next <hostB>:9100 --api 0.0.0.0:8000 --max-seq 262144
```
