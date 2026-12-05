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
   (zero upfront allocation). When `--max-seq` is omitted, `Qwen4Runner`
   automatically sizes the context cap from available host RAM up to the native
   `1,048,576` window (never artificially capped at 4K or 128K). On
   heterogeneous multi-PC pipelines where ranks have different RAM capacities,
   pass the same explicit `--max-seq` on every rank so Rank 0 enforces the
   cluster-wide limit upfront.
3. **Batched prefill + distributed hybrid prefix caching:** Rank 0 runs
   `forward_layers_batch_with_tokens` (feeding prompt tokens to Layer-1 PLE and
   grouping MoE tokens by expert ID so each active `int4_bin` mmap expert is
   read once per batch), sending one `ForwardBatchPrefill` frame downstream.
   `StageStateSnapshot` preserves GDN `S_state` + `conv_buf`, PLE `conv_ring` +
   `prev1/prev2`, and QSA `k_cache`/`v_cache`/`idx_k_pool`/`idx_group_buf` for
   both `SliceHybridCache` prefix reuse and binary failover serialization.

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
