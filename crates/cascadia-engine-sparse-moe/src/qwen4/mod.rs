//! Qwen4-MoE (`qwen4_moe`, e.g. `Qwen/Qwen4-35B-A3B`) Rust shell.
//!
//! Qwen4-35B-A3B is a 40-layer hybrid architecture:
//! - 30 Gated DeltaNet (`linear_attention`) layers + 10 Qwen Sparse Attention
//!   (`full_attention` at `li % 4 == 3`, with `Hkv=2, D=256` and an MQA
//!   top-512-group sparse indexer beyond 2051 tokens, native 1,048,576 context)
//! - 4x Hyper-Connections (`4 * hidden_size = 8192`-wide residual stream)
//! - Layer-1 PLE (Per-Layer N-gram Engram, 10M x 128-dim host/NVMe table read
//!   on demand via positioned file reads — zero RAM resident overhead, and
//!   strictly confined to Stage 0 so downstream pipeline stages need zero PLE
//!   storage or token ids)
//! - 256 routed experts (top-8, `moe_intermediate_size = 512`) + 1 sigmoid-gated
//!   shared expert per layer, dispatched via `MmapExpert` (`int4_bin` fused
//!   AVX2/AVX-512 GEMV) or eager f32/bf16 for synthetic tests.
//!
//! Mirrors the `StagedRunner` + `PipelineEngine` architecture used by `dsv4`,
//! `glm5`, and `inkling`, supporting both single-node and multi-PC pipeline
//! deployments over `cascadia-transport`, batched prefill, and distributed
//! hybrid GDN + QSA + PLE prefix caching / snapshot serialization.

pub mod gdn;
pub mod hc;
pub mod loader;
pub mod math;
pub mod moe;
pub mod ple;
pub mod prof;
pub mod qlinear;
pub mod qsa;
pub mod stage;
pub mod state;
