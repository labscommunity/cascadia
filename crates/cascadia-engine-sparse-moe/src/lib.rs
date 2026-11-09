//! Sparse-MoE engine for Kimi K2.6-style models.
//!
//! Kimi K2.6 has 60 MoE layers with 384 experts each and top-8 routing.
//! Naive OV traced exports include all 384 experts as a weighted sum
//! every forward pass, which runs ~50x the compute a real sparse-routed
//! model would. This crate runs the pre-exported per-expert IRs the
//! exporter produces and dispatches only the top-k experts the router
//! actually selected.
//!
//! Model directory layout:
//!
//! ```text
//! <model_dir>/
//!     manifest.json
//!     tokenizer.json | tiktoken.model
//!     layer0/openvino_model.{xml,bin}      # embed + dense layer 0 (stateless)
//!     head/openvino_model.{xml,bin}        # final RMSNorm + lm_head
//!     shells/layer_NN/openvino_model.{xml,bin}    # MoE shell w/ KV cache
//!     experts/layer_NN/expert_XXX/openvino_model.{xml,bin}
//! ```
//!
//! Wiring per forward step (decode):
//!
//! ```text
//! h = layer0(input_ids)                              # full prefix, stateless
//! for L in 1..num_layers:
//!     attn_out, residual, shared_out, ids, weights, new_k, new_v
//!         = shell_L(h[:, -1:, :], past_k[L], past_v[L], mask, past_len)
//!     moe = sum_k( weights[k] * experts[L][ids[k]](attn_out) )
//!     h_L_out = residual + shared_out + moe
//!     past_k[L] = concat(past_k[L], new_k); past_v[L] = concat(past_v[L], new_v)
//!     h = h_L_out
//! logits = head(h[:, -1:, :])
//! next_token = argmax(logits)
//! ```
//!
//! The expert IRs are lazy-loaded on first use into an LRU cache.

mod constrained;
mod cpu_pin;
pub mod dist;
pub mod dsv4;
pub mod engine;
pub mod glm;
pub mod inkling;
#[cfg(feature = "kv_coord")]
pub mod kv_coordination;
pub mod kv_prefix_cache;
pub mod manifest;
pub mod ngram_draft;
pub mod ov_kv_cache;
#[cfg(feature = "kv_coord")]
pub mod ov_kv_coordination;
pub mod ov_moe;
pub mod qwen4;
pub mod runner;
pub mod sampling;
pub mod spec_decode;
pub mod staged;
pub mod tensors;

#[doc(hidden)]
pub use engine::{prepare_resume, ResumeSeed};

/// Size rayon's global pool when `RAYON_NUM_THREADS` is unset.
///
/// On an Intel hybrid CPU under Windows whose low-power E-cores sit on their own
/// last-level cache (e.g. Core Ultra 7 258V: 4 P-cores + a 4-core LP E island),
/// the pool is sized to the cores that share the fastest cores' cache and each
/// worker is pinned to them, so parallel regions never wait on the slow island
/// (258V Qwen4 decode: 8 threads 8.8 tok/s, 4 pinned 13.0 tok/s, identical
/// output). E-cores that share the P-cores' cache (Arrow Lake's main E-cores)
/// stay in. `CASCADIA_RAYON_PIN=0` (or `false`/`no`/`off`/empty) turns pinning
/// off; other OSes, non-Intel and non-hybrid CPUs, CPUs beyond processor group
/// 0, and a process affinity that excludes any of the fast cores never pin.
///
/// Otherwise the pool is sized to the physical cores. The row-parallel int4
/// GEMV kernels gain nothing from a core's second hyperthread and lose a lot
/// to it on macOS (Mac Pro, 28c/56t: 33 → 10 ms per Inkling MoE layer); Linux
/// is indifferent (miner, 24c/48t: 14.2 → 13.4 ms).
///
/// Called at engine load and by the bench examples; a no-op once a pool exists
/// (a host that built its own keeps it) and whenever the operator set
/// `RAYON_NUM_THREADS` (which also opts out of pinning).
pub fn init_thread_pool() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        if std::env::var_os("RAYON_NUM_THREADS").is_some() {
            return;
        }
        let pin =
            std::env::var_os("CASCADIA_RAYON_PIN").is_none() || glm::env_flag("CASCADIA_RAYON_PIN");
        match cpu_pin::decide_pin(
            pin,
            cpu_pin::is_intel(),
            cpu_pin::read_cpu_sets,
            cpu_pin::process_affinity_mask,
        ) {
            Ok(fast) => {
                let threads = fast.cores;
                let mask = fast.mask();
                if rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .start_handler(move |i| {
                        if !cpu_pin::set_current_thread_affinity(mask) {
                            tracing::warn!(
                                worker = i,
                                mask = format!("{mask:#x}"),
                                "rayon worker could not be pinned to the fast cores"
                            );
                        }
                    })
                    .build_global()
                    .is_ok()
                {
                    tracing::info!(
                        threads,
                        mask = format!("{mask:#x}"),
                        "rayon pool pinned to the fast cores"
                    );
                }
                return;
            }
            Err(cpu_pin::PinSkip::AffinityExcludes { mask, process }) => tracing::info!(
                mask = format!("{mask:#x}"),
                process = format!("{process:#x}"),
                "rayon pinning skipped: process affinity excludes the fast cores"
            ),
            Err(cpu_pin::PinSkip::AffinityUnreadable) => {
                tracing::info!("rayon pinning skipped: could not read the process affinity")
            }
            Err(
                cpu_pin::PinSkip::OffByEnv
                | cpu_pin::PinSkip::NotIntel
                | cpu_pin::PinSkip::NoFastSet,
            ) => {}
        }
        let phys = num_cpus::get_physical();
        if phys == 0 {
            return;
        }
        if rayon::ThreadPoolBuilder::new()
            .num_threads(phys)
            .build_global()
            .is_ok()
        {
            tracing::info!(threads = phys, "rayon pool sized to the physical cores");
        }
    });
}
pub use engine::{context_budget, SparseMoEBuilder, SparseMoEBuilderConfig, SparseMoEEngine};
pub use kv_prefix_cache::{KvPrefixCache, KvSnapshot, LayerKvSlice, ModelFingerprint};
pub use manifest::Manifest;
pub use ngram_draft::{Draft, DEFAULT_DRAFT_K, MAX_NGRAM, MIN_NGRAM};
pub use ov_moe::{GenStats, OvMoeError, OvMoeRunner};
pub use runner::{Runner, RunnerError, RunnerOptions};
pub use sampling::SamplingConfig;
pub use spec_decode::{count_accepted, reconcile_after_round, RoundReconcile};
