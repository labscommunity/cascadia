//! `Qwen4Runner` — `StagedRunner` implementation for `qwen4_moe` (`Qwen4-35B-A3B`).
//!
//! Key architectural guarantees:
//! 1. **PLE-confined, QSA-aligned pipeline stage split (`qwen4_layer_split`):**
//!    Stage 0 ALWAYS owns `ple_layer_id` (Layer 1), so downstream stages
//!    `1..total-1` never load or touch the 9.8–38 GiB PLE n-gram table and
//!    never need `input_ids` over the wire. Boundaries snap to QSA full-attention
//!    blocks (multiples of 4) whenever possible for balanced GDN/QSA load.
//! 2. **Generous / max-fitting context window (`recommended_max_seq`):**
//!    Because QSA KV caches grow lazily (0 bytes upfront) and cost only
//!    ~2.1 KiB/tok per QSA layer (~10.5 KiB/tok per stage in a 2-stage split),
//!    a single-rank runner sizes context up to the model's native
//!    `max_position_embeddings` (`1,048,576`) bounded by the host memory
//!    budget. A multi-rank pipeline defaults to the same fixed window on every
//!    rank (`QWEN4_MULTI_RANK_DEFAULT_MAX_SEQ`); `--max-seq` overrides either.
//! 3. **Batched prefill + distributed hybrid prefix caching:**
//!    Rank 0 runs `forward_layers_batch_with_tokens` (passing prompt tokens to
//!    Layer-1 PLE and deduplicating MoE expert loads), sending one wire frame
//!    downstream; downstream stages run `forward_layers_batch` with `tokens = None`.

use std::path::Path;

use half::bf16;
use tracing::{info, warn};

use crate::dsv4::loader::{ExpertsMode, LoadError};
use crate::staged::StagedRunner;

use super::loader::{
    load_stage_model_with_quant, read_manifest, AttnKind, Qwen4Manifest, Qwen4StageModel,
};
use super::prof;
use super::qlinear::ShellQuant;
use super::qsa::QsaState;
use super::state::{LayerStateSnapshot, SliceHybridCache, StageStateSnapshot};

/// Floor fallback if host memory probing is unavailable on an exotic target.
pub const QWEN4_FALLBACK_MAX_SEQ: usize = 262_144;

/// Compute the contiguous layer slice `[lo, hi)` for `rank` of `total`.
///
/// Guarantees:
/// - Rank 0 always starts at layer `0` and ends at `hi > ple_layer_id` (when
///   `has_ple` is true), confining PLE strictly to Stage 0.
/// - When `num_layers` is divisible by `full_attention_interval` (4) and
///   `total <= num_layers / full_attention_interval`, split points snap to
///   block boundaries (multiples of 4) so every stage ends cleanly on a QSA
///   layer with balanced GDN/QSA compute.
/// - Every rank receives at least one layer and all ranges partition `0..num_layers`.
pub fn qwen4_layer_split(
    m: &Qwen4Manifest,
    rank: u32,
    total: u32,
) -> Result<(usize, usize), String> {
    let n = m.num_layers;
    let total = total.max(1) as usize;
    let rank = rank as usize;
    if rank >= total {
        return Err(format!("rank {rank} out of range for total {total}"));
    }
    if total == 1 {
        return Ok((0, n));
    }
    let min_stage0_end = if m.has_ple {
        (m.ple_layer_id + 1).min(n)
    } else {
        1
    };
    if n < min_stage0_end + (total - 1) {
        return Err(format!(
            "cannot split {n} layers across {total} stages while keeping PLE layer {} on rank 0",
            m.ple_layer_id
        ));
    }

    let block = m.full_attention_interval.max(1);
    let n_blocks = n / block;
    let min_s0_blocks = min_stage0_end.div_ceil(block);

    // Block-aligned split (multiples of 4 for Qwen4-35B-A3B) whenever clean.
    if n.is_multiple_of(block) && total <= n_blocks && n_blocks >= min_s0_blocks + (total - 1) {
        let mut boundaries = Vec::with_capacity(total + 1);
        boundaries.push(0usize);
        // Reserve at least `min_s0_blocks` for stage 0, then distribute remaining blocks evenly.
        let s0_even = n_blocks / total + usize::from(!n_blocks.is_multiple_of(total));
        let s0_blocks = s0_even.max(min_s0_blocks);
        boundaries.push(s0_blocks * block);
        let rem_blocks = n_blocks - s0_blocks;
        let rem_stages = total - 1;
        let mut cur = s0_blocks;
        for i in 0..rem_stages {
            let b = rem_blocks / rem_stages + usize::from(i < (rem_blocks % rem_stages));
            cur += b;
            boundaries.push(cur * block);
        }
        return Ok((boundaries[rank], boundaries[rank + 1]));
    }

    // General fallback for non-block-divisible layer counts (still keeps PLE on Stage 0).
    let mut boundaries = Vec::with_capacity(total + 1);
    boundaries.push(0usize);
    let s0_even = n / total + usize::from(!n.is_multiple_of(total));
    let s0 = s0_even.max(min_stage0_end);
    boundaries.push(s0);
    let rem = n - s0;
    let rem_stages = total - 1;
    let mut cur = s0;
    for i in 0..rem_stages {
        let l = rem / rem_stages + usize::from(i < (rem % rem_stages));
        cur += l;
        boundaries.push(cur);
    }
    Ok((boundaries[rank], boundaries[rank + 1]))
}

/// Best-effort available host RAM probe (Linux `/proc/meminfo`; returns `None`
/// on other OSes where we fall back to `QWEN4_FALLBACK_MAX_SEQ`).
fn detect_available_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Default window for a multi-rank pipeline when neither `--max-seq` nor
/// `CASCADIA_QWEN4_MAX_SEQ` is set. Rank 0 admits prompts against its own
/// `max_seq` and no frame carries it downstream, so every rank must resolve the
/// same value; sizing from each machine's own RAM would let rank 0 admit a
/// window a smaller downstream rank rejects mid-request.
pub const QWEN4_MULTI_RANK_DEFAULT_MAX_SEQ: usize = 32_768;

/// The stage's `max_seq`: explicit value, then `CASCADIA_QWEN4_MAX_SEQ`, then a
/// default (RAM-sized single-rank, fixed multi-rank), capped at the native window.
pub fn resolve_max_seq(
    m: &Qwen4Manifest,
    lo: usize,
    hi: usize,
    total: u32,
    configured: Option<usize>,
    env: Option<String>,
    available_ram: impl FnOnce() -> Option<u64>,
) -> usize {
    configured
        .filter(|&n| n > 0)
        .or_else(|| {
            env.and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| n > 0)
        })
        .unwrap_or_else(|| {
            if total > 1 {
                QWEN4_MULTI_RANK_DEFAULT_MAX_SEQ
            } else {
                recommended_max_seq(m, lo, hi, available_ram())
            }
        })
        .min(m.max_position_embeddings.max(1))
}

/// [`resolve_max_seq`] for a model not loaded yet; `None` when the manifest
/// does not load or the load would size the window from this machine's RAM.
pub(crate) fn known_max_seq(
    model_dir: &Path,
    configured: Option<usize>,
    total: u32,
) -> Option<usize> {
    let m = read_manifest(model_dir).ok()?;
    let mut ram_sized = false;
    let env = std::env::var("CASCADIA_QWEN4_MAX_SEQ").ok();
    // The layer range only counts when the RAM sizes the window.
    let max_seq = resolve_max_seq(&m, 0, m.num_layers, total, configured, env, || {
        ram_sized = true;
        None
    });
    (!ram_sized).then_some(max_seq)
}

/// Prefix-cache depth on one machine (`total == 1`) when neither the engine's
/// `prefix_cache_depth` nor `CASCADIA_QWEN4_PREFIX_CACHE` is set: two chats'
/// follow-ups stay fast (each request saves up to 2 states). A pipeline split
/// across machines (`total > 1`) defaults to 0 (off): every rank would have to
/// run a build with this default, and schedulers that budget a pipeline's
/// memory may assume the cache is off when unset.
pub const QWEN4_DEFAULT_PREFIX_CACHE_DEPTH: usize = 4;

/// Longest prefix-cache key (in tokens) rank 0 saves. A saved state costs about
/// 63 MB plus 21,120 B per token (~1.35 GiB at 64k tokens), and the cache caps
/// by count only, so longer chats are not saved.
pub const QWEN4_MAX_PREFIX_TOKENS: usize = 65_536;

/// The prefix-cache depth: `configured` (the engine's `prefix_cache_depth`),
/// then `env` (`CASCADIA_QWEN4_PREFIX_CACHE`), then the default:
/// [`QWEN4_DEFAULT_PREFIX_CACHE_DEPTH`] when `total` (the pipeline's rank
/// count) is 1, else 0. `0` turns the cache off. An empty
/// `env` counts as unset; one that is not a whole number (`off`, `false`)
/// turns the cache off, with a warning: failing open would share saved states
/// on a node whose operator meant to keep callers apart. Rank 0's index and
/// every rank's slice cache must resolve the same value.
pub fn resolve_prefix_cache_depth(
    configured: Option<u32>,
    env: Option<String>,
    total: u32,
) -> usize {
    if let Some(d) = configured {
        return d as usize;
    }
    let Some(raw) = env.filter(|s| !s.trim().is_empty()) else {
        return if total <= 1 {
            QWEN4_DEFAULT_PREFIX_CACHE_DEPTH
        } else {
            0
        };
    };
    raw.trim().parse::<usize>().unwrap_or_else(|_| {
        warn!(
            value = %raw,
            "CASCADIA_QWEN4_PREFIX_CACHE is not a whole number; the prefix cache is off"
        );
        0
    })
}

/// Compute a generous, max-fitting context window up to the model's native
/// `max_position_embeddings` (`1,048,576`) without artificially capping at 128K.
///
/// Accounts for this stage's QSA KV + indexer pool bytes/token and reserves 50%
/// of available RAM for KV growth (since QSA KV grows lazily on demand, setting
/// a high cap costs zero upfront memory).
pub fn recommended_max_seq(
    m: &Qwen4Manifest,
    lo: usize,
    hi: usize,
    available_mem_bytes: Option<u64>,
) -> usize {
    let native = m.max_position_embeddings.max(4096);
    let stage_qsa_layers = (lo..hi).filter(|&li| m.is_qsa(li)).count();
    if stage_qsa_layers == 0 {
        return native;
    }
    let per_tok = stage_qsa_layers
        * QsaState::bytes_per_token(
            m.num_key_value_heads,
            m.head_dim,
            m.indexer_head_dim,
            m.indexer_compress_ratio,
        );
    let Some(avail) = available_mem_bytes else {
        return native.min(QWEN4_FALLBACK_MAX_SEQ);
    };
    // Allow up to 50% of currently available RAM for KV cache growth.
    let budget = usize::try_from(avail / 2).unwrap_or(usize::MAX);
    let raw = budget / per_tok.max(1);
    // Round down to a clean multiple of 4096, floored at 4096 and capped at native 1M.
    let aligned = (raw / 4096) * 4096;
    aligned.clamp(4096, native)
}

pub struct Qwen4Runner {
    model: Qwen4StageModel,
    eos: Vec<u32>,
    hidden_wire: usize, // hc_count * hidden_size (8192)
    max_seq: usize,
    pos: usize,
    prefix_cache: SliceHybridCache,
    pub rank: u32,
    pub total: u32,
}

impl Qwen4Runner {
    #[allow(clippy::too_many_arguments)]
    pub fn load_staged(
        model_dir: &Path,
        configured_max_seq: Option<usize>,
        rank: u32,
        total: u32,
        layer_start: u32,
        layer_end: u32,
        experts_mode: Option<String>,
        prefix_cache_depth: Option<u32>,
    ) -> Result<Self, LoadError> {
        Self::load_staged_with_quant(
            model_dir,
            configured_max_seq,
            rank,
            total,
            layer_start,
            layer_end,
            experts_mode,
            prefix_cache_depth,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_staged_with_quant(
        model_dir: &Path,
        configured_max_seq: Option<usize>,
        rank: u32,
        total: u32,
        layer_start: u32,
        layer_end: u32,
        experts_mode: Option<String>,
        prefix_cache_depth: Option<u32>,
        shell_quant_override: Option<ShellQuant>,
    ) -> Result<Self, LoadError> {
        let m = read_manifest(model_dir)?;
        let total = total.max(1);
        let rank = rank.min(total - 1);
        if layer_start > 0 && layer_end == 0 {
            return Err(LoadError::Manifest(format!(
                "--layer-start {layer_start} requires an explicit --layer-end > {layer_start}"
            )));
        }
        let (lo, hi) = if layer_end > 0 {
            let (l, h) = (layer_start as usize, layer_end as usize);
            if rank == 0 && l != 0 {
                return Err(LoadError::Manifest(format!(
                    "explicit stage-0 range [{l}, {h}) must start at layer 0"
                )));
            }
            if rank + 1 == total && h != m.num_layers {
                return Err(LoadError::Manifest(format!(
                    "explicit last-stage range [{l}, {h}) must end at num_layers={}",
                    m.num_layers
                )));
            }
            if m.has_ple && rank == 0 && !(l <= m.ple_layer_id && m.ple_layer_id < h) {
                return Err(LoadError::Manifest(format!(
                    "explicit stage-0 range [{l}, {h}) excludes PLE layer {}; \
                     Stage 0 must include layer {} so downstream stages need zero PLE state",
                    m.ple_layer_id, m.ple_layer_id
                )));
            }
            if m.has_ple && rank > 0 && l <= m.ple_layer_id && m.ple_layer_id < h {
                return Err(LoadError::Manifest(format!(
                    "explicit stage-{rank} range [{l}, {h}) includes PLE layer {}; \
                     keep PLE layer {} on rank 0",
                    m.ple_layer_id, m.ple_layer_id
                )));
            }
            (l, h)
        } else {
            qwen4_layer_split(&m, rank, total).map_err(LoadError::Manifest)?
        };

        let is_first = rank == 0;
        let is_last = rank + 1 == total;

        let max_seq = resolve_max_seq(
            &m,
            lo,
            hi,
            total,
            configured_max_seq,
            std::env::var("CASCADIA_QWEN4_MAX_SEQ").ok(),
            detect_available_ram_bytes,
        );

        let mode = match experts_mode
            .or_else(|| std::env::var("CASCADIA_QWEN4_EXPERTS").ok())
            .as_deref()
        {
            Some("eager") => ExpertsMode::Eager,
            Some("mmap") => ExpertsMode::Mmap,
            _ if m.num_experts > 32 => ExpertsMode::Mmap,
            _ => ExpertsMode::Eager,
        };

        let cache_depth = resolve_prefix_cache_depth(
            prefix_cache_depth,
            std::env::var("CASCADIA_QWEN4_PREFIX_CACHE").ok(),
            total,
        );

        let model = load_stage_model_with_quant(
            model_dir,
            max_seq,
            lo,
            hi,
            is_first,
            is_last,
            mode,
            shell_quant_override,
        )?;
        let eos = m.eos_token_ids.iter().map(|&e| e as u32).collect();
        let hidden_wire = m.hc_count * m.hidden_size;

        let gdn_layers = model
            .layers
            .iter()
            .filter(|l| matches!(l.attn, AttnKind::Gdn(_)))
            .count();
        let qsa_layers = model.layers.len() - gdn_layers;
        info!(
            rank,
            total,
            lo,
            hi,
            gdn_layers,
            qsa_layers,
            has_ple = model.ple.is_some(),
            shell_quant = ?model.shell_quant,
            ov_head = model
                .head
                .as_ref()
                .and_then(|h| h.ov_head.as_ref())
                .map(|o| o.device())
                .unwrap_or("off"),
            max_seq,
            prefix_cache = cache_depth,
            "qwen4_moe stage loaded"
        );

        Ok(Self {
            model,
            eos,
            hidden_wire,
            max_seq,
            pos: 0,
            prefix_cache: SliceHybridCache::new(cache_depth),
            rank,
            total,
        })
    }

    /// Cumulative OV head stats for the `QWEN4_PROF` line (`None` without one).
    fn ov_head_stats(&self) -> Option<crate::inkling::ov_head::OvHeadStats> {
        self.model
            .head
            .as_ref()
            .and_then(|h| h.ov_head.as_ref())
            .map(|o| o.stats())
    }

    pub fn layer_range(&self) -> (usize, usize) {
        (self.model.lo, self.model.hi)
    }

    pub fn has_ple(&self) -> bool {
        self.model.ple.is_some()
    }

    pub fn state_bytes_used(&self) -> usize {
        let ple_b = self
            .model
            .ple
            .as_ref()
            .map_or(0, |p| p.state.conv_ring.len() * std::mem::size_of::<f32>());
        let layer_b: usize = self
            .model
            .layers
            .iter()
            .map(|l| match &l.attn {
                AttnKind::Gdn(g) => g.state.bytes_used(),
                AttnKind::Qsa(q) => q.state.bytes_used(),
            })
            .sum();
        ple_b + layer_b
    }

    /// Capture this stage's full hybrid state (PLE + GDN + QSA KV + indexer pool).
    pub fn snapshot_state(&self) -> StageStateSnapshot {
        StageStateSnapshot {
            pos: self.pos,
            ple: self.model.ple.as_ref().map(|p| p.snapshot()),
            layers: self
                .model
                .layers
                .iter()
                .map(|l| match &l.attn {
                    AttnKind::Gdn(g) => LayerStateSnapshot::Gdn(g.state.clone()),
                    AttnKind::Qsa(q) => LayerStateSnapshot::Qsa(q.state.clone()),
                })
                .collect(),
        }
    }

    /// Restore a previously captured hybrid stage state (for prefix caching or
    /// KV failover). Validates every dimension and invariant in a read-only pass
    /// before mutating any state so a rejected snapshot leaves the runner untouched.
    pub fn restore_state(&mut self, snap: &StageStateSnapshot) -> Result<(), String> {
        if snap.pos > self.max_seq {
            return Err(format!(
                "snapshot pos {} exceeds stage max_seq {}",
                snap.pos, self.max_seq
            ));
        }
        if snap.layers.len() != self.model.layers.len() {
            return Err(format!(
                "snapshot has {} layers, stage expects {}",
                snap.layers.len(),
                self.model.layers.len()
            ));
        }
        match (&self.model.ple, &snap.ple) {
            (Some(ple), Some(p)) => {
                if p.delay != ple.state.delay
                    || p.width != ple.state.width
                    || p.conv_ring.len() != ple.state.conv_ring.len()
                    || (p.delay == 0 && p.ring_pos != 0)
                    || (p.delay > 0 && p.ring_pos >= p.delay)
                {
                    return Err("snapshot PLE dimensions or ring_pos mismatch stage".into());
                }
            }
            (None, None) => {}
            _ => return Err("snapshot PLE presence disagrees with stage".into()),
        }
        for (layer, sl) in self.model.layers.iter().zip(&snap.layers) {
            match (&layer.attn, sl) {
                (AttnKind::Gdn(g), LayerStateSnapshot::Gdn(sg)) => {
                    if sg.conv_slots != g.state.conv_slots
                        || sg.qkv_dim != g.state.qkv_dim
                        || sg.hv != g.state.hv
                        || sg.dk != g.state.dk
                        || sg.dv != g.state.dv
                        || sg.conv_buf.len() != g.state.conv_buf.len()
                        || sg.s_state.len() != g.state.s_state.len()
                    {
                        return Err(format!(
                            "snapshot GDN layer {} dimensions mismatch stage",
                            layer.layer_idx
                        ));
                    }
                }
                (AttnKind::Qsa(q), LayerStateSnapshot::Qsa(sq)) => {
                    let expected_kv = sq
                        .len
                        .checked_mul(sq.hkv)
                        .and_then(|v| v.checked_mul(sq.head_dim))
                        .ok_or("snapshot QSA KV length overflow")?;
                    let expected_pool = (sq.len / sq.idx_compress.max(1))
                        .checked_mul(sq.idx_d)
                        .ok_or("snapshot QSA pool length overflow")?;
                    if sq.len != snap.pos
                        || sq.hkv != q.state.hkv
                        || sq.head_dim != q.state.head_dim
                        || sq.idx_d != q.state.idx_d
                        || sq.idx_compress != q.state.idx_compress
                        || sq.idx_compress == 0
                        || sq.idx_group_fill >= sq.idx_compress
                        || sq.idx_group_fill != sq.len % sq.idx_compress
                        || sq.k_cache.len() != expected_kv
                        || sq.v_cache.len() != expected_kv
                        || sq.idx_k_pool.len() != expected_pool
                        || sq.idx_group_buf.len() != q.state.idx_group_buf.len()
                    {
                        return Err(format!(
                            "snapshot QSA layer {} dimensions or invariants mismatch stage",
                            layer.layer_idx
                        ));
                    }
                }
                _ => return Err(format!("snapshot layer {} kind mismatch", layer.layer_idx)),
            }
        }

        // Validation passed — commit atomically.
        if let (Some(ple), Some(p)) = (&mut self.model.ple, &snap.ple) {
            ple.restore(p);
        }
        for (layer, sl) in self.model.layers.iter_mut().zip(&snap.layers) {
            match (&mut layer.attn, sl) {
                (AttnKind::Gdn(g), LayerStateSnapshot::Gdn(sg)) => g.state = sg.clone(),
                (AttnKind::Qsa(q), LayerStateSnapshot::Qsa(sq)) => q.state = sq.clone(),
                _ => unreachable!("validated above"),
            }
        }
        self.pos = snap.pos;
        Ok(())
    }

    fn forward_one_token_impl(
        &mut self,
        mut h: Vec<f32>,
        pos: usize,
        token: Option<u32>,
    ) -> Vec<f32> {
        assert_eq!(h.len(), self.hidden_wire, "qwen4 bad wire hidden length");
        assert_eq!(
            self.pos, pos,
            "qwen4 stage position desync (expected {}, got {pos})",
            self.pos
        );
        assert!(
            pos < self.max_seq,
            "qwen4 position {pos} exceeds stage max_seq {}",
            self.max_seq
        );
        let prof_on = prof::enabled();
        if prof_on {
            prof::maybe_dump(self.ov_head_stats());
            prof::note_token();
        }
        let mut t_wall = prof::start_if(prof_on);
        let mut t = prof::start_if(prof_on);
        let ple_layer_id = self.model.manifest.ple_layer_id;
        let model = &mut self.model;
        let mut layer_loop = || {
            // Decode phase on this thread (it may be a pool worker that was
            // running a prefill loop and picked this one up while waiting).
            let _phase = prof::phase_if(prof_on, false);
            for layer in &mut model.layers {
                if layer.layer_idx == ple_layer_id {
                    if let Some(ple) = model.ple.as_mut() {
                        let tok = token
                            .expect("qwen4 rank owning PLE layer requires token id during forward");
                        ple.forward_token_inplace(&mut h, tok)
                            .expect("PLE ngram table read failed");
                        prof::lap(prof::PLE, &mut t);
                    }
                }
                let (mixed_a, inj_a) = layer.attn_hc.mix(&h);
                // HC mix: its own parallel regions (`hc.rs`), none via `forward_vec`.
                prof::note_par(super::hc::HcBlock::mix_regions());
                prof::lap(prof::ATTN_MIX, &mut t);
                let attn_out = match &mut layer.attn {
                    AttnKind::Gdn(g) => {
                        let o = g.forward_token(&mixed_a);
                        prof::lap(prof::GDN, &mut t);
                        o
                    }
                    AttnKind::Qsa(q) => {
                        let o = q.forward_token(&mixed_a, pos, &model.rope);
                        // The SDPA region; the indexer scoring region (long context
                        // only) is not counted.
                        prof::note_par(1);
                        prof::lap(prof::QSA, &mut t);
                        o
                    }
                };
                layer
                    .attn_hc
                    .inject_residual(&mut h, &attn_out, inj_a.as_deref().unwrap());
                prof::lap(prof::INJECT, &mut t);

                let (mixed_m, inj_m) = layer.mlp_hc.mix(&h);
                prof::note_par(super::hc::HcBlock::mix_regions());
                prof::lap(prof::MLP_MIX, &mut t);
                let mlp_out = layer.moe.forward_token(&mixed_m);
                prof::lap(prof::MOE, &mut t);
                layer
                    .mlp_hc
                    .inject_residual(&mut h, &mlp_out, inj_m.as_deref().unwrap());
                prof::lap(prof::INJECT, &mut t);
            }
        };
        // Run the layer loop on a rayon pool worker: its serial code runs on a
        // (pinned, see `crate::init_thread_pool`) fast core, and each of the
        // ~700 parallel regions starts from inside the pool (no inject + caller
        // park per region, and this thread takes part in each one). Scheduling
        // only: every parallel region writes whole output rows, so the output
        // is unchanged.
        rayon::scope(|_| layer_loop());
        prof::lap(prof::WALL, &mut t_wall);
        self.pos += 1;
        h
    }

    fn forward_batch_impl(
        &mut self,
        mut hidden: Vec<f32>,
        base: usize,
        rows: usize,
        tokens: Option<&[u32]>,
    ) -> Vec<f32> {
        let hs = self.hidden_wire;
        assert_eq!(hidden.len(), rows * hs, "qwen4 batch: bad hidden length");
        assert_eq!(
            self.pos, base,
            "qwen4 batch position desync (expected {}, got {base})",
            self.pos
        );
        assert!(
            base.checked_add(rows)
                .is_some_and(|end| end <= self.max_seq),
            "qwen4 batch [{base}, {}+{rows}) exceeds stage max_seq {}",
            base,
            self.max_seq
        );
        if rows == 0 {
            return hidden;
        }
        if rows == 1 {
            let tok = tokens.map(|t| t[0]);
            return self.forward_one_token_impl(hidden, base, tok);
        }

        let ple_layer_id = self.model.manifest.ple_layer_id;
        let h_dim = self.model.manifest.hidden_size;
        let hc = self.model.manifest.hc_count;

        let prof_on = prof::enabled();
        // `HcBlock::mix_batch` runs `MIX_BATCH_REGIONS` parallel regions (its
        // phases over all rows), or three GEMV regions per row when a tiled
        // `CASCADIA_BF16_GEMV_ROWS` forces its per-row fallback.
        let mix_batch_regions = if crate::dsv4::math::bf16_gemv_rows_default() {
            super::hc::HcBlock::MIX_BATCH_REGIONS
        } else {
            3 * rows as u64
        };
        let model = &mut self.model;
        let mut layer_loop = || {
            // Route every lap and count on this thread to the prefill
            // instance while the loop runs; the decode window is untouched.
            let _phase = prof::phase_if(prof_on, true);
            let mut t_wall = prof::start_if(prof_on);
            let mut t = prof::start_if(prof_on);
            for layer in &mut model.layers {
                // 1. Optional Layer-1 PLE (sequential across rows for causal conv1d + ngram history)
                if layer.layer_idx == ple_layer_id {
                    if let Some(ple) = model.ple.as_mut() {
                        let toks = tokens.expect(
                            "qwen4 rank owning PLE layer requires prompt tokens for batched prefill",
                        );
                        assert_eq!(toks.len(), rows);
                        for r in 0..rows {
                            ple.forward_token_inplace(&mut hidden[r * hs..(r + 1) * hs], toks[r])
                                .expect("PLE ngram table read failed");
                        }
                        prof::lap(prof::PLE, &mut t);
                    }
                }

                // 2. Attention HC + batched GDN/QSA (tiled multi-token GEMM for projections,
                //    L2-resident head-parallel recurrence in GDN, bit-exact with per-token!)
                let (attn_inputs, attn_injs) = layer.attn_hc.mix_batch(&hidden[..rows * hs], rows);
                let attn_injs = attn_injs.expect("attention HC block has inject weights");
                prof::note_par(mix_batch_regions);
                prof::lap(prof::ATTN_MIX, &mut t);
                let attn_outs = match &mut layer.attn {
                    AttnKind::Gdn(g) => {
                        let o = g.forward_batch(&attn_inputs, rows);
                        prof::lap(prof::GDN, &mut t);
                        o
                    }
                    AttnKind::Qsa(q) => {
                        let o = q.forward_batch(&attn_inputs, base, rows, &model.rope);
                        prof::lap(prof::QSA, &mut t);
                        o
                    }
                };
                for r in 0..rows {
                    let row = &mut hidden[r * hs..(r + 1) * hs];
                    layer.attn_hc.inject_residual(
                        row,
                        &attn_outs[r * h_dim..(r + 1) * h_dim],
                        &attn_injs[r * hc..(r + 1) * hc],
                    );
                }
                prof::lap(prof::INJECT, &mut t);

                // 3. MLP HC + batched MoE (groups tokens by expert id -> 1 mmap read per active expert!)
                let (mlp_inputs, mlp_injs) = layer.mlp_hc.mix_batch(&hidden[..rows * hs], rows);
                let mlp_injs = mlp_injs.expect("MLP HC block has inject weights");
                prof::note_par(mix_batch_regions);
                prof::lap(prof::MLP_MIX, &mut t);
                let mlp_outs = layer.moe.forward_batch(&mlp_inputs, rows);
                prof::lap(prof::MOE, &mut t);
                for r in 0..rows {
                    let row = &mut hidden[r * hs..(r + 1) * hs];
                    layer.mlp_hc.inject_residual(
                        row,
                        &mlp_outs[r * h_dim..(r + 1) * h_dim],
                        &mlp_injs[r * hc..(r + 1) * hc],
                    );
                }
                prof::lap(prof::INJECT, &mut t);
            }
            prof::lap(prof::WALL, &mut t_wall);
        };
        // Same as the decode path: run the layer loop on a rayon pool worker so
        // its serial code runs on a (pinned, see `crate::init_thread_pool`) fast
        // core and each parallel region starts from inside the pool. Scheduling
        // only: every parallel region writes whole output rows, so the output is
        // unchanged.
        rayon::scope(|_| layer_loop());
        prof::dump_prefill(rows);
        self.pos += rows;
        hidden
    }
}

impl StagedRunner for Qwen4Runner {
    fn arch_name(&self) -> &'static str {
        "qwen4_moe"
    }

    fn hidden_size(&self) -> usize {
        self.hidden_wire
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn eos_token_ids(&self) -> &[u32] {
        &self.eos
    }

    fn reset(&mut self) {
        prof::dump("reset", self.ov_head_stats());
        self.pos = 0;
        if let Some(ple) = self.model.ple.as_mut() {
            ple.reset();
        }
        for layer in &mut self.model.layers {
            match &mut layer.attn {
                AttnKind::Gdn(g) => g.reset(),
                AttnKind::Qsa(q) => q.reset(),
            }
            layer.moe.prefetch_gate.forget();
        }
    }

    fn embed_token(&self, token: u32) -> Vec<f32> {
        let emb = self
            .model
            .embed
            .as_ref()
            .expect("embed_token called on non-first Qwen4 stage")
            .as_slice();
        let h = self.model.manifest.hidden_size;
        let hc = self.model.manifest.hc_count;
        let tid = token as usize;
        assert!(
            tid < self.model.manifest.vocab_size,
            "token id {tid} out of vocab"
        );
        let row = &emb[tid * h..(tid + 1) * h];
        let mut out = vec![0.0f32; hc * h];
        for c in 0..hc {
            let base = c * h;
            for d in 0..h {
                out[base + d] = bf16::from_bits(row[d]).to_f32();
            }
        }
        out
    }

    fn forward_layers(&mut self, hidden: Vec<f32>, pos: usize, token: Option<u32>) -> Vec<f32> {
        self.forward_one_token_impl(hidden, pos, token)
    }

    fn forward_layers_batch(&mut self, hidden: Vec<f32>, base: usize, rows: usize) -> Vec<f32> {
        self.forward_batch_impl(hidden, base, rows, None)
    }

    fn forward_layers_batch_with_tokens(
        &mut self,
        hidden: Vec<f32>,
        base: usize,
        rows: usize,
        tokens: Option<&[u32]>,
    ) -> Vec<f32> {
        self.forward_batch_impl(hidden, base, rows, tokens)
    }

    fn supports_batched_prefill(&self) -> bool {
        true
    }

    fn preserve_special_delimiters(&self) -> bool {
        true
    }

    fn head_logits(&self, hidden: &[f32]) -> Vec<f32> {
        let head = self
            .model
            .head
            .as_ref()
            .expect("head_logits called on non-last Qwen4 stage");
        let mut t = prof::start();
        let (final_h, _) = head.mixer.mix(hidden);
        prof::lap(prof::FINAL_MIX, &mut t);
        if let Some(ov) = head.ov_head.as_ref() {
            let ov_logits = ov.logits(&final_h);
            prof::lap(prof::OV_HEAD, &mut t);
            if let Some(logits) = ov_logits {
                return logits;
            }
        }
        let mut logits = vec![0.0f32; head.vocab_size];
        head.lm_head.forward_vec(&final_h, &mut logits, false);
        prof::lap(prof::LM_HEAD, &mut t);
        logits
    }

    fn prefix_cache_enabled(&self) -> bool {
        self.prefix_cache.enabled()
    }

    fn save_prompt_end_prefix(&self) -> bool {
        // The thinking template writes this turn into the next request's
        // history differently from what was generated, so only the prompt-end
        // state is ever a prefix of a follow-up.
        true
    }

    fn max_prefix_tokens(&self) -> Option<usize> {
        Some(QWEN4_MAX_PREFIX_TOKENS)
    }

    fn restore_prefix(&mut self, key: u64) -> Option<usize> {
        // Read the snapshot in place: a hit must NOT move it to MRU. Rank 0's
        // token index and every rank's slice cache evict in lockstep only as a
        // pure insertion-order LRU (the glm stage does the same). Taking and
        // re-inserting here moved the key on the ranks but not in the index, so
        // the two sides evicted different keys once a chat follow-up restored
        // the earlier prompt and then saved new snapshots. The cache is moved
        // out for the call because `restore_state` borrows `self` mutably.
        let cache = std::mem::replace(&mut self.prefix_cache, SliceHybridCache::new(0));
        let snap = cache.get(key);
        let restored = snap.and_then(|s| self.restore_state(s).ok().map(|()| s.pos));
        let unusable = snap.is_some() && restored.is_none();
        self.prefix_cache = cache;
        if unusable {
            // A snapshot this stage rejects is dropped, as before.
            self.prefix_cache.take(key);
        }
        if restored.is_some() {
            // A single-stage hit does not call `reset`, so start the new
            // request for the read-ahead hints here. Hints only: no output change.
            for layer in &self.model.layers {
                layer.moe.prefetch_gate.forget();
            }
        }
        restored
    }

    fn cache_prefix(&mut self, key: u64) {
        if self.prefix_cache.enabled() {
            let snap = self.snapshot_state();
            self.prefix_cache.insert(key, snap);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unset or empty: on with depth 4 on one machine, off in a pipeline split
    /// across machines. The variable still sets it (`0` turns it off) and
    /// anything that is not a whole number turns it off (fail closed); the
    /// engine's `prefix_cache_depth` wins over it.
    #[test]
    fn prefix_cache_depth_defaults_to_4_and_env_or_config_override() {
        let s = |v: &str| Some(v.to_string());
        assert_eq!(resolve_prefix_cache_depth(None, None, 1), 4);
        assert_eq!(resolve_prefix_cache_depth(None, None, 2), 0, "split: off");
        assert_eq!(resolve_prefix_cache_depth(None, s(""), 2), 0, "split: off");
        assert_eq!(resolve_prefix_cache_depth(None, s("3"), 2), 3);
        assert_eq!(resolve_prefix_cache_depth(Some(5), None, 2), 5);
        assert_eq!(resolve_prefix_cache_depth(None, s("0"), 1), 0);
        assert_eq!(resolve_prefix_cache_depth(None, s(" 2 "), 1), 2);
        assert_eq!(resolve_prefix_cache_depth(None, s("on"), 1), 0);
        assert_eq!(resolve_prefix_cache_depth(None, s("off"), 1), 0);
        assert_eq!(resolve_prefix_cache_depth(None, s("4x"), 1), 0);
        assert_eq!(resolve_prefix_cache_depth(None, s(""), 1), 4);
        assert_eq!(resolve_prefix_cache_depth(None, s("  "), 1), 4);
        assert_eq!(resolve_prefix_cache_depth(Some(6), s("2"), 1), 6);
        assert_eq!(resolve_prefix_cache_depth(Some(0), None, 1), 0);
    }

    fn qwen4_35b_manifest() -> Qwen4Manifest {
        let mut layer_types = Vec::with_capacity(40);
        for i in 0..40 {
            layer_types.push(if i % 4 == 3 {
                "full_attention".to_string()
            } else {
                "linear_attention".to_string()
            });
        }
        Qwen4Manifest {
            arch: "qwen4_moe".into(),
            num_layers: 40,
            hidden_size: 2048,
            vocab_size: 248320,
            eos_token_ids: vec![248046, 248044],
            max_position_embeddings: 1_048_576,
            hc_count: 4,
            hc_lowrank: 256,
            rms_norm_eps: 1e-6,
            full_attention_interval: 4,
            layer_types,
            linear_num_key_heads: 16,
            linear_key_head_dim: 128,
            linear_num_value_heads: 32,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            indexer_n_heads: 4,
            indexer_kv_heads: 1,
            indexer_head_dim: 128,
            indexer_budget: 2048,
            indexer_compress_ratio: 4,
            num_experts: 256,
            num_experts_per_tok: 8,
            moe_intermediate_size: 512,
            shared_expert_intermediate_size: 512,
            experts_format: "int4_bin".into(),
            ple_layer_id: 1,
            ple_embed_dim: 2048,
            ple_conv_kernel_size: 4,
            ple_conv_dilation: 3,
            ngram_size: 3,
            heads_per_ngram: 8,
            has_ple: true,
        }
    }

    #[test]
    fn stage_split_keeps_ple_on_stage0_and_aligns_qsa_blocks() {
        let m = qwen4_35b_manifest();
        // 2 stages: [0, 20), [20, 40)
        assert_eq!(qwen4_layer_split(&m, 0, 2).unwrap(), (0, 20));
        assert_eq!(qwen4_layer_split(&m, 1, 2).unwrap(), (20, 40));

        // 3 stages: [0, 16), [16, 28), [28, 40) (all multiples of 4, PLE L1 on rank 0)
        let s3: Vec<_> = (0..3)
            .map(|r| qwen4_layer_split(&m, r, 3).unwrap())
            .collect();
        assert_eq!(s3, vec![(0, 16), (16, 28), (28, 40)]);

        // 4 stages: [0, 12), [12, 24), [24, 32), [32, 40) or even 10-block split
        let s4: Vec<_> = (0..4)
            .map(|r| qwen4_layer_split(&m, r, 4).unwrap())
            .collect();
        assert_eq!(s4[0].0, 0);
        assert!(s4[0].1 > m.ple_layer_id);
        assert_eq!(s4.last().unwrap().1, 40);
        for w in s4.windows(2) {
            assert_eq!(w[0].1, w[1].0);
            assert_eq!(w[0].1 % 4, 0);
        }

        // Extreme 20 stages (not block-divisible): rank 0 STILL owns layers 0..2 (includes PLE L1!)
        let s20_0 = qwen4_layer_split(&m, 0, 20).unwrap();
        assert_eq!(s20_0, (0, 2));
    }

    #[test]
    fn multi_rank_max_seq_is_the_same_on_every_rank_regardless_of_ram() {
        let m = qwen4_35b_manifest();
        // Two ranks with very different RAM resolve the same window by default.
        let big = resolve_max_seq(&m, 0, 20, 2, None, None, || Some(24 << 30));
        let small = resolve_max_seq(&m, 20, 40, 2, None, None, || None);
        assert_eq!(big, QWEN4_MULTI_RANK_DEFAULT_MAX_SEQ);
        assert_eq!(small, QWEN4_MULTI_RANK_DEFAULT_MAX_SEQ);
        // Explicit value wins over env, env wins over the default; all capped at native.
        assert_eq!(
            resolve_max_seq(&m, 0, 20, 2, Some(65_536), Some("8192".into()), || None),
            65_536
        );
        assert_eq!(
            resolve_max_seq(&m, 0, 20, 2, None, Some("8192".into()), || None),
            8192
        );
        assert_eq!(
            resolve_max_seq(&m, 0, 20, 2, Some(4_000_000), None, || None),
            1_048_576
        );
        // Single rank keeps the RAM-sized window.
        assert_eq!(
            resolve_max_seq(&m, 0, 40, 1, None, None, || Some(48 << 30)),
            1_048_576
        );
    }

    #[test]
    fn recommended_max_seq_scales_past_128k_up_to_1m_native() {
        let m = qwen4_35b_manifest();
        // 2-stage split (5 QSA layers = 10,560 B/tok):
        // With 24 GiB available RAM -> budget 12 GiB -> >1M tokens -> hits full native 1,048,576!
        let ctx_32g = recommended_max_seq(&m, 0, 20, Some(24 * 1024 * 1024 * 1024));
        assert_eq!(ctx_32g, 1_048_576);

        // With 10 GiB available RAM -> budget 5 GiB / 10,560 B -> ~508K tokens (> 128K, no artificial cap!)
        let ctx_16g = recommended_max_seq(&m, 0, 20, Some(10 * 1024 * 1024 * 1024));
        assert!(ctx_16g >= 450_000, "expected >= 450K, got {ctx_16g}");
        assert!(ctx_16g <= 1_048_576);
    }

    /// A one-stage runner with one tiny GDN layer and a slice cache of `cap`
    /// entries. It has no expert weights: the tests below only restore state
    /// and read the prefetch gate, and do not run a forward pass.
    fn tiny_runner(cap: usize) -> Qwen4Runner {
        use super::super::gdn::{GdnLayer, GdnWeights};
        use super::super::hc::HcBlock;
        use super::super::loader::Qwen4Layer;
        use super::super::math::RopeCache;
        use super::super::moe::{PrefetchGate, Qwen4Moe};
        use super::super::qlinear::QLinear;

        let (hidden, n_exp) = (4, 8);
        let lin =
            |o: usize, i: usize| QLinear::from_bf16_vec(vec![0; o * i], o, i, ShellQuant::Bf16);
        let hc = || HcBlock {
            hc_norm: vec![1.0; hidden],
            down: vec![0; hidden],
            up: vec![0; hidden],
            inject: None,
            hc_count: 1,
            hidden_size: hidden,
            lowrank: 1,
            eps: 1e-6,
        };
        let gdn = GdnWeights {
            in_proj_qkv: lin(3 * 2, hidden),
            in_proj_z: lin(2, hidden),
            in_proj_a: lin(1, hidden),
            in_proj_b: lin(1, hidden),
            conv1d_w: vec![0.0; 3 * 2 * 2],
            a_log: vec![0.0],
            dt_bias: vec![0.0],
            norm: vec![1.0; 2],
            out_proj: lin(hidden, 2),
            hidden_size: hidden,
            hk: 1,
            dk: 2,
            hv: 1,
            dv: 2,
            conv_k: 2,
            eps: 1e-6,
        };
        let moe = Qwen4Moe {
            router: lin(n_exp, hidden),
            shared_expert_gate: vec![0; hidden],
            shared_wg: lin(1, hidden),
            shared_wu: lin(1, hidden),
            shared_wd: lin(hidden, 1),
            experts: Vec::new(),
            hidden_size: hidden,
            moe_inter: 1,
            shared_inter: 1,
            top_k: 1,
            prefetch_gate: PrefetchGate::new(n_exp),
        };
        let layer = Qwen4Layer {
            layer_idx: 0,
            attn_hc: hc(),
            attn: AttnKind::Gdn(GdnLayer::new(gdn)),
            mlp_hc: hc(),
            moe,
        };
        Qwen4Runner {
            model: Qwen4StageModel {
                manifest: qwen4_35b_manifest(),
                lo: 0,
                hi: 1,
                shell_quant: ShellQuant::Bf16,
                embed: None,
                ple: None,
                layers: vec![layer],
                head: None,
                rope: RopeCache::new(16, 2, 10_000.0),
            },
            eos: Vec::new(),
            hidden_wire: hidden,
            max_seq: 16,
            pos: 0,
            prefix_cache: SliceHybridCache::new(cap),
            rank: 0,
            total: 1,
        }
    }

    /// A single-stage prefix-cache hit restores the snapshot and does not call
    /// `reset`. The restore must still start a new request for the prefetch
    /// gate, so decode hints an expert that the earlier request hinted.
    #[test]
    fn restore_prefix_hit_forgets_prefetch_hints() {
        let mut r = tiny_runner(2);
        r.cache_prefix(0xA);
        let hint = |r: &Qwen4Runner| r.model.layers[0].moe.prefetch_gate.should_hint(3);
        // The earlier request hinted expert 3.
        assert!(hint(&r));
        assert!(!hint(&r));
        assert_eq!(r.restore_prefix(0xA), Some(0));
        assert!(hint(&r), "a restored request must hint expert 3 again");
    }

    /// A hit must not move the key to most-recently-used: every rank and the
    /// rank-0 token index evict in insertion order, so they drop the same key.
    #[test]
    fn restore_prefix_does_not_refresh_the_lru_order() {
        let mut r = tiny_runner(2);
        r.cache_prefix(0xA);
        r.cache_prefix(0xB);
        assert_eq!(r.restore_prefix(0xA), Some(0));
        r.cache_prefix(0xC);
        assert!(r.prefix_cache.get(0xA).is_none(), "A is the oldest entry");
        assert!(r.prefix_cache.get(0xB).is_some());
        assert!(r.prefix_cache.get(0xC).is_some());
    }

    /// A snapshot that `restore_state` rejects is removed from the cache.
    #[test]
    fn restore_prefix_drops_a_rejected_snapshot() {
        let mut r = tiny_runner(2);
        let bad = StageStateSnapshot {
            pos: 0,
            ple: None,
            layers: Vec::new(),
        };
        r.prefix_cache.insert(0xA, bad);
        r.cache_prefix(0xB);
        assert_eq!(r.restore_prefix(0xA), None);
        assert!(r.prefix_cache.get(0xA).is_none(), "rejected entry removed");
        assert_eq!(r.restore_prefix(0xB), Some(0), "other entries stay");
    }
}
