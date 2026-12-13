//! Qwen4-35B-A3B MoE block: 256 routed experts (top-8 softmax + renorm) +
//! 1 sigmoid-gated shared expert.
//!
//! Routed `MmapExpert` files stay memory-mapped on disk (~4.5 bits/param).
//! Both single-token decode and batched prefill run through `qlinear::int4_gemv_raw`
//! / `int4_gemm_raw` (`u4 x s8` by default: AVX-VNNI / AVX-512-VNNI / AVX2 /
//! scalar, all bit-identical; AVX-512 `u4 x f32` only with
//! `CASCADIA_QWEN4_Q8_ACT=0`) so:
//! - Batched prefill groups tokens by expert id and runs tiled multi-token GEMM
//!   directly over each active expert's mmap bytes (reading each expert ONCE for
//!   the whole batch instead of once per token hit).
//! - Single-token decode and batched prefill are 100% **bit-exact**.
//! - Shared expert projections use `QLinear` (INT4 group-32 on real models,
//!   BF16 on tiny fixtures), while the tiny router and `shared_expert_gate`
//!   stay BF16 to preserve exact routing decisions.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::dsv4::expert_mmap::MmapExpert;
use crate::dsv4::math::{dot_bf16w, to_bf16};
use crate::glm::ffn::{swiglu, swiglu_f32w};

use super::math::{sigmoid, Bf16Lut};
use super::prof;
use super::qlinear::{
    int4_gemm_raw, int4_gemm_raw_q8rows, q8_path_active, Int4Act, Q8Rows, QLinear, INT4_GROUP_SIZE,
};

#[inline]
fn ffn_silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// [`ffn_silu`] as an exact table over bf16 inputs (built on first use).
/// A separate table from `math::silu_lut`: `x / (1 + exp(-x))` and
/// `x * sigmoid(x)` can round differently.
fn ffn_silu_lut() -> &'static Bf16Lut {
    static T: std::sync::OnceLock<Bf16Lut> = std::sync::OnceLock::new();
    T.get_or_init(|| Bf16Lut::build(ffn_silu))
}

/// SwiGLU combine `gate[i] = ffn_silu(gate[i]) * up[i]`. `gate` is a gate
/// projection's output rounded to bf16 (every caller projects with
/// `round_bf16 = true`), so `ffn_silu` comes from its exact table.
#[inline]
fn swiglu_combine(gate: &mut [f32], up: &[f32]) {
    let silu = ffn_silu_lut();
    for (g, &u) in gate.iter_mut().zip(up) {
        *g = silu.get(*g) * u;
    }
}

#[inline]
fn int4_section_bytes(out_dim: usize, in_dim: usize) -> (usize, usize) {
    let packed = out_dim * in_dim / 2;
    let scales = out_dim * (in_dim / INT4_GROUP_SIZE) * 2;
    (packed, scales)
}

/// Packed + scale sections of one `int4_bin` expert: w1 (gate) and w3 (up)
/// `[inter, hidden]`, w2 (down) `[hidden, inter]`.
struct MmapSections<'a> {
    w1_p: &'a [u8],
    w1_s: &'a [u8],
    w3_p: &'a [u8],
    w3_s: &'a [u8],
    w2_p: &'a [u8],
    w2_s: &'a [u8],
}

fn mmap_sections<'a>(
    m: &'a MmapExpert,
    hidden: usize,
    inter: usize,
    who: &str,
) -> MmapSections<'a> {
    assert_eq!(m.dim(), hidden, "{who}: MmapExpert dim mismatch");
    assert_eq!(m.inter, inter, "{who}: MmapExpert inter mismatch");
    assert!(
        hidden > 0 && hidden.is_multiple_of(INT4_GROUP_SIZE),
        "{who}: hidden={hidden} must be > 0 and multiple of {INT4_GROUP_SIZE}"
    );
    assert!(
        inter > 0 && inter.is_multiple_of(INT4_GROUP_SIZE),
        "{who}: inter={inter} must be > 0 and multiple of {INT4_GROUP_SIZE}"
    );
    let data = m.raw_bytes();
    let (w1_p_len, w1_s_len) = int4_section_bytes(inter, hidden);
    let sec13 = w1_p_len + w1_s_len;
    let w2_off = 2 * sec13;
    let (w2_p_len, w2_s_len) = int4_section_bytes(hidden, inter);
    assert!(
        data.len() >= w2_off + w2_p_len + w2_s_len,
        "{who}: expert bin too small ({} < {})",
        data.len(),
        w2_off + w2_p_len + w2_s_len
    );
    MmapSections {
        w1_p: &data[0..w1_p_len],
        w1_s: &data[w1_p_len..sec13],
        w3_p: &data[sec13..sec13 + w1_p_len],
        w3_s: &data[sec13 + w1_p_len..2 * sec13],
        w2_p: &data[w2_off..w2_off + w2_p_len],
        w2_s: &data[w2_off + w2_p_len..w2_off + w2_p_len + w2_s_len],
    }
}

fn swiglu_mmap_batch(
    m: &MmapExpert,
    xs: &[f32],
    rows: usize,
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let w = mmap_sections(m, hidden, inter, "swiglu_mmap_batch");

    let mut gate = vec![0.0f32; rows * inter];
    int4_gemm_raw(w.w1_p, w.w1_s, inter, hidden, xs, rows, &mut gate, true);
    let mut up = vec![0.0f32; rows * inter];
    int4_gemm_raw(w.w3_p, w.w3_s, inter, hidden, xs, rows, &mut up, true);
    swiglu_combine(&mut gate, &up);
    let mut out = vec![0.0f32; rows * hidden];
    int4_gemm_raw(w.w2_p, w.w2_s, hidden, inter, &gate, rows, &mut out, true);
    out
}

/// [`swiglu_mmap_batch`] on the rows `hit_rows` of a layer's tokens, with the
/// gate and up projections reading those rows' Q8 quantization from `q8`
/// (quantized once per layer) instead of quantizing the gathered rows again
/// for each projection. Bit-identical to `swiglu_mmap_batch` on the gathered
/// f32 rows (see [`int4_gemm_raw_q8rows`]); the down projection's input is
/// this expert's own SwiGLU output and goes through `int4_gemm_raw` as before.
/// Only valid when [`q8_path_active`].
fn swiglu_mmap_batch_q8(
    m: &MmapExpert,
    q8: &Q8Rows,
    hit_rows: &[usize],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let w = mmap_sections(m, hidden, inter, "swiglu_mmap_batch_q8");
    let rows = hit_rows.len();

    let mut gate = vec![0.0f32; rows * inter];
    int4_gemm_raw_q8rows(w.w1_p, w.w1_s, inter, hidden, q8, hit_rows, &mut gate, true);
    let mut up = vec![0.0f32; rows * inter];
    int4_gemm_raw_q8rows(w.w3_p, w.w3_s, inter, hidden, q8, hit_rows, &mut up, true);
    swiglu_combine(&mut gate, &up);
    let mut out = vec![0.0f32; rows * hidden];
    int4_gemm_raw(w.w2_p, w.w2_s, hidden, inter, &gate, rows, &mut out, true);
    out
}

/// Rows per rayon task in [`swiglu_mmap_token_fused`]. `hidden` and `inter`
/// are multiples of 32 (asserted), so no task straddles two matrices.
const FUSED_ROW_CHUNK: usize = 32;

/// Single-token SwiGLU over several `int4_bin` experts at once: ONE rayon
/// region for every expert's gate and up rows, one for the experts' SwiGLU
/// combine and activation preparation, then ONE for every expert's down rows
/// (instead of three `int4_gemv_raw` regions per expert). Returns
/// `[n_experts * hidden]`, expert `i`'s output at `i * hidden`.
///
/// Bit-identical to `swiglu_mmap_batch(m, x, 1, ..)` per expert: each output
/// row is computed by the same [`Int4Act::rows`] that `int4_gemv_raw` uses,
/// from the same prepared activation (Q8 tile or f32 slice, same ISA), and the
/// SwiGLU combine is the same elementwise expression. Only the scheduling of
/// independent rows (and of independent experts' combine and activation
/// preparation, see [`swiglu_down_acts`]) across threads changes.
fn swiglu_mmap_token_fused(
    experts: &[&MmapExpert],
    x: &[f32],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    swiglu_mmap_token_fused_with(experts, x, hidden, inter, swiglu_down_acts)
}

/// [`swiglu_mmap_token_fused`] with the step between the two row regions
/// (SwiGLU combine and down-projection activations) given, so tests and the
/// benchmark can run the former serial step in its place.
fn swiglu_mmap_token_fused_with(
    experts: &[&MmapExpert],
    x: &[f32],
    hidden: usize,
    inter: usize,
    middle: for<'a> fn(&'a mut [f32], usize) -> Vec<Int4Act<'a>>,
) -> Vec<f32> {
    let n = experts.len();
    let secs: Vec<MmapSections<'_>> = experts
        .iter()
        .map(|m| mmap_sections(m, hidden, inter, "swiglu_mmap_token_fused"))
        .collect();
    assert!(hidden.is_multiple_of(FUSED_ROW_CHUNK) && inter.is_multiple_of(FUSED_ROW_CHUNK));
    assert_eq!(x.len(), hidden);

    // Region 1: gate and up rows of every expert. Layout `[expert][gate|up][inter]`.
    let ps1 = hidden / 2;
    let ss1 = (hidden / INT4_GROUP_SIZE) * 2;
    let x_act = Int4Act::prepare(x, hidden);
    let mut gu = vec![0.0f32; n * 2 * inter];
    gu.par_chunks_mut(FUSED_ROW_CHUNK)
        .enumerate()
        .for_each(|(ci, out)| {
            let base = ci * FUSED_ROW_CHUNK;
            let e = base / (2 * inter);
            let within = base % (2 * inter);
            let (p, s) = if within < inter {
                (secs[e].w1_p, secs[e].w1_s)
            } else {
                (secs[e].w3_p, secs[e].w3_s)
            };
            let r0 = within % inter;
            let r1 = r0 + out.len();
            x_act.rows(&p[r0 * ps1..r1 * ps1], &s[r0 * ss1..r1 * ss1], true, out);
        });

    let h_acts = middle(&mut gu, inter);
    debug_assert_eq!(h_acts.len(), n);

    // Region 2: down rows of every expert. Layout `[expert][hidden]`.
    let ps2 = inter / 2;
    let ss2 = (inter / INT4_GROUP_SIZE) * 2;
    let mut out = vec![0.0f32; n * hidden];
    out.par_chunks_mut(FUSED_ROW_CHUNK)
        .enumerate()
        .for_each(|(ci, dst)| {
            let base = ci * FUSED_ROW_CHUNK;
            let e = base / hidden;
            let r0 = base % hidden;
            let (p, s) = (secs[e].w2_p, secs[e].w2_s);
            let r1 = r0 + dst.len();
            h_acts[e].rows(&p[r0 * ps2..r1 * ps2], &s[r0 * ss2..r1 * ss2], true, dst);
        });
    out
}

/// The step between [`swiglu_mmap_token_fused`]'s two row regions: for each
/// expert's `[gate|up]` block of `gu` (`2 * inter` values), the SwiGLU combine
/// into the gate half, exactly as `swiglu_mmap_batch`, then that half's
/// down-projection activation ([`Int4Act::prepare`]). One rayon task per
/// expert, so the pool's other threads no longer wait on one thread doing
/// every expert in turn.
///
/// Bit-identical to doing the experts one after another: each task reads and
/// writes only its own expert's block, runs the same per-value combine and
/// the same per-group quantization in the same order within that block, and
/// the activations come back in expert order (`collect` on an indexed
/// iterator). No value depends on another expert's data or on the schedule.
fn swiglu_down_acts(gu: &mut [f32], inter: usize) -> Vec<Int4Act<'_>> {
    swiglu_down_acts_with(gu, inter, |h| Int4Act::prepare(h, inter))
}

/// [`swiglu_down_acts`] with the activation preparation given (tests force
/// the Q8 path on or off).
fn swiglu_down_acts_with<'a, P>(gu: &'a mut [f32], inter: usize, prepare: P) -> Vec<Int4Act<'a>>
where
    P: Fn(&'a [f32]) -> Int4Act<'a> + Sync,
{
    assert!(gu.len().is_multiple_of(2 * inter));
    gu.par_chunks_mut(2 * inter)
        .map(|block| {
            let (gate, up) = block.split_at_mut(inter);
            swiglu_combine(gate, up);
            let gate: &'a [f32] = gate;
            prepare(gate)
        })
        .collect()
}

pub enum Qwen4Expert {
    Bf16 {
        wg: Vec<u16>, // [inter, hidden]
        wu: Vec<u16>, // [inter, hidden]
        wd: Vec<u16>, // [hidden, inter]
    },
    EagerF32 {
        wg: Vec<f32>,
        wu: Vec<f32>,
        wd: Vec<f32>,
    },
    Mmap(MmapExpert),
}

impl Qwen4Expert {
    pub fn forward(&self, x: &[f32], hidden: usize, inter: usize) -> Vec<f32> {
        match self {
            Self::Bf16 { wg, wu, wd } => swiglu(x, wg, wu, wd, hidden, inter),
            Self::EagerF32 { wg, wu, wd } => swiglu_f32w(x, wg, wu, wd, hidden, inter),
            Self::Mmap(m) => swiglu_mmap_batch(m, x, 1, hidden, inter),
        }
    }

    pub fn forward_batch(&self, xs: &[f32], rows: usize, hidden: usize, inter: usize) -> Vec<f32> {
        if rows == 1 {
            return self.forward(xs, hidden, inter);
        }
        match self {
            Self::Mmap(m) => swiglu_mmap_batch(m, xs, rows, hidden, inter),
            Self::Bf16 { .. } | Self::EagerF32 { .. } => {
                let mut out = vec![0.0f32; rows * hidden];
                for r in 0..rows {
                    let y = self.forward(&xs[r * hidden..(r + 1) * hidden], hidden, inter);
                    out[r * hidden..(r + 1) * hidden].copy_from_slice(&y);
                }
                out
            }
        }
    }

    /// Ask the OS to read an mmap-backed expert ahead. Returns whether a hint
    /// was sent (eager experts are already in memory and send none).
    pub fn prefetch(&self) -> bool {
        if let Self::Mmap(m) = self {
            m.prefetch();
            true
        } else {
            false
        }
    }
}

/// Decode tokens before a routed expert's read-ahead hint is repeated.
///
/// The hint (`PrefetchVirtualMemory` / `madvise(WILLNEED)` over the whole
/// expert file) costs ~90 µs per call even when the pages are already in
/// RAM; hinting all 8 experts of all 40 layers on every token cost ~30 ms of
/// a ~132 ms decode token on an Intel Core Ultra 7 258V. Repeating it only
/// for an expert not hinted in this many tokens keeps the read-ahead for
/// first use and for rarely used experts (the ones most likely to have been
/// dropped from RAM) while skipping it for the hot ones.
pub const REHINT_AFTER_TOKENS: u64 = 64;

/// Per-layer throttle for routed-expert read-ahead hints (see
/// [`REHINT_AFTER_TOKENS`]). Only decides *whether* to hint; it never changes
/// what is computed.
pub struct PrefetchGate {
    /// Decode tokens seen by this layer's MoE so far.
    tick: AtomicU64,
    /// Per expert: the tick of its last hint (0 = never hinted).
    last: Vec<AtomicU64>,
}

impl PrefetchGate {
    pub fn new(num_experts: usize) -> Self {
        Self {
            tick: AtomicU64::new(0),
            last: (0..num_experts).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Advance one decode token and return its tick (1-based).
    fn next_tick(&self) -> u64 {
        self.tick.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// The current tick (the last decode token seen; 0 before any).
    fn now(&self) -> u64 {
        self.tick.load(Ordering::Relaxed)
    }

    /// Whether expert `eid` should be hinted at `tick`: never hinted, or last
    /// hinted at least [`REHINT_AFTER_TOKENS`] ticks ago. Records the hint.
    fn should_hint(&self, eid: usize, tick: u64) -> bool {
        let last = self.last[eid].load(Ordering::Relaxed);
        if last != 0 && tick.saturating_sub(last) < REHINT_AFTER_TOKENS {
            return false;
        }
        self.last[eid].store(tick.max(1), Ordering::Relaxed);
        true
    }

    /// Record that expert `eid` was hinted outside decode (prefill).
    fn mark(&self, eid: usize) {
        self.last[eid].store(self.now().max(1), Ordering::Relaxed);
    }

    /// Forget every hint, so each expert is hinted again on its first use.
    /// Called at the start of each request: while the server sat idle, the OS
    /// may have dropped expert pages that were hinted just before.
    pub fn forget(&self) {
        for last in &self.last {
            last.store(0, Ordering::Relaxed);
        }
    }
}

pub struct Qwen4Moe {
    pub router: QLinear,              // [num_experts, hidden] (kept bf16)
    pub shared_expert_gate: Vec<u16>, // [hidden] bf16 (1 x hidden)
    pub shared_wg: QLinear,           // [shared_inter, hidden]
    pub shared_wu: QLinear,           // [shared_inter, hidden]
    pub shared_wd: QLinear,           // [hidden, shared_inter]
    pub experts: Vec<Qwen4Expert>,    // [num_experts]
    pub hidden_size: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    pub top_k: usize,
    /// Throttles the per-token expert read-ahead hints in decode.
    pub prefetch_gate: PrefetchGate,
}

impl Qwen4Moe {
    fn route_from_logits(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        let n = logits.len();
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = vec![0.0f32; n];
        let mut sum = 0.0f32;
        for i in 0..n {
            let e = (logits[i] - max_l).exp();
            probs[i] = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum;
        for p in probs.iter_mut() {
            *p *= inv_sum;
        }

        let mut indexed: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        indexed.truncate(self.top_k);

        let top_sum: f32 = indexed.iter().map(|&(_, w)| w).sum();
        let inv_top = if top_sum > 0.0 { 1.0 / top_sum } else { 0.0 };
        for (_, w) in indexed.iter_mut() {
            *w = to_bf16(*w * inv_top);
        }
        indexed
    }

    /// Softmax routing + top-k selection + renormalization (f32 softmax,
    /// stable tie-break by lower expert id, weights rounded to bf16).
    pub fn route(&self, x: &[f32]) -> Vec<(usize, f32)> {
        let n = self.experts.len();
        let mut logits = vec![0.0f32; n];
        self.router.forward_vec(x, &mut logits, false);
        self.route_from_logits(&logits)
    }

    fn shared_forward(&self, x: &[f32]) -> Vec<f32> {
        let mut g = vec![0.0f32; self.shared_inter];
        self.shared_wg.forward_vec(x, &mut g, true);
        let mut u = vec![0.0f32; self.shared_inter];
        self.shared_wu.forward_vec(x, &mut u, true);
        swiglu_combine(&mut g, &u);
        let mut sh = vec![0.0f32; self.hidden_size];
        self.shared_wd.forward_vec(&g, &mut sh, true);
        let gate = sigmoid(to_bf16(dot_bf16w(&self.shared_expert_gate, x)));
        for v in sh.iter_mut() {
            *v = to_bf16(*v * gate);
        }
        sh
    }

    fn shared_forward_batch(&self, xs: &[f32], rows: usize) -> Vec<f32> {
        let h = self.hidden_size;
        let si = self.shared_inter;
        let mut g = vec![0.0f32; rows * si];
        self.shared_wg.forward_batch(xs, rows, &mut g, true);
        let mut u = vec![0.0f32; rows * si];
        self.shared_wu.forward_batch(xs, rows, &mut u, true);
        swiglu_combine(&mut g, &u);
        let mut sh = vec![0.0f32; rows * h];
        self.shared_wd.forward_batch(&g, rows, &mut sh, true);
        for r in 0..rows {
            let xr = &xs[r * h..(r + 1) * h];
            let gate = sigmoid(to_bf16(dot_bf16w(&self.shared_expert_gate, xr)));
            for v in &mut sh[r * h..(r + 1) * h] {
                *v = to_bf16(*v * gate);
            }
        }
        sh
    }

    /// Weighted sum of the routed experts' outputs for one token. `selected`
    /// must be sorted by ascending expert id; outputs are accumulated in that
    /// order. When every selected expert is an `int4_bin` mmap expert, all of
    /// them run in three rayon regions ([`swiglu_mmap_token_fused`]); otherwise
    /// each expert runs on its own. Both are bit-identical.
    fn routed_token(&self, x: &[f32], selected: &[(usize, f32)]) -> Vec<f32> {
        let h = self.hidden_size;
        let mut out = vec![0.0f32; h];
        let mmaps: Option<Vec<&MmapExpert>> = selected
            .iter()
            .map(|&(eid, _)| match &self.experts[eid] {
                Qwen4Expert::Mmap(m) => Some(m),
                _ => None,
            })
            .collect();
        match mmaps {
            Some(ms) if !ms.is_empty() => {
                let ys = swiglu_mmap_token_fused(&ms, x, h, self.moe_inter);
                prof::note_par(3);
                for (i, &(_, weight)) in selected.iter().enumerate() {
                    let y = &ys[i * h..(i + 1) * h];
                    for d in 0..h {
                        out[d] += y[d] * weight;
                    }
                }
            }
            _ => {
                for &(eid, weight) in selected {
                    let y = self.experts[eid].forward(x, h, self.moe_inter);
                    for d in 0..h {
                        out[d] += y[d] * weight;
                    }
                }
            }
        }
        out
    }

    pub fn forward_token(&self, x: &[f32]) -> Vec<f32> {
        let mut t = prof::start();
        let mut selected = self.route(x);
        // Sort by ascending expert id and accumulate in f32 so single-token
        // decode is bit-for-bit identical to `forward_batch`.
        selected.sort_unstable_by_key(|&(eid, _)| eid);
        prof::lap(prof::ROUTER, &mut t);
        let tick = self.prefetch_gate.next_tick();
        let mut hinted = 0u64;
        for &(eid, _) in &selected {
            if self.prefetch_gate.should_hint(eid, tick) && self.experts[eid].prefetch() {
                hinted += 1;
            }
        }
        prof::note_hints(hinted);
        prof::lap(prof::PREFETCH, &mut t);
        let mut out = self.routed_token(x, &selected);
        prof::lap(prof::EXPERTS, &mut t);
        let sh = self.shared_forward(x);
        prof::lap(prof::SHARED, &mut t);
        for d in 0..self.hidden_size {
            out[d] = to_bf16(to_bf16(out[d]) + sh[d]);
        }
        out
    }

    /// Batched MoE forward for prefill: groups tokens by expert id and runs
    /// tiled multi-token GEMM over each active expert + the shared expert so
    /// every weight matrix is read ONCE per token tile. Bit-exact with calling
    /// `forward_token` per row.
    ///
    /// The active experts run in parallel with each other (one rayon task per
    /// expert), and the shared expert runs alongside them (`rayon::join`).
    /// Every kernel writes whole output rows with no parallel float
    /// reduction, so each expert's output does not depend on scheduling; the
    /// weighted sum into `out` is then done serially in the old order
    /// (expert id ascending, hits in row order), so the result is bit for bit
    /// the serial loop's. Cost: every active expert's output is held at once,
    /// about `rows * top_k * hidden * 4` bytes (547 rows, top-8, hidden 2048:
    /// ~36 MB) on top of the inputs gathered per expert.
    pub fn forward_batch(&self, xs: &[f32], rows: usize) -> Vec<f32> {
        let h = self.hidden_size;
        assert_eq!(xs.len(), rows * h);
        if rows == 0 {
            return Vec::new();
        }
        if rows == 1 {
            return self.forward_token(xs);
        }

        let mut t = prof::start();
        let n_exp = self.experts.len();
        let mut all_logits = vec![0.0f32; rows * n_exp];
        self.router.forward_batch(xs, rows, &mut all_logits, false);

        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        for r in 0..rows {
            let logits = &all_logits[r * n_exp..(r + 1) * n_exp];
            for (eid, weight) in self.route_from_logits(logits) {
                by_expert[eid].push((r, weight));
            }
        }
        prof::lap(prof::ROUTER, &mut t);

        // Issue read-ahead hints for all active experts upfront before compute.
        // Each hint is a ~90 µs syscall over the whole expert file, so they
        // are issued in parallel; hints never change what is computed.
        let hinted: u64 = by_expert
            .par_iter()
            .enumerate()
            .filter(|(_, hits)| !hits.is_empty())
            .map(|(eid, _)| {
                let hinted = u64::from(self.experts[eid].prefetch());
                self.prefetch_gate.mark(eid);
                hinted
            })
            .sum();
        prof::note_hints(hinted);
        prof::lap(prof::PREFETCH, &mut t);

        let (mut out, sh_all) = self.routed_and_shared_batch(xs, rows, &by_expert);
        // Routed experts and the shared expert now overlap, so their times
        // can't be split: the joined pass plus the weighted sum is timed as
        // EXPERTS, and SHARED gets a lap of ~0 (kept so its call count stays).
        prof::lap(prof::EXPERTS, &mut t);
        prof::lap(prof::SHARED, &mut t);
        add_shared_bf16(&mut out, &sh_all);
        out
    }

    /// The routed experts' weighted sum (f32, before any bf16 rounding) and
    /// the shared expert's output for `rows` rows of `xs`, given each
    /// expert's `(row, weight)` hits in row order. Active experts run in
    /// parallel with each other and with the shared expert; the sum is then
    /// taken serially, expert id ascending and hits in row order.
    fn routed_and_shared_batch(
        &self,
        xs: &[f32],
        rows: usize,
        by_expert: &[Vec<(usize, f32)>],
    ) -> (Vec<f32>, Vec<f32>) {
        let h = self.hidden_size;
        let active = active_experts(by_expert);
        let use_q8_rows = self.uses_q8_rows(by_expert, &active);
        // The shared expert is the first `join` closure so it runs on this
        // thread: its `QLinear` GEMMs count into this thread's profiler phase
        // (prefill). The routed experts' int4 kernels count nothing.
        let (sh_all, ys_all): (Vec<f32>, Vec<Vec<f32>>) = rayon::join(
            || self.shared_forward_batch(xs, rows),
            || {
                let q8 = use_q8_rows.then(|| Q8Rows::quantize(xs, rows, h));
                active
                    .par_iter()
                    .map(|&eid| self.routed_expert_out(xs, eid, &by_expert[eid], q8.as_ref()))
                    .collect()
            },
        );
        let out = routed_weighted_sum(rows, h, &active, by_expert, &ys_all);
        (out, sh_all)
    }

    /// Whether [`Self::routed_and_shared_batch`] quantizes every row once
    /// ([`Q8Rows`]) for the multi-hit experts. A multi-hit mmap expert on the
    /// `u4 x s8` path would quantize its gathered rows once for w1 and again
    /// for w3 (and every token visits up to top_k experts): quantize every
    /// row once instead and let those experts gather the quantized rows. Same
    /// bytes, same tiles, same kernel, so bit-identical.
    fn uses_q8_rows(&self, by_expert: &[Vec<(usize, f32)>], active: &[usize]) -> bool {
        q8_path_active()
            && active.iter().any(|&eid| {
                by_expert[eid].len() > 1 && matches!(self.experts[eid], Qwen4Expert::Mmap(_))
            })
    }

    /// Routed expert `eid`'s outputs for its `(row, weight)` `hits` of `xs`,
    /// `[hits * hidden]` in hit order: one hit runs the single-token path,
    /// several run the batched GEMM (over the once-quantized rows `q8` when
    /// given and the expert is mmap-backed).
    fn routed_expert_out(
        &self,
        xs: &[f32],
        eid: usize,
        hits: &[(usize, f32)],
        q8: Option<&Q8Rows>,
    ) -> Vec<f32> {
        let h = self.hidden_size;
        let inter = self.moe_inter;
        if hits.len() == 1 {
            let r = hits[0].0;
            return self.experts[eid].forward(&xs[r * h..(r + 1) * h], h, inter);
        }
        if let (Some(q8), Qwen4Expert::Mmap(m)) = (q8, &self.experts[eid]) {
            let hit_rows: Vec<usize> = hits.iter().map(|&(r, _)| r).collect();
            return swiglu_mmap_batch_q8(m, q8, &hit_rows, h, inter);
        }
        let mut sub_xs = vec![0.0f32; hits.len() * h];
        for (i, &(r, _)) in hits.iter().enumerate() {
            sub_xs[i * h..(i + 1) * h].copy_from_slice(&xs[r * h..(r + 1) * h]);
        }
        self.experts[eid].forward_batch(&sub_xs, hits.len(), h, inter)
    }
}

/// The expert ids with at least one hit, ascending.
fn active_experts(by_expert: &[Vec<(usize, f32)>]) -> Vec<usize> {
    (0..by_expert.len())
        .filter(|&eid| !by_expert[eid].is_empty())
        .collect()
}

/// Serial weighted sum of the active experts' outputs `ys_all` (one per
/// `active` id, hits in row order) in the old order: expert id ascending,
/// then the expert's hits in row order. Same expressions as the serial loop.
fn routed_weighted_sum(
    rows: usize,
    h: usize,
    active: &[usize],
    by_expert: &[Vec<(usize, f32)>],
    ys_all: &[Vec<f32>],
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * h];
    for (&eid, ys) in active.iter().zip(ys_all) {
        for (i, &(r, weight)) in by_expert[eid].iter().enumerate() {
            let y = &ys[i * h..(i + 1) * h];
            let dst = &mut out[r * h..(r + 1) * h];
            for d in 0..h {
                dst[d] += y[d] * weight;
            }
        }
    }
    out
}

/// `out = bf16(bf16(out) + shared)` elementwise: the routed sum rounded, plus
/// the shared expert's output, rounded again.
fn add_shared_bf16(out: &mut [f32], sh_all: &[f32]) {
    for d in 0..out.len() {
        out[d] = to_bf16(to_bf16(out[d]) + sh_all[d]);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::qwen4::qlinear::ShellQuant;
    use half::bf16;

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        /// Uniform in `[-1, 1)`.
        fn f(&mut self) -> f32 {
            (self.next_u32() >> 8) as f32 / 8_388_608.0 - 1.0
        }
    }

    /// Writes a random `int4_bin` expert (w1, w3, w2: packed nibbles then
    /// bf16-LE scales) and opens it. The file must not exist yet: Windows
    /// refuses to rewrite a file another `MmapExpert` still maps, so reusing
    /// a `dir` + `idx` fails here on every OS.
    fn random_mmap_expert(
        dir: &std::path::Path,
        idx: usize,
        hidden: usize,
        inter: usize,
        rng: &mut Rng,
    ) -> MmapExpert {
        let mut bytes = Vec::new();
        for (out_dim, in_dim) in [(inter, hidden), (inter, hidden), (hidden, inter)] {
            let (p_len, s_len) = int4_section_bytes(out_dim, in_dim);
            bytes.extend((0..p_len).map(|_| rng.next_u32() as u8));
            for _ in 0..s_len / 2 {
                let s = bf16::from_f32(0.002 + 0.02 * rng.f().abs());
                bytes.extend_from_slice(&s.to_le_bytes());
            }
        }
        let path = dir.join(format!("expert_{idx:03}.bin"));
        let mut f = std::fs::File::create_new(&path).unwrap_or_else(|e| {
            panic!(
                "{} already written by this test ({e}); use a fresh dir",
                path.display()
            )
        });
        std::io::Write::write_all(&mut f, &bytes).unwrap();
        MmapExpert::open(&path, hidden, inter).unwrap()
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The fused two-region path must equal, bit for bit, running each expert
    /// through `swiglu_mmap_batch` (three `int4_gemv_raw` calls) on its own.
    #[test]
    fn fused_token_experts_match_per_expert_bitwise() {
        // inter = 96 so a 32-row chunk boundary never aligns with 2 * inter
        // trivially; hidden = 160 is not a power of two.
        let (hidden, inter) = (160, 96);
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Rng(0x5eed_1234_abcd_0001);
        let experts: Vec<MmapExpert> = (0..8)
            .map(|i| random_mmap_expert(dir.path(), i, hidden, inter, &mut rng))
            .collect();
        for trial in 0..4 {
            let x: Vec<f32> = (0..hidden)
                .map(|_| rng.f() * (1.0 + trial as f32))
                .collect();
            for n in [1usize, 3, 8] {
                let refs: Vec<&MmapExpert> = experts.iter().take(n).collect();
                let fused = swiglu_mmap_token_fused(&refs, &x, hidden, inter);
                assert_eq!(fused.len(), n * hidden);
                for (e, m) in refs.iter().enumerate() {
                    let want = swiglu_mmap_batch(m, &x, 1, hidden, inter);
                    assert_eq!(
                        bits(&fused[e * hidden..(e + 1) * hidden]),
                        bits(&want),
                        "trial {trial}, n {n}: expert {e} differs from per-expert path"
                    );
                }
            }
        }
    }

    /// The step between the fused path's row regions as it ran before it went
    /// parallel: every expert's combine, then every expert's activation, in
    /// turn on one thread. The reference for [`swiglu_down_acts`].
    fn serial_down_acts_with<'a, P>(gu: &'a mut [f32], inter: usize, prepare: P) -> Vec<Int4Act<'a>>
    where
        P: Fn(&'a [f32]) -> Int4Act<'a>,
    {
        let n = gu.len() / (2 * inter);
        for e in 0..n {
            let (gate, up) = gu[e * 2 * inter..(e + 1) * 2 * inter].split_at_mut(inter);
            swiglu_combine(gate, up);
        }
        let gu: &'a [f32] = gu;
        (0..n)
            .map(|e| prepare(&gu[e * 2 * inter..e * 2 * inter + inter]))
            .collect()
    }

    fn serial_down_acts(gu: &mut [f32], inter: usize) -> Vec<Int4Act<'_>> {
        serial_down_acts_with(gu, inter, |h| Int4Act::prepare(h, inter))
    }

    /// The parallel combine + activation step leaves the same `gu` bits and
    /// prepares activations equal in every field (ISAs, the slice each one
    /// reads, Q8 bytes, scales, `nb8`) to the serial step, Q8 on and off.
    #[test]
    fn parallel_down_acts_match_serial_bitwise() {
        let inter = 512;
        let mut rng = Rng(0x5eed_2b16_0008_0512);
        for n in [1usize, 3, 8] {
            for trial in 0..3 {
                // bf16 gate and up values as the projections leave them, at
                // several magnitudes, plus an all-zero group (scale floor).
                let mut gu: Vec<f32> = (0..n * 2 * inter)
                    .map(|i| to_bf16(rng.f() * (0.01 + (i % 7) as f32) * (1 + trial) as f32))
                    .collect();
                gu[64..96].fill(0.0);
                for q8 in [true, false] {
                    let mut want_gu = gu.clone();
                    let mut got_gu = gu.clone();
                    let want_base = want_gu.as_ptr() as usize;
                    let got_base = got_gu.as_ptr() as usize;
                    let want: Vec<_> = serial_down_acts_with(&mut want_gu, inter, |h| {
                        Int4Act::prepare_q8(h, inter, q8)
                    })
                    .iter()
                    .map(|a| a.fields())
                    .collect();
                    let got: Vec<_> = swiglu_down_acts_with(&mut got_gu, inter, |h| {
                        Int4Act::prepare_q8(h, inter, q8)
                    })
                    .iter()
                    .map(|a| a.fields())
                    .collect();
                    assert_eq!(got.len(), n);
                    assert_eq!(want.len(), n);
                    for (e, (mut w, mut g)) in want.into_iter().zip(got).enumerate() {
                        // Compare where each activation reads, not the buffer address.
                        w.1 .0 -= want_base;
                        g.1 .0 -= got_base;
                        assert_eq!(w.1 .0, e * 2 * inter * 4, "n {n}: expert {e} slice");
                        assert_eq!(w.3.is_some(), q8);
                        assert_eq!(g, w, "n {n}, trial {trial}, q8 {q8}: expert {e} activation");
                    }
                    assert_eq!(
                        bits(&got_gu),
                        bits(&want_gu),
                        "n {n}, trial {trial}, q8 {q8}: gu"
                    );
                }
            }
        }
    }

    /// Every bf16 pattern (NaNs and infinities included) looks up the exact
    /// bits `ffn_silu` returns.
    #[test]
    fn ffn_silu_lut_matches_ffn_silu_on_every_pattern() {
        let lut = ffn_silu_lut();
        for p in 0..1u32 << 16 {
            let x = f32::from_bits(p << 16);
            assert_eq!(
                lut.get(x).to_bits(),
                ffn_silu(x).to_bits(),
                "pattern {p:#06x} (x={x})"
            );
        }
    }

    /// The routed (`swiglu_mmap_batch`, GEMV and GEMM) and shared expert
    /// paths with the `ffn_silu` table equal the libm combine they replaced,
    /// bit for bit. The fused and Q8-rows paths are pinned to
    /// `swiglu_mmap_batch` by the tests above.
    #[test]
    fn swiglu_lut_matches_libm_combine_bitwise() {
        let (hidden, inter) = (160, 96);
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Rng(0x5eed_1a7e_0f0f_0003);
        let libm = |g: &mut [f32], u: &[f32]| {
            for (g, &u) in g.iter_mut().zip(u) {
                *g = ffn_silu(*g) * u;
            }
        };
        let m = random_mmap_expert(dir.path(), 0, hidden, inter, &mut rng);
        // Its own dir: `random_test_moe` writes `expert_000.bin` too, and `m`
        // still maps the one above.
        let moe_dir = tempfile::tempdir().unwrap();
        let moe = random_test_moe(moe_dir.path(), &mut rng, (hidden, inter, 4, 2));
        for rows in [1usize, 5] {
            let xs: Vec<f32> = (0..rows * hidden).map(|_| rng.f() * 3.0).collect();

            // `swiglu_mmap_batch` before the table, verbatim.
            let w = mmap_sections(&m, hidden, inter, "test");
            let mut gate = vec![0.0f32; rows * inter];
            int4_gemm_raw(w.w1_p, w.w1_s, inter, hidden, &xs, rows, &mut gate, true);
            let mut up = vec![0.0f32; rows * inter];
            int4_gemm_raw(w.w3_p, w.w3_s, inter, hidden, &xs, rows, &mut up, true);
            libm(&mut gate, &up);
            let mut want = vec![0.0f32; rows * hidden];
            int4_gemm_raw(w.w2_p, w.w2_s, hidden, inter, &gate, rows, &mut want, true);
            let got = swiglu_mmap_batch(&m, &xs, rows, hidden, inter);
            assert_eq!(bits(&got), bits(&want), "routed rows={rows}");

            // `shared_forward` before the table, verbatim, per row.
            let si = moe.shared_inter;
            let mut want = Vec::with_capacity(rows * hidden);
            for r in 0..rows {
                let x = &xs[r * hidden..(r + 1) * hidden];
                let mut g = vec![0.0f32; si];
                moe.shared_wg.forward_vec(x, &mut g, true);
                let mut u = vec![0.0f32; si];
                moe.shared_wu.forward_vec(x, &mut u, true);
                libm(&mut g, &u);
                let mut sh = vec![0.0f32; hidden];
                moe.shared_wd.forward_vec(&g, &mut sh, true);
                let gate = sigmoid(to_bf16(dot_bf16w(&moe.shared_expert_gate, x)));
                want.extend(sh.iter().map(|&v| to_bf16(v * gate)));
                assert_eq!(
                    bits(&moe.shared_forward(x)),
                    bits(&want[r * hidden..]),
                    "shared row {r}"
                );
            }
            let got = moe.shared_forward_batch(&xs, rows);
            assert_eq!(bits(&got), bits(&want), "shared batch rows={rows}");
        }
    }

    /// `swiglu_mmap_batch_q8` over scattered rows of once-quantized tokens
    /// equals `swiglu_mmap_batch` on those f32 rows gathered, bit for bit.
    /// Needs the `u4 x s8` path (`CASCADIA_QWEN4_Q8_ACT` on, the default);
    /// skipped otherwise.
    #[test]
    fn swiglu_q8_rows_match_gathered_batch_bitwise() {
        if !q8_path_active() {
            eprintln!("swiglu_q8_rows_match_gathered_batch_bitwise: u4 x s8 path not active on this host, skipped");
            return;
        }
        let (hidden, inter, pool) = (160, 96, 40);
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Rng(0x5eed_9871_0b0b_0002);
        let m = random_mmap_expert(dir.path(), 0, hidden, inter, &mut rng);
        let xs: Vec<f32> = (0..pool * hidden).map(|_| rng.f() * 3.0).collect();
        let q8 = Q8Rows::quantize(&xs, pool, hidden);
        for n in [2usize, 7, 8, 9, 17, 33] {
            // Unsorted, with gaps: a stride walk through the pool.
            let idx: Vec<usize> = (0..n).map(|i| (i * 13 + 5) % pool).rev().collect();
            let mut sub = Vec::with_capacity(n * hidden);
            for &r in &idx {
                sub.extend_from_slice(&xs[r * hidden..(r + 1) * hidden]);
            }
            let want = swiglu_mmap_batch(&m, &sub, n, hidden, inter);
            let got = swiglu_mmap_batch_q8(&m, &q8, &idx, hidden, inter);
            assert_eq!(bits(&got), bits(&want), "n {n}");
        }
    }

    /// `forward_token` (fused when all selected experts are mmap) must equal
    /// the old sequential loop over `Qwen4Expert::forward`, bit for bit.
    #[test]
    fn forward_token_routed_sum_matches_sequential_loop_bitwise() {
        let (hidden, inter, n_exp, top_k) = (128, 64, 12, 8);
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Rng(0x0dd_ba11_cafe_f00d);
        let bf16w = |n: usize, rng: &mut Rng| -> Vec<u16> {
            (0..n)
                .map(|_| bf16::from_f32(rng.f() * 0.1).to_bits())
                .collect()
        };
        let router = QLinear::from_bf16_vec(
            bf16w(n_exp * hidden, &mut rng),
            n_exp,
            hidden,
            ShellQuant::Bf16,
        );
        let shared = |rng: &mut Rng, o: usize, i: usize| {
            QLinear::from_bf16_vec(bf16w(o * i, rng), o, i, ShellQuant::Bf16)
        };
        let moe = Qwen4Moe {
            router,
            shared_expert_gate: bf16w(hidden, &mut rng),
            shared_wg: shared(&mut rng, inter, hidden),
            shared_wu: shared(&mut rng, inter, hidden),
            shared_wd: shared(&mut rng, hidden, inter),
            experts: (0..n_exp)
                .map(|i| {
                    Qwen4Expert::Mmap(random_mmap_expert(dir.path(), i, hidden, inter, &mut rng))
                })
                .collect(),
            hidden_size: hidden,
            moe_inter: inter,
            shared_inter: inter,
            top_k,
            prefetch_gate: PrefetchGate::new(n_exp),
        };
        for _ in 0..6 {
            let x: Vec<f32> = (0..hidden).map(|_| rng.f()).collect();
            let mut selected = moe.route(&x);
            selected.sort_unstable_by_key(|&(eid, _)| eid);
            assert_eq!(selected.len(), top_k);

            // The pre-fusion code, verbatim.
            let mut want = vec![0.0f32; hidden];
            for &(eid, weight) in &selected {
                let y = moe.experts[eid].forward(&x, hidden, inter);
                for d in 0..hidden {
                    want[d] += y[d] * weight;
                }
            }
            assert_eq!(bits(&moe.routed_token(&x, &selected)), bits(&want));

            // Whole-token output still matches the batched prefill path.
            let tok = moe.forward_token(&x);
            let mut xs2 = x.clone();
            xs2.extend((0..hidden).map(|_| rng.f()));
            let bat = moe.forward_batch(&xs2, 2);
            assert_eq!(bits(&tok), bits(&bat[..hidden]));
        }
    }

    /// What the frozen serial body produced: the per-expert hits, the routed
    /// f32 sum before bf16 rounding, the shared output and the final output.
    struct Reference {
        by_expert: Vec<Vec<(usize, f32)>>,
        routed_sum: Vec<f32>,
        shared: Vec<f32>,
        out: Vec<f32>,
    }

    /// The serial `Qwen4Moe::forward_batch` body from before the routed
    /// experts ran in parallel, frozen as the bit-for-bit reference (minus
    /// the prefetch and profiler lines, which compute nothing).
    fn forward_batch_reference(moe: &Qwen4Moe, xs: &[f32], rows: usize) -> Reference {
        let h = moe.hidden_size;
        assert_eq!(xs.len(), rows * h);
        let n_exp = moe.experts.len();
        let mut all_logits = vec![0.0f32; rows * n_exp];
        moe.router.forward_batch(xs, rows, &mut all_logits, false);
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        for r in 0..rows {
            let logits = &all_logits[r * n_exp..(r + 1) * n_exp];
            for (eid, weight) in moe.route_from_logits(logits) {
                by_expert[eid].push((r, weight));
            }
        }
        let mut out = vec![0.0f32; rows * h];
        for (eid, hits) in by_expert.iter().enumerate() {
            if hits.is_empty() {
                continue;
            }
            if hits.len() == 1 {
                let (r, weight) = hits[0];
                let y = moe.experts[eid].forward(&xs[r * h..(r + 1) * h], h, moe.moe_inter);
                let dst = &mut out[r * h..(r + 1) * h];
                for d in 0..h {
                    dst[d] += y[d] * weight;
                }
            } else {
                let mut sub_xs = vec![0.0f32; hits.len() * h];
                for (i, &(r, _)) in hits.iter().enumerate() {
                    sub_xs[i * h..(i + 1) * h].copy_from_slice(&xs[r * h..(r + 1) * h]);
                }
                let ys = moe.experts[eid].forward_batch(&sub_xs, hits.len(), h, moe.moe_inter);
                for (i, &(r, weight)) in hits.iter().enumerate() {
                    let y = &ys[i * h..(i + 1) * h];
                    let dst = &mut out[r * h..(r + 1) * h];
                    for d in 0..h {
                        dst[d] += y[d] * weight;
                    }
                }
            }
        }
        let routed_sum = out.clone();
        let sh_all = moe.shared_forward_batch(xs, rows);
        for d in 0..rows * h {
            out[d] = to_bf16(to_bf16(out[d]) + sh_all[d]);
        }
        Reference {
            by_expert,
            routed_sum,
            shared: sh_all,
            out,
        }
    }

    /// A small random MoE (bf16 shell, mmap experts in `dir`) for prefill tests.
    fn random_test_moe(
        dir: &std::path::Path,
        rng: &mut Rng,
        (hidden, inter, n_exp, top_k): (usize, usize, usize, usize),
    ) -> Qwen4Moe {
        random_shell_moe(
            rng,
            (hidden, inter, inter, n_exp, top_k),
            ShellQuant::Bf16,
            |rng| {
                (0..n_exp)
                    .map(|i| Qwen4Expert::Mmap(random_mmap_expert(dir, i, hidden, inter, rng)))
                    .collect()
            },
        )
    }

    /// A MoE with a random router and shared expert (`quant` shell) around
    /// the routed experts `experts` returns (drawn from `rng` after the shell).
    fn random_shell_moe(
        rng: &mut Rng,
        (hidden, inter, shared_inter, n_exp, top_k): (usize, usize, usize, usize, usize),
        quant: ShellQuant,
        experts: impl FnOnce(&mut Rng) -> Vec<Qwen4Expert>,
    ) -> Qwen4Moe {
        let bf16w = |n: usize, rng: &mut Rng| -> Vec<u16> {
            (0..n)
                .map(|_| bf16::from_f32(rng.f() * 0.1).to_bits())
                .collect()
        };
        let router =
            QLinear::from_bf16_vec(bf16w(n_exp * hidden, rng), n_exp, hidden, ShellQuant::Bf16);
        let shared = |rng: &mut Rng, o: usize, i: usize| {
            QLinear::from_bf16_vec(bf16w(o * i, rng), o, i, quant)
        };
        let moe = Qwen4Moe {
            router,
            shared_expert_gate: bf16w(hidden, rng),
            shared_wg: shared(rng, shared_inter, hidden),
            shared_wu: shared(rng, shared_inter, hidden),
            shared_wd: shared(rng, hidden, shared_inter),
            experts: experts(rng),
            hidden_size: hidden,
            moe_inter: inter,
            shared_inter,
            top_k,
            prefetch_gate: PrefetchGate::new(n_exp),
        };
        assert_eq!(moe.experts.len(), n_exp);
        moe
    }

    /// Prefill with the routed experts in parallel (and the shared expert
    /// alongside) must equal the old serial loop bit for bit, for row counts
    /// where experts get one hit (GEMV path) and many hits (GEMM path).
    #[test]
    fn forward_batch_parallel_experts_match_serial_reference_bitwise() {
        let (hidden, inter, n_exp, top_k) = (160, 96, 16, 4);
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Rng(0x9a2a_11e1_e4e2_7001);
        let moe = random_test_moe(dir.path(), &mut rng, (hidden, inter, n_exp, top_k));
        let (mut saw_single, mut saw_multi) = (false, false);
        for rows in [2usize, 5, 17, 40] {
            let xs: Vec<f32> = (0..rows * hidden).map(|_| rng.f()).collect();
            let mut hits = vec![0usize; n_exp];
            for r in 0..rows {
                for (eid, _) in moe.route(&xs[r * hidden..(r + 1) * hidden]) {
                    hits[eid] += 1;
                }
            }
            saw_single |= hits.contains(&1);
            saw_multi |= hits.iter().any(|&n| n > 1);
            let want = forward_batch_reference(&moe, &xs, rows);
            // Repeat: scheduling differs run to run, the bits must not.
            for run in 0..3 {
                // The f32 routed sum is checked before bf16 rounding, which
                // would hide a changed summation order in the final output.
                let (sum, sh) = moe.routed_and_shared_batch(&xs, rows, &want.by_expert);
                assert_eq!(
                    bits(&sum),
                    bits(&want.routed_sum),
                    "rows {rows}, run {run}: routed sum"
                );
                assert_eq!(
                    bits(&sh),
                    bits(&want.shared),
                    "rows {rows}, run {run}: shared"
                );
                let got = moe.forward_batch(&xs, rows);
                assert_eq!(
                    bits(&got),
                    bits(&want.out),
                    "rows {rows}, run {run}: output"
                );
            }
        }
        assert!(
            saw_single && saw_multi,
            "both the 1-hit and many-hit paths ran"
        );
    }

    /// Prefill hints run in parallel but must still mark every active expert
    /// (and only those) in the gate, so the first decode token skips them.
    #[test]
    fn forward_batch_marks_every_active_expert_in_the_gate() {
        let (hidden, inter, n_exp, top_k) = (160, 96, 16, 4);
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Rng(0x51ea_d0c4_7a7e_0002);
        let moe = random_test_moe(dir.path(), &mut rng, (hidden, inter, n_exp, top_k));
        let rows = 5;
        let xs: Vec<f32> = (0..rows * hidden).map(|_| rng.f()).collect();
        let mut active = vec![false; n_exp];
        for r in 0..rows {
            for (eid, _) in moe.route(&xs[r * hidden..(r + 1) * hidden]) {
                active[eid] = true;
            }
        }
        assert!(active.iter().any(|&a| a) && !active.iter().all(|&a| a));
        moe.forward_batch(&xs, rows);
        for (eid, &a) in active.iter().enumerate() {
            let marked = moe.prefetch_gate.last[eid].load(Ordering::Relaxed) != 0;
            assert_eq!(marked, a, "expert {eid}: marked {marked}, active {a}");
        }
    }

    #[test]
    fn prefetch_gate_hints_first_use_then_only_after_the_window() {
        let g = PrefetchGate::new(4);
        let t1 = g.next_tick();
        assert!(g.should_hint(2, t1), "first use is hinted");
        assert!(!g.should_hint(2, t1), "same token: no repeat");
        for _ in 1..REHINT_AFTER_TOKENS {
            let t = g.next_tick();
            assert!(!g.should_hint(2, t), "hot expert not re-hinted at {t}");
        }
        let t = g.next_tick();
        assert_eq!(t - t1, REHINT_AFTER_TOKENS);
        assert!(g.should_hint(2, t), "re-hinted once the window has passed");
        assert!(g.should_hint(3, t), "other experts are independent");
        // A prefill hint counts as recent: the next decode token skips it.
        g.mark(1);
        let t = g.next_tick();
        assert!(!g.should_hint(1, t));
        // Before any decode token, a prefill mark still counts as hinted.
        let g = PrefetchGate::new(2);
        g.mark(0);
        assert!(!g.should_hint(0, g.next_tick()));
        // A new request forgets the hints: the hot expert is hinted again.
        g.forget();
        assert!(g.should_hint(0, g.next_tick()), "hinted again after forget");
    }

    // ---- bench_moe_batch_steps ----------------------------------------

    /// Wall time of `f` in ms, and its result.
    fn timed<T>(f: impl FnOnce() -> T) -> (f64, T) {
        let s = std::time::Instant::now();
        let v = f();
        (s.elapsed().as_secs_f64() * 1e3, v)
    }

    /// The pin mask the server's `init_thread_pool` would use on this host,
    /// or `None` and why not.
    pub(crate) fn bench_pin_mask() -> (Option<u64>, String) {
        use crate::cpu_pin;
        if std::env::var_os("CASCADIA_RAYON_PIN").is_some()
            && !crate::glm::env_flag("CASCADIA_RAYON_PIN")
        {
            return (None, "off_by_CASCADIA_RAYON_PIN".into());
        }
        if !cpu_pin::is_intel() {
            return (None, "not_intel_or_not_x86".into());
        }
        let Some(fast) = cpu_pin::select_fast(&cpu_pin::read_cpu_sets()) else {
            return (None, "no_fast_core_set".into());
        };
        let mask = fast.mask();
        match cpu_pin::process_affinity_mask() {
            Some(p) if mask & !p == 0 => (Some(mask), format!("fast_cores={}", fast.cores)),
            Some(p) => (None, format!("process_affinity_{p:#x}_excludes_{mask:#x}")),
            None => (None, "process_affinity_unreadable".into()),
        }
    }

    /// A rayon pool of `threads` workers, each pinned to `mask` (when given)
    /// in its start handler as `init_thread_pool` pins the server's; counts
    /// the workers the OS accepted the pin for in `pinned`.
    pub(crate) fn bench_pool(
        threads: usize,
        mask: Option<u64>,
        pinned: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
    ) -> rayon::ThreadPool {
        let pinned = std::sync::Arc::clone(pinned);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .start_handler(move |_| {
                if let Some(m) = mask {
                    if crate::cpu_pin::set_current_thread_affinity(m) {
                        pinned.fetch_add(1, Ordering::Relaxed);
                    }
                }
            })
            .build()
            .unwrap();
        // Every worker has run its start handler once this returns.
        pool.broadcast(|_| ());
        pool
    }

    /// Single-token expert time of the fused path at the real shape (hidden
    /// 2048, inter 512, 8 experts, 4 threads) with the former serial combine +
    /// activation step and with the parallel one. Paths alternate per round;
    /// medians over rounds.
    ///
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib
    /// bench_swiglu_token_middle -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_swiglu_token_middle() {
        const THREADS: usize = 4;
        const ROUNDS: usize = 21;
        const ITERS: usize = 200;
        let (hidden, inter, n) = (2048usize, 512usize, 8usize);
        let pinned = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (mask, why) = bench_pin_mask();
        let pool = bench_pool(THREADS, mask, &pinned);
        println!(
            "SWIGLU_BENCH threads={THREADS} isa={} pin={} reason={why} hidden={hidden} inter={inter} experts={n}",
            crate::qwen4::qlinear::int4_isa_name(),
            if mask.is_some() { "applied" } else { "none" },
        );
        let dir = tempfile::tempdir().unwrap();
        let mut rng = Rng(0xbe9c_5719_0008_2048);
        let experts: Vec<MmapExpert> = (0..n)
            .map(|i| random_mmap_expert(dir.path(), i, hidden, inter, &mut rng))
            .collect();
        let refs: Vec<&MmapExpert> = experts.iter().collect();
        let x: Vec<f32> = (0..hidden).map(|_| rng.f()).collect();
        type Middle = for<'a> fn(&'a mut [f32], usize) -> Vec<Int4Act<'a>>;
        let paths: [(&str, Middle); 2] =
            [("serial", serial_down_acts), ("parallel", swiglu_down_acts)];
        let gu0: Vec<f32> = (0..n * 2 * inter).map(|_| to_bf16(rng.f())).collect();
        let mut token = [Vec::new(), Vec::new()];
        let mut middle = [Vec::new(), Vec::new()];
        pool.install(|| {
            let want = swiglu_mmap_token_fused_with(&refs, &x, hidden, inter, paths[0].1);
            let got = swiglu_mmap_token_fused_with(&refs, &x, hidden, inter, paths[1].1);
            assert_eq!(bits(&got), bits(&want));
            for round in 0..ROUNDS {
                for k in 0..2 {
                    let i = (k + round) % 2;
                    let f = paths[i].1;
                    let s = std::time::Instant::now();
                    for _ in 0..ITERS {
                        std::hint::black_box(swiglu_mmap_token_fused_with(
                            &refs, &x, hidden, inter, f,
                        ));
                    }
                    token[i].push(s.elapsed().as_secs_f64() * 1e6 / ITERS as f64);
                    let mut gu = gu0.clone();
                    let s = std::time::Instant::now();
                    for _ in 0..ITERS {
                        gu.copy_from_slice(&gu0);
                        std::hint::black_box(f(&mut gu, inter));
                    }
                    middle[i].push(s.elapsed().as_secs_f64() * 1e6 / ITERS as f64);
                }
            }
        });
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for (i, (name, _)) in paths.iter().enumerate() {
            println!(
                "SWIGLU_BENCH path={name} us_per_token_layer={:.1} middle_us={:.1}",
                median(&mut token[i]),
                median(&mut middle[i])
            );
        }
    }

    /// Seeded routing: each row picks `top_k` distinct experts uniformly with
    /// uniform random weights (renormalized, rounded to bf16 like
    /// `route_from_logits`). Hits per expert in row order.
    fn bench_routing(
        rng: &mut Rng,
        rows: usize,
        n_exp: usize,
        top_k: usize,
    ) -> Vec<Vec<(usize, f32)>> {
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
        for r in 0..rows {
            let mut sel: Vec<(usize, f32)> = Vec::with_capacity(top_k);
            while sel.len() < top_k {
                let eid = rng.next_u32() as usize % n_exp;
                if sel.iter().all(|&(e, _)| e != eid) {
                    sel.push((eid, (rng.f() + 1.0) * 0.5 + 1e-3));
                }
            }
            let sum: f32 = sel.iter().map(|&(_, w)| w).sum();
            sel.sort_unstable_by_key(|&(e, _)| e);
            for (eid, w) in sel {
                by_expert[eid].push((r, to_bf16(w / sum)));
            }
        }
        by_expert
    }

    /// Per-step serial ms of the routed experts (summed over experts).
    #[derive(Default)]
    struct StepMs {
        q8_quantize_rows: f64,
        gather: f64,
        alloc: f64,
        w1: f64,
        w3: f64,
        silu: f64,
        w2: f64,
        single_hit: f64,
    }

    impl StepMs {
        fn routed_total(&self) -> f64 {
            self.q8_quantize_rows
                + self.gather
                + self.alloc
                + self.w1
                + self.w3
                + self.silu
                + self.w2
                + self.single_hit
        }
    }

    /// `swiglu_mmap_batch_q8` (with `q8`) or `swiglu_mmap_batch` on the
    /// gathered rows (without), step by step with the same calls in the same
    /// order, each step's ms added to `st`.
    fn swiglu_steps(
        m: &MmapExpert,
        xs: &[f32],
        q8: Option<&Q8Rows>,
        hits: &[(usize, f32)],
        (h, inter): (usize, usize),
        st: &mut StepMs,
    ) -> Vec<f32> {
        let rows = hits.len();
        let w = mmap_sections(m, h, inter, "swiglu_steps");
        let (ms, (hit_rows, sub_xs)) = timed(|| match q8 {
            Some(_) => (hits.iter().map(|&(r, _)| r).collect::<Vec<usize>>(), None),
            None => {
                let mut sub = vec![0.0f32; rows * h];
                for (i, &(r, _)) in hits.iter().enumerate() {
                    sub[i * h..(i + 1) * h].copy_from_slice(&xs[r * h..(r + 1) * h]);
                }
                (Vec::new(), Some(sub))
            }
        });
        st.gather += ms;
        let (ms, (mut gate, mut up, mut out)) = timed(|| {
            (
                vec![0.0f32; rows * inter],
                vec![0.0f32; rows * inter],
                vec![0.0f32; rows * h],
            )
        });
        st.alloc += ms;
        let proj = |p: &[u8], s: &[u8], y: &mut [f32]| match (q8, &sub_xs) {
            (Some(q8), _) => int4_gemm_raw_q8rows(p, s, inter, h, q8, &hit_rows, y, true),
            (None, Some(sub)) => int4_gemm_raw(p, s, inter, h, sub, rows, y, true),
            (None, None) => unreachable!(),
        };
        st.w1 += timed(|| proj(w.w1_p, w.w1_s, &mut gate)).0;
        st.w3 += timed(|| proj(w.w3_p, w.w3_s, &mut up)).0;
        st.silu += timed(|| swiglu_combine(&mut gate, &up)).0;
        st.w2 += timed(|| int4_gemm_raw(w.w2_p, w.w2_s, h, inter, &gate, rows, &mut out, true)).0;
        out
    }

    /// The pools the bench runs on: `pool` (the server's shape), `one` (a
    /// single worker, for serial attribution) and `inner` (one single-worker
    /// pool per `pool` worker, to run each expert's GEMMs without nested
    /// parallel regions).
    struct BenchPools {
        pool: rayon::ThreadPool,
        one: rayon::ThreadPool,
        inner: Vec<rayon::ThreadPool>,
        threads: usize,
    }

    /// Every number for one expert source; see `bench_moe_batch_steps`.
    fn bench_source(
        src: &str,
        moe: &Qwen4Moe,
        xs: &[f32],
        rows: usize,
        by_expert: &[Vec<(usize, f32)>],
        pools: &BenchPools,
    ) {
        let (h, inter) = (moe.hidden_size, moe.moe_inter);
        let active = active_experts(by_expert);
        let use_q8 = moe.uses_q8_rows(by_expert, &active);
        let p = |line: String| println!("MOE_BENCH src={src} {line}");

        // 1. The production path, as `forward_batch` runs it after routing.
        //    Pass 1 is the first touch of the expert mappings.
        let mut prod: Option<(Vec<f32>, Vec<f32>)> = None;
        for pass in 1..=3 {
            let (rs_ms, (sum, sh)) = pools
                .pool
                .install(|| timed(|| moe.routed_and_shared_batch(xs, rows, by_expert)));
            let mut out = sum.clone();
            let (comb_ms, ()) = timed(|| add_shared_bf16(&mut out, &sh));
            p(format!(
                "pass={pass} ms={:.1} routed_and_shared_ms={rs_ms:.1} bf16_combine_ms={comb_ms:.2}",
                rs_ms + comb_ms
            ));
            prod = Some((sum, sh));
        }
        let (prod_sum, prod_sh) = prod.unwrap();

        // 2. Serial attribution on one pinned worker, warm.
        let mut st = StepMs::default();
        let (ys_all, sum, sh, ws_ms, sh_ms, comb_ms) = pools.one.install(|| {
            let (ms, q8) = timed(|| use_q8.then(|| Q8Rows::quantize(xs, rows, h)));
            st.q8_quantize_rows = ms;
            let mut ys_all = Vec::with_capacity(active.len());
            for &eid in &active {
                let hits = &by_expert[eid];
                let y = if hits.len() == 1 {
                    let (ms, y) = timed(|| moe.routed_expert_out(xs, eid, hits, q8.as_ref()));
                    st.single_hit += ms;
                    y
                } else {
                    let Qwen4Expert::Mmap(m) = &moe.experts[eid] else {
                        panic!("bench experts are mmap")
                    };
                    swiglu_steps(m, xs, q8.as_ref(), hits, (h, inter), &mut st)
                };
                ys_all.push(y);
            }
            let (ws_ms, sum) = timed(|| routed_weighted_sum(rows, h, &active, by_expert, &ys_all));
            let (sh_ms, sh) = timed(|| moe.shared_forward_batch(xs, rows));
            let mut out = sum.clone();
            let (comb_ms, ()) = timed(|| add_shared_bf16(&mut out, &sh));
            (ys_all, sum, sh, ws_ms, sh_ms, comb_ms)
        });
        // The replicated steps compute what production computes, bit for bit.
        assert_eq!(bits(&sum), bits(&prod_sum), "{src}: serial routed sum");
        assert_eq!(bits(&sh), bits(&prod_sh), "{src}: serial shared");
        let q8 = use_q8.then(|| Q8Rows::quantize(xs, rows, h));
        for (i, &eid) in active
            .iter()
            .enumerate()
            .filter(|&(_, &e)| by_expert[e].len() > 1)
            .take(3)
        {
            let Qwen4Expert::Mmap(m) = &moe.experts[eid] else {
                unreachable!()
            };
            let hits = &by_expert[eid];
            let hit_rows: Vec<usize> = hits.iter().map(|&(r, _)| r).collect();
            let want = match &q8 {
                Some(q8) => swiglu_mmap_batch_q8(m, q8, &hit_rows, h, inter),
                None => {
                    let mut sub = Vec::with_capacity(hits.len() * h);
                    for &r in &hit_rows {
                        sub.extend_from_slice(&xs[r * h..(r + 1) * h]);
                    }
                    swiglu_mmap_batch(m, &sub, hits.len(), h, inter)
                }
            };
            assert_eq!(bits(&ys_all[i]), bits(&want), "{src}: expert {eid} steps");
        }
        p(format!(
            "mode=serial step=q8_quantize_rows ms={:.1}",
            st.q8_quantize_rows
        ));
        p(format!("mode=serial step=gather ms={:.1}", st.gather));
        p(format!("mode=serial step=alloc ms={:.1}", st.alloc));
        p(format!("mode=serial step=w1 ms={:.1}", st.w1));
        p(format!("mode=serial step=w3 ms={:.1}", st.w3));
        p(format!("mode=serial step=silu ms={:.1}", st.silu));
        p(format!("mode=serial step=w2 ms={:.1}", st.w2));
        p(format!(
            "mode=serial step=single_hit ms={:.1}",
            st.single_hit
        ));
        p(format!(
            "mode=serial step=routed_total ms={:.1}",
            st.routed_total()
        ));
        p(format!("mode=serial step=weighted_sum ms={ws_ms:.1}"));
        p(format!("mode=serial step=shared ms={sh_ms:.1}"));
        p(format!("mode=serial step=bf16_combine ms={comb_ms:.1}"));
        p(format!(
            "mode=serial step=total ms={:.1}",
            st.routed_total() + ws_ms + sh_ms + comb_ms
        ));

        // 3. Effective kernel rate of the multi-hit experts' w1 + w3 + w2.
        let multi_hits: usize = active
            .iter()
            .map(|&e| by_expert[e].len())
            .filter(|&n| n > 1)
            .sum();
        let single_hits = active.iter().filter(|&&e| by_expert[e].len() == 1).count();
        let macs_per_hit = 3.0 * (inter * h) as f64;
        let gemm_ms = st.w1 + st.w3 + st.w2;
        p(format!(
            "kernel_gmacs={:.1} multi_hit_rows={multi_hits} ms={gemm_ms:.1} single_hit_gmacs={:.1} single_hits={single_hits} ms={:.1}",
            multi_hits as f64 * macs_per_hit / (gemm_ms * 1e6),
            single_hits as f64 * macs_per_hit / (st.single_hit * 1e6).max(1e-9),
            st.single_hit
        ));

        // 4. The routed part alone in parallel (with Q8Rows quantize, as in
        //    production, without the shared expert). `experts_par` is
        //    production's `par_iter` (nested GEMM regions); in
        //    `experts_outer_only` one feeder thread per worker pulls the next
        //    expert and runs it on that worker's one-thread pool, so every
        //    GEMM is serial and the only parallelism is across experts.
        let serial_routed = st.routed_total();
        let routed_once = |outer_only: bool| -> f64 {
            timed(|| {
                let q8 = pools
                    .pool
                    .install(|| use_q8.then(|| Q8Rows::quantize(xs, rows, h)));
                let run = |eid: usize| moe.routed_expert_out(xs, eid, &by_expert[eid], q8.as_ref());
                if !outer_only {
                    let ys: Vec<Vec<f32>> = pools
                        .pool
                        .install(|| active.par_iter().map(|&eid| run(eid)).collect());
                    return ys;
                }
                let next = std::sync::atomic::AtomicUsize::new(0);
                let slots: Vec<std::sync::Mutex<Vec<f32>>> =
                    active.iter().map(|_| Default::default()).collect();
                std::thread::scope(|s| {
                    for inner in &pools.inner {
                        let (next, slots, active, run) = (&next, &slots, &active, &run);
                        s.spawn(move || loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&eid) = active.get(i) else { break };
                            let y = inner.install(|| run(eid));
                            *slots[i].lock().unwrap() = y;
                        });
                    }
                });
                slots.into_iter().map(|m| m.into_inner().unwrap()).collect()
            })
            .0
        };
        for (name, outer_only) in [("experts_par", false), ("experts_outer_only", true)] {
            let mut t: Vec<f64> = (0..3).map(|_| routed_once(outer_only)).collect();
            t.sort_by(f64::total_cmp);
            let ms = t[1];
            p(format!(
                "step={name} ms={ms:.1} min_ms={:.1} parallel_eff={:.2} serial_routed_ms={serial_routed:.1} threads={}",
                t[0],
                serial_routed / (pools.threads as f64 * ms),
                pools.threads
            ));
        }
        let (sh_par, _) = pools
            .pool
            .install(|| timed(|| moe.shared_forward_batch(xs, rows)));
        p(format!("step=shared_par ms={sh_par:.1}"));
    }

    /// Splits the batched-prefill routed-expert path (one MoE layer, 547
    /// rows, the real Qwen4 expert shapes) into its steps. Prints `MOE_BENCH`
    /// lines for `src=synthetic` (random int4 experts in a temp dir) and
    /// `src=real` (layer 0 of `$CASCADIA_QWEN4_EXPORT`, when set): the
    /// production path's wall per pass (pass 1 = first touch), a serial
    /// per-step attribution on one worker, the effective kernel rate, and the
    /// parallel efficiency with and without nested GEMM regions. Runs on its
    /// own pool of 4 workers, pinned like the server's when that applies.
    ///
    /// `cargo test --release -p cascadia-engine-sparse-moe --lib
    /// bench_moe_batch_steps -- --ignored --nocapture`
    #[test]
    #[ignore = "benchmark; run with --ignored --nocapture"]
    fn bench_moe_batch_steps() {
        const THREADS: usize = 4;
        let (rows, hidden, inter, n_exp, top_k) = (547usize, 2048usize, 512usize, 256usize, 8);
        let pinned = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (mask, why) = bench_pin_mask();
        let pools = BenchPools {
            pool: bench_pool(THREADS, mask, &pinned),
            one: bench_pool(1, mask, &pinned),
            inner: (0..THREADS).map(|_| bench_pool(1, mask, &pinned)).collect(),
            threads: THREADS,
        };
        let workers = 2 * THREADS + 1;
        println!(
            "MOE_BENCH threads={THREADS} pin={} mask={} reason={why} pinned_workers={}/{workers}",
            if mask.is_some() { "applied" } else { "none" },
            mask.map_or("none".to_string(), |m| format!("{m:#x}")),
            pinned.load(Ordering::Relaxed),
        );
        let q8 = q8_path_active();
        println!(
            "MOE_BENCH isa={} q8_path_active={q8} path={}",
            crate::qwen4::qlinear::int4_isa_name(),
            if q8 {
                "u4xs8_q8rows"
            } else {
                "f32_no_q8rows(w1/w3 via int4_gemm_raw on gathered f32 rows)"
            }
        );

        let mut rng = Rng(0xbe9c_0547_0008_0256);
        let by_expert = bench_routing(&mut rng, rows, n_exp, top_k);
        let mut hits: Vec<usize> = by_expert
            .iter()
            .map(|v| v.len())
            .filter(|&n| n > 0)
            .collect();
        hits.sort_unstable();
        let tiles: usize = hits.iter().map(|&n| n.div_ceil(8)).sum();
        let ideal = hits.iter().sum::<usize>() as f64 / 8.0;
        println!(
            "MOE_BENCH rows={rows} hidden={hidden} inter={inter} experts={n_exp} top_k={top_k} active={} one_hit={} hits_min={} hits_median={} hits_max={} tiles={tiles} ideal_tiles={ideal:.1} tile_frag={:.2}",
            hits.len(),
            hits.iter().filter(|&&n| n == 1).count(),
            hits[0],
            hits[hits.len() / 2],
            hits[hits.len() - 1],
            tiles as f64 / ideal
        );
        let xs: Vec<f32> = (0..rows * hidden).map(|_| rng.f()).collect();
        let quant = ShellQuant::resolve(hidden);

        // src=synthetic
        {
            let dir = tempfile::tempdir().unwrap();
            let (gen_ms, experts) = timed(|| {
                (0..n_exp)
                    .map(|i| {
                        Qwen4Expert::Mmap(random_mmap_expert(
                            dir.path(),
                            i,
                            hidden,
                            inter,
                            &mut rng,
                        ))
                    })
                    .collect::<Vec<_>>()
            });
            println!("MOE_BENCH src=synthetic step=write_and_open ms={gen_ms:.0} shared_inter={inter} shell={quant:?}");
            let moe = random_shell_moe(
                &mut rng,
                (hidden, inter, inter, n_exp, top_k),
                quant,
                |_| experts,
            );
            bench_source("synthetic", &moe, &xs, rows, &by_expert, &pools);
        }

        // src=real: layer 0 of an int4_bin export.
        let Some(export) = std::env::var_os("CASCADIA_QWEN4_EXPORT") else {
            println!("MOE_BENCH src=real skipped reason=CASCADIA_QWEN4_EXPORT_unset");
            return;
        };
        let export = std::path::PathBuf::from(export);
        let m = match crate::qwen4::loader::read_manifest(&export) {
            Ok(m) => m,
            Err(e) => {
                println!("MOE_BENCH src=real skipped reason=manifest_unreadable error={e}");
                return;
            }
        };
        if m.experts_format != "int4_bin" {
            println!(
                "MOE_BENCH src=real skipped reason=experts_format_{}_not_int4_bin",
                m.experts_format
            );
            return;
        }
        if (m.hidden_size, m.moe_intermediate_size, m.num_experts) != (hidden, inter, n_exp) {
            println!(
                "MOE_BENCH src=real skipped reason=shape_mismatch hidden={} inter={} experts={}",
                m.hidden_size, m.moe_intermediate_size, m.num_experts
            );
            return;
        }
        let shared_inter = m.shared_expert_intermediate_size;
        let layer = export.join("experts").join("layer_00");
        let (open_ms, experts) = timed(|| {
            (0..n_exp)
                .map(|e| {
                    let path = layer.join(format!("expert_{e:03}.bin"));
                    MmapExpert::open(&path, hidden, inter)
                        .map(Qwen4Expert::Mmap)
                        .map_err(|err| format!("{}: {err}", path.display()))
                })
                .collect::<Result<Vec<_>, String>>()
        });
        let experts = match experts {
            Ok(v) => v,
            Err(e) => {
                println!("MOE_BENCH src=real skipped reason=open_failed error={e}");
                return;
            }
        };
        println!(
            "MOE_BENCH src=real step=open ms={open_ms:.0} layer=0 shared_inter={shared_inter} shell={quant:?} (pass 1 may read from disk if layer 0 is not in the page cache)"
        );
        let moe = random_shell_moe(
            &mut rng,
            (hidden, inter, shared_inter, n_exp, top_k),
            quant,
            |_| experts,
        );
        bench_source("real", &moe, &xs, rows, &by_expert, &pools);
    }
}
