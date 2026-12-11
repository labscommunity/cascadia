//! Per-token decode profiler for Qwen4-MoE, gated by `CASCADIA_QWEN4_PROFILE`.
//!
//! Mirrors GLM-5.2's `CASCADIA_GLM5_PROFILE` ([`crate::glm::prof`]). When the
//! env var is unset (or `0`/`false`/`no`/`off`), every entry point is a no-op
//! behind a cached bool: [`start`] returns `None` without reading the clock and
//! [`lap`] on `None` does nothing, so it is safe to leave wired into the hot
//! path in release builds. It only measures; it never changes what is computed.
//!
//! What is timed (wall time, cumulative ns, plus a call count per section):
//!   * single-token decode (`forward_one_token_impl`): PLE, attention-side HC
//!     mix, GDN layers, QSA layers, HC inject/residual (attention + MLP side),
//!     MLP-side HC mix, MoE total, and the whole layer loop (`WALL`);
//!   * inside the MoE (`forward_token`): router (route + sort), the
//!     per-expert prefetch hints, the routed-expert compute, and the shared
//!     expert — subsets of the MoE total;
//!   * the head (`head_logits`): final HC mixer, OV head call, CPU `lm_head`
//!     (outside `WALL`; the call counts say which head path ran);
//!   * inside a GDN layer: projections, conv + norm, recurrence, out_proj —
//!     subsets of `gdn`;
//!   * inside a QSA layer: q/k/v/indexer projections (`qsa_proj`), the
//!     per-row attention step split three ways — indexer q norm/rope and
//!     group scoring (`qsa_score`), top-k group selection and the position
//!     list (`qsa_select`), and the rest (`qsa_sdpa`: q/k norm + rope, KV
//!     append, indexer K push, per-head softmax over the chosen positions,
//!     gate) — and o_proj (`qsa_out`); all subsets of `qsa`. Score and select
//!     run only past the dense window. The step laps its own timer, so decode
//!     and batched prefill split it the same way;
//!   * `QLinear::forward_vec` calls (each one rayon-dispatched GEMV for the
//!     shell projections, router, shared expert and `lm_head`; mmap routed
//!     experts are not counted), and `regions`: those plus every other rayon
//!     parallel region of decode (HC GEMVs, routed experts, GDN recurrence,
//!     QSA attention).
//!
//! Batched prefill (`forward_batch_impl` with `rows > 1`) is timed with the
//! same sections, into a separate instance: while its layer loop runs, a
//! thread-local phase flag ([`phase_if`]) routes every lap and count taken on
//! that thread to the prefill instance, so decode windows never see prompt
//! time. Each batched call prints one `QWEN4_PROF prefill rows=..` line
//! ([`format_prefill_line`]) with totals in ms, then clears that instance. In
//! prefill, `gemv` also counts the batched `QLinear::forward_batch` GEMMs, and
//! `regions` adds the HC mixes (3 per row per mix) and the GDN recurrence; the
//! routed experts' and QSA's own regions are not counted. The head call that
//! turns the last prompt row into logits runs after the batch and stays in the
//! decode instance: it is timed (and shows in the head's `[n=..]` count) but is
//! not counted as a token. A one-row prefill goes through the decode path and
//! is counted as a token.
//!
//! Output: one `QWEN4_PROF window|reset ...` line on stderr per decode window —
//! every [`DUMP_EVERY`] decoded tokens, and at the next `reset()` (the start of
//! the next request) for the tail of the previous one — plus one
//! `QWEN4_PROF prefill ...` line per batched prefill call. Counters are cleared
//! after each line, so every line covers only its own window or call.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use crate::inkling::ov_head::OvHeadStats;

pub const PLE: usize = 0;
pub const ATTN_MIX: usize = 1;
pub const GDN: usize = 2;
pub const QSA: usize = 3;
pub const INJECT: usize = 4;
pub const MLP_MIX: usize = 5;
pub const MOE: usize = 6;
pub const ROUTER: usize = 7; // subset of MOE
pub const EXPERTS: usize = 8; // subset of MOE
pub const SHARED: usize = 9; // subset of MOE
pub const PREFETCH: usize = 10; // subset of MOE: the routed experts' prefetch hints
pub const GDN_PROJ: usize = 11; // subset of GDN: in_proj qkv, z, a, b
pub const GDN_CONV: usize = 12; // subset of GDN: conv1d + q/k norm
pub const GDN_REC: usize = 13; // subset of GDN: the per-head recurrence
pub const GDN_OUT: usize = 14; // subset of GDN: out_proj
pub const QSA_PROJ: usize = 15; // subset of QSA: q, k, v, idx_qk projections
pub const QSA_SCORE: usize = 16; // subset of QSA: indexer q norm/rope + group scoring
pub const QSA_SELECT: usize = 17; // subset of QSA: top-k groups + position list
pub const QSA_SDPA: usize = 18; // subset of QSA: the rest of the per-row attention step
pub const QSA_OUT: usize = 19; // subset of QSA: o_proj
pub const FINAL_MIX: usize = 20; // head, outside WALL
pub const OV_HEAD: usize = 21; // head, outside WALL
pub const LM_HEAD: usize = 22; // head, outside WALL
pub const WALL: usize = 23; // whole layer loop of one token — the denominator
const N: usize = 24;
const NAMES: [&str; N] = [
    "ple",
    "attn_mix",
    "gdn",
    "qsa",
    "inject",
    "mlp_mix",
    "moe",
    "router",
    "experts",
    "shared",
    "prefetch",
    "gdn_proj",
    "gdn_conv",
    "gdn_rec",
    "gdn_out",
    "qsa_proj",
    "qsa_score",
    "qsa_select",
    "qsa_sdpa",
    "qsa_out",
    "final_mix",
    "ov_head",
    "lm_head",
    "WALL",
];
/// Sections that partition `WALL` (the remainder is printed as `other`).
const LAYER_PARTS: [usize; 7] = [PLE, ATTN_MIX, GDN, QSA, INJECT, MLP_MIX, MOE];

/// Decoded tokens per `QWEN4_PROF` window.
pub const DUMP_EVERY: u64 = 64;

/// Cumulative counters for one profiling window.
pub struct Prof {
    ns: [AtomicU64; N],
    calls: [AtomicU64; N],
    tokens: AtomicU64,
    gemv: AtomicU64,
    par: AtomicU64,
    hints: AtomicU64,
}

/// A window's counters, taken (and cleared) by [`Prof::take`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Window {
    pub ns: [u64; N],
    pub calls: [u64; N],
    pub tokens: u64,
    pub gemv: u64,
    /// Parallel regions other than `forward_vec` GEMVs.
    pub par: u64,
    pub hints: u64,
}

impl Prof {
    pub const fn new() -> Self {
        Self {
            ns: [const { AtomicU64::new(0) }; N],
            calls: [const { AtomicU64::new(0) }; N],
            tokens: AtomicU64::new(0),
            gemv: AtomicU64::new(0),
            par: AtomicU64::new(0),
            hints: AtomicU64::new(0),
        }
    }

    /// Add the time since `*t` to `bucket` and restart `*t`; no-op on `None`.
    #[inline]
    pub fn lap(&self, bucket: usize, t: &mut Option<Instant>) {
        if let Some(s) = *t {
            let now = Instant::now();
            self.ns[bucket].fetch_add(now.duration_since(s).as_nanos() as u64, Ordering::Relaxed);
            self.calls[bucket].fetch_add(1, Ordering::Relaxed);
            *t = Some(now);
        }
    }

    pub fn note_token(&self) {
        self.tokens.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_gemv(&self) {
        self.gemv.fetch_add(1, Ordering::Relaxed);
    }

    pub fn note_par(&self, n: u64) {
        self.par.fetch_add(n, Ordering::Relaxed);
    }

    pub fn note_hints(&self, n: u64) {
        self.hints.fetch_add(n, Ordering::Relaxed);
    }

    pub fn tokens(&self) -> u64 {
        self.tokens.load(Ordering::Relaxed)
    }

    /// Read and zero every counter.
    pub fn take(&self) -> Window {
        let mut w = Window::default();
        for i in 0..N {
            w.ns[i] = self.ns[i].swap(0, Ordering::Relaxed);
            w.calls[i] = self.calls[i].swap(0, Ordering::Relaxed);
        }
        w.tokens = self.tokens.swap(0, Ordering::Relaxed);
        w.gemv = self.gemv.swap(0, Ordering::Relaxed);
        w.par = self.par.swap(0, Ordering::Relaxed);
        w.hints = self.hints.swap(0, Ordering::Relaxed);
        w
    }
}

impl Default for Prof {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL: Prof = Prof::new();
/// Batched-prefill counters, kept apart from the decode window in [`GLOBAL`].
static PREFILL: Prof = Prof::new();

thread_local! {
    /// Set while this thread runs a batched-prefill layer loop.
    static IN_PREFILL: Cell<bool> = const { Cell::new(false) };
}

/// `prefill` when this thread is inside a prefill phase, else `decode`.
#[inline]
fn route<'a>(decode: &'a Prof, prefill: &'a Prof) -> &'a Prof {
    if IN_PREFILL.with(Cell::get) {
        prefill
    } else {
        decode
    }
}

/// The instance laps and counts on this thread go to right now.
#[inline]
fn current() -> &'static Prof {
    route(&GLOBAL, &PREFILL)
}

/// Restores this thread's previous phase on drop. Holds nothing when the
/// profiler is off.
#[must_use = "the phase ends when the guard is dropped"]
pub struct PhaseGuard {
    prev: Option<bool>,
}

impl Drop for PhaseGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.prev {
            IN_PREFILL.with(|c| c.set(prev));
        }
    }
}

/// When `on`, mark this thread as running prefill (`prefill = true`) or
/// decode (`false`) until the guard drops, then restore the previous phase.
/// Set it inside the `rayon::scope` closure, on the thread that runs the
/// layer loop: a pool worker waiting in a parallel region can pick up another
/// request's layer loop, and that loop sets its own phase. No-op when `!on`.
#[inline]
pub fn phase_if(on: bool, prefill: bool) -> PhaseGuard {
    PhaseGuard {
        prev: on.then(|| IN_PREFILL.with(|c| c.replace(prefill))),
    }
}

/// Cached `CASCADIA_QWEN4_PROFILE` check (read once).
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::glm::env_flag("CASCADIA_QWEN4_PROFILE"))
}

/// `Some(now)` when `on`, else `None` (no clock read).
#[inline]
pub fn start_if(on: bool) -> Option<Instant> {
    on.then(Instant::now)
}

/// [`start_if`] with the cached [`enabled`] flag.
#[inline]
pub fn start() -> Option<Instant> {
    start_if(enabled())
}

/// Accumulate the time since `*t` into `bucket` and restart `*t` (no-op when
/// `t` is `None`, i.e. the profiler is off).
#[inline]
pub fn lap(bucket: usize, t: &mut Option<Instant>) {
    if t.is_some() {
        current().lap(bucket, t);
    }
}

/// Count one decoded token (no-op when disabled).
#[inline]
pub fn note_token() {
    if enabled() {
        current().note_token();
    }
}

/// Count one `QLinear` GEMV (`forward_vec`) or, in prefill, batched GEMM
/// (`forward_batch`) dispatch (no-op when disabled).
#[inline]
pub fn note_gemv() {
    if enabled() {
        current().note_gemv();
    }
}

/// Count `n` rayon parallel regions that are not `QLinear` GEMV/GEMM
/// dispatches (no-op when disabled).
#[inline]
pub fn note_par(n: u64) {
    if enabled() {
        current().note_par(n);
    }
}

/// Count `n` routed-expert read-ahead hints (no-op when disabled).
#[inline]
pub fn note_hints(n: u64) {
    if enabled() {
        current().note_hints(n);
    }
}

/// Print and clear the window once it holds [`DUMP_EVERY`] tokens.
pub fn maybe_dump(ov: Option<OvHeadStats>) {
    if enabled() && GLOBAL.tokens() >= DUMP_EVERY {
        dump("window", ov);
    }
}

/// Print and clear the window if it holds any token (no-op when disabled).
pub fn dump(reason: &str, ov: Option<OvHeadStats>) {
    if !enabled() || GLOBAL.tokens() == 0 {
        return;
    }
    let w = GLOBAL.take();
    eprintln!("{}", format_line(reason, &w, ov));
}

/// Print and clear the prefill instance: one line for a batched call of
/// `rows` rows (no-op when disabled).
pub fn dump_prefill(rows: usize) {
    if !enabled() {
        return;
    }
    let w = PREFILL.take();
    eprintln!("{}", format_prefill_line(rows, &w));
}

/// Append ` name=<v>ms(<pct>%)` for every section before `end`, with `ms`
/// mapping ns to the printed milliseconds and `%` of `WALL`. The head sections
/// (`FINAL_MIX` and later) also get `[n=<calls>]`.
fn write_sections(s: &mut String, w: &Window, ms: impl Fn(u64) -> f64, end: usize) {
    use std::fmt::Write;
    let wall = w.ns[WALL].max(1) as f64;
    for (i, name) in NAMES.iter().enumerate().take(end) {
        let _ = write!(
            s,
            " {name}={:.2}ms({:.1}%)",
            ms(w.ns[i]),
            w.ns[i] as f64 / wall * 100.0
        );
        if i >= FINAL_MIX {
            let _ = write!(s, "[n={}]", w.calls[i]);
        }
    }
}

/// `WALL` minus the sections that partition it.
fn other_ns(w: &Window) -> u64 {
    let parts: u64 = LAYER_PARTS.iter().map(|&i| w.ns[i]).sum();
    w.ns[WALL].saturating_sub(parts)
}

/// One `QWEN4_PROF prefill` line for a batched call of `rows` rows: per-section
/// total ms and % of `WALL`. The head sections are always 0 here (the head runs
/// after the batch, in the decode instance) and are left out.
pub fn format_prefill_line(rows: usize, w: &Window) -> String {
    use std::fmt::Write;
    let ms = |ns: u64| ns as f64 / 1e6;
    let wall_ms = ms(w.ns[WALL]);
    let rows_f = rows.max(1) as f64;
    let rows_per_s = if w.ns[WALL] > 0 {
        rows as f64 / (w.ns[WALL] as f64 / 1e9)
    } else {
        0.0
    };
    let mut s = format!(
        "QWEN4_PROF prefill rows={rows} wall={wall_ms:.2}ms ({:.2}ms/row, {rows_per_s:.1} rows/s)",
        wall_ms / rows_f
    );
    write_sections(&mut s, w, ms, FINAL_MIX);
    let other = other_ns(w);
    let _ = write!(
        s,
        " other={:.2}ms({:.1}%) gemv={} hints={} regions={}",
        ms(other),
        other as f64 / w.ns[WALL].max(1) as f64 * 100.0,
        w.gemv,
        w.hints,
        w.gemv + w.par
    );
    s
}

/// One `QWEN4_PROF` line: per-section ms per token and % of `WALL`.
pub fn format_line(reason: &str, w: &Window, ov: Option<OvHeadStats>) -> String {
    use std::fmt::Write;
    let toks = w.tokens.max(1) as f64;
    let wall = w.ns[WALL].max(1) as f64;
    let ms_tok = |ns: u64| ns as f64 / 1e6 / toks;
    let pct = |ns: u64| ns as f64 / wall * 100.0;
    let mut s = format!(
        "QWEN4_PROF {reason} tokens={} wall={:.2}ms/tok",
        w.tokens,
        ms_tok(w.ns[WALL])
    );
    write_sections(&mut s, w, ms_tok, WALL);
    let other = other_ns(w);
    let _ = write!(
        s,
        " other={:.2}ms({:.1}%) gemv={:.0}/tok hints={:.1}/tok regions={:.0}/tok",
        ms_tok(other),
        pct(other),
        w.gemv as f64 / toks,
        w.hints as f64 / toks,
        (w.gemv + w.par) as f64 / toks
    );
    if let Some(o) = ov {
        let mean = if o.calls > 0 {
            o.call_ns as f64 / o.calls as f64 / 1e6
        } else {
            0.0
        };
        let _ = write!(
            s,
            " ov_total[calls={} mean={:.2}ms fallbacks={}]",
            o.calls, mean, o.fallbacks
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_records_nothing() {
        let p = Prof::new();
        let mut t = start_if(false);
        assert!(t.is_none());
        p.lap(GDN, &mut t);
        p.lap(WALL, &mut t);
        assert_eq!(p.take(), Window::default());
    }

    #[test]
    fn enabled_accumulates_and_take_clears() {
        let p = Prof::new();
        let mut t = start_if(true);
        assert!(t.is_some());
        std::thread::sleep(std::time::Duration::from_millis(2));
        p.lap(MOE, &mut t);
        p.lap(MOE, &mut t);
        p.note_token();
        p.note_gemv();
        p.note_par(1);
        let w = p.take();
        assert!(w.ns[MOE] >= 2_000_000, "moe ns {}", w.ns[MOE]);
        assert_eq!(w.calls[MOE], 2);
        assert_eq!(w.tokens, 1);
        assert_eq!(w.gemv, 1);
        assert_eq!(w.par, 1);
        assert_eq!(w.ns[GDN], 0);
        assert_eq!(p.take(), Window::default());
    }

    #[test]
    fn line_has_prefix_sections_and_ov_stats() {
        let mut w = Window {
            tokens: 2,
            gemv: 10,
            par: 6,
            ..Window::default()
        };
        w.ns[WALL] = 200_000_000;
        w.ns[MOE] = 100_000_000;
        w.ns[LM_HEAD] = 20_000_000;
        w.calls[LM_HEAD] = 2;
        let ov = OvHeadStats {
            calls: 4,
            call_ns: 8_000_000,
            fallbacks: 1,
        };
        let line = format_line("window", &w, Some(ov));
        assert!(line.starts_with("QWEN4_PROF window tokens=2 wall=100.00ms/tok"));
        assert!(line.contains(" moe=50.00ms(50.0%)"), "{line}");
        assert!(line.contains(" lm_head=10.00ms(10.0%)[n=2]"), "{line}");
        assert!(line.contains(" other=50.00ms(50.0%) gemv=5/tok"), "{line}");
        assert!(line.contains(" regions=8/tok"), "{line}");
        assert!(line.contains(" gdn_rec=0.00ms(0.0%) gdn_out="), "{line}");
        assert!(
            line.contains("ov_total[calls=4 mean=2.00ms fallbacks=1]"),
            "{line}"
        );
        assert!(!format_line("reset", &w, None).contains("ov_total"));
    }

    #[test]
    fn decode_line_format_is_unchanged() {
        let mut w = Window {
            tokens: 4,
            gemv: 8,
            par: 4,
            hints: 2,
            ..Window::default()
        };
        w.ns[WALL] = 40_000_000;
        w.ns[GDN] = 10_000_000;
        w.ns[OV_HEAD] = 4_000_000;
        w.calls[OV_HEAD] = 4;
        assert_eq!(
            format_line("window", &w, None),
            "QWEN4_PROF window tokens=4 wall=10.00ms/tok ple=0.00ms(0.0%) \
             attn_mix=0.00ms(0.0%) gdn=2.50ms(25.0%) qsa=0.00ms(0.0%) inject=0.00ms(0.0%) \
             mlp_mix=0.00ms(0.0%) moe=0.00ms(0.0%) router=0.00ms(0.0%) \
             experts=0.00ms(0.0%) shared=0.00ms(0.0%) prefetch=0.00ms(0.0%) \
             gdn_proj=0.00ms(0.0%) gdn_conv=0.00ms(0.0%) gdn_rec=0.00ms(0.0%) \
             gdn_out=0.00ms(0.0%) qsa_proj=0.00ms(0.0%) qsa_score=0.00ms(0.0%) \
             qsa_select=0.00ms(0.0%) qsa_sdpa=0.00ms(0.0%) \
             qsa_out=0.00ms(0.0%) final_mix=0.00ms(0.0%)[n=0] ov_head=1.00ms(10.0%)[n=4] \
             lm_head=0.00ms(0.0%)[n=0] other=7.50ms(75.0%) gemv=2/tok hints=0.5/tok \
             regions=3/tok"
        );
    }

    #[test]
    fn prefill_line_has_totals_rates_and_counts() {
        let mut w = Window {
            gemv: 120,
            par: 30,
            hints: 7,
            ..Window::default()
        };
        w.ns[WALL] = 500_000_000;
        w.ns[MOE] = 250_000_000;
        w.ns[EXPERTS] = 200_000_000;
        w.ns[GDN_REC] = 50_000_000;
        w.ns[QSA] = 100_000_000;
        w.ns[QSA_PROJ] = 20_000_000;
        w.ns[QSA_SCORE] = 40_000_000;
        w.ns[QSA_SELECT] = 10_000_000;
        w.ns[QSA_SDPA] = 25_000_000;
        w.ns[QSA_OUT] = 5_000_000;
        let line = format_prefill_line(100, &w);
        assert_eq!(
            line,
            "QWEN4_PROF prefill rows=100 wall=500.00ms (5.00ms/row, 200.0 rows/s) \
             ple=0.00ms(0.0%) attn_mix=0.00ms(0.0%) gdn=0.00ms(0.0%) qsa=100.00ms(20.0%) \
             inject=0.00ms(0.0%) mlp_mix=0.00ms(0.0%) moe=250.00ms(50.0%) \
             router=0.00ms(0.0%) experts=200.00ms(40.0%) shared=0.00ms(0.0%) \
             prefetch=0.00ms(0.0%) gdn_proj=0.00ms(0.0%) gdn_conv=0.00ms(0.0%) \
             gdn_rec=50.00ms(10.0%) gdn_out=0.00ms(0.0%) qsa_proj=20.00ms(4.0%) \
             qsa_score=40.00ms(8.0%) qsa_select=10.00ms(2.0%) qsa_sdpa=25.00ms(5.0%) \
             qsa_out=5.00ms(1.0%) other=150.00ms(30.0%) \
             gemv=120 hints=7 regions=150"
        );
        // An empty window must not divide by zero.
        let empty = format_prefill_line(0, &Window::default());
        assert!(
            empty.starts_with("QWEN4_PROF prefill rows=0 wall=0.00ms (0.00ms/row, 0.0 rows/s)"),
            "{empty}"
        );
    }

    #[test]
    fn prefill_phase_routes_laps_to_the_prefill_instance() {
        let (decode, prefill) = (Prof::new(), Prof::new());
        let mut t = start_if(true);
        route(&decode, &prefill).lap(GDN_REC, &mut t);
        {
            let _g = phase_if(true, true);
            route(&decode, &prefill).lap(GDN_REC, &mut t);
            route(&decode, &prefill).note_gemv();
            {
                // A decode loop picked up while waiting: back to decode, then
                // the prefill phase is restored.
                let _d = phase_if(true, false);
                route(&decode, &prefill).lap(MOE, &mut t);
            }
            route(&decode, &prefill).lap(WALL, &mut t);
        }
        route(&decode, &prefill).note_token();
        let (d, p) = (decode.take(), prefill.take());
        assert_eq!((d.calls[GDN_REC], d.calls[MOE], d.calls[WALL]), (1, 1, 0));
        assert_eq!((d.tokens, d.gemv), (1, 0));
        assert_eq!((p.calls[GDN_REC], p.calls[MOE], p.calls[WALL]), (1, 0, 1));
        assert_eq!((p.tokens, p.gemv), (0, 1));
    }

    #[test]
    fn phase_guard_is_a_no_op_when_off() {
        let (decode, prefill) = (Prof::new(), Prof::new());
        {
            let _g = phase_if(false, true);
            route(&decode, &prefill).note_gemv();
        }
        assert_eq!(decode.take().gemv, 1);
        assert_eq!(prefill.take(), Window::default());
    }
}
