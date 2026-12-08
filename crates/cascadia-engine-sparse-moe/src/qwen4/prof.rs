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
//!   * `QLinear::forward_vec` calls (each one rayon-dispatched GEMV for the
//!     shell projections, router, shared expert and `lm_head`; mmap routed
//!     experts are not counted), and `regions`: those plus every other rayon
//!     parallel region of decode (HC GEMVs, routed experts, GDN recurrence,
//!     QSA attention).
//!
//! Batched prefill (`forward_batch_impl` with `rows > 1`) is NOT timed, except
//! the head call that turns its last row into logits: that call is timed (and
//! shows in the head's `[n=..]` count) but is not counted as a token. A
//! one-row prefill goes through the decode path and is counted as a token.
//!
//! Output: one `QWEN4_PROF ...` line on stderr per window — every
//! [`DUMP_EVERY`] decoded tokens, and at the next `reset()` (the start of the
//! next request) for the tail of the previous one. Counters are cleared after
//! each line, so every line covers only its own window.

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
pub const FINAL_MIX: usize = 15; // head, outside WALL
pub const OV_HEAD: usize = 16; // head, outside WALL
pub const LM_HEAD: usize = 17; // head, outside WALL
pub const WALL: usize = 18; // whole layer loop of one token — the denominator
const N: usize = 19;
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
    GLOBAL.lap(bucket, t);
}

/// Count one decoded token (no-op when disabled).
#[inline]
pub fn note_token() {
    if enabled() {
        GLOBAL.note_token();
    }
}

/// Count one `QLinear::forward_vec` GEMV dispatch (no-op when disabled).
#[inline]
pub fn note_gemv() {
    if enabled() {
        GLOBAL.note_gemv();
    }
}

/// Count `n` rayon parallel regions of single-token decode that are not
/// `forward_vec` GEMVs (no-op when disabled).
#[inline]
pub fn note_par(n: u64) {
    if enabled() {
        GLOBAL.note_par(n);
    }
}

/// Count `n` routed-expert read-ahead hints issued in decode (no-op when
/// disabled).
#[inline]
pub fn note_hints(n: u64) {
    if enabled() {
        GLOBAL.note_hints(n);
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
    let parts: u64 = LAYER_PARTS.iter().map(|&i| w.ns[i]).sum();
    for (i, name) in NAMES.iter().enumerate().take(WALL) {
        let _ = write!(s, " {name}={:.2}ms({:.1}%)", ms_tok(w.ns[i]), pct(w.ns[i]));
        if i >= FINAL_MIX {
            let _ = write!(s, "[n={}]", w.calls[i]);
        }
    }
    let other = w.ns[WALL].saturating_sub(parts);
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
}
