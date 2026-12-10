//! Opt-in GPU keep-alive for the qwen35 pipeline ranks (`--gpu-keepalive-ms <N>`, or the
//! `CASCADIA_QWEN36_GPU_KEEPALIVE_MS` env var when the flag is 0).
//!
//! Measured on the 122B 3-rank Intel iGPU pipeline: a stage's infer is p50 ~33 ms but p95
//! 250-550 ms on every rank, while a standalone loop on the same stage has no gaps (p99 57 ms).
//! Inserting a 70 ms sleep between infers — what a rank in a 3-stage lockstep pipeline sees —
//! reproduces it (16% of steps take ~570 ms; frequency pinning does not help), and running a
//! tiny infer (~1.7 ms) every few ms during the gap removes the stalls entirely (p99 68 ms): an
//! idle device holding a 20-25 GB stage is charged ~0.5 s on its next real infer. So, while a
//! rank is blocked on the network — a relay waiting for its next upstream frame or for its
//! downstream TOKEN, rank 0 waiting for the downstream token — one worker thread keeps the
//! device busy with a synthetic infer every `N` ms. When the wait ends, the rank waits for a
//! synthetic infer that is still running before its real stage infer, so the two do not overlap.
//! That wait is bounded ([`END_WAIT_BOUND`]): if the synthetic infer runs longer than that (a
//! wedged GPU), the rank continues and the two can overlap. With the 2 ms period the 122B
//! 3-stage chain went from 3.0 to 10.6 tok/s.
//!
//! Nothing is compiled or spawned when the period is off (the default) or on `--total 1`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use tracing::warn;

/// Fallback for the `--gpu-keepalive-ms` flag: milliseconds between synthetic infers while
/// waiting (unset / 0 = off). Read only when the flag is 0.
pub const KEEPALIVE_ENV: &str = "CASCADIA_QWEN36_GPU_KEEPALIVE_MS";

/// A wait longer than this is the idle gap BETWEEN tasks (a relay parks on its upstream socket
/// indefinitely), not between steps: the worker stops firing until the next wait begins, so an
/// idle chain does not spin its GPUs forever.
pub const MAX_CONTINUOUS_WAIT: Duration = Duration::from_secs(2);

/// The longest time that [`KeepAlive::end_wait`] waits for the synthetic infer in flight. A healthy
/// one takes ~2 ms, or ~0.5 s when the device was idle before it. Only a wedged GPU takes longer,
/// and the step path must not hang on it.
pub const END_WAIT_BOUND: Duration = Duration::from_secs(1);

/// The longest time that `Drop` waits for the worker thread. After it the thread is detached, so a
/// wedged GPU cannot stop the process from exiting.
pub const DROP_BOUND: Duration = Duration::from_secs(2);

/// The longest time that the worker sleeps before it checks again if it must stop.
const STOP_CHECK_INTERVAL: Duration = Duration::from_millis(50);

/// Width of the synthetic model's `[1, SYNTHETIC_WIDTH]` f32 input.
pub const SYNTHETIC_WIDTH: usize = 16;

/// The env var's value as a period: `None` for unset, empty, 0, or anything that is not a
/// positive integer number of milliseconds. A value that does not parse is logged, so that an
/// operator can tell a typing error from the default.
pub fn parse_keepalive_ms(raw: Option<&str>) -> Option<Duration> {
    let raw = raw.filter(|s| !s.trim().is_empty())?;
    match raw.trim().parse::<u64>() {
        Ok(ms) => (ms > 0).then(|| Duration::from_millis(ms)),
        Err(_) => {
            warn!(
                value = %raw,
                "CASCADIA_QWEN36_GPU_KEEPALIVE_MS is not a number of milliseconds (e.g. 2); \
                 keep-alive stays OFF"
            );
            None
        }
    }
}

/// The configured period: the flag when it is non-zero, else [`KEEPALIVE_ENV`] from the
/// process environment, else off.
pub fn resolve_period(flag_ms: u64) -> Option<Duration> {
    if flag_ms > 0 {
        return Some(Duration::from_millis(flag_ms));
    }
    parse_keepalive_ms(std::env::var(KEEPALIVE_ENV).ok().as_deref())
}

/// Minimal OpenVINO IR (v11): `Parameter f32 [1,16] -> Add(Const f32 [1,16]) -> Result`. The
/// constant's 64 bytes live at offset 0 of the companion `.bin` ([`synthetic_ir_bin`]).
pub fn synthetic_ir_xml() -> String {
    let w = SYNTHETIC_WIDTH;
    let dims = format!("<dim>1</dim><dim>{w}</dim>");
    format!(
        r#"<?xml version="1.0"?>
<net name="cascadia_qwen36_keepalive" version="11">
	<layers>
		<layer id="0" name="x" type="Parameter" version="opset1">
			<data shape="1,{w}" element_type="f32"/>
			<output>
				<port id="0" precision="FP32" names="x">{dims}</port>
			</output>
		</layer>
		<layer id="1" name="c" type="Const" version="opset1">
			<data element_type="f32" shape="1,{w}" offset="0" size="{size}"/>
			<output>
				<port id="0" precision="FP32">{dims}</port>
			</output>
		</layer>
		<layer id="2" name="add" type="Add" version="opset1">
			<data auto_broadcast="numpy"/>
			<input>
				<port id="0" precision="FP32">{dims}</port>
				<port id="1" precision="FP32">{dims}</port>
			</input>
			<output>
				<port id="2" precision="FP32" names="y">{dims}</port>
			</output>
		</layer>
		<layer id="3" name="y" type="Result" version="opset1">
			<input>
				<port id="0" precision="FP32">{dims}</port>
			</input>
		</layer>
	</layers>
	<edges>
		<edge from-layer="0" from-port="0" to-layer="2" to-port="0"/>
		<edge from-layer="1" from-port="0" to-layer="2" to-port="1"/>
		<edge from-layer="2" from-port="2" to-layer="3" to-port="0"/>
	</edges>
</net>
"#,
        size = w * 4
    )
}

/// The synthetic IR's weights: `SYNTHETIC_WIDTH` f32 ones, little-endian.
pub fn synthetic_ir_bin() -> Vec<u8> {
    std::iter::repeat_n(1.0f32.to_le_bytes(), SYNTHETIC_WIDTH)
        .flatten()
        .collect()
}

/// Write `keepalive.xml` + `keepalive.bin` under `dir` (created if needed); returns the xml path.
pub fn write_synthetic_ir(dir: &Path) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let xml = dir.join("keepalive.xml");
    std::fs::write(&xml, synthetic_ir_xml())?;
    std::fs::write(dir.join("keepalive.bin"), synthetic_ir_bin())?;
    Ok(xml)
}

/// What the worker and the step path share.
#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    /// Notified when `in_flight` clears.
    changed: Condvar,
}

#[derive(Default)]
struct State {
    /// Start of the current wait; `None` when the rank does not wait.
    wait_started: Option<Instant>,
    /// The worker runs a synthetic infer. Set under the same lock as the check of `wait_started`.
    in_flight: bool,
    /// The worker must exit.
    stop: bool,
    /// `Drop` gave up on the worker: it must leak `infer`, not drop it. A native destructor must
    /// not run on a faulted device from a stray thread.
    detached: bool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The keep-alive worker: one thread that runs `infer` every `period` while [`begin_wait`] has
/// been called more recently than [`end_wait`], and parks otherwise. Owns the synthetic request
/// through the closure, so the stage requests are never touched from this thread.
///
/// [`begin_wait`]: KeepAlive::begin_wait
/// [`end_wait`]: KeepAlive::end_wait
pub struct KeepAlive {
    shared: Arc<Shared>,
    failed: Arc<AtomicBool>,
    infers: Arc<AtomicU64>,
    /// µs per keep-alive infer, drained by the profiler (`ka.infer`); only filled when asked.
    samples: Arc<Mutex<Vec<f64>>>,
    thread: Option<JoinHandle<()>>,
}

impl KeepAlive {
    /// Start the worker. `infer` runs one synthetic inference (`Err` ⇒ the worker logs once and
    /// stops; [`is_alive`](Self::is_alive) then reads false). `record_samples` keeps per-infer µs
    /// for the profiler.
    pub fn spawn<F>(period: Duration, record_samples: bool, infer: F) -> Self
    where
        F: FnMut() -> Result<(), String> + Send + 'static,
    {
        Self::spawn_with_max_wait(period, record_samples, MAX_CONTINUOUS_WAIT, infer)
    }

    /// [`spawn`](Self::spawn) with the limit that [`MAX_CONTINUOUS_WAIT`] sets.
    fn spawn_with_max_wait<F>(
        period: Duration,
        record_samples: bool,
        max_wait: Duration,
        mut infer: F,
    ) -> Self
    where
        F: FnMut() -> Result<(), String> + Send + 'static,
    {
        let shared = Arc::new(Shared::default());
        let failed = Arc::new(AtomicBool::new(false));
        let infers = Arc::new(AtomicU64::new(0));
        let samples: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
        let period = period.max(Duration::from_millis(1));
        let (sh, f, n, smp) = (
            Arc::clone(&shared),
            Arc::clone(&failed),
            Arc::clone(&infers),
            Arc::clone(&samples),
        );
        let thread = thread::Builder::new()
            .name("qwen36-gpu-keepalive".into())
            .spawn(move || {
                loop {
                    let mut st = sh.lock();
                    if st.stop {
                        break;
                    }
                    let Some(started) = st.wait_started else {
                        drop(st);
                        // Parked until `begin_wait` unparks us (or the period elapses).
                        thread::park_timeout(period);
                        continue;
                    };
                    if started.elapsed() > max_wait {
                        drop(st);
                        // Between tasks, not between steps: stay quiet until this wait ends.
                        thread::park_timeout(period);
                        continue;
                    }
                    // From here `end_wait` waits for this infer.
                    st.in_flight = true;
                    drop(st);
                    let t0 = Instant::now();
                    let result = infer();
                    if result.is_ok() {
                        n.fetch_add(1, Ordering::Relaxed);
                        if record_samples {
                            smp.lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push(t0.elapsed().as_micros() as f64);
                        }
                    }
                    sh.lock().in_flight = false;
                    sh.changed.notify_all();
                    if let Err(e) = result {
                        warn!(error = %e, "qwen35 GPU keep-alive infer failed; keep-alive OFF");
                        f.store(true, Ordering::Release);
                        break;
                    }
                    // The period, cut short by `stop`. Not a Condvar timeout: on Windows that
                    // rounds up to the clock tick (~15 ms). `thread::sleep` is precise there.
                    let t0 = Instant::now();
                    while !sh.lock().stop {
                        let left = period.saturating_sub(t0.elapsed());
                        if left.is_zero() {
                            break;
                        }
                        thread::sleep(left.min(STOP_CHECK_INTERVAL));
                    }
                }
                if sh.lock().detached {
                    std::mem::forget(infer);
                }
            })
            .ok();
        if thread.is_none() {
            warn!("qwen35 GPU keep-alive: thread spawn failed; keep-alive OFF");
            failed.store(true, Ordering::Release);
        }
        Self {
            shared,
            failed,
            infers,
            samples,
            thread,
        }
    }

    /// A blocking network wait starts: fire synthetic infers until [`end_wait`](Self::end_wait).
    /// Each call starts a new [`MAX_CONTINUOUS_WAIT`] limit.
    pub fn begin_wait(&self) {
        self.shared.lock().wait_started = Some(Instant::now());
        if let Some(t) = &self.thread {
            t.thread().unpark();
        }
    }

    /// The wait returned: start no more synthetic infers, and wait for the one in flight, at most
    /// [`END_WAIT_BOUND`]. After that bound it returns, and the infer can still be running.
    pub fn end_wait(&self) {
        let mut st = self.shared.lock();
        st.wait_started = None;
        let _ = self
            .shared
            .changed
            .wait_timeout_while(st, END_WAIT_BOUND, |st| st.in_flight);
    }

    /// Keep-alive infers since the last call (then zero).
    pub fn take_infers(&self) -> u64 {
        self.infers.swap(0, Ordering::Relaxed)
    }

    /// Recorded per-infer µs since the last call (then empty).
    pub fn take_samples(&self) -> Vec<f64> {
        std::mem::take(&mut *self.samples.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// False once the worker has given up (infer error / spawn failure).
    pub fn is_alive(&self) -> bool {
        !self.failed.load(Ordering::Acquire)
    }
}

impl Drop for KeepAlive {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let deadline = Instant::now() + DROP_BOUND;
            while !t.is_finished() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(1));
            }
            if t.is_finished() {
                let _ = t.join();
            } else {
                self.shared.lock().detached = true;
                warn!("qwen35 GPU keep-alive thread did not stop in time; thread and model leaked");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values that do not parse are only in the log test below. A call on this thread, which
    /// has no subscriber, can turn the warning off for the whole process.
    #[test]
    fn env_value_parses_positive_millis_only() {
        assert_eq!(parse_keepalive_ms(None), None);
        assert_eq!(parse_keepalive_ms(Some("")), None);
        assert_eq!(parse_keepalive_ms(Some("0")), None);
        assert_eq!(
            parse_keepalive_ms(Some(" 5 ")),
            Some(Duration::from_millis(5))
        );
    }

    /// Collects the fields of each event as text.
    struct Capture(Arc<Mutex<Vec<String>>>);

    impl tracing::Subscriber for Capture {
        fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut line = event.metadata().level().to_string();
            event.record(&mut |f: &tracing::field::Field, v: &dyn std::fmt::Debug| {
                line.push_str(&format!(" {f}={v:?}"));
            });
            self.0.lock().unwrap().push(line);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// A value that does not parse gives one warn line with the variable and the value. Unset,
    /// empty, 0 and a correct value give none.
    #[test]
    fn env_value_that_does_not_parse_is_logged() {
        let warnings = |raw: Option<&str>| {
            let lines = Arc::new(Mutex::new(Vec::new()));
            let period = tracing::subscriber::with_default(Capture(Arc::clone(&lines)), || {
                parse_keepalive_ms(raw)
            });
            let lines = lines.lock().unwrap().clone();
            (period, lines)
        };
        for raw in ["2ms", "-5", "x"] {
            let (period, lines) = warnings(Some(raw));
            assert_eq!(period, None, "{raw}");
            assert_eq!(lines.len(), 1, "{raw}: {lines:?}");
            assert!(lines[0].starts_with("WARN"), "{lines:?}");
            assert!(lines[0].contains(KEEPALIVE_ENV), "{lines:?}");
            assert!(lines[0].contains(&format!("value={raw}")), "{lines:?}");
        }
        for raw in [None, Some(""), Some(" "), Some("0"), Some(" 5 ")] {
            assert_eq!(warnings(raw).1, Vec::<String>::new(), "{raw:?}");
        }
    }

    /// The flag wins when set; 0 defers to the env var (which the test does not set, so: off).
    #[test]
    fn flag_takes_precedence_over_the_env_fallback() {
        assert_eq!(resolve_period(2), Some(Duration::from_millis(2)));
        if std::env::var_os(KEEPALIVE_ENV).is_none() {
            assert_eq!(resolve_period(0), None);
        }
    }

    #[test]
    fn synthetic_ir_is_consistent() {
        let xml = synthetic_ir_xml();
        for needle in [
            r#"type="Parameter""#,
            r#"type="Const""#,
            r#"type="Add""#,
            r#"type="Result""#,
            r#"shape="1,16""#,
            r#"offset="0" size="64""#,
            r#"version="11""#,
        ] {
            assert!(xml.contains(needle), "missing {needle}");
        }
        assert_eq!(xml.matches("<edge ").count(), 3);
        assert_eq!(synthetic_ir_bin().len(), SYNTHETIC_WIDTH * 4);
        let dir = tempfile::tempdir().unwrap();
        let xml_path = write_synthetic_ir(&dir.path().join("ka")).unwrap();
        assert!(xml_path.ends_with("keepalive.xml"));
        assert_eq!(
            std::fs::read(xml_path.with_extension("bin")).unwrap().len(),
            64
        );
    }

    /// The worker fires only between `begin_wait` and `end_wait`, counts what it fired, and
    /// stops cleanly on drop. The two sleeps only give a faulty worker time to fire: a slow machine
    /// cannot make the test fail.
    #[test]
    fn worker_fires_only_while_waiting() {
        let fired = Arc::new(AtomicU64::new(0));
        let f = Arc::clone(&fired);
        let ka = KeepAlive::spawn(Duration::from_millis(1), true, move || {
            f.fetch_add(1, Ordering::Relaxed);
            Ok(())
        });
        thread::sleep(Duration::from_millis(30));
        assert_eq!(fired.load(Ordering::Relaxed), 0, "idle before any wait");
        ka.begin_wait();
        wait_until("fired during the wait", || {
            fired.load(Ordering::Relaxed) > 0
        });
        ka.end_wait();
        // The worker updates its counters before it clears `in_flight`.
        wait_until("no infer in flight", || !ka.shared.lock().in_flight);
        let n = ka.take_infers();
        assert_eq!(n, fired.load(Ordering::Relaxed));
        assert_eq!(ka.take_samples().len() as u64, n);
        assert_eq!(ka.take_infers(), 0, "take resets");
        thread::sleep(Duration::from_millis(40));
        assert_eq!(fired.load(Ordering::Relaxed), n, "idle after the wait");
        assert!(ka.is_alive());
        drop(ka);
    }

    /// Poll `cond` until it is true. Fails after a deadline that only a hang can reach.
    fn wait_until(what: &str, cond: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !cond() {
            assert!(Instant::now() < deadline, "timed out: {what}");
            thread::sleep(Duration::from_millis(1));
        }
    }

    /// `end_wait` returns only after the synthetic infer that runs at that moment has ended.
    #[test]
    fn end_wait_waits_for_the_infer_in_flight() {
        let busy = Arc::new(AtomicBool::new(false));
        let b = Arc::clone(&busy);
        let ka = KeepAlive::spawn(Duration::from_millis(1), false, move || {
            b.store(true, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(20));
            b.store(false, Ordering::SeqCst);
            Ok(())
        });
        for _ in 0..5 {
            ka.begin_wait();
            wait_until("an infer starts", || busy.load(Ordering::SeqCst));
            ka.end_wait();
            assert!(!busy.load(Ordering::SeqCst), "infer overlaps the next step");
        }
    }

    /// An infer that never returns holds `end_wait` for its bound, not forever.
    #[test]
    fn end_wait_is_bounded_when_the_infer_blocks() {
        let (started_tx, started) = std::sync::mpsc::channel();
        let (release, blocked) = std::sync::mpsc::channel::<()>();
        let ka = KeepAlive::spawn(Duration::from_millis(1), false, move || {
            let _ = started_tx.send(());
            let _ = blocked.recv();
            Ok(())
        });
        ka.begin_wait();
        started.recv().unwrap();
        let (done_tx, done) = std::sync::mpsc::channel();
        thread::scope(|s| {
            s.spawn(|| {
                ka.end_wait();
                let _ = done_tx.send(());
            });
            let returned = done.recv_timeout(END_WAIT_BOUND + Duration::from_secs(10));
            drop(release);
            assert!(returned.is_ok(), "end_wait did not return");
        });
    }

    /// A wait longer than the limit goes quiet. The next wait fires again, also when it begins
    /// immediately after the end of the first one.
    #[test]
    fn a_new_wait_fires_again_after_the_limit() {
        let max_wait = Duration::from_millis(500);
        let fired = Arc::new(AtomicU64::new(0));
        let f = Arc::clone(&fired);
        let ka =
            KeepAlive::spawn_with_max_wait(Duration::from_millis(1), false, max_wait, move || {
                f.fetch_add(1, Ordering::SeqCst);
                Ok(())
            });
        for _ in 0..2 {
            let before = fired.load(Ordering::SeqCst);
            ka.begin_wait();
            wait_until("the new wait fires", || {
                fired.load(Ordering::SeqCst) > before
            });
            // Quiet: no infer for 100 periods.
            let last = std::cell::Cell::new((fired.load(Ordering::SeqCst), Instant::now()));
            wait_until("the worker goes quiet", || {
                let n = fired.load(Ordering::SeqCst);
                if n != last.get().0 {
                    last.set((n, Instant::now()));
                }
                last.get().1.elapsed() > Duration::from_millis(100)
            });
            ka.end_wait();
        }
    }

    /// Drop `ka` on another thread. Returns false when the drop takes 10 s more than its bound.
    fn drop_returns(ka: KeepAlive) -> bool {
        let (done_tx, done) = std::sync::mpsc::channel();
        thread::spawn(move || {
            drop(ka);
            let _ = done_tx.send(());
        });
        done.recv_timeout(DROP_BOUND + Duration::from_secs(10))
            .is_ok()
    }

    /// A 2 ms period is not rounded up to the Windows clock tick of ~15 ms: 10 periods take less
    /// than 100 ms at least once. Only Windows can fail this test.
    #[test]
    fn a_short_period_is_not_rounded_up() {
        let starts = Arc::new(Mutex::new(Vec::new()));
        let s = Arc::clone(&starts);
        let ka = KeepAlive::spawn_with_max_wait(
            Duration::from_millis(2),
            false,
            Duration::from_secs(60),
            move || {
                s.lock().unwrap().push(Instant::now());
                Ok(())
            },
        );
        ka.begin_wait();
        wait_until("10 short periods in a row", || {
            let starts = starts.lock().unwrap();
            starts
                .windows(11)
                .any(|w| w[10] - w[0] < Duration::from_millis(100))
        });
    }

    /// Drop does not wait for the rest of the period: the worker ends and frees its model. The
    /// period is the largest one that the flag accepts.
    #[test]
    fn drop_interrupts_a_long_period() {
        let model = Arc::new(());
        let m = Arc::clone(&model);
        let ka = KeepAlive::spawn(Duration::from_millis(u64::MAX), false, move || {
            let _ = &m;
            Ok(())
        });
        ka.begin_wait();
        wait_until("the first infer ends", || ka.take_infers() > 0);
        assert!(drop_returns(ka), "drop waits for the period");
        assert_eq!(Arc::strong_count(&model), 1, "the worker ended");
    }

    /// An infer that never returns holds Drop for its bound, not forever. When the infer returns
    /// later, the worker leaks its model and does not run the destructor.
    #[test]
    fn drop_detaches_a_blocked_infer() {
        let model = Arc::new(());
        let m = Arc::clone(&model);
        let (started_tx, started) = std::sync::mpsc::channel();
        let (release, blocked) = std::sync::mpsc::channel::<()>();
        let ka = KeepAlive::spawn(Duration::from_millis(1), false, move || {
            let _ = &m;
            let _ = started_tx.send(());
            let _ = blocked.recv();
            Err("device lost".into())
        });
        let worker = Arc::downgrade(&ka.shared);
        ka.begin_wait();
        started.recv().unwrap();
        assert!(drop_returns(ka), "drop waits for the blocked infer");
        drop(release);
        wait_until("the detached worker ends", || worker.strong_count() == 0);
        assert_eq!(Arc::strong_count(&model), 2, "the model is leaked");
    }

    #[test]
    fn worker_gives_up_on_infer_error() {
        let ka = KeepAlive::spawn(Duration::from_millis(1), false, || Err("boom".into()));
        ka.begin_wait();
        let deadline = Instant::now() + Duration::from_secs(2);
        while ka.is_alive() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(5));
        }
        assert!(!ka.is_alive());
        assert_eq!(ka.take_infers(), 0);
    }
}
