//! Per-stage Runner.
//!
//! Mirrors `cascadia/worker/runner.py`. Lifecycle:
//!
//! 1. [`Runner::start`] — connect transport, load weights, build engine, warm up.
//!    2a. (first stage)  [`Runner::generate`] — submit task and stream chunks.
//!    2b. (other stages) [`Runner::run_relay_loop`] — drive engine forever.
//! 3. [`Runner::close`].
//!
//! `generate()` is safe to call concurrently. Each call shares the engine
//! through a single mutex; chunks for other tasks emitted during *our*
//! `step()` turns are buffered for their owners, and vice versa.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use cascadia_engine::{
    Builder, Engine, EngineError, EngineFailure, InflightCancel, SubmitAdmission,
};
use cascadia_types::{Chunk, FinishReason, GenerationTask, PeerLayout, ShardSpec, TaskId};
use futures::Stream;
use parking_lot::Mutex;
use tracing::{info, warn};

/// When `generate()` sees this many consecutive empty steps with no new
/// chunks for *any* task, it returns rather than block forever on a
/// misbehaving engine.
const MAX_CONSECUTIVE_EMPTY_STEPS: usize = 3;

/// Delay before a stream that only advanced another task polls again. Long
/// enough to let a busy runtime worker park and drive timers and I/O; short
/// relative to an engine step.
const FOREIGN_YIELD: Duration = Duration::from_millis(1);

/// Cool-off `run_relay_loop` applies after a `step()` returns `Err`, so a
/// persistently-failing engine (dead peer, bad-frame flood, black-holed
/// upstream) is throttled regardless of whether the engine self-throttles.
/// Matches the cadence the sparse-moe / dist_spec workers use for the same
/// situation (`WORKER_BACKOFF`).
const RELAY_ERR_BACKOFF: std::time::Duration = std::time::Duration::from_millis(200);

/// Ceiling on [`Buffers::deferred_cancels`]. Matches the `cancelled`
/// tombstone bound: every engine-lock acquisition drains the queue, so
/// reaching this means the engine is not being locked at all and the
/// cancels are moot anyway — but an unbounded vec on that path would grow
/// for the life of the process.
const MAX_DEFERRED_CANCELS: usize = 4096;

/// Ceiling on [`Buffers::deferred_submits`]. A submit past it is refused at
/// once with [`EngineError::QueueFull`]. Far above any API admission limit;
/// the cap only keeps a caller that ignores those limits from growing the
/// queue without bound while one generation holds the engine.
#[cfg(not(test))]
const MAX_DEFERRED_SUBMITS: usize = 1024;
#[cfg(test)]
const MAX_DEFERRED_SUBMITS: usize = 2;

/// Why [`Runner::run_relay_loop`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelayExit {
    /// The engine slot emptied (clean teardown via [`Runner::close`]).
    SlotEmpty,
    /// A `step()` returned a connection-fatal error; the caller should exit
    /// non-zero so the supervisor rebuilds the stage. Engines that re-link in
    /// place never return one for a lost link.
    ConnectionFatal,
}

// ---------------------------------------------------------------------------
// Shared block_on dispatch + BlockingContextGuard.
//
// Engines call `run_async(handle, fut)` to bridge sync `Engine::step` code
// to async transport futures. There are two contexts:
//
// * **Driver via `ChunkStream::poll_next`** — running on a tokio worker
//   thread that's actively polling an async task. Naked `Handle::block_on`
//   panics with "Cannot start a runtime from within a runtime"; we need
//   `block_in_place` to migrate other tasks off this worker first.
//
// * **Worker via `Runner::run_relay_loop`**, dispatched through
//   `tokio::task::spawn_blocking`. Spawn_blocking threads are NOT polling
//   tasks; `Handle::block_on` works directly. Wrapping with
//   `block_in_place` is unnecessary AND expensive on Windows
//   (empirically ~20 ms per call vs ~5–30 µs the docs would suggest;
//   adds ~60 ms per worker frame round-trip with 3 wire I/O calls).
//
// `run_relay_loop` enters a `BlockingContextGuard` automatically before
// each `step()` so engines get the fast path on workers without any code
// of their own. The driver path leaves the flag clear, so `run_async`
// falls through to `block_in_place + block_on` and stays safe.
// ---------------------------------------------------------------------------

thread_local! {
    static BLOCKING_CONTEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// RAII guard marking the current thread as a `spawn_blocking` worker.
/// `run_async` consults this flag to pick the fastest safe `block_on`
/// variant. Scoped so that if the spawn_blocking thread pool reuses this
/// OS thread for non-blocking work later, the flag resets to its prior
/// value automatically.
pub struct BlockingContextGuard {
    prev: bool,
}

impl BlockingContextGuard {
    pub fn enter() -> Self {
        let prev = BLOCKING_CONTEXT.with(|f| {
            let old = f.get();
            f.set(true);
            old
        });
        Self { prev }
    }
}

impl Drop for BlockingContextGuard {
    fn drop(&mut self) {
        let prev = self.prev;
        BLOCKING_CONTEXT.with(|f| f.set(prev));
    }
}

/// Bridge sync engine code to an async transport future. Engines should
/// call this instead of `Handle::block_on` directly.
pub fn run_async<F: std::future::Future>(handle: &tokio::runtime::Handle, fut: F) -> F::Output {
    if BLOCKING_CONTEXT.with(|f| f.get()) {
        handle.block_on(fut)
    } else if tokio::runtime::Handle::try_current().is_ok() {
        tokio::task::block_in_place(|| handle.block_on(fut))
    } else {
        handle.block_on(fut)
    }
}

#[derive(Default)]
struct Buffers {
    chunks: HashMap<TaskId, VecDeque<Chunk>>,
    cancelled: std::collections::HashSet<TaskId>,
    /// Streams parked because another caller held the engine (#122).
    /// [`EngineGuard`] drains + wakes these on every engine-lock release,
    /// so a parked stream re-polls as soon as the engine may be free.
    /// Registration happens ONLY after a failed `try_lock`, and the
    /// registrant re-checks the lock afterwards, so a release can't slip
    /// between the check and the registration.
    step_wakers: Vec<std::task::Waker>,
    /// Cancels that could not take the engine lock without blocking a
    /// worker thread (#122). Applied by the next holder to ACQUIRE the
    /// engine lock — `submit`, `poll_next`, another `cancel`, or a relay
    /// round — before it does anything else with the engine. That is the
    /// same effective timing a blocking cancel had: a running step can't be
    /// reached through `Engine::cancel` (an engine that ends a running step
    /// early does it through its in-flight handle, signalled without the lock).
    ///
    /// Draining only from `poll_next` was not enough: cancelling the one
    /// in-flight request leaves nobody polling, so its engine-side slot and
    /// KV region stayed occupied until some later request happened along —
    /// hours, on an idle server. A relay-stage runner takes `cancel()`
    /// calls and never polls a stream at all, so the queue there only grew.
    ///
    /// Deduped on push, and capped at [`MAX_DEFERRED_CANCELS`] like the
    /// `cancelled` tombstone set, so a queue that is somehow not being
    /// drained cannot grow without bound.
    deferred_cancels: Vec<TaskId>,
    /// Submits that found the engine busy, for an engine that hands out a
    /// [`SubmitAdmission`]: its refusals were checked without the lock, and
    /// the next engine-lock holder hands these to the engine, after the
    /// deferred cancels, in arrival order. Capped at [`MAX_DEFERRED_SUBMITS`].
    deferred_submits: VecDeque<GenerationTask>,
    /// Queued submits a drain has taken off [`Self::deferred_submits`] and not
    /// yet handed to the engine: they hold a place against the engine's cap
    /// (see [`SubmitAdmission::pending_load`]) that neither the queue nor the
    /// engine's pending count shows in the meantime. Each is lowered in the
    /// same buffers section as the engine's submit of its task, so a cap check
    /// counts the task exactly once.
    handing_over: usize,
    /// Submits to an engine with a [`SubmitAdmission`] that may take the
    /// engine lock and hand their task to the engine directly: each holds a
    /// [`SubmitPlace`] from before it tries the lock until the engine's submit
    /// of its task (lowered in the same buffers section), so a submit queueing
    /// meanwhile counts it against the engine's cap.
    locked_submits: usize,
}

/// One [`Buffers::locked_submits`] place, held by a submit on its way to the
/// engine lock. Released under the buffers lock with the engine's submit
/// ([`Self::release`]), or on drop (a submit that queues instead, or one that
/// unwound).
struct SubmitPlace<'a> {
    slot: &'a EngineSlot,
    held: bool,
}

impl<'a> SubmitPlace<'a> {
    fn take(slot: &'a EngineSlot) -> Self {
        slot.buffers.lock().locked_submits += 1;
        Self { slot, held: true }
    }

    /// Give the place back inside a buffers section the caller holds.
    fn release(&mut self, bufs: &mut Buffers) {
        if std::mem::take(&mut self.held) {
            bufs.locked_submits = bufs.locked_submits.saturating_sub(1);
        }
    }
}

impl Drop for SubmitPlace<'_> {
    fn drop(&mut self) {
        if self.held {
            let mut bufs = self.slot.buffers.lock();
            self.release(&mut bufs);
        }
    }
}

/// The engine, plus the state every release of it has to service: the
/// wakers of the streams parked on contention, and the cancels deferred
/// while it was busy (#122).
///
/// One `Arc<EngineSlot>` is shared by the [`Runner`] and every
/// [`ChunkStream`] it hands out. They used to hold loose `Arc` clones of an
/// engine mutex and a buffers mutex, which is why the release protocol
/// ("drop the engine lock, THEN drain + wake") could only be a convention,
/// re-implemented by hand at six sites and silently skippable at a seventh.
/// Going through [`EngineSlot::lock`] / [`EngineSlot::try_lock`] makes it a
/// property of the type instead: there is no way to hold the engine without
/// holding an [`EngineGuard`], and no way to drop that guard without waking.
struct EngineSlot {
    /// `Mutex<Option<...>>` so `close()` can drop the engine while other
    /// callers hold references to the runner; subsequent calls fail
    /// cleanly with [`EngineError::NotLoaded`].
    ///
    /// Deliberately a SYNC `parking_lot` mutex: `run_relay_loop` takes it
    /// from a `spawn_blocking` thread and `submit` from the blocking pool,
    /// neither of which can await. Contended async callers must park on a
    /// failed `try_lock` rather than block a tokio worker here (#122).
    engine: Mutex<Option<Box<dyn Engine>>>,
    buffers: Mutex<Buffers>,
    /// The engine's [`InflightCancel`] handle, if it hands one out. Taken from the engine
    /// before the engine is installed, and kept outside the engine lock so a cancel can reach an
    /// engine parked in `step()` with that lock held. Its own short lock is a leaf: nothing else is
    /// taken while it is held.
    inflight: Mutex<Option<Arc<InflightCancel>>>,
    /// The engine's [`SubmitAdmission`], if it hands one out: with one, a submit that finds the
    /// engine busy is queued instead of waiting for the lock. Set and cleared with the engine, like
    /// `inflight`; a leaf lock.
    admission: Mutex<Option<Arc<dyn SubmitAdmission>>>,
    /// An engine is in the slot. Read without the engine lock by a submit about to queue; written
    /// with the engine, under the buffers lock, so a queued submit never lands after `close()`
    /// emptied the queue.
    loaded: AtomicBool,
    /// Test hook run once by [`EngineSlot::defer_submit`] between the admission check and
    /// taking the buffers lock, to race a `close()` into that window.
    #[cfg(test)]
    before_queue: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

/// An engine lock that cannot be released without paying what the release
/// owes: draining [`Buffers::step_wakers`] and waking every parked stream.
///
/// Two orderings this encodes, both of which were load-bearing bugs when
/// left to hand-written call sites:
///
/// * **Release, THEN wake.** Waking while the engine lock is still held
///   lets a woken stream re-poll, fail its `try_lock`, and re-park —
///   stranded again, and this time with no one left to wake it. Rust drops
///   struct fields AFTER `Drop::drop` returns, so the inner `parking_lot`
///   guard lives in an `Option` that `drop` explicitly takes and releases
///   first; making it a plain field would reintroduce exactly this bug.
/// * **Wake on unwind too.** A panic inside `step()` unwinds past any
///   straight-line drain. `parking_lot` doesn't poison, so the engine comes
///   out of it usable — but every parked stream waits `Pending` forever,
///   with nothing in the log. A destructor covers that path by
///   construction.
///
/// A failed `try_lock` never produces a guard, so the contended
/// `poll_next` path still returns `Pending` without waking the waker it
/// just registered (which would spin the worker for the holder's step).
struct EngineGuard<'a> {
    slot: &'a EngineSlot,
    /// `Some` for the guard's whole life; taken by `drop` to release the
    /// engine lock before the wake. See the ordering note above.
    guard: Option<parking_lot::MutexGuard<'a, Option<Box<dyn Engine>>>>,
}

impl EngineGuard<'_> {
    /// The engine, or `None` once `close()` has emptied the slot.
    fn engine(&mut self) -> Option<&mut Box<dyn Engine>> {
        self.guard.as_mut().and_then(|g| g.as_mut())
    }

    /// Fill the slot (`start`) or empty it (`close`). An emptied slot makes
    /// every later lock holder fail cleanly with [`EngineError::NotLoaded`];
    /// the outgoing engine is dropped under the lock.
    ///
    /// The engine's [`InflightCancel`] handle is stored first, so a cancel that arrives the moment
    /// the engine is in place already finds it; its [`SubmitAdmission`] likewise.
    ///
    /// Emptying the slot also empties [`Buffers::deferred_submits`]: those tasks never reached an
    /// engine, and each one's stream ends on the teardown error when it next polls the empty slot.
    fn set(&mut self, engine: Option<Box<dyn Engine>>) {
        if let Some(g) = self.guard.as_mut() {
            let handle = engine.as_ref().and_then(|e| e.inflight_cancel());
            // An engine going into service: a handle shut by an earlier close() runs tasks again.
            if let Some(h) = &handle {
                h.reopen();
            }
            *self.slot.inflight.lock() = handle;
            *self.slot.admission.lock() = engine.as_ref().and_then(|e| e.submit_admission());
            {
                // Under the buffers lock, where a submit re-reads `loaded` before it queues: a
                // submit that raced this either queued before the clear or sees the slot empty.
                let mut bufs = self.slot.buffers.lock();
                self.slot.loaded.store(engine.is_some(), Ordering::SeqCst);
                if engine.is_none() {
                    bufs.deferred_submits.clear();
                }
            }
            **g = engine;
        }
    }

    /// Hand the engine what arrived while it was busy, before this holder
    /// does anything else with it: the cancels first (see
    /// [`Buffers::deferred_cancels`]), which free the places their tasks
    /// held, then the queued submits in arrival order (see
    /// [`Buffers::deferred_submits`]). Draining an emptied slot's queues is
    /// still correct: `close()` has run, so there is nothing left to cancel,
    /// and a queued task's stream ends on the teardown error.
    ///
    /// A queued submit the engine refuses (its own pending cap, say) ends
    /// that task's stream with a final error chunk: its caller already has
    /// the stream, so there is no `Err` left to return.
    fn apply_deferred(&mut self) {
        let (cancels, submits) = {
            let mut bufs = self.slot.buffers.lock();
            let submits = std::mem::take(&mut bufs.deferred_submits);
            // Set, not added: one drain at a time (the engine lock), so this
            // also clears what a drain that unwound out of `submit` left.
            bufs.handing_over = submits.len();
            (std::mem::take(&mut bufs.deferred_cancels), submits)
        };
        if cancels.is_empty() && submits.is_empty() {
            return;
        }
        let slot = self.slot;
        let Some(engine) = self.engine() else {
            // `close()` emptied the slot: the taken submits never reach an
            // engine (each stream ends on the teardown error), so they hold
            // no place against a refilled slot's cap.
            slot.buffers.lock().handing_over = 0;
            return;
        };
        for tid in &cancels {
            engine.cancel(tid);
        }
        for task in submits {
            // One buffers section (engine before buffers, the lock order) for
            // the tombstone re-check, the engine's submit and the handover
            // count: a submit checking the engine's cap then sees the task
            // either here or in the engine's pending count, never in both
            // (a spurious refusal one place below the cap) or in neither.
            // The deferring engine's submit is a cheap push.
            let mut bufs = slot.buffers.lock();
            bufs.handing_over = bufs.handing_over.saturating_sub(1);
            // Re-checked under the engine lock, as `Runner::submit` does: a
            // cancel or drop that raced the take above has tombstoned it.
            if bufs.cancelled.contains(&task.task_id) {
                continue;
            }
            let task_id = task.task_id.clone();
            if let Err(e) = engine.submit(task) {
                warn!(task = %task_id, error = %e, "engine refused a queued task");
                bufs.chunks
                    .entry(task_id.clone())
                    .or_default()
                    .push_back(Chunk::error(task_id, e.to_string()));
            }
        }
    }
}

impl Drop for EngineGuard<'_> {
    fn drop(&mut self) {
        // Release the engine FIRST: `Option::take` + drop, because struct
        // fields would otherwise drop after this body has already woken.
        drop(self.guard.take());
        let wakers = std::mem::take(&mut self.slot.buffers.lock().step_wakers);
        for w in wakers {
            w.wake();
        }
    }
}

impl EngineSlot {
    fn new(engine: Option<Box<dyn Engine>>) -> Self {
        Self {
            inflight: Mutex::new(engine.as_ref().and_then(|e| e.inflight_cancel())),
            admission: Mutex::new(engine.as_ref().and_then(|e| e.submit_admission())),
            loaded: AtomicBool::new(engine.is_some()),
            engine: Mutex::new(engine),
            buffers: Mutex::new(Buffers::default()),
            #[cfg(test)]
            before_queue: Mutex::new(None),
        }
    }

    /// Signal the engine's [`InflightCancel`] handle, if it has one. Never touches the engine lock.
    fn signal_inflight(&self, task_id: &TaskId) {
        // Clone out, then signal: the handle's own lock is never taken under this one.
        let handle = self.inflight.lock().clone();
        if let Some(handle) = handle {
            handle.cancel(task_id);
        }
    }

    /// Shut the engine's [`InflightCancel`] handle (a server shutdown): the task running inside
    /// `step()` ends, and any task that begins later is cancelled at once. Never touches the
    /// engine lock.
    fn shutdown_inflight(&self) {
        let handle = self.inflight.lock().clone();
        if let Some(handle) = handle {
            handle.shutdown();
        }
    }

    /// Take the engine lock, blocking the calling thread until it is free.
    /// Sync callers only — see the mutex's note on #122.
    fn lock(&self) -> EngineGuard<'_> {
        EngineGuard {
            slot: self,
            guard: Some(self.engine.lock()),
        }
    }

    /// Take the engine lock only if it is free right now. `None` means
    /// someone is mid-step and the caller must park (`poll_next`) or defer
    /// (`cancel_or_defer`) instead of blocking a tokio worker (#122).
    fn try_lock(&self) -> Option<EngineGuard<'_>> {
        self.engine.try_lock().map(|g| EngineGuard {
            slot: self,
            guard: Some(g),
        })
    }

    /// [`lock`](Self::lock), then hand the engine everything queued in
    /// [`Buffers::deferred_cancels`] and [`Buffers::deferred_submits`].
    /// Every acquisition that can act on those queues goes through this or
    /// its `try_` twin, which is what makes their contract ("applied by the
    /// next engine-lock holder") true rather than "applied by the next
    /// stream poll, if one ever comes".
    fn lock_applying_cancels(&self) -> EngineGuard<'_> {
        let mut guard = self.lock();
        guard.apply_deferred();
        guard
    }

    /// [`try_lock`](Self::try_lock) + [`lock_applying_cancels`] semantics.
    fn try_lock_applying_cancels(&self) -> Option<EngineGuard<'_>> {
        let mut guard = self.try_lock()?;
        guard.apply_deferred();
        Some(guard)
    }

    /// Cancel `task_id` on the engine, or queue it for the next lock holder
    /// when a step is in flight.
    ///
    /// Shared by [`Runner::cancel`] and [`ChunkStream::drop`], which have
    /// the same constraint: both run on whatever (often tokio worker)
    /// thread calls them, and a hard `lock()` during another stream's step
    /// counts toward the worker starvation that wedges the pipeline (#122).
    /// Deferring costs nothing: the engine's [`InflightCancel`] handle is
    /// signalled first, in both arms, so an engine that polls it ends a
    /// running step early, and the next holder still applies the engine
    /// cancel at the same effective time a blocking cancel would have.
    fn cancel_or_defer(&self, task_id: &TaskId) {
        self.signal_inflight(task_id);
        self.engine_cancel_or_defer(task_id);
    }

    /// [`cancel_or_defer`](Self::cancel_or_defer) without the handle signal.
    fn engine_cancel_or_defer(&self, task_id: &TaskId) {
        match self.try_lock_applying_cancels() {
            Some(mut guard) => {
                if let Some(engine) = guard.engine() {
                    engine.cancel(task_id);
                }
            }
            None => self.defer_cancel(task_id),
        }
    }

    /// Queue a cancel for the next engine-lock holder.
    ///
    /// Deduped: the queue is a to-do list, and cancelling the same task
    /// twice buys nothing. Capped at [`MAX_DEFERRED_CANCELS`], dropping the
    /// newest with a warning rather than clearing the queue wholesale — the
    /// tombstone set can afford a wholesale clear because re-buffering one
    /// late chunk is the whole cost, whereas dropping queued cancels leaves
    /// that many engine-side slots occupied.
    fn defer_cancel(&self, task_id: &TaskId) {
        let mut bufs = self.buffers.lock();
        if bufs.deferred_cancels.iter().any(|t| t == task_id) {
            return;
        }
        if bufs.deferred_cancels.len() >= MAX_DEFERRED_CANCELS {
            warn!(
                task = %task_id,
                "deferred cancel queue is full ({MAX_DEFERRED_CANCELS}); dropping this cancel — \
                 the engine keeps the task until it finishes on its own"
            );
            return;
        }
        bufs.deferred_cancels.push(task_id.clone());
    }

    /// Queue `task` for the next engine-lock holder, for an engine with an
    /// `admission` whose lock is busy: the engine's own refusals of the task
    /// are checked here, without the lock, so they still reach the caller
    /// as a typed `Err` before any response starts.
    ///
    /// Refuses with [`EngineError::NotLoaded`] once the slot is empty, and
    /// with [`EngineError::QueueFull`] at [`MAX_DEFERRED_SUBMITS`] or when the
    /// engine's pending tasks plus the queued ones would reach the engine's
    /// own cap ([`SubmitAdmission::pending_load`]), which the engine would
    /// otherwise refuse only at drain, after the response started (submits
    /// on their way to the engine lock count too: [`Buffers::locked_submits`]). A
    /// tombstoned id, or one already queued, is a no-op `Ok`, as in the
    /// locked path and [`Engine::submit`].
    fn defer_submit(
        &self,
        admission: &dyn SubmitAdmission,
        task: GenerationTask,
    ) -> Result<(), EngineError> {
        if !self.loaded.load(Ordering::SeqCst) {
            return Err(EngineError::NotLoaded);
        }
        admission.check(&task)?;
        #[cfg(test)]
        {
            let hook = self.before_queue.lock().take();
            if let Some(hook) = hook {
                hook();
            }
        }
        {
            let mut bufs = self.buffers.lock();
            // Again under the lock `EngineGuard::set` writes it under: a slot
            // emptied since the read above has emptied the queue too, and
            // nothing would ever drain this task.
            if !self.loaded.load(Ordering::SeqCst) {
                return Err(EngineError::NotLoaded);
            }
            if bufs.cancelled.contains(&task.task_id)
                || bufs
                    .deferred_submits
                    .iter()
                    .any(|t| t.task_id == task.task_id)
            {
                return Ok(());
            }
            if let Some(load) = admission.pending_load() {
                let queued = load.pending
                    + bufs.deferred_submits.len()
                    + bufs.handing_over
                    + bufs.locked_submits;
                if queued >= load.cap {
                    return Err(EngineError::QueueFull {
                        queued,
                        cap: load.cap,
                    });
                }
            }
            if bufs.deferred_submits.len() >= MAX_DEFERRED_SUBMITS {
                return Err(EngineError::QueueFull {
                    queued: bufs.deferred_submits.len(),
                    cap: MAX_DEFERRED_SUBMITS,
                });
            }
            bufs.deferred_submits.push_back(task);
        }
        // The holder may have released between the failed `try_lock` and the
        // push, with no later holder coming: take the lock if it is free now,
        // which hands the task over.
        drop(self.try_lock_applying_cancels());
        Ok(())
    }
}

pub struct Runner {
    /// Mutex so the Runner is `Sync` even with a `dyn Builder` inside;
    /// taken once during `start()` and dropped.
    builder: Mutex<Option<Box<dyn Builder>>>,
    /// Engine + parked-stream bookkeeping, shared with every
    /// [`ChunkStream`] this runner hands out.
    slot: Arc<EngineSlot>,
    /// Model id captured from the [`ShardSpec`] at `start()`, used as the
    /// `model` label on generation metrics (#16). `None` until started.
    model: Mutex<Option<Arc<str>>>,
    /// Set by `close()` BEFORE the engine slot is emptied, so an in-flight
    /// generation can tell "the server is shutting down" from "my client
    /// hung up". Without it the outcome depends on an unsynchronised race
    /// between a stream's next poll and its `Drop`, and every restart books
    /// a nondeterministic number of client cancellations.
    closing: Arc<AtomicBool>,
    /// The engine's [`Engine::failure`] handle, grabbed once at `start()` so the server
    /// can watch it without the engine lock. A handle nothing sets until then.
    failure: Mutex<EngineFailure>,
}

impl Runner {
    pub fn new(builder: Box<dyn Builder>) -> Self {
        Self {
            builder: Mutex::new(Some(builder)),
            slot: Arc::new(EngineSlot::new(None)),
            model: Mutex::new(None),
            closing: Arc::new(AtomicBool::new(false)),
            failure: Mutex::new(EngineFailure::default()),
        }
    }

    /// The engine's failure handle (see [`Engine::failure`]). Never takes the engine
    /// lock. Before `start()` it is a handle nothing sets.
    pub fn engine_failure(&self) -> EngineFailure {
        self.failure.lock().clone()
    }

    /// `model` label for generation metrics; "unknown" before `start()`.
    fn model_label(&self) -> Arc<str> {
        self.model
            .lock()
            .clone()
            .unwrap_or_else(|| Arc::from("unknown"))
    }

    /// Connect transports, load weights, build engine, warm up. Pass
    /// `listen_addr = Some((host, port))` for stages that need to bind a
    /// listener for an upstream peer (non-first stages); `None` is fine
    /// for single-stage / first-stage engines.
    pub async fn start_with_listen(
        &self,
        peers: PeerLayout,
        shard: ShardSpec,
        listen_addr: Option<(&str, u16)>,
    ) -> Result<(), EngineError> {
        let mut builder = self.builder.lock().take().ok_or(EngineError::NotLoaded)?;
        if let Some((host, port)) = listen_addr {
            builder.configure_listen(host, port);
        }
        info!(
            upstream = ?peers.upstream,
            downstream = ?peers.downstream,
            "runner connect"
        );
        builder.connect(peers).await?;

        info!("runner load");
        let model = shard.model_id.clone();
        let device = shard.device.clone();
        let load_started = Instant::now();
        // engines may implement load() with synchronous spawn/health-poll
        // loops; on a multi-thread runtime drive it through run_async so a
        // blocking load migrates other tasks off this worker instead of
        // stalling them. current_thread runtimes have no block_in_place;
        // await directly there
        let mut load_stream = match tokio::runtime::Handle::try_current() {
            Ok(h) if h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                run_async(&h, builder.load(shard))?
            }
            _ => builder.load(shard).await?,
        };
        // drain the load progress stream
        use futures::StreamExt;
        while let Some(progress) = load_stream.next().await {
            info!(message = %progress.message, "load progress");
        }

        info!("runner build engine");
        let mut engine = builder.build()?;
        cascadia_metrics::ENGINE_LOAD_DURATION_SECONDS
            .with_label_values(&[&model, &device])
            .set(load_started.elapsed().as_secs_f64());
        info!("runner warmup");
        let warmup_started = Instant::now();
        engine.warmup();
        cascadia_metrics::ENGINE_WARMUP_DURATION_SECONDS
            .with_label_values(&[&model, &device])
            .set(warmup_started.elapsed().as_secs_f64());
        info!("runner ready");

        *self.model.lock() = Some(Arc::from(model));
        *self.failure.lock() = engine.failure();
        self.slot.lock().set(Some(engine));
        Ok(())
    }

    /// Backwards-compatible shortcut equivalent to
    /// `start_with_listen(peers, shard, None)`. Engines that need a
    /// listener (workers, middle stages) should call
    /// [`start_with_listen`] with the correct address.
    pub async fn start(&self, peers: PeerLayout, shard: ShardSpec) -> Result<(), EngineError> {
        self.start_with_listen(peers, shard, None).await
    }

    /// Enqueue a task with the engine.
    ///
    /// **Blocks the calling thread** for up to a full engine step when one is
    /// in flight, unless the engine hands out a [`SubmitAdmission`]: then a
    /// submit that finds the engine busy runs the admission's check (its
    /// refusal is returned here, typed), joins the runner's queue and returns
    /// at once; the next engine-lock holder hands it to the engine. Async
    /// contexts must not call this directly — use
    /// [`Runner::generate_async`], which dispatches it via `spawn_blocking`.
    ///
    /// Refuses (as a benign no-op `Ok(())`) any task whose id already carries
    /// a `cancelled` tombstone — see the comment in [`Self::submit_locked`].
    pub fn submit(&self, task: GenerationTask) -> Result<(), EngineError> {
        let admission = self.slot.admission.lock().clone();
        let Some(admission) = admission else {
            // NOTE: a hard `lock()`, not a `try_lock()`: without an admission
            // this is the one engine-lock caller that must not give up, since
            // the engine's refusals (a 413 for an over-window prompt) must
            // reach the caller before any response starts. A tokio worker
            // thread blocked here counts toward the driver starvation that
            // wedges the pipeline (#122), which is why the async entry point
            // (`Runner::generate_async`) keeps this call off the runtime.
            return self.submit_locked(self.slot.lock_applying_cancels(), task, None);
        };
        // Taken before the lock, so a submit that queues while this one holds
        // the lock (applying the deferred work, or inside the engine's submit)
        // counts this task against the engine's cap.
        let place = SubmitPlace::take(&self.slot);
        match self.slot.try_lock_applying_cancels() {
            Some(guard) => self.submit_locked(guard, task, Some(place)),
            None => {
                // Queued instead: the queue holds its place from here on.
                drop(place);
                self.slot.defer_submit(admission.as_ref(), task)
            }
        }
    }

    /// [`Self::submit`] with the engine lock held.
    ///
    /// Releasing the guard wakes the streams parked on contention, on the
    /// empty-slot path as much as the submitting one — an empty slot means
    /// `close()` already ran, so no later lock holder is coming to wake them
    /// instead. Taking the lock also flushed the cancels deferred while the
    /// engine was busy, freeing their slots before this task asks for one,
    /// and handed over the submits queued before this one.
    ///
    /// With a `place` (an engine with a [`SubmitAdmission`]), the tombstone
    /// check, the engine's submit and the place's release run in one buffers
    /// section, so a cap check sees the task either as a locked submit or in
    /// the engine's pending count, never both or neither. The deferring
    /// engine's submit is a cheap push.
    fn submit_locked(
        &self,
        mut guard: EngineGuard<'_>,
        task: GenerationTask,
        place: Option<SubmitPlace<'_>>,
    ) -> Result<(), EngineError> {
        if let Some(mut place) = place {
            let mut bufs = self.slot.buffers.lock();
            place.release(&mut bufs);
            // The cancellation-safety check below, in the same section.
            if bufs.cancelled.contains(&task.task_id) {
                return Ok(());
            }
            return match guard.engine() {
                Some(engine) => engine.submit(task),
                None => Err(EngineError::NotLoaded),
            };
        }
        // ==== BEGIN cancellation-safety check — keep INSIDE the lock ====
        // NEVER hand the engine a task that is already tombstoned
        // cancelled. `generate_async` arms a cancel guard BEFORE it
        // dispatches this submit, so a caller future dropped at that
        // await (axum drops handler futures on client disconnect) writes
        // the tombstone while the detached submit closure is still queued
        // or parked on this very mutex. Admitting the task then creates a
        // ghost: no `ChunkStream` was ever constructed for it, so nothing
        // drains its chunks and nothing cancels it — it occupies a packed
        // slot and grinds through max_tokens driven by other streams'
        // polls, buffering under an id nobody reads, until process exit.
        //
        // Task ids are per-request UUIDs at the API layer, so a
        // tombstoned id can only mean "this exact request was already
        // cancelled" — refusing is a no-op, not a lost request. Read
        // while holding the engine mutex so it cannot interleave with a
        // concurrent step's distribution pass; buffers-under-engine is
        // the lock order used everywhere else (see `Runner::cancel`).
        //
        // "Inside the lock" now means inside `guard`'s scope: the refusal
        // is an arm of this expression rather than an early `return`, so
        // the guard is still live and still owes — and on drop pays — the
        // drain + wake every engine-lock release owes its parked streams.
        if self.slot.buffers.lock().cancelled.contains(&task.task_id) {
            Ok(())
        } else {
            // ==== END; the branch below is the original submit path ====
            match guard.engine() {
                Some(engine) => engine.submit(task),
                None => Err(EngineError::NotLoaded),
            }
        }
    }

    /// Cooperatively cancel a task.
    pub fn cancel(&self, task_id: &TaskId) {
        // Lock order is engine-before-buffers everywhere (ChunkStream::poll_next
        // holds both while distributing a step). Taking buffers first here and
        // then reaching for the engine would invert that and deadlock, so the
        // tombstone is written and released before the engine is touched. A
        // chunk that lands in between is dropped by the cancelled-check on the
        // distribution path, which is the behaviour either way.
        //
        // A task still in the runner's submit queue leaves it in the same
        // critical section that tombstones it, so no drain can hand it to
        // the engine after this; the drain re-checks the tombstone for one
        // it had already taken out.
        {
            let mut bufs = self.slot.buffers.lock();
            bufs.deferred_submits.retain(|t| &t.task_id != task_id);
            bufs.cancelled.insert(task_id.clone());
            bufs.chunks.remove(task_id);
        }
        self.slot.cancel_or_defer(task_id);
    }

    /// Submit a task and return a stream of chunks. Stops on the final
    /// chunk, on cancellation, on an engine step error, or after
    /// MAX_CONSECUTIVE_EMPTY_STEPS empty engine polls (engine appears
    /// stuck).
    ///
    /// **Blocks the calling thread** for up to a full engine step (unless the
    /// engine hands out a [`SubmitAdmission`]): the submit runs inline via
    /// [`Runner::submit`], and only the returned stream is async. Async
    /// contexts must use [`Runner::generate_async`] instead.
    pub fn generate(&self, task: GenerationTask) -> Result<ChunkStream, EngineError> {
        self.submit(task.clone())?;
        Ok(self.stream_for(task.task_id))
    }

    /// Async [`Runner::generate`]: submits off the runtime via
    /// `spawn_blocking`. Async servers must use this — `submit` blocks on
    /// the engine mutex for up to a full engine step, and enough worker
    /// threads parked there starve the tokio I/O + timer drivers, which is
    /// the #122 pipeline wedge. For an engine with a [`SubmitAdmission`] a
    /// busy engine queues the task instead, and this returns at once; the
    /// queued task runs when the stream next takes the engine lock (or any
    /// other holder does).
    ///
    /// **Cancellation-safe**: this future may be dropped at any await point
    /// (axum drops handler futures on client disconnect, and disconnects
    /// cluster exactly when the submit wait is longest) without leaking a
    /// task. Dropping the `JoinHandle` detaches rather than cancels, so the
    /// submit closure still runs and may admit the task with no `ChunkStream`
    /// to own it — a ghost that would occupy an engine slot and grind through
    /// `max_tokens` with nobody draining its chunks. Two mechanisms close
    /// that, both required:
    ///
    /// * A cancel guard armed BEFORE the submit is dispatched. Unless the
    ///   stream is successfully constructed (which disarms it), the guard's
    ///   `Drop` calls [`Runner::cancel`] — non-blocking by construction, so
    ///   it is safe on any thread a dropped future lands on.
    /// * [`Runner::submit`] refuses tombstoned ids, for the reverse ordering
    ///   where the guard's cancel runs BEFORE the queued/parked submit does.
    ///
    /// Guarantee: on return of this future, either the caller owns a
    /// [`ChunkStream`] for the task, or the task is cancelled — never
    /// submitted-and-unowned.
    pub async fn generate_async(
        self: &Arc<Self>,
        task: GenerationTask,
    ) -> Result<ChunkStream, EngineError> {
        let task_id = task.task_id.clone();
        // Armed BEFORE the dispatch below: from here until `disarm()`, every
        // exit path — `?`, a panic, or the caller's future being dropped at
        // the await — cancels the task.
        let mut guard = SubmitCancelGuard {
            runner: self.clone(),
            task_id: task_id.clone(),
            armed: true,
        };
        let this = self.clone();
        let joined = tokio::task::spawn_blocking(move || this.submit(task)).await;
        match joined {
            // The engine rejected the task (QueueFull, NotLoaded, …). Per the
            // `Engine::submit` contract nothing was enqueued, so there is
            // nothing to cancel — disarm rather than write a tombstone for a
            // task that never existed (an overload burst would otherwise grow
            // the tombstone set with ids no stream will ever consume).
            Ok(Err(e)) => {
                guard.disarm();
                return Err(e);
            }
            // Join error: the submit panicked (or was cancelled). Whether it
            // landed is unknowable from here, so leave the guard ARMED and
            // let it cancel — cancelling an id the engine never admitted is a
            // documented no-op for every `Engine` impl.
            Err(e) => return Err(EngineError::Backend(format!("submit task join: {e}"))),
            Ok(Ok(())) => {}
        }
        // The task now has an owner: from here its `Drop` handles cancellation.
        let stream = self.stream_for(task_id);
        guard.disarm();
        Ok(stream)
    }

    fn stream_for(&self, task_id: TaskId) -> ChunkStream {
        ChunkStream {
            task_id,
            slot: self.slot.clone(),
            consecutive_empty: 0,
            last_errored_task: None,
            consecutive_foreign_err: 0,
            done: false,
            ended: false,
            model: self.model_label(),
            submitted_at: Instant::now(),
            last_chunk_at: None,
            first_output_recorded: false,
            generated_tokens: 0,
            prompt_tokens: None,
            metrics_finalized: false,
            closing: self.closing.clone(),
            foreign_yield: None,
            yield_before_step: false,
        }
    }

    /// Step the engine forever; exits when the engine slot empties (clean
    /// teardown) or the engine's peer link dies unrecoverably. Used by
    /// non-first pipeline stages.
    ///
    /// A `step()` that returns a *connection-fatal* `Err` ([dead/dropped
    /// socket, idle-ceiling fire](EngineError::is_connection_fatal)) ends
    /// the loop with [`RelayExit::ConnectionFatal`], so the caller exits
    /// non-zero and lets the supervisor (systemd `Restart=on-failure`)
    /// rebuild the stage — rather than spin-and-flood at the backoff rate
    /// forever. Engines whose workers re-link in place (ov-dist-spec,
    /// sparse-moe) never return one for a lost link: they keep stepping
    /// while they re-accept. A *non-fatal* `Err` (bad frame kind, transient inference
    /// failure) is logged and driving continues, throttled by
    /// `RELAY_ERR_BACKOFF` so it can't peg a core; the backoff resets on
    /// any non-empty `Ok` step. Engines MAY additionally self-throttle.
    ///
    /// Enters a `BlockingContextGuard` once per OS thread (since this
    /// loop runs on a single `spawn_blocking` thread) so that engines'
    /// `run_async` calls hit the naked-`block_on` path instead of
    /// `block_in_place` — ~60 ms/frame savings on Windows.
    pub fn run_relay_loop(&self) -> RelayExit {
        let _blocking = BlockingContextGuard::enter();
        loop {
            // Through the guard like every other holder: a relay-stage
            // runner serves no streams today, so it has nothing to wake —
            // but a runner that both relays and generates would strand
            // every parked stream behind this loop, and the guard makes
            // that impossible for free. It is also the only thing that ever
            // drains a relay-stage runner's deferred cancels: nobody polls a
            // stream here, so without this round the queue only grows.
            let mut guard = self.slot.lock_applying_cancels();
            let Some(engine) = guard.engine() else {
                drop(guard);
                info!("relay loop exited: engine slot empty");
                return RelayExit::SlotEmpty;
            };
            // Engine.step is sync; just drain. A non-fatal Err is logged
            // but the loop keeps driving — relay engines recover their own
            // state and a transient frame error must not take the stage
            // down. A connection-fatal Err is one the engine cannot recover
            // in-process, so bail and let the supervisor rebuild us.
            let failed = match engine.step() {
                Ok(_) => false,
                Err(e) if e.is_connection_fatal() => {
                    drop(guard);
                    warn!(error = %e, "relay step hit a dead peer link; exiting for supervisor rebuild");
                    return RelayExit::ConnectionFatal;
                }
                Err(e) => {
                    warn!(error = %e, "relay step failed");
                    true
                }
            };
            // Don't hold the lock for long under the loop — yield to
            // other generate() callers between rounds.
            drop(guard);
            // Throttle a persistently-failing step() so it can't hot-spin
            // this thread; a successful round (even an idle empty one)
            // just yields, keeping relay latency low.
            if failed {
                std::thread::sleep(RELAY_ERR_BACKOFF);
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Ask the engine to end `task_id` now, through its [`InflightCancel`]
    /// handle, and do nothing else: no tombstone, no metrics, no engine
    /// lock. A no-op for engines that hand out no handle.
    ///
    /// For a caller that can't use [`Runner::cancel`] or a stream drop: the
    /// API's forwarder owns the task's [`ChunkStream`] and is itself blocked
    /// inside that stream's `step()`, so the stream can't be dropped until
    /// the step returns. The step then ends and the forwarder's stream
    /// winds down and books the outcome as it always does.
    pub fn interrupt(&self, task_id: &TaskId) {
        self.slot.signal_inflight(task_id);
    }

    pub fn close(&self) {
        // BEFORE the slot empties, so no in-flight stream can observe a gone
        // engine without also seeing that this is a shutdown. Ordering is the
        // whole point: set it after, and a stream that polls in between books
        // a client cancellation for a server restart.
        self.closing.store(true, Ordering::SeqCst);
        // A one-shot engine runs a whole generation in one step with the engine lock held: end
        // that generation first, or the lock below waits it out. Latched, so a queued task that
        // wins the lock before this call does, or one popped but not yet begun, doesn't run its
        // whole generation either.
        self.slot.shutdown_inflight();
        {
            // Tear down and empty the slot under ONE guard, where this used
            // to take the lock twice. Releasing in between now means waking,
            // and a stream woken there would find the engine closed but
            // still present, step a torn-down transport, and book a failure
            // instead of the teardown outcome. One acquisition closes that
            // window; the single release still wakes the streams parked on
            // contention, which must re-poll to observe the emptied slot or
            // a teardown would strand them Pending forever.
            let mut guard = self.slot.lock();
            if let Some(engine) = guard.engine() {
                engine.close();
            }
            guard.set(None);
        }
        if let Some(builder) = self.builder.lock().as_mut() {
            builder.close();
        }
    }
}

/// Cancels a task on drop unless disarmed — the ownership hand-off between
/// "submitted" and "a [`ChunkStream`] exists to own it".
///
/// [`Runner::generate_async`] arms one before dispatching its submit, so the
/// window in which a task is submitted but unowned is covered by an RAII
/// cancel rather than by hoping the caller's future is never dropped. It is
/// disarmed the instant a `ChunkStream` exists, because from then on that
/// stream's own `Drop` is the cancel path.
///
/// `Drop` may run on any thread (a dropped axum handler future lands on
/// whichever worker polled it last), so it must never block: it goes through
/// [`Runner::cancel`], which try_locks the engine and defers when a step is
/// in flight (#122).
struct SubmitCancelGuard {
    runner: Arc<Runner>,
    task_id: TaskId,
    armed: bool,
}

impl SubmitCancelGuard {
    /// The task found an owner (or was never admitted): stand down.
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for SubmitCancelGuard {
    fn drop(&mut self) {
        if self.armed {
            // Writes the `cancelled` tombstone and cancels the engine-side
            // task (or defers the engine half). The tombstone is what makes a
            // submit that has not run yet refuse the task — see the check in
            // `Runner::submit`.
            self.runner.cancel(&self.task_id);
        }
    }
}

pub struct ChunkStream {
    task_id: TaskId,
    /// The engine slot, shared with the [`Runner`] that made this stream and
    /// with every sibling stream. One `Arc` rather than loose clones of the
    /// engine and buffer handles, so a stream reaches the engine through the
    /// same [`EngineGuard`] every other holder uses and cannot re-implement
    /// the release protocol by hand.
    slot: Arc<EngineSlot>,
    consecutive_empty: usize,
    /// Foreign-task hot-spin guard: the last foreign task-id an engine `step()`
    /// failed, and how many times in a row it has failed *that same* id. A
    /// contract-violating engine that re-emits the same foreign Err forever
    /// (never clearing it) trips the bound; distinct foreign failures mean the
    /// engine IS clearing each and progressing, so the run resets. Separate
    /// from `consecutive_empty` so a healthy task isn't false-closed by a few
    /// distinct foreign failures it observes while waiting its turn.
    last_errored_task: Option<TaskId>,
    consecutive_foreign_err: usize,
    done: bool,
    /// This stream's task is over on the engine side: its final chunk was
    /// delivered, its tombstone was seen, or the engine slot emptied. Narrower
    /// than `done`, which `fail_stream` also sets for endings about the stream
    /// alone (a foreign-task wedge, a task-less engine error, no progress),
    /// where the task may still be queued. Drop skips the in-flight handle
    /// signal only when this is set.
    ended: bool,
    /// `model` label for the generation metrics below (#16).
    model: Arc<str>,
    /// When the task was submitted — the zero point for TTFT and duration.
    submitted_at: Instant,
    /// First visible output (or known token) has recorded TTFT. SSE text
    /// fragments can establish this without being model-token samples.
    first_output_recorded: bool,
    /// When the previous token-bearing chunk was delivered.
    last_chunk_at: Option<Instant>,
    /// Observed tokens, replaced by a successful final chunk's authoritative
    /// total. Publish once at termination: a counter cannot subtract legacy
    /// fragment estimates if the final model-token count is smaller.
    generated_tokens: u32,
    /// The latest prompt count any chunk carried (engines report it on the
    /// first chunk too). Booked once, on completion or cancel, so a
    /// stream dropped at a `stop` match still counts its prompt.
    prompt_tokens: Option<u32>,
    /// A terminal outcome (completed / failed / cancelled / teardown) has
    /// been recorded; guards exactly-once accounting between the
    /// final-chunk paths, the cancel path, and `Drop`.
    metrics_finalized: bool,
    /// Shared with the [`Runner`]: set before `close()` empties the engine
    /// slot, so an abandoned generation is attributed to the shutdown
    /// rather than to the client regardless of poll/drop ordering.
    closing: Arc<AtomicBool>,
    /// Wakes this stream after a step that only advanced another task. An
    /// immediate self-wake keeps the stream runnable forever, and a busy
    /// Tokio worker then services timers and I/O only every few dozen polls
    /// (each poll may block in `step()`), so unrelated timers starve.
    foreign_yield: Option<Pin<Box<tokio::time::Sleep>>>,
    /// This stream's last step made chunks for other tasks or woke streams
    /// parked on the engine lock. Their consumers have to run before the
    /// next step: a consumer that gets a chunk on every poll never returns
    /// `Pending`, so stepping again straight away would hold this worker for
    /// the whole generation, and the tasks only it can run (a wake made from
    /// this worker sits in its LIFO slot, which no other worker can take; a
    /// task that yielded here waits in its deferred list) would get all
    /// their chunks in one burst at the end. So the next step waits for one
    /// yield first. A lone stream never sets it.
    yield_before_step: bool,
}

impl ChunkStream {
    /// Record per-chunk generation metrics for a chunk delivered to OUR
    /// consumer (never for chunks routed to other tasks' buffers).
    fn record_chunk_metrics(&mut self, chunk: &Chunk) {
        if self.metrics_finalized {
            return;
        }
        let now = Instant::now();
        if chunk.prompt_tokens.is_some() {
            self.prompt_tokens = chunk.prompt_tokens;
        }
        if chunk.error.is_some() {
            self.record_generated_tokens();
            cascadia_metrics::TASKS_FAILED_TOTAL
                .with_label_values(&[&self.model])
                .inc();
            cascadia_metrics::GENERATION_DURATION_SECONDS
                .with_label_values(&[&self.model, "error"])
                .observe((now - self.submitted_at).as_secs_f64());
            self.metrics_finalized = true;
            return;
        }
        chunk.accumulate_tokens(&mut self.generated_tokens);
        let n = chunk.token_count();
        // Visible SSE output establishes TTFT even when its model-token
        // boundaries are unknown. Empty prefill/terminal markers do not.
        if !self.first_output_recorded && (n > 0 || !chunk.text.is_empty()) {
            cascadia_metrics::GENERATION_TTFT_SECONDS
                .with_label_values(&[&self.model])
                .observe((now - self.submitted_at).as_secs_f64());
            self.first_output_recorded = true;
        }
        // Unknown-count text fragments must not masquerade as per-token
        // latency samples. Only known token-bearing chunks establish gaps.
        if n > 0 {
            if let Some(prev) = self.last_chunk_at {
                cascadia_metrics::GENERATION_INTER_TOKEN_SECONDS
                    .with_label_values(&[&self.model])
                    .observe((now - prev).as_secs_f64());
            }
            self.last_chunk_at = Some(now);
        }
        if chunk.is_final {
            self.record_finish(chunk.finish_reason, now);
        }
    }

    /// The terminal outcome of a generation that finished with `reason`.
    /// Called only behind the terminal metrics guard, before it is set.
    fn record_finish(&mut self, reason: Option<FinishReason>, now: Instant) {
        self.record_generated_tokens();
        self.record_prompt_tokens();
        // `Cancelled` is surfaced here (metrics-only per FinishReason's
        // contract); the API maps it to "stop" on the wire. An engine
        // that acknowledges a cancel with a Cancelled final marker must
        // land in the SAME counter as the tombstone/Drop cancel paths,
        // or the cancelled duration histogram and cancelled counter
        // would diverge.
        let reason = match reason {
            Some(FinishReason::Length) => "length",
            Some(FinishReason::Cancelled) => {
                cascadia_metrics::TASKS_CANCELLED_TOTAL
                    .with_label_values(&[&self.model])
                    .inc();
                "cancelled"
            }
            Some(FinishReason::Stop) | None => "stop",
        };
        cascadia_metrics::GENERATION_DURATION_SECONDS
            .with_label_values(&[&self.model, reason])
            .observe((now - self.submitted_at).as_secs_f64());
        self.metrics_finalized = true;
    }

    /// Ends the generation here because the consumer decided its answer is
    /// complete (the API's context-window cut ends with `length`, a stop
    /// match with `stop`). It books like an engine final with `reason`, on
    /// the tokens and prompt count seen so far, instead of the client
    /// cancel a plain drop books; then it cancels the engine task and
    /// releases everything exactly as dropping the stream does. A stream
    /// whose outcome is already booked (it ended, failed or was cancelled)
    /// books nothing more.
    pub fn finish_early(mut self, reason: FinishReason) {
        if !self.metrics_finalized {
            self.record_finish(Some(reason), Instant::now());
        }
    }

    /// The prompt counter, booked from the latest count seen. Called only
    /// behind the terminal metrics guard (completion, cancel), before it is
    /// set, so it books at most once.
    fn record_prompt_tokens(&self) {
        if let Some(p) = self.prompt_tokens {
            cascadia_metrics::TOKENS_PROMPT_TOTAL
                .with_label_values(&[&self.model])
                .inc_by(p as u64);
        }
    }

    /// Called only behind the terminal metrics guard, before it is set.
    fn record_generated_tokens(&self) {
        cascadia_metrics::TOKENS_GENERATED_TOTAL
            .with_label_values(&[&self.model])
            .inc_by(self.generated_tokens as u64);
    }

    /// Terminal failure of OUR stream: close the buffers entry, build the
    /// final error chunk, and record it — one place, so every error-return
    /// site in `poll_next` gets terminal accounting by construction.
    fn fail_stream(&mut self, reason: String) -> Poll<Option<Chunk>> {
        self.done = true;
        self.slot.buffers.lock().chunks.remove(&self.task_id);
        let chunk = Chunk::error(self.task_id.clone(), reason);
        self.record_chunk_metrics(&chunk);
        Poll::Ready(Some(chunk))
    }

    /// `close()` ended this one-shot task through the engine's in-flight handle, and the engine
    /// answered with its `Cancelled` final. Ends the stream with the same teardown error as
    /// [`Self::fail_teardown`] and books teardown, plus the prompt the final reported.
    fn end_by_shutdown(&mut self, chunk: &Chunk) -> Poll<Option<Chunk>> {
        self.done = true;
        self.ended = true;
        self.slot.buffers.lock().chunks.remove(&self.task_id);
        warn!(
            task = %self.task_id,
            "one-shot generation ended by the server shutdown; failing the request rather \
             than returning a truncated success"
        );
        if !self.metrics_finalized {
            if chunk.prompt_tokens.is_some() {
                self.prompt_tokens = chunk.prompt_tokens;
            }
            self.record_prompt_tokens();
        }
        self.record_teardown_metrics();
        Poll::Ready(Some(Chunk::error(
            self.task_id.clone(),
            "server is shutting down".to_string(),
        )))
    }

    /// The engine slot emptied under us: the server is shutting down.
    ///
    /// Ends the stream with an ERROR chunk, not a bare `None`. A bare
    /// end-of-stream is indistinguishable from a completed generation, so
    /// the API built a 200 carrying the partial text with
    /// `finish_reason: "stop"` — telling the client the model finished
    /// normally when the server was actually going away. The error chunk
    /// routes through the existing 503 / SSE-error paths instead.
    ///
    /// Deliberately NOT `fail_stream`: that books `tasks_failed_total`, and
    /// a planned restart must not land on the primary failure SLO.
    fn fail_teardown(&mut self) -> Poll<Option<Chunk>> {
        self.done = true;
        self.ended = true;
        self.slot.buffers.lock().chunks.remove(&self.task_id);
        warn!(
            task = %self.task_id,
            "engine slot emptied mid-generation (server teardown); failing the \
             request rather than returning a truncated success"
        );
        self.record_teardown_metrics();
        Poll::Ready(Some(Chunk::error(
            self.task_id.clone(),
            "server is shutting down".to_string(),
        )))
    }

    /// Record an abandoned generation: explicit cancel, or the consumer
    /// dropped the stream before the final chunk.
    ///
    /// A shutdown wins over both. `close()` sets `closing` before it empties
    /// the engine slot, so this is decided by a flag rather than by whether
    /// the stream happened to be polled once more before being dropped —
    /// which is what previously made every restart book an unpredictable
    /// number of "client cancelled".
    fn record_cancelled_metrics(&mut self) {
        if self.metrics_finalized {
            return;
        }
        if self.closing.load(Ordering::SeqCst) {
            self.record_teardown_metrics();
            return;
        }
        self.record_generated_tokens();
        self.record_prompt_tokens();
        cascadia_metrics::TASKS_CANCELLED_TOTAL
            .with_label_values(&[&self.model])
            .inc();
        cascadia_metrics::GENERATION_DURATION_SECONDS
            .with_label_values(&[&self.model, "cancelled"])
            .observe(self.submitted_at.elapsed().as_secs_f64());
        self.metrics_finalized = true;
    }

    /// Record a generation cut short by server teardown.
    ///
    /// Its own `finish_reason` rather than silence: recording nothing left
    /// `completed + failed + cancelled < started` after every restart with
    /// no metric to explain the difference, so "how many answers did that
    /// restart cut off?" was unanswerable. And its own reason rather than
    /// `cancelled` or `error`: a graceful restart is neither a client
    /// hanging up nor an engine fault, and folding it into either puts
    /// planned maintenance on a panel someone pages on.
    fn record_teardown_metrics(&mut self) {
        if self.metrics_finalized {
            return;
        }
        self.record_generated_tokens();
        cascadia_metrics::GENERATION_DURATION_SECONDS
            .with_label_values(&[&self.model, "teardown"])
            .observe(self.submitted_at.elapsed().as_secs_f64());
        self.metrics_finalized = true;
    }
}

impl Stream for ChunkStream {
    type Item = Chunk;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Chunk>> {
        let this = self.get_mut();
        this.foreign_yield = None;
        let mut stepped = false;
        loop {
            if this.done {
                return Poll::Ready(None);
            }

            // 1) Drain anything already buffered for us.
            {
                let mut bufs = this.slot.buffers.lock();
                if bufs.cancelled.contains(&this.task_id) {
                    this.done = true;
                    this.ended = true;
                    bufs.chunks.remove(&this.task_id);
                    bufs.cancelled.remove(&this.task_id);
                    drop(bufs);
                    this.record_cancelled_metrics();
                    return Poll::Ready(None);
                }
                if let Some(buf) = bufs.chunks.get_mut(&this.task_id) {
                    if let Some(chunk) = buf.pop_front() {
                        let is_final = chunk.is_final;
                        if is_final {
                            this.done = true;
                            this.ended = true;
                            bufs.chunks.remove(&this.task_id);
                        }
                        drop(bufs);
                        if is_final
                            && chunk.finish_reason == Some(FinishReason::Cancelled)
                            && this.closing.load(Ordering::SeqCst)
                        {
                            // `close()` ended this task through the in-flight handle: a
                            // shutdown, not a client cancel (see `record_cancelled_metrics`).
                            return this.end_by_shutdown(&chunk);
                        }
                        this.record_chunk_metrics(&chunk);
                        return Poll::Ready(Some(chunk));
                    }
                }
            }

            // One engine round per poll, even when it only advances another
            // task. A delayed consumer must not let its queued sibling spin
            // through foreign progress forever on this async worker. Drain
            // our buffer above first, then yield with a wake so this stream
            // can keep driving the queue without waiting for that consumer.
            if stepped {
                // Suspend on a short timer instead of waking immediately, so
                // the worker can park and drive timers and I/O between
                // steps. Outside a Tokio runtime, fall back to a plain wake.
                if tokio::runtime::Handle::try_current().is_ok() {
                    let mut timer = Box::pin(tokio::time::sleep(FOREIGN_YIELD));
                    if timer.as_mut().poll(cx).is_pending() {
                        this.foreign_yield = Some(timer);
                        return Poll::Pending;
                    }
                }
                cx.waker().wake_by_ref();
                return Poll::Pending;
            }

            // Let the streams the previous step woke run before this one steps
            // again (see `yield_before_step`). `yield_now` puts this task
            // behind them; outside a Tokio runtime it is a plain wake.
            if std::mem::take(&mut this.yield_before_step)
                && std::pin::pin!(tokio::task::yield_now())
                    .poll(cx)
                    .is_pending()
            {
                return Poll::Pending;
            }

            // 2) Drive the engine one step. An Err is terminal for the
            //    failed task: the engine has already abandoned it and reset
            //    its own state. If the error names a *different* task than
            //    ours (concurrent serving), route the failure to that task
            //    and keep polling — ending our healthy stream would kill the
            //    wrong request. An error for our task, or a task-less /
            //    engine-level error, ends this stream.
            //    Distribution happens while the engine lock is still held.
            //    Releasing it first and buffering afterwards leaves a window in
            //    which another stream completes a LATER step and buffers its
            //    round before this one lands — reordering a single request's
            //    own text. Step and distribute have to be one critical section.
            //    The engine mutex is a sync lock and `step()` spans real
            //    network round trips, so NEVER block this worker thread on
            //    it: enough streams parked in a hard `lock()` here (plus one
            //    stepping) can pin every tokio worker, and with no worker
            //    left to poll the I/O + timer drivers the step-holder's
            //    `recv()` never wakes — no bytes delivered, no timeout fired,
            //    the whole pipeline permanently wedged (#122). Contended =
            //    someone else is stepping; park with a registered waker and
            //    let their release wake us.
            let mut fed_others = false;
            let step_result = {
                //    Acquiring also applies the cancels deferred while the
                //    engine was busy (Runner::cancel / stream Drop never
                //    block on the engine mutex — see deferred_cancels), so
                //    this step doesn't spend a round on abandoned tasks.
                let mut guard = match this.slot.try_lock_applying_cancels() {
                    Some(g) => g,
                    None => {
                        this.slot
                            .buffers
                            .lock()
                            .step_wakers
                            .push(cx.waker().clone());
                        // Re-check after registering: the holder may have
                        // released (and drained wakers) between the failed
                        // try_lock and the registration. A stale registration
                        // from the success arm only costs a spurious wake.
                        // No guard exists on this path, so returning Pending
                        // does NOT wake — waking the waker just registered
                        // would spin this worker for the holder's whole step.
                        match this.slot.try_lock_applying_cancels() {
                            Some(g) => g,
                            None => return Poll::Pending,
                        }
                    }
                };
                let result = match guard.engine() {
                    // Slot empty: `Runner::close` took the engine, i.e. server
                    // teardown. Handled below rather than here because
                    // `fail_teardown` needs `&mut *this` and this guard still
                    // borrows `this.slot`.
                    None => None,
                    Some(engine) => Some(match engine.step() {
                        Ok(produced) => {
                            // A step that did real work without a chunk (qwen36's retry)
                            // is progress for every stream, not an empty step.
                            let empty = produced.is_empty() && !engine.progressed_without_chunks();
                            let mut bufs = this.slot.buffers.lock();
                            for (tid, chunk) in produced {
                                if bufs.cancelled.contains(&tid) {
                                    continue;
                                }
                                fed_others |= tid != this.task_id;
                                bufs.chunks.entry(tid).or_default().push_back(chunk);
                            }
                            Ok(empty)
                        }
                        Err(e) => Err(e),
                    }),
                };
                // Releasing the guard is what drains + wakes every stream
                // parked on contention — engine first, wake second, and on
                // an unwind out of `step()` just the same.
                this.yield_before_step =
                    fed_others || !this.slot.buffers.lock().step_wakers.is_empty();
                drop(guard);
                result
            };
            stepped = true;
            let Some(step_result) = step_result else {
                return this.fail_teardown();
            };
            let produced_empty = match step_result {
                Ok(empty) => empty,
                Err(e) => match e.task_id() {
                    Some(failed) if failed != &this.task_id => {
                        // Misattribution guard: fail the named task's stream,
                        // not ours. Route the failure as a final error chunk
                        // into its buffer — a cancel marker would end its
                        // stream silently and its client would get a
                        // truncated 200. Skip the push if its buffer already
                        // ends in an error chunk (a non-clearing engine
                        // re-emits the same failure every step; one is
                        // enough).
                        let failed = failed.clone();
                        warn!(
                            failed_task = %failed,
                            polled_task = %this.task_id,
                            error = %e,
                            "engine step failed for another task; routing failure to it"
                        );
                        let mut bufs = this.slot.buffers.lock();
                        // Cancelled task = no consumer left; recreating its
                        // buffer entry would leak until close() (mirror the
                        // cancelled-check on the distribution path below).
                        if !bufs.cancelled.contains(&failed) {
                            let buf = bufs.chunks.entry(failed.clone()).or_default();
                            // Dedup: one error chunk max. If the buffer
                            // already ends in a NORMAL final chunk the task
                            // completed first — the drain delivers that and
                            // drops the appended error with the entry, which
                            // is deliberate (a post-completion failure is
                            // contract noise; the warn above records it).
                            if buf.back().is_none_or(|c| c.error.is_none()) {
                                buf.push_back(Chunk::error(failed.clone(), e.to_string()));
                            }
                        }
                        drop(bufs);
                        // Bound only a *non-clearing* engine: one that re-emits
                        // the SAME foreign-task Err every step (never dropping
                        // it) would busy-spin our `continue` forever, so count
                        // repeats of the same id toward the guard. Distinct
                        // foreign failures mean the engine IS clearing each and
                        // making progress — don't penalize our healthy stream
                        // for merely observing them, so reset the run on a new
                        // id. (Tracked separately from `consecutive_empty` so a
                        // burst of distinct foreign errors can't false-close us.)
                        if this.last_errored_task.as_ref() == Some(&failed) {
                            this.consecutive_foreign_err += 1;
                        } else {
                            this.last_errored_task = Some(failed.clone());
                            this.consecutive_foreign_err = 1;
                        }
                        if this.consecutive_foreign_err >= MAX_CONSECUTIVE_EMPTY_STEPS {
                            // Abnormal close of a healthy stream — fail it
                            // loud (see the own-task arm below).
                            warn!(
                                task = %this.task_id,
                                "engine re-failed the same foreign task for {} consecutive steps; closing stream",
                                MAX_CONSECUTIVE_EMPTY_STEPS
                            );
                            return this.fail_stream(format!(
                                "engine wedged re-failing task {failed} for {} consecutive steps: {e}",
                                MAX_CONSECUTIVE_EMPTY_STEPS
                            ));
                        }
                        continue;
                    }
                    _ => {
                        // Surface the failure as a final error chunk: a bare
                        // end-of-stream builds a 200 with truncated text and
                        // finish_reason "stop" at the API layer. The error
                        // chunk routes through the existing 503 / SSE-error
                        // paths instead.
                        warn!(
                            task = %this.task_id,
                            error = %e,
                            "engine step failed; closing stream"
                        );
                        return this.fail_stream(e.to_string());
                    }
                },
            };

            if produced_empty {
                this.consecutive_empty += 1;
                if this.consecutive_empty >= MAX_CONSECUTIVE_EMPTY_STEPS {
                    // An engine that wedges by stalling (Ok-empty forever)
                    // is a failure the client must see — fail loud like the
                    // step-error arms above.
                    warn!(
                        task = %this.task_id,
                        "engine made no progress for {} consecutive steps; closing stream",
                        MAX_CONSECUTIVE_EMPTY_STEPS
                    );
                    return this.fail_stream(format!(
                        "engine made no progress for {} consecutive steps",
                        MAX_CONSECUTIVE_EMPTY_STEPS
                    ));
                }
                continue;
            }
            // Real progress this round: clear both hot-spin guards.
            this.consecutive_empty = 0;
            this.last_errored_task = None;
            this.consecutive_foreign_err = 0;

            // 3) Everything this round produced — including our own chunks —
            //    is already in its owner's buffer, so loop and let step 1 hand
            //    ours back in FIFO order (or yield if only foreign work landed).
            //    Terminal/TTFT accounting rides that same delivery-timed drain.
            //
            //    Returning our chunk straight from the step instead would jump
            //    it ahead of anything another stream buffered for us while we
            //    were blocked on the engine lock, delivering one request's own
            //    text out of order. That was unreachable until an engine emitted
            //    chunks for several tasks in a single step — every other engine
            //    produces for at most the one task it is working on. Continuous
            //    batching does, and with it six identical concurrent prompts
            //    came back as six different permutations of the right answer.
        }
    }
}

impl Drop for ChunkStream {
    fn drop(&mut self) {
        // A stream dropped before any terminal outcome was recorded is an
        // abandoned generation (client disconnect, or a cancel the poll
        // loop never observed) — count it exactly once.
        self.record_cancelled_metrics();
        // Tell the engine to abandon this task. Without this an SSE
        // client that disconnects mid-generation leaves the engine
        // grinding through max_tokens worth of chunks that no one
        // will ever drain — the chunk buffer for this task accretes
        // until close() and the engine slot stays busy.
        //
        // Never block on the engine mutex here: Drop runs on whatever
        // (often tokio worker) thread drops the stream, and a hard lock()
        // during another stream's step counts toward the worker starvation
        // that wedges the pipeline (#122). Busy engine = defer; the next
        // engine-lock holder applies it before stepping. Same helper
        // `Runner::cancel` uses, and the guard inside it handles the
        // release-then-wake ordering for both.
        //
        // Tombstoned BEFORE the engine is told, and in the same critical
        // section that takes the task out of the runner's submit queue: a
        // lock holder draining that queue after this never hands the task
        // to the engine (it re-checks the tombstone under the engine lock),
        // where tombstoning after the cancel left a window in which a
        // drained submit made a ghost nobody would cancel.
        {
            let mut bufs = self.slot.buffers.lock();
            bufs.chunks.remove(&self.task_id);
            bufs.deferred_submits.retain(|t| t.task_id != self.task_id);
            // Tombstone rather than remove: an engine that defers its final
            // chunk past cancel would re-buffer it for this dead stream via
            // another caller's distribution pass, leaking the map entry until
            // close(). Bounded: task ids are UUIDs (no reuse), so the rare
            // wholesale clear only risks re-buffering one late chunk.
            if bufs.cancelled.len() >= 4096 {
                bufs.cancelled.clear();
            }
            bufs.cancelled.insert(self.task_id.clone());
        }
        // An ended stream (its final chunk was delivered, its cancel
        // tombstone was seen, or the server tore down) skips the in-flight
        // handle signal: its task isn't running, so the signal would only
        // park its id in the handle's bounded early-cancel set. A
        // stream `fail_stream` ended still signals: that ending is about the
        // stream, and its task may still be queued.
        if self.ended {
            self.slot.engine_cancel_or_defer(&self.task_id);
        } else {
            self.slot.cancel_or_defer(&self.task_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cascadia_engine_mock::MockBuilder;
    use futures::StreamExt;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn blocking_context_guard_sets_and_restores_flag() {
        assert!(!BLOCKING_CONTEXT.with(|f| f.get()));
        {
            let _g = BlockingContextGuard::enter();
            assert!(BLOCKING_CONTEXT.with(|f| f.get()));
        }
        // RAII restored the prior value.
        assert!(!BLOCKING_CONTEXT.with(|f| f.get()));
    }

    #[test]
    fn blocking_context_guard_nests_correctly() {
        let _outer = BlockingContextGuard::enter();
        assert!(BLOCKING_CONTEXT.with(|f| f.get()));
        {
            let _inner = BlockingContextGuard::enter();
            assert!(BLOCKING_CONTEXT.with(|f| f.get()));
        }
        // Inner drop should restore outer's value (true), not false.
        assert!(BLOCKING_CONTEXT.with(|f| f.get()));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn run_async_works_inside_async_context() {
        // Without the guard set, we're on a tokio worker thread —
        // run_async must pick the block_in_place path and not panic.
        let h = tokio::runtime::Handle::current();
        let result = tokio::task::spawn_blocking(move || {
            // spawn_blocking thread; mimic what `run_relay_loop` does
            // and enter the guard before calling run_async.
            let _g = BlockingContextGuard::enter();
            run_async(&h, async { 42 })
        })
        .await
        .unwrap();
        assert_eq!(result, 42);
    }

    async fn make_runner() -> Runner {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        runner
    }

    #[tokio::test]
    async fn generate_yields_then_final() {
        let runner = make_runner().await;
        let task = GenerationTask::new("t1", "the quick brown fox").with_max_tokens(2);
        let mut stream = runner.generate(task).unwrap();
        let mut chunks = Vec::new();
        while let Some(c) = stream.next().await {
            chunks.push(c);
        }
        assert!(!chunks.is_empty());
        assert!(chunks.last().unwrap().is_final);
    }

    #[tokio::test]
    async fn cancel_terminates_stream() {
        let runner = make_runner().await;
        let task = GenerationTask::new("t1", "alpha bravo charlie delta").with_max_tokens(64);
        let task_id = task.task_id.clone();
        let mut stream = runner.generate(task).unwrap();
        let _first = stream.next().await;
        runner.cancel(&task_id);
        // After cancel, the stream should terminate quickly.
        let mut polls = 0;
        loop {
            match stream.next().await {
                None => break,
                Some(_) => {
                    polls += 1;
                    if polls > 32 {
                        panic!("cancel did not terminate stream");
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn close_without_start_does_not_panic() {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner.close();
    }

    /// An engine whose every step fails (e.g. dead transport).
    struct FailingEngine;

    impl Engine for FailingEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            Err(EngineError::Backend("transport down".into()))
        }
    }

    struct FailingBuilder;

    #[async_trait::async_trait]
    impl Builder for FailingBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(FailingEngine))
        }
    }

    /// An engine that hands out a failure handle the test controls.
    struct ReportingEngine(EngineFailure);

    impl Engine for ReportingEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            Ok(Vec::new())
        }
        fn failure(&self) -> EngineFailure {
            self.0.clone()
        }
    }

    struct ReportingBuilder(EngineFailure);

    #[async_trait::async_trait]
    impl Builder for ReportingBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(ReportingEngine(self.0)))
        }
    }

    /// The runner carries the engine's own failure handle from `start()`, and reading it
    /// never takes the engine lock (a long step holds it). An engine that never reports one
    /// (the mock) reads as not failed.
    #[tokio::test]
    async fn engine_failure_is_the_engines_handle_and_skips_the_engine_lock() {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        assert_eq!(runner.engine_failure().reason(), None, "before start");
        let runner = make_runner().await;
        assert_eq!(
            runner.engine_failure().reason(),
            None,
            "the mock never fails"
        );

        let handle = EngineFailure::default();
        let runner = Runner::new(Box::new(ReportingBuilder(handle.clone())));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        let watched = runner.engine_failure();
        assert_eq!(watched.reason(), None);
        // Hold the engine lock, as a step in flight does, while the engine fails and the
        // server reads the handle.
        let _step = runner.slot.lock();
        handle.set("stage1 could not be recovered");
        assert_eq!(
            runner.engine_failure().reason().as_deref(),
            Some("stage1 could not be recovered")
        );
        assert_eq!(watched.reason(), handle.reason());
    }

    /// A failing engine that counts `step()` calls, so a test can assert
    /// the relay loop throttled instead of hot-spinning.
    struct CountingFailingEngine(Arc<std::sync::atomic::AtomicUsize>);

    impl Engine for CountingFailingEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(EngineError::Backend("transport down".into()))
        }
    }

    #[test]
    fn relay_loop_throttles_persistently_failing_step() {
        use std::sync::atomic::Ordering;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine: Box<dyn Engine> = Box::new(CountingFailingEngine(calls.clone()));
        let runner = Arc::new(Runner {
            builder: Mutex::new(None),
            slot: Arc::new(EngineSlot::new(Some(engine))),
            model: Mutex::new(None),
            closing: Arc::new(AtomicBool::new(false)),
            failure: Mutex::new(EngineFailure::default()),
        });

        // Drive the relay loop on a worker thread, let it run for a window
        // several backoffs wide, then empty the engine slot to stop it.
        let driver = runner.clone();
        let handle = std::thread::spawn(move || driver.run_relay_loop());
        std::thread::sleep(RELAY_ERR_BACKOFF * 5);
        runner.close(); // engine slot -> None: loop breaks next round
        assert_eq!(handle.join().unwrap(), RelayExit::SlotEmpty);

        // With a 200 ms backoff per Err round, ~1 s of wall time admits a
        // handful of iterations, not the millions a hot-spin would do.
        // Bound generously to stay non-flaky on a loaded CI box.
        let n = calls.load(Ordering::SeqCst);
        assert!(
            n <= 20,
            "relay loop hot-spun on persistently-failing step(): {n} calls in ~1s"
        );
        assert!(n >= 1, "relay loop never stepped the engine");
    }

    /// A worker whose every step hits a dead peer link (flattened transport
    /// error). The relay loop must exit ConnectionFatal so the supervisor
    /// rebuilds the stage, instead of spinning at the backoff rate forever.
    struct DeadLinkEngine(Arc<std::sync::atomic::AtomicUsize>);

    impl Engine for DeadLinkEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // Same shape the dist-spec worker produces once its socket is
            // dropped: TransportError::NotConnected flattened to a string.
            Err(EngineError::Backend(
                "not connected; call connect()/accept() first".into(),
            ))
        }
    }

    #[test]
    fn relay_loop_exits_on_connection_fatal_step() {
        use std::sync::atomic::Ordering;
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let engine: Box<dyn Engine> = Box::new(DeadLinkEngine(calls.clone()));
        let runner = Arc::new(Runner {
            builder: Mutex::new(None),
            slot: Arc::new(EngineSlot::new(Some(engine))),
            model: Mutex::new(None),
            closing: Arc::new(AtomicBool::new(false)),
            failure: Mutex::new(EngineFailure::default()),
        });

        // No external stop: the loop must terminate on its own. A timed join
        // guards against a regression that lets it spin forever.
        let driver = runner.clone();
        let handle = std::thread::spawn(move || driver.run_relay_loop());
        let start = std::time::Instant::now();
        while !handle.is_finished() {
            if start.elapsed() > std::time::Duration::from_secs(5) {
                panic!("relay loop did not exit on connection-fatal step()");
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert_eq!(handle.join().unwrap(), RelayExit::ConnectionFatal);
        // It bails on the first fatal Err — no spin.
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "relay loop should exit on the first connection-fatal step()"
        );
    }

    /// A worker step whose flattened transport error is a peer crash (TCP
    /// RST) must also exit ConnectionFatal — the dominant dead-peer case,
    /// not just a clean FIN. Mirrors the test above with the RST string.
    struct RstStepEngine(EngineError);

    impl Engine for RstStepEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            Err(EngineError::Backend(self.0.to_string()))
        }
    }

    #[test]
    fn relay_loop_exits_on_peer_rst_and_mid_frame_step() {
        // Both the peer-crash string and the mid-frame stall string must be
        // treated as connection-fatal by the relay loop.
        for msg in ["connection reset by peer", "recv_exact timed out after 60s"] {
            let engine: Box<dyn Engine> = Box::new(RstStepEngine(EngineError::Backend(msg.into())));
            let runner = Arc::new(Runner {
                builder: Mutex::new(None),
                slot: Arc::new(EngineSlot::new(Some(engine))),
                model: Mutex::new(None),
                closing: Arc::new(AtomicBool::new(false)),
                failure: Mutex::new(EngineFailure::default()),
            });
            let driver = runner.clone();
            let handle = std::thread::spawn(move || driver.run_relay_loop());
            let start = std::time::Instant::now();
            while !handle.is_finished() {
                if start.elapsed() > std::time::Duration::from_secs(5) {
                    panic!("relay loop did not exit on connection-fatal step() for {msg:?}");
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert_eq!(
                handle.join().unwrap(),
                RelayExit::ConnectionFatal,
                "expected ConnectionFatal exit for {msg:?}"
            );
        }
    }

    #[tokio::test]
    async fn step_error_surfaces_error_chunk_then_terminates() {
        let runner = Runner::new(Box::new(FailingBuilder));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        let mut stream = runner
            .generate(GenerationTask::new("t1", "hello").with_max_tokens(8))
            .unwrap();
        // The first poll hits the step error. The failure must reach the
        // consumer as a final error chunk — a bare end-of-stream builds a
        // 200 with truncated text and finish_reason "stop" at the API layer,
        // indistinguishable from the model choosing to stop.
        let chunk = stream
            .next()
            .await
            .expect("failed task must surface a final error chunk, not a silent end");
        assert!(chunk.is_final);
        assert!(
            chunk
                .error
                .as_deref()
                .is_some_and(|e| e.contains("transport down")),
            "error chunk must carry the step failure, got: {:?}",
            chunk.error
        );
        // And then the stream terminates — no empty-step spinning.
        assert!(stream.next().await.is_none());
    }

    /// Engine that fails one named task with a task-attributed error on its
    /// first step, then serves every other task one token + a final marker.
    /// Models concurrent serving where task A's transport dies while B is
    /// healthy.
    struct SelectiveFailEngine {
        fail: TaskId,
        tasks: Vec<TaskId>,
        served: std::collections::HashSet<TaskId>,
    }

    impl Engine for SelectiveFailEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> Result<(), EngineError> {
            self.tasks.push(task.task_id);
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            if self.tasks.iter().any(|t| t == &self.fail) {
                // Abandon the doomed task and report it by id.
                self.tasks.retain(|t| t != &self.fail);
                return Err(
                    EngineError::Backend("transport down".into()).for_task(self.fail.clone())
                );
            }
            // Serve the first not-yet-served task a single final chunk.
            let next = self
                .tasks
                .iter()
                .find(|t| !self.served.contains(*t))
                .cloned();
            match next {
                Some(tid) => {
                    self.served.insert(tid.clone());
                    Ok(vec![(tid.clone(), Chunk::final_marker(tid, "ok"))])
                }
                None => Ok(Vec::new()),
            }
        }
    }

    struct SelectiveFailBuilder(TaskId);

    #[async_trait::async_trait]
    impl Builder for SelectiveFailBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(SelectiveFailEngine {
                fail: self.0,
                tasks: Vec::new(),
                served: std::collections::HashSet::new(),
            }))
        }
    }

    #[tokio::test]
    async fn step_err_for_other_task_does_not_kill_healthy_stream() {
        // Two concurrent streams share one engine. Task "a" fails with a
        // task-attributed error; task "b" must survive and finish, and only
        // "a" ends.
        let runner = Runner::new(Box::new(SelectiveFailBuilder("a".to_string())));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        let mut stream_a = runner
            .generate(GenerationTask::new("a", "x").with_max_tokens(4))
            .unwrap();
        let mut stream_b = runner
            .generate(GenerationTask::new("b", "y").with_max_tokens(4))
            .unwrap();

        // Drive B first: it polls the engine, observes the err attributed to
        // "a", routes the failure to "a", and keeps going to serve itself.
        let b_chunk = stream_b.next().await;
        assert!(
            b_chunk.as_ref().map(|c| c.is_final).unwrap_or(false),
            "healthy task b's stream was killed by task a's failure: {b_chunk:?}"
        );

        // A's stream surfaces the routed failure as a final error chunk —
        // ending it silently would give A's client a truncated 200.
        let a_chunk = stream_a
            .next()
            .await
            .expect("failed task a must surface a final error chunk, not a silent end");
        assert!(a_chunk.is_final);
        assert!(
            a_chunk
                .error
                .as_deref()
                .is_some_and(|e| e.contains("transport down")),
            "task a's error chunk must carry the failure, got: {:?}",
            a_chunk.error
        );
        assert!(stream_a.next().await.is_none());
        // B's stream is now complete too.
        assert!(stream_b.next().await.is_none());
    }

    /// Contract-violating engine: every step re-emits the SAME foreign-task
    /// Err and never clears it (real engines drop the failed task). Models a
    /// pathological non-clearing engine that would otherwise busy-spin the
    /// observing stream's `continue`.
    struct ForeignErrSpinEngine {
        fail: TaskId,
        steps: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Engine for ForeignErrSpinEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            self.steps.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(EngineError::Backend("transport down".into()).for_task(self.fail.clone()))
        }
    }

    struct ForeignErrSpinBuilder {
        fail: TaskId,
        steps: Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Builder for ForeignErrSpinBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(ForeignErrSpinEngine {
                fail: self.fail,
                steps: self.steps,
            }))
        }
    }

    #[tokio::test]
    async fn repeated_foreign_task_err_bounds_observing_stream() {
        use std::sync::atomic::Ordering;
        // The engine fails task "other" on every step and never clears it.
        // Our stream ("ours") never gets served, but the cross-task error arm
        // must count toward the no-progress guard so we terminate rather than
        // spin a tokio worker forever.
        let steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runner = Runner::new(Box::new(ForeignErrSpinBuilder {
            fail: "other".to_string(),
            steps: steps.clone(),
        }));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        let mut stream = runner
            .generate(GenerationTask::new("ours", "x").with_max_tokens(64))
            .unwrap();

        // Must terminate, not hang — and the abnormal close must surface as
        // a final error chunk (a bare end-of-stream would build a truncated
        // 200 at the API layer), bounded by the no-progress guard.
        let last = stream
            .next()
            .await
            .expect("observing stream must surface an error chunk when the engine wedges");
        assert!(last.is_final);
        assert!(
            last.error.is_some(),
            "guard close must carry an error, got: {last:?}"
        );
        assert!(stream.next().await.is_none());
        // One step per no-progress round; capped by the guard, not unbounded.
        let n = steps.load(Ordering::SeqCst);
        assert!(
            n <= MAX_CONSECUTIVE_EMPTY_STEPS,
            "stream busy-spun on a non-clearing foreign-task Err: {n} steps"
        );
    }

    /// A foreign-task failure routed to a task whose client already went
    /// away (cancelled / stream dropped) must NOT recreate that task's
    /// buffer entry — nothing will ever drain it, so it would leak until
    /// close(). Mirrors the cancelled-check on the distribution path.
    #[tokio::test]
    async fn foreign_err_for_cancelled_task_does_not_recreate_buffer() {
        let steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let runner = Runner::new(Box::new(ForeignErrSpinBuilder {
            fail: "dead".to_string(),
            steps,
        }));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        // "dead" was cancelled before its failure surfaced (the dead
        // transport is often exactly why the client disconnected).
        runner.cancel(&"dead".to_string());
        let mut stream = runner
            .generate(GenerationTask::new("ours", "x").with_max_tokens(4))
            .unwrap();
        // Drive until our stream closes (the engine never serves us).
        while stream.next().await.is_some() {}
        assert!(
            !runner.slot.buffers.lock().chunks.contains_key("dead"),
            "routing a failure to a cancelled task must not recreate its buffer entry"
        );
    }

    /// Engine whose first `step()` panics while holding the engine lock —
    /// an engine bug, but one whose unwind passes straight through
    /// `ChunkStream::poll_next`. It blocks in `step()` until the test has a
    /// second stream parked behind the lock, then panics. Later steps fail
    /// cleanly so a woken stream can terminate instead of panicking in turn.
    struct PanicStepEngine {
        entered: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
        panicked: Arc<AtomicBool>,
    }

    impl Engine for PanicStepEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            if self.panicked.load(Ordering::SeqCst) {
                return Err(EngineError::Backend("engine panicked earlier".into()));
            }
            self.entered.store(true, Ordering::SeqCst);
            // Bounded, so a broken test fails rather than hangs.
            let start = Instant::now();
            while !self.release.load(Ordering::SeqCst)
                && start.elapsed() < std::time::Duration::from_secs(10)
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            self.panicked.store(true, Ordering::SeqCst);
            panic!("engine step blew up");
        }
    }

    struct PanicStepBuilder {
        entered: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
        panicked: Arc<AtomicBool>,
    }

    #[async_trait::async_trait]
    impl Builder for PanicStepBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(PanicStepEngine {
                entered: self.entered,
                release: self.release,
                panicked: self.panicked,
            }))
        }
    }

    /// A panic inside `step()` must still wake the streams parked on the
    /// engine lock.
    ///
    /// `parking_lot` doesn't poison, so the unwind releases the engine and
    /// the next poller could drive it fine — but the drain + wake used to be
    /// straight-line code after the release, which an unwind skips. Every
    /// parked stream then waited `Pending` forever, with no log line and a
    /// perfectly healthy-looking engine.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn step_panic_still_wakes_parked_streams() {
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let panicked = Arc::new(AtomicBool::new(false));
        let runner = Arc::new(Runner::new(Box::new(PanicStepBuilder {
            entered: entered.clone(),
            release: release.clone(),
            panicked: panicked.clone(),
        })));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();

        let stream_a = runner
            .generate(GenerationTask::new("panic-a", "x").with_max_tokens(4))
            .unwrap();
        let mut stream_b = runner
            .generate(GenerationTask::new("panic-b", "y").with_max_tokens(4))
            .unwrap();

        // Poll A on a blocking thread and catch the panic THERE, keeping A's
        // ChunkStream alive across the unwind: dropping it would run
        // `ChunkStream::drop`, whose own release wakes B and would mask the
        // bug under test.
        let (hold_tx, hold_rx) = std::sync::mpsc::channel::<()>();
        let a = tokio::task::spawn_blocking(move || {
            let mut sa = stream_a;
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = Pin::new(&mut sa).poll_next(&mut cx);
            }));
            let _ = hold_rx.recv(); // hold A's stream until the test is done
            caught.is_err()
        });

        // Wait until A is inside step(), holding the engine lock.
        let start = Instant::now();
        while !entered.load(Ordering::SeqCst) {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "stream A never entered step()"
            );
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }

        // B polls, finds the engine contended, and parks with a waker.
        let b = tokio::spawn(async move { stream_b.next().await });
        let start = Instant::now();
        while runner.slot.buffers.lock().step_wakers.is_empty() {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "stream B never parked on the engine lock"
            );
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }

        // Blow up the step with B parked behind the lock.
        release.store(true, Ordering::SeqCst);

        let chunk = tokio::time::timeout(std::time::Duration::from_secs(10), b)
            .await
            .expect("parked stream was never woken after a panicking step()")
            .unwrap();
        let chunk = chunk.expect("woken stream must terminate loud, not silently");
        assert!(chunk.is_final);
        assert!(
            chunk.error.is_some(),
            "woken stream must surface the broken engine: {chunk:?}"
        );

        let _ = hold_tx.send(());
        assert!(a.await.unwrap(), "step() was expected to panic");
    }

    /// Engine that blocks inside `step()` until the test releases it and
    /// records every `cancel()` it is handed. Lets a test hold the engine
    /// lock at a chosen moment, then observe exactly which later lock
    /// acquisition delivered a deferred cancel.
    struct GatedCancelEngine {
        serve: TaskId,
        entered: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
        cancels: Arc<Mutex<Vec<TaskId>>>,
    }

    impl Engine for GatedCancelEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn cancel(&mut self, task_id: &TaskId) {
            self.cancels.lock().push(task_id.clone());
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            self.entered.store(true, Ordering::SeqCst);
            // Bounded, so a broken test fails rather than hangs.
            let start = Instant::now();
            while !self.release.load(Ordering::SeqCst)
                && start.elapsed() < std::time::Duration::from_secs(10)
            {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Ok(vec![(
                self.serve.clone(),
                Chunk::token(self.serve.clone(), 0, "x"),
            )])
        }
    }

    struct GatedCancelBuilder {
        serve: TaskId,
        entered: Arc<AtomicBool>,
        release: Arc<AtomicBool>,
        cancels: Arc<Mutex<Vec<TaskId>>>,
    }

    #[async_trait::async_trait]
    impl Builder for GatedCancelBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(GatedCancelEngine {
                serve: self.serve,
                entered: self.entered,
                release: self.release,
                cancels: self.cancels,
            }))
        }
    }

    /// A cancel deferred past a busy engine must be applied by the next
    /// engine-lock ACQUISITION, not only by the next stream poll.
    ///
    /// Cancelling the sole in-flight request leaves nobody polling, so a
    /// poll-only drain kept the task's engine-side slot and KV region
    /// occupied until some unrelated request happened along — hours, on an
    /// idle server — while the queue's own contract said "the next
    /// engine-lock holder". A plain `submit` is such a holder.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn deferred_cancel_is_applied_by_the_next_lock_acquisition() {
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let polled = Arc::new(AtomicBool::new(false));
        let cancels = Arc::new(Mutex::new(Vec::new()));
        let runner = Arc::new(Runner::new(Box::new(GatedCancelBuilder {
            serve: "holder".to_string(),
            entered: entered.clone(),
            release: release.clone(),
            cancels: cancels.clone(),
        })));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();

        let holder = runner
            .generate(GenerationTask::new("holder", "x").with_max_tokens(64))
            .unwrap();
        // Exactly ONE manual poll, on a blocking thread: one engine-lock
        // acquisition, and the stream is kept alive afterwards so its Drop
        // (which also takes the lock) can't be what applies the cancel.
        let (hold_tx, hold_rx) = std::sync::mpsc::channel::<()>();
        let polled_by_task = polled.clone();
        let poll = tokio::task::spawn_blocking(move || {
            let mut s = holder;
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            let out = Pin::new(&mut s).poll_next(&mut cx);
            polled_by_task.store(true, Ordering::SeqCst);
            let _ = hold_rx.recv();
            out.is_ready()
        });

        // Wait until the poll is inside step(), holding the engine lock.
        let start = Instant::now();
        while !entered.load(Ordering::SeqCst) {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "the holding stream never entered step()"
            );
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }

        // Mid-step: this cancel cannot take the lock, so it is deferred.
        // Twice, because the queue is a to-do list, not a log.
        runner.cancel(&"victim".to_string());
        runner.cancel(&"victim".to_string());
        assert_eq!(
            runner.slot.buffers.lock().deferred_cancels,
            vec!["victim".to_string()],
            "a cancel behind a busy engine must be deferred, and deduped"
        );
        assert!(
            cancels.lock().is_empty(),
            "the engine was mid-step; no cancel could have reached it yet"
        );

        // Let the step finish. The poll returns, releasing the engine.
        release.store(true, Ordering::SeqCst);
        let start = Instant::now();
        while !polled.load(Ordering::SeqCst) {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(10),
                "the holding stream's poll never returned"
            );
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
        assert!(
            cancels.lock().is_empty(),
            "nothing has taken the engine lock since the cancel was deferred"
        );

        // A plain submit — no stream polled anywhere — is the next holder.
        runner
            .submit(GenerationTask::new("later", "y").with_max_tokens(1))
            .unwrap();
        assert_eq!(
            &*cancels.lock(),
            &["victim".to_string()],
            "the next engine-lock acquisition must apply the deferred cancel"
        );
        assert!(
            runner.slot.buffers.lock().deferred_cancels.is_empty(),
            "applying the queue must clear it"
        );

        let _ = hold_tx.send(());
        assert!(poll.await.unwrap(), "the gated poll should have produced");
    }

    /// One task per `step()`, run to the end inside that step the way stateful ov-genai and
    /// single-stage sparse-moe run theirs. A task whose prompt is `spin` keeps going until its
    /// [`InflightCancel`] says stop (2 s safety cap, so a broken test fails instead of hanging); any
    /// other prompt finishes at once with `done`. Logs each step's start and end per task.
    /// `(task, "start" | "end", when)` per step, shared with the test.
    type StepLog = Arc<Mutex<Vec<(TaskId, &'static str, Instant)>>>;

    struct PollingCancelEngine {
        ic: Arc<cascadia_engine::InflightCancel>,
        queue: VecDeque<GenerationTask>,
        log: StepLog,
        cancels: Arc<Mutex<Vec<TaskId>>>,
    }

    impl Engine for PollingCancelEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> Result<(), EngineError> {
            if task.prompt == "too-long" {
                // The submit-time refusal an engine with a known window gives an over-window
                // prompt: nothing is queued.
                return Err(EngineError::PromptTooLong("over the window".into()));
            }
            self.queue.push_back(task);
            Ok(())
        }
        fn cancel(&mut self, task_id: &TaskId) {
            self.cancels.lock().push(task_id.clone());
            self.queue.retain(|t| &t.task_id != task_id);
        }
        fn inflight_cancel(&self) -> Option<Arc<cascadia_engine::InflightCancel>> {
            Some(self.ic.clone())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            let Some(task) = self.queue.pop_front() else {
                return Ok(vec![]);
            };
            if task.prompt == "stall" {
                // Never starts: stays queued, and the step makes no progress.
                self.queue.push_front(task);
                return Ok(vec![]);
            }
            let id = task.task_id.clone();
            // A one-shot engine's cancelled final reports the prompt it counted (3 here).
            let cancelled_chunk = |id: &TaskId| {
                Chunk::final_marker(id.clone(), "")
                    .with_finish_reason(FinishReason::Cancelled)
                    .with_prompt_tokens(3)
            };
            if task.prompt == "slow-begin" {
                // Popped, then held before `begin` until close() has shut the handle (bounded):
                // the pop->begin window, made deterministic.
                self.log.lock().push((id.clone(), "popped", Instant::now()));
                let start = Instant::now();
                while !self.ic.is_shut() && start.elapsed() < Duration::from_secs(2) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            if self.ic.begin(&id) {
                self.ic.end();
                return Ok(vec![(id.clone(), cancelled_chunk(&id))]);
            }
            self.log.lock().push((id.clone(), "start", Instant::now()));
            let mut cancelled = false;
            if task.prompt == "spin" || task.prompt == "slow-begin" {
                let start = Instant::now();
                while start.elapsed() < Duration::from_secs(2) {
                    if self.ic.cancelled() {
                        cancelled = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            self.ic.end();
            self.log.lock().push((id.clone(), "end", Instant::now()));
            let chunk = if cancelled {
                cancelled_chunk(&id)
            } else if task.prompt == "spin" || task.prompt == "slow-begin" {
                Chunk::final_marker(id.clone(), "timeout")
            } else {
                Chunk::final_marker(id.clone(), "done")
            };
            Ok(vec![(id, chunk)])
        }
    }

    struct PollingCancelBuilder {
        ic: Arc<cascadia_engine::InflightCancel>,
        log: StepLog,
        cancels: Arc<Mutex<Vec<TaskId>>>,
    }

    #[async_trait::async_trait]
    impl Builder for PollingCancelBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(PollingCancelEngine {
                ic: self.ic,
                queue: VecDeque::new(),
                log: self.log,
                cancels: self.cancels,
            }))
        }
    }

    struct PollingCancelRig {
        runner: Arc<Runner>,
        ic: Arc<cascadia_engine::InflightCancel>,
        log: StepLog,
        cancels: Arc<Mutex<Vec<TaskId>>>,
    }

    async fn polling_cancel_rig(model: &str) -> PollingCancelRig {
        let ic = Arc::new(cascadia_engine::InflightCancel::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let cancels = Arc::new(Mutex::new(Vec::new()));
        let runner = Arc::new(Runner::new(Box::new(PollingCancelBuilder {
            ic: ic.clone(),
            log: log.clone(),
            cancels: cancels.clone(),
        })));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage(model, "CPU"),
            )
            .await
            .unwrap();
        PollingCancelRig {
            runner,
            ic,
            log,
            cancels,
        }
    }

    fn logged_at(
        log: &Mutex<Vec<(TaskId, &'static str, Instant)>>,
        task: &str,
        what: &str,
    ) -> Option<Instant> {
        log.lock()
            .iter()
            .find(|(t, w, _)| t == task && *w == what)
            .map(|(_, _, at)| *at)
    }

    /// `Runner::cancel` reaches a task running inside one long `step()` through the engine's
    /// `InflightCancel` handle. The deferred engine cancel alone waits for the step to return,
    /// which for a one-shot engine is the whole generation. The step ends within 50 ms and the
    /// next queued task's step starts right after.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_cancel_ends_a_running_step_through_the_inflight_handle() {
        let rig = polling_cancel_rig("runner-inflight-cancel-model").await;
        let a = rig
            .runner
            .generate_async(GenerationTask::new("spin-a", "spin"))
            .await
            .unwrap();
        let b = rig
            .runner
            .generate_async(GenerationTask::new("next-b", "quick"))
            .await
            .unwrap();
        let a_task = tokio::spawn(async move {
            let mut a = a;
            while a.next().await.is_some() {}
        });
        let start = Instant::now();
        while logged_at(&rig.log, "spin-a", "start").is_none() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "A's step never started"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let b_task = tokio::spawn(async move {
            let mut b = b;
            let mut last = None;
            while let Some(c) = b.next().await {
                last = Some(c);
            }
            last
        });

        let cancelled_at = Instant::now();
        rig.runner.cancel(&"spin-a".to_string());
        tokio::time::timeout(Duration::from_secs(5), a_task)
            .await
            .expect("A's stream never ended")
            .unwrap();
        let b_last = tokio::time::timeout(Duration::from_secs(5), b_task)
            .await
            .expect("B's stream never ended")
            .unwrap()
            .expect("B's stream yielded nothing");

        let a_end = logged_at(&rig.log, "spin-a", "end").expect("A's step never ended");
        let b_start = logged_at(&rig.log, "next-b", "start").expect("B's step never started");
        assert!(
            a_end.duration_since(cancelled_at) < Duration::from_millis(50),
            "A's step ran {:?} past its cancel",
            a_end.duration_since(cancelled_at)
        );
        assert!(
            b_start.duration_since(a_end) < Duration::from_millis(50),
            "B's step started {:?} after A's ended",
            b_start.duration_since(a_end)
        );
        assert!(b_last.is_final && b_last.error.is_none(), "{b_last:?}");
        assert_eq!(b_last.text, "done");
    }

    /// `Runner::close` doesn't wait out a running one-shot generation: it ends the current
    /// task through the in-flight handle before it takes the engine lock.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn close_ends_a_running_step_through_the_inflight_handle() {
        let rig = polling_cancel_rig("runner-inflight-close-model").await;
        let a = rig
            .runner
            .generate_async(GenerationTask::new("spin-close", "spin"))
            .await
            .unwrap();
        // Queued behind it, and polled: it must not win the engine after the cancel and run a
        // whole generation while close() waits for the lock. Best-effort: whether it reaches the
        // lock before close() is a race; `close_between_pop_and_begin_runs_no_generation` covers
        // that window deterministically.
        let b = rig
            .runner
            .generate_async(GenerationTask::new("spin-queued", "spin"))
            .await
            .unwrap();
        let a_task = tokio::spawn(async move {
            let mut a = a;
            let mut last = None;
            while let Some(c) = a.next().await {
                last = Some(c);
            }
            last
        });
        let b_task = tokio::spawn(async move {
            let mut b = b;
            while b.next().await.is_some() {}
        });
        let start = Instant::now();
        while logged_at(&rig.log, "spin-close", "start").is_none() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "the step never started"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let prompt_before = cascadia_metrics::TOKENS_PROMPT_TOTAL
            .with_label_values(&["runner-inflight-close-model"])
            .get();
        let runner = rig.runner.clone();
        let closed_at = Instant::now();
        tokio::task::spawn_blocking(move || runner.close())
            .await
            .unwrap();
        let took = closed_at.elapsed();
        assert!(
            took < Duration::from_millis(100),
            "close() waited {took:?} for the running step"
        );
        let last = tokio::time::timeout(Duration::from_secs(5), a_task)
            .await
            .expect("the stream never ended")
            .unwrap()
            .expect("the stream yielded nothing");
        // A shutdown, not a client cancel: the teardown error, as when the slot empties.
        assert!(
            last.error
                .as_deref()
                .is_some_and(|e| e.contains("shutting down")),
            "{last:?}"
        );
        tokio::time::timeout(Duration::from_secs(5), b_task)
            .await
            .expect("the queued stream never ended")
            .unwrap();
        assert!(
            logged_at(&rig.log, "spin-queued", "start").is_none(),
            "the queued task ran a generation during the shutdown"
        );
        // The cancelled final's prompt is booked (teardown, not a client cancel), at least for
        // the running task.
        let prompt = cascadia_metrics::TOKENS_PROMPT_TOTAL
            .with_label_values(&["runner-inflight-close-model"])
            .get();
        assert!(
            prompt - prompt_before >= 3,
            "prompt not booked: {}",
            prompt - prompt_before
        );
    }

    /// A `close()` that lands after a task was popped but before it began still ends it:
    /// the shutdown is latched in the in-flight handle, so the late `begin` reports a cancel and
    /// the task never runs its generation while `close()` waits for the engine lock.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn close_between_pop_and_begin_runs_no_generation() {
        let rig = polling_cancel_rig("runner-inflight-close-popped-model").await;
        let a = rig
            .runner
            .generate_async(GenerationTask::new("slow-a", "slow-begin"))
            .await
            .unwrap();
        let a_task = tokio::spawn(async move {
            let mut a = a;
            while a.next().await.is_some() {}
        });
        let start = Instant::now();
        while logged_at(&rig.log, "slow-a", "popped").is_none() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "the task was never popped"
            );
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let runner = rig.runner.clone();
        let closed_at = Instant::now();
        tokio::task::spawn_blocking(move || runner.close())
            .await
            .unwrap();
        let took = closed_at.elapsed();
        tokio::time::timeout(Duration::from_secs(5), a_task)
            .await
            .expect("the stream never ended")
            .unwrap();
        assert!(
            logged_at(&rig.log, "slow-a", "start").is_none(),
            "the task popped before close() ran its generation"
        );
        assert!(
            took < Duration::from_millis(500),
            "close() waited {took:?} for a generation"
        );
    }

    /// `Runner::interrupt` only signals the handle. It books no metric, writes no tombstone,
    /// defers no engine cancel and never touches the engine lock: the API calls it from a stream
    /// owner's drop while that owner is itself blocked in `step()` holding the lock.
    #[tokio::test]
    async fn interrupt_only_signals_the_inflight_handle() {
        const MODEL: &str = "runner-inflight-interrupt-model";
        let rig = polling_cancel_rig(MODEL).await;
        let id = "intr-1".to_string();
        let cancelled_before = cascadia_metrics::TASKS_CANCELLED_TOTAL
            .with_label_values(&[MODEL])
            .get();
        {
            // Hold the engine lock across the call, made from another thread: an interrupt that
            // took the lock would block there (and fail the timeout below), and one that
            // try-locked would defer a cancel.
            let _held = rig.runner.slot.lock();
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            let runner = rig.runner.clone();
            let caller = id.clone();
            std::thread::spawn(move || {
                runner.interrupt(&caller);
                let _ = done_tx.send(());
            });
            done_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("interrupt blocked on the engine lock");
        }
        let bufs = rig.runner.slot.buffers.lock();
        assert!(!bufs.cancelled.contains(&id), "interrupt wrote a tombstone");
        assert!(
            bufs.deferred_cancels.is_empty(),
            "interrupt deferred an engine cancel"
        );
        drop(bufs);
        assert!(
            rig.cancels.lock().is_empty(),
            "interrupt reached Engine::cancel"
        );
        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            cancelled_before,
            "interrupt booked a cancel"
        );
        assert!(rig.ic.begin(&id), "interrupt never signalled the handle");
        rig.ic.end();
    }

    /// A prompt the engine refuses at submit (over its window) never reaches the in-flight
    /// handle: `generate_async` returns the refusal, nothing signals the handle (no early-cancel
    /// entry left behind for an id that will never begin), no tombstone, no engine cancel, and the
    /// next task runs normally.
    #[tokio::test]
    async fn a_prompt_refused_at_submit_leaves_no_inflight_entry() {
        let rig = polling_cancel_rig("runner-inflight-refused-model").await;
        let id = "refused-1".to_string();
        match rig
            .runner
            .generate_async(GenerationTask::new(id.clone(), "too-long"))
            .await
        {
            Err(EngineError::PromptTooLong(_)) => {}
            Err(e) => panic!("expected PromptTooLong, got {e:?}"),
            Ok(_) => panic!("expected PromptTooLong, got a stream"),
        }
        assert!(
            !rig.runner.slot.buffers.lock().cancelled.contains(&id),
            "a refused submit wrote a tombstone"
        );
        assert!(
            rig.cancels.lock().is_empty(),
            "a refused submit reached Engine::cancel"
        );
        assert!(rig.log.lock().is_empty(), "a refused prompt began a step");
        assert!(
            !rig.ic.begin(&id),
            "a refused submit left an early-cancel entry in the handle"
        );
        rig.ic.end();
        let mut next = rig
            .runner
            .generate_async(GenerationTask::new("after-refused", "quick"))
            .await
            .expect("the next task is admitted");
        let mut last = None;
        while let Some(c) = next.next().await {
            last = Some(c);
        }
        let last = last.expect("the next task yielded nothing");
        assert!(
            last.is_final && last.finish_reason != Some(FinishReason::Cancelled),
            "the task after a refusal must run, not be cancelled: {last:?}"
        );
    }

    /// A stream that `fail_stream` ended (here: no progress) while its task is still queued
    /// signals the handle on drop. That ending is about the stream, not the task: the task can
    /// still be begun later, with no consumer left.
    #[tokio::test]
    async fn a_failed_streams_drop_still_signals_the_inflight_handle() {
        let rig = polling_cancel_rig("runner-inflight-failed-drop-model").await;
        let mut s = rig
            .runner
            .generate(GenerationTask::new("stall-1", "stall"))
            .unwrap();
        let mut last = None;
        while let Some(c) = s.next().await {
            last = Some(c);
        }
        let last = last.expect("the stalled stream yielded nothing");
        assert!(
            last.is_final && last.error.is_some(),
            "expected the no-progress failure: {last:?}"
        );
        drop(s);
        assert!(
            rig.ic.begin(&"stall-1".to_string()),
            "a stream ended by fail_stream didn't signal the handle for its still-queued task"
        );
        rig.ic.end();
    }

    /// The slot holds the engine's handle once the runner has started, and lets it go on
    /// close.
    #[tokio::test]
    async fn the_slots_inflight_handle_is_set_on_start_and_cleared_on_close() {
        let rig = polling_cancel_rig("runner-inflight-slot-model").await;
        let held = rig.runner.slot.inflight.lock().clone();
        assert!(
            held.is_some_and(|h| Arc::ptr_eq(&h, &rig.ic)),
            "start didn't store the engine's handle"
        );
        rig.runner.close();
        assert!(
            rig.runner.slot.inflight.lock().is_none(),
            "close kept the handle"
        );
    }

    /// A stream that saw its final chunk doesn't signal the handle on drop, so finished ids
    /// don't fill its bounded early-cancel set. A stream dropped before its end still does.
    #[tokio::test]
    async fn a_done_streams_drop_does_not_signal_the_inflight_handle() {
        let rig = polling_cancel_rig("runner-inflight-done-drop-model").await;
        let mut done = rig
            .runner
            .generate(GenerationTask::new("done-1", "quick"))
            .unwrap();
        let mut last = None;
        while let Some(c) = done.next().await {
            last = Some(c);
        }
        assert!(last.is_some_and(|c| c.is_final));
        drop(done);
        assert!(
            !rig.ic.begin(&"done-1".to_string()),
            "a finished stream's drop signalled the handle"
        );
        rig.ic.end();

        let open = rig
            .runner
            .generate(GenerationTask::new("open-2", "quick"))
            .unwrap();
        drop(open);
        assert!(
            rig.ic.begin(&"open-2".to_string()),
            "an unfinished stream's drop must signal the handle"
        );
        rig.ic.end();
    }

    /// The deferred-cancel queue is a bounded to-do list. A runner whose
    /// engine nobody locks (a relay stage taking cancel() calls) would
    /// otherwise accrete one entry per cancelled request for the life of
    /// the process.
    #[test]
    fn deferred_cancel_queue_dedups_and_is_bounded() {
        let slot = EngineSlot::new(None);
        for _ in 0..8 {
            slot.defer_cancel(&"same".to_string());
        }
        assert_eq!(
            slot.buffers.lock().deferred_cancels,
            vec!["same".to_string()],
            "re-cancelling one task must not queue it twice"
        );
        for i in 0..MAX_DEFERRED_CANCELS + 16 {
            slot.defer_cancel(&format!("t{i}"));
        }
        assert_eq!(
            slot.buffers.lock().deferred_cancels.len(),
            MAX_DEFERRED_CANCELS,
            "the queue must stop growing at its cap"
        );
    }

    /// Engine that never errors and never produces: every step is Ok(empty).
    /// Models a wedged engine that stalls instead of failing.
    struct StallingEngine;

    impl Engine for StallingEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            Ok(Vec::new())
        }
    }

    struct StallingBuilder;

    #[async_trait::async_trait]
    impl Builder for StallingBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(StallingEngine))
        }
    }

    /// The no-progress guard must fail loud: an engine that wedges by
    /// producing nothing (rather than by erroring) is a failure the client
    /// must see, not a truncated 200 with finish_reason "stop".
    #[tokio::test]
    async fn no_progress_close_surfaces_error_chunk() {
        let runner = Runner::new(Box::new(StallingBuilder));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        let mut stream = runner
            .generate(GenerationTask::new("t1", "hello").with_max_tokens(8))
            .unwrap();
        let last = stream
            .next()
            .await
            .expect("no-progress close must surface a final error chunk");
        assert!(last.is_final);
        assert!(
            last.error
                .as_deref()
                .is_some_and(|e| e.contains("no progress")),
            "error chunk must name the stall, got: {:?}",
            last.error
        );
        assert!(stream.next().await.is_none());
    }

    /// Engine that holds a task and makes real progress for several steps
    /// without producing a token — a chunked continuous-batching prefill —
    /// signalling liveness with zero-token chunks, then emits output.
    struct SlowPrefillEngine {
        task: Option<TaskId>,
        prefill_steps: usize,
    }

    impl Engine for SlowPrefillEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> Result<(), EngineError> {
            self.task = Some(task.task_id);
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            let Some(id) = self.task.clone() else {
                return Ok(Vec::new());
            };
            if self.prefill_steps > 0 {
                self.prefill_steps -= 1;
                return Ok(vec![(
                    id.clone(),
                    Chunk::token(id, 0, String::new()).with_n_tokens(0),
                )]);
            }
            self.task = None;
            Ok(vec![(
                id.clone(),
                Chunk::final_marker(id, "done").with_n_tokens(1),
            )])
        }
    }

    struct SlowPrefillBuilder {
        prefill_steps: usize,
    }

    #[async_trait::async_trait]
    impl Builder for SlowPrefillBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(SlowPrefillEngine {
                task: None,
                prefill_steps: self.prefill_steps,
            }))
        }
    }

    /// The no-progress guard must not fire on an engine that IS progressing
    /// but has no token to show yet. A continuous-batching prefill spans
    /// ceil(prompt_tokens / max_num_batched_tokens) scheduler iterations
    /// producing nothing, which is far more than MAX_CONSECUTIVE_EMPTY_STEPS
    /// for an ordinary prompt — so such an engine must signal liveness with a
    /// zero-token chunk rather than returning an empty Vec, and the stream
    /// must survive it. (Empty Vec is reserved for "nothing in flight".)
    #[tokio::test]
    async fn zero_token_liveness_chunks_survive_the_no_progress_guard() {
        let runner = Runner::new(Box::new(SlowPrefillBuilder {
            prefill_steps: MAX_CONSECUTIVE_EMPTY_STEPS * 3,
        }));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        let mut stream = runner
            .generate(GenerationTask::new("t1", "a long prompt").with_max_tokens(8))
            .unwrap();
        let mut last_text = String::new();
        let mut saw_final = false;
        while let Some(c) = stream.next().await {
            assert!(
                c.error.is_none(),
                "a progressing prefill must not trip the stall guard: {:?}",
                c.error
            );
            if c.is_final {
                saw_final = true;
                last_text = c.text.clone();
            }
        }
        assert!(saw_final, "stream ended without a final chunk");
        assert_eq!(last_text, "done");
    }

    /// A FIFO engine serving A while B is queued. Like the llama.cpp bridge,
    /// each step blocks briefly while A makes zero-token progress until an
    /// unrelated runtime timer releases it. A stream that self-wakes after
    /// every foreign step keeps the worker busy, so the timer driver runs
    /// only every few dozen polls and the finite fallback reports starvation.
    struct QueuedProgressEngine {
        tasks: VecDeque<TaskId>,
        timer_fired: Arc<AtomicBool>,
        foreign_steps: usize,
    }

    impl Engine for QueuedProgressEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> Result<(), EngineError> {
            self.tasks.push_back(task.task_id);
            Ok(())
        }
        fn cancel(&mut self, task_id: &TaskId) {
            self.tasks.retain(|id| id != task_id);
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            let Some(id) = self.tasks.front().cloned() else {
                return Ok(Vec::new());
            };
            if id == "a" && !self.timer_fired.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(5));
                self.foreign_steps += 1;
                if self.foreign_steps <= 32 {
                    return Ok(vec![(
                        id.clone(),
                        Chunk::token(id, 0, String::new()).with_n_tokens(0),
                    )]);
                }
                self.tasks.pop_front();
                return Ok(vec![(id.clone(), Chunk::error(id, "timer starved"))]);
            }
            self.tasks.pop_front();
            let chunk = if self.timer_fired.load(Ordering::SeqCst) {
                Chunk::final_marker(&id, "done")
            } else {
                Chunk::error(&id, "timer starved")
            };
            Ok(vec![(id, chunk)])
        }
    }

    struct QueuedProgressBuilder(Arc<AtomicBool>);

    #[async_trait::async_trait]
    impl Builder for QueuedProgressBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(QueuedProgressEngine {
                tasks: VecDeque::new(),
                timer_fired: self.0,
                foreign_steps: 0,
            }))
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn queued_stream_yields_foreign_progress_to_unrelated_timer() {
        let timer_fired = Arc::new(AtomicBool::new(false));
        let runner = Runner::new(Box::new(QueuedProgressBuilder(timer_fired.clone())));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("runner-queue-timer", "CPU"),
            )
            .await
            .unwrap();
        let mut a = runner.generate(GenerationTask::new("a", "x")).unwrap();
        assert!(!a.next().await.unwrap().is_final);
        let mut b = runner.generate(GenerationTask::new("b", "x")).unwrap();

        // B and an unrelated timer share the runtime's only worker. The timer
        // is due after 20 ms; A's consumer stays delayed while B drives A.
        let timer = {
            let timer_fired = timer_fired.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                timer_fired.store(true, Ordering::SeqCst);
            })
        };
        let queued = tokio::spawn(async move {
            let chunk = tokio::time::timeout(Duration::from_secs(2), b.next()).await;
            (chunk, b)
        });
        let (b_chunk, mut b) = queued.await.unwrap();
        let b_chunk = b_chunk
            .expect("queued stream must wake itself after yielding foreign progress")
            .expect("queued task must complete after the timer releases A");
        timer.await.unwrap();
        assert!(b_chunk.is_final);
        assert!(b_chunk.error.is_none(), "timer was starved: {b_chunk:?}");
        assert!(b.next().await.is_none());

        // A's consumer was delayed throughout B's poll. Its buffered progress
        // and completion must remain intact, in order, without a false stall.
        let mut saw_progress = false;
        let mut saw_final = false;
        while let Some(chunk) = a.next().await {
            assert!(
                chunk.error.is_none(),
                "A lost its queue progress: {chunk:?}"
            );
            if chunk.is_final {
                saw_final = true;
            } else {
                assert!(!saw_final);
                saw_progress = true;
            }
        }
        assert!(saw_progress && saw_final);
    }

    /// The steps a stream queued behind a retried task drives, as qwen36 runs them. The
    /// steps that produce chunks for the other tasks are driven by those tasks' own streams and
    /// left out. Step 2 fails task "a" and admits its retry, all in one step that returns nothing;
    /// that step does real work, and the engine says so.
    struct RetryingEngine {
        step: usize,
    }

    impl Engine for RetryingEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            self.step += 1;
            Ok(match self.step {
                // 1: a decision pass's prefill; 2: "a"'s failure, recovery and retried prefill;
                // 3: "b"'s admission and prefill; 4: "b"'s final.
                4 => vec![("b".into(), Chunk::final_marker("b", "b done"))],
                _ => Vec::new(),
            })
        }
        fn progressed_without_chunks(&self) -> bool {
            self.step == 2
        }
    }

    struct RetryingBuilder;

    #[async_trait::async_trait]
    impl Builder for RetryingBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(RetryingEngine { step: 0 }))
        }
    }

    /// A stream queued behind a retried task must not count the retry step as empty.
    /// Counted, steps 1-3 are three empty steps in a row and "b" closes with "no progress"
    /// before its own answer; the engine's progress report keeps it alive.
    #[tokio::test]
    async fn a_retry_step_does_not_push_a_queued_stream_toward_the_empty_step_limit() {
        let runner = Runner::new(Box::new(RetryingBuilder));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        let mut b = runner.generate(GenerationTask::new("b", "second")).unwrap();
        let last = b.next().await.expect("b's final chunk");
        assert!(last.error.is_none(), "b closed early: {:?}", last.error);
        assert_eq!(last.text, "b done");
    }

    /// Engine that emits a chunk for EVERY in-flight task on every step — the
    /// shape continuous batching introduces, and the one no engine had before
    /// it. Chunks are numbered so a consumer can tell order from content.
    struct MultiTaskEngine {
        tasks: Vec<TaskId>,
        seq: usize,
        total: usize,
    }

    impl Engine for MultiTaskEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            if self.seq >= self.total {
                return Ok(Vec::new());
            }
            let n = self.seq;
            self.seq += 1;
            let last = self.seq == self.total;
            // Widen the window in which the other stream can be mid-poll while
            // this round is distributed; the race is otherwise rare enough on a
            // fast machine to make the test toothless.
            std::thread::yield_now();
            Ok(self
                .tasks
                .iter()
                .map(|t| {
                    let text = format!("{n},");
                    let c = if last {
                        Chunk::final_marker(t.clone(), text)
                    } else {
                        Chunk::token(t.clone(), 0, text)
                    };
                    (t.clone(), c)
                })
                .collect())
        }
    }

    struct MultiTaskBuilder {
        tasks: Vec<TaskId>,
        total: usize,
    }

    #[async_trait::async_trait]
    impl Builder for MultiTaskBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(MultiTaskEngine {
                tasks: self.tasks.clone(),
                seq: 0,
                total: self.total,
            }))
        }
    }

    /// A stream must deliver ITS OWN chunks in the order the engine produced
    /// them, even while another stream is driving the same engine.
    ///
    /// The failure this guards: poll_next used to return a chunk taken straight
    /// from its own step() call. A stream that found its buffer empty, then
    /// blocked on the engine lock, could have a chunk buffered for it by the
    /// stream holding that lock — and would then return its newer chunk first.
    /// On hardware this turned six identical concurrent prompts into six
    /// different permutations of the right answer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_streams_receive_their_own_chunks_in_order() {
        const N: usize = 40;
        let ids: Vec<TaskId> = vec!["a".to_string(), "b".to_string()];
        let runner = Arc::new(Runner::new(Box::new(MultiTaskBuilder {
            tasks: ids.clone(),
            total: N,
        })));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();

        let expected: String = (0..N).map(|i| format!("{i},")).collect();
        let mut handles = Vec::new();
        for id in ids {
            let r = runner.clone();
            handles.push(tokio::spawn(async move {
                let mut stream = r
                    .generate(GenerationTask::new(id.clone(), "x").with_max_tokens(64))
                    .unwrap();
                let mut got = String::new();
                while let Some(c) = stream.next().await {
                    assert!(c.error.is_none(), "unexpected error chunk: {:?}", c.error);
                    got.push_str(&c.text);
                }
                (id, got)
            }));
        }
        for h in handles {
            let (id, got) = h.await.unwrap();
            assert_eq!(
                got, expected,
                "stream {id} received its chunks out of order"
            );
        }
    }

    /// #16: each stream's metrics must be attributed to ITS OWN generation
    /// while several streams share one engine.
    ///
    /// Every other metrics test drives a single stream, where "recorded at
    /// buffer time" and "recorded at delivery" are the same instant on the
    /// same object — so none of them can tell the two apart. This one can,
    /// and it is the case continuous batching actually runs.
    ///
    /// If `record_chunk_metrics` were called from the distribution loop
    /// (where the polling stream sees OTHER tasks' chunks) instead of from
    /// the step-1 drain, all four assertions below break at once: the
    /// poller would stamp foreign chunks against its own `submitted_at`, a
    /// foreign `is_final` would set the poller's `metrics_finalized` and
    /// silently swallow its own terminal sample, and tokens would be
    /// counted twice — once by the driver, once by the owner.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_streams_attribute_metrics_to_their_own_generation() {
        const MODEL: &str = "runner-metrics-concurrent-model";
        const N: usize = 8;
        const STREAMS: u64 = 2;
        let ids: Vec<TaskId> = vec!["ca".to_string(), "cb".to_string()];
        let runner = Arc::new(Runner::new(Box::new(MultiTaskBuilder {
            tasks: ids.clone(),
            total: N,
        })));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage(MODEL, "CPU"),
            )
            .await
            .unwrap();

        let mut handles = Vec::new();
        for id in ids {
            let r = runner.clone();
            handles.push(tokio::spawn(async move {
                let mut stream = r
                    .generate(GenerationTask::new(id, "x").with_max_tokens(64))
                    .unwrap();
                while stream.next().await.is_some() {}
            }));
        }
        for h in handles {
            h.await.unwrap();
        }

        // Every chunk MultiTaskEngine emits carries text, so all N per task
        // are token-bearing: N tokens, 1 TTFT and N-1 inter-token gaps each.
        assert_eq!(
            cascadia_metrics::TOKENS_GENERATED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            STREAMS * N as u64,
            "tokens must be counted once, by the owning stream"
        );
        assert_eq!(
            cascadia_metrics::GENERATION_TTFT_SECONDS
                .with_label_values(&[MODEL])
                .get_sample_count(),
            STREAMS,
            "one TTFT sample per generation, not per poller"
        );
        assert_eq!(
            cascadia_metrics::GENERATION_INTER_TOKEN_SECONDS
                .with_label_values(&[MODEL])
                .get_sample_count(),
            STREAMS * (N as u64 - 1)
        );
        // The terminal sample is the one a foreign is_final would swallow.
        assert_eq!(
            cascadia_metrics::GENERATION_DURATION_SECONDS
                .with_label_values(&[MODEL, "stop"])
                .get_sample_count(),
            STREAMS,
            "every generation must book its own terminal outcome"
        );
        for (counter, name) in [
            (&cascadia_metrics::TASKS_CANCELLED_TOTAL, "cancelled"),
            (&cascadia_metrics::TASKS_FAILED_TOTAL, "failed"),
        ] {
            assert_eq!(
                counter.with_label_values(&[MODEL]).get(),
                0,
                "clean concurrent completion must not book {name}"
            );
        }
    }

    /// Engine that fails a sequence of DISTINCT foreign tasks, one per step
    /// (clearing each — a correctly-behaving engine), then serves the polled
    /// task a final chunk. Models concurrent serving where several other
    /// requests die in a row while a healthy task waits its turn.
    struct DistinctForeignFailEngine {
        fails: std::collections::VecDeque<TaskId>,
        serve: TaskId,
    }

    impl Engine for DistinctForeignFailEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            if let Some(f) = self.fails.pop_front() {
                // Each foreign failure is distinct and cleared (popped) — the
                // engine is making progress, not hot-spinning one task.
                return Err(EngineError::Backend("transport down".into()).for_task(f));
            }
            Ok(vec![(
                self.serve.clone(),
                Chunk::final_marker(self.serve.clone(), "ok"),
            )])
        }
    }

    struct DistinctForeignFailBuilder {
        fails: Vec<TaskId>,
        serve: TaskId,
    }

    #[async_trait::async_trait]
    impl Builder for DistinctForeignFailBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(DistinctForeignFailEngine {
                fails: self.fails.into_iter().collect(),
                serve: self.serve,
            }))
        }
    }

    #[tokio::test]
    async fn distinct_foreign_task_errs_do_not_kill_healthy_stream() {
        // Three DISTINCT foreign tasks fail in a row (>= MAX_CONSECUTIVE_EMPTY_
        // STEPS) before our task is served. The old "any foreign err bumps the
        // bound" logic false-closed us here; the same-task refinement must let
        // our healthy stream survive and finish.
        let runner = Runner::new(Box::new(DistinctForeignFailBuilder {
            fails: vec!["f1".to_string(), "f2".to_string(), "f3".to_string()],
            serve: "ours".to_string(),
        }));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        let mut stream = runner
            .generate(GenerationTask::new("ours", "x").with_max_tokens(4))
            .unwrap();
        let chunk = stream.next().await;
        assert!(
            chunk.as_ref().map(|c| c.is_final).unwrap_or(false),
            "healthy stream was false-closed by distinct foreign-task errors: {chunk:?}"
        );
        assert!(stream.next().await.is_none(), "stream should be complete");
    }

    /// #16: metric tests use a DEDICATED model id per test — the registry is
    /// process-global and tests in this binary run concurrently, so exact
    /// assertions are only safe on labels no other test touches.
    async fn make_runner_for_model(model: &str) -> Runner {
        let runner = Runner::new(Box::new(MockBuilder::new()));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage(model, "CPU"),
            )
            .await
            .unwrap();
        runner
    }

    struct UsageSequenceEngine(VecDeque<Chunk>);

    impl Engine for UsageSequenceEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, _task: GenerationTask) -> Result<(), EngineError> {
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            Ok(self
                .0
                .pop_front()
                .map(|chunk| vec![(chunk.task_id.clone(), chunk)])
                .unwrap_or_default())
        }
    }

    fn usage_sequence_runner(model: &str, chunks: Vec<Chunk>) -> Runner {
        Runner {
            builder: Mutex::new(None),
            slot: Arc::new(EngineSlot::new(Some(Box::new(UsageSequenceEngine(
                chunks.into(),
            ))))),
            model: Mutex::new(Some(Arc::from(model))),
            closing: Arc::new(AtomicBool::new(false)),
            failure: Mutex::new(EngineFailure::default()),
        }
    }

    #[tokio::test]
    async fn authoritative_completion_metrics_replace_observed_counts_once() {
        // Authoritative totals can be greater OR smaller than provisional
        // fragment counts, and already include any token on the final chunk.
        for (model, partial, final_tokens, authoritative, gaps) in [
            ("runner-usage-zero-fragments", 0, 0, 38, 0),
            ("runner-usage-overestimated-fragments", 1, 0, 1, 1),
            ("runner-usage-authoritative-zero", 1, 0, 0, 1),
            ("runner-usage-final-included", 2, 3, 7, 2),
        ] {
            let mut final_chunk = Chunk::final_marker("usage", "last").with_n_tokens(final_tokens);
            final_chunk.completion_tokens = Some(authoritative);
            let runner = usage_sequence_runner(
                model,
                vec![
                    Chunk::token("usage", 0, "first").with_n_tokens(partial),
                    Chunk::token("usage", 1, "second").with_n_tokens(partial),
                    final_chunk,
                ],
            );
            let mut stream = runner.generate(GenerationTask::new("usage", "x")).unwrap();
            while let Some(chunk) = stream.next().await {
                assert!(chunk.error.is_none());
            }
            drop(stream);
            assert_eq!(
                cascadia_metrics::TOKENS_GENERATED_TOTAL
                    .with_label_values(&[model])
                    .get(),
                authoritative as u64,
                "final usage must replace, not add to, partial counts"
            );
            assert_eq!(
                cascadia_metrics::GENERATION_TTFT_SECONDS
                    .with_label_values(&[model])
                    .get_sample_count(),
                1,
                "zero-count text fragments must still record first delivery"
            );
            assert_eq!(
                cascadia_metrics::GENERATION_INTER_TOKEN_SECONDS
                    .with_label_values(&[model])
                    .get_sample_count(),
                gaps,
                "unknown-count fragments must not become token-latency samples"
            );
            assert_eq!(
                cascadia_metrics::GENERATION_DURATION_SECONDS
                    .with_label_values(&[model, "stop"])
                    .get_sample_count(),
                1
            );
        }
    }

    #[tokio::test]
    async fn aborted_generation_metrics_publish_only_observed_tokens_once() {
        for (model, outcome, partial) in [
            ("runner-usage-error", "error", 2),
            ("runner-usage-cancel", "cancelled", 2),
            ("runner-usage-teardown", "teardown", 2),
            ("runner-usage-unknown-cancel", "cancelled", 0),
        ] {
            // A failed terminal chunk must never override partial generation
            // with a claimed successful completion total.
            let mut error = Chunk::error("usage", "failed");
            error.completion_tokens = Some(999);
            let runner = usage_sequence_runner(
                model,
                vec![
                    Chunk::token("usage", 0, "partial").with_n_tokens(partial),
                    error,
                ],
            );
            let mut stream = runner.generate(GenerationTask::new("usage", "x")).unwrap();
            assert!(!stream.next().await.unwrap().is_final);
            match outcome {
                "error" => {
                    assert!(stream.next().await.unwrap().error.is_some());
                    assert!(stream.next().await.is_none());
                }
                "teardown" => {
                    runner.close();
                    assert!(stream.next().await.unwrap().error.is_some());
                    assert!(stream.next().await.is_none());
                }
                _ => {
                    runner.cancel(&"usage".to_string());
                    assert!(stream.next().await.is_none());
                }
            }
            drop(stream);
            assert_eq!(
                cascadia_metrics::TOKENS_GENERATED_TOTAL
                    .with_label_values(&[model])
                    .get(),
                partial as u64
            );
            assert_eq!(
                cascadia_metrics::GENERATION_DURATION_SECONDS
                    .with_label_values(&[model, outcome])
                    .get_sample_count(),
                1
            );
        }
    }

    #[tokio::test]
    async fn completed_generation_records_metrics() {
        const MODEL: &str = "runner-metrics-complete-model";
        let runner = make_runner_for_model(MODEL).await;
        // 4-word prompt, max_tokens 2 → two 1-token chunks, then an empty
        // final marker with finish_reason "length".
        let task = GenerationTask::new("t-m1", "alpha bravo charlie delta").with_max_tokens(2);
        let mut stream = runner.generate(task).unwrap();
        while stream.next().await.is_some() {}

        assert_eq!(
            cascadia_metrics::TOKENS_GENERATED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            2
        );
        assert_eq!(
            cascadia_metrics::GENERATION_TTFT_SECONDS
                .with_label_values(&[MODEL])
                .get_sample_count(),
            1
        );
        // Two token chunks → exactly ONE inter-token gap. The separate
        // empty final marker must not add an artificial sample.
        assert_eq!(
            cascadia_metrics::GENERATION_INTER_TOKEN_SECONDS
                .with_label_values(&[MODEL])
                .get_sample_count(),
            1
        );
        assert_eq!(
            cascadia_metrics::GENERATION_DURATION_SECONDS
                .with_label_values(&[MODEL, "length"])
                .get_sample_count(),
            1
        );
        // Load + warmup gauges were set at start() (values may be ~0 for the
        // mock; presence of the label pair is the contract).
        //
        // Assert that through the EXPOSITION, not `with_label_values().get()`:
        // that call CREATES the child on first access, so it would fabricate
        // the very label pair it claims to check and then compare a fresh
        // gauge's 0.0 against >= 0.0 — an assertion that cannot fail even if
        // start() never touched either gauge.
        let (_, buf) = cascadia_metrics::encode_text();
        let text = String::from_utf8(buf).expect("exposition is utf-8");
        for family in [
            "cascadia_engine_model_load_duration_seconds",
            "cascadia_engine_warmup_duration_seconds",
        ] {
            let needle = format!("{family}{{device=\"CPU\",model=\"{MODEL}\"}}");
            assert!(text.contains(&needle), "missing {needle} in:\n{text}");
        }
    }

    /// The API ends a stream itself at the context window (`length`) or at
    /// a stop match (`stop`). That is a finished answer, not a client
    /// cancel: it books like an engine final with that reason, the observed
    /// tokens and the prompt count once, and still cancels the engine task.
    #[tokio::test]
    async fn a_stream_finished_early_books_its_reason_not_a_cancel() {
        for (model, reason, label) in [
            ("runner-early-length", FinishReason::Length, "length"),
            ("runner-early-stop", FinishReason::Stop, "stop"),
        ] {
            let runner = usage_sequence_runner(
                model,
                vec![
                    Chunk::token("e", 0, "a").with_prompt_tokens(11),
                    Chunk::token("e", 1, "bc").with_n_tokens(2),
                    Chunk::token("e", 2, "never read"),
                    Chunk::final_marker("e", "").with_prompt_tokens(12),
                ],
            );
            let mut stream = runner.generate(GenerationTask::new("e", "x")).unwrap();
            assert!(!stream.next().await.unwrap().is_final);
            assert!(!stream.next().await.unwrap().is_final);
            stream.finish_early(reason);
            for (outcome, n) in [(label, 1), ("cancelled", 0)] {
                assert_eq!(
                    cascadia_metrics::GENERATION_DURATION_SECONDS
                        .with_label_values(&[model, outcome])
                        .get_sample_count(),
                    n,
                    "{model}: {outcome}"
                );
            }
            assert_eq!(
                cascadia_metrics::TASKS_CANCELLED_TOTAL
                    .with_label_values(&[model])
                    .get(),
                0,
                "{model}"
            );
            assert_eq!(
                cascadia_metrics::TOKENS_GENERATED_TOTAL
                    .with_label_values(&[model])
                    .get(),
                3,
                "{model}"
            );
            assert_eq!(
                cascadia_metrics::TOKENS_PROMPT_TOTAL
                    .with_label_values(&[model])
                    .get(),
                11,
                "{model}"
            );
            assert!(
                runner.slot.buffers.lock().cancelled.contains("e"),
                "{model}: the engine task was not cancelled"
            );
        }
    }

    /// A stream that already ended books nothing more when finished early.
    #[tokio::test]
    async fn finishing_a_completed_stream_early_books_nothing_more() {
        const MODEL: &str = "runner-early-after-final";
        let runner = usage_sequence_runner(
            MODEL,
            vec![Chunk::final_marker("f", "x").with_finish_reason(FinishReason::Stop)],
        );
        let mut stream = runner.generate(GenerationTask::new("f", "x")).unwrap();
        while stream.next().await.is_some() {}
        stream.finish_early(FinishReason::Length);
        for (outcome, n) in [("stop", 1), ("length", 0), ("cancelled", 0)] {
            assert_eq!(
                cascadia_metrics::GENERATION_DURATION_SECONDS
                    .with_label_values(&[MODEL, outcome])
                    .get_sample_count(),
                n,
                "{outcome}"
            );
        }
    }

    #[tokio::test]
    async fn dropped_stream_counts_cancelled_exactly_once() {
        const MODEL: &str = "runner-metrics-cancel-model";
        let runner = make_runner_for_model(MODEL).await;
        let task = GenerationTask::new("t-m2", "alpha bravo charlie delta").with_max_tokens(64);
        let mut stream = runner.generate(task).unwrap();
        let _ = stream.next().await; // one chunk, then the client goes away
        drop(stream);
        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            1
        );
        assert_eq!(
            cascadia_metrics::GENERATION_DURATION_SECONDS
                .with_label_values(&[MODEL, "cancelled"])
                .get_sample_count(),
            1
        );
    }

    /// Engines report the prompt count on their first chunk, and the
    /// API drops the stream at a `stop` match before the final one. The
    /// prompt counter takes the latest count seen and books it once, on
    /// completion or cancel; a completed stream books the final's value.
    #[tokio::test]
    async fn prompt_tokens_are_counted_once_even_when_the_stream_stops_early() {
        for (model, cancel) in [
            ("runner-prompt-early-stop", true),
            ("runner-prompt-complete", false),
        ] {
            let runner = usage_sequence_runner(
                model,
                vec![
                    Chunk::token("p", 0, "a").with_prompt_tokens(11),
                    Chunk::token("p", 1, "b"),
                    Chunk::final_marker("p", "").with_prompt_tokens(12),
                ],
            );
            let mut stream = runner.generate(GenerationTask::new("p", "x")).unwrap();
            assert_eq!(stream.next().await.unwrap().prompt_tokens, Some(11));
            if !cancel {
                while stream.next().await.is_some() {}
            }
            drop(stream);
            assert_eq!(
                cascadia_metrics::TOKENS_PROMPT_TOTAL
                    .with_label_values(&[model])
                    .get(),
                if cancel { 11 } else { 12 },
                "{model}"
            );
        }
    }

    #[tokio::test]
    async fn completed_stream_does_not_count_cancelled() {
        const MODEL: &str = "runner-metrics-clean-model";
        let runner = make_runner_for_model(MODEL).await;
        let task = GenerationTask::new("t-m3", "alpha bravo").with_max_tokens(8);
        let mut stream = runner.generate(task).unwrap();
        while stream.next().await.is_some() {}
        drop(stream);
        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            0
        );
    }

    /// Server teardown (Runner::close with a generation in flight) must NOT
    /// be booked as a client cancellation — the metric's contract is
    /// "explicit cancel or client disconnect".
    #[tokio::test]
    async fn teardown_mid_generation_is_not_counted_cancelled() {
        const MODEL: &str = "runner-metrics-teardown-model";
        let runner = make_runner_for_model(MODEL).await;
        let task = GenerationTask::new("t-td", "alpha bravo charlie delta").with_max_tokens(64);
        let mut stream = runner.generate(task).unwrap();
        let _ = stream.next().await;
        runner.close(); // engine slot empties mid-generation

        // The stream must END LOUD. A bare None is indistinguishable from a
        // completed generation, and the API turns it into a 200 carrying the
        // partial text with finish_reason "stop" — telling the client the
        // model finished normally while the server was going away.
        let last = stream
            .next()
            .await
            .expect("teardown must surface a terminal chunk, not a silent end-of-stream");
        assert!(
            last.error.is_some(),
            "teardown chunk must carry an error so the API fails the request: {last:?}"
        );
        assert!(stream.next().await.is_none());
        drop(stream);

        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            0,
            "a restart is not a client cancellation"
        );
        // Nor is it an engine fault: booking it failed would put planned
        // maintenance on the primary failure SLO.
        assert_eq!(
            cascadia_metrics::TASKS_FAILED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            0,
            "a restart is not an engine failure"
        );
        // But it IS an outcome. Recording nothing left completed+failed+
        // cancelled < started after every restart, with no metric to explain
        // the gap.
        assert_eq!(
            cascadia_metrics::GENERATION_DURATION_SECONDS
                .with_label_values(&[MODEL, "teardown"])
                .get_sample_count(),
            1
        );
    }

    /// The same shutdown, with the opposite interleaving: the stream is
    /// DROPPED before it is ever polled again.
    ///
    /// Both orderings are reachable on the real shutdown path — per-connection
    /// tasks are spawned, so they keep running while `close()` is dispatched —
    /// and nothing sequences them. Before `Runner::closing`, which one won
    /// decided whether the generation was booked as a client cancellation or
    /// as nothing at all, so every restart produced a nondeterministic cancel
    /// spike whose size no one could correct for.
    #[tokio::test]
    async fn teardown_books_the_same_outcome_when_the_stream_is_dropped_first() {
        const MODEL: &str = "runner-metrics-teardown-drop-model";
        let runner = make_runner_for_model(MODEL).await;
        let task = GenerationTask::new("t-td2", "alpha bravo charlie delta").with_max_tokens(64);
        let mut stream = runner.generate(task).unwrap();
        let _ = stream.next().await;
        runner.close();
        drop(stream); // never polled again — Drop decides the outcome

        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            0,
            "drop-first teardown must not book a client cancellation either"
        );
        assert_eq!(
            cascadia_metrics::GENERATION_DURATION_SECONDS
                .with_label_values(&[MODEL, "teardown"])
                .get_sample_count(),
            1,
            "both orderings must book the SAME outcome"
        );
    }

    /// Engine that acknowledges every task with a final marker tagged
    /// FinishReason::Cancelled — the contract-blessed way for an engine to
    /// surface a cancel it honored.
    struct CancelAckEngine(Vec<TaskId>);

    impl Engine for CancelAckEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> Result<(), EngineError> {
            self.0.push(task.task_id);
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            Ok(self
                .0
                .pop()
                .map(|tid| {
                    let c = Chunk::final_marker(tid.clone(), "")
                        .with_finish_reason(cascadia_types::FinishReason::Cancelled);
                    (tid, c)
                })
                .into_iter()
                .collect())
        }
    }

    struct CancelAckBuilder;

    #[async_trait::async_trait]
    impl Builder for CancelAckBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(CancelAckEngine(Vec::new())))
        }
    }

    /// An engine-acknowledged cancel (Cancelled final marker) must land in
    /// TASKS_CANCELLED_TOTAL exactly once — same counter as the tombstone /
    /// Drop cancel paths — so the cancelled counter and the cancelled
    /// duration histogram never diverge.
    #[tokio::test]
    async fn cancel_ack_final_chunk_counts_cancelled_exactly_once() {
        const MODEL: &str = "runner-metrics-cancelack-model";
        let runner = Runner::new(Box::new(CancelAckBuilder));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage(MODEL, "CPU"),
            )
            .await
            .unwrap();
        let mut stream = runner
            .generate(GenerationTask::new("t-ca", "x").with_max_tokens(4))
            .unwrap();
        while stream.next().await.is_some() {}
        drop(stream); // Drop must not double-count (metrics_finalized set)
        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            1
        );
        assert_eq!(
            cascadia_metrics::GENERATION_DURATION_SECONDS
                .with_label_values(&[MODEL, "cancelled"])
                .get_sample_count(),
            1
        );
    }

    // -----------------------------------------------------------------
    // H1: `generate_async` cancellation-safety.
    //
    // `spawn_blocking(...).await` is a cancellation point that can pend for
    // a full engine step. Dropping the caller's future there DETACHES the
    // closure rather than cancelling it, so the submit still runs — and
    // before the fix no `ChunkStream` was ever constructed for the task, so
    // nothing cancelled it and nothing drained it.
    // -----------------------------------------------------------------

    /// What the engine was actually asked to do. Enough to tell "never
    /// admitted" from "admitted and ground through tokens nobody read".
    #[derive(Default, Debug)]
    struct EngineLog {
        submitted: Vec<TaskId>,
        cancelled: Vec<TaskId>,
        produced: Vec<TaskId>,
    }

    /// Lets a test pin the engine mutex down for a deterministic window:
    /// `step()` parks inside the lock until the gate opens.
    #[derive(Default)]
    struct Gate {
        open: AtomicBool,
        entered: std::sync::atomic::AtomicUsize,
        /// While set, `submit()` parks after logging the task, still inside
        /// the engine lock: the window between "the engine has the task" and
        /// "the submit has returned and released the lock".
        hold_submit: AtomicBool,
    }

    impl Gate {
        fn opened() -> Arc<Self> {
            let g = Arc::new(Gate::default());
            g.open.store(true, Ordering::SeqCst);
            g
        }
        fn closed() -> Arc<Self> {
            Arc::new(Gate::default())
        }
        fn release(&self) {
            self.open.store(true, Ordering::SeqCst);
        }
        fn hold_submits(&self) {
            self.hold_submit.store(true, Ordering::SeqCst);
        }
        fn release_submits(&self) {
            self.hold_submit.store(false, Ordering::SeqCst);
        }
        fn steps_entered(&self) -> usize {
            self.entered.load(Ordering::SeqCst)
        }
    }

    /// Recording engine: one token per active task per `step()`, final marker
    /// at `max_tokens`, and a log of every submit / cancel / emission.
    struct RecordingEngine {
        log: Arc<Mutex<EngineLog>>,
        gate: Arc<Gate>,
        active: Vec<(GenerationTask, u32)>,
    }

    impl Engine for RecordingEngine {
        fn warmup(&mut self) {}

        fn submit(&mut self, task: GenerationTask) -> Result<(), EngineError> {
            self.log.lock().submitted.push(task.task_id.clone());
            self.active.push((task, 0));
            while self.gate.hold_submit.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Ok(())
        }

        fn cancel(&mut self, task_id: &TaskId) {
            self.log.lock().cancelled.push(task_id.clone());
            // An id the engine never admitted is a harmless no-op here, as
            // the `Engine::cancel` contract requires and every real impl
            // (ov-runtime, genai, dist_spec, sparse-moe) implements via
            // `retain` / an id-matched conditional.
            self.active.retain(|(t, _)| &t.task_id != task_id);
        }

        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            self.gate.entered.fetch_add(1, Ordering::SeqCst);
            while !self.gate.open.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            if self.active.is_empty() {
                return Ok(Vec::new());
            }
            let mut out = Vec::new();
            let mut still = Vec::new();
            let mut produced = Vec::new();
            for (task, emitted) in self.active.drain(..) {
                let n = emitted + 1;
                produced.push(task.task_id.clone());
                out.push((
                    task.task_id.clone(),
                    Chunk::token(&task.task_id, n as i64, "x "),
                ));
                if n >= task.max_tokens {
                    out.push((task.task_id.clone(), Chunk::final_marker(&task.task_id, "")));
                } else {
                    still.push((task, n));
                }
            }
            self.active = still;
            self.log.lock().produced.extend(produced);
            Ok(out)
        }
    }

    struct RecordingBuilder {
        log: Arc<Mutex<EngineLog>>,
        gate: Arc<Gate>,
    }

    #[async_trait::async_trait]
    impl Builder for RecordingBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(RecordingEngine {
                log: self.log,
                gate: self.gate,
                active: Vec::new(),
            }))
        }
    }

    async fn recording_runner(gate: Arc<Gate>) -> (Arc<Runner>, Arc<Mutex<EngineLog>>) {
        let log = Arc::new(Mutex::new(EngineLog::default()));
        let runner = Arc::new(Runner::new(Box::new(RecordingBuilder {
            log: log.clone(),
            gate,
        })));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        (runner, log)
    }

    /// Poll `cond` until it holds, or fail the test. Used instead of a fixed
    /// sleep so the blocking-pool hand-offs below are waited on, not guessed.
    async fn await_until(label: &str, mut cond: impl FnMut() -> bool) {
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while !cond() {
            assert!(Instant::now() < deadline, "timed out waiting for {label}");
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
    }

    /// (a) The caller's future is dropped while its submit is parked on the
    /// engine mutex behind another stream's in-flight step — the axum
    /// client-disconnect shape, hitting at the moment the wait is longest.
    ///
    /// The detached submit runs anyway. It must not leave a ghost: no engine
    /// admission, no chunks accreting under an id nobody drains, once the
    /// lock churns.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dropped_generate_async_leaves_no_ghost_task() {
        let gate = Gate::closed();
        let (runner, log) = recording_runner(gate.clone()).await;

        // A holder stream takes the engine mutex and parks inside `step()`.
        let holder_runner = runner.clone();
        let holder = tokio::spawn(async move {
            let mut s = holder_runner
                .generate_async(GenerationTask::new("holder", "x").with_max_tokens(4))
                .await
                .unwrap();
            let mut n = 0usize;
            while let Some(c) = s.next().await {
                assert!(c.error.is_none(), "holder failed: {:?}", c.error);
                n += 1;
            }
            n
        });
        await_until("the holder to enter step() with the engine locked", || {
            gate.steps_entered() >= 1
        })
        .await;

        // The engine mutex is held for the whole of this window, so the
        // ghost's submit cannot complete and the caller goes away first.
        let dropped = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            runner.generate_async(GenerationTask::new("ghost", "x").with_max_tokens(64)),
        )
        .await;
        assert!(
            dropped.is_err(),
            "the submit must still be in flight when the caller's future is dropped"
        );
        // Release BEFORE asserting: the holder is parked inside `step()` with
        // the engine mutex held, so a panic here would wedge the runtime's
        // teardown instead of reporting the failure. `timeout` has already
        // dropped the inner future (and run the guard) by the time it returns
        // Err, so the window under test is closed either way.
        gate.release();
        assert!(
            runner.slot.buffers.lock().cancelled.contains("ghost"),
            "the drop guard must have tombstoned the abandoned task"
        );

        // Churn the lock: the holder finishes, then two more full generations
        // run. Every one of those polls would step a ghost that got admitted.
        assert!(holder.await.unwrap() > 0);
        for i in 0..2 {
            let mut s = runner
                .generate_async(GenerationTask::new(format!("after-{i}"), "x").with_max_tokens(2))
                .await
                .unwrap();
            while s.next().await.is_some() {}
        }

        let log = log.lock();
        assert!(
            !log.produced.iter().any(|t| t == "ghost"),
            "abandoned task was admitted and generated tokens nobody reads: {log:?}"
        );
        assert!(
            !log.submitted.iter().any(|t| t == "ghost")
                || log.cancelled.iter().any(|t| t == "ghost"),
            "abandoned task was neither refused at submit nor cancelled: {log:?}"
        );
        drop(log);
        assert!(
            !runner.slot.buffers.lock().chunks.contains_key("ghost"),
            "chunks accreted for a task with no owner"
        );
    }

    /// The other half of (a): the submit LANDS, and only then is the caller's
    /// future dropped. Nothing refuses it, so the drop guard is the only
    /// thing that can retire the task — it must cancel it at the engine.
    ///
    /// "Landed" means the submit has returned and released the engine lock,
    /// not merely that the engine has logged the task: the engine logs it
    /// from inside the lock, and a drop in that gap finds the lock busy and
    /// defers the engine cancel instead (the next test covers that order).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn generate_async_dropped_after_submit_landed_cancels_the_task() {
        let (runner, log) = recording_runner(Gate::opened()).await;

        {
            let fut = runner.generate_async(GenerationTask::new("ghost", "x").with_max_tokens(64));
            futures::pin_mut!(fut);
            // First poll dispatches the submit; the join is still pending.
            assert!(futures::poll!(fut.as_mut()).is_pending());
            await_until("the detached submit to reach the engine", || {
                log.lock().submitted.iter().any(|t| t == "ghost")
            })
            .await;
            // Nothing else takes the engine lock here, so a free lock means
            // the submit closure has returned and dropped its guard.
            await_until("the detached submit to release the engine lock", || {
                !runner.slot.engine.is_locked()
            })
            .await;
            // Dropped without ever being polled again — no stream is built.
        }

        assert!(
            log.lock().cancelled.iter().any(|t| t == "ghost"),
            "an admitted-but-unowned task must be cancelled at the engine: {:?}",
            log.lock()
        );
        // Churn the engine: a still-admitted ghost would generate here.
        let mut s = runner
            .generate_async(GenerationTask::new("after", "x").with_max_tokens(2))
            .await
            .unwrap();
        while s.next().await.is_some() {}
        assert!(
            !log.lock().produced.iter().any(|t| t == "ghost"),
            "cancelled ghost still generated: {:?}",
            log.lock()
        );
    }

    /// The gap the test above waits out: the engine has admitted the task,
    /// but the submit still holds the engine lock when the caller's future is
    /// dropped. The guard's cancel cannot take the lock, so it defers the
    /// engine cancel; the next lock holder must apply it before the ghost
    /// ever steps.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn generate_async_dropped_while_submit_holds_the_lock_defers_the_cancel() {
        let gate = Gate::opened();
        gate.hold_submits();
        let (runner, log) = recording_runner(gate.clone()).await;

        {
            let fut = runner.generate_async(GenerationTask::new("ghost", "x").with_max_tokens(64));
            futures::pin_mut!(fut);
            assert!(futures::poll!(fut.as_mut()).is_pending());
            await_until("the detached submit to reach the engine", || {
                log.lock().submitted.iter().any(|t| t == "ghost")
            })
            .await;
            // Dropped while the submit is parked inside the engine lock.
        }
        // Release BEFORE asserting: the held submit is on a blocking thread
        // the runtime's teardown would wait on.
        gate.release_submits();
        {
            let bufs = runner.slot.buffers.lock();
            assert!(
                bufs.cancelled.contains("ghost"),
                "the drop guard must have tombstoned the abandoned task"
            );
            assert!(
                bufs.deferred_cancels.iter().any(|t| t == "ghost"),
                "a cancel that found the engine busy must be queued for the next holder"
            );
        }

        // The next lock holder applies the queued cancel before its own work.
        let mut s = runner
            .generate_async(GenerationTask::new("after", "x").with_max_tokens(2))
            .await
            .unwrap();
        while s.next().await.is_some() {}
        let log = log.lock();
        assert!(
            log.cancelled.iter().any(|t| t == "ghost"),
            "the deferred cancel never reached the engine: {log:?}"
        );
        assert!(
            !log.produced.iter().any(|t| t == "ghost"),
            "cancelled ghost still generated: {log:?}"
        );
    }

    /// (b), unit form: a tombstoned id is refused inside `submit` — a benign
    /// no-op `Ok(())`, and the engine never sees the task. A fresh id still
    /// lands, so the check refuses exactly one thing.
    #[tokio::test]
    async fn submit_refuses_an_already_tombstoned_id() {
        let (runner, log) = recording_runner(Gate::opened()).await;
        runner.cancel(&"ghost".to_string());
        runner
            .submit(GenerationTask::new("ghost", "x").with_max_tokens(8))
            .expect("a refused submit is a no-op Ok, not an error");
        runner
            .submit(GenerationTask::new("live", "x").with_max_tokens(8))
            .unwrap();
        let log = log.lock();
        assert!(
            !log.submitted.iter().any(|t| t == "ghost"),
            "a cancelled task must never reach the engine: {log:?}"
        );
        assert!(
            log.submitted.iter().any(|t| t == "live"),
            "the tombstone check must not refuse healthy submits: {log:?}"
        );
    }

    /// (b), the real ordering race: the caller's future is dropped BEFORE the
    /// submit closure has run at all, so the guard's cancel executes FIRST
    /// and the submit would admit the task afterwards. Forced deterministic
    /// by capping the blocking pool at one thread and occupying it, which is
    /// exactly the production shape (every worker busy) that makes the race
    /// reachable.
    #[test]
    fn submit_queued_behind_a_drop_is_refused_when_it_finally_runs() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (runner, log) = recording_runner(Gate::opened()).await;

            // Occupy the pool's only blocking thread.
            let (release, blocked) = std::sync::mpsc::channel::<()>();
            let started = Arc::new(AtomicBool::new(false));
            let started_in = started.clone();
            let occupier = tokio::task::spawn_blocking(move || {
                started_in.store(true, Ordering::SeqCst);
                let _ = blocked.recv();
            });
            await_until("the blocking pool's only thread to be occupied", || {
                started.load(Ordering::SeqCst)
            })
            .await;

            // Dispatch + drop. The submit closure is queued, never run.
            let dropped = tokio::time::timeout(
                std::time::Duration::from_millis(50),
                runner.generate_async(GenerationTask::new("ghost", "x").with_max_tokens(64)),
            )
            .await;
            assert!(dropped.is_err());
            assert!(
                log.lock().submitted.is_empty(),
                "the submit closure must still be queued behind the occupier"
            );
            assert!(runner.slot.buffers.lock().cancelled.contains("ghost"));

            // Release the pool. The blocking queue is FIFO, so the barrier
            // below can only run once the ghost's submit closure has finished.
            drop(release);
            occupier.await.unwrap();
            tokio::task::spawn_blocking(|| {}).await.unwrap();

            assert!(
                !log.lock().submitted.iter().any(|t| t == "ghost"),
                "a submit that runs after its caller cancelled must be refused: {:?}",
                log.lock()
            );

            // And the runner is still usable for real work afterwards.
            let mut s = runner
                .generate_async(GenerationTask::new("fresh", "x").with_max_tokens(2))
                .await
                .unwrap();
            let mut n = 0usize;
            while let Some(c) = s.next().await {
                assert!(c.error.is_none(), "{:?}", c.error);
                n += 1;
            }
            assert!(n > 0, "a fresh request must still stream");
        });
    }

    /// (c) The normal path is untouched: polled to completion,
    /// `generate_async` streams exactly what it always did.
    #[tokio::test]
    async fn generate_async_polled_to_completion_is_unaffected() {
        let runner = Arc::new(make_runner().await);
        let task = GenerationTask::new("t-ga", "the quick brown fox").with_max_tokens(2);
        let mut stream = runner.generate_async(task).await.unwrap();
        let mut chunks = Vec::new();
        while let Some(c) = stream.next().await {
            chunks.push(c);
        }
        // Two tokens then a final marker — same as the sync `generate()`.
        // A guard that failed to disarm would have cancelled us to zero.
        assert_eq!(chunks.len(), 3, "{chunks:?}");
        assert_eq!(chunks[0].text, "the ");
        assert_eq!(chunks[1].text, "quick ");
        assert!(chunks.last().unwrap().is_final);
        assert!(chunks.iter().all(|c| c.error.is_none()));
    }

    #[tokio::test]
    async fn failed_generation_counts_failed_metric() {
        const MODEL: &str = "runner-metrics-fail-model";
        let runner = Runner::new(Box::new(FailingBuilder));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage(MODEL, "CPU"),
            )
            .await
            .unwrap();
        let mut stream = runner
            .generate(GenerationTask::new("t-m4", "hello").with_max_tokens(4))
            .unwrap();
        while stream.next().await.is_some() {}
        drop(stream);
        assert_eq!(
            cascadia_metrics::TASKS_FAILED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            1
        );
        // The failure is terminal accounting — the drop must not ALSO count
        // it as cancelled.
        assert_eq!(
            cascadia_metrics::TASKS_CANCELLED_TOTAL
                .with_label_values(&[MODEL])
                .get(),
            0
        );
    }

    // -----------------------------------------------------------------
    // M7(b): `close()` while a stream is parked Pending.
    //
    // A stream that parked on engine contention is woken by exactly one
    // thing: an engine-lock RELEASE (`EngineGuard::drop` drains
    // `step_wakers`). Teardown is the release with nobody coming after it —
    // if `close()` ever empties the slot without paying that drain, every
    // parked stream waits `Pending` forever with no error, no log and no
    // later holder to rescue it, and its client hangs until it gives up.
    // Every wait below is bounded, so that regression FAILS the test
    // instead of hanging the suite.
    // -----------------------------------------------------------------

    /// Stream A pins the engine inside a gated `step()`; stream B parks on
    /// the contention; `close()` starts while B is parked. B must wake and
    /// terminate on the teardown outcome — an error chunk saying the server
    /// is going away, not a bare end-of-stream (which the API layer would
    /// turn into a truncated 200) and not silence.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn close_wakes_a_stream_parked_on_engine_contention() {
        let gate = Gate::closed();
        let (runner, _log) = recording_runner(gate.clone()).await;

        // Both tasks are submitted up front: `generate_async` takes the
        // engine lock only for the submit itself, never for a step, so this
        // runs before anyone is holding it.
        let mut a = runner
            .generate_async(GenerationTask::new("parked-holder", "x").with_max_tokens(2))
            .await
            .unwrap();
        let mut b = runner
            // Far more tokens than this test will ever let it produce: B
            // cannot reach a normal final chunk, so the ONLY terminal
            // outcome available to it is the teardown one.
            .generate_async(GenerationTask::new("parked-waiter", "x").with_max_tokens(1_000_000))
            .await
            .unwrap();

        // A takes the engine lock and parks inside `step()`, holding it.
        let holder = tokio::spawn(async move {
            let mut n = 0usize;
            while a.next().await.is_some() {
                n += 1;
            }
            n
        });
        await_until("the holder to enter step() with the engine locked", || {
            gate.steps_entered() >= 1
        })
        .await;

        // B polls, fails its `try_lock`, registers a waker and parks. From
        // here nothing but a release can move it.
        let waiter = tokio::spawn(async move {
            let mut last = None;
            while let Some(c) = b.next().await {
                last = Some(c);
            }
            last
        });
        await_until("the waiter to park on engine contention", || {
            !runner.slot.buffers.lock().step_wakers.is_empty()
        })
        .await;

        // Teardown begins WHILE B is parked. `close()` blocks on the engine
        // lock until the gate opens, so it needs its own thread; the
        // `closing` flag it sets first (before it reaches for the lock) is
        // the handshake that it is really in flight.
        let closer = {
            let runner = runner.clone();
            tokio::task::spawn_blocking(move || runner.close())
        };
        await_until("close() to start tearing the runner down", || {
            runner.closing.load(Ordering::SeqCst)
        })
        .await;

        // Released LAST, so B spends the whole window parked with a
        // teardown already underway. Two releases follow — A's and
        // `close()`'s — and B must be woken by one of them.
        gate.release();

        let last = tokio::time::timeout(std::time::Duration::from_secs(10), waiter)
            .await
            .expect("the parked stream never woke: teardown stranded it Pending")
            .unwrap()
            .expect("the parked stream ended with no chunk at all (a truncated success)");
        assert_eq!(
            last.error.as_deref(),
            Some("server is shutting down"),
            "a stream parked across teardown must end on the teardown error: {last:?}"
        );
        assert!(last.is_final, "{last:?}");

        closer.await.unwrap();
        // The holder must not be stranded by the teardown either.
        tokio::time::timeout(std::time::Duration::from_secs(10), holder)
            .await
            .expect("the lock holder never finished after teardown")
            .unwrap();
    }

    // -----------------------------------------------------------------
    // Submits that find the engine busy, for an engine that hands out a
    // `SubmitAdmission`: queued in the runner and handed to the engine by
    // the next lock holder, so the caller is not held for a whole step.
    // -----------------------------------------------------------------

    /// Refuses a task whose prompt is `refused`, as [`AdmitEngine::submit`] does.
    /// With `load`, also reports the engine's pending count and cap.
    struct RefuseByPrompt {
        load: Option<(Arc<AtomicUsize>, usize)>,
    }

    impl SubmitAdmission for RefuseByPrompt {
        fn check(&self, task: &GenerationTask) -> Result<(), EngineError> {
            if task.prompt == "refused" {
                return Err(EngineError::PromptTooLong("refused by admission".into()));
            }
            Ok(())
        }
        fn pending_load(&self) -> Option<cascadia_engine::PendingLoad> {
            self.load
                .as_ref()
                .map(|(pending, cap)| cascadia_engine::PendingLoad {
                    pending: pending.load(Ordering::SeqCst),
                    cap: *cap,
                })
        }
    }

    /// Where an [`AdmitEngine`] parks, with the engine lock held.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum ParkAt {
        /// In `cancel` of the task.
        Cancel,
        /// In `submit` of the task, before the engine counts it.
        BeforeCount,
        /// In `submit` of the task, after the engine counts it.
        AfterCount,
    }

    /// Parks an [`AdmitEngine`] at one point for one task until released
    /// (10 s cap, so a broken test fails instead of hanging).
    #[derive(Default)]
    struct Park {
        at: Mutex<Option<(TaskId, ParkAt)>>,
        parked: AtomicBool,
        released: AtomicBool,
    }

    impl Park {
        fn here(&self, task_id: &TaskId, at: ParkAt) {
            if self.at.lock().as_ref() != Some(&(task_id.clone(), at)) {
                return;
            }
            self.parked.store(true, Ordering::SeqCst);
            let start = Instant::now();
            while !self.released.load(Ordering::SeqCst) && start.elapsed() < Duration::from_secs(10)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        fn is_parked(&self) -> bool {
            self.parked.load(Ordering::SeqCst)
        }
        fn release(&self) {
            self.released.store(true, Ordering::SeqCst);
        }
    }

    /// Steps the front task of its queue, one token per `step()` and a final
    /// at `max_tokens`, parking in `step()` while the gate is closed (10 s cap,
    /// so a broken test fails instead of hanging). `submit` refuses what its
    /// admission refuses, a task whose prompt is `engine-refuses`, and any task
    /// past `cap` queued ones. `park` can hold it inside `submit` or `cancel`.
    struct AdmitEngine {
        log: Arc<Mutex<EngineLog>>,
        gate: Arc<Gate>,
        queue: VecDeque<(GenerationTask, u32)>,
        cap: usize,
        admission: Option<Arc<RefuseByPrompt>>,
        /// `queue.len()`, kept current for the admission's `pending_load`.
        pending: Arc<AtomicUsize>,
        park: Arc<Park>,
    }

    impl Engine for AdmitEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> Result<(), EngineError> {
            if let Some(admission) = &self.admission {
                admission.check(&task)?;
            }
            if task.prompt == "engine-refuses" {
                return Err(EngineError::Backend("engine refused".into()));
            }
            if self.queue.len() >= self.cap {
                return Err(EngineError::QueueFull {
                    queued: self.queue.len(),
                    cap: self.cap,
                });
            }
            self.park.here(&task.task_id, ParkAt::BeforeCount);
            let task_id = task.task_id.clone();
            self.log.lock().submitted.push(task.task_id.clone());
            self.queue.push_back((task, 0));
            self.pending.store(self.queue.len(), Ordering::SeqCst);
            self.park.here(&task_id, ParkAt::AfterCount);
            Ok(())
        }
        fn cancel(&mut self, task_id: &TaskId) {
            self.park.here(task_id, ParkAt::Cancel);
            self.log.lock().cancelled.push(task_id.clone());
            self.queue.retain(|(t, _)| &t.task_id != task_id);
            self.pending.store(self.queue.len(), Ordering::SeqCst);
        }
        fn submit_admission(&self) -> Option<Arc<dyn SubmitAdmission>> {
            self.admission
                .clone()
                .map(|a| a as Arc<dyn SubmitAdmission>)
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            self.gate.entered.fetch_add(1, Ordering::SeqCst);
            let start = Instant::now();
            while !self.gate.open.load(Ordering::SeqCst)
                && start.elapsed() < Duration::from_secs(10)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            let Some((task, emitted)) = self.queue.front_mut() else {
                return Ok(Vec::new());
            };
            *emitted += 1;
            let n = *emitted;
            let id = task.task_id.clone();
            let done = n >= task.max_tokens;
            self.log.lock().produced.push(id.clone());
            let mut out = vec![(id.clone(), Chunk::token(&id, n as i64, "x "))];
            if done {
                out.push((id.clone(), Chunk::final_marker(&id, "")));
                self.queue.pop_front();
                self.pending.store(self.queue.len(), Ordering::SeqCst);
            }
            Ok(out)
        }
    }

    struct AdmitBuilder(Option<AdmitEngine>);

    #[async_trait::async_trait]
    impl Builder for AdmitBuilder {
        async fn connect(&mut self, _peers: PeerLayout) -> Result<(), EngineError> {
            Ok(())
        }
        async fn load(
            &mut self,
            _shard: ShardSpec,
        ) -> Result<cascadia_engine::LoadStream, EngineError> {
            Ok(Box::pin(futures::stream::empty()))
        }
        fn build(mut self: Box<Self>) -> Result<Box<dyn Engine>, EngineError> {
            Ok(Box::new(self.0.take().unwrap()))
        }
    }

    /// A started runner over an [`AdmitEngine`] with a queue of `cap`, with or
    /// without its admission.
    async fn admit_runner(
        gate: Arc<Gate>,
        cap: usize,
        admission: bool,
    ) -> (Arc<Runner>, Arc<Mutex<EngineLog>>) {
        admit_runner_with(gate, cap, admission, false).await
    }

    /// [`admit_runner`], with the admission reporting the engine's pending
    /// load when `report_load`.
    async fn admit_runner_with(
        gate: Arc<Gate>,
        cap: usize,
        admission: bool,
        report_load: bool,
    ) -> (Arc<Runner>, Arc<Mutex<EngineLog>>) {
        admit_runner_parked(gate, cap, admission, report_load, Arc::default()).await
    }

    /// [`admit_runner_with`], the engine parking where `park` says.
    async fn admit_runner_parked(
        gate: Arc<Gate>,
        cap: usize,
        admission: bool,
        report_load: bool,
        park: Arc<Park>,
    ) -> (Arc<Runner>, Arc<Mutex<EngineLog>>) {
        let log = Arc::new(Mutex::new(EngineLog::default()));
        let pending = Arc::new(AtomicUsize::new(0));
        let load = report_load.then(|| (pending.clone(), cap));
        let runner = Arc::new(Runner::new(Box::new(AdmitBuilder(Some(AdmitEngine {
            log: log.clone(),
            gate,
            queue: VecDeque::new(),
            cap,
            admission: admission.then(|| Arc::new(RefuseByPrompt { load })),
            pending,
            park,
        })))));
        runner
            .start(
                PeerLayout::single_stage(),
                ShardSpec::single_stage("m", "CPU"),
            )
            .await
            .unwrap();
        (runner, log)
    }

    /// Polls `stream` once on a blocking thread, which parks inside `step()`
    /// with the engine locked until the gate opens, and returns once it is
    /// there. The stream is then kept alive (its drop takes the engine lock
    /// too) until the sender is signalled or dropped; the handle returns it.
    async fn hold_engine(
        gate: &Gate,
        stream: ChunkStream,
    ) -> (
        std::sync::mpsc::Sender<()>,
        tokio::task::JoinHandle<ChunkStream>,
    ) {
        let before = gate.steps_entered();
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let handle = tokio::task::spawn_blocking(move || {
            let mut s = stream;
            let waker = futures::task::noop_waker();
            let mut cx = Context::from_waker(&waker);
            let _ = Pin::new(&mut s).poll_next(&mut cx);
            let _ = rx.recv();
            s
        });
        await_until("the holder to enter step() with the engine locked", || {
            gate.steps_entered() > before
        })
        .await;
        (tx, handle)
    }

    /// [`hold_engine`] on a fresh one-token task `holder`.
    async fn hold_with_holder(
        runner: &Arc<Runner>,
        gate: &Gate,
    ) -> (
        std::sync::mpsc::Sender<()>,
        tokio::task::JoinHandle<ChunkStream>,
    ) {
        let stream = runner
            .generate_async(GenerationTask::new("holder", "x").with_max_tokens(1))
            .await
            .unwrap();
        hold_engine(gate, stream).await
    }

    async fn collect(mut stream: ChunkStream) -> Vec<Chunk> {
        let mut chunks = Vec::new();
        while let Some(c) = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("the stream must end, not hang")
        {
            chunks.push(c);
        }
        chunks
    }

    fn queued(runner: &Runner, id: &str) -> bool {
        runner
            .slot
            .buffers
            .lock()
            .deferred_submits
            .iter()
            .any(|t| t.task_id == id)
    }

    /// A submit behind a running step returns at once instead of waiting the
    /// step out, so the API can send its headers; the task runs once the
    /// engine is free.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn queued_submit_returns_at_once_while_another_task_steps() {
        let gate = Gate::closed();
        let (runner, log) = admit_runner(gate.clone(), 256, true).await;
        let (hold, holder) = hold_with_holder(&runner, &gate).await;

        let b = tokio::time::timeout(
            Duration::from_secs(5),
            runner.generate_async(GenerationTask::new("queued", "x").with_max_tokens(2)),
        )
        .await;
        let was_queued = queued(&runner, "queued");
        // Release BEFORE asserting: the holder is parked inside `step()`.
        gate.release();
        let b = b
            .expect("a submit behind a busy engine must return without waiting for it")
            .unwrap();
        assert!(was_queued, "the task must wait in the runner's queue");
        drop(hold);
        drop(holder.await.unwrap());

        let chunks = collect(b).await;
        assert!(chunks.iter().all(|c| c.error.is_none()), "{chunks:?}");
        assert_eq!(chunks.len(), 3, "two tokens, then the final: {chunks:?}");
        assert!(chunks.last().unwrap().is_final);
        assert!(log.lock().submitted.iter().any(|t| t == "queued"));
    }

    /// An engine without an admission keeps today's submit: it waits for the
    /// engine lock, so every refusal in its `submit` still reaches the caller
    /// before any response starts.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn engine_without_admission_still_waits_for_the_lock() {
        let gate = Gate::closed();
        let (runner, log) = admit_runner(gate.clone(), 256, false).await;
        let (hold, holder) = hold_with_holder(&runner, &gate).await;

        let fut = runner.generate_async(GenerationTask::new("queued", "x").with_max_tokens(2));
        futures::pin_mut!(fut);
        let early = tokio::time::timeout(Duration::from_millis(200), fut.as_mut()).await;
        let reached = log.lock().submitted.iter().any(|t| t == "queued");
        let was_queued = queued(&runner, "queued");
        gate.release();
        assert!(
            early.is_err(),
            "without an admission the submit must wait for the engine lock"
        );
        assert!(!reached && !was_queued);
        let b = fut.await.unwrap();
        drop(hold);
        drop(holder.await.unwrap());
        let chunks = collect(b).await;
        assert!(chunks.iter().all(|c| c.error.is_none()), "{chunks:?}");
        assert!(chunks.last().unwrap().is_final, "{chunks:?}");
    }

    /// The admission's refusal comes back from the submit itself, typed, while
    /// the engine is busy: nothing is queued and nothing tombstoned.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn queued_submit_admission_refusal_is_synchronous() {
        let gate = Gate::closed();
        let (runner, log) = admit_runner(gate.clone(), 256, true).await;
        let (hold, holder) = hold_with_holder(&runner, &gate).await;

        let res = tokio::time::timeout(
            Duration::from_secs(5),
            runner.generate_async(GenerationTask::new("queued", "refused").with_max_tokens(2)),
        )
        .await;
        let was_queued = queued(&runner, "queued");
        gate.release();
        match res {
            Ok(Err(EngineError::PromptTooLong(m))) => assert_eq!(m, "refused by admission"),
            Ok(Err(e)) => panic!("wrong refusal: {e}"),
            Ok(Ok(_)) => panic!("the admission must refuse the task"),
            Err(_) => panic!("an admission refusal must not wait for the engine"),
        }
        assert!(!was_queued);
        assert!(!runner.slot.buffers.lock().cancelled.contains("queued"));
        drop(hold);
        drop(holder.await.unwrap());
        assert!(!log.lock().submitted.iter().any(|t| t == "queued"));
    }

    /// Ends a queued task through `end` (a cancel, or dropping its stream)
    /// before anything drains the queue: the engine never sees the task, and
    /// its stream ends with no chunk.
    async fn queued_task_ended_before_drain(
        end: impl FnOnce(&Arc<Runner>, ChunkStream) -> Option<ChunkStream>,
    ) {
        let gate = Gate::closed();
        let (runner, log) = admit_runner(gate.clone(), 256, true).await;
        let (hold, holder) = hold_with_holder(&runner, &gate).await;

        let b = tokio::time::timeout(
            Duration::from_secs(5),
            runner.generate_async(GenerationTask::new("queued", "x").with_max_tokens(2)),
        )
        .await;
        let Ok(Ok(b)) = b else {
            gate.release();
            panic!("a submit behind a busy engine must return without waiting for it");
        };
        let b = end(&runner, b);
        let still_queued = queued(&runner, "queued");
        let tombstoned = runner.slot.buffers.lock().cancelled.contains("queued");
        gate.release();
        assert!(
            !still_queued,
            "ending the task must take it out of the queue"
        );
        assert!(tombstoned, "ending the task must tombstone it");
        drop(hold);
        drop(holder.await.unwrap());
        if let Some(b) = b {
            assert!(
                collect(b).await.is_empty(),
                "a cancelled queued task yields nothing"
            );
        }
        // Churn the engine lock: a task still queued would be submitted here.
        let after = runner
            .generate_async(GenerationTask::new("after", "x").with_max_tokens(1))
            .await
            .unwrap();
        collect(after).await;
        assert!(
            !log.lock().submitted.iter().any(|t| t == "queued"),
            "{:?}",
            log.lock()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn queued_submit_cancelled_before_drain_never_reaches_the_engine() {
        queued_task_ended_before_drain(|runner, b| {
            runner.cancel(&"queued".to_string());
            Some(b)
        })
        .await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn queued_submit_dropped_stream_never_reaches_the_engine() {
        queued_task_ended_before_drain(|_, b| {
            drop(b);
            None
        })
        .await;
    }

    /// The drain hands the engine its deferred cancels before the queued
    /// submits: an engine at its cap frees the cancelled task's place first,
    /// so the queued task is admitted rather than refused as over the cap.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn drain_applies_cancels_before_submits() {
        let gate = Gate::closed();
        let (runner, log) = admit_runner(gate.clone(), 2, true).await;
        // The engine's queue is full: the holder (64 tokens, so it stays
        // queued after one step) and `victim`.
        let holder_stream = runner
            .generate_async(GenerationTask::new("holder", "x").with_max_tokens(64))
            .await
            .unwrap();
        runner
            .submit(GenerationTask::new("victim", "x").with_max_tokens(64))
            .unwrap();
        let (hold, holder) = hold_engine(&gate, holder_stream).await;

        // Both while the holder steps: the cancel is deferred, the submit queued.
        runner.cancel(&"victim".to_string());
        let b = tokio::time::timeout(
            Duration::from_secs(5),
            runner.generate_async(GenerationTask::new("queued", "x").with_max_tokens(1)),
        )
        .await;
        gate.release();
        let b = b
            .expect("a submit behind a busy engine must return without waiting for it")
            .unwrap();
        drop(hold);
        let held = holder.await.unwrap();

        // The next lock acquisition drains both queues.
        runner.cancel(&"unrelated".to_string());
        assert!(
            log.lock().submitted.iter().any(|t| t == "queued"),
            "the queued task must be admitted once the cancel freed a place: {:?}",
            log.lock()
        );
        assert!(
            !runner
                .slot
                .buffers
                .lock()
                .chunks
                .get("queued")
                .is_some_and(|b| b.iter().any(|c| c.error.is_some())),
            "the queued task must not be refused as over the engine's cap"
        );
        drop(b);
        drop(held);
    }

    /// A refusal the engine makes only when the queued task reaches it ends
    /// that task's stream with a final error chunk.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn queued_submit_engine_refusal_is_an_error_chunk() {
        let gate = Gate::closed();
        let (runner, _log) = admit_runner(gate.clone(), 256, true).await;
        let (hold, holder) = hold_with_holder(&runner, &gate).await;

        let b = tokio::time::timeout(
            Duration::from_secs(5),
            runner
                .generate_async(GenerationTask::new("queued", "engine-refuses").with_max_tokens(2)),
        )
        .await;
        gate.release();
        let b = b
            .expect("a submit behind a busy engine must return without waiting for it")
            .expect("the admission passes it; the engine refuses it later");
        drop(hold);
        drop(holder.await.unwrap());
        let chunks = collect(b).await;
        assert_eq!(chunks.len(), 1, "{chunks:?}");
        assert!(chunks[0].is_final);
        assert_eq!(
            chunks[0].error.as_deref(),
            Some("backend error: engine refused")
        );
    }

    /// Past the runner's queue cap a submit is refused at once with
    /// `QueueFull`; the queued ones still run.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn queued_submit_over_the_cap_is_refused_at_once() {
        let gate = Gate::closed();
        let (runner, _log) = admit_runner(gate.clone(), 256, true).await;
        let (hold, holder) = hold_with_holder(&runner, &gate).await;

        let mut results = Vec::new();
        for i in 0..=MAX_DEFERRED_SUBMITS {
            results.push(
                tokio::time::timeout(
                    Duration::from_secs(5),
                    runner.generate_async(
                        GenerationTask::new(format!("q{i}"), "x").with_max_tokens(1),
                    ),
                )
                .await,
            );
        }
        gate.release();
        let over = results.pop().unwrap();
        match over {
            Ok(Err(EngineError::QueueFull { queued, cap })) => {
                assert_eq!((queued, cap), (MAX_DEFERRED_SUBMITS, MAX_DEFERRED_SUBMITS));
            }
            Ok(Err(e)) => panic!("wrong refusal: {e}"),
            Ok(Ok(_)) => panic!("a submit past the queue cap must be refused"),
            Err(_) => panic!("a submit past the queue cap must not wait for the engine"),
        }
        drop(hold);
        drop(holder.await.unwrap());
        for r in results {
            let chunks = collect(r.expect("queued submits return at once").unwrap()).await;
            assert!(chunks.iter().all(|c| c.error.is_none()), "{chunks:?}");
            assert!(chunks.last().unwrap().is_final, "{chunks:?}");
        }
    }

    /// An engine whose admission reports its pending cap: a submit that would
    /// take the engine's pending tasks plus the runner's queued ones to that
    /// cap is refused at once with `QueueFull`, before any response starts,
    /// rather than queued and refused by the engine at drain as an error chunk.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn queued_submit_past_the_engine_cap_is_refused_at_once() {
        let gate = Gate::closed();
        // Engine cap 2: the holder takes one place, `q0` the other.
        let (runner, log) = admit_runner_with(gate.clone(), 2, true, true).await;
        let holder_stream = runner
            .generate_async(GenerationTask::new("holder", "x").with_max_tokens(64))
            .await
            .unwrap();
        let (hold, holder) = hold_engine(&gate, holder_stream).await;

        let mut results = Vec::new();
        for id in ["q0", "q1"] {
            results.push(
                tokio::time::timeout(
                    Duration::from_secs(5),
                    runner.generate_async(GenerationTask::new(id, "x").with_max_tokens(1)),
                )
                .await,
            );
        }
        let q1_queued = queued(&runner, "q1");
        gate.release();
        let over = results.pop().unwrap();
        let q0 = results
            .pop()
            .unwrap()
            .expect("a submit behind a busy engine must return without waiting for it")
            .expect("q0 fits under the engine's cap");
        match over {
            Ok(Err(EngineError::QueueFull { queued, cap })) => {
                assert_eq!((queued, cap), (2, 2));
            }
            Ok(Err(e)) => panic!("wrong refusal: {e}"),
            Ok(Ok(_)) => panic!("a submit past the engine's cap must be refused before queueing"),
            Err(_) => panic!("a submit past the engine's cap must not wait for the engine"),
        }
        assert!(!q1_queued, "the refused task must not be queued");
        drop(hold);
        let held = holder.await.unwrap();
        let chunks = collect(q0).await;
        assert!(chunks.iter().all(|c| c.error.is_none()), "{chunks:?}");
        assert!(chunks.last().unwrap().is_final, "{chunks:?}");
        assert!(!log.lock().submitted.iter().any(|t| t == "q1"));
        drop(held);
    }

    /// A submit that holds the engine lock but has not handed its task to the
    /// engine yet holds its place against the engine's cap: a submit queueing
    /// meanwhile for the last free place is refused at once with `QueueFull`,
    /// not queued and then refused at drain after its response started. Both
    /// windows: the holder still applying deferred cancels, and inside the
    /// engine's submit before the engine counts the task.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_locked_submit_holds_its_place_against_the_engine_cap() {
        for at in [ParkAt::Cancel, ParkAt::BeforeCount] {
            let park = Arc::new(Park::default());
            // Engine cap 2: `a` takes one place, the locked submit `l` the other.
            let (runner, log) =
                admit_runner_parked(Gate::opened(), 2, true, true, park.clone()).await;
            runner.submit(GenerationTask::new("a", "x")).unwrap();
            let park_id = if at == ParkAt::Cancel {
                runner
                    .slot
                    .buffers
                    .lock()
                    .deferred_cancels
                    .push(TaskId::from("gone"));
                "gone"
            } else {
                "l"
            };
            *park.at.lock() = Some((TaskId::from(park_id), at));
            let r = runner.clone();
            let locked =
                tokio::task::spawn_blocking(move || r.submit(GenerationTask::new("l", "x")));
            await_until(
                "the locked submit to park with the engine lock held",
                || park.is_parked(),
            )
            .await;
            let r = runner.clone();
            let late = tokio::task::spawn_blocking(move || r.submit(GenerationTask::new("d", "x")));
            tokio::time::sleep(Duration::from_millis(100)).await;
            park.release();
            let res = tokio::time::timeout(Duration::from_secs(5), late)
                .await
                .expect("the late submit must return: refused, not queued behind the engine")
                .unwrap();
            match res {
                Err(EngineError::QueueFull { queued, cap }) => {
                    assert_eq!((queued, cap), (2, 2), "{at:?}");
                }
                other => panic!("{at:?}: expected QueueFull, got {other:?}"),
            }
            locked.await.unwrap().unwrap();
            assert!(!queued(&runner, "d"), "{at:?}");
            assert_eq!(log.lock().submitted, ["a", "l"], "{at:?}");
        }
    }

    /// A queued submit that a drain is handing to the engine counts once
    /// against the engine's cap: once the engine counts it, the drain's count
    /// of it is gone, so a submit for the last free place queues instead of a
    /// spurious `QueueFull`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn a_handed_over_submit_counts_once_against_the_engine_cap() {
        let park = Arc::new(Park::default());
        // Engine cap 3: `a` and the queued `q` take two places, `d` the last.
        let (runner, log) = admit_runner_parked(Gate::opened(), 3, true, true, park.clone()).await;
        runner.submit(GenerationTask::new("a", "x")).unwrap();
        {
            // A busy engine: `q` queues.
            let _held = runner.slot.lock();
            let r = runner.clone();
            tokio::task::spawn_blocking(move || r.submit(GenerationTask::new("q", "x")))
                .await
                .unwrap()
                .unwrap();
        }
        assert!(queued(&runner, "q"));
        *park.at.lock() = Some((TaskId::from("q"), ParkAt::AfterCount));
        // A cancel of another task takes the engine lock and hands `q` over.
        let r = runner.clone();
        let drain = tokio::task::spawn_blocking(move || r.cancel(&TaskId::from("other")));
        await_until("the drain to park after the engine counted q", || {
            park.is_parked()
        })
        .await;
        let r = runner.clone();
        let late = tokio::task::spawn_blocking(move || r.submit(GenerationTask::new("d", "x")));
        tokio::time::sleep(Duration::from_millis(100)).await;
        park.release();
        let res = tokio::time::timeout(Duration::from_secs(5), late)
            .await
            .expect("the late submit must return: queued, not refused")
            .unwrap();
        assert!(res.is_ok(), "d fits under the engine's cap: {res:?}");
        drain.await.unwrap();
        drop(runner.slot.lock_applying_cancels());
        assert_eq!(log.lock().submitted, ["a", "q", "d"]);
        assert_eq!(runner.slot.buffers.lock().handing_over, 0);
    }

    /// A drain that finds the slot emptied counts no place for the submits it
    /// took, so a refilled slot does not start with phantom places against
    /// the engine's cap.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_drain_of_an_emptied_slot_counts_no_handover() {
        let (runner, _log) = admit_runner(Gate::opened(), 256, true).await;
        runner.close();
        runner
            .slot
            .buffers
            .lock()
            .deferred_submits
            .push_back(GenerationTask::new("q", "x"));
        drop(runner.slot.lock_applying_cancels());
        let bufs = runner.slot.buffers.lock();
        assert!(bufs.deferred_submits.is_empty());
        assert_eq!(bufs.handing_over, 0);
    }

    /// `close()` empties the slot between the submit's admission check and its
    /// queueing: the re-check under the buffers lock refuses it as not loaded,
    /// and nothing is queued behind an engine that is gone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn queued_submit_racing_an_emptied_slot_is_not_loaded() {
        let (runner, log) = admit_runner(Gate::opened(), 256, true).await;
        // Held as `close()` holds it, so the submit goes to `defer_submit`.
        let guard = runner.slot.lock();
        let slot = runner.slot.clone();
        *runner.slot.before_queue.lock() = Some(Box::new(move || {
            // What `EngineGuard::set(None)` does, under the buffers lock.
            let mut bufs = slot.buffers.lock();
            slot.loaded.store(false, Ordering::SeqCst);
            bufs.deferred_submits.clear();
        }));
        let r = runner.clone();
        let res = tokio::time::timeout(
            Duration::from_secs(5),
            tokio::task::spawn_blocking(move || r.submit(GenerationTask::new("late", "x"))),
        )
        .await;
        let was_queued = queued(&runner, "late");
        let hook_ran = runner.slot.before_queue.lock().is_none();
        drop(guard);
        assert!(hook_ran, "the submit must pass its first loaded check");
        match res {
            Ok(Ok(Err(EngineError::NotLoaded))) => {}
            other => panic!("expected NotLoaded at once, got {other:?}"),
        }
        assert!(!was_queued, "nothing may be queued behind an emptied slot");
        assert!(!log.lock().submitted.iter().any(|t| t == "late"));
    }

    /// A submit that read the admission just before `close()` emptied the
    /// slot, and finds the lock still held, is refused as not loaded instead
    /// of queueing behind an engine that is gone.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn queued_submit_with_no_engine_is_not_loaded() {
        let (runner, log) = admit_runner(Gate::opened(), 256, true).await;
        // Held as `close()` holds it while it empties the slot; the admission
        // is still in place, as the submit that raced the close saw it.
        let guard = runner.slot.lock();
        runner.slot.loaded.store(false, Ordering::SeqCst);
        let r = runner.clone();
        let res = tokio::time::timeout(
            Duration::from_secs(5),
            tokio::task::spawn_blocking(move || r.submit(GenerationTask::new("late", "x"))),
        )
        .await;
        drop(guard);
        match res {
            Ok(Ok(Err(EngineError::NotLoaded))) => {}
            other => panic!("expected NotLoaded at once, got {other:?}"),
        }
        assert!(!queued(&runner, "late"));
        assert!(!log.lock().submitted.iter().any(|t| t == "late"));
    }

    /// `close()` empties the queue, and each queued stream ends on the
    /// teardown error rather than hanging or reaching a torn-down engine.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn close_ends_queued_streams_with_the_teardown_error() {
        let gate = Gate::closed();
        let (runner, log) = admit_runner(gate.clone(), 256, true).await;
        let (hold, holder) = hold_with_holder(&runner, &gate).await;

        let b = tokio::time::timeout(
            Duration::from_secs(5),
            runner.generate_async(GenerationTask::new("queued", "x").with_max_tokens(1_000_000)),
        )
        .await;
        let closer = {
            let runner = runner.clone();
            tokio::task::spawn_blocking(move || runner.close())
        };
        await_until("close() to start tearing the runner down", || {
            runner.closing.load(Ordering::SeqCst)
        })
        .await;
        gate.release();
        let b = b
            .expect("a submit behind a busy engine must return without waiting for it")
            .unwrap();
        tokio::time::timeout(Duration::from_secs(10), closer)
            .await
            .expect("close() never returned")
            .unwrap();
        assert!(
            runner.slot.buffers.lock().deferred_submits.is_empty(),
            "close() must empty the queue"
        );

        let chunks = collect(b).await;
        let last = chunks
            .last()
            .expect("the queued stream ended with no chunk");
        assert_eq!(
            last.error.as_deref(),
            Some("server is shutting down"),
            "{chunks:?}"
        );
        assert!(!log.lock().submitted.iter().any(|t| t == "queued"));
        drop(hold);
        drop(holder.await.unwrap());
    }

    /// `submit_refuses_an_already_tombstoned_id` on the queued path: with an
    /// admission and the engine busy, a tombstoned id is refused where it
    /// would be queued, as a no-op `Ok`.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn queued_submit_refuses_an_already_tombstoned_id() {
        let gate = Gate::closed();
        let (runner, log) = admit_runner(gate.clone(), 256, true).await;
        let (hold, holder) = hold_with_holder(&runner, &gate).await;

        runner.cancel(&"ghost".to_string());
        let r = runner.clone();
        let res = tokio::time::timeout(
            Duration::from_secs(5),
            tokio::task::spawn_blocking(move || {
                r.submit(GenerationTask::new("ghost", "x").with_max_tokens(8))
            }),
        )
        .await;
        let was_queued = queued(&runner, "ghost");
        gate.release();
        res.expect("a submit behind a busy engine must not wait for it")
            .unwrap()
            .expect("a refused submit is a no-op Ok, not an error");
        assert!(!was_queued, "a cancelled task must never be queued");
        drop(hold);
        drop(holder.await.unwrap());
        let after = runner
            .generate_async(GenerationTask::new("after", "x").with_max_tokens(1))
            .await
            .unwrap();
        collect(after).await;
        assert!(!log.lock().submitted.iter().any(|t| t == "ghost"));
    }

    /// A batching engine: every step blocks the calling thread for `step`
    /// and emits one token for every active task (ov-genai's `--cb`).
    struct BatchEngine {
        step: Duration,
        active: Vec<(TaskId, u32)>,
        emitted: Arc<AtomicUsize>,
    }

    impl Engine for BatchEngine {
        fn warmup(&mut self) {}
        fn submit(&mut self, task: GenerationTask) -> Result<(), EngineError> {
            self.active.push((task.task_id, task.max_tokens));
            Ok(())
        }
        fn step(&mut self) -> Result<Vec<(TaskId, Chunk)>, EngineError> {
            if self.active.is_empty() {
                return Ok(Vec::new());
            }
            std::thread::sleep(self.step);
            let mut out = Vec::new();
            for (id, left) in &mut self.active {
                *left -= 1;
                self.emitted.fetch_add(1, Ordering::SeqCst);
                out.push((
                    id.clone(),
                    Chunk::token(id.clone(), 0, "x").with_n_tokens(1),
                ));
                if *left == 0 {
                    out.push((id.clone(), Chunk::final_marker(id.clone(), "")));
                }
            }
            self.active.retain(|(_, left)| *left > 0);
            Ok(out)
        }
    }

    /// A consumer that polls its stream in a tight loop (it never yields
    /// between chunks of its own) steps the engine for every other stream
    /// too; a stream parked behind it must still get each of its chunks as
    /// the step that made it returns, not all of them when the tight
    /// consumer's task ends. The parked stream's wake lands in the stepping
    /// worker's LIFO slot, which no other worker can take, so the stepping
    /// stream has to let that worker run it between steps.
    #[test]
    fn a_parked_stream_gets_its_chunks_beside_a_tight_consumer() {
        let failed: Vec<String> = [1, 2, 4, 8]
            .into_iter()
            .filter_map(|workers| {
                tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(workers)
                    .enable_all()
                    .build()
                    .unwrap()
                    .block_on(parked_beside_tight(workers))
                    .err()
            })
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
    }

    /// `Err` names how B's chunks came out of order with the engine's pace.
    async fn parked_beside_tight(workers: usize) -> Result<(), String> {
        const STEP: Duration = Duration::from_millis(20);
        const B_TOKENS: u32 = 60;
        let emitted = Arc::new(AtomicUsize::new(0));
        let engine: Box<dyn Engine> = Box::new(BatchEngine {
            step: STEP,
            active: Vec::new(),
            emitted: emitted.clone(),
        });
        let runner = Arc::new(Runner {
            builder: Mutex::new(None),
            slot: Arc::new(EngineSlot::new(Some(engine))),
            model: Mutex::new(None),
            closing: Arc::new(AtomicBool::new(false)),
            failure: Mutex::new(EngineFailure::default()),
        });
        let mut a = runner
            .generate_async(GenerationTask::new("tight-a", "x").with_max_tokens(150))
            .await
            .unwrap();
        let tight = tokio::spawn(async move {
            while let Some(chunk) = a.next().await {
                if chunk.is_final {
                    break;
                }
            }
        });
        while emitted.load(Ordering::SeqCst) < 10 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let mut b = runner
            .generate_async(GenerationTask::new("parked-b", "y").with_max_tokens(B_TOKENS))
            .await
            .unwrap();
        let arrivals = tokio::spawn(async move {
            let mut at = Vec::new();
            while let Some(chunk) = b.next().await {
                if chunk.is_final {
                    break;
                }
                at.push(Instant::now());
            }
            at
        })
        .await
        .unwrap();
        tight.await.unwrap();
        assert_eq!(arrivals.len(), B_TOKENS as usize);
        let span = *arrivals.last().unwrap() - arrivals[0];
        let mut gaps: Vec<Duration> = arrivals.windows(2).map(|w| w[1] - w[0]).collect();
        gaps.sort();
        let (median, max) = (gaps[gaps.len() / 2], *gaps.last().unwrap());
        let made_over = STEP * (B_TOKENS - 1);
        eprintln!("workers={workers}: B over {span:?}, median gap {median:?}, max gap {max:?}");
        if span < made_over / 2 {
            return Err(format!(
                "{workers} workers: B's {B_TOKENS} chunks arrived within {span:?}; \
                 the engine took at least {made_over:?}"
            ));
        }
        if max > median * 3 {
            return Err(format!(
                "{workers} workers: B's chunks came in a burst: max gap {max:?}, median {median:?}"
            ));
        }
        Ok(())
    }
}
