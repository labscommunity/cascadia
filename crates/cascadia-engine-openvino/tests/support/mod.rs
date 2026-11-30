//! Shared helpers for the real-model injected-stream tests that chain more
//! than the two stages `injected_reattach_real_model.rs` and
//! `injected_reattach_real_engines.rs` were written for (those two keep their
//! own copies). Generalised from them to N stages and N hops: a counting
//! builder/engine wrapper, the in-process hop, a panic teardown over any
//! number of runners and pumps, a bounded stage start, and request helpers.
//!
//! Not every test binary uses every helper.
#![allow(dead_code)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use cascadia_engine::{
    Builder, ByteStream, Engine, EngineFailure, EngineResult, LoadStream, StreamLinks,
};
use cascadia_runner::Runner;
use cascadia_types::{Chunk, GenerationTask, PeerLayout, ShardSpec, TaskId};
use futures::StreamExt;
use tokio::task::JoinHandle;

pub const DEVICE: &str = "CPU";

/// Upper bound on tearing the chain down after a failed assertion.
const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(120);

// ---------------------------------------------------------------------------
// Counting wrappers: `build()` (once per stage by construction: the runner
// consumes its one builder) and successful re-attaches.
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct Counts {
    pub builds: AtomicUsize,
    pub reattaches: AtomicUsize,
}

impl Counts {
    pub fn builds(&self) -> usize {
        self.builds.load(Ordering::SeqCst)
    }

    pub fn reattaches(&self) -> usize {
        self.reattaches.load(Ordering::SeqCst)
    }
}

/// Any engine's builder plus a `build()` counter; the engine it builds is
/// wrapped so successful re-attaches are counted too. Everything else passes
/// straight through.
struct CountingBuilder {
    inner: Box<dyn Builder>,
    counts: Arc<Counts>,
}

#[async_trait]
impl Builder for CountingBuilder {
    fn configure_listen(&mut self, host: &str, port: u16) {
        self.inner.configure_listen(host, port);
    }

    async fn connect(&mut self, peers: PeerLayout) -> EngineResult<()> {
        self.inner.connect(peers).await
    }

    async fn connect_streams(&mut self, links: StreamLinks) -> EngineResult<()> {
        self.inner.connect_streams(links).await
    }

    async fn load(&mut self, shard: ShardSpec) -> EngineResult<LoadStream> {
        self.inner.load(shard).await
    }

    fn build(self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        self.counts.builds.fetch_add(1, Ordering::SeqCst);
        let inner = self.inner.build()?;
        Ok(Box::new(CountingEngine {
            inner,
            counts: self.counts,
        }))
    }

    fn close(&mut self) {
        self.inner.close();
    }
}

struct CountingEngine {
    inner: Box<dyn Engine>,
    counts: Arc<Counts>,
}

impl Engine for CountingEngine {
    fn warmup(&mut self) {
        self.inner.warmup();
    }

    fn submit(&mut self, task: GenerationTask) -> EngineResult<()> {
        self.inner.submit(task)
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        self.inner.step()
    }

    fn cancel(&mut self, task_id: &TaskId) {
        self.inner.cancel(task_id);
    }

    #[cfg(feature = "kv_coord")]
    fn kv_coordination(&mut self) -> Option<&mut dyn cascadia_engine::KvCoordination> {
        self.inner.kv_coordination()
    }

    #[cfg(feature = "kv_coord")]
    fn kv_holder(&self) -> Option<Arc<dyn cascadia_engine::KvSnapshotHolder>> {
        self.inner.kv_holder()
    }

    #[cfg(feature = "kv_coord")]
    fn kv_handoff(&self) -> Option<Arc<dyn cascadia_engine::KvWarmHandoff>> {
        self.inner.kv_handoff()
    }

    fn failure(&self) -> EngineFailure {
        self.inner.failure()
    }

    fn progressed_without_chunks(&self) -> bool {
        self.inner.progressed_without_chunks()
    }

    fn reattach_streams(&mut self, links: StreamLinks) -> EngineResult<()> {
        let result = self.inner.reattach_streams(links);
        if result.is_ok() {
            self.counts.reattaches.fetch_add(1, Ordering::SeqCst);
        }
        result
    }

    fn close(&mut self) {
        self.inner.close();
    }
}

/// A runner over `builder`, wrapped so its builds and re-attaches are counted.
pub fn counted(builder: Box<dyn Builder>) -> (Arc<Runner>, Arc<Counts>) {
    let counts = Arc::new(Counts::default());
    let builder = CountingBuilder {
        inner: builder,
        counts: counts.clone(),
    };
    (Arc::new(Runner::new(Box::new(builder))), counts)
}

// ---------------------------------------------------------------------------
// Links and teardown.
// ---------------------------------------------------------------------------

/// One hop of the embedder's "network": the upper stage's stream (its
/// downstream link), the lower stage's stream (its upstream link), and the
/// pump carrying bytes between them. Aborting the pump drops the embedder's
/// ends, so both stages see the link die.
pub fn hop() -> (ByteStream, ByteStream, JoinHandle<()>) {
    let (upper_end, mut upper_side) = tokio::io::duplex(1 << 20);
    let (lower_end, mut lower_side) = tokio::io::duplex(1 << 20);
    let pump = tokio::spawn(async move {
        let _ = tokio::io::copy_bidirectional(&mut upper_side, &mut lower_side).await;
    });
    (Box::new(upper_end), Box::new(lower_end), pump)
}

pub async fn kill(pump: JoinHandle<()>) {
    pump.abort();
    let _ = pump.await;
}

/// Tears the chain down when the test panics (a failed assertion, a request
/// timeout), so the test process still ends and later tests run. Relay loops
/// run on `spawn_blocking` threads and park on a dead link, and the test
/// runtime waits for its blocking threads when it drops: without this a
/// failed test kept the binary alive. On a panic it aborts every live pump
/// (dropping the embedder's ends releases a step blocked on a link read),
/// then closes every runner, last stage first (which wakes and ends a parked
/// relay), bounded by `TEARDOWN_TIMEOUT`; past that bound the process exits.
/// It does nothing when the test passes.
pub struct TeardownOnPanic {
    /// Head first, last stage last.
    runners: Vec<Arc<Runner>>,
    /// One slot per hop, holding the pump currently carrying it.
    pumps: Vec<Option<tokio::task::AbortHandle>>,
}

impl TeardownOnPanic {
    /// `runners` head first; `hops` is how many links the chain has.
    pub fn new(runners: &[&Arc<Runner>], hops: usize) -> Self {
        Self {
            runners: runners.iter().map(|r| Arc::clone(r)).collect(),
            pumps: vec![None; hops],
        }
    }

    /// Hop `index` is now carried by `pump` (aborting a finished pump is a
    /// no-op).
    pub fn watch(&mut self, index: usize, pump: &JoinHandle<()>) {
        self.pumps[index] = Some(pump.abort_handle());
    }
}

impl Drop for TeardownOnPanic {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        for pump in self.pumps.iter_mut().filter_map(Option::take) {
            pump.abort();
        }
        let runners = self.runners.clone();
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for runner in runners.iter().rev() {
                runner.close();
            }
            let _ = done.send(());
        });
        if finished.recv_timeout(TEARDOWN_TIMEOUT).is_err() {
            eprintln!(
                "FAIL: teardown after the test failure did not finish within \
                 {TEARDOWN_TIMEOUT:?}; exiting so the test binary does not hang"
            );
            std::process::exit(101);
        }
    }
}

// ---------------------------------------------------------------------------
// Stages and requests.
// ---------------------------------------------------------------------------

/// The runner reads only the model id and device (metric labels) and the
/// stage flags; these engines take their real layer split from the export.
pub fn shard(model_id: &str, first: bool, last: bool) -> ShardSpec {
    ShardSpec {
        is_first_stage: first,
        is_last_stage: last,
        ..ShardSpec::single_stage(model_id, DEVICE)
    }
}

/// Start one stage, bounded by `timeout`. The start runs in its own task: a
/// warmup that blocks inside it (a synchronous round trip on the link) would
/// otherwise block this thread, and the timeout with it.
pub async fn start_stage(
    engine: &str,
    what: &str,
    runner: &Arc<Runner>,
    links: StreamLinks,
    shard: ShardSpec,
    timeout: Duration,
) {
    let runner = runner.clone();
    let start = tokio::spawn(async move { runner.start_with_streams(links, shard).await });
    match tokio::time::timeout(timeout, start).await {
        Ok(Ok(Ok(()))) => {}
        Ok(Ok(Err(e))) => panic!("{engine}: start {what}: {e}"),
        Ok(Err(join)) => panic!("{engine}: start {what}: the start task failed: {join}"),
        Err(_) => panic!(
            "{engine}: start {what} did not finish within {timeout:?}: its load, build or \
             warmup is blocked (a head whose warmup crosses the link needs the next stage's \
             relay loop running)"
        ),
    }
}

/// Run `runner.run_relay_loop()` on a blocking thread.
pub fn spawn_relay(runner: &Arc<Runner>) -> JoinHandle<cascadia_runner::RelayExit> {
    let runner = runner.clone();
    tokio::task::spawn_blocking(move || runner.run_relay_loop())
}

#[derive(Debug, PartialEq, Eq)]
pub struct Reply {
    /// The generated ids, collected per [`Ids`] ([`run`] uses
    /// [`Ids::PerChunk`]).
    pub ids: Vec<i64>,
    pub text: String,
}

/// Run one task to completion. `Err` carries the error chunk (or the submit
/// error, or "ended without a final chunk"); a timeout panics.
pub async fn run(
    head: &Arc<Runner>,
    task: GenerationTask,
    timeout: Duration,
) -> Result<Reply, String> {
    run_counting(head, task, timeout, Ids::PerChunk)
        .await
        .map(|(reply, _)| reply)
}

/// How [`Reply::ids`] is collected from a stream's chunks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ids {
    /// Each chunk's `token_id`: the generated sequence for engines that emit
    /// one token per chunk (ov-runtime, gemma4; their final chunk carries the
    /// last token). Wrong for multi-token chunks, whose `token_id` is only
    /// their last token.
    PerChunk,
    /// The generated sequence for dist_spec, whose chunks carry several
    /// tokens: a chunk's `token_ids` when it has them, else its `token_id` when
    /// it reports one new token (`n_tokens == Some(1)`, the first-token chunk),
    /// else nothing (a final chunk that adds no token repeats the previous one
    /// in `token_id`).
    Generated,
}

/// The ids `chunk` contributes to [`Reply::ids`] under `ids`.
pub fn chunk_ids(chunk: &Chunk, ids: Ids) -> Vec<i64> {
    match ids {
        Ids::PerChunk => vec![chunk.token_id],
        Ids::Generated if !chunk.token_ids.is_empty() => chunk.token_ids.clone(),
        Ids::Generated if chunk.n_tokens == Some(1) => vec![chunk.token_id],
        Ids::Generated => Vec::new(),
    }
}

/// [`run`] with `ids` choosing how the reply's ids are collected, plus the
/// sum of the chunks' `n_tokens` (a chunk without one counts 0). That is the
/// generated token count for an engine that sets `n_tokens` on every chunk
/// that adds tokens (dist_spec); for others it is a lower bound.
pub async fn run_counting(
    head: &Arc<Runner>,
    task: GenerationTask,
    timeout: Duration,
    ids: Ids,
) -> Result<(Reply, u32), String> {
    let id = task.task_id.clone();
    let go = async {
        let mut stream = head.generate_async(task).await.map_err(|e| e.to_string())?;
        let mut reply = Reply {
            ids: Vec::new(),
            text: String::new(),
        };
        let mut tokens = 0u32;
        while let Some(chunk) = stream.next().await {
            if let Some(err) = chunk.error {
                return Err(err);
            }
            reply.ids.extend(chunk_ids(&chunk, ids));
            reply.text.push_str(&chunk.text);
            tokens += chunk.n_tokens.unwrap_or(0);
            if chunk.is_final {
                return Ok((reply, tokens));
            }
        }
        Err("stream ended without a final chunk".to_string())
    };
    tokio::time::timeout(timeout, go)
        .await
        .unwrap_or_else(|_| panic!("request {id} did not finish within {timeout:?}"))
}

/// A plain greedy request.
pub async fn generate(
    head: &Arc<Runner>,
    id: &str,
    prompt: &str,
    max_tokens: u32,
    timeout: Duration,
) -> Result<Reply, String> {
    run(
        head,
        GenerationTask::new(id, prompt).with_max_tokens(max_tokens),
        timeout,
    )
    .await
}

pub fn assert_not_failed(engine: &str, what: &str, runner: &Runner) {
    assert_eq!(
        runner.engine_failure().reason(),
        None,
        "{engine}: {what} engine marked itself failed"
    );
}
