//! Issue #76 on real models, for the OpenVINO engines other than ov-runtime
//! (that one has its own recorded test, `injected_reattach_real_model.rs`):
//! gemma4, qwen36-moe and dist_spec. Each engine gets its own test and its
//! own env var naming its export, so any subset can run; an unset var
//! skip-passes with a `SKIP:` line (stub CI stays green).
//!
//! Every test runs the same proof (`prove_two_stage_reattach`) on a 2-stage
//! chain built with the engine's real builders, configured the way
//! `cascadia worker` builds them (cascadia-cli `build_builder`):
//!
//! 1. Stage 0 (head) and stage 1 (tail) start over one in-process hop
//!    (`Runner::start_with_streams`; two `tokio::io::duplex` pipes joined by
//!    a pump task, standing in for the embedder's transport). The tail
//!    starts first and its relay loop runs on a blocking thread BEFORE the
//!    head starts: the runner warms the engine up inside `start_with_streams`,
//!    and the dist_spec driver's warmup is a real spec-decode round over the
//!    link, so the tail must already be serving (as a separate `cascadia
//!    worker` process is). Each start is bounded by `START_TIMEOUT`.
//! 2. A greedy request through the head is the reference.
//! 3. The link dies (the pump is aborted, dropping the embedder's ends). A
//!    request on the dead link must fail instead of hanging, the tail's relay
//!    loop must still be alive (parked, not exited), and neither engine may
//!    record a failure. Both stages then re-attach onto a fresh hop: the tail
//!    replaces its upstream (relay rule; for a dist_spec worker that is every
//!    link it has), the head its downstream (its only link, and stateful
//!    heads must replace it so the reset reaches the tail).
//! 4. The same prompt must return the reference reply byte for byte.
//! 5. An idle link swap (the embedder closes the old ends first, as the
//!    contract requires) re-attaches again; a third request must match too.
//!
//! A builder wrapper counts `build()` and successful `reattach_streams`
//! calls per stage. One build per stage holds by construction (the runner
//! consumes its one builder); the proof that no weights were reloaded is
//! that both re-attaches succeed on the same live engines, neither engine is
//! marked failed, and the replies match. The chain then closes cleanly (the parked-or-idle relay exits
//! with `SlotEmpty`).
//!
//! The prompt carries no chat-template markers, so qwen36's prefix cache
//! (on by default, as in `cascadia worker`) finds no `<|im_start|>` boundary
//! to snapshot and every request is a cold turn, directly comparable to the
//! first.
//!
//! Needs real OpenVINO; all stages run on CPU. Windows `cmd`:
//!
//! ```text
//! set CASCADIA_TEST_GEMMA4_2STAGE=<2-stage gemma4 export from `cascadia shard`>
//! set CASCADIA_TEST_QWEN36_2STAGE=<2-stage qwen36-moe surgery tree>
//! set CASCADIA_TEST_DISTSPEC_2STAGE=<2-stage dist_spec target export>
//! set CASCADIA_TEST_DISTSPEC_DRAFT=<draft model dir with openvino_model.xml>
//! cargo test -p cascadia-engine-openvino --features openvino ^
//!   --test injected_reattach_real_engines -- --nocapture --test-threads=1
//! ```
//!
//! `--test-threads=1` keeps the models from loading side by side.
#![cfg(feature = "openvino")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use cascadia_engine::{
    Builder, ByteStream, Engine, EngineFailure, EngineResult, LoadStream, StreamLinks,
};
use cascadia_engine_openvino::{
    Gemma4Builder, OvDistSpecBuilder, OvDistSpecWorkerBuilder, Qwen36Builder,
};
use cascadia_runner::{RelayExit, Runner};
use cascadia_types::{Chunk, GenerationTask, PeerLayout, ShardSpec, TaskId};
use futures::StreamExt;
use tokio::task::JoinHandle;

const GEMMA4_ENV: &str = "CASCADIA_TEST_GEMMA4_2STAGE";
const QWEN36_ENV: &str = "CASCADIA_TEST_QWEN36_2STAGE";
const DISTSPEC_ENV: &str = "CASCADIA_TEST_DISTSPEC_2STAGE";
const DISTSPEC_DRAFT_ENV: &str = "CASCADIA_TEST_DISTSPEC_DRAFT";
const DEVICE: &str = "CPU";
/// `cascadia worker --spec-k` default.
const DIST_SPEC_K: u32 = 5;
/// Several tokens long and free of chat-template markers (see the module doc).
const PROMPT: &str = "The capital of France is Paris. The capital of Italy is";
const MAX_TOKENS: u32 = 16;
/// Upper bound on one stage's start (load, build and warmup). Sized for the
/// slowest load (qwen36 35B-A3B compiled on CPU); a start that blocks is a
/// failure with a clear message, not a silent wait.
const START_TIMEOUT: Duration = Duration::from_secs(1200);
/// Upper bound on one request. Sized for the slowest case (qwen36 35B-A3B on
/// CPU); a request that hangs is a failure, not a wait.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);

// ---------------------------------------------------------------------------
// Counting wrappers: `build()` (once per stage by construction: the runner
// consumes its one builder) and successful re-attaches (two per stage).
// ---------------------------------------------------------------------------

#[derive(Default)]
struct Counts {
    builds: AtomicUsize,
    reattaches: AtomicUsize,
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

// ---------------------------------------------------------------------------
// Shared proof.
// ---------------------------------------------------------------------------

/// One hop of the embedder's "network": the head's stream, the tail's
/// stream, and the pump carrying bytes between them. Aborting the pump drops
/// the embedder's ends, so both engines see the link die.
fn hop() -> (ByteStream, ByteStream, JoinHandle<()>) {
    let (head_end, mut head_side) = tokio::io::duplex(1 << 20);
    let (tail_end, mut tail_side) = tokio::io::duplex(1 << 20);
    let pump = tokio::spawn(async move {
        let _ = tokio::io::copy_bidirectional(&mut head_side, &mut tail_side).await;
    });
    (Box::new(head_end), Box::new(tail_end), pump)
}

async fn kill(pump: JoinHandle<()>) {
    pump.abort();
    let _ = pump.await;
}

/// Upper bound on tearing the chain down after a failed assertion.
const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(120);

/// Tears the chain down when the test panics (a failed assertion, a request
/// timeout), so the test process still ends and later tests run. The tail's
/// relay loop runs on a `spawn_blocking` thread and parks on a dead link, and
/// the test runtime waits for its blocking threads when it drops: without
/// this, a failed test kept the binary alive. On a panic it aborts the live
/// pump (dropping the embedder's ends releases a step blocked on a link
/// read), then closes both runners (which wakes and ends a parked relay),
/// bounded by `TEARDOWN_TIMEOUT`; past that bound the process exits. It does
/// nothing when the test passes: the normal shutdown at the end runs as before.
struct TeardownOnPanic {
    head: Arc<Runner>,
    tail: Arc<Runner>,
    pump: Option<tokio::task::AbortHandle>,
}

impl TeardownOnPanic {
    fn new(head: &Arc<Runner>, tail: &Arc<Runner>) -> Self {
        Self {
            head: head.clone(),
            tail: tail.clone(),
            pump: None,
        }
    }

    /// The hop now carrying the link (aborting a finished pump is a no-op).
    fn watch(&mut self, pump: &JoinHandle<()>) {
        self.pump = Some(pump.abort_handle());
    }
}

impl Drop for TeardownOnPanic {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            return;
        }
        if let Some(pump) = self.pump.take() {
            pump.abort();
        }
        let (head, tail) = (self.head.clone(), self.tail.clone());
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            tail.close();
            head.close();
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

fn counted(builder: Box<dyn Builder>) -> (Arc<Runner>, Arc<Counts>) {
    let counts = Arc::new(Counts::default());
    let builder = CountingBuilder {
        inner: builder,
        counts: counts.clone(),
    };
    (Arc::new(Runner::new(Box::new(builder))), counts)
}

/// The runner reads only the model id and device (metric labels) and the
/// stage flags; these engines take their real layer split from the export.
fn shard(model_id: &str, first: bool, last: bool) -> ShardSpec {
    ShardSpec {
        is_first_stage: first,
        is_last_stage: last,
        ..ShardSpec::single_stage(model_id, DEVICE)
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Reply {
    ids: Vec<i64>,
    text: String,
}

/// Start one stage, bounded by `START_TIMEOUT`. The start runs in its own
/// task: a warmup that blocks inside it (a synchronous round trip on the
/// link) would otherwise block this thread, and the timeout with it.
async fn start_stage(
    engine: &str,
    what: &str,
    runner: &Arc<Runner>,
    links: StreamLinks,
    shard: ShardSpec,
) {
    let runner = runner.clone();
    let start = tokio::spawn(async move { runner.start_with_streams(links, shard).await });
    match tokio::time::timeout(START_TIMEOUT, start).await {
        Ok(Ok(Ok(()))) => {}
        Ok(Ok(Err(e))) => panic!("{engine}: start {what}: {e}"),
        Ok(Err(join)) => panic!("{engine}: start {what}: the start task failed: {join}"),
        Err(_) => panic!(
            "{engine}: start {what} did not finish within {START_TIMEOUT:?}: its load, build or \
             warmup is blocked (a head whose warmup crosses the link needs the next stage's \
             relay loop running)"
        ),
    }
}

/// Run one request to completion. `Err` carries the error chunk (or the
/// submit error, or "ended without a final chunk"); a timeout panics.
async fn generate(head: &Arc<Runner>, id: &str) -> Result<Reply, String> {
    let task = GenerationTask::new(id, PROMPT).with_max_tokens(MAX_TOKENS);
    let run = async {
        let mut stream = head.generate_async(task).await.map_err(|e| e.to_string())?;
        let mut reply = Reply {
            ids: Vec::new(),
            text: String::new(),
        };
        while let Some(chunk) = stream.next().await {
            if let Some(err) = chunk.error {
                return Err(err);
            }
            reply.ids.push(chunk.token_id);
            reply.text.push_str(&chunk.text);
            if chunk.is_final {
                return Ok(reply);
            }
        }
        Err("stream ended without a final chunk".to_string())
    };
    tokio::time::timeout(REQUEST_TIMEOUT, run)
        .await
        .unwrap_or_else(|_| panic!("request {id} did not finish within {REQUEST_TIMEOUT:?}"))
}

fn assert_not_failed(engine: &str, what: &str, runner: &Runner) {
    assert_eq!(
        runner.engine_failure().reason(),
        None,
        "{engine}: {what} engine marked itself failed"
    );
}

/// Steps 1-5 of the module doc on a 2-stage chain: `head` is rank 0 (no
/// upstream, one downstream), `tail` the last rank (one upstream).
async fn prove_two_stage_reattach(
    engine: &str,
    model_id: &str,
    head: Box<dyn Builder>,
    tail: Box<dyn Builder>,
) {
    let (head, head_counts) = counted(head);
    let (tail, tail_counts) = counted(tail);
    let mut teardown = TeardownOnPanic::new(&head, &tail);

    // 1. Start the tail and run its relay, then start the head: the head's
    //    warmup may already need the tail serving (dist_spec, see the module doc).
    let (head_end, tail_end, pump) = hop();
    teardown.watch(&pump);
    start_stage(
        engine,
        "tail (stage 1)",
        &tail,
        StreamLinks::pipeline(Some(tail_end), None),
        shard(model_id, false, true),
    )
    .await;
    let relay = {
        let tail = tail.clone();
        tokio::task::spawn_blocking(move || tail.run_relay_loop())
    };
    start_stage(
        engine,
        "head (stage 0)",
        &head,
        StreamLinks::pipeline(None, Some(head_end)),
        shard(model_id, true, false),
    )
    .await;
    eprintln!("{engine}: started: stage 0 and stage 1 over injected duplex streams");

    // 2. Reference reply on the first link.
    let reference = generate(&head, &format!("{engine}-reattach-1"))
        .await
        .unwrap_or_else(|e| panic!("{engine}: request 1 (first link): {e}"));
    assert!(
        !reference.ids.is_empty(),
        "{engine}: request 1 produced no tokens"
    );
    eprintln!(
        "{engine}: request 1: {} tokens: {:?}",
        reference.ids.len(),
        reference.text
    );

    // 3. The link dies. A request on it must fail (not hang), the tail's
    //    relay must park rather than exit, and nothing records a failure.
    kill(pump).await;
    let dead = generate(&head, &format!("{engine}-reattach-dead")).await;
    assert!(
        dead.is_err(),
        "{engine}: a request on the dead link must fail, got {dead:?}"
    );
    let dead_err = dead.as_ref().unwrap_err();
    assert!(
        !dead_err.contains("engine failed"),
        "{engine}: the dead link failed the engine instead of the task: {dead_err}"
    );
    eprintln!(
        "{engine}: request on the dead link failed as expected: {}",
        dead.unwrap_err()
    );
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(
        !relay.is_finished(),
        "{engine}: the tail's relay loop exited on a dead injected link; stream mode must park it"
    );
    assert_not_failed(engine, "head", &head);
    assert_not_failed(engine, "tail", &tail);

    let (head_end, tail_end, pump) = hop();
    teardown.watch(&pump);
    tail.reattach(StreamLinks::pipeline(Some(tail_end), None))
        .await
        .unwrap_or_else(|e| panic!("{engine}: re-attach tail after the link died: {e}"));
    head.reattach(StreamLinks::pipeline(None, Some(head_end)))
        .await
        .unwrap_or_else(|e| panic!("{engine}: re-attach head after the link died: {e}"));
    eprintln!("{engine}: re-attach 1 (after link death): ok");

    // 4. Same live engines, fresh link, same greedy reply.
    let second = generate(&head, &format!("{engine}-reattach-2"))
        .await
        .unwrap_or_else(|e| panic!("{engine}: request 2 (after re-attach on a dead link): {e}"));
    assert_eq!(
        second, reference,
        "{engine}: request 2 after re-attach differs from request 1"
    );
    eprintln!("{engine}: request 2 matches request 1 byte for byte");

    // 5. Idle link swap: nothing failed and nothing is in flight. The
    //    embedder still closes its old ends first (an idle relay's step is
    //    blocked on its upstream read, holding the engine lock).
    kill(pump).await;
    let (head_end, tail_end, pump) = hop();
    teardown.watch(&pump);
    tail.reattach(StreamLinks::pipeline(Some(tail_end), None))
        .await
        .unwrap_or_else(|e| panic!("{engine}: idle re-attach tail: {e}"));
    head.reattach(StreamLinks::pipeline(None, Some(head_end)))
        .await
        .unwrap_or_else(|e| panic!("{engine}: idle re-attach head: {e}"));
    eprintln!("{engine}: re-attach 2 (idle swap): ok");

    let third = generate(&head, &format!("{engine}-reattach-3"))
        .await
        .unwrap_or_else(|e| panic!("{engine}: request 3 (after the idle re-attach): {e}"));
    assert_eq!(
        third, reference,
        "{engine}: request 3 after the idle re-attach differs from request 1"
    );
    eprintln!("{engine}: request 3 matches request 1 byte for byte");

    // Same engines throughout: each stage built once (by construction: the runner consumes its
    // one builder, so this only guards the wrapper) and re-attached twice; neither engine is
    // marked failed.
    for (name, counts) in [("head", &head_counts), ("tail", &tail_counts)] {
        assert_eq!(
            counts.builds.load(Ordering::SeqCst),
            1,
            "{engine}: {name} was rebuilt"
        );
        assert_eq!(
            counts.reattaches.load(Ordering::SeqCst),
            2,
            "{engine}: {name} re-attach count"
        );
    }
    assert_not_failed(engine, "head", &head);
    assert_not_failed(engine, "tail", &tail);
    eprintln!("{engine}: no rebuild: each stage built once and re-attached twice");

    // Shut down: close our ends first, then close both runners (mandatory in
    // stream mode; it wakes a parked relay).
    kill(pump).await;
    tail.close();
    head.close();
    let exit = tokio::time::timeout(Duration::from_secs(60), relay)
        .await
        .unwrap_or_else(|_| panic!("{engine}: relay loop did not exit after close"))
        .expect("relay thread");
    assert_eq!(exit, RelayExit::SlotEmpty, "{engine}: relay exit");
    eprintln!("PASS: {engine} 2-stage injected re-attach (dead link + idle) kept greedy output");
}

// ---------------------------------------------------------------------------
// Engines.
// ---------------------------------------------------------------------------

/// gemma4: a 2-stage stateful export from `cascadia shard` (a directory with
/// `pipeline_config.json`, `stage_0/` and `stage_1/`; e.g. google/gemma-4-E2B-it).
/// Built as `cascadia worker --engine gemma4 --rank N --total 2` builds it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gemma4_two_stage_reattach_keeps_greedy_output() {
    let Ok(dir) = std::env::var(GEMMA4_ENV) else {
        eprintln!("SKIP: {GEMMA4_ENV} not set (point it at a 2-stage gemma4 export)");
        return;
    };
    prove_two_stage_reattach(
        "gemma4",
        &dir,
        Box::new(Gemma4Builder::new(&dir, 0, 2, DEVICE)),
        Box::new(Gemma4Builder::new(&dir, 1, 2, DEVICE)),
    )
    .await;
}

/// qwen36-moe: a 2-stage surgery tree from
/// `tools/qwen36_surgery/export_qwen36_moe.py --total 2` (`manifest.json`,
/// `stage0/`, `stage1/`, `tokenizer.json`, `chat_template.jinja`). Built as
/// `cascadia worker --engine qwen35` (alias `qwen36-moe`) `--rank N
/// --total 2` builds it (prefix cache at the builder default).
///
/// RAM: both stages load into this one process on CPU, so the whole 35B-A3B
/// model must be resident at once: the qwen35-family weights take 16-28 GB
/// (see `resolve_prefix_cache_bytes` in cascadia-cli), plus OpenVINO compile
/// scratch on top. Run it on a box with that much RAM free beyond the OS.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn qwen36_two_stage_reattach_keeps_greedy_output() {
    let Ok(dir) = std::env::var(QWEN36_ENV) else {
        eprintln!("SKIP: {QWEN36_ENV} not set (point it at a 2-stage qwen36-moe surgery tree)");
        return;
    };
    prove_two_stage_reattach(
        "qwen36",
        &dir,
        Box::new(Qwen36Builder::new(&dir, DEVICE).with_rank(0, 2)),
        Box::new(Qwen36Builder::new(&dir, DEVICE).with_rank(1, 2)),
    )
    .await;
}

/// dist_spec: rank 0 is the speculative driver (target stage 0 plus the
/// draft model), rank 1 the last target worker. The target is a 2-stage
/// export (`pipeline_config.json`, `stage_0/`, `stage_1/`,
/// `tokenizer/tokenizer.json`); the draft is a model directory with
/// `openvino_model.xml`. Built as `cascadia worker --engine ov-dist-spec
/// --rank N --total 2 [--draft-model <dir>]` builds it, with the default
/// `--spec-k` (5) and the draft on the target's device. Skips unless both
/// env vars are set.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dist_spec_two_stage_reattach_keeps_greedy_output() {
    let (Ok(dir), Ok(draft)) = (
        std::env::var(DISTSPEC_ENV),
        std::env::var(DISTSPEC_DRAFT_ENV),
    ) else {
        eprintln!(
            "SKIP: {DISTSPEC_ENV} and {DISTSPEC_DRAFT_ENV} must both be set \
             (a 2-stage dist_spec target export and its draft model dir)"
        );
        return;
    };
    prove_two_stage_reattach(
        "dist_spec",
        &dir,
        Box::new(OvDistSpecBuilder::new(&dir, draft, DEVICE, DIST_SPEC_K)),
        Box::new(OvDistSpecWorkerBuilder::new(&dir, 1, 2, DEVICE)),
    )
    .await;
}
