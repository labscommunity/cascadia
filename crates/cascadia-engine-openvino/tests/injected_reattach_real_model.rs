//! Issue #76 on a real model: a 2-stage ov-runtime chain over injected byte
//! streams survives a dead link and an idle link swap on the SAME live
//! engines, and its greedy output does not change.
//!
//! The runner, transport and engine re-attach logic is covered in CI with
//! stub engines (`cargo run -p cascadia-runner --example injected_duplex`).
//! This test closes the gap for the ov-runtime pipeline engine with real
//! OpenVINO on CPU:
//!
//! 1. Stage 0 (head) and stage 1 (tail) start over one in-process hop
//!    (`Runner::start_with_streams`; the hop is two `tokio::io::duplex` pipes
//!    joined by a pump task, standing in for the embedder's transport). The
//!    tail runs its relay loop on a blocking thread.
//! 2. A greedy request runs through the head; its tokens and text are the
//!    reference.
//! 3. The link dies (the pump is aborted, which drops the embedder's ends). A
//!    request on the dead link must fail instead of hanging, and the tail's
//!    relay loop must still be alive afterwards (in stream mode it parks; over
//!    TCP it would exit with `ConnectionFatal`). Both stages are then
//!    re-attached onto a fresh hop with `Runner::reattach`: the tail replaces
//!    its upstream (relay rule), the head its downstream (stateful rule).
//! 4. The same prompt on a fresh request must return the reference reply
//!    byte for byte.
//! 5. An idle link swap (no failure and no request in between; the embedder
//!    closes the old ends first, as the contract requires) re-attaches again,
//!    and a third request must match the reference too.
//!
//! A builder wrapper the test owns counts `build()` and successful
//! `reattach_streams` calls per stage: each stage is built exactly once (by
//! construction: the runner consumes its one builder) and must be re-attached
//! exactly twice; with neither engine marked failed and the replies matching,
//! no weights were reloaded.
//!
//! Needs real OpenVINO and a 2-stage ov-runtime export (a directory with
//! `pipeline_config.json`, `stage_0/` and `stage_1/`):
//!
//! ```text
//! CASCADIA_TEST_OV_RUNTIME_2STAGE=<dir> \
//!   cargo test -p cascadia-engine-openvino --features openvino \
//!   --test injected_reattach_real_model -- --nocapture
//! ```
//!
//! A second test, `ov_runtime_two_stage_reattach_keeps_structured_output`,
//! runs `json_schema` requests across a stalled-then-dead link and a re-attach
//! (see its doc).
//!
//! Unset `CASCADIA_TEST_OV_RUNTIME_2STAGE` => skip-pass (stub CI stays green).
#![cfg(feature = "openvino")]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use cascadia_engine::{
    Builder, ByteStream, Engine, EngineFailure, EngineResult, LoadStream, StreamLinks,
};
use cascadia_engine_openvino::OvRuntimeBuilder;
use cascadia_runner::{RelayExit, Runner};
use cascadia_types::{Chunk, GenerationTask, PeerLayout, ShardSpec, TaskId};
use futures::StreamExt;
use tokio::task::JoinHandle;

const SHARDS_ENV: &str = "CASCADIA_TEST_OV_RUNTIME_2STAGE";
const DEVICE: &str = "CPU";
/// Several tokens long: a stateful multi-stage head refuses a cold 1-token
/// prompt.
const PROMPT: &str = "The capital of France is Paris. The capital of Italy is";
const MAX_TOKENS: u32 = 16;
/// Upper bound on one request (CPU, small model, short output). A request
/// that hangs is a failure, not a wait.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

/// Calls the test counts, per stage.
#[derive(Default)]
struct Counts {
    builds: AtomicUsize,
    reattaches: AtomicUsize,
}

/// `OvRuntimeBuilder` plus a `build()` counter; the engine it builds is
/// wrapped so successful re-attaches are counted too. Everything else is
/// passed straight through.
struct CountingBuilder {
    inner: OvRuntimeBuilder,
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
        let inner = Box::new(self.inner).build()?;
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

fn stage(shards: &str, rank: u32) -> (Arc<Runner>, Arc<Counts>) {
    let counts = Arc::new(Counts::default());
    let builder = CountingBuilder {
        inner: OvRuntimeBuilder::new(shards, rank, 2, DEVICE),
        counts: counts.clone(),
    };
    (Arc::new(Runner::new(Box::new(builder))), counts)
}

/// The runner reads only the model id and device (metric labels) and the
/// stage flags; ov-runtime derives its real spec from the export.
fn shard(shards: &str, first: bool, last: bool) -> ShardSpec {
    ShardSpec {
        is_first_stage: first,
        is_last_stage: last,
        ..ShardSpec::single_stage(shards, DEVICE)
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Reply {
    ids: Vec<i64>,
    text: String,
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

fn assert_not_failed(what: &str, runner: &Runner) {
    assert_eq!(
        runner.engine_failure().reason(),
        None,
        "{what} engine marked itself failed"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ov_runtime_two_stage_reattach_keeps_greedy_output() {
    let Ok(shards) = std::env::var(SHARDS_ENV) else {
        eprintln!("SKIP: {SHARDS_ENV} not set (point it at a 2-stage ov-runtime export)");
        return;
    };

    let (head, head_counts) = stage(&shards, 0);
    let (tail, tail_counts) = stage(&shards, 1);
    let mut teardown = TeardownOnPanic::new(&head, &tail);

    // 1. Start both stages over the first hop, then run the tail's relay.
    let (head_end, tail_end, pump) = hop();
    teardown.watch(&pump);
    tail.start_with_streams(
        StreamLinks::pipeline(Some(tail_end), None),
        shard(&shards, false, true),
    )
    .await
    .expect("start tail (stage 1)");
    head.start_with_streams(
        StreamLinks::pipeline(None, Some(head_end)),
        shard(&shards, true, false),
    )
    .await
    .expect("start head (stage 0)");
    let relay = {
        let tail = tail.clone();
        tokio::task::spawn_blocking(move || tail.run_relay_loop())
    };
    eprintln!("started: stage 0 and stage 1 over injected duplex streams");

    // 2. Reference reply on the first link.
    let reference = generate(&head, "reattach-real-1")
        .await
        .expect("request 1 (first link)");
    assert!(!reference.ids.is_empty(), "request 1 produced no tokens");
    eprintln!(
        "request 1: {} tokens: {:?}",
        reference.ids.len(),
        reference.text
    );

    // 3. The link dies. A request on it must fail (not hang), and the tail's
    //    relay must park rather than exit.
    kill(pump).await;
    let dead = generate(&head, "reattach-real-dead").await;
    assert!(
        dead.is_err(),
        "a request on the dead link must fail, got {dead:?}"
    );
    let dead_err = dead.as_ref().unwrap_err();
    assert!(
        !dead_err.contains("engine failed"),
        "the dead link failed the engine instead of the task: {dead_err}"
    );
    eprintln!(
        "request on the dead link failed as expected: {}",
        dead.unwrap_err()
    );
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(
        !relay.is_finished(),
        "the tail's relay loop exited on a dead injected link; stream mode must park it"
    );
    assert_not_failed("head", &head);
    assert_not_failed("tail", &tail);

    let (head_end, tail_end, pump) = hop();
    teardown.watch(&pump);
    tail.reattach(StreamLinks::pipeline(Some(tail_end), None))
        .await
        .expect("re-attach tail after the link died");
    head.reattach(StreamLinks::pipeline(None, Some(head_end)))
        .await
        .expect("re-attach head after the link died");
    eprintln!("re-attach 1 (after link death): ok");

    // 4. Same live engines, fresh link, same greedy reply.
    let second = generate(&head, "reattach-real-2")
        .await
        .expect("request 2 (after re-attach on a dead link)");
    assert_eq!(
        second, reference,
        "request 2 after re-attach differs from request 1"
    );
    eprintln!("request 2 matches request 1 byte for byte");

    // 5. Idle link swap: nothing failed and nothing is in flight. The
    //    embedder still closes its old ends first (the idle tail's step is
    //    blocked on its upstream read, holding the engine lock).
    kill(pump).await;
    let (head_end, tail_end, pump) = hop();
    teardown.watch(&pump);
    tail.reattach(StreamLinks::pipeline(Some(tail_end), None))
        .await
        .expect("idle re-attach tail");
    head.reattach(StreamLinks::pipeline(None, Some(head_end)))
        .await
        .expect("idle re-attach head");
    eprintln!("re-attach 2 (idle swap): ok");

    let third = generate(&head, "reattach-real-3")
        .await
        .expect("request 3 (after the idle re-attach)");
    assert_eq!(
        third, reference,
        "request 3 after the idle re-attach differs from request 1"
    );
    eprintln!("request 3 matches request 1 byte for byte");

    // Same engines throughout: each stage built once (by construction: the runner consumes its
    // one builder, so this only guards the wrapper) and re-attached twice; neither engine is
    // marked failed.
    for (name, counts) in [("head", &head_counts), ("tail", &tail_counts)] {
        assert_eq!(
            counts.builds.load(Ordering::SeqCst),
            1,
            "{name} was rebuilt"
        );
        assert_eq!(
            counts.reattaches.load(Ordering::SeqCst),
            2,
            "{name} re-attach count"
        );
    }
    assert_not_failed("head", &head);
    assert_not_failed("tail", &tail);
    eprintln!("no rebuild: each stage built once and re-attached twice");

    // Shut down: close our ends first, then close both runners (mandatory in
    // stream mode; it wakes a parked relay).
    kill(pump).await;
    tail.close();
    head.close();
    let exit = tokio::time::timeout(Duration::from_secs(60), relay)
        .await
        .expect("relay loop did not exit after close")
        .expect("relay thread");
    assert_eq!(exit, RelayExit::SlotEmpty);
    eprintln!("PASS: ov-runtime 2-stage injected re-attach (dead link + idle) kept greedy output");
}

// ---- structured output across a re-attach ----

/// Three enum fields: every value is a closed set, so the output always ends
/// within `JSON_MAX_TOKENS` and is long enough to stall mid-answer.
const JSON_SCHEMA: &str = r#"{"type":"object","properties":{"city":{"type":"string","enum":["Paris","Rome","Berlin"]},"country":{"type":"string","enum":["France","Italy","Germany"]},"continent":{"type":"string","enum":["Europe","Asia"]}},"required":["city","country","continent"],"additionalProperties":false}"#;
const JSON_PROMPT: &str = "Answer in JSON with the city, country and continent. \
    The capital of France is";
const JSON_MAX_TOKENS: u32 = 64;
/// Upper bound on one re-attach: it waits only for the engine lock, which
/// the dead link's failed step releases at once.
const REATTACH_TIMEOUT: Duration = Duration::from_secs(60);

/// A hop whose pump can be paused: while paused it reads nothing more from
/// either side and holds what it already read, so the link is open but
/// silent (a stalled stage, not a dead one). Aborting it drops the
/// embedder's ends, as with [`hop`].
fn gated_hop() -> (
    ByteStream,
    ByteStream,
    JoinHandle<()>,
    tokio::sync::watch::Sender<bool>,
) {
    let (head_end, head_side) = tokio::io::duplex(1 << 20);
    let (tail_end, tail_side) = tokio::io::duplex(1 << 20);
    let (open_tx, open) = tokio::sync::watch::channel(true);
    let pump = tokio::spawn(async move {
        let (head_r, head_w) = tokio::io::split(head_side);
        let (tail_r, tail_w) = tokio::io::split(tail_side);
        tokio::join!(
            gated_copy(head_r, tail_w, open.clone()),
            gated_copy(tail_r, head_w, open)
        );
    });
    (Box::new(head_end), Box::new(tail_end), pump, open_tx)
}

async fn gated_copy<R, W>(mut r: R, mut w: W, mut open: tokio::sync::watch::Receiver<bool>)
where
    R: tokio::io::AsyncRead + Unpin,
    W: tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut buf = vec![0u8; 64 << 10];
    loop {
        while !*open.borrow_and_update() {
            if open.changed().await.is_err() {
                return;
            }
        }
        let n = match r.read(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(n) => n,
        };
        while !*open.borrow_and_update() {
            if open.changed().await.is_err() {
                return;
            }
        }
        if w.write_all(&buf[..n]).await.is_err() {
            return;
        }
    }
}

fn json_task(id: &str) -> GenerationTask {
    GenerationTask::new(id, JSON_PROMPT)
        .with_max_tokens(JSON_MAX_TOKENS)
        .with_grammar(cascadia_types::GrammarSpec {
            kind: cascadia_types::GrammarKind::JsonSchema,
            body: JSON_SCHEMA.to_string(),
        })
}

/// Run one structured-output request to completion; `on_first_token` runs
/// once, when its first token arrives. A timeout panics.
async fn generate_json(
    head: &Arc<Runner>,
    id: &str,
    on_first_token: impl FnOnce(),
) -> Result<String, String> {
    let run = async {
        let mut stream = head
            .generate_async(json_task(id))
            .await
            .map_err(|e| e.to_string())?;
        let mut text = String::new();
        let mut first = Some(on_first_token);
        while let Some(chunk) = stream.next().await {
            if let Some(err) = chunk.error {
                return Err(err);
            }
            text.push_str(&chunk.text);
            if let Some(f) = first.take() {
                f();
            }
            if chunk.is_final {
                return Ok(text);
            }
        }
        Err("stream ended without a final chunk".to_string())
    };
    tokio::time::timeout(REQUEST_TIMEOUT, run)
        .await
        .unwrap_or_else(|_| panic!("request {id} did not finish within {REQUEST_TIMEOUT:?}"))
}

/// The reply is one JSON object that satisfies `JSON_SCHEMA`.
fn assert_matches_schema(what: &str, text: &str) {
    let v: serde_json::Value = serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("{what}: not JSON ({e}): {text:?}"));
    let obj = v
        .as_object()
        .unwrap_or_else(|| panic!("{what}: not an object: {text:?}"));
    let allowed: [(&str, &[&str]); 3] = [
        ("city", &["Paris", "Rome", "Berlin"]),
        ("country", &["France", "Italy", "Germany"]),
        ("continent", &["Europe", "Asia"]),
    ];
    assert_eq!(obj.len(), allowed.len(), "{what}: wrong fields: {text:?}");
    for (key, values) in allowed {
        let got = obj.get(key).and_then(|v| v.as_str());
        assert!(
            got.is_some_and(|g| values.contains(&g)),
            "{what}: {key} = {got:?} is not one of {values:?}: {text:?}"
        );
    }
}

/// Structured output survives a re-attach on the same live engines.
///
/// 1. A `json_schema` request on the first link: the head probes the tail's
///    mask support (no evidence yet), the tail acknowledges, the masked steps
///    are acknowledged, and the reply satisfies the schema.
/// 2. The link stalls mid-answer of a second `json_schema` request (the pump
///    is paused, the link stays open): the masked step times out on a link
///    that acknowledged masks, so the head fails the request without latching
///    and owes the stalled step's reply.
/// 3. The link dies (the pump is aborted) and both stages are re-attached onto
///    a fresh hop. The owed reply belonged to the old stream and never comes
///    on the fresh one, and the fresh peer has proved nothing yet.
/// 4. A third `json_schema` request must succeed with a reply that satisfies
///    the schema: not refused because of the old link's state ("still
///    answering" for a reply the old stream owed), and not hung.
///
/// No accessor exposes the head's mask-link state, so end-to-end success is
/// the proof; the unit tests `reattach_forgets_the_mask_state_of_a_replaced_link`
/// show the evidence is reset (so the fresh link is probed again).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ov_runtime_two_stage_reattach_keeps_structured_output() {
    let Ok(shards) = std::env::var(SHARDS_ENV) else {
        eprintln!("SKIP: {SHARDS_ENV} not set (point it at a 2-stage ov-runtime export)");
        return;
    };

    let (head, _) = stage(&shards, 0);
    let (tail, _) = stage(&shards, 1);
    let mut teardown = TeardownOnPanic::new(&head, &tail);

    let (head_end, tail_end, pump, open) = gated_hop();
    teardown.watch(&pump);
    tail.start_with_streams(
        StreamLinks::pipeline(Some(tail_end), None),
        shard(&shards, false, true),
    )
    .await
    .expect("start tail (stage 1)");
    head.start_with_streams(
        StreamLinks::pipeline(None, Some(head_end)),
        shard(&shards, true, false),
    )
    .await
    .expect("start head (stage 0)");
    let relay = {
        let tail = tail.clone();
        tokio::task::spawn_blocking(move || tail.run_relay_loop())
    };

    // 1. Probe + acknowledged masked steps on the first link.
    let first = generate_json(&head, "reattach-json-1", || {})
        .await
        .expect("json request 1 (first link)");
    assert_matches_schema("json request 1", &first);
    eprintln!("json request 1: {first:?}");

    // 2. Stall the link mid-answer: the masked step times out.
    let stalled = generate_json(&head, "reattach-json-stall", || {
        let _ = open.send(false);
    })
    .await;
    let stall_err = stalled.expect_err(
        "the stall missed: the json request finished before the paused link held a step",
    );
    eprintln!("json request on the stalled link failed as expected: {stall_err}");
    assert_not_failed("head", &head);
    assert_not_failed("tail", &tail);

    // 3. The link dies; re-attach both stages onto a fresh hop.
    kill(pump).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert!(
        !relay.is_finished(),
        "the tail's relay loop exited on a dead injected link; stream mode must park it"
    );
    let (head_end, tail_end, pump) = hop();
    teardown.watch(&pump);
    // Bounded: a re-attach stuck on the engine lock fails the test.
    tokio::time::timeout(
        REATTACH_TIMEOUT,
        tail.reattach(StreamLinks::pipeline(Some(tail_end), None)),
    )
    .await
    .expect("re-attach tail did not finish in time")
    .expect("re-attach tail");
    tokio::time::timeout(
        REATTACH_TIMEOUT,
        head.reattach(StreamLinks::pipeline(None, Some(head_end))),
    )
    .await
    .expect("re-attach head did not finish in time")
    .expect("re-attach head");
    eprintln!("re-attach (after the stalled, then dead, link): ok");

    // 4. Structured output works on the fresh link.
    let after = generate_json(&head, "reattach-json-2", || {})
        .await
        .expect("json request 2 (after the re-attach)");
    assert_matches_schema("json request 2", &after);
    eprintln!("json request 2: {after:?}");
    assert_not_failed("head", &head);
    assert_not_failed("tail", &tail);

    kill(pump).await;
    tail.close();
    head.close();
    let exit = tokio::time::timeout(Duration::from_secs(60), relay)
        .await
        .expect("relay loop did not exit after close")
        .expect("relay thread");
    assert_eq!(exit, RelayExit::SlotEmpty);
    eprintln!("PASS: ov-runtime 2-stage structured output survives a re-attach");
}
