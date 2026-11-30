//! Issue #76 on a real OpenVINO model for the sparse-moe engine's OV-IR
//! backend (`OvMoeEngine`, MiniMax-M2 shells): a 2-stage chain over injected
//! byte streams survives a dead link and an idle link swap on the SAME live
//! engines, and its greedy output does not change. CI covers this engine's
//! re-attach only with weightless runners; this runs the real OV graphs.
//!
//! The proof mirrors `cascadia-engine-openvino`'s
//! `tests/injected_reattach_real_model.rs`:
//!
//! 1. Stage 0 (head) and stage 1 (tail) start over one in-process hop
//!    (`Runner::start_with_streams`; two `tokio::io::duplex` pipes joined by
//!    a pump task, standing in for the embedder's transport), built with
//!    `SparseMoEBuilder` the way `cascadia worker --engine sparse-moe --rank N
//!    --total 2` builds it (even layer split, KV-prefix cache off). The tail
//!    runs its relay loop on a blocking thread.
//! 2. A greedy request through the head is the reference.
//! 3. The link dies (the pump is aborted, dropping the embedder's ends). A
//!    request on the dead link must fail instead of hanging, the tail's relay
//!    loop must still be alive (parked, not exited), and neither engine may
//!    record a failure. Both stages re-attach onto a fresh hop: the tail
//!    replaces its upstream (relay rule), the head its downstream (its only
//!    link, and the one the dead hop closed).
//! 4. The same prompt must return the reference reply byte for byte.
//! 5. An idle link swap (old ends closed first, as the contract requires)
//!    re-attaches again; a third request must match too.
//!
//! A builder wrapper counts `build()` and successful `reattach_streams`
//! calls: one build per stage (by construction: the runner consumes its one
//! builder) and two re-attaches; with neither engine marked failed and the
//! replies matching, nothing reloaded.
//!
//! Model: an OV-IR MoE holder tree with `manifest.json` (`shell_backend` =
//! `ov_ir`), e.g. `tools/export_minimax_m2.py --tiny --out <dir>` (random
//! weights, deterministic greedy on CPU). The tiny export ships no tokenizer,
//! and rank 0 only takes text prompts, so when `tokenizer.json` is missing
//! the test copies the tree to a temp dir and adds a word-level tokenizer
//! (`a0` .. `a{vocab-1}`, one id per word); the graphs and weights are
//! untouched. A tree that has its own `tokenizer.json` is used in place.
//!
//! Windows `cmd`:
//!
//! ```text
//! set CASCADIA_TEST_SPARSE_MOE=<OV-IR sparse-moe tree with manifest.json>
//! cargo test -p cascadia-engine-sparse-moe --features openvino ^
//!   --test injected_reattach_real_model -- --nocapture
//! ```
//!
//! Unset `CASCADIA_TEST_SPARSE_MOE` => skip-pass with a `SKIP:` line.
#![cfg(feature = "openvino")]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use cascadia_engine::{
    Builder, ByteStream, Engine, EngineFailure, EngineResult, LoadStream, StreamLinks,
};
use cascadia_engine_sparse_moe::{Manifest, SparseMoEBuilder, SparseMoEBuilderConfig};
use cascadia_runner::{RelayExit, Runner};
use cascadia_types::{Chunk, GenerationTask, PeerLayout, ShardSpec, TaskId};
use futures::StreamExt;
use tokio::task::JoinHandle;

const MODEL_ENV: &str = "CASCADIA_TEST_SPARSE_MOE";
const DEVICE: &str = "CPU";
const MAX_TOKENS: u32 = 16;
/// Upper bound on one request (CPU, short output). A request that hangs is a
/// failure, not a wait.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Default)]
struct Counts {
    builds: AtomicUsize,
    reattaches: AtomicUsize,
}

/// `SparseMoEBuilder` plus a `build()` counter; the engine it builds is
/// wrapped so successful re-attaches are counted too. Everything else passes
/// straight through.
struct CountingBuilder {
    inner: SparseMoEBuilder,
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

fn stage(dir: &Path, rank: u32) -> (Arc<Runner>, Arc<Counts>) {
    let counts = Arc::new(Counts::default());
    let builder = CountingBuilder {
        inner: SparseMoEBuilder::new(SparseMoEBuilderConfig::new(dir, DEVICE).with_rank(rank, 2)),
        counts: counts.clone(),
    };
    (Arc::new(Runner::new(Box::new(builder))), counts)
}

/// `layer_start == layer_end == 0`: the OV-IR loader splits the layers evenly
/// by rank, as `cascadia worker` does without `--layer-start/--layer-end`.
fn shard(dir: &Path, first: bool, last: bool) -> ShardSpec {
    ShardSpec {
        is_first_stage: first,
        is_last_stage: last,
        ..ShardSpec::single_stage(dir.to_string_lossy(), DEVICE)
    }
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("create temp model dir");
    for entry in std::fs::read_dir(from).expect("read model dir") {
        let entry = entry.expect("model dir entry");
        let dest = to.join(entry.file_name());
        if entry.file_type().expect("entry type").is_dir() {
            copy_tree(&entry.path(), &dest);
        } else {
            std::fs::copy(entry.path(), &dest).expect("copy model file");
        }
    }
}

/// A `tokenizers` word-level tokenizer over the model's whole vocabulary:
/// word `a{i}` is id `i`, split on whitespace, decoded with spaces (the
/// format of the repo's inkling fixture tokenizer).
fn word_level_tokenizer(vocab: u32) -> String {
    let words: serde_json::Map<String, serde_json::Value> = (0..vocab)
        .map(|i| (format!("a{i}"), serde_json::Value::from(i)))
        .collect();
    serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": { "type": "Whitespace" },
        "post_processor": null,
        "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": false },
        "model": { "type": "WordLevel", "vocab": words, "unk_token": "a0" }
    })
    .to_string()
}

#[derive(Debug, PartialEq, Eq)]
struct Reply {
    ids: Vec<i64>,
    text: String,
}

/// Run one request to completion. `Err` carries the error chunk (or the
/// submit error, or "ended without a final chunk"); a timeout panics.
async fn generate(head: &Arc<Runner>, id: &str, prompt: &str) -> Result<Reply, String> {
    let task = GenerationTask::new(id, prompt).with_max_tokens(MAX_TOKENS);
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
async fn sparse_moe_ov_ir_two_stage_reattach_keeps_greedy_output() {
    let Ok(src) = std::env::var(MODEL_ENV) else {
        eprintln!("SKIP: {MODEL_ENV} not set (point it at an OV-IR sparse-moe tree)");
        return;
    };
    let src = PathBuf::from(src);
    let manifest = Manifest::load(&src).expect("manifest.json");
    assert!(
        manifest.is_ov_shell(),
        "{MODEL_ENV} must be an OV-IR tree (manifest shell_backend = \"ov_ir\"), got {:?}",
        manifest.shell_backend
    );
    let layers = manifest.ov_layer_ids().len();
    assert!(
        layers >= 2,
        "a 2-stage split needs at least 2 exported layers, the tree has {layers}"
    );

    // Rank 0 needs a tokenizer; give the tiny export one (see the module doc).
    let mut _scratch: Option<tempfile::TempDir> = None;
    let (dir, prompt) = if src.join("tokenizer.json").exists() {
        (
            src.clone(),
            "The capital of France is Paris. The capital of Italy is".to_string(),
        )
    } else {
        let tmp = tempfile::tempdir().expect("temp dir");
        let dir = tmp.path().join("model");
        copy_tree(&src, &dir);
        std::fs::write(
            dir.join("tokenizer.json"),
            word_level_tokenizer(manifest.vocab_size),
        )
        .expect("write tokenizer.json");
        _scratch = Some(tmp);
        eprintln!(
            "no tokenizer.json in {}: using a copy with a word-level tokenizer over {} ids",
            src.display(),
            manifest.vocab_size
        );
        let prompt = [5u32, 33, 81, 53, 92, 85, 83, 43]
            .iter()
            .map(|i| format!("a{}", i % manifest.vocab_size))
            .collect::<Vec<_>>()
            .join(" ");
        (dir, prompt)
    };

    let (head, head_counts) = stage(&dir, 0);
    let (tail, tail_counts) = stage(&dir, 1);
    let mut teardown = TeardownOnPanic::new(&head, &tail);

    // 1. Start both stages over the first hop, then run the tail's relay.
    let (head_end, tail_end, pump) = hop();
    teardown.watch(&pump);
    tail.start_with_streams(
        StreamLinks::pipeline(Some(tail_end), None),
        shard(&dir, false, true),
    )
    .await
    .expect("start tail (stage 1)");
    head.start_with_streams(
        StreamLinks::pipeline(None, Some(head_end)),
        shard(&dir, true, false),
    )
    .await
    .expect("start head (stage 0)");
    let relay = {
        let tail = tail.clone();
        tokio::task::spawn_blocking(move || tail.run_relay_loop())
    };
    eprintln!("started: stage 0 and stage 1 over injected duplex streams");

    // 2. Reference reply on the first link.
    let reference = generate(&head, "sparse-reattach-1", &prompt)
        .await
        .expect("request 1 (first link)");
    assert!(!reference.ids.is_empty(), "request 1 produced no tokens");
    eprintln!(
        "request 1: {} tokens: {:?}",
        reference.ids.len(),
        reference.text
    );

    // 3. The link dies. A request on it must fail (not hang), the tail's
    //    relay must park rather than exit, and nothing records a failure.
    kill(pump).await;
    let dead = generate(&head, "sparse-reattach-dead", &prompt).await;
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
    let second = generate(&head, "sparse-reattach-2", &prompt)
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

    let third = generate(&head, "sparse-reattach-3", &prompt)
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
    eprintln!(
        "PASS: sparse-moe OV-IR 2-stage injected re-attach (dead link + idle) kept greedy output"
    );
}
