//! Issue #76 for the Inkling expert-parallel links, on real (tiny) weights:
//! a driver with two expert workers, every link an injected byte stream,
//! survives a dead worker link and an idle swap of every link on the SAME
//! live engines, and its greedy output does not change.
//!
//! The driver (`ep_workers`, `--total 1`) runs every layer's attention and
//! router and sends each MoE layer's expert work to the worker that homes
//! the expert; a worker (`ep_worker`) holds only its expert shard and serves
//! dispatch frames on its one link (`ep_driver`). Both are built with
//! `SparseMoEBuilder` the way `cascadia worker --engine sparse-moe
//! --ep-workers ...` / `--ep-worker-index i --ep-worker-count 2` build them,
//! and wired with `Runner::start_with_streams`
//! (`StreamLinks::ep_workers` / `StreamLinks::ep_driver`).
//!
//! 1. Both workers start, each with its relay loop on a blocking thread, then
//!    the driver. Each worker link is one in-process hop (two
//!    `tokio::io::duplex` pipes joined by a pump task).
//! 2. A greedy request through the driver is the cold reference. The prompt
//!    is `reference.json`'s `prompt_ids` (written by the tiny export) as
//!    words of the word-level tokenizer. The test prints how the reply
//!    compares with that file's HF `greedy_ids` but does not assert it. The
//!    served path applies `repetition_penalty` 1.05 (over a 64-token window)
//!    even at temperature 0 (`sampling_from_task` in `src/engine.rs`), while
//!    the HF reference is the plain argmax. On the tiny fixture the two
//!    agree for the first six tokens and part at index 6 (79 vs 106).
//!    This test is about re-attach, so its oracle is the engine's own cold
//!    reply.
//! 3. Worker 0's link dies (its pump is aborted, dropping the embedder's
//!    ends). A request must fail instead of hanging (worker 0 holds shared
//!    expert 0, so every MoE layer dispatches to it), worker 0's relay must
//!    park, not exit, and nothing records a failure. Worker 0 re-attaches
//!    onto a fresh hop, and the driver replaces only that link
//!    (`ep_workers = [Some(new), None]`: worker 1's live link is kept). The
//!    same prompt must return the reference byte for byte.
//! 4. Idle swap of every link (old ends closed first): both workers and the
//!    driver (`[Some, Some]`) re-attach; the reference must hold again.
//!
//! A builder wrapper counts `build()` and successful `reattach_streams`
//! calls: every engine built once (by construction); driver re-attached
//! twice, worker 0 twice, worker 1 once. With no engine marked failed and
//! the replies matching, nothing was rebuilt.
//!
//! Model: the deterministic tiny Inkling export, pure Rust shells and int4
//! experts (no OpenVINO), so this test is not gated on the `openvino`
//! feature. By default it runs on the committed fixture
//! (`crates/cascadia-engine-sparse-moe/tests/fixtures/inkling_export`, the
//! one `inkling_ep.rs` and `inkling_streams_*.rs` use), so plain `cargo test`
//! and CI run it. `CASCADIA_TEST_INKLING_EP` overrides it with another tree,
//! e.g. a fresh export:
//!
//! ```text
//! pip install torch safetensors "transformers>=5.16"
//! python tools/export_inkling.py --tiny <dir>
//! ```
//!
//! (`transformers` must ship `InklingForCausalLM`, which needs 5.16 or newer;
//! `tools/requirements.txt` pins an older one for the other exporters, so use
//! a separate venv. The exporter builds the tiny model with it and writes
//! `reference.json`.) A fresh `--tiny` export
//! has no `tokenizer.json`, and the driver only takes text prompts, so the
//! test then copies the tree to a temp dir and adds a word-level tokenizer
//! (`a0` .. `a{vocab-1}`, one id per word; the format of the committed
//! fixture's tokenizer); the weights are untouched.
//!
//! ```text
//! cargo test -p cascadia-engine-sparse-moe \
//!   --test inkling_ep_reattach_real_model -- --nocapture
//! CASCADIA_TEST_INKLING_EP=<dir> cargo test ...   # another tree
//! ```
//!
//! With neither the env var nor the committed fixture (its `manifest.json`)
//! present, it skip-passes with a `SKIP:` line.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use cascadia_engine::{
    Builder, ByteStream, Engine, EngineFailure, EngineResult, LoadStream, StreamLinks,
};
use cascadia_engine_sparse_moe::{SparseMoEBuilder, SparseMoEBuilderConfig};
use cascadia_runner::{RelayExit, Runner};
use cascadia_types::{Chunk, GenerationTask, PeerLayout, ShardSpec, TaskId};
use futures::StreamExt;
use tokio::task::JoinHandle;

const MODEL_ENV: &str = "CASCADIA_TEST_INKLING_EP";
const DEVICE: &str = "CPU";
/// The tiny export's `reference.json` holds 8 greedy ids.
const MAX_TOKENS: u32 = 8;
const WORKERS: u32 = 2;
/// Used when the tree has no `reference.json`: words of the word-level
/// tokenizer (the inkling fixture tests' first prompt).
const FALLBACK_PROMPT_IDS: [u32; 12] = [5, 33, 81, 53, 92, 85, 83, 43, 74, 10, 86, 84];
/// Upper bound on one request (tiny model on CPU). A request that hangs is a
/// failure, not a wait.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(120);
/// Upper bound on tearing the engines down after a failed assertion.
const TEARDOWN_TIMEOUT: Duration = Duration::from_secs(60);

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

fn counted(config: SparseMoEBuilderConfig) -> (Arc<Runner>, Arc<Counts>) {
    let counts = Arc::new(Counts::default());
    let builder = CountingBuilder {
        inner: SparseMoEBuilder::new(config),
        counts: counts.clone(),
    };
    (Arc::new(Runner::new(Box::new(builder))), counts)
}

/// One worker link of the embedder's "network": the driver's stream, the
/// worker's stream, and the pump carrying bytes between them. Aborting the
/// pump drops the embedder's ends, so both sides see the link die.
fn hop() -> (ByteStream, ByteStream, JoinHandle<()>) {
    let (driver_end, mut driver_side) = tokio::io::duplex(1 << 20);
    let (worker_end, mut worker_side) = tokio::io::duplex(1 << 20);
    let pump = tokio::spawn(async move {
        let _ = tokio::io::copy_bidirectional(&mut driver_side, &mut worker_side).await;
    });
    (Box::new(driver_end), Box::new(worker_end), pump)
}

async fn kill(pump: JoinHandle<()>) {
    pump.abort();
    let _ = pump.await;
}

/// Tears every engine down when the test panics, so the process still ends:
/// worker relay loops run on `spawn_blocking` threads and park on a dead
/// link, and the test runtime waits for its blocking threads when it drops.
/// Aborts every live pump, then closes the workers and the driver, bounded by
/// `TEARDOWN_TIMEOUT`; past that bound the process exits. Does nothing when
/// the test passes.
struct TeardownOnPanic {
    /// Driver first, then the workers.
    runners: Vec<Arc<Runner>>,
    /// One slot per worker link.
    pumps: Vec<Option<tokio::task::AbortHandle>>,
}

impl TeardownOnPanic {
    fn watch(&mut self, worker: usize, pump: &JoinHandle<()>) {
        self.pumps[worker] = Some(pump.abort_handle());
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

/// `is_first_stage` only on the driver (a worker is a non-first, last stage,
/// as `cascadia worker` derives it); layers 0..0 = every layer.
fn shard(dir: &Path, first: bool) -> ShardSpec {
    ShardSpec {
        is_first_stage: first,
        is_last_stage: true,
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
fn word_level_tokenizer(vocab: u64) -> String {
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

fn read_json(path: &Path) -> serde_json::Value {
    let text =
        std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()))
}

fn ids(v: &serde_json::Value, key: &str) -> Vec<u32> {
    v[key]
        .as_array()
        .unwrap_or_else(|| panic!("reference.json: {key} is not an array"))
        .iter()
        .map(|x| x.as_u64().expect("token id") as u32)
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
struct Reply {
    ids: Vec<i64>,
    text: String,
}

/// Run one request to completion. `Err` carries the error chunk (or the
/// submit error, or "ended without a final chunk"); a timeout panics.
async fn generate(driver: &Arc<Runner>, id: &str, prompt: &str) -> Result<Reply, String> {
    let task = GenerationTask::new(id, prompt).with_max_tokens(MAX_TOKENS);
    let run = async {
        let mut stream = driver
            .generate_async(task)
            .await
            .map_err(|e| e.to_string())?;
        let mut reply = Reply {
            ids: Vec::new(),
            text: String::new(),
        };
        while let Some(chunk) = stream.next().await {
            if let Some(err) = chunk.error {
                return Err(err);
            }
            if chunk.token_ids.is_empty() {
                reply.ids.push(chunk.token_id);
            } else {
                reply.ids.extend_from_slice(&chunk.token_ids);
            }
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
async fn inkling_ep_worker_link_reattach_keeps_greedy_output() {
    let src = match std::env::var(MODEL_ENV) {
        Ok(dir) => PathBuf::from(dir),
        Err(_) => {
            let fixture =
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/inkling_export");
            if !fixture.join("manifest.json").exists() {
                eprintln!(
                    "SKIP: {MODEL_ENV} not set and the committed fixture {} is missing",
                    fixture.display()
                );
                return;
            }
            eprintln!(
                "{MODEL_ENV} not set: using the committed fixture {}",
                fixture.display()
            );
            fixture
        }
    };
    let manifest = read_json(&src.join("manifest.json"));
    assert_eq!(
        manifest["arch"].as_str(),
        Some("inkling"),
        "{MODEL_ENV} must be an Inkling export (manifest arch \"inkling\")"
    );
    let vocab = manifest["vocab_size"]
        .as_u64()
        .expect("manifest vocab_size");

    // The driver needs a tokenizer; give a fresh tiny export one (see the module doc).
    let mut _scratch: Option<tempfile::TempDir> = None;
    let dir = if src.join("tokenizer.json").exists() {
        src.clone()
    } else {
        let tmp = tempfile::tempdir().expect("temp dir");
        let dir = tmp.path().join("model");
        copy_tree(&src, &dir);
        std::fs::write(dir.join("tokenizer.json"), word_level_tokenizer(vocab))
            .expect("write tokenizer.json");
        _scratch = Some(tmp);
        eprintln!(
            "no tokenizer.json in {}: using a copy with a word-level tokenizer over {vocab} ids",
            src.display()
        );
        dir
    };

    let hf_reference = src
        .join("reference.json")
        .exists()
        .then(|| read_json(&src.join("reference.json")));
    let prompt_ids = hf_reference
        .as_ref()
        .map(|r| ids(r, "prompt_ids"))
        .unwrap_or_else(|| FALLBACK_PROMPT_IDS.to_vec());
    let prompt = prompt_ids
        .iter()
        .map(|i| format!("a{}", u64::from(*i) % vocab))
        .collect::<Vec<_>>()
        .join(" ");
    // Report the HF greedy ids only when this tokenizer really feeds the
    // reference prompt's ids.
    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("load tokenizer.json");
    let encoded: Vec<u32> = tokenizer
        .encode(prompt.as_str(), false)
        .expect("encode prompt")
        .get_ids()
        .to_vec();
    let hf_greedy = hf_reference
        .as_ref()
        .filter(|_| encoded == prompt_ids)
        .map(|r| ids(r, "greedy_ids"));

    // Driver: every layer local, experts on the workers (the host:port
    // entries are only counted: the links are injected).
    let mut driver_cfg = SparseMoEBuilderConfig::new(&dir, DEVICE);
    driver_cfg.ep_workers = (0..WORKERS).map(|_| ("injected".to_string(), 0)).collect();
    let (driver, driver_counts) = counted(driver_cfg);
    let mut workers = Vec::new();
    for i in 0..WORKERS {
        let mut cfg = SparseMoEBuilderConfig::new(&dir, DEVICE);
        cfg.ep_worker = Some((i, WORKERS));
        workers.push(counted(cfg));
    }
    let mut teardown = TeardownOnPanic {
        runners: std::iter::once(driver.clone())
            .chain(workers.iter().map(|(w, _)| w.clone()))
            .collect(),
        pumps: vec![None; WORKERS as usize],
    };

    // 1. Workers first (each with its relay running), then the driver.
    let mut driver_ends = Vec::new();
    let mut pumps = Vec::new();
    let mut relays = Vec::new();
    for (i, (worker, _)) in workers.iter().enumerate() {
        let (driver_end, worker_end, pump) = hop();
        teardown.watch(i, &pump);
        worker
            .start_with_streams(StreamLinks::ep_driver(worker_end), shard(&dir, false))
            .await
            .unwrap_or_else(|e| panic!("start expert worker {i}: {e}"));
        let relay = {
            let worker = worker.clone();
            tokio::task::spawn_blocking(move || worker.run_relay_loop())
        };
        driver_ends.push(Some(driver_end));
        pumps.push(pump);
        relays.push(relay);
    }
    driver
        .start_with_streams(StreamLinks::ep_workers(driver_ends), shard(&dir, true))
        .await
        .expect("start the expert-parallel driver");
    eprintln!("started: driver + {WORKERS} expert workers over injected duplex streams");

    // 2. Cold reference.
    let reference = generate(&driver, "inkling-ep-1", &prompt)
        .await
        .expect("request 1 (first links)");
    assert!(!reference.ids.is_empty(), "request 1 produced no tokens");
    eprintln!(
        "request 1: {} tokens {:?}: {:?}",
        reference.ids.len(),
        reference.ids,
        reference.text
    );
    if let Some(want) = &hf_greedy {
        let want: Vec<i64> = want.iter().map(|&t| i64::from(t)).collect();
        let n = want.len().min(reference.ids.len());
        eprintln!(
            "note: reference.json HF greedy ids {want:?}; request 1's first {n} ids {} them \
             (informational, see the module doc)",
            if reference.ids[..n] == want[..n] {
                "match"
            } else {
                "differ from"
            }
        );
    }

    // 3. Worker 0's link dies.
    let mut pumps = pumps.into_iter();
    let pump0 = pumps.next().expect("worker 0 pump");
    let pump1 = pumps.next().expect("worker 1 pump");
    kill(pump0).await;
    let dead = generate(&driver, "inkling-ep-dead", &prompt).await;
    assert!(
        dead.is_err(),
        "a request with worker 0's link dead must fail, got {dead:?}"
    );
    let dead_err = dead.unwrap_err();
    assert!(
        !dead_err.contains("engine failed"),
        "the dead worker link failed the engine instead of the task: {dead_err}"
    );
    eprintln!("request with worker 0's link dead failed as expected: {dead_err}");
    tokio::time::sleep(Duration::from_millis(500)).await;
    for (i, relay) in relays.iter().enumerate() {
        assert!(
            !relay.is_finished(),
            "expert worker {i}'s relay loop exited; stream mode must park a dead link's relay \
             and keep a live one serving"
        );
    }
    assert_not_failed("driver", &driver);
    for (i, (w, _)) in workers.iter().enumerate() {
        assert_not_failed(&format!("expert worker {i}"), w);
    }

    let (driver_end, worker_end, pump0) = hop();
    teardown.watch(0, &pump0);
    workers[0]
        .0
        .reattach(StreamLinks::ep_driver(worker_end))
        .await
        .expect("re-attach expert worker 0");
    driver
        .reattach(StreamLinks::ep_workers(vec![Some(driver_end), None]))
        .await
        .expect("re-attach the driver's worker 0 link (worker 1's kept)");
    eprintln!("re-attach 1 (worker 0's dead link; worker 1's kept): ok");

    let second = generate(&driver, "inkling-ep-2", &prompt)
        .await
        .expect("request 2 (after re-attaching worker 0)");
    assert_eq!(
        second, reference,
        "request 2 after re-attaching worker 0 differs from request 1"
    );
    eprintln!("request 2 matches request 1 byte for byte");

    // 4. Idle swap of every link.
    kill(pump0).await;
    kill(pump1).await;
    let mut driver_ends = Vec::new();
    let mut pumps = Vec::new();
    for (i, (worker, _)) in workers.iter().enumerate() {
        let (driver_end, worker_end, pump) = hop();
        teardown.watch(i, &pump);
        worker
            .reattach(StreamLinks::ep_driver(worker_end))
            .await
            .unwrap_or_else(|e| panic!("idle re-attach expert worker {i}: {e}"));
        driver_ends.push(Some(driver_end));
        pumps.push(pump);
    }
    driver
        .reattach(StreamLinks::ep_workers(driver_ends))
        .await
        .expect("idle re-attach the driver (both worker links)");
    eprintln!("re-attach 2 (idle swap of every link): ok");

    let third = generate(&driver, "inkling-ep-3", &prompt)
        .await
        .expect("request 3 (after the idle swap)");
    assert_eq!(
        third, reference,
        "request 3 after the idle swap differs from request 1"
    );
    eprintln!("request 3 matches request 1 byte for byte");

    // Same engines throughout.
    let expect = [
        ("driver", &driver_counts, 2),
        ("expert worker 0", &workers[0].1, 2),
        ("expert worker 1", &workers[1].1, 1),
    ];
    for (name, counts, reattaches) in expect {
        assert_eq!(
            counts.builds.load(Ordering::SeqCst),
            1,
            "{name} was rebuilt"
        );
        assert_eq!(
            counts.reattaches.load(Ordering::SeqCst),
            reattaches,
            "{name} re-attach count"
        );
    }
    assert_not_failed("driver", &driver);
    for (i, (w, _)) in workers.iter().enumerate() {
        assert_not_failed(&format!("expert worker {i}"), w);
    }
    eprintln!("no rebuild: every engine built once; re-attaches driver 2, worker 0 2, worker 1 1");

    // Shut down: close our ends first, then the workers and the driver
    // (mandatory in stream mode; it wakes a parked relay).
    for pump in pumps {
        kill(pump).await;
    }
    for (w, _) in &workers {
        w.close();
    }
    driver.close();
    for (i, relay) in relays.into_iter().enumerate() {
        let exit = tokio::time::timeout(Duration::from_secs(60), relay)
            .await
            .unwrap_or_else(|_| panic!("expert worker {i}'s relay loop did not exit after close"))
            .expect("relay thread");
        assert_eq!(exit, RelayExit::SlotEmpty, "expert worker {i} relay exit");
    }
    eprintln!(
        "PASS: inkling expert-parallel injected re-attach (dead worker link + idle swap) kept \
         greedy output"
    );
}
