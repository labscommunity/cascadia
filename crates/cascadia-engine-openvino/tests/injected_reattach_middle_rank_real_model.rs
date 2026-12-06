//! Issue #76 on a real model, for a MIDDLE rank: a 3-stage ov-runtime chain
//! over injected byte streams survives the death of both of its middle
//! rank's links (once while idle, once in the middle of a request) and of
//! its downstream link alone, on the SAME live engines, and its greedy output
//! does not change.
//!
//! `injected_reattach_real_model.rs` covers a head and a tail; a middle rank
//! is the one stage that has both an upstream and a downstream link, and
//! must replace both (relay rule: its upstream; and its downstream is the
//! other dead link).
//!
//! 1. Rank 2 (tail), rank 1 (middle) and rank 0 (head) start over two
//!    in-process hops (`Runner::start_with_streams`; each hop is two
//!    `tokio::io::duplex` pipes joined by a pump task, standing in for the
//!    embedder's transport), lowest stage first, each relay loop on a
//!    blocking thread before the next stage up starts.
//! 2. A greedy request through the head is the cold reference.
//! 3. Idle: both of the middle rank's links die (both pumps are aborted,
//!    dropping the embedder's ends). A request on the dead links must fail
//!    instead of hanging; the middle and tail relay loops must still be alive
//!    (parked, not exited); no engine records a failure. All three stages then
//!    re-attach onto two fresh hops: tail = upstream, middle = upstream +
//!    downstream, head = downstream. The same prompt must return the
//!    reference byte for byte.
//! 4. Mid-request: a long greedy request starts, and as soon as its first
//!    chunk arrives both of the middle rank's links are killed. That request
//!    must end with an error (not hang, not report success); relays stay
//!    alive and nothing records a failure. All three re-attach again, and the
//!    reference prompt must again return the reference byte for byte.
//! 5. One hop only: the middle↔tail link (hop 1-2) dies while head↔middle
//!    (hop 0-1) stays up. A request must fail cleanly: the middle cannot
//!    reach the tail, and it NACKs its upstream so the head learns at once
//!    (`relay_middle_body` in `src/runtime.rs`). Relays stay alive and nothing
//!    records a failure. Then the re-attach. The middle cannot swap only its
//!    downstream: the relay rule (`check_reattach_streams` in cascadia-engine)
//!    refuses a re-attach that keeps a relay's upstream, because an idle relay
//!    sits in a step blocked on that upstream read while holding the engine
//!    lock, so such a call would never even get the lock. So the embedder
//!    closes the still-live hop 0-1 too, as the contract requires, and all
//!    three stages re-attach. The reference must hold again.
//!
//! A builder wrapper counts `build()` and successful `reattach_streams`
//! calls per stage: built once (by construction), re-attached exactly three
//! times.
//!
//! Needs real OpenVINO and a 3-stage ov-runtime export (`pipeline_config.json`,
//! `stage_0/`, `stage_1/`, `stage_2/`), made the same way as the 2-stage export
//! of `injected_reattach_real_model.rs`, with three stages (same model):
//!
//! ```text
//! cascadia shard --model <hf model> --output-dir <dir> --num-stages 3 --quantization int4
//! ```
//!
//! Windows `cmd`:
//!
//! ```text
//! set CASCADIA_TEST_OV_RUNTIME_3STAGE=<dir>
//! cargo test -p cascadia-engine-openvino --features openvino ^
//!   --test injected_reattach_middle_rank_real_model -- --nocapture
//! ```
//!
//! Unset `CASCADIA_TEST_OV_RUNTIME_3STAGE` => skip-pass with a `SKIP:` line.
#![cfg(feature = "openvino")]

mod support;

use std::sync::Arc;
use std::time::Duration;

use cascadia_engine::StreamLinks;
use cascadia_engine_openvino::OvRuntimeBuilder;
use cascadia_runner::{RelayExit, Runner};
use cascadia_types::GenerationTask;
use futures::StreamExt;
use tokio::task::JoinHandle;

use support::{
    assert_not_failed, counted, generate, hop, kill, shard, spawn_relay, start_stage, Reply,
    TeardownOnPanic, DEVICE,
};

const SHARDS_ENV: &str = "CASCADIA_TEST_OV_RUNTIME_3STAGE";
const ENGINE: &str = "ov-runtime 3-stage";
/// Several tokens long: a stateful multi-stage head refuses a cold 1-token
/// prompt.
const PROMPT: &str = "The capital of France is Paris. The capital of Italy is";
const MAX_TOKENS: u32 = 16;
/// The mid-request kill needs a request that is still generating when its
/// first chunk arrives: a counting prompt keeps a greedy model going, and the
/// budget is far beyond what one chunk's round trip can finish.
const LONG_PROMPT: &str = "Count upward by ones, separated by commas: 1, 2, 3, 4, 5, 6, 7, 8,";
const LONG_MAX_TOKENS: u32 = 512;
const START_TIMEOUT: Duration = Duration::from_secs(600);
/// Upper bound on one request (CPU, small model). A request that hangs is a
/// failure, not a wait.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

/// Hop indexes in the teardown guard.
const HOP_01: usize = 0;
const HOP_12: usize = 1;

/// The chain's three runners, head first.
struct Chain {
    head: Arc<Runner>,
    middle: Arc<Runner>,
    tail: Arc<Runner>,
}

impl Chain {
    fn relays_alive(&self, middle: &JoinHandle<RelayExit>, tail: &JoinHandle<RelayExit>) {
        assert!(
            !middle.is_finished(),
            "the middle rank's relay loop exited on a dead injected link; stream mode must park it"
        );
        assert!(
            !tail.is_finished(),
            "the tail's relay loop exited on a dead injected link; stream mode must park it"
        );
    }

    fn not_failed(&self) {
        assert_not_failed(ENGINE, "head (rank 0)", &self.head);
        assert_not_failed(ENGINE, "middle (rank 1)", &self.middle);
        assert_not_failed(ENGINE, "tail (rank 2)", &self.tail);
    }

    /// Re-attach all three stages onto two fresh hops, lowest stage first.
    /// Returns the new pumps (hop 0-1, hop 1-2).
    async fn reattach(
        &self,
        teardown: &mut TeardownOnPanic,
        what: &str,
    ) -> (JoinHandle<()>, JoinHandle<()>) {
        let (head_down, mid_up, pump01) = hop();
        let (mid_down, tail_up, pump12) = hop();
        teardown.watch(HOP_01, &pump01);
        teardown.watch(HOP_12, &pump12);
        self.tail
            .reattach(StreamLinks::pipeline(Some(tail_up), None))
            .await
            .unwrap_or_else(|e| panic!("re-attach tail ({what}): {e}"));
        self.middle
            .reattach(StreamLinks::pipeline(Some(mid_up), Some(mid_down)))
            .await
            .unwrap_or_else(|e| panic!("re-attach middle ({what}): {e}"));
        self.head
            .reattach(StreamLinks::pipeline(None, Some(head_down)))
            .await
            .unwrap_or_else(|e| panic!("re-attach head ({what}): {e}"));
        eprintln!("re-attach ({what}): tail, middle and head on fresh hops: ok");
        (pump01, pump12)
    }
}

async fn reference_request(head: &Arc<Runner>, id: &str) -> Result<Reply, String> {
    generate(head, id, PROMPT, MAX_TOKENS, REQUEST_TIMEOUT).await
}

/// How a request that was cut off by the link kill ended.
#[derive(Debug)]
enum Cut {
    /// An error chunk, or the stream ended without a final chunk.
    Failed(String),
    /// It reported success: the kill did not land mid-request.
    Completed { tokens: usize },
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ov_runtime_middle_rank_reattach_keeps_greedy_output() {
    let Ok(shards) = std::env::var(SHARDS_ENV) else {
        eprintln!("SKIP: {SHARDS_ENV} not set (point it at a 3-stage ov-runtime export)");
        return;
    };

    let (head, head_counts) = counted(Box::new(OvRuntimeBuilder::new(&shards, 0, 3, DEVICE)));
    let (middle, middle_counts) = counted(Box::new(OvRuntimeBuilder::new(&shards, 1, 3, DEVICE)));
    let (tail, tail_counts) = counted(Box::new(OvRuntimeBuilder::new(&shards, 2, 3, DEVICE)));
    let mut teardown = TeardownOnPanic::new(&[&head, &middle, &tail], 2);
    let chain = Chain {
        head: head.clone(),
        middle: middle.clone(),
        tail: tail.clone(),
    };

    // 1. Lowest stage first, each relay running before the next stage up starts.
    let (head_down, mid_up, pump01) = hop();
    let (mid_down, tail_up, pump12) = hop();
    teardown.watch(HOP_01, &pump01);
    teardown.watch(HOP_12, &pump12);
    start_stage(
        ENGINE,
        "tail (rank 2)",
        &tail,
        StreamLinks::pipeline(Some(tail_up), None),
        shard(&shards, false, true),
        START_TIMEOUT,
    )
    .await;
    let tail_relay = spawn_relay(&tail);
    start_stage(
        ENGINE,
        "middle (rank 1)",
        &middle,
        StreamLinks::pipeline(Some(mid_up), Some(mid_down)),
        shard(&shards, false, false),
        START_TIMEOUT,
    )
    .await;
    let middle_relay = spawn_relay(&middle);
    start_stage(
        ENGINE,
        "head (rank 0)",
        &head,
        StreamLinks::pipeline(None, Some(head_down)),
        shard(&shards, true, false),
        START_TIMEOUT,
    )
    .await;
    eprintln!("started: ranks 0, 1 and 2 over injected duplex streams");

    // 2. Cold reference.
    let reference = reference_request(&head, "middle-reattach-1")
        .await
        .expect("request 1 (first links)");
    assert!(!reference.ids.is_empty(), "request 1 produced no tokens");
    eprintln!(
        "request 1 (reference): {} tokens: {:?}",
        reference.ids.len(),
        reference.text
    );

    // 3. Idle: kill both of the middle rank's links.
    kill(pump01).await;
    kill(pump12).await;
    let dead = reference_request(&head, "middle-reattach-dead").await;
    assert!(
        dead.is_err(),
        "a request on the dead links must fail, got {dead:?}"
    );
    let dead_err = dead.unwrap_err();
    assert!(
        !dead_err.contains("engine failed"),
        "the dead links failed the engine instead of the task: {dead_err}"
    );
    eprintln!("request on the dead links failed as expected: {dead_err}");
    tokio::time::sleep(Duration::from_millis(500)).await;
    chain.relays_alive(&middle_relay, &tail_relay);
    chain.not_failed();

    let (pump01, pump12) = chain.reattach(&mut teardown, "after an idle kill").await;
    let second = reference_request(&head, "middle-reattach-2")
        .await
        .expect("request 2 (after the idle kill and re-attach)");
    assert_eq!(
        second, reference,
        "request 2 after the idle kill and re-attach differs from request 1"
    );
    eprintln!("request 2 matches request 1 byte for byte");

    // 4. Mid-request: kill both of the middle rank's links once the long
    //    request's first chunk is out.
    let task =
        GenerationTask::new("middle-reattach-cut", LONG_PROMPT).with_max_tokens(LONG_MAX_TOKENS);
    let cut = tokio::time::timeout(REQUEST_TIMEOUT, async {
        let mut stream = match head.generate_async(task).await {
            Ok(s) => s,
            Err(e) => panic!("submit the long request: {e}"),
        };
        let first = stream
            .next()
            .await
            .expect("the long request ended before its first chunk");
        if let Some(err) = first.error {
            panic!("the long request failed before the kill: {err}");
        }
        assert!(
            !first.is_final,
            "the long request finished in one chunk; it cannot be cut mid-request"
        );
        eprintln!("long request: first chunk out; killing the middle rank's links");
        kill(pump01).await;
        kill(pump12).await;
        let mut tokens = 1usize;
        while let Some(chunk) = stream.next().await {
            if let Some(err) = chunk.error {
                return Cut::Failed(err);
            }
            tokens += 1;
            if chunk.is_final {
                return Cut::Completed { tokens };
            }
        }
        Cut::Failed("stream ended without a final chunk".to_string())
    })
    .await
    .unwrap_or_else(|_| {
        panic!("the request cut by the link kill did not end within {REQUEST_TIMEOUT:?}")
    });
    match &cut {
        Cut::Failed(err) => {
            assert!(
                !err.contains("engine failed"),
                "the mid-request kill failed the engine instead of the task: {err}"
            );
            eprintln!("the request cut mid-way failed as expected: {err}");
        }
        Cut::Completed { tokens } => panic!(
            "the long request reported success ({tokens} chunks) after its links were killed: \
             either the kill landed after it finished (raise LONG_MAX_TOKENS) or a request \
             survived dead links"
        ),
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    chain.relays_alive(&middle_relay, &tail_relay);
    chain.not_failed();

    let (pump01, pump12) = chain
        .reattach(&mut teardown, "after a mid-request kill")
        .await;
    let third = reference_request(&head, "middle-reattach-3")
        .await
        .expect("request 3 (after the mid-request kill and re-attach)");
    assert_eq!(
        third, reference,
        "request 3 after the mid-request kill and re-attach differs from request 1"
    );
    eprintln!("request 3 matches request 1 byte for byte");

    // 5. One hop only: middle↔tail dies, head↔middle stays up.
    kill(pump12).await;
    let half_dead = reference_request(&head, "middle-reattach-half-dead").await;
    assert!(
        half_dead.is_err(),
        "a request with hop 1-2 dead must fail, got {half_dead:?}"
    );
    let half_err = half_dead.unwrap_err();
    assert!(
        !half_err.contains("engine failed"),
        "the dead hop 1-2 failed an engine instead of the task: {half_err}"
    );
    eprintln!("request with only hop 1-2 dead failed as expected: {half_err}");
    tokio::time::sleep(Duration::from_millis(500)).await;
    chain.relays_alive(&middle_relay, &tail_relay);
    chain.not_failed();
    // Relay rule: the middle must replace its upstream too, so the embedder
    // closes the live hop 0-1 before re-attaching (see the module doc).
    kill(pump01).await;
    let (pump01, pump12) = chain
        .reattach(&mut teardown, "after hop 1-2 alone died")
        .await;
    let fourth = reference_request(&head, "middle-reattach-4")
        .await
        .expect("request 4 (after hop 1-2 died and the re-attach)");
    assert_eq!(
        fourth, reference,
        "request 4 after hop 1-2 died and the re-attach differs from request 1"
    );
    eprintln!("request 4 matches request 1 byte for byte");

    // Same engines throughout: each stage built once and re-attached three times.
    for (name, counts) in [
        ("head", &head_counts),
        ("middle", &middle_counts),
        ("tail", &tail_counts),
    ] {
        assert_eq!(counts.builds(), 1, "{name} was rebuilt");
        assert_eq!(counts.reattaches(), 3, "{name} re-attach count");
    }
    chain.not_failed();
    eprintln!("no rebuild: each stage built once and re-attached three times");

    // Shut down: close our ends first, then every runner, lowest first
    // (mandatory in stream mode; it wakes a parked relay).
    kill(pump01).await;
    kill(pump12).await;
    tail.close();
    middle.close();
    head.close();
    for (name, relay) in [("middle", middle_relay), ("tail", tail_relay)] {
        let exit = tokio::time::timeout(Duration::from_secs(60), relay)
            .await
            .unwrap_or_else(|_| panic!("{name} relay loop did not exit after close"))
            .expect("relay thread");
        assert_eq!(exit, RelayExit::SlotEmpty, "{name} relay exit");
    }
    eprintln!(
        "PASS: ov-runtime 3-stage injected re-attach of the middle rank (idle, mid-request, \
         one hop) kept greedy output"
    );
}
