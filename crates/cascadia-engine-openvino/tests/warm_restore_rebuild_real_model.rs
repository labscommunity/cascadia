//! Warm-restore rebuild on real OpenVINO: after a head has restored KV
//! (`set_state_blob`), the next COLD turn on the same live engine must be
//! byte-identical to a cold turn that ran before any restore.
//!
//! The product rule under test (`clear_ov_state` / `scrub_restore_now` in
//! `src/runtime.rs`, used the same way by gemma4 and dist_spec): a cheap
//! `reset_state` cannot scrub restored state, so the first cold clear after
//! a restore rebuilds the infer request, and a re-attach keeps the "restored"
//! flag until that rebuild has happened. The unit tests
//! (`a_cold_clear_after_a_restore_rebuilds_the_request_once`,
//! `reattach_keeps_the_restore_flag_until_a_rebuild_succeeds`) cover it on
//! stub engines; this runs it on real weights, on a 2-stage chain over
//! injected duplex links, with the in-process KV path the `kv_coord` feature
//! turns on (local `capture` at the end of a turn, `take_warm` at the start
//! of the next, the head's RESTORE/CAPTURE frames on the pipeline link). No
//! KV plane, no extra wire protocol.
//!
//! Per engine (`prove_warm_restore_rebuild`), greedy throughout:
//!
//! 1. The tail starts and its relay runs, then the head starts (dist_spec's
//!    warmup crosses the link).
//! 2. Turn A (cold, prompt P) is the cold reference R. Nothing is cached yet,
//!    so it must not warm-resume. It ends by capturing its KV under
//!    `P ++ R` (head locally, tail via the CAPTURE frame).
//! 3. Turn B continues that conversation: its token sequence starts with
//!    `P ++ R`, so the head takes the capture (`take_warm`), restores it on
//!    both ranks and prefills only the rest. The test checks the head really
//!    resumed: the head's "warm-resumed" log event fired during B with
//!    `warm_prefix > 0` (captured with a small `tracing` subscriber).
//! 4. Turn C is a fresh session on the SAME head with prompt P again. The
//!    cache holds only longer sequences, so it is cold, and it is the first
//!    cold clear after a restore: it must equal R byte for byte (ids and
//!    text). Without the rebuild it would run on B's residue.
//! 5. Turn D repeats B (it warm-resumes off C's capture) and must equal B.
//! 6. The link is killed and both stages re-attach onto a fresh hop (no
//!    rebuild of the engine). Turn E (cold, P) is the first cold clear after
//!    D's restore, across a re-attach: it must equal R too.
//! 7. dist_spec only, two more ways a turn can finish (turns A-E all end at
//!    `max_tokens`). Each finishing turn runs cold; a continuation of it (its
//!    prompt + its reply + a next user turn) must warm-resume with neither
//!    dist_spec "cold reprefill" warning (target deeper than the cache key;
//!    draft/target depth out of range), and must equal the same continuation
//!    run cold right after (the warm turn took the capture, so it is cold).
//!    * EOS finish: a Llama-3.1 Instruct chat turn written out in the prompt
//!      (dist_spec applies no chat template) asking for a one-word answer,
//!      with a generous `max_tokens`. It must stop before `max_tokens`:
//!      dist_spec sets no `finish_reason`, and below the budget its only
//!      other finish is EOS. Whether EOS came as the round's correction or
//!      among its accepted drafts cannot be steered, nor told apart from the
//!      engine's logs; both leave the same depths (target and draft at the
//!      key's length), so the same check covers both.
//!    * First-token finish: `max_tokens` 1.
//!
//! How turn B extends `P ++ R` exactly:
//! * ov-runtime and gemma4 emit one token per chunk, so R's ids are exactly
//!   the generated sequence; B is prompt P with
//!   `resume_token_ids = R ++ R` (the engine appends resume ids to the
//!   prompt's ids, so B's sequence is `P ++ R ++ R`, a strict extension of the
//!   capture key).
//! * dist_spec emits several tokens per chunk (and can end with a chunk that
//!   adds none), so one `token_id` per chunk is not its generated sequence.
//!   Its replies are compared on the generated ids (`support::Ids::Generated`,
//!   from each chunk's `token_ids`) and text, never on how the tokens were
//!   chunked: a warm and a cold turn accept drafts differently and so chunk
//!   the same tokens differently.
//!   B is the text `P + R.text + " ..."` instead: the shape a chat
//!   continuation takes in production, where the next turn's rendered prompt
//!   reaches `take_warm`. It relies on the tokenizer re-encoding the reply to
//!   the same ids. If it does not, B does not resume and the test fails at
//!   step 3 saying so (a test limit, not a product bug).
//!
//! Needs real OpenVINO with `get_state_blob`/`set_state_blob` and the
//! `kv_coord` feature; every stage runs on CPU. Reuses the 2-stage exports of
//! `injected_reattach_real_model.rs` and `injected_reattach_real_engines.rs`.
//! Windows `cmd`:
//!
//! ```text
//! set CASCADIA_TEST_OV_RUNTIME_2STAGE=<2-stage ov-runtime export>
//! set CASCADIA_TEST_GEMMA4_2STAGE=<2-stage gemma4 export>
//! set CASCADIA_TEST_DISTSPEC_2STAGE=<2-stage dist_spec target export>
//! set CASCADIA_TEST_DISTSPEC_DRAFT=<draft model dir with openvino_model.xml>
//! cargo test -p cascadia-engine-openvino --features openvino,kv_coord ^
//!   --test warm_restore_rebuild_real_model -- --nocapture --test-threads=1
//! ```
//!
//! Each test skip-passes with a `SKIP:` line when its env var is unset, and
//! also when the binary was built without `kv_coord` (there is no restore to
//! test). The env vars are shared with the other real-model tests, so a
//! crate-wide `--features openvino` run must not fail here.
//!
//! The tests share one global log of engine events, so each one holds a
//! process-wide lock for its whole run: `--test-threads=1` is still advised
//! (to keep two models from loading at once) but no longer required.
#![cfg(feature = "openvino")]

mod support;

const OV_RUNTIME_ENV: &str = "CASCADIA_TEST_OV_RUNTIME_2STAGE";
const GEMMA4_ENV: &str = "CASCADIA_TEST_GEMMA4_2STAGE";
const DISTSPEC_ENV: &str = "CASCADIA_TEST_DISTSPEC_2STAGE";
const DISTSPEC_DRAFT_ENV: &str = "CASCADIA_TEST_DISTSPEC_DRAFT";

/// dist_spec chunks carry several tokens, and a chunk's `token_id` is only its
/// last one. The box run that first compared a warm and a cold dist_spec reply
/// by `token_id` per chunk saw the warm one "missing" ids (` The` after `.`,
/// twice) with the same text: the warm turn's draft accepted more per round, so
/// its chunks grouped the same tokens differently. These are the warm reply's
/// chunk shapes from that run (ids abridged).
#[test]
fn dist_spec_reply_ids_are_the_generated_tokens_whatever_the_chunking() {
    use cascadia_types::Chunk;
    let token = |id: i64| Chunk::token("t", id, "");
    // First-token chunk: one token, no `token_ids`.
    let mut first = token(70695);
    first.n_tokens = Some(1);
    // Round chunks: `token_ids` holds the round's tokens, `token_id` the last.
    let round = |ids: &[i64]| {
        let mut c = token(*ids.last().unwrap()).with_token_ids(ids.to_vec());
        c.n_tokens = Some(ids.len() as u32);
        c
    };
    // A final chunk that adds no token repeats the previous one in `token_id`.
    let mut done = Chunk::final_marker("t", "");
    done.token_id = 81785;
    let chunks = [
        first,
        round(&[70695, 13]),
        round(&[578, 34250]),
        round(&[81785]),
        done,
    ];
    let ids = |mode| -> Vec<i64> {
        chunks
            .iter()
            .flat_map(|c| support::chunk_ids(c, mode))
            .collect()
    };
    assert_eq!(
        ids(support::Ids::Generated),
        vec![70695, 70695, 13, 578, 34250, 81785]
    );
    // What the per-chunk collection reports for the same tokens.
    assert_eq!(
        ids(support::Ids::PerChunk),
        vec![70695, 13, 34250, 81785, 81785]
    );
}

#[cfg(not(feature = "kv_coord"))]
fn skip_without_kv_coord(env: &str) {
    eprintln!(
        "SKIP: {env} is set, but this test needs --features kv_coord (built without it, no \
         engine restores KV): run with `--features openvino,kv_coord`"
    );
}

/// ov-runtime: the 2-stage export of `injected_reattach_real_model.rs`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ov_runtime_cold_turn_after_warm_restore_matches_cold_reference() {
    let Ok(dir) = std::env::var(OV_RUNTIME_ENV) else {
        eprintln!("SKIP: {OV_RUNTIME_ENV} not set (point it at a 2-stage ov-runtime export)");
        return;
    };
    #[cfg(not(feature = "kv_coord"))]
    {
        let _ = dir;
        skip_without_kv_coord(OV_RUNTIME_ENV);
    }
    #[cfg(feature = "kv_coord")]
    {
        use cascadia_engine_openvino::OvRuntimeBuilder;
        real::prove_warm_restore_rebuild(real::Case {
            engine: "ov-runtime",
            model_id: &dir,
            head: Box::new(OvRuntimeBuilder::new(&dir, 0, 2, support::DEVICE)),
            tail: Box::new(OvRuntimeBuilder::new(&dir, 1, 2, support::DEVICE)),
            continuation: real::Continuation::ResumeIds,
            warm_event: "ov-runtime warm-resumed from KV blob",
            finish_phases: false,
            ids: real::Ids::PerChunk,
        })
        .await;
    }
}

/// gemma4: the 2-stage export of `injected_reattach_real_engines.rs`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn gemma4_cold_turn_after_warm_restore_matches_cold_reference() {
    let Ok(dir) = std::env::var(GEMMA4_ENV) else {
        eprintln!("SKIP: {GEMMA4_ENV} not set (point it at a 2-stage gemma4 export)");
        return;
    };
    #[cfg(not(feature = "kv_coord"))]
    {
        let _ = dir;
        skip_without_kv_coord(GEMMA4_ENV);
    }
    #[cfg(feature = "kv_coord")]
    {
        use cascadia_engine_openvino::Gemma4Builder;
        real::prove_warm_restore_rebuild(real::Case {
            engine: "gemma4",
            model_id: &dir,
            head: Box::new(Gemma4Builder::new(&dir, 0, 2, support::DEVICE)),
            tail: Box::new(Gemma4Builder::new(&dir, 1, 2, support::DEVICE)),
            continuation: real::Continuation::ResumeIds,
            warm_event: "gemma4 warm-resumed from KV blob",
            finish_phases: false,
            ids: real::Ids::PerChunk,
        })
        .await;
    }
}

/// dist_spec: the target export and draft of `injected_reattach_real_engines.rs`
/// (rank 0 = speculative driver with the draft, rank 1 = last target worker,
/// `--spec-k` 5). See the module doc for why turn B is a text continuation.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dist_spec_cold_turn_after_warm_restore_matches_cold_reference() {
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
    #[cfg(not(feature = "kv_coord"))]
    {
        let _ = (dir, draft);
        skip_without_kv_coord(DISTSPEC_ENV);
    }
    #[cfg(feature = "kv_coord")]
    {
        use cascadia_engine_openvino::{OvDistSpecBuilder, OvDistSpecWorkerBuilder};
        /// `cascadia worker --spec-k` default.
        const DIST_SPEC_K: u32 = 5;
        real::prove_warm_restore_rebuild(real::Case {
            engine: "dist_spec",
            model_id: &dir,
            head: Box::new(OvDistSpecBuilder::new(
                &dir,
                draft,
                support::DEVICE,
                DIST_SPEC_K,
            )),
            tail: Box::new(OvDistSpecWorkerBuilder::new(&dir, 1, 2, support::DEVICE)),
            continuation: real::Continuation::Text,
            warm_event: "ov-dist-spec pipeline warm-resumed",
            finish_phases: true,
            ids: real::Ids::Generated,
        })
        .await;
    }
}

#[cfg(feature = "kv_coord")]
mod real {
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::Duration;

    use cascadia_engine::{Builder, StreamLinks};
    use cascadia_runner::{RelayExit, Runner};
    use cascadia_types::GenerationTask;

    pub use crate::support::Ids;
    use crate::support::{
        assert_not_failed, counted, hop, kill, run_counting, shard, spawn_relay, start_stage,
        TeardownOnPanic,
    };

    /// Several tokens long (a stateful multi-stage head refuses a cold
    /// 1-token prompt) and free of chat-template markers.
    const PROMPT: &str = "The capital of France is Paris. The capital of Italy is";
    /// Appended after the reply for a text continuation (dist_spec's turn B).
    const TEXT_CONTINUATION: &str = " The capital of Spain is";
    const MAX_TOKENS: u32 = 16;
    /// New tokens a warm turn generates after its resumed prefix.
    const WARM_NEW_TOKENS: u32 = 8;
    /// Sized for the slowest load (gemma4 / dist_spec target + draft on CPU).
    const START_TIMEOUT: Duration = Duration::from_secs(1200);
    const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);

    /// How turn B extends turn A's `prompt ++ reply` (see the module doc).
    pub enum Continuation {
        /// Prompt P with `resume_token_ids = R ++ R`: exact ids.
        ResumeIds,
        /// The text `P + R.text + TEXT_CONTINUATION`: relies on re-encoding.
        Text,
    }

    pub struct Case<'a> {
        pub engine: &'a str,
        pub model_id: &'a str,
        pub head: Box<dyn Builder>,
        pub tail: Box<dyn Builder>,
        pub continuation: Continuation,
        /// The head's log message when it resumed a turn from restored KV.
        pub warm_event: &'static str,
        /// Also run the EOS-finish and first-token-finish phases (dist_spec; see
        /// `prove_finish_paths`).
        pub finish_phases: bool,
        /// How a reply's ids are collected (dist_spec chunks carry several tokens).
        pub ids: Ids,
    }

    // -----------------------------------------------------------------------
    // A minimal `tracing` subscriber that records INFO and above, so the test
    // can see whether the head warm-resumed a turn. Installed once, globally
    // (the engines log from runtime and blocking-pool threads). WARN and ERROR
    // events, and the KV warm-resume / miss events, are also echoed to stderr
    // for the box log.
    // -----------------------------------------------------------------------

    #[derive(Debug, Clone, Default)]
    struct Event {
        message: String,
        fields: Vec<(String, String)>,
    }

    impl Event {
        fn field(&self, name: &str) -> Option<&str> {
            self.fields
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, v)| v.as_str())
        }
    }

    #[derive(Default)]
    struct Visitor(Event);

    impl tracing::field::Visit for Visitor {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            let value = format!("{value:?}");
            if field.name() == "message" {
                self.0.message = value;
            } else {
                self.0.fields.push((field.name().to_string(), value));
            }
        }

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            if field.name() == "message" {
                self.0.message = value.to_string();
            } else {
                self.0
                    .fields
                    .push((field.name().to_string(), value.to_string()));
            }
        }
    }

    struct Recorder {
        events: Arc<Mutex<Vec<Event>>>,
    }

    impl tracing::Subscriber for Recorder {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() <= tracing::Level::INFO
        }

        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            let mut visitor = Visitor::default();
            event.record(&mut visitor);
            let level = *event.metadata().level();
            let kv_event = visitor.0.message.contains("warm-resumed")
                || visitor.0.fields.iter().any(|(n, v)| {
                    n == "event" && (v.contains("take_warm_miss") || v.contains("warm_mode"))
                });
            if level <= tracing::Level::WARN || kv_event {
                eprintln!("[{level}] {} {:?}", visitor.0.message, visitor.0.fields);
            }
            self.events
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(visitor.0);
        }

        fn enter(&self, _: &tracing::span::Id) {}

        fn exit(&self, _: &tracing::span::Id) {}
    }

    /// The recorded events, shared by every test in this binary. Each request
    /// below clears it first, so what it holds afterwards was logged during
    /// that request (requests run one at a time).
    fn events() -> Arc<Mutex<Vec<Event>>> {
        static EVENTS: OnceLock<Arc<Mutex<Vec<Event>>>> = OnceLock::new();
        EVENTS
            .get_or_init(|| {
                let events = Arc::new(Mutex::new(Vec::new()));
                tracing::subscriber::set_global_default(Recorder {
                    events: events.clone(),
                })
                .expect("no other global tracing subscriber in this test binary");
                events
            })
            .clone()
    }

    /// Held across a whole `prove_warm_restore_rebuild`, see there.
    fn serial() -> &'static tokio::sync::Mutex<()> {
        static SERIAL: OnceLock<tokio::sync::Mutex<()>> = OnceLock::new();
        SERIAL.get_or_init(|| tokio::sync::Mutex::new(()))
    }

    /// Run `task` and return its reply plus the `warm_prefix` of every
    /// `warm_event` the head logged while it ran.
    async fn turn(
        engine: &str,
        head: &Arc<Runner>,
        task: GenerationTask,
        warm_event: &str,
        ids: Ids,
    ) -> (crate::support::Reply, Vec<u64>) {
        let t = turn_full(engine, head, task, warm_event, ids).await;
        (t.reply, t.warm)
    }

    /// The dist_spec WARN messages that send a warm resume cold because the
    /// previous turn's capture was not resumable.
    const COLD_RESUME_WARNINGS: [&str; 2] = [
        "ov-dist-spec: restored target KV is deeper than the cache key; cold reprefill",
        "ov-dist-spec: draft/target KV depth out of range; cold reprefill",
    ];

    struct Turn {
        reply: crate::support::Reply,
        /// `warm_prefix` of each warm-resume event logged during the turn.
        warm: Vec<u64>,
        /// Any of `COLD_RESUME_WARNINGS` logged during the turn.
        cold_warnings: Vec<String>,
        /// Generated tokens (sum of `n_tokens`; exact for dist_spec).
        tokens: u32,
    }

    async fn turn_full(
        engine: &str,
        head: &Arc<Runner>,
        task: GenerationTask,
        warm_event: &str,
        ids: Ids,
    ) -> Turn {
        let log = events();
        log.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let id = task.task_id.clone();
        let (reply, tokens) = run_counting(head, task, REQUEST_TIMEOUT, ids)
            .await
            .unwrap_or_else(|e| panic!("{engine}: request {id}: {e}"));
        let log = log.lock().unwrap_or_else(|e| e.into_inner());
        let cold_warnings = log
            .iter()
            .filter(|e| COLD_RESUME_WARNINGS.contains(&e.message.as_str()))
            .map(|e| format!("{} {:?}", e.message, e.fields))
            .collect();
        let warm = log
            .iter()
            .filter(|e| e.message == warm_event)
            .map(|e| {
                e.field("warm_prefix")
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or_else(|| {
                        panic!("{engine}: '{warm_event}' event without a warm_prefix: {e:?}")
                    })
            })
            .collect();
        Turn {
            reply,
            warm,
            cold_warnings,
            tokens,
        }
    }

    fn cold_task(id: String) -> GenerationTask {
        GenerationTask::new(id, PROMPT).with_max_tokens(MAX_TOKENS)
    }

    /// Turn B / D: continues the cold reference `reference` (see the module doc).
    fn warm_task(
        id: String,
        continuation: &Continuation,
        reference: &crate::support::Reply,
    ) -> GenerationTask {
        match continuation {
            Continuation::ResumeIds => {
                let mut resume: Vec<i32> = reference
                    .ids
                    .iter()
                    .map(|&t| i32::try_from(t).expect("token id fits i32"))
                    .collect();
                resume.extend_from_within(..);
                // Resume ids count against max_tokens (prefix + new).
                let max_tokens = resume.len() as u32 + WARM_NEW_TOKENS;
                let mut task = GenerationTask::new(id, PROMPT).with_max_tokens(max_tokens);
                task.resume_token_ids = Some(resume);
                task
            }
            Continuation::Text => {
                GenerationTask::new(id, format!("{PROMPT}{}{TEXT_CONTINUATION}", reference.text))
                    .with_max_tokens(WARM_NEW_TOKENS)
            }
        }
    }

    fn assert_cold(engine: &str, what: &str, warm: &[u64]) {
        assert!(
            warm.is_empty(),
            "{engine}: {what} must be a cold turn, but the head warm-resumed it \
             (warm_prefix {warm:?})"
        );
    }

    fn assert_warm(engine: &str, what: &str, warm: &[u64], continuation: &Continuation) {
        let hint = match continuation {
            Continuation::ResumeIds => {
                "the head did not take the capture: is get_state_blob/set_state_blob available on \
                 this OpenVINO build, and was the binary built with kv_coord?"
            }
            Continuation::Text => {
                "the head did not take the capture. This turn is a text continuation: if the \
                 tokenizer does not re-encode the reply to the ids it generated, the capture key \
                 is not a prefix of this turn (a limit of this test, not a product bug): check \
                 the `take_warm_miss` INFO event in the log. A dist_spec WARN 'restored target \
                 KV is deeper than the cache key' or 'draft/target KV depth out of range' means \
                 the capture of the previous turn was not resumable (a product bug)"
            }
        };
        assert!(
            warm.len() == 1 && warm[0] > 0,
            "{engine}: {what} must warm-resume from the previous turn's KV, got warm_prefix \
             {warm:?}: {hint}"
        );
    }

    /// A Llama-3.1 Instruct chat turn written out in full: dist_spec feeds
    /// `task.prompt` to the tokenizer as is (no chat template), and the
    /// tokenizer splits the special tokens out of the text. The instruct
    /// model ends such an answer with `<|eot_id|>`, an EOS id in its
    /// `generation_config.json`.
    const EOS_PROMPT: &str = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n\
        What is the capital of France? Answer with one word.<|eot_id|>\
        <|start_header_id|>assistant<|end_header_id|>\n\n";
    /// Appended after the EOS turn's reply: the next user turn.
    const EOS_CONTINUATION: &str = "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n\
        And of Italy? Answer with one word.<|eot_id|>\
        <|start_header_id|>assistant<|end_header_id|>\n\n";
    /// Generous: the one-word answer must end on EOS well before it.
    const EOS_MAX_TOKENS: u32 = 48;
    /// The first-token-finish turn's prompt (`max_tokens` 1) and continuation.
    const FIRST_TOKEN_PROMPT: &str = "The capital of Germany is Berlin. The capital of Austria is";
    const FIRST_TOKEN_CONTINUATION: &str = " Vienna. The capital of Hungary is";
    /// Budget of the continuation turns of both phases.
    const CONTINUATION_MAX_TOKENS: u32 = 16;

    /// The capture of a turn that ended on EOS, or on its first token, must be
    /// warm-resumable (dist_spec). Per phase:
    /// 1. the finishing turn runs cold (no cached key is a prefix of its prompt)
    ///    and is checked to have finished the intended way;
    /// 2. a continuation (its prompt + its reply + more) must warm-resume, with
    ///    neither of `COLD_RESUME_WARNINGS`;
    /// 3. the same continuation again is cold (the warm turn took the capture,
    ///    and its own capture is longer than the prompt) and must equal the warm
    ///    reply byte for byte.
    async fn prove_finish_paths(engine: &str, head: &Arc<Runner>, warm_event: &str, ids: Ids) {
        // ---- EOS finish ----
        let eos = turn_full(
            engine,
            head,
            GenerationTask::new(format!("{engine}-eos-finish"), EOS_PROMPT)
                .with_max_tokens(EOS_MAX_TOKENS),
            warm_event,
            ids,
        )
        .await;
        assert_cold(engine, "the EOS-finish turn", &eos.warm);
        assert!(
            eos.tokens > 0 && eos.tokens < EOS_MAX_TOKENS,
            "{engine}: the EOS-finish turn must end on EOS before max_tokens {EOS_MAX_TOKENS}, \
             but generated {} tokens ({:?}). It needs an instruct model whose \
             generation_config.json lists <|eot_id|> as EOS (e.g. Llama-3.1-8B-Instruct)",
            eos.tokens,
            eos.reply.text
        );
        // dist_spec has no finish_reason; below max_tokens its only other finish is EOS.
        eprintln!(
            "{engine}: EOS-finish turn ended on EOS after {} tokens (< max {EOS_MAX_TOKENS}): {:?}",
            eos.tokens, eos.reply.text
        );
        let eos_next = format!("{EOS_PROMPT}{}{EOS_CONTINUATION}", eos.reply.text);
        prove_continuation(engine, head, warm_event, ids, "EOS finish", &eos_next).await;

        // ---- First-token finish ----
        let first = turn_full(
            engine,
            head,
            GenerationTask::new(format!("{engine}-first-token-finish"), FIRST_TOKEN_PROMPT)
                .with_max_tokens(1),
            warm_event,
            ids,
        )
        .await;
        assert_cold(engine, "the first-token-finish turn", &first.warm);
        assert_eq!(
            first.tokens, 1,
            "{engine}: the max_tokens=1 turn must generate exactly one token: {:?}",
            first.reply.text
        );
        eprintln!(
            "{engine}: first-token-finish turn (max_tokens 1): {:?}",
            first.reply.text
        );
        let first_next = format!(
            "{FIRST_TOKEN_PROMPT}{}{FIRST_TOKEN_CONTINUATION}",
            first.reply.text
        );
        prove_continuation(
            engine,
            head,
            warm_event,
            ids,
            "first-token finish",
            &first_next,
        )
        .await;

        eprintln!(
            "PASS: {engine} turns that finish on EOS and on their first token leave a \
             warm-resumable capture"
        );
    }

    /// Steps 2 and 3 of `prove_finish_paths` for one phase.
    async fn prove_continuation(
        engine: &str,
        head: &Arc<Runner>,
        warm_event: &str,
        ids: Ids,
        phase: &str,
        prompt: &str,
    ) {
        let tag = phase.replace(' ', "-");
        let warm = turn_full(
            engine,
            head,
            GenerationTask::new(format!("{engine}-{tag}-warm"), prompt)
                .with_max_tokens(CONTINUATION_MAX_TOKENS),
            warm_event,
            ids,
        )
        .await;
        assert!(
            warm.cold_warnings.is_empty(),
            "{engine}: after a {phase}, the capture was not resumable: {:?}",
            warm.cold_warnings
        );
        assert_warm(
            engine,
            &format!("the turn after a {phase}"),
            &warm.warm,
            &Continuation::Text,
        );
        eprintln!(
            "{engine}: turn after a {phase} warm-resumed (warm_prefix {}): {:?}",
            warm.warm[0], warm.reply.text
        );
        let cold = turn_full(
            engine,
            head,
            GenerationTask::new(format!("{engine}-{tag}-cold"), prompt)
                .with_max_tokens(CONTINUATION_MAX_TOKENS),
            warm_event,
            ids,
        )
        .await;
        assert_cold(
            engine,
            &format!("the cold re-run of the turn after a {phase}"),
            &cold.warm,
        );
        assert_eq!(
            warm.reply, cold.reply,
            "{engine}: the warm turn after a {phase} differs from the same prompt run cold"
        );
        eprintln!("{engine}: turn after a {phase}: warm and cold replies match byte for byte");
    }

    pub async fn prove_warm_restore_rebuild(case: Case<'_>) {
        let Case {
            engine,
            model_id,
            head,
            tail,
            continuation,
            warm_event,
            finish_phases,
            ids,
        } = case;
        // One test at a time: the event log is global, and a parallel test's
        // `clear()` would wipe this one's warm-resume event.
        let _serial = serial().lock().await;
        // Install the recorder before anything logs.
        let _ = events();

        let (head, head_counts) = counted(head);
        let (tail, tail_counts) = counted(tail);
        let mut teardown = TeardownOnPanic::new(&[&head, &tail], 1);

        // 1. Tail and its relay first, then the head.
        let (head_end, tail_end, pump) = hop();
        teardown.watch(0, &pump);
        start_stage(
            engine,
            "tail (stage 1)",
            &tail,
            StreamLinks::pipeline(Some(tail_end), None),
            shard(model_id, false, true),
            START_TIMEOUT,
        )
        .await;
        let relay = spawn_relay(&tail);
        start_stage(
            engine,
            "head (stage 0)",
            &head,
            StreamLinks::pipeline(None, Some(head_end)),
            shard(model_id, true, false),
            START_TIMEOUT,
        )
        .await;
        eprintln!("{engine}: started: stage 0 and stage 1 over injected duplex streams");

        // 2. Turn A: the cold reference, before any restore.
        let (reference, warm) = turn(
            engine,
            &head,
            cold_task(format!("{engine}-warm-a")),
            warm_event,
            ids,
        )
        .await;
        assert_cold(engine, "turn A (first request)", &warm);
        assert!(
            !reference.ids.is_empty(),
            "{engine}: turn A produced no tokens"
        );
        eprintln!(
            "{engine}: turn A (cold reference): {} tokens: {:?}",
            reference.ids.len(),
            reference.text
        );

        // 3. Turn B: resumes warm from A's capture.
        let (warm_b, warm) = turn(
            engine,
            &head,
            warm_task(format!("{engine}-warm-b"), &continuation, &reference),
            warm_event,
            ids,
        )
        .await;
        assert_warm(engine, "turn B", &warm, &continuation);
        eprintln!(
            "{engine}: turn B warm-resumed (warm_prefix {}): {:?}",
            warm[0], warm_b.text
        );

        // 4. Turn C: a fresh cold session on the same head, first cold clear
        //    after B's restore. Must equal the pre-restore reference.
        let (cold_c, warm) = turn(
            engine,
            &head,
            cold_task(format!("{engine}-warm-c")),
            warm_event,
            ids,
        )
        .await;
        assert_cold(engine, "turn C", &warm);
        assert_eq!(
            cold_c, reference,
            "{engine}: the cold turn after a warm restore differs from the cold reference \
             (restore residue survived the cold clear)"
        );
        eprintln!("{engine}: turn C (cold after restore) matches turn A byte for byte");

        // 5. Turn D: the same warm turn again, off C's capture.
        let (warm_d, warm) = turn(
            engine,
            &head,
            warm_task(format!("{engine}-warm-d"), &continuation, &reference),
            warm_event,
            ids,
        )
        .await;
        assert_warm(engine, "turn D", &warm, &continuation);
        assert_eq!(
            warm_d, warm_b,
            "{engine}: turn D (warm off turn C's KV) differs from turn B (warm off turn A's KV)"
        );
        eprintln!("{engine}: turn D warm-resumed and matches turn B byte for byte");

        // 6. Kill the link and re-attach both stages (same engines), then a
        //    cold turn: the first cold clear after D's restore, across a
        //    re-attach.
        kill(pump).await;
        let (head_end, tail_end, pump) = hop();
        teardown.watch(0, &pump);
        tail.reattach(StreamLinks::pipeline(Some(tail_end), None))
            .await
            .unwrap_or_else(|e| panic!("{engine}: re-attach tail: {e}"));
        head.reattach(StreamLinks::pipeline(None, Some(head_end)))
            .await
            .unwrap_or_else(|e| panic!("{engine}: re-attach head: {e}"));
        eprintln!("{engine}: re-attach after turn D: ok");

        let (cold_e, warm) = turn(
            engine,
            &head,
            cold_task(format!("{engine}-warm-e")),
            warm_event,
            ids,
        )
        .await;
        assert_cold(engine, "turn E", &warm);
        assert_eq!(
            cold_e, reference,
            "{engine}: the cold turn after a warm restore and a re-attach differs from the cold \
             reference"
        );
        eprintln!("{engine}: turn E (cold after restore + re-attach) matches turn A byte for byte");

        if finish_phases {
            prove_finish_paths(engine, &head, warm_event, ids).await;
        }

        for (name, counts) in [("head", &head_counts), ("tail", &tail_counts)] {
            assert_eq!(counts.builds(), 1, "{engine}: {name} was rebuilt");
            assert_eq!(counts.reattaches(), 1, "{engine}: {name} re-attach count");
        }
        assert_not_failed(engine, "head", &head);
        assert_not_failed(engine, "tail", &tail);

        // Shut down: close our ends first, then both runners (mandatory in
        // stream mode; it wakes a parked relay).
        kill(pump).await;
        tail.close();
        head.close();
        let exit = tokio::time::timeout(Duration::from_secs(60), relay)
            .await
            .unwrap_or_else(|_| panic!("{engine}: relay loop did not exit after close"))
            .expect("relay thread");
        assert_eq!(exit, RelayExit::SlotEmpty, "{engine}: relay exit");
        eprintln!(
            "PASS: {engine} cold turns after a warm restore (and after a re-attach) match the \
             cold reference"
        );
    }
}
