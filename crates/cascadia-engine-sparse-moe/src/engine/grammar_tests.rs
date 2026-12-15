//! Structured output on the pipeline engine: the one-task path and
//! multi-stream decode, on a single stage and across stages, driven by a fake
//! runner whose logits favour tokens the schema forbids.

use super::*;
use crate::constrained::test_env::{self, EOS, VOCAB, WEATHER};
use crate::constrained::GrammarSlot;

/// Favoured order: a control byte (never valid JSON), EOS, `}`, `"`, `x`.
fn preferences(width: usize) -> Vec<f32> {
    let mut l = vec![0.0f32; width];
    let mut set = |i: usize, v: f32| {
        if i < width {
            l[i] = v;
        }
    };
    set(0x01, 20.0);
    set(EOS as usize, 10.0);
    set(usize::from(b'}'), 6.0);
    set(usize::from(b'"'), 5.0);
    set(usize::from(b'x'), 4.0);
    l
}

/// A `StagedRunner` with fixed logits and per-slot positions for streams.
struct JsonStub {
    width: usize,
    slots: Vec<Option<usize>>,
    batched: bool,
    /// A KV-prefix cache with prompt-end saves (qwen4's single-stage shape):
    /// each cached key remembers how many positions the runner held.
    prefix: bool,
    held: usize,
    cached: HashMap<u64, usize>,
    /// Positions forwarded one by one since the last reset or restore.
    forwarded: Vec<usize>,
}

impl JsonStub {
    fn new() -> Self {
        Self {
            width: VOCAB,
            slots: Vec::new(),
            batched: false,
            prefix: false,
            held: 0,
            cached: HashMap::new(),
            forwarded: Vec::new(),
        }
    }

    /// Prefills a prompt as one batch (`ForwardBatchPrefill` on a pipeline).
    fn batched() -> Self {
        Self {
            batched: true,
            ..Self::new()
        }
    }
}

impl StagedRunner for JsonStub {
    fn arch_name(&self) -> &'static str {
        "json-stub"
    }
    fn hidden_size(&self) -> usize {
        4
    }
    fn max_seq(&self) -> usize {
        4096
    }
    fn eos_token_ids(&self) -> &[u32] {
        &[EOS]
    }
    fn reset(&mut self) {
        self.held = 0;
        self.forwarded.clear();
    }
    fn embed_token(&self, token: u32) -> Vec<f32> {
        vec![token as f32; 4]
    }
    fn forward_layers(&mut self, hidden: Vec<f32>, pos: usize, _token: Option<u32>) -> Vec<f32> {
        self.held = pos + 1;
        self.forwarded.push(pos);
        hidden
    }
    fn prefix_cache_enabled(&self) -> bool {
        self.prefix
    }
    fn save_prompt_end_prefix(&self) -> bool {
        self.prefix
    }
    fn restore_prefix(&mut self, key: u64) -> Option<usize> {
        let held = *self.cached.get(&key)?;
        self.held = held;
        self.forwarded.clear();
        Some(held)
    }
    fn cache_prefix(&mut self, key: u64) {
        self.cached.insert(key, self.held);
    }
    fn head_logits(&self, _hidden: &[f32]) -> Vec<f32> {
        preferences(self.width)
    }
    fn supports_batched_prefill(&self) -> bool {
        self.batched
    }
    fn stream_capacity(&self) -> usize {
        self.slots.len()
    }
    fn configure_streams(&mut self, n: usize) -> bool {
        self.slots = vec![None; n];
        true
    }
    fn open_stream(&mut self) -> Option<usize> {
        let i = self.slots.iter().position(Option::is_none)?;
        self.slots[i] = Some(0);
        Some(i)
    }
    fn open_stream_at(&mut self, slot: usize) -> bool {
        match self.slots.get_mut(slot) {
            Some(s) => {
                *s = Some(0);
                true
            }
            None => false,
        }
    }
    fn close_stream(&mut self, slot: usize) {
        if let Some(s) = self.slots.get_mut(slot) {
            *s = None;
        }
    }
    fn stream_pos(&self, slot: usize) -> Option<usize> {
        self.slots.get(slot).copied().flatten()
    }
    fn prefill_stream(&mut self, slot: usize, hidden: Vec<f32>, rows: usize) -> Vec<f32> {
        if let Some(Some(p)) = self.slots.get_mut(slot) {
            *p += rows;
        }
        hidden
    }
    fn decode_streams(&mut self, hidden: Vec<f32>, slots: &[usize]) -> Vec<f32> {
        for &s in slots {
            if let Some(Some(p)) = self.slots.get_mut(s) {
                *p += 1;
            }
        }
        hidden
    }
}

struct Rig {
    // Keeps the handle the engine holds alive.
    _rt: tokio::runtime::Runtime,
    eng: PipelineEngine<JsonStub>,
}

fn rig(runner: JsonStub, total: u32, streams: usize) -> Rig {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let mut eng = PipelineEngine::new(
        runner,
        Some(test_env::tokenizer()),
        StageTransport {
            upstream: None,
            downstream: None,
        },
        rt.handle().clone(),
        0,
        total,
        None,
    );
    eng.set_grammar_slot(GrammarSlot::from_factory(test_env::factory()));
    if streams > 0 {
        assert_eq!(eng.enable_streams(streams), streams);
    }
    Rig { _rt: rt, eng }
}

fn json_task(id: &str, max_tokens: u32) -> GenerationTask {
    let mut t = GenerationTask::new(id, "hi").with_max_tokens(max_tokens);
    t.grammar = Some(test_env::spec(WEATHER));
    t
}

fn plain_task(id: &str, max_tokens: u32) -> GenerationTask {
    GenerationTask::new(id, "hi").with_max_tokens(max_tokens)
}

/// What one task produced: its token ids, text and final chunk.
#[derive(Debug, Default)]
struct Outcome {
    tokens: Vec<u32>,
    text: String,
    last: Option<Chunk>,
}

/// Steps until every task in `ids` has its final chunk.
fn drive(eng: &mut PipelineEngine<JsonStub>, ids: &[&str]) -> HashMap<String, Outcome> {
    let mut out: HashMap<String, Outcome> = HashMap::new();
    for _ in 0..10_000 {
        if ids
            .iter()
            .all(|id| out.get(*id).is_some_and(|o| o.last.is_some()))
        {
            return out;
        }
        for (id, c) in eng.step().unwrap() {
            let o = out.entry(id).or_default();
            o.tokens.extend(c.token_ids.iter().map(|&t| t as u32));
            o.text.push_str(&c.text);
            if c.is_final {
                o.last = Some(c);
            }
        }
    }
    panic!("tasks did not finish: {out:?}");
}

/// Every token was allowed when it was picked, and the grammar finished.
fn assert_schema_valid(o: &Outcome) {
    let mut gm = test_env::mask(WEATHER);
    for &t in &o.tokens {
        assert!(gm.allowed(t), "token {t} was not allowed: {:?}", o.tokens);
        gm.accept(t).unwrap();
    }
    assert!(gm.finished(), "grammar not finished: {:?}", o.text);
    let v: serde_json::Value = serde_json::from_str(&o.text).expect("output parses");
    assert!(v["city"].is_string(), "{v}");
    assert!(
        ["sunny", "cloudy", "rainy"].contains(&v["conditions"].as_str().unwrap()),
        "{v}"
    );
}

fn final_chunk(o: &Outcome) -> &Chunk {
    o.last.as_ref().unwrap()
}

#[test]
fn single_stage_json_task_produces_schema_valid_json_and_stops() {
    let mut r = rig(JsonStub::new(), 1, 0);
    r.eng.submit(json_task("j", 400)).unwrap();
    let out = drive(&mut r.eng, &["j"]);
    let j = &out["j"];
    assert_schema_valid(j);
    assert_eq!(final_chunk(j).error, None);
    assert_eq!(final_chunk(j).finish_reason, Some(FinishReason::Stop));
}

#[test]
fn single_stage_json_task_finishing_at_exactly_max_tokens_is_stop() {
    let mut r = rig(JsonStub::new(), 1, 0);
    r.eng.submit(json_task("a", 400)).unwrap();
    let n = drive(&mut r.eng, &["a"])["a"].tokens.len() as u32;
    r.eng.submit(json_task("b", n)).unwrap();
    let out = drive(&mut r.eng, &["b"]);
    assert_eq!(out["b"].tokens.len() as u32, n);
    assert_schema_valid(&out["b"]);
    assert_eq!(
        final_chunk(&out["b"]).finish_reason,
        Some(FinishReason::Stop)
    );
}

/// One machine with the KV-prefix cache on: a JSON task whose prompt starts
/// with an earlier prompt restores that prompt's state and prefills only the
/// rest, and its answer is the same schema-valid JSON a cold run gives.
#[test]
fn single_stage_json_task_reuses_a_cached_prompt_prefix() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let mut runner = JsonStub::new();
    runner.prefix = true;
    let mut eng = PipelineEngine::new(
        runner,
        Some(test_env::tokenizer()),
        StageTransport {
            upstream: None,
            downstream: None,
        },
        rt.handle().clone(),
        0,
        1,
        Some(4),
    );
    eng.set_grammar_slot(GrammarSlot::from_factory(test_env::factory()));
    let follow_up = |id: &str| {
        let mut t = GenerationTask::new(id, "hi there").with_max_tokens(400);
        t.grammar = Some(test_env::spec(WEATHER));
        t
    };
    eng.submit(json_task("a", 400)).unwrap();
    assert_schema_valid(&drive(&mut eng, &["a"])["a"]);
    let prompt_len = test_env::tokenizer()
        .encode("hi", true)
        .unwrap()
        .get_ids()
        .len();

    eng.submit(follow_up("b")).unwrap();
    let out = drive(&mut eng, &["b"]);
    assert_eq!(
        eng.runner.forwarded.first(),
        Some(&prompt_len),
        "the follow-up must prefill from the end of the cached prompt"
    );
    assert_schema_valid(&out["b"]);
    assert_eq!(
        final_chunk(&out["b"]).finish_reason,
        Some(FinishReason::Stop)
    );
    let mut indexed: Vec<u64> = eng.prefix_index.iter().map(|(_, k)| *k).collect();
    let mut held: Vec<u64> = eng.runner.cached.keys().copied().collect();
    indexed.sort_unstable();
    held.sort_unstable();
    assert_eq!(indexed, held, "index and runner cache in lockstep");

    let mut cold = rig(JsonStub::new(), 1, 0);
    cold.eng.submit(follow_up("b")).unwrap();
    assert_eq!(out["b"].tokens, drive(&mut cold.eng, &["b"])["b"].tokens);
}

#[test]
fn single_stage_json_task_cut_short_is_length_with_a_valid_prefix() {
    let mut r = rig(JsonStub::new(), 1, 0);
    r.eng.submit(json_task("j", 5)).unwrap();
    let out = drive(&mut r.eng, &["j"]);
    let j = &out["j"];
    assert_eq!(j.tokens.len(), 5);
    let mut gm = test_env::mask(WEATHER);
    for &t in &j.tokens {
        gm.accept(t).unwrap();
    }
    assert_eq!(final_chunk(j).finish_reason, Some(FinishReason::Length));
}

#[test]
fn single_stage_json_task_with_sampling_stays_inside_the_schema() {
    let mut r = rig(JsonStub::new(), 1, 0);
    for seed in 1..=8u64 {
        let id = format!("s{seed}");
        let mut t = json_task(&id, 4000);
        t.temperature = 1.0;
        t.sampling.seed = Some(seed);
        r.eng.submit(t).unwrap();
        let out = drive(&mut r.eng, &[id.as_str()]);
        assert_schema_valid(&out[&id]);
    }
}

#[test]
fn single_stage_plain_task_is_unchanged() {
    let mut r = rig(JsonStub::new(), 1, 0);
    r.eng.submit(plain_task("p", 24)).unwrap();
    let out = drive(&mut r.eng, &["p"]);
    let mut direct = JsonStub::new();
    let cfg = sampling_from_task(&plain_task("p", 24));
    let (want, _, _) = direct.generate_reason_timed(&[b'h'.into(), b'i'.into()], 24, &cfg);
    assert_eq!(out["p"].tokens, want);
    // The unconstrained favourite is the control byte the grammar forbids.
    assert_eq!(want[0], 0x01);
}

#[test]
fn grammar_dead_end_is_an_error_chunk_not_output() {
    // A head row too short to hold `{`: nothing the grammar allows exists.
    let mut runner = JsonStub::new();
    runner.width = usize::from(b'{');
    let mut r = rig(runner, 1, 0);
    r.eng.submit(json_task("j", 16)).unwrap();
    let out = drive(&mut r.eng, &["j"]);
    assert!(out["j"].tokens.is_empty(), "{:?}", out["j"]);
    assert!(final_chunk(&out["j"]).error.is_some());
}

#[test]
fn streams_mix_json_and_plain_tasks() {
    let mut alone = rig(JsonStub::new(), 1, 2);
    alone.eng.submit(plain_task("p", 30)).unwrap();
    let want = drive(&mut alone.eng, &["p"]).remove("p").unwrap();

    let mut r = rig(JsonStub::new(), 1, 2);
    r.eng.submit(json_task("j", 400)).unwrap();
    r.eng.submit(plain_task("p", 30)).unwrap();
    let out = drive(&mut r.eng, &["j", "p"]);
    assert_schema_valid(&out["j"]);
    assert_eq!(
        final_chunk(&out["j"]).finish_reason,
        Some(FinishReason::Stop)
    );
    assert_eq!(out["p"].tokens, want.tokens, "plain stream changed");
    assert_eq!(out["p"].text, want.text);
    assert_eq!(
        final_chunk(&out["p"]).finish_reason,
        final_chunk(&want).finish_reason
    );
}

#[test]
fn stream_json_task_finishing_at_exactly_max_tokens_is_stop() {
    let mut r = rig(JsonStub::new(), 1, 2);
    r.eng.submit(json_task("a", 400)).unwrap();
    let n = drive(&mut r.eng, &["a"])["a"].tokens.len() as u32;
    r.eng.submit(json_task("b", n)).unwrap();
    r.eng.submit(plain_task("p", 8)).unwrap();
    let out = drive(&mut r.eng, &["b", "p"]);
    assert_eq!(out["b"].tokens.len() as u32, n);
    assert_schema_valid(&out["b"]);
    assert_eq!(
        final_chunk(&out["b"]).finish_reason,
        Some(FinishReason::Stop)
    );
    assert_eq!(
        final_chunk(&out["p"]).finish_reason,
        Some(FinishReason::Length)
    );
}

#[test]
fn stream_dead_end_fails_only_that_stream() {
    let mut runner = JsonStub::new();
    runner.width = usize::from(b'{');
    let mut r = rig(runner, 1, 2);
    r.eng.submit(json_task("j", 16)).unwrap();
    r.eng.submit(plain_task("p", 6)).unwrap();
    let out = drive(&mut r.eng, &["j", "p"]);
    assert!(out["j"].tokens.is_empty());
    assert!(final_chunk(&out["j"]).error.is_some());
    assert_eq!(final_chunk(&out["p"]).error, None);
    assert_eq!(out["p"].tokens.len(), 6);
}

#[test]
fn submit_rejects_an_unbuildable_schema_with_invalid_config() {
    let mut r = rig(JsonStub::new(), 1, 0);
    let mut t = json_task("j", 8);
    t.grammar = Some(test_env::spec(r#"{"type":42}"#));
    assert!(matches!(
        r.eng.submit(t),
        Err(EngineError::InvalidConfig(_))
    ));
    assert!(r.eng.pending.is_empty());
}

#[test]
fn submit_without_a_factory_is_invalid_config() {
    let mut r = rig(JsonStub::new(), 1, 0);
    r.eng.set_grammar_slot(GrammarSlot::default());
    assert!(matches!(
        r.eng.submit(json_task("j", 8)),
        Err(EngineError::InvalidConfig(m)) if m.starts_with("structured output is not available for this model")
    ));
    r.eng.submit(plain_task("p", 8)).unwrap();
}

#[test]
fn submit_queues_json_on_a_multi_stage_pipeline() {
    let mut r = rig(JsonStub::new(), 2, 0);
    r.eng.submit(json_task("j", 8)).unwrap();
    assert_eq!(r.eng.pending.len(), 1);
    assert_eq!(r.eng.grammars.len(), 1);
}

#[test]
fn cancel_drops_the_compiled_grammar() {
    let mut r = rig(JsonStub::new(), 1, 0);
    r.eng.submit(json_task("j", 8)).unwrap();
    r.eng.cancel(&"j".to_string());
    assert!(r.eng.grammars.is_empty());
}

#[test]
fn speculative_decoding_is_skipped_for_grammar_tasks() {
    assert!(use_spec_decode(Some(4), 0.0, false));
    assert!(!use_spec_decode(Some(4), 0.0, true));
    assert!(!use_spec_decode(Some(4), 0.7, false));
    assert!(!use_spec_decode(None, 0.0, false));
}

#[test]
fn a_finished_grammar_at_the_cap_is_stop() {
    assert_eq!(finish_reason_for(8, 8, true), FinishReason::Stop);
    assert_eq!(finish_reason_for(8, 8, false), FinishReason::Length);
    assert_eq!(finish_reason_for(3, 8, false), FinishReason::Stop);
}

fn resumed_json_task(id: &str) -> GenerationTask {
    let mut t = json_task(id, 64);
    t.resume_token_ids = Some(br#"{"city": "P"#.iter().map(|&b| i32::from(b)).collect());
    t
}

fn assert_resume_declined(o: &Outcome) {
    assert!(o.tokens.is_empty(), "{o:?}");
    let reason = final_chunk(o).error.as_deref().expect("error chunk");
    assert!(reason.starts_with("resume_unsupported:"), "{reason}");
}

#[test]
fn single_stage_declines_a_resumed_json_task() {
    let mut r = rig(JsonStub::new(), 1, 0);
    r.eng.submit(resumed_json_task("j")).unwrap();
    assert_resume_declined(&drive(&mut r.eng, &["j"])["j"]);
    assert!(r.eng.grammars.is_empty());
}

#[test]
fn streams_decline_a_resumed_json_task() {
    let mut r = rig(JsonStub::new(), 1, 2);
    r.eng.submit(resumed_json_task("j")).unwrap();
    assert_resume_declined(&drive(&mut r.eng, &["j"])["j"]);
    assert!(r.eng.grammars.is_empty());
}

#[test]
fn a_resumed_plain_task_keeps_todays_behaviour() {
    for streams in [0, 2] {
        let mut r = rig(JsonStub::new(), 1, streams);
        let mut t = plain_task("p", 6);
        t.resume_token_ids = Some(vec![65]);
        r.eng.submit(t).unwrap();
        let out = drive(&mut r.eng, &["p"]);
        assert_eq!(final_chunk(&out["p"]).error, None, "streams={streams}");
        assert_eq!(out["p"].tokens.len(), 6);
    }
}

#[test]
fn early_returns_do_not_leak_the_compiled_grammar() {
    for streams in [0, 2] {
        let mut r = rig(JsonStub::new(), 1, streams);
        let mut t = json_task("e", 8);
        t.prompt = String::new();
        r.eng.submit(t).unwrap();
        drive(&mut r.eng, &["e"]);
        assert!(r.eng.grammars.is_empty(), "streams={streams}");
    }
}

// ---- multi-stage: the mask on the stage wire --------------------------------

use crate::constrained::UPGRADE_EVERY_STAGE;
use cascadia_transport::{ActivationClient, ActivationServer};

/// Rank 0 of a pipeline whose other ranks run on their own threads over
/// loopback links. The head is dropped first, which closes the links and
/// lets the workers exit.
struct Chain {
    head: PipelineEngine<JsonStub>,
    rt: tokio::runtime::Runtime,
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap()
}

type Link = (
    Arc<TokioMutex<ActivationServer>>,
    Arc<TokioMutex<ActivationClient>>,
);

/// `n` loopback links: `(server side, client side)`.
fn links(rt: &tokio::runtime::Runtime, n: usize) -> Vec<Link> {
    rt.block_on(async {
        let mut out = Vec::new();
        for _ in 0..n {
            let mut srv = ActivationServer::new("127.0.0.1", 0);
            srv.start().await.unwrap();
            let port = srv.port();
            let srv = Arc::new(TokioMutex::new(srv));
            let s = srv.clone();
            let accept = tokio::spawn(async move { s.lock().await.accept().await.unwrap() });
            let mut cli = ActivationClient::new("127.0.0.1", port);
            cli.connect_with_timeout(Duration::from_secs(5))
                .await
                .unwrap();
            accept.await.unwrap();
            out.push((srv, Arc::new(TokioMutex::new(cli))));
        }
        out
    })
}

fn head_engine(
    rt: &tokio::runtime::Runtime,
    runner: JsonStub,
    down: Arc<TokioMutex<ActivationClient>>,
    ranks: u32,
    streams: usize,
) -> PipelineEngine<JsonStub> {
    let mut head = PipelineEngine::new(
        runner,
        Some(test_env::tokenizer()),
        StageTransport {
            upstream: None,
            downstream: Some(down),
        },
        rt.handle().clone(),
        0,
        ranks,
        None,
    );
    head.set_grammar_slot(GrammarSlot::from_factory(test_env::factory()));
    if streams > 0 {
        assert_eq!(head.enable_streams(streams), streams);
    }
    head
}

fn chain(ranks: u32, streams: usize, make: fn() -> JsonStub) -> Chain {
    let rt = runtime();
    let mut l = links(&rt, ranks as usize - 1);
    let head = head_engine(&rt, make(), l[0].1.clone(), ranks, streams);
    for r in 1..ranks as usize {
        let up = l[r - 1].0.clone();
        let down = l.get(r).map(|x| x.1.clone());
        let mut w = PipelineEngine::new(
            make(),
            None,
            StageTransport {
                upstream: Some(up),
                downstream: down,
            },
            rt.handle().clone(),
            r as u32,
            ranks,
            None,
        );
        if streams > 0 {
            assert_eq!(w.enable_streams(streams), streams);
        }
        std::thread::spawn(move || while w.step().is_ok() {});
    }
    l.clear();
    Chain { head, rt }
}

#[test]
fn json_task_is_enforced_through_a_three_stage_chain() {
    for make in [JsonStub::new as fn() -> JsonStub, JsonStub::batched] {
        let mut c = chain(3, 0, make);
        c.head.submit(json_task("j", 400)).unwrap();
        let out = drive(&mut c.head, &["j"]);
        assert_schema_valid(&out["j"]);
        assert_eq!(
            final_chunk(&out["j"]).finish_reason,
            Some(FinishReason::Stop)
        );
        assert!(!c.head.stage_masks.latch.is_set());
        // A plain task on the same chain afterwards is unchanged.
        let mut alone = rig(make(), 1, 0);
        alone.eng.submit(plain_task("p", 12)).unwrap();
        let want = drive(&mut alone.eng, &["p"]).remove("p").unwrap();
        c.head.submit(plain_task("p", 12)).unwrap();
        let got = drive(&mut c.head, &["p"]).remove("p").unwrap();
        assert_eq!(got.tokens, want.tokens);
        assert_eq!(final_chunk(&got).error, None);
        let _ = &c.rt;
    }
}

#[test]
fn json_and_plain_streams_share_batches_across_stages() {
    let mut alone = rig(JsonStub::new(), 1, 3);
    alone.eng.submit(plain_task("p", 30)).unwrap();
    let want = drive(&mut alone.eng, &["p"]).remove("p").unwrap();

    let mut c = chain(3, 3, JsonStub::new);
    c.head.submit(json_task("j", 400)).unwrap();
    c.head.submit(plain_task("p", 30)).unwrap();
    // A prompt longer than one prefill window: its final window is masked.
    let mut long = json_task("l", 400);
    long.prompt = "x".repeat(300);
    c.head.submit(long).unwrap();
    let out = drive(&mut c.head, &["j", "p", "l"]);
    for id in ["j", "l"] {
        assert_schema_valid(&out[id]);
        assert_eq!(
            final_chunk(&out[id]).finish_reason,
            Some(FinishReason::Stop),
            "{id}"
        );
    }
    assert_eq!(out["p"].tokens, want.tokens, "plain stream changed");
    assert_eq!(final_chunk(&out["p"]).error, None);
    assert!(!c.head.stage_masks.latch.is_set());
}

/// A last stage that reads frames with this build's decoders but answers a
/// masked step with a plain `Token`, as a stage that does not acknowledge
/// masks would. Counts the masked frames it saw.
fn plain_answering_tail(
    rt: &tokio::runtime::Runtime,
    srv: Arc<TokioMutex<ActivationServer>>,
    masked: Arc<std::sync::atomic::AtomicUsize>,
) {
    let handle = rt.handle().clone();
    std::thread::spawn(move || {
        handle.block_on(async move {
            loop {
                match crate::dist::recv_kind_server(&srv).await {
                    Ok(Some(FrameKind::Reset)) => {}
                    Ok(Some(FrameKind::Forward | FrameKind::ForwardNoSample)) => {
                        let (_, _, _, step) = crate::dist::recv_forward_step_body_server(&srv)
                            .await
                            .unwrap();
                        if step.is_masked() {
                            masked.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        }
                        send_token_upstream(&srv, i64::from(b'a')).await.unwrap();
                    }
                    _ => return,
                }
            }
        })
    });
}

#[test]
fn an_unacknowledged_masked_step_fails_the_task_and_latches() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let masked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    plain_answering_tail(&rt, l[0].0.clone(), masked.clone());
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 0);

    head.submit(json_task("j1", 32)).unwrap();
    let out = drive(&mut head, &["j1"]);
    assert!(out["j1"].tokens.is_empty(), "no unmasked token is emitted");
    let first = final_chunk(&out["j1"]).error.clone().expect("error chunk");
    assert!(first.contains("likely cause"), "{first}");
    assert!(first.ends_with(UPGRADE_EVERY_STAGE), "{first}");
    assert!(head.stage_masks.latch.is_set());
    assert_eq!(masked.load(std::sync::atomic::Ordering::SeqCst), 1);

    // Later json tasks fail at once, without a masked frame.
    head.submit(json_task("j2", 32)).unwrap();
    let out = drive(&mut head, &["j2"]);
    assert_eq!(
        final_chunk(&out["j2"]).error.as_deref(),
        Some(UPGRADE_EVERY_STAGE)
    );
    assert_eq!(masked.load(std::sync::atomic::Ordering::SeqCst), 1);

    // Plain tasks keep working.
    head.submit(plain_task("p", 4)).unwrap();
    let out = drive(&mut head, &["p"]);
    assert_eq!(final_chunk(&out["p"]).error, None);
    assert_eq!(out["p"].tokens, vec![u32::from(b'a'); 4]);

    // After the re-probe interval the next json task probes again.
    head.stage_masks
        .latch
        .set_at(Instant::now() - crate::dist::MASK_REPROBE - Duration::from_secs(1));
    head.submit(json_task("j3", 32)).unwrap();
    let out = drive(&mut head, &["j3"]);
    assert!(final_chunk(&out["j3"])
        .error
        .as_deref()
        .is_some_and(|e| e.contains("likely cause")));
    assert_eq!(masked.load(std::sync::atomic::Ordering::SeqCst), 2);
}

/// A stream tail that answers a masked stream frame with a plain
/// `StreamTokens`, and the probe with a plain `Token`.
fn plain_answering_stream_tail(
    rt: &tokio::runtime::Runtime,
    srv: Arc<TokioMutex<ActivationServer>>,
) {
    let handle = rt.handle().clone();
    std::thread::spawn(move || {
        handle.block_on(async move {
            loop {
                match crate::dist::recv_kind_server(&srv).await {
                    Ok(Some(FrameKind::StreamOpen)) => {
                        let (bid, slot, ..) = crate::dist::recv_stream_open_step_body_server(&srv)
                            .await
                            .unwrap();
                        send_stream_tokens_upstream(&srv, bid, &[(slot, i64::from(b'{'))])
                            .await
                            .unwrap();
                    }
                    Ok(Some(FrameKind::StreamClose)) => {
                        crate::dist::recv_stream_close_body_server(&srv)
                            .await
                            .unwrap();
                    }
                    // The probe gets a plain token, unacknowledged, too.
                    Ok(Some(FrameKind::Forward)) => {
                        crate::dist::recv_forward_step_body_server(&srv)
                            .await
                            .unwrap();
                        send_token_upstream(&srv, i64::from(b'a')).await.unwrap();
                    }
                    _ => return,
                }
            }
        })
    });
}

#[test]
fn an_unacknowledged_masked_stream_frame_fails_and_latches() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    plain_answering_stream_tail(&rt, l[0].0.clone());
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 2);
    head.submit(json_task("j", 32)).unwrap();
    let out = drive(&mut head, &["j"]);
    assert!(out["j"].tokens.is_empty());
    let e = final_chunk(&out["j"]).error.clone().expect("error chunk");
    assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{e}");
    assert!(head.stage_masks.latch.is_set());
}

/// With the real reply budgets: a middle stage's masked wait ends before
/// the wait of every stage above it, so its unconfirmed reply reaches rank 0
/// before rank 0 gives up.
#[test]
fn middle_masked_budgets_end_before_the_heads_with_the_real_budgets() {
    for head in [
        decode_reply_deadline(),
        prefill_reply_deadline(),
        PipelineEngine::<JsonStub>::reply_deadline(),
        PipelineEngine::<JsonStub>::reply_deadline_prefill(),
    ] {
        assert!(head > Duration::ZERO);
        for total in 2..=12u32 {
            let mut upstream = head;
            for rank in 1..total {
                let b = crate::dist::mid_mask_budget(head, rank, total);
                assert!(b < upstream, "{head:?} rank {rank}/{total}");
                upstream = b;
            }
        }
    }
    // A middle stage takes the prefill budget only for the first sampled
    // step after a reset (the prompt's last token), which is the step rank 0
    // waits on with the prefill budget; decode steps get the decode budget.
    assert!(decode_reply_deadline() <= prefill_reply_deadline());
}

// ---- mask evidence per link: never a frame an older worker dies on ----------

/// What a fixture last stage received: each frame's kind and whether it
/// carried a mask, and whether it exited.
#[derive(Default)]
struct TailLog {
    frames: std::sync::Mutex<Vec<(FrameKind, bool)>>,
    died: std::sync::atomic::AtomicBool,
    /// Masked frames that carried the repeat marker.
    repeats: std::sync::atomic::AtomicUsize,
    /// Mask-support probes a new stage answered.
    probes: std::sync::atomic::AtomicUsize,
    /// Links a relinking old stage dropped on a frame it can't decode.
    closes: std::sync::atomic::AtomicUsize,
}

impl TailLog {
    fn saw(&self, kind: FrameKind, masked: bool) {
        self.frames.lock().unwrap().push((kind, masked));
    }
    fn frames(&self) -> Vec<(FrameKind, bool)> {
        self.frames.lock().unwrap().clone()
    }
    fn died(&self) -> bool {
        self.died.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn repeats(&self) -> usize {
        self.repeats.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn probes(&self) -> usize {
        self.probes.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn closes(&self) -> usize {
        self.closes.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn masked(&self, kind: FrameKind) -> usize {
        self.frames()
            .iter()
            .filter(|&&(k, m)| k == kind && m)
            .count()
    }
}

/// The lowest token a mask row allows (the fixture's "sampler").
fn first_allowed(words: &[u32]) -> i64 {
    for (w, &bits) in words.iter().enumerate() {
        if bits != 0 {
            return (w * 32 + bits.trailing_zeros() as usize) as i64;
        }
    }
    -1
}

/// A last stage on the wire. `old`: the base build's Pipeline worker, which
/// reads frames with the original decoders, skips a `Forward` it can't
/// decode, and exits (closing its link) on a batched or stream frame it
/// can't decode. Otherwise a stage on this build that answers masked steps
/// with the lowest allowed token.
fn fixture_tail(
    rt: &tokio::runtime::Runtime,
    srv: Arc<TokioMutex<ActivationServer>>,
    old: bool,
) -> Arc<TailLog> {
    fixture_tail_with(rt, srv, old, false)
}

/// [`fixture_tail`]; with `forget` a new stage that answers every repeat
/// marker with the mask-miss token (a stage that lost its mask state).
fn fixture_tail_with(
    rt: &tokio::runtime::Runtime,
    srv: Arc<TokioMutex<ActivationServer>>,
    old: bool,
    forget: bool,
) -> Arc<TailLog> {
    fixture_tail_full(rt, srv, old, forget, None)
}

/// A slow but new stage's answer to its first mask-support probe, held
/// until the test lets it go: the answer lands after the head gave up, with
/// no wall-clock window a loaded machine could stretch.
struct LateProbe {
    release: tokio::sync::oneshot::Receiver<()>,
    sent: std::sync::mpsc::Sender<()>,
}

/// The test's end of a [`LateProbe`].
struct LateProbeCtl {
    release: tokio::sync::oneshot::Sender<()>,
    sent: std::sync::mpsc::Receiver<()>,
}

impl LateProbeCtl {
    /// Let the held answer go, and return once it is on the link.
    fn land(self) {
        self.release.send(()).expect("the tail is running");
        self.sent
            .recv_timeout(Duration::from_secs(30))
            .expect("the late answer was written");
    }
}

fn late_probe() -> (LateProbe, LateProbeCtl) {
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let (sent_tx, sent_rx) = std::sync::mpsc::channel();
    (
        LateProbe {
            release: release_rx,
            sent: sent_tx,
        },
        LateProbeCtl {
            release: release_tx,
            sent: sent_rx,
        },
    )
}

/// After [`LateProbeCtl::land`]: wait until the head can see the late
/// answer, readable on its link (the runtime has seen the bytes, so the
/// head's 1 ms idle check finds them) or already read by the idle-link
/// keeper.
fn wait_late_answer_at_head(
    rt: &tokio::runtime::Runtime,
    down: &Arc<TokioMutex<ActivationClient>>,
    owed: &crate::dist::OwedLateReply,
) {
    let t0 = Instant::now();
    while !owed.has_acked() {
        let readable = rt.block_on(async {
            tokio::time::timeout(Duration::from_millis(10), async {
                down.lock().await.wait_readable().await
            })
            .await
        });
        if matches!(readable, Ok(Ok(()))) {
            return;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(30),
            "the late answer never reached the head"
        );
    }
}

/// [`fixture_tail_with`]; with `late`, a new stage holds its answer to the
/// first mask-support probe until the test releases it (a slow but new
/// stage).
fn fixture_tail_full(
    rt: &tokio::runtime::Runtime,
    srv: Arc<TokioMutex<ActivationServer>>,
    old: bool,
    forget: bool,
    late: Option<LateProbe>,
) -> Arc<TailLog> {
    use crate::dist::*;
    let log = Arc::new(TailLog::default());
    let l = log.clone();
    let handle = rt.handle().clone();
    let recv = MaskRecvLink::default();
    // A new stage resolves markers with its receive cache, unless it forgot.
    let resolve = move |l: &TailLog, c: MaskCols| {
        if c.is_repeat() {
            l.repeats.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if forget {
                return c;
            }
        }
        recv.resolve(c)
    };
    // The lowest allowed token of row `r`, the mask-miss token for a
    // marker that did not resolve.
    let pick = |c: &MaskCols, r: usize| {
        if c.is_repeat() {
            i64::from(cascadia_grammar::MASK_MISS_TOKEN)
        } else {
            c.words(r).map_or(-1, first_allowed)
        }
    };
    let mut late = late;
    std::thread::spawn(move || {
        handle.block_on(async move {
            let die = |l: &TailLog| l.died.store(true, std::sync::atomic::Ordering::SeqCst);
            // A tail started on a listener alone takes its first upstream.
            let idle = !srv.lock().await.is_connected();
            if idle && srv.lock().await.accept().await.is_err() {
                return;
            }
            loop {
                let Ok(Some(kind)) = recv_kind_server(&srv).await else {
                    return;
                };
                let sample = matches!(
                    kind,
                    FrameKind::Forward
                        | FrameKind::ForwardBatchPrefill
                        | FrameKind::StreamOpen
                        | FrameKind::StreamDecode
                );
                match kind {
                    FrameKind::Reset => l.saw(kind, false),
                    FrameKind::Forward | FrameKind::ForwardNoSample if old => {
                        match recv_forward_body_server(&srv).await {
                            Ok(_) => {
                                l.saw(kind, false);
                                let t = if sample { i64::from(b'a') } else { -1 };
                                send_token_upstream(&srv, t).await.unwrap();
                            }
                            // Logged and skipped: the worker keeps running.
                            Err(_) => l.saw(kind, true),
                        }
                    }
                    FrameKind::ForwardBatchPrefill | FrameKind::ForwardBatchPrefillNoSample
                        if old =>
                    {
                        match recv_forward_batch_body_server(&srv).await {
                            Ok(_) => {
                                l.saw(kind, false);
                                let t = if sample { i64::from(b'a') } else { -1 };
                                send_token_upstream(&srv, t).await.unwrap();
                            }
                            Err(_) => {
                                l.saw(kind, true);
                                die(&l);
                                srv.lock().await.close().await;
                                return;
                            }
                        }
                    }
                    FrameKind::StreamOpen | FrameKind::StreamFeed | FrameKind::StreamDecode
                        if old =>
                    {
                        let ok = match kind {
                            FrameKind::StreamOpen => recv_stream_open_body_server(&srv)
                                .await
                                .map(|(b, s, ..)| (b, vec![s])),
                            FrameKind::StreamFeed => recv_stream_feed_body_server(&srv)
                                .await
                                .map(|(b, s, ..)| (b, vec![s])),
                            _ => recv_stream_decode_body_server(&srv)
                                .await
                                .map(|(b, rows, _)| (b, rows.iter().map(|r| r.0).collect())),
                        };
                        match ok {
                            Ok((bid, slots)) => {
                                l.saw(kind, false);
                                let toks: Vec<(u32, i64)> =
                                    slots.iter().map(|&s| (s, i64::from(b'a'))).collect();
                                send_stream_tokens_upstream(&srv, bid, &toks).await.unwrap();
                            }
                            Err(_) => {
                                l.saw(kind, true);
                                die(&l);
                                srv.lock().await.close().await;
                                return;
                            }
                        }
                    }
                    FrameKind::Forward
                    | FrameKind::ForwardNoSample
                    | FrameKind::ForwardBatchPrefill
                    | FrameKind::ForwardBatchPrefillNoSample => {
                        let (step, rows) =
                            if matches!(kind, FrameKind::Forward | FrameKind::ForwardNoSample) {
                                let (_, _, _, step) =
                                    recv_forward_step_body_server(&srv).await.unwrap();
                                (step, 1)
                            } else {
                                let (_, n, _, step) =
                                    recv_forward_batch_step_body_server(&srv).await.unwrap();
                                (step, n as usize)
                            };
                        let (_, _, cols) = step.split(4).unwrap();
                        l.saw(kind, cols.is_some());
                        let mut written = None;
                        if cols.as_ref().is_some_and(is_mask_probe) {
                            l.probes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            if let Some(LateProbe { release, sent }) = late.take() {
                                release.await.expect("the test releases the late answer");
                                written = Some(sent);
                            }
                        }
                        let cols = cols.map(|c| match kind {
                            FrameKind::Forward => resolve(&l, c),
                            _ => c,
                        });
                        match cols {
                            Some(c) => {
                                let t = pick(&c, rows - 1);
                                send_token_ack_upstream(&srv, t, c.tag(rows - 1), MASK_ACK)
                                    .await
                                    .unwrap();
                                if let Some(sent) = written {
                                    sent.send(()).unwrap();
                                }
                            }
                            None => {
                                let t = if sample { i64::from(b'a') } else { -1 };
                                send_token_upstream(&srv, t).await.unwrap();
                            }
                        }
                    }
                    FrameKind::StreamOpen | FrameKind::StreamFeed | FrameKind::StreamDecode => {
                        let (bid, slots, step, last) = match kind {
                            FrameKind::StreamOpen => {
                                let (b, s, _, _, st) =
                                    recv_stream_open_step_body_server(&srv).await.unwrap();
                                (b, vec![s], st, true)
                            }
                            FrameKind::StreamFeed => {
                                let (b, s, _, f, _, st) =
                                    recv_stream_feed_step_body_server(&srv).await.unwrap();
                                (b, vec![s], st, f & STREAM_FEED_FINAL != 0)
                            }
                            _ => {
                                let (b, rows, st) =
                                    recv_stream_decode_step_body_server(&srv).await.unwrap();
                                (b, rows.iter().map(|r| r.0).collect(), st, true)
                            }
                        };
                        let (_, shape, cols) = step.split(4).unwrap();
                        l.saw(kind, cols.is_some());
                        let cols = cols.map(|c| resolve(&l, c));
                        if !last {
                            continue;
                        }
                        let rows = shape[1] as usize;
                        let toks: Vec<(u32, i64)> = slots
                            .iter()
                            .enumerate()
                            .map(|(i, &s)| {
                                // A prompt frame samples its last row.
                                let r = if kind == FrameKind::StreamDecode {
                                    i
                                } else {
                                    rows - 1
                                };
                                let t = match cols.as_ref().filter(|c| c.tag(r) != 0) {
                                    Some(c) => pick(c, r),
                                    None => i64::from(b'a'),
                                };
                                (s, t)
                            })
                            .collect();
                        match cols {
                            Some(_) => send_stream_tokens_ack_upstream(&srv, bid, MASK_ACK, &toks)
                                .await
                                .unwrap(),
                            None => send_stream_tokens_upstream(&srv, bid, &toks).await.unwrap(),
                        }
                    }
                    FrameKind::StreamClose => {
                        recv_stream_close_body_server(&srv).await.unwrap();
                        l.saw(kind, false);
                    }
                    _ => return,
                }
            }
        })
    });
    log
}

/// Steps `head` on its own thread until `done` holds for `log` (or 10 s).
/// The head may stay blocked waiting on a reply an older stage never sends;
/// that thread is left behind.
fn step_until(mut head: PipelineEngine<JsonStub>, log: &TailLog, done: impl Fn(&TailLog) -> bool) {
    std::thread::spawn(move || loop {
        if head.step().is_err() {
            return;
        }
    });
    let t0 = Instant::now();
    while !done(log) {
        assert!(t0.elapsed() < Duration::from_secs(10), "{:?}", log.frames());
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn long_json_task(id: &str, max_tokens: u32) -> GenerationTask {
    let mut t = json_task(id, max_tokens);
    t.prompt = "a prompt of a few tokens".into();
    t
}

#[test]
fn an_old_worker_never_gets_a_masked_batch_frame_on_a_fresh_link() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), true);
    let mut head = head_engine(&rt, JsonStub::batched(), l.remove(0).1, 2, 0);
    head.submit(long_json_task("j", 8)).unwrap();
    step_until(head, &log, |l| l.masked(FrameKind::Forward) > 0 || l.died());
    std::thread::sleep(Duration::from_millis(100));
    assert!(!log.died(), "the old worker exited: {:?}", log.frames());
    let frames = log.frames();
    assert_eq!(frames, vec![(FrameKind::Forward, true)], "only the probe");
}

#[test]
fn an_old_worker_never_gets_a_masked_stream_frame_on_a_fresh_link() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), true);
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 2);
    head.submit(json_task("j", 8)).unwrap();
    step_until(head, &log, |l| l.masked(FrameKind::Forward) > 0 || l.died());
    std::thread::sleep(Duration::from_millis(100));
    assert!(!log.died(), "the old worker exited: {:?}", log.frames());
    let frames = log.frames();
    assert_eq!(frames, vec![(FrameKind::Forward, true)], "only the probe");
}

#[test]
fn a_new_link_gets_evidence_from_the_first_json_request_then_masks_batches() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), false);
    let mut head = head_engine(&rt, JsonStub::batched(), l.remove(0).1, 2, 0);
    assert!(!head.mask_evidence);
    head.submit(long_json_task("j1", 6)).unwrap();
    let out = drive(&mut head, &["j1"]);
    assert_eq!(final_chunk(&out["j1"]).error, None);
    assert!(head.mask_evidence);
    // The probe gave the evidence, so the request's own windows mask.
    assert_eq!(log.frames()[0], (FrameKind::Forward, true));
    assert_eq!(log.masked(FrameKind::ForwardBatchPrefill), 1);
    head.submit(long_json_task("j2", 6)).unwrap();
    let out = drive(&mut head, &["j2"]);
    assert_eq!(final_chunk(&out["j2"]).error, None);
    assert_eq!(
        log.masked(FrameKind::ForwardBatchPrefill),
        2,
        "{:?}",
        log.frames()
    );
    let _ = &rt;
}

#[test]
fn a_new_stream_link_is_probed_once_and_the_evidence_resets_on_redial() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), false);
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 2);
    head.submit(json_task("j1", 6)).unwrap();
    let out = drive(&mut head, &["j1"]);
    assert_eq!(final_chunk(&out["j1"]).error, None);
    assert!(head.mask_evidence);
    let frames = log.frames();
    assert_eq!(
        frames[0],
        (FrameKind::Forward, true),
        "probe first: {frames:?}"
    );
    assert_eq!(log.masked(FrameKind::StreamOpen), 1, "{frames:?}");
    head.submit(json_task("j2", 6)).unwrap();
    drive(&mut head, &["j2"]);
    assert_eq!(log.masked(FrameKind::Forward), 1, "no second probe");
    // The link keeper re-dialed: the new connection must be probed again.
    head.link_epoch
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    head.step().unwrap();
    assert!(!head.mask_evidence);
    head.submit(json_task("j3", 6)).unwrap();
    let out = drive(&mut head, &["j3"]);
    assert_eq!(final_chunk(&out["j3"]).error, None);
    assert_eq!(log.masked(FrameKind::Forward), 2, "{:?}", log.frames());
    let _ = &rt;
}

#[test]
fn draining_a_masked_frame_without_ack_sets_the_latch() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let mut head = head_engine(&rt, JsonStub::new(), down, 2, 2);
    // A frame is in flight: keep the idle link keeper off the socket.
    head.link_busy.store(1, std::sync::atomic::Ordering::SeqCst);
    head.stream_inflight[0].push_back(StreamInFlight {
        batch_id: 7,
        slots: vec![0],
        open: false,
        sent_at: Instant::now(),
        masked: true,
    });
    rt.block_on(send_stream_tokens_upstream(&srv, 7, &[(0, 1)]))
        .unwrap();
    assert!(head.drain_stream_link());
    assert!(head.stage_masks.latch.is_set());
}

/// A masked stream frame whose reply fails (here the next stage goes away
/// before it answers; a timeout takes the same branch): on a link whose
/// stages acknowledged a mask it is a slow or dead stage, so json stays on;
/// without that evidence it latches.
#[test]
fn a_failed_masked_stream_reply_latches_only_without_evidence() {
    for evidence in [false, true] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let (srv, down) = l.remove(0);
        let mut head = head_engine(&rt, JsonStub::new(), down, 2, 2);
        head.link_busy.store(1, std::sync::atomic::Ordering::SeqCst);
        head.mask_evidence = evidence;
        head.stream_inflight[0].push_back(StreamInFlight {
            batch_id: 7,
            slots: vec![0],
            open: false,
            sent_at: Instant::now(),
            masked: true,
        });
        rt.block_on(async { srv.lock().await.close().await });
        let mut out = Vec::new();
        assert!(!head.step_stream_group(0, &mut out));
        assert_eq!(
            head.stage_masks.latch.is_set(),
            !evidence,
            "evidence {evidence}"
        );
        // The drain after a local failure takes the same rule.
        head.stage_masks.latch.clear();
        head.stream_inflight[0].push_back(StreamInFlight {
            batch_id: 8,
            slots: vec![0],
            open: false,
            sent_at: Instant::now(),
            masked: true,
        });
        assert!(!head.drain_stream_link());
        assert_eq!(
            head.stage_masks.latch.is_set(),
            !evidence,
            "drain, evidence {evidence}"
        );
    }
}

/// The head and tail pieces SparseMoE and OvMoe run on a masked step
/// (their runners need model files, so the exchange is driven directly):
/// rank 0's masked `Forward` and acknowledged wait, the last stage's
/// masked sample and answer.
#[test]
fn the_masked_single_row_exchange_round_trips() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let tail = rt.spawn(async move {
        crate::dist::recv_kind_server(&srv).await.unwrap();
        let (_, cfg, push, step) = crate::dist::recv_forward_step_body_server(&srv)
            .await
            .unwrap();
        let (_, _, cols) = step.split(4).unwrap();
        let cols = cols.expect("masked");
        let mut history = Vec::new();
        let mut rng = 1;
        let (t, tag) = masked_tail_reply(
            &preferences(VOCAB),
            &mut history,
            &cfg,
            &mut rng,
            &cols,
            0,
            push,
        );
        crate::dist::send_token_ack_upstream(&srv, t, tag, MASK_ACK)
            .await
            .unwrap();
        history
    });
    let mut masks = StageMasks::default();
    let mut gm = test_env::mask(WEATHER);
    let slot = GrammarSlot::from_factory(test_env::factory());
    let (cols, tag) = stage_mask_cols(&mut masks, &slot, &mut gm, 1).unwrap();
    let t = rt
        .block_on(masked_forward_exchange(
            &down,
            &masks,
            3,
            &crate::sampling::SamplingConfig::default(),
            &[0.5; 4],
            [1, 1, 4],
            &cols,
            tag,
            Duration::from_secs(5),
            &crate::dist::MaskSendLink::default(),
            true,
        ))
        .unwrap();
    // The stub favours a control byte, EOS and `}`; the mask allows `{` only.
    assert_eq!(t, i64::from(b'{'));
    assert_eq!(rt.block_on(tail).unwrap(), vec![i64::from(b'{')]);
    assert!(!masks.latch.is_set());
}

/// The masked step the SparseMoE, OvMoe and pipeline heads share, decided
/// as the stream path decides a masked frame: on a link whose stages proved
/// they mask, a link that drops or a tail that stays silent past the
/// deadline fails the step with that error and latches nothing; a reply
/// without the acknowledgement always latches. Without that evidence every
/// failure latches.
#[test]
fn a_masked_step_latches_on_a_dropped_link_only_without_evidence() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Tail {
        Drops,
        Silent,
        Plain,
    }
    let rt = runtime();
    let cfg = crate::sampling::SamplingConfig::default();
    let slot = GrammarSlot::from_factory(test_env::factory());
    for evidence in [true, false] {
        for tail in [Tail::Drops, Tail::Silent, Tail::Plain] {
            let mut l = links(&rt, 1);
            let (srv, down) = l.remove(0);
            rt.spawn(async move {
                let _ = crate::dist::recv_kind_server(&srv).await;
                let _ = crate::dist::recv_forward_step_body_server(&srv).await;
                match tail {
                    Tail::Drops => srv.lock().await.disconnect().await,
                    Tail::Silent => tokio::time::sleep(Duration::from_secs(2)).await,
                    Tail::Plain => send_token_upstream(&srv, i64::from(b'a')).await.unwrap(),
                }
            });
            let mut masks = StageMasks::default();
            let mut gm = test_env::mask(WEATHER);
            let (cols, tag) = stage_mask_cols(&mut masks, &slot, &mut gm, 1).unwrap();
            let err = rt
                .block_on(masked_forward_exchange(
                    &down,
                    &masks,
                    0,
                    &cfg,
                    &[0.5; 4],
                    [1, 1, 4],
                    &cols,
                    tag,
                    Duration::from_millis(300),
                    &crate::dist::MaskSendLink::default(),
                    evidence,
                ))
                .unwrap_err();
            let latched = !evidence || tail == Tail::Plain;
            assert_eq!(masks.latch.is_set(), latched, "{evidence}/{tail:?}: {err}");
            assert_eq!(
                err.ends_with(UPGRADE_EVERY_STAGE),
                latched,
                "{evidence}/{tail:?}: {err}"
            );
        }
    }
}

/// A tail that passed the probe and then stalls on a masked step (a GPU
/// hang): with evidence the step fails with the timeout and nothing is
/// latched; the socket stays, and once the tail answers again the next
/// masked step is served (the stalled step's late reply is dropped).
#[test]
fn a_stalled_tail_on_a_proven_link_times_out_without_a_latch_then_serves() {
    use crate::dist::{recv_forward_step_body_server, recv_kind_server};
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let tail = rt.spawn(async move {
        // The stalled step: answered well after the head's deadline.
        recv_kind_server(&srv).await.unwrap();
        let (_, _, _, step) = recv_forward_step_body_server(&srv).await.unwrap();
        let (_, _, cols) = step.split(4).unwrap();
        tokio::time::sleep(Duration::from_millis(600)).await;
        let c = cols.expect("masked");
        crate::dist::send_token_ack_upstream(&srv, i64::from(b'{'), c.tag(0), MASK_ACK)
            .await
            .unwrap();
        // The next json request's step, answered at once.
        recv_kind_server(&srv).await.unwrap();
        let (_, _, _, step) = recv_forward_step_body_server(&srv).await.unwrap();
        let (_, _, cols) = step.split(4).unwrap();
        let c = cols.expect("masked");
        let t = c.words(0).map_or(-1, first_allowed);
        crate::dist::send_token_ack_upstream(&srv, t, c.tag(0), MASK_ACK)
            .await
            .unwrap();
    });
    let cfg = crate::sampling::SamplingConfig::default();
    let slot = GrammarSlot::from_factory(test_env::factory());
    let mut masks = StageMasks::default();
    let link = crate::dist::MaskSendLink::default();
    let step = |masks: &mut StageMasks| {
        let mut gm = test_env::mask(WEATHER);
        let (cols, tag) = stage_mask_cols(masks, &slot, &mut gm, 1).unwrap();
        rt.block_on(masked_forward_exchange(
            &down,
            masks,
            0,
            &cfg,
            &[0.5; 4],
            [1, 1, 4],
            &cols,
            tag,
            Duration::from_millis(300),
            &link,
            true,
        ))
    };
    let err = step(&mut masks).unwrap_err();
    assert!(err.starts_with("no reply within"), "{err}");
    assert!(!masks.latch.is_set(), "latched: {err}");
    std::thread::sleep(Duration::from_millis(400));
    assert_eq!(step(&mut masks), Ok(i64::from(b'{')));
    assert!(!masks.latch.is_set());
    rt.block_on(tail).unwrap();
}

/// Head → new middle → new tail, run with the middle's real relay of a
/// masked step (the stage deadlines come from the process-wide receive
/// timeout, so the stages are driven here with short budgets). The tail
/// proves itself on the first step, then stalls past the middle's budget:
/// the middle answers link-down, so the head (with evidence) fails the step
/// with a link error and latches nothing; once the tail answers again the
/// next step is served.
#[test]
fn a_stall_below_a_new_middle_on_a_proven_link_is_not_an_upgrade() {
    use crate::dist::{recv_forward_step_body_server, recv_kind_server};
    const MID_BUDGET: Duration = Duration::from_millis(250);
    let rt = runtime();
    let l = links(&rt, 2);
    let (mid_up, head_down) = (l[0].0.clone(), l[0].1.clone());
    let (tail_srv, mid_down) = (l[1].0.clone(), l[1].1.clone());
    rt.spawn(async move {
        let mid_late = crate::dist::MaskLatch::default();
        for _ in 0..3 {
            let Ok(Some(kind)) = recv_kind_server(&mid_up).await else {
                return;
            };
            let (past, cfg, push, step) = recv_forward_step_body_server(&mid_up).await.unwrap();
            let (hidden, shape, cols) = step.split(4).unwrap();
            let cols = cols.expect("masked");
            crate::dist::send_forward_step(
                &mid_down,
                kind,
                past,
                &cfg,
                &hidden,
                shape,
                push,
                Some(&cols),
                None,
            )
            .await
            .unwrap();
            crate::dist::relay_masked_token_reply(
                &mid_up,
                &mid_down,
                MID_BUDGET,
                cols.tag(0),
                &mid_late,
                None,
            )
            .await
            .unwrap();
        }
    });
    rt.spawn(async move {
        for step in 0..3 {
            recv_kind_server(&tail_srv).await.unwrap();
            let (_, _, _, frame) = recv_forward_step_body_server(&tail_srv).await.unwrap();
            let (_, _, cols) = frame.split(4).unwrap();
            let c = cols.expect("masked");
            if step == 1 {
                // A stall (a GPU hang), then the late answer.
                tokio::time::sleep(MID_BUDGET * 2).await;
            }
            let t = c.words(0).map_or(-1, first_allowed);
            crate::dist::send_token_ack_upstream(&tail_srv, t, c.tag(0), MASK_ACK)
                .await
                .unwrap();
        }
    });
    let cfg = crate::sampling::SamplingConfig::default();
    let slot = GrammarSlot::from_factory(test_env::factory());
    let mut masks = StageMasks::default();
    let link = crate::dist::MaskSendLink::default();
    let step = |masks: &mut StageMasks| {
        let mut gm = test_env::mask(WEATHER);
        let (cols, tag) = stage_mask_cols(masks, &slot, &mut gm, 1).unwrap();
        rt.block_on(masked_forward_exchange(
            &head_down,
            masks,
            0,
            &cfg,
            &[0.5; 4],
            [1, 1, 4],
            &cols,
            tag,
            Duration::from_secs(2),
            &link,
            true,
        ))
    };
    assert_eq!(step(&mut masks), Ok(i64::from(b'{')));
    let err = step(&mut masks).unwrap_err();
    assert!(!err.ends_with(UPGRADE_EVERY_STAGE), "{err}");
    assert!(!masks.latch.is_set(), "latched: {err}");
    std::thread::sleep(MID_BUDGET * 2);
    assert_eq!(step(&mut masks), Ok(i64::from(b'{')));
    assert!(!masks.latch.is_set());
}

/// A worker re-link closes and re-dials its link below: the evidence that
/// the stages below mask goes with the old connection.
#[test]
fn a_worker_relink_forgets_the_evidence_below() {
    let rt = runtime();
    let l = links(&rt, 1);
    let transport = StageTransport {
        upstream: Some(l[0].0.clone()),
        downstream: Some(l[0].1.clone()),
    };
    let below = crate::dist::MaskLatch::default();
    below.note_below_masks();
    relink_worker_step(&transport, rt.handle(), 1, &below);
    assert!(!below.below_masks());
}

/// The SparseMoE / OvMoe head against a last stage on an older build (it
/// skips a masked `Forward` it can't decode and never answers), driven step
/// by step as those heads run it (their runners need model files): the
/// json task's masked step times out with the upgrade error and latches,
/// the socket stays, later json tasks are refused at once, and a later
/// plain task on the same link (`Reset`, plain `Forward`) gets its token.
#[test]
fn a_masked_step_to_a_silent_old_tail_fails_then_a_plain_task_uses_the_link() {
    use crate::dist::{recv_token_reply_with, send_forward, send_reset};
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let log = fixture_tail(&rt, srv, true);
    let cfg = crate::sampling::SamplingConfig::default();
    let mut masks = StageMasks::default();
    let slot = GrammarSlot::from_factory(test_env::factory());

    // The json task: Reset, then its first masked step.
    assert_eq!(masks.refusal(), None);
    rt.block_on(send_reset(&down)).unwrap();
    let mut gm = test_env::mask(WEATHER);
    let (cols, tag) = stage_mask_cols(&mut masks, &slot, &mut gm, 1).unwrap();
    let err = rt
        .block_on(masked_forward_exchange(
            &down,
            &masks,
            0,
            &cfg,
            &[0.5; 4],
            [1, 1, 4],
            &cols,
            tag,
            Duration::from_millis(300),
            &crate::dist::MaskSendLink::default(),
            false,
        ))
        .unwrap_err();
    assert!(err.contains("no reply within"), "{err}");
    assert!(err.ends_with(UPGRADE_EVERY_STAGE), "{err}");
    assert!(masks.latch.is_set());
    assert_eq!(masks.refusal().as_deref(), Some(UPGRADE_EVERY_STAGE));

    // A later plain task on the same link.
    rt.block_on(send_reset(&down)).unwrap();
    rt.block_on(send_forward(&down, 0, &cfg, &[0.5; 4], [1, 1, 4], true))
        .unwrap();
    let t = rt
        .block_on(recv_token_reply_with(
            &down,
            Duration::from_secs(5),
            Some(&masks.latch),
        ))
        .unwrap();
    assert_eq!(t, i64::from(b'a'));
    assert!(!log.died());
    assert_eq!(
        log.frames(),
        vec![
            (FrameKind::Reset, false),
            (FrameKind::Forward, true),
            (FrameKind::Reset, false),
            (FrameKind::Forward, false),
        ]
    );
    assert!(masks.latch.is_set(), "a plain reply proves nothing");
}

#[test]
fn a_middle_takes_the_prefill_budget_only_for_the_first_sampled_step() {
    let mut sampled = false;
    let (rank, total) = (1, 3);
    let pre = crate::dist::mid_mask_budget(prefill_reply_deadline(), rank, total);
    let dec = crate::dist::mid_mask_budget(decode_reply_deadline(), rank, total);
    // Prefill sync steps (not sampled) keep the prefill budget.
    assert_eq!(mid_forward_budget(&mut sampled, false, rank, total), pre);
    assert_eq!(mid_forward_budget(&mut sampled, true, rank, total), pre);
    assert_eq!(mid_forward_budget(&mut sampled, true, rank, total), dec);
    assert!(dec < decode_reply_deadline() && pre < prefill_reply_deadline());
    // A Reset clears it.
    sampled = false;
    assert_eq!(mid_forward_budget(&mut sampled, true, rank, total), pre);
}

/// Runs `drive` on its own thread and fails after 10 s instead of hanging on
/// a reply that never comes.
fn drive_bounded(
    mut eng: PipelineEngine<JsonStub>,
    ids: &'static [&'static str],
) -> (PipelineEngine<JsonStub>, HashMap<String, Outcome>) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let out = drive(&mut eng, ids);
        let _ = tx.send((eng, out));
    });
    rx.recv_timeout(Duration::from_secs(10))
        .expect("tasks did not finish within 10 s")
}

/// A stream-mode middle stage: a late acknowledged reply to a probe it
/// already answered upstream (its downstream was slow) turns up between
/// stream replies. It is dropped, the link stays, and rank 0 hears of it
/// before the next stream reply (its latch clears).
#[test]
fn a_stream_middle_drops_a_late_probe_ack_and_keeps_the_link() {
    let rt = runtime();
    let l = links(&rt, 2);
    // The late reply is already on the middle's downstream link.
    rt.block_on(crate::dist::send_token_ack_upstream(
        &l[1].0, -1, 7, MASK_ACK,
    ))
    .unwrap();
    let log = fixture_tail(&rt, l[1].0.clone(), false);
    let mut mid = PipelineEngine::new(
        JsonStub::new(),
        None,
        StageTransport {
            upstream: Some(l[0].0.clone()),
            downstream: Some(l[1].1.clone()),
        },
        rt.handle().clone(),
        1,
        3,
        None,
    );
    assert_eq!(mid.enable_streams(2), 2);
    std::thread::spawn(move || while mid.step().is_ok() {});
    let mut head = head_engine(&rt, JsonStub::new(), l[0].1.clone(), 3, 2);
    head.stage_masks.latch.set();
    head.submit(plain_task("p1", 6)).unwrap();
    let (mut head, out) = drive_bounded(head, &["p1"]);
    assert_eq!(final_chunk(&out["p1"]).error, None);
    assert_eq!(out["p1"].tokens, vec![u32::from(b'a'); 6]);
    assert!(
        !head.stage_masks.latch.is_set(),
        "the late ack reached rank 0"
    );
    // The streams keep running on the same link.
    head.submit(plain_task("p2", 4)).unwrap();
    let (_head, out) = drive_bounded(head, &["p2"]);
    assert_eq!(final_chunk(&out["p2"]).error, None);
    assert!(!log.died());
}

/// Steps until every task in `ids` has its final chunk, noting the step of
/// each task's first token and of its final chunk.
fn drive_timeline(
    eng: &mut PipelineEngine<JsonStub>,
    ids: &[&str],
) -> (HashMap<String, Outcome>, HashMap<String, (usize, usize)>) {
    let mut out: HashMap<String, Outcome> = HashMap::new();
    let mut first: HashMap<String, usize> = HashMap::new();
    let mut last: HashMap<String, usize> = HashMap::new();
    for n in 0..10_000 {
        if ids.iter().all(|id| last.contains_key(*id)) {
            let at = ids
                .iter()
                .map(|id| {
                    let id = id.to_string();
                    let f = first.get(&id).copied().unwrap_or(usize::MAX);
                    (id.clone(), (f, last[&id]))
                })
                .collect();
            return (out, at);
        }
        for (id, c) in eng.step().unwrap() {
            if !c.token_ids.is_empty() {
                first.entry(id.clone()).or_insert(n);
            }
            let o = out.entry(id.clone()).or_default();
            o.tokens.extend(c.token_ids.iter().map(|&t| t as u32));
            o.text.push_str(&c.text);
            if c.is_final {
                last.insert(id, n);
                o.last = Some(c);
            }
        }
    }
    panic!("tasks did not finish: {out:?}");
}

/// A stream head on a link with no mask evidence yet, one long plain stream
/// running: a json request (which needs the idle link for its probe) and a
/// short plain request queue behind it.
fn json_waiting_for_the_probe() -> (
    tokio::runtime::Runtime,
    PipelineEngine<JsonStub>,
    Arc<TailLog>,
) {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), false);
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 3);
    head.submit(plain_task("p1", 40)).unwrap();
    for _ in 0..3 {
        head.step().unwrap();
    }
    assert_eq!(head.streams.len(), 1, "the long stream is running");
    // The fixture's sampler (lowest allowed token) never closes the JSON:
    // the json request ends at its cap.
    head.submit(json_task("j", 6)).unwrap();
    head.submit(plain_task("p2", 3)).unwrap();
    (rt, head, log)
}

#[test]
fn plain_requests_behind_a_json_request_waiting_for_its_probe_are_admitted() {
    let (_rt, mut head, log) = json_waiting_for_the_probe();
    let (out, at) = drive_timeline(&mut head, &["p1", "j", "p2"]);
    assert!(
        at["p2"].1 < at["p1"].1,
        "the short plain request waited for the long stream to drain: {at:?}"
    );
    assert_eq!(final_chunk(&out["p2"]).error, None);
    assert_eq!(final_chunk(&out["p1"]).error, None);
    assert_eq!(final_chunk(&out["j"]).error, None);
    assert_eq!(out["j"].tokens.len(), 6);
    assert_eq!(log.masked(FrameKind::Forward), 1, "probed once");
}

#[test]
fn a_json_request_waiting_past_its_patience_stops_new_admissions() {
    let (_rt, mut head, log) = json_waiting_for_the_probe();
    head.probe_wait_since = Some(Instant::now() - JSON_PROBE_PATIENCE - Duration::from_secs(1));
    let (out, at) = drive_timeline(&mut head, &["p1", "j", "p2"]);
    assert!(
        at["p1"].1 <= at["j"].0 && at["j"].0 <= at["p2"].0,
        "the link idles, the json request is probed and runs first: {at:?}"
    );
    assert_eq!(final_chunk(&out["j"]).error, None);
    assert_eq!(out["j"].tokens.len(), 6);
    assert_eq!(final_chunk(&out["p2"]).error, None);
    assert_eq!(log.masked(FrameKind::Forward), 1, "probed once");
}

// ---- repeated masks on the stage wire ----------------------------------------

/// A JSON string the fixture tail fills with the lowest allowed byte: every
/// step inside it has the same mask.
const STRING: &str = r#"{"type":"string"}"#;
/// Strings of one letter each: two streams with these never share a mask.
const XS: &str = r#"{"type":"string","enum":["xxxxxxxx"]}"#;
const YS: &str = r#"{"type":"string","enum":["yyyyyyyy"]}"#;

fn schema_task(id: &str, schema: &str, max_tokens: u32) -> GenerationTask {
    let mut t = GenerationTask::new(id, "hi").with_max_tokens(max_tokens);
    t.grammar = Some(test_env::spec(schema));
    t
}

/// Every token of `o` was allowed by `schema` when it was picked.
fn assert_allowed(o: &Outcome, schema: &str) {
    let mut gm = test_env::mask(schema);
    for &t in &o.tokens {
        assert!(
            gm.allowed(t),
            "token {t} not allowed by {schema}: {:?}",
            o.text
        );
        gm.accept(t).unwrap();
    }
}

/// The one-task path: a mask equal to the last one sent goes as the
/// marker, and the tail, resolving it, picks the same tokens.
#[test]
fn repeated_masks_go_as_markers_on_the_one_task_path() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), false);
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 0);
    head.submit(schema_task("j", STRING, 8)).unwrap();
    let out = drive(&mut head, &["j"]);
    assert_eq!(final_chunk(&out["j"]).error, None);
    assert_eq!(out["j"].tokens.len(), 8);
    assert_allowed(&out["j"], STRING);
    assert!(log.repeats() >= 5, "{} markers", log.repeats());
    assert!(!head.stage_masks.latch.is_set());
    let _ = &rt;
}

/// Two json streams with the same mask, each in its own group so their
/// frames are in flight together: markers flow through a middle, and both
/// come out right.
#[test]
fn pipelined_json_streams_share_markers_through_a_middle() {
    let mut c = chain(3, 2, JsonStub::new);
    c.head.submit(schema_task("a", XS, 12)).unwrap();
    c.head.submit(schema_task("b", XS, 12)).unwrap();
    let out = drive(&mut c.head, &["a", "b"]);
    for id in ["a", "b"] {
        assert_eq!(final_chunk(&out[id]).error, None, "{id}");
        assert_eq!(out[id].text, "\"xxxxxxxx\"", "{id}");
    }
    assert!(c.head.mask_send.markers_sent() > 0);
    assert!(!c.head.stage_masks.latch.is_set());
}

/// Two pipelined json streams with different masks through a middle never
/// get each other's mask.
#[test]
fn pipelined_json_streams_with_different_masks_never_swap_them() {
    let mut c = chain(3, 2, JsonStub::new);
    c.head.submit(schema_task("x", XS, 12)).unwrap();
    c.head.submit(schema_task("y", YS, 12)).unwrap();
    let out = drive(&mut c.head, &["x", "y"]);
    assert_eq!(final_chunk(&out["x"]).error, None);
    assert_eq!(final_chunk(&out["y"]).error, None);
    assert_eq!(out["x"].text, "\"xxxxxxxx\"");
    assert_eq!(out["y"].text, "\"yyyyyyyy\"");
}

/// A marker the tail can't resolve fails that task with the retry message:
/// no latch, rank 0 forgets its mask, and a plain stream next to it keeps
/// going.
#[test]
fn a_mask_miss_fails_only_that_task_and_never_latches() {
    // The one-task path.
    let rt = runtime();
    let mut l = links(&rt, 1);
    let _log = fixture_tail_with(&rt, l[0].0.clone(), false, true);
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 0);
    head.submit(schema_task("j", STRING, 8)).unwrap();
    let out = drive(&mut head, &["j"]);
    let err = final_chunk(&out["j"]).error.clone().unwrap_or_default();
    assert!(err.contains(cascadia_grammar::MASK_MISS_MESSAGE), "{err}");
    assert!(!head.stage_masks.latch.is_set());
    assert!(head.mask_send.is_empty());

    // Streams: the json one fails, the plain one in the same pipeline does not.
    let rt = runtime();
    let mut l = links(&rt, 1);
    let _log = fixture_tail_with(&rt, l[0].0.clone(), false, true);
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 2);
    head.submit(schema_task("j", XS, 12)).unwrap();
    head.submit(plain_task("p", 12)).unwrap();
    let out = drive(&mut head, &["j", "p"]);
    let err = final_chunk(&out["j"]).error.clone().unwrap_or_default();
    assert!(err.contains(cascadia_grammar::MASK_MISS_MESSAGE), "{err}");
    assert_eq!(final_chunk(&out["p"]).error, None);
    assert_eq!(out["p"].tokens.len(), 12);
    assert!(!head.stage_masks.latch.is_set());
    assert!(head.mask_send.is_empty());
}

/// A re-dial is a new connection: the next json frame goes full, even when
/// it repeats the last mask sent on the old one.
#[test]
fn a_redial_starts_the_link_with_full_masks() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), false);
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 0);
    // One masked step each, all with the opening quote's mask.
    let one = |head: &mut PipelineEngine<JsonStub>, id: &str| {
        head.submit(schema_task(id, XS, 1)).unwrap();
        let out = drive(head, &[id]);
        assert_eq!(final_chunk(&out[id]).error, None);
    };
    one(&mut head, "j1");
    assert_eq!(log.repeats(), 0);
    one(&mut head, "j2");
    assert_eq!(log.repeats(), 1, "the same mask again: a marker");
    // The link keeper re-dialed between two requests.
    head.link_epoch
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    one(&mut head, "j3");
    assert_eq!(log.repeats(), 1, "full on the new connection");
    one(&mut head, "j4");
    assert_eq!(log.repeats(), 2);
    let _ = &rt;
}

/// A re-dial that fails keeps the link down and the retry spaced out: the
/// next step neither treats it as a new connection nor dials again at once.
#[test]
fn a_failed_redial_keeps_the_backoff_and_the_link_down() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let mut head = head_engine(&rt, JsonStub::new(), down, 2, 2);
    // Nothing listens on the downstream's address any more.
    rt.block_on(async { srv.lock().await.close().await });
    drop(srv);
    head.peer_disconnected = true;
    let epoch = head.link_epoch.load(std::sync::atomic::Ordering::SeqCst);
    let _ = head.step();
    assert!(
        head.redial_next.is_some(),
        "the re-dial was tried and spaced out"
    );
    let _ = head.step();
    assert_eq!(
        head.link_epoch.load(std::sync::atomic::Ordering::SeqCst),
        epoch,
        "no new connection was counted"
    );
    assert!(head.peer_disconnected, "the link is still down");
    assert!(head.redial_next.is_some(), "the backoff is kept");
}

/// The last rank, a marker it can't resolve on a stream's prompt window:
/// it answers that row with the mask-miss token at once, without opening
/// the slot or running its layers.
#[test]
fn a_stream_window_miss_at_the_last_rank_runs_no_layer() {
    use crate::dist::*;
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, cli) = l.remove(0);
    let mut tail = PipelineEngine::new(
        JsonStub::new(),
        None,
        StageTransport {
            upstream: Some(srv),
            downstream: None,
        },
        rt.handle().clone(),
        1,
        2,
        None,
    );
    assert_eq!(tail.enable_streams(2), 2);
    let words = vec![u32::MAX; VOCAB.div_ceil(32)];
    let mut cols = MaskCols::new(1, words.len());
    cols.set(0, 7, &words);
    // The sender believes the tail holds this mask; the tail is fresh.
    let send = MaskSendLink::default();
    send.record_for_tests(&words);
    rt.block_on(send_stream_open_step(
        &cli,
        3,
        1,
        &crate::sampling::SamplingConfig::default(),
        &[0.5; 4],
        1,
        4,
        Some(&cols),
        Some(&send),
    ))
    .unwrap();
    assert_eq!(send.markers_sent(), 1);
    tail.step().unwrap();
    let reply = rt.block_on(async {
        assert_eq!(
            recv_kind_client_raw(&cli).await.unwrap(),
            Some(FrameKind::StreamTokensAck)
        );
        recv_stream_tokens_ack_body_client(&cli).await.unwrap()
    });
    assert_eq!(
        reply,
        (
            3,
            MASK_ACK,
            vec![(1, i64::from(cascadia_grammar::MASK_MISS_TOKEN))]
        )
    );
    assert_eq!(tail.runner.stream_pos(1), None, "the slot was never opened");
}

// ---- the mask-support probe's own short wait -------------------------------

/// A short probe wait for tests; the real one is `MASK_PROBE_TIMEOUT`.
const TEST_PROBE: Duration = Duration::from_millis(80);

/// The wait for a probe a new stage answers at once: the real one, so a
/// loaded machine can't time it out. (`TEST_PROBE` is for probes that must
/// go unanswered.)
const ANSWERED_PROBE: Duration = cascadia_grammar::MASK_PROBE_TIMEOUT;

/// [`head_engine`] with its probe wait and its link keeper's interval set.
fn head_engine_with(
    rt: &tokio::runtime::Runtime,
    runner: JsonStub,
    down: Arc<TokioMutex<ActivationClient>>,
    ranks: u32,
    streams: usize,
    probe: Duration,
    keeper_every: Duration,
) -> PipelineEngine<JsonStub> {
    let mut head = head_engine(rt, runner, down, ranks, 0);
    head.mask_probe_timeout = probe;
    head.link_check_every = keeper_every;
    if streams > 0 {
        assert_eq!(head.enable_streams(streams), streams);
    }
    head
}

/// Submits `task` and drives it to its final chunk; returns the outcome and
/// how long it took.
fn timed(eng: &mut PipelineEngine<JsonStub>, task: GenerationTask) -> (Outcome, Duration) {
    let id = task.task_id.to_string();
    let t0 = Instant::now();
    eng.submit(task).unwrap();
    let mut out = drive(eng, &[id.as_str()]);
    (out.remove(&id).unwrap(), t0.elapsed())
}

/// A last stage on an older build (the base Pipeline worker) reads the
/// probe, can't decode it, skips it and never answers. The first json
/// request fails with the upgrade message after the probe's short wait,
/// far under a reply deadline, on the one-task path and with streams; the
/// link stays aligned, so a plain request after it gets its tokens.
#[test]
fn an_old_tail_fails_the_first_json_request_at_the_probe_wait() {
    for streams in [0, 2] {
        for i in 0..20 {
            let rt = runtime();
            let mut l = links(&rt, 1);
            let log = fixture_tail(&rt, l[0].0.clone(), true);
            let mut head = head_engine_with(
                &rt,
                JsonStub::new(),
                l.remove(0).1,
                2,
                streams,
                TEST_PROBE,
                IDLE_LINK_CHECK,
            );
            let (j, took) = timed(&mut head, json_task("j", 8));
            let e = final_chunk(&j).error.clone().expect("error chunk");
            assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{streams}/{i}: {e}");
            // A restarted new stage still loading its model is silent too.
            assert!(
                e.contains("a stage that is still loading its model answers the same way"),
                "{streams}/{i}: {e}"
            );
            assert!(j.tokens.is_empty());
            assert!(took >= TEST_PROBE, "{streams}/{i}: {took:?}");
            assert!(
                took < PipelineEngine::<JsonStub>::reply_deadline() / 4,
                "{streams}/{i}: {took:?}"
            );
            assert!(head.stage_masks.latch.is_set());
            assert_eq!(
                log.frames(),
                vec![(FrameKind::Forward, true)],
                "only the probe"
            );
            let (p, _) = timed(&mut head, plain_task("p", 4));
            assert_eq!(final_chunk(&p).error, None, "{streams}/{i}");
            assert_eq!(p.tokens, vec![u32::from(b'a'); 4], "{streams}/{i}: aligned");
            assert!(!log.died());
        }
    }
}

/// The one-task path probes a link before its first json request, then
/// masks batched prefill windows from that request on; a link with
/// evidence is never probed again.
#[test]
fn the_one_task_path_probes_a_fresh_link_once() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), false);
    let mut head = head_engine(&rt, JsonStub::batched(), l.remove(0).1, 2, 0);
    let (j1, took) = timed(&mut head, long_json_task("j1", 6));
    assert_eq!(final_chunk(&j1).error, None);
    assert!(took < Duration::from_secs(5), "{took:?}");
    assert!(head.mask_evidence);
    assert_eq!(
        log.frames()[0],
        (FrameKind::Forward, true),
        "the probe first"
    );
    assert_eq!(log.probes(), 1);
    assert_eq!(
        log.masked(FrameKind::ForwardBatchPrefill),
        1,
        "{:?}",
        log.frames()
    );
    let (j2, _) = timed(&mut head, long_json_task("j2", 6));
    assert_eq!(final_chunk(&j2).error, None);
    assert_eq!(log.probes(), 1, "evidence: no second probe");
}

/// Head → middle → older tail: the middle's shorter probe wait runs out
/// first and its unconfirmed answer reaches the head inside the head's own
/// wait.
#[test]
fn a_middle_above_an_old_tail_answers_the_probe_inside_the_heads_wait() {
    for i in 0..20 {
        let rt = runtime();
        let l = links(&rt, 2);
        let log = fixture_tail(&rt, l[1].0.clone(), true);
        let mut mid = PipelineEngine::new(
            JsonStub::new(),
            None,
            StageTransport {
                upstream: Some(l[0].0.clone()),
                downstream: Some(l[1].1.clone()),
            },
            rt.handle().clone(),
            1,
            3,
            None,
        );
        let head_wait = Duration::from_millis(300);
        mid.mask_probe_timeout = head_wait;
        std::thread::spawn(move || while mid.step().is_ok() {});
        let mut head = head_engine_with(
            &rt,
            JsonStub::new(),
            l[0].1.clone(),
            3,
            0,
            head_wait,
            IDLE_LINK_CHECK,
        );
        let (j, took) = timed(&mut head, json_task("j", 8));
        let e = final_chunk(&j).error.clone().expect("error chunk");
        assert!(
            e.contains("did not acknowledge"),
            "{i}: the middle's answer: {e}"
        );
        assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{i}: {e}");
        assert!(
            e.contains("a stage that is still loading its model answers the same way"),
            "{i}: {e}"
        );
        assert!(took < head_wait, "{i}: {took:?}");
        assert!(head.stage_masks.latch.is_set());
        assert_eq!(log.frames(), vec![(FrameKind::Forward, true)]);
    }
}

/// A slow but new tail answers the probe after the head gave up. On the
/// one-task path the next json request reads that late answer before its
/// refusal: the latch clears and the request runs. With streams, the idle
/// link keeper reads it as a late reply rather than a dead link (no
/// re-dial), and the next json request runs too.
#[test]
fn a_late_probe_answer_clears_the_latch_and_keeps_the_link() {
    for streams in [0, 2] {
        for i in 0..20 {
            let rt = runtime();
            let mut l = links(&rt, 1);
            let (late, ctl) = late_probe();
            let log = fixture_tail_full(&rt, l[0].0.clone(), false, false, Some(late));
            let down = l.remove(0).1;
            let mut head = head_engine_with(
                &rt,
                JsonStub::new(),
                down.clone(),
                2,
                streams,
                TEST_PROBE,
                Duration::from_millis(20),
            );
            let epoch = head.link_epoch.load(std::sync::atomic::Ordering::SeqCst);
            let (j1, _) = timed(&mut head, json_task("j1", 6));
            let e = final_chunk(&j1).error.clone().expect("error chunk");
            assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{streams}/{i}: {e}");
            assert!(head.stage_masks.latch.is_set());
            // The late answer lands; with streams the keeper may read it off
            // the idle link before j2 does.
            ctl.land();
            wait_late_answer_at_head(&rt, &down, &head.owed_late);
            head.mask_probe_timeout = ANSWERED_PROBE;
            let (j2, _) = timed(&mut head, json_task("j2", 6));
            assert_eq!(final_chunk(&j2).error, None, "{streams}/{i}");
            assert_eq!(
                head.link_epoch.load(std::sync::atomic::Ordering::SeqCst),
                epoch,
                "{streams}/{i}: no re-dial"
            );
            assert!(!head.stage_masks.latch.is_set());
            assert!(!head.peer_disconnected);
            assert_eq!(
                log.probes(),
                2,
                "{streams}/{i}: probed again, answered at once"
            );
            assert!(!log.died());
        }
    }
}

/// A slow but new tail answers the probe after the head gave up, and a plain
/// stream went down the link behind the probe. The late answer reaches the
/// head in front of that stream's reply, so a json request that arrives
/// meanwhile is not refused on the latch the answer clears: it waits for
/// the idle link like any json request without evidence, is probed (answered
/// at once) and runs.
#[test]
fn a_late_probe_answer_behind_a_running_stream_does_not_refuse_json() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (late, ctl) = late_probe();
    let log = fixture_tail_full(&rt, l[0].0.clone(), false, false, Some(late));
    let down = l.remove(0).1;
    let mut head = head_engine_with(
        &rt,
        JsonStub::new(),
        down.clone(),
        2,
        3,
        TEST_PROBE,
        Duration::from_secs(3600),
    );
    head.submit(json_task("j1", 6)).unwrap();
    head.submit(plain_task("p1", 40)).unwrap();
    // Until the probe gave up and p1's first frame is on the link, its
    // reply not read yet.
    let mut j1: Option<Chunk> = None;
    for _ in 0..100 {
        if j1.is_some() && !head.streams.is_empty() {
            break;
        }
        for (id, c) in head.step().unwrap() {
            if id == "j1" && c.is_final {
                j1 = Some(c);
            }
        }
    }
    let e = j1.expect("j1 final").error.expect("error chunk");
    assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{e}");
    assert!(head.stage_masks.latch.is_set());
    assert_eq!(head.streams.len(), 1, "p1 is running");
    // The late answer is on the link, in front of p1's reply.
    ctl.land();
    wait_late_answer_at_head(&rt, &down, &head.owed_late);
    head.mask_probe_timeout = ANSWERED_PROBE;
    head.submit(json_task("j2", 6)).unwrap();
    let (out, _) = drive_timeline(&mut head, &["p1", "j2"]);
    assert_eq!(final_chunk(&out["j2"]).error, None);
    assert_eq!(out["j2"].tokens.len(), 6);
    assert_eq!(final_chunk(&out["p1"]).error, None);
    assert!(!head.stage_masks.latch.is_set());
    assert_eq!(log.probes(), 2, "probed again, answered at once");
    assert!(!log.died());
}

/// The same, above an old tail that never answers the probe: the first
/// stream reply shows no late answer is coming, so the json request is
/// refused then, not held until the running stream drains.
#[test]
fn an_unanswered_probe_behind_a_running_stream_refuses_json_at_the_first_reply() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), true);
    let mut head = head_engine_with(
        &rt,
        JsonStub::new(),
        l.remove(0).1,
        2,
        3,
        TEST_PROBE,
        Duration::from_secs(3600),
    );
    head.submit(json_task("j1", 6)).unwrap();
    head.submit(plain_task("p1", 40)).unwrap();
    head.submit(json_task("j2", 6)).unwrap();
    let (out, at) = drive_timeline(&mut head, &["j1", "p1", "j2"]);
    for j in ["j1", "j2"] {
        let e = final_chunk(&out[j]).error.clone().expect("error chunk");
        assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{j}: {e}");
    }
    assert!(
        at["j2"].1 < at["p1"].1,
        "j2 refused before p1 drained: {at:?}"
    );
    assert_eq!(final_chunk(&out["p1"]).error, None);
    assert!(
        !head.owed_late.is_owed(),
        "settled by the first stream reply"
    );
    assert!(!log.died());
}

/// A latch set by an unanswered probe lasts a minute: the next json request
/// after it probes again.
#[test]
fn a_probe_latch_re_probes_after_a_minute() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), false);
    let mut head = head_engine(&rt, JsonStub::new(), l.remove(0).1, 2, 0);
    let past = Instant::now() - cascadia_grammar::MASK_PROBE_REPROBE_AFTER;
    head.stage_masks
        .latch
        .set_probe_at(past + Duration::from_secs(1));
    let (j, _) = timed(&mut head, json_task("j1", 4));
    assert_eq!(final_chunk(&j).error.as_deref(), Some(UPGRADE_EVERY_STAGE));
    assert_eq!(log.probes(), 0, "refused at once");
    head.stage_masks.latch.set_probe_at(past);
    let (j, _) = timed(&mut head, json_task("j2", 4));
    assert_eq!(final_chunk(&j).error, None);
    assert_eq!(log.probes(), 1);
}

fn soft_json_task(id: &str, max_tokens: u32) -> GenerationTask {
    GenerationTask::new(id, "hi")
        .with_max_tokens(max_tokens)
        .with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            WEATHER,
        ))
}

fn stage_unsupported_count() -> u64 {
    cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
        .with_label_values(&[cascadia_metrics::UnenforcedReason::StageUnsupported.as_str()])
        .get()
}

/// A best-effort json request on a chain with an older last stage: the
/// probe goes unanswered, the request runs unmasked instead of failing, and
/// the link latches as for any json request.
#[test]
fn a_best_effort_request_runs_unmasked_when_the_probe_goes_unanswered() {
    for streams in [0, 2] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let log = fixture_tail(&rt, l[0].0.clone(), true);
        let mut head = head_engine_with(
            &rt,
            JsonStub::new(),
            l.remove(0).1,
            2,
            streams,
            TEST_PROBE,
            IDLE_LINK_CHECK,
        );
        let before = stage_unsupported_count();
        let (j, _) = timed(&mut head, soft_json_task("j", 4));
        assert_eq!(final_chunk(&j).error, None, "{streams}");
        assert_eq!(j.tokens, vec![u32::from(b'a'); 4], "{streams}: unmasked");
        assert!(head.stage_masks.latch.is_set(), "{streams}");
        assert!(stage_unsupported_count() > before, "{streams}");
        // The old tail logs the probe as one masked Forward it skipped.
        assert_eq!(log.frames()[0], (FrameKind::Forward, true), "{streams}");
        assert!(
            log.frames().iter().skip(1).all(|(_, masked)| !masked),
            "{streams}: only the probe is masked: {:?}",
            log.frames()
        );
    }
}

/// While the link's latch refuses, a best-effort json request runs unmasked
/// at once, without a probe, where a strict one is refused. Once the latch
/// is due a re-probe, the best-effort request re-probes like a strict one.
#[test]
fn a_best_effort_request_runs_unmasked_on_a_latched_link_without_a_probe() {
    for streams in [0, 2] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let log = fixture_tail(&rt, l[0].0.clone(), false);
        let mut head = head_engine_with(
            &rt,
            JsonStub::new(),
            l.remove(0).1,
            2,
            streams,
            TEST_PROBE,
            IDLE_LINK_CHECK,
        );
        let before = stage_unsupported_count();
        head.stage_masks.latch.set_probe_at(Instant::now());
        let (j, _) = timed(&mut head, soft_json_task("j1", 4));
        assert_eq!(final_chunk(&j).error, None, "{streams}");
        assert_eq!(j.tokens, vec![u32::from(b'a'); 4], "{streams}");
        let (s, _) = timed(&mut head, json_task("s1", 4));
        assert_eq!(
            final_chunk(&s).error.as_deref(),
            Some(UPGRADE_EVERY_STAGE),
            "{streams}"
        );
        assert_eq!(log.probes(), 0, "{streams}: refused or dropped at once");
        assert!(stage_unsupported_count() > before, "{streams}");
        // Due a re-probe: the best-effort one re-probes, the new tail
        // answers, and it is enforced from then on.
        let past = Instant::now() - cascadia_grammar::MASK_PROBE_REPROBE_AFTER;
        head.stage_masks.latch.set_probe_at(past);
        let (j, _) = timed(&mut head, soft_json_task("j2", 4));
        assert_eq!(final_chunk(&j).error, None, "{streams}");
        assert_eq!(log.probes(), 1, "{streams}: the best-effort one re-probed");
        assert!(!head.stage_masks.latch.refuses(), "{streams}");
        let (s, _) = timed(&mut head, json_task("s2", 4));
        assert_eq!(final_chunk(&s).error, None, "{streams}");
        assert_eq!(log.probes(), 1, "{streams}: evidence, no more probes");
    }
}

/// An expired latch and a re-probe that goes unanswered again (an old last
/// stage): the best-effort request runs unmasked instead of failing, and the
/// link latches again.
#[test]
fn a_best_effort_re_probe_that_goes_unanswered_runs_unmasked() {
    for streams in [0, 2] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let log = fixture_tail(&rt, l[0].0.clone(), true);
        let mut head = head_engine_with(
            &rt,
            JsonStub::new(),
            l.remove(0).1,
            2,
            streams,
            TEST_PROBE,
            IDLE_LINK_CHECK,
        );
        let past = Instant::now() - cascadia_grammar::MASK_PROBE_REPROBE_AFTER;
        head.stage_masks.latch.set_probe_at(past);
        let before = stage_unsupported_count();
        let (j, _) = timed(&mut head, soft_json_task("j", 4));
        assert_eq!(final_chunk(&j).error, None, "{streams}");
        assert_eq!(j.tokens, vec![u32::from(b'a'); 4], "{streams}: unmasked");
        assert!(stage_unsupported_count() > before, "{streams}");
        assert!(head.stage_masks.latch.refuses(), "{streams}: latched again");
        assert_eq!(
            log.frames()[0],
            (FrameKind::Forward, true),
            "{streams}: the re-probe"
        );
    }
}

/// The SparseMoE and MiniMax heads read a slow stage's late acknowledged
/// probe answer before deciding a best-effort task's grammar: the answer
/// clears the latch, so the task keeps its grammar. With nothing owed and
/// the latch refusing, the best-effort task drops it and a strict one is
/// refused.
#[test]
fn a_late_probe_answer_is_read_before_a_best_effort_drop() {
    let compiled_for = |task: &GenerationTask| {
        Some(
            test_env::factory()
                .compile(task.grammar.as_ref().unwrap())
                .unwrap(),
        )
    };
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let (late, ctl) = late_probe();
    let _log = fixture_tail_full(&rt, srv, false, false, Some(late));
    let (mut masks, mut evidence) = (StageMasks::default(), false);
    let owed = crate::dist::OwedLateReply::default();
    let (r, _) = admit(&rt, &down, TEST_PROBE, &mut masks, &mut evidence, &owed);
    assert!(r.is_err());
    assert!(masks.latch.refuses());
    ctl.land();
    wait_late_answer_at_head(&rt, &down, &owed);
    let mut task = soft_json_task("j", 4);
    let mut compiled = compiled_for(&task);
    let r = check_dequeued_json(
        rt.handle(),
        Some(&down),
        &mut masks,
        &owed,
        &mut task,
        &mut compiled,
    );
    assert_eq!(r, Ok(()));
    assert!(!masks.latch.is_set(), "the late answer cleared it");
    assert!(compiled.is_some() && task.grammar.is_some());

    let mut masks = StageMasks::default();
    masks.latch.set_probe();
    let owed = crate::dist::OwedLateReply::default();
    let mut task = soft_json_task("j", 4);
    let mut compiled = compiled_for(&task);
    let r = check_dequeued_json(
        rt.handle(),
        None,
        &mut masks,
        &owed,
        &mut task,
        &mut compiled,
    );
    assert_eq!(r, Ok(()));
    assert!(
        compiled.is_none() && task.grammar.is_none(),
        "runs unmasked"
    );
    let mut task = json_task("s", 4);
    let mut compiled = compiled_for(&task);
    let r = check_dequeued_json(
        rt.handle(),
        None,
        &mut masks,
        &owed,
        &mut task,
        &mut compiled,
    );
    assert_eq!(r.unwrap_err(), UPGRADE_EVERY_STAGE);
    assert!(compiled.is_some(), "a strict task keeps it");
}

// ---- the MiniMax engine's probe, driven step by step -----------------------
//
// The SparseMoE head and its workers need model files, so the probe is
// driven through the functions they run: `admit_json_task` at the head's
// json admission, `answer_mask_probe` at a worker that read a probe.

/// The SparseMoE head's json admission, as `begin_generation_sparse` runs
/// it, with a 4-wide hidden.
fn admit(
    rt: &tokio::runtime::Runtime,
    down: &Arc<TokioMutex<ActivationClient>>,
    probe: Duration,
    masks: &mut StageMasks,
    evidence: &mut bool,
    owed: &crate::dist::OwedLateReply,
) -> (Result<(), String>, Duration) {
    let t0 = Instant::now();
    let r = rt.block_on(admit_json_task(down, 4, probe, masks, evidence, owed));
    (r, t0.elapsed())
}

/// A plain task on the link afterwards, as the SparseMoE head runs one:
/// `Reset`, a plain `Forward`, its token.
fn plain_round(
    rt: &tokio::runtime::Runtime,
    down: &Arc<TokioMutex<ActivationClient>>,
    masks: &StageMasks,
) -> i64 {
    use crate::dist::{recv_token_reply_with, send_forward, send_reset};
    let cfg = crate::sampling::SamplingConfig::default();
    rt.block_on(send_reset(down)).unwrap();
    rt.block_on(send_forward(down, 0, &cfg, &[0.5; 4], [1, 1, 4], true))
        .unwrap();
    rt.block_on(recv_token_reply_with(
        down,
        Duration::from_secs(5),
        Some(&masks.latch),
    ))
    .unwrap()
}

/// A last stage on the main build (the SparseMoE worker reads a `Forward`
/// with the original body decoder, logs the failure and goes on) gets the
/// probe: the head's json admission fails with the upgrade message after
/// the probe's short wait, the probe latch is set, and a plain task on the
/// same link gets its token.
#[test]
fn the_sparse_moe_head_fails_json_at_the_probe_wait_on_an_old_tail() {
    for i in 0..20 {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let (srv, down) = l.remove(0);
        let log = fixture_tail(&rt, srv, true);
        let (mut masks, mut evidence) = (StageMasks::default(), false);
        let owed = crate::dist::OwedLateReply::default();
        let (r, took) = admit(&rt, &down, TEST_PROBE, &mut masks, &mut evidence, &owed);
        let e = r.unwrap_err();
        assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{i}: {e}");
        assert!(
            e.contains("a stage that is still loading its model answers the same way"),
            "{i}: {e}"
        );
        assert!(took >= TEST_PROBE, "{i}: {took:?}");
        assert!(took < decode_reply_deadline() / 4, "{i}: {took:?}");
        assert!(!evidence);
        assert!(masks.latch.refuses());
        assert!(!masks
            .latch
            .refuses_at(Instant::now() + cascadia_grammar::MASK_PROBE_REPROBE_AFTER));
        assert!(owed.is_owed(), "a late answer is owed");
        // Refused at once now, no second probe.
        let (r, _) = admit(&rt, &down, TEST_PROBE, &mut masks, &mut evidence, &owed);
        assert_eq!(r.unwrap_err(), UPGRADE_EVERY_STAGE);
        assert_eq!(
            plain_round(&rt, &down, &masks),
            i64::from(b'a'),
            "{i}: aligned"
        );
        assert_eq!(
            log.frames(),
            vec![
                (FrameKind::Forward, true),
                (FrameKind::Reset, false),
                (FrameKind::Forward, false)
            ]
        );
        assert!(!log.died());
    }
}

/// A chain that masks answers at once; with that evidence the next json
/// admission sends no probe.
#[test]
fn the_sparse_moe_head_probes_a_new_link_once() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let log = fixture_tail(&rt, srv, false);
    let (mut masks, mut evidence) = (StageMasks::default(), false);
    let owed = crate::dist::OwedLateReply::default();
    let (r, took) = admit(
        &rt,
        &down,
        cascadia_grammar::MASK_PROBE_TIMEOUT,
        &mut masks,
        &mut evidence,
        &owed,
    );
    r.unwrap();
    assert!(took < Duration::from_secs(2), "{took:?}");
    assert!(evidence);
    let (r, _) = admit(
        &rt,
        &down,
        cascadia_grammar::MASK_PROBE_TIMEOUT,
        &mut masks,
        &mut evidence,
        &owed,
    );
    r.unwrap();
    assert_eq!(log.probes(), 1, "evidence: no second probe");
    assert!(!owed.is_owed());
}

/// A slow but new tail answers after the head gave up: the next json
/// admission reads the late answer before its refusal, the latch clears,
/// and the probe that follows is answered at once.
#[test]
fn the_sparse_moe_head_clears_its_latch_on_a_late_probe_answer() {
    for i in 0..20 {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let (srv, down) = l.remove(0);
        let (late, ctl) = late_probe();
        let log = fixture_tail_full(&rt, srv, false, false, Some(late));
        let (mut masks, mut evidence) = (StageMasks::default(), false);
        let owed = crate::dist::OwedLateReply::default();
        let (r, _) = admit(&rt, &down, TEST_PROBE, &mut masks, &mut evidence, &owed);
        assert!(r.is_err(), "{i}");
        ctl.land();
        wait_late_answer_at_head(&rt, &down, &owed);
        let (r, _) = admit(&rt, &down, ANSWERED_PROBE, &mut masks, &mut evidence, &owed);
        assert_eq!(r, Ok(()), "{i}");
        assert!(!masks.latch.is_set());
        assert!(evidence);
        assert_eq!(log.probes(), 2, "{i}");
        assert_eq!(
            plain_round(&rt, &down, &masks),
            i64::from(b'a'),
            "{i}: aligned"
        );
    }
}

/// The same late answer, seen where the SparseMoE and MiniMax heads first
/// check a json task they take off the queue: it is read there, so that
/// check doesn't refuse on a latch the answer already cleared.
#[test]
fn a_dequeued_json_task_reads_the_late_probe_answer_before_refusing() {
    for i in 0..20 {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let (srv, down) = l.remove(0);
        let (late, ctl) = late_probe();
        let log = fixture_tail_full(&rt, srv, false, false, Some(late));
        let (mut masks, mut evidence) = (StageMasks::default(), false);
        let owed = crate::dist::OwedLateReply::default();
        let (r, _) = admit(&rt, &down, TEST_PROBE, &mut masks, &mut evidence, &owed);
        assert!(r.is_err(), "{i}");
        assert!(masks.latch.is_set());
        ctl.land();
        wait_late_answer_at_head(&rt, &down, &owed);
        let r = refuse_dequeued_json(rt.handle(), Some(&down), &mut masks, &owed);
        assert_eq!(r, Ok(()), "{i}: the late answer cleared the latch");
        assert!(!masks.latch.is_set());
        let (r, _) = admit(&rt, &down, ANSWERED_PROBE, &mut masks, &mut evidence, &owed);
        assert_eq!(r, Ok(()), "{i}");
        assert_eq!(log.probes(), 2, "{i}");
        assert_eq!(
            plain_round(&rt, &down, &masks),
            i64::from(b'a'),
            "{i}: aligned"
        );
    }
    // Nothing owed on the link: the latch refuses as it stands.
    let rt = runtime();
    let mut masks = StageMasks::default();
    masks.latch.set_probe();
    let owed = crate::dist::OwedLateReply::default();
    let r = refuse_dequeued_json(rt.handle(), None, &mut masks, &owed);
    assert_eq!(r.unwrap_err(), UPGRADE_EVERY_STAGE);
}

/// A probe latch past its minute: the next json admission probes again.
#[test]
fn the_sparse_moe_head_re_probes_after_a_minute() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let log = fixture_tail(&rt, srv, false);
    let (mut masks, mut evidence) = (StageMasks::default(), false);
    let owed = crate::dist::OwedLateReply::default();
    let past = Instant::now() - cascadia_grammar::MASK_PROBE_REPROBE_AFTER;
    masks.latch.set_probe_at(past + Duration::from_secs(1));
    let (r, _) = admit(&rt, &down, TEST_PROBE, &mut masks, &mut evidence, &owed);
    assert_eq!(r.unwrap_err(), UPGRADE_EVERY_STAGE);
    assert_eq!(log.probes(), 0);
    masks.latch.set_probe_at(past);
    let (r, _) = admit(&rt, &down, ANSWERED_PROBE, &mut masks, &mut evidence, &owed);
    r.unwrap();
    assert_eq!(log.probes(), 1);
}

/// A SparseMoE worker that read a probe, as its frame loop runs it: read
/// and split the `Forward`, then `answer_mask_probe` (no layer runs).
fn sparse_worker_probe(
    rt: &tokio::runtime::Runtime,
    up: Arc<TokioMutex<ActivationServer>>,
    down: Option<Arc<TokioMutex<ActivationClient>>>,
    budget: Duration,
) -> std::thread::JoinHandle<()> {
    let handle = rt.handle().clone();
    std::thread::spawn(move || {
        handle.block_on(async move {
            use crate::dist::*;
            assert_eq!(
                recv_kind_server(&up).await.unwrap(),
                Some(FrameKind::Forward)
            );
            let (past, cfg, push, step) = recv_forward_step_body_server(&up).await.unwrap();
            let (hidden, _, cols) = step.split(4).unwrap();
            let cols = cols.unwrap();
            assert!(is_mask_probe(&cols));
            answer_mask_probe(
                &up,
                down.as_deref(),
                &cols,
                past,
                &cfg,
                &hidden,
                push,
                budget,
                &MaskLatch::default(),
            )
            .await
            .unwrap();
        })
    })
}

/// Head → SparseMoE middle → tail: a new tail's answer comes up through the
/// middle; above a main-build tail the middle's shorter wait runs out first
/// and its unconfirmed answer reaches the head inside the head's own wait.
#[test]
fn a_sparse_moe_middle_relays_the_probe_and_answers_inside_the_heads_wait() {
    for old in [false, true] {
        for i in 0..20 {
            let rt = runtime();
            let l = links(&rt, 2);
            let log = fixture_tail(&rt, l[1].0.clone(), old);
            let head_wait = Duration::from_millis(300);
            let mid = sparse_worker_probe(
                &rt,
                l[0].0.clone(),
                Some(l[1].1.clone()),
                crate::dist::mid_mask_budget(head_wait, 1, 3),
            );
            let (mut masks, mut evidence) = (StageMasks::default(), false);
            let owed = crate::dist::OwedLateReply::default();
            let (r, took) = admit(&rt, &l[0].1, head_wait, &mut masks, &mut evidence, &owed);
            mid.join().unwrap();
            assert_eq!(log.frames(), vec![(FrameKind::Forward, true)], "{old}/{i}");
            if old {
                let e = r.unwrap_err();
                assert!(
                    e.contains("did not acknowledge"),
                    "{i}: the middle's answer: {e}"
                );
                assert!(took < head_wait, "{i}: {took:?}");
            } else {
                r.unwrap();
                assert!(evidence);
            }
        }
    }
}

/// A SparseMoE last stage answers the probe at once with
/// `TokenAck(-1, tag, MASK_ACK)`.
#[test]
fn a_sparse_moe_tail_answers_the_probe_at_once() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let tail = sparse_worker_probe(&rt, srv, None, Duration::ZERO);
    let (mut masks, mut evidence) = (StageMasks::default(), false);
    let owed = crate::dist::OwedLateReply::default();
    let (r, took) = admit(
        &rt,
        &down,
        cascadia_grammar::MASK_PROBE_TIMEOUT,
        &mut masks,
        &mut evidence,
        &owed,
    );
    tail.join().unwrap();
    r.unwrap();
    assert!(took < Duration::from_secs(2), "{took:?}");
}

/// The SparseMoE worker's body decoder on the main build (kept verbatim as
/// `recv_forward_body_server`) reads the whole probe, fails on its tensor,
/// and the next plain `Forward` decodes: the link stays aligned.
#[test]
fn a_main_build_sparse_moe_worker_reads_the_probe_and_stays_aligned() {
    use crate::dist::*;
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let cfg = crate::sampling::SamplingConfig::default();
    let latch = MaskLatch::default();
    rt.block_on(async {
        let probe = probe_mask_support(&down, 4, TEST_PROBE, 9, &latch);
        let old = async {
            assert_eq!(
                recv_kind_server(&srv).await.unwrap(),
                Some(FrameKind::Forward)
            );
            assert!(
                recv_forward_body_server(&srv).await.is_err(),
                "fails on the tensor"
            );
        };
        let (r, ()) = tokio::join!(probe, old);
        assert!(r.is_err(), "never answered");
        send_forward(&down, 3, &cfg, &[0.5; 4], [1, 1, 4], true)
            .await
            .unwrap();
        assert_eq!(
            recv_kind_server(&srv).await.unwrap(),
            Some(FrameKind::Forward)
        );
        let (past, _, _, h, shape) = recv_forward_body_server(&srv).await.unwrap();
        assert_eq!((past, shape, h), (3, [1, 1, 4], vec![0.5; 4]));
    });
}

/// A dead downstream at a json admission is a link failure: the task fails
/// without latching and without naming an upgrade, whether the idle check
/// (a late answer owed) or the probe itself finds it.
#[test]
fn a_dead_downstream_fails_json_admission_without_a_latch() {
    for owed_first in [true, false] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let (srv, down) = l.remove(0);
        rt.block_on(async { srv.lock().await.close().await });
        drop(srv);
        let (mut masks, mut evidence) = (StageMasks::default(), false);
        let owed = crate::dist::OwedLateReply::default();
        if owed_first {
            owed.owe_until(Instant::now() + Duration::from_secs(60));
        }
        let (r, _) = admit(&rt, &down, TEST_PROBE, &mut masks, &mut evidence, &owed);
        let e = r.unwrap_err();
        assert!(!e.contains(UPGRADE_EVERY_STAGE), "{owed_first}: {e}");
        assert!(!masks.latch.is_set(), "{owed_first}: no latch");
        assert!(!evidence);
    }
}

/// A json request at the front of the stream queue finds the downstream link
/// dead: on the read of a late answer still owed (a latched link), or on the
/// probe (a link without evidence). The request fails with the link message,
/// the head marks the link down so the next step re-dials, and the plain
/// request behind it is not sent onto the dead socket, by this group or the
/// next. The one-task path (no streams, no re-dial) answers the json request
/// with the link message too, not with the upgrade message.
#[test]
fn a_dead_link_found_at_a_json_admission_is_redialed_not_reused() {
    for latched in [true, false] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let (srv, down) = l.remove(0);
        let mut head = head_engine_with(
            &rt,
            JsonStub::new(),
            down,
            2,
            0,
            TEST_PROBE,
            Duration::from_secs(3600),
        );
        if latched {
            head.stage_masks.latch.set_probe();
            head.owed_late
                .owe_until(Instant::now() + Duration::from_secs(60));
        }
        rt.block_on(async { srv.lock().await.close().await });
        drop(srv);
        head.submit(json_task("j", 6)).unwrap();
        let out = head.begin_generation().expect("j answered at its start");
        let e = out[0].1.error.clone().expect("an error chunk");
        assert!(e.starts_with(PROBE_LINK_FAILED), "one-task {latched}: {e}");
    }
    for latched in [true, false] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let (srv, down) = l.remove(0);
        let mut head = head_engine_with(
            &rt,
            JsonStub::new(),
            down,
            2,
            2,
            TEST_PROBE,
            Duration::from_secs(3600),
        );
        if latched {
            head.stage_masks.latch.set_probe();
            head.owed_late
                .owe_until(Instant::now() + Duration::from_secs(60));
        }
        // The link dies after the step's own idle check, inside the turn.
        rt.block_on(async { srv.lock().await.close().await });
        drop(srv);
        head.submit(json_task("j", 6)).unwrap();
        head.submit(plain_task("p", 8)).unwrap();
        // Every group's turn (two here), as `step` runs them after its idle
        // check.
        let out = head.step_streams_pipeline();
        let j = out
            .iter()
            .find(|(id, c)| id == "j" && c.is_final)
            .unwrap_or_else(|| panic!("{latched}: j not answered: {out:?}"));
        let e = j.1.error.clone().expect("an error chunk");
        assert!(e.starts_with(PROBE_LINK_FAILED), "{latched}: {e}");
        assert!(head.peer_disconnected, "{latched}: marked for a re-dial");
        assert!(head.streams.is_empty(), "{latched}: p was not admitted");
        assert!(
            head.pending.iter().any(|t| t.task_id == "p"),
            "{latched}: p waits for the re-dial"
        );
    }
}

/// A new downstream connection (the keeper re-dialed): a late probe answer
/// owed on the old one never comes, so the head drops it and the latch it
/// would have cleared, and the next json request probes the new link.
#[test]
fn a_new_connection_drops_the_owed_answer_and_the_latch() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let log = fixture_tail(&rt, l[0].0.clone(), false);
    let mut head = head_engine_with(
        &rt,
        JsonStub::new(),
        l.remove(0).1,
        2,
        2,
        ANSWERED_PROBE,
        Duration::from_secs(3600),
    );
    head.stage_masks.latch.set_probe();
    head.owed_late
        .owe_until(Instant::now() + Duration::from_secs(60));
    head.link_epoch
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    head.step().unwrap();
    assert!(!head.stage_masks.latch.is_set());
    assert!(!head.owed_late.is_owed());
    assert!(!head.mask_evidence);
    head.submit(json_task("j", 6)).unwrap();
    let out = drive(&mut head, &["j"]);
    assert_eq!(final_chunk(&out["j"]).error, None);
    assert_eq!(log.probes(), 1, "the new link was probed");
}

// ---- a last stage on main's build: it closes the link at the probe ---------

/// A last stage on main's build: it reads frames with the original decoders
/// and, on a frame it can't decode (the probe), drops the link and takes the
/// head's re-dialed one (main's worker re-link), instead of skipping the
/// frame as the base build does. Plain frames get `a`.
fn relinking_old_tail(
    rt: &tokio::runtime::Runtime,
    srv: Arc<TokioMutex<ActivationServer>>,
) -> Arc<TailLog> {
    use crate::dist::*;
    let log = Arc::new(TailLog::default());
    let l = log.clone();
    let handle = rt.handle().clone();
    std::thread::spawn(move || {
        handle.block_on(async move {
            loop {
                let Ok(Some(kind)) = recv_kind_server(&srv).await else {
                    return;
                };
                let sample = matches!(
                    kind,
                    FrameKind::Forward | FrameKind::StreamOpen | FrameKind::StreamDecode
                );
                let ok = match kind {
                    FrameKind::Reset => {
                        l.saw(kind, false);
                        continue;
                    }
                    FrameKind::StreamClose => {
                        recv_stream_close_body_server(&srv).await.unwrap();
                        l.saw(kind, false);
                        continue;
                    }
                    FrameKind::Forward | FrameKind::ForwardNoSample => {
                        match recv_forward_body_server(&srv).await {
                            Ok(_) => {
                                let t = if sample { i64::from(b'a') } else { -1 };
                                send_token_upstream(&srv, t).await.unwrap();
                                true
                            }
                            Err(_) => false,
                        }
                    }
                    FrameKind::StreamOpen | FrameKind::StreamFeed | FrameKind::StreamDecode => {
                        let got = match kind {
                            FrameKind::StreamOpen => recv_stream_open_body_server(&srv)
                                .await
                                .map(|(b, s, ..)| (b, vec![s])),
                            FrameKind::StreamFeed => recv_stream_feed_body_server(&srv)
                                .await
                                .map(|(b, s, ..)| (b, vec![s])),
                            _ => recv_stream_decode_body_server(&srv)
                                .await
                                .map(|(b, rows, _)| (b, rows.iter().map(|r| r.0).collect())),
                        };
                        match got {
                            Ok((bid, slots)) => {
                                if kind != FrameKind::StreamFeed {
                                    let toks: Vec<(u32, i64)> =
                                        slots.iter().map(|&s| (s, i64::from(b'a'))).collect();
                                    send_stream_tokens_upstream(&srv, bid, &toks).await.unwrap();
                                }
                                true
                            }
                            Err(_) => false,
                        }
                    }
                    _ => return,
                };
                l.saw(kind, !ok);
                if !ok {
                    // Main's worker: the failed frame drops its links; it
                    // re-accepts the re-dialed upstream.
                    l.closes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    let mut g = srv.lock().await;
                    g.disconnect().await;
                    if g.accept().await.is_err() {
                        return;
                    }
                }
            }
        })
    });
    log
}

/// A last stage on main's build closes the link when it reads the probe.
/// The first json request gets the upgrade message within seconds (not the
/// retry-it link message) and the probe latch is set; a plain request after
/// it runs on the re-dialed link; a second json request while latched gets
/// the upgrade message at once, without a second probe; after the re-probe
/// interval the next json request probes again and gets the same answer.
/// On the one-task path and with streams.
#[test]
fn a_tail_closing_the_link_at_the_probe_gets_the_upgrade_message() {
    for streams in [0, 2] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let log = relinking_old_tail(&rt, l[0].0.clone());
        let mut head = head_engine_with(
            &rt,
            JsonStub::new(),
            l.remove(0).1,
            2,
            streams,
            ANSWERED_PROBE,
            Duration::from_secs(3600),
        );
        let (j, took) = timed(&mut head, json_task("j1", 8));
        let e = final_chunk(&j).error.clone().expect("error chunk");
        assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{streams}: {e}");
        assert!(e.contains("closed the link"), "{streams}: {e}");
        assert!(j.tokens.is_empty());
        assert!(took < Duration::from_secs(5), "{streams}: {took:?}");
        assert!(head.stage_masks.latch.refuses(), "{streams}: latched");
        assert!(!head.owed_late.is_owed(), "{streams}: the link is gone");
        assert_eq!(log.closes(), 1);

        let (p, _) = timed(&mut head, plain_task("p1", 4));
        assert_eq!(final_chunk(&p).error, None, "{streams}");
        assert_eq!(p.tokens, vec![u32::from(b'a'); 4], "{streams}: re-dialed");

        let (j, _) = timed(&mut head, json_task("j2", 8));
        assert_eq!(
            final_chunk(&j).error.as_deref(),
            Some(UPGRADE_EVERY_STAGE),
            "{streams}: still latched"
        );
        assert_eq!(log.closes(), 1, "{streams}: no second probe");

        let past = Instant::now() - cascadia_grammar::MASK_PROBE_REPROBE_AFTER;
        head.stage_masks.latch.set_probe_at(past);
        let (j, _) = timed(&mut head, json_task("j3", 8));
        let e = final_chunk(&j).error.clone().expect("error chunk");
        assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{streams}: {e}");
        assert_eq!(log.closes(), 2, "{streams}: probed again");
        assert!(head.stage_masks.latch.refuses());

        let (p, _) = timed(&mut head, plain_task("p2", 4));
        assert_eq!(final_chunk(&p).error, None, "{streams}");
        assert_eq!(p.tokens, vec![u32::from(b'a'); 4], "{streams}");
    }
}

/// The SparseMoE head's json admission against a main-build tail that
/// closes the link at the probe: the upgrade message and the latch, no late
/// answer owed; the next json task is refused where the head takes it off
/// the queue, before it touches the closed link; a plain task re-dials the
/// link first, as `begin_generation_sparse` does, and runs.
#[test]
fn the_sparse_moe_head_reads_a_link_closed_at_the_probe_as_an_older_stage() {
    let rt = runtime();
    let mut l = links(&rt, 1);
    let (srv, down) = l.remove(0);
    let log = relinking_old_tail(&rt, srv);
    let (mut masks, mut evidence) = (StageMasks::default(), false);
    let owed = crate::dist::OwedLateReply::default();
    let (r, took) = admit(&rt, &down, ANSWERED_PROBE, &mut masks, &mut evidence, &owed);
    let e = r.unwrap_err();
    assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{e}");
    assert!(e.contains("closed the link"), "{e}");
    // Only an older build closes at the probe: no loading note.
    assert!(!e.contains("still loading"), "{e}");
    assert!(took < Duration::from_secs(5), "{took:?}");
    assert!(masks.latch.refuses());
    assert!(!owed.is_owed());
    assert!(!evidence);

    let r = refuse_dequeued_json(rt.handle(), Some(&down), &mut masks, &owed);
    assert_eq!(r.unwrap_err(), UPGRADE_EVERY_STAGE);
    let (r, _) = admit(&rt, &down, ANSWERED_PROBE, &mut masks, &mut evidence, &owed);
    assert_eq!(r.unwrap_err(), UPGRADE_EVERY_STAGE);
    assert_eq!(log.closes(), 1, "no second probe");

    assert_eq!(rt.block_on(relink_idle_downstream(&down)).ok(), Some(true));
    assert_eq!(plain_round(&rt, &down, &masks), i64::from(b'a'));
    let r = refuse_dequeued_json(rt.handle(), Some(&down), &mut masks, &owed);
    assert_eq!(r.unwrap_err(), UPGRADE_EVERY_STAGE, "still latched");
}

/// Head → new middle → new tail, with the tail down: the middle drops its
/// links on the probe it can't relay, and again after each re-accept while
/// its re-dial of the tail fails. Every json request meanwhile gets the
/// link message, never the upgrade message, and nothing is latched; once
/// the tail is back a json request is served.
#[test]
fn a_new_middle_above_a_down_tail_fails_json_as_a_link_not_an_upgrade() {
    for streams in [0, 2] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let (mid_up, head_down) = l.remove(0);
        // The tail's port: bound, then dropped, so it refuses until the tail
        // comes back on it.
        let tail_port = rt.block_on(async {
            let mut s = ActivationServer::new("127.0.0.1", 0);
            s.start().await.unwrap();
            s.port()
        });
        let mut mid = PipelineEngine::new(
            JsonStub::new(),
            None,
            StageTransport {
                upstream: Some(mid_up),
                downstream: Some(Arc::new(TokioMutex::new(ActivationClient::new(
                    "127.0.0.1",
                    tail_port,
                )))),
            },
            rt.handle().clone(),
            1,
            3,
            None,
        );
        if streams > 0 {
            assert_eq!(mid.enable_streams(streams), streams);
        }
        std::thread::spawn(move || while mid.step().is_ok() {});
        let mut head = head_engine_with(
            &rt,
            JsonStub::new(),
            head_down,
            3,
            streams,
            ANSWERED_PROBE,
            Duration::from_secs(3600),
        );
        for i in 0..3 {
            let (j, _) = timed(&mut head, json_task(&format!("j{i}"), 8));
            let e = final_chunk(&j).error.clone().expect("error chunk");
            assert!(!e.contains(UPGRADE_EVERY_STAGE), "{streams}/{i}: {e}");
            assert!(!head.stage_masks.latch.is_set(), "{streams}/{i}: latched");
        }
        // The tail comes back on its port.
        let tail = rt.block_on(async {
            let mut s = ActivationServer::new("127.0.0.1", tail_port);
            s.start().await.unwrap();
            Arc::new(TokioMutex::new(s))
        });
        let log = fixture_tail(&rt, tail, false);
        let t0 = Instant::now();
        loop {
            assert!(
                t0.elapsed() < Duration::from_secs(20),
                "{streams}: never served"
            );
            let (j, _) = timed(&mut head, json_task("jb", 8));
            match final_chunk(&j).error.clone() {
                None => break,
                Some(e) => {
                    assert!(!e.contains(UPGRADE_EVERY_STAGE), "{streams}: {e}");
                    assert!(!head.stage_masks.latch.is_set(), "{streams}: latched");
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        }
        assert!(log.probes() >= 1, "{streams}");
    }
}

/// Head → new middle → a main-build tail that closes the link at the probe
/// and re-accepts: json requests get the upgrade message, and every plain
/// request between them is served (the middle re-links its link below
/// after the close instead of relaying the next frame onto it).
#[test]
fn plain_requests_after_json_work_with_a_new_middle_above_a_main_tail() {
    for streams in [0, 2] {
        let rt = runtime();
        let l = links(&rt, 2);
        let log = relinking_old_tail(&rt, l[1].0.clone());
        let mut mid = PipelineEngine::new(
            JsonStub::new(),
            None,
            StageTransport {
                upstream: Some(l[0].0.clone()),
                downstream: Some(l[1].1.clone()),
            },
            rt.handle().clone(),
            1,
            3,
            None,
        );
        if streams > 0 {
            assert_eq!(mid.enable_streams(streams), streams);
        }
        std::thread::spawn(move || while mid.step().is_ok() {});
        let mut head = head_engine_with(
            &rt,
            JsonStub::new(),
            l[0].1.clone(),
            3,
            streams,
            ANSWERED_PROBE,
            Duration::from_secs(3600),
        );
        for round in 0..2 {
            let (j, _) = timed(&mut head, json_task(&format!("j{round}"), 8));
            let e = final_chunk(&j).error.clone().expect("error chunk");
            assert!(e.ends_with(UPGRADE_EVERY_STAGE), "{streams}/{round}: {e}");
            let (p, _) = timed(&mut head, plain_task(&format!("p{round}"), 4));
            assert_eq!(final_chunk(&p).error, None, "{streams}/{round}");
            assert_eq!(p.tokens, vec![u32::from(b'a'); 4], "{streams}/{round}");
            // The latch may have gone with a re-dial: the next json request
            // probes again and the tail closes again.
            head.stage_masks
                .latch
                .set_probe_at(Instant::now() - cascadia_grammar::MASK_PROBE_REPROBE_AFTER);
        }
        assert!(log.closes() >= 1, "{streams}");
    }
}

/// A new last stage that drops its link once, on the `drop_at`-th masked
/// step (1-based; a probe doesn't count), without answering, and takes the
/// head's re-dial; otherwise it answers probes and masked steps with the
/// lowest allowed token, and plain steps with `a`.
fn dropping_new_tail(
    rt: &tokio::runtime::Runtime,
    srv: Arc<TokioMutex<ActivationServer>>,
    drop_at: usize,
) -> Arc<TailLog> {
    use crate::dist::*;
    let log = Arc::new(TailLog::default());
    let l = log.clone();
    let handle = rt.handle().clone();
    std::thread::spawn(move || {
        handle.block_on(async move {
            let mut masked = 0;
            loop {
                let Ok(Some(kind)) = recv_kind_server(&srv).await else {
                    return;
                };
                let sample = matches!(kind, FrameKind::Forward | FrameKind::ForwardBatchPrefill);
                let (step, rows) = match kind {
                    FrameKind::Reset => {
                        l.saw(kind, false);
                        continue;
                    }
                    FrameKind::Forward | FrameKind::ForwardNoSample => {
                        let (_, _, _, step) = recv_forward_step_body_server(&srv).await.unwrap();
                        (step, 1)
                    }
                    FrameKind::ForwardBatchPrefill | FrameKind::ForwardBatchPrefillNoSample => {
                        let (_, n, _, step) =
                            recv_forward_batch_step_body_server(&srv).await.unwrap();
                        (step, n as usize)
                    }
                    _ => return,
                };
                let (_, _, cols) = step.split(4).unwrap();
                l.saw(kind, cols.is_some());
                match cols {
                    Some(c) if is_mask_probe(&c) => {
                        l.probes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        send_token_ack_upstream(&srv, -1, c.tag(0), MASK_ACK)
                            .await
                            .unwrap();
                    }
                    Some(c) => {
                        masked += 1;
                        if masked == drop_at {
                            l.closes.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            let mut g = srv.lock().await;
                            g.disconnect().await;
                            if g.accept().await.is_err() {
                                return;
                            }
                            continue;
                        }
                        let t = c.words(rows - 1).map_or(-1, first_allowed);
                        send_token_ack_upstream(&srv, t, c.tag(rows - 1), MASK_ACK)
                            .await
                            .unwrap();
                    }
                    None => {
                        let t = if sample { i64::from(b'a') } else { -1 };
                        send_token_upstream(&srv, t).await.unwrap();
                    }
                }
            }
        })
    });
    log
}

/// The one-task head mid json generation, on a link whose stages proved
/// they mask: the tail drops the link on a masked step (a per-token step,
/// or a masked batched prefill). The task fails with the link error, never
/// the upgrade message, and nothing is latched; the next json request runs
/// on the re-dialed link. (A tail that answers a masked step without the
/// acknowledgement still latches:
/// `an_unacknowledged_masked_step_fails_the_task_and_latches`.)
#[test]
fn a_link_drop_mid_json_generation_is_a_link_error_not_an_upgrade() {
    for batched in [false, true] {
        let rt = runtime();
        let mut l = links(&rt, 1);
        let (srv, down) = l.remove(0);
        let drop_at = if batched { 1 } else { 2 };
        let log = dropping_new_tail(&rt, srv, drop_at);
        let runner = if batched {
            JsonStub::batched()
        } else {
            JsonStub::new()
        };
        let mut head = head_engine_with(
            &rt,
            runner,
            down,
            2,
            0,
            ANSWERED_PROBE,
            Duration::from_secs(3600),
        );
        let (j, _) = timed(&mut head, long_json_task("j1", 8));
        let e = final_chunk(&j).error.clone().expect("error chunk");
        assert!(!e.contains(UPGRADE_EVERY_STAGE), "{batched}: {e}");
        assert!(!head.stage_masks.latch.is_set(), "{batched}: latched");
        assert_eq!(log.closes(), 1, "{batched}: {:?}", log.frames());
        let (j, _) = timed(&mut head, long_json_task("j2", 8));
        assert_eq!(final_chunk(&j).error, None, "{batched}");
    }
}

// ---- a best-effort grammar that fails while generating ----------------------

fn too_complex() -> u64 {
    cascadia_metrics::CONSTRAINT_UNENFORCED_TOTAL
        .with_label_values(&[cascadia_metrics::UnenforcedReason::TooComplex.as_str()])
        .get()
}

/// A json task whose grammar is best-effort (a forced tool call's).
fn soft_task(id: &str, max_tokens: u32) -> GenerationTask {
    GenerationTask::new(id, "hi")
        .with_max_tokens(max_tokens)
        .with_grammar(cascadia_types::GrammarSpec::best_effort_json_schema(
            WEATHER,
        ))
}

/// Puts every running json task's matcher in llguidance's error state, as a
/// parser limit hit mid-generation leaves it: its next mask and commit fail.
/// How many it broke.
fn break_grammars(eng: &mut PipelineEngine<JsonStub>) -> usize {
    let one = eng.active.iter_mut().filter_map(|a| a.grammar.as_mut());
    let streams = eng.streams.iter_mut().filter_map(|s| s.grammar.as_mut());
    one.chain(streams)
        .map(|gm| assert!(gm.accept(0x01).is_err()))
        .count()
}

/// [`drive`] for one task, breaking its grammar once it has produced
/// `after` tokens.
fn drive_breaking(eng: &mut PipelineEngine<JsonStub>, id: &str, after: usize) -> Outcome {
    let mut o = Outcome::default();
    let mut broken = false;
    for _ in 0..10_000 {
        if o.last.is_some() {
            assert!(broken, "the task ended before its grammar was broken");
            return o;
        }
        if !broken && o.tokens.len() >= after {
            broken = break_grammars(eng) > 0;
        }
        for (_, c) in eng.step().unwrap().into_iter().filter(|(t, _)| t == id) {
            o.tokens.extend(c.token_ids.iter().map(|&t| t as u32));
            o.text.push_str(&c.text);
            if c.is_final {
                o.last = Some(c);
            }
        }
    }
    panic!("task did not finish: {o:?}");
}

/// The tokens before the break follow the schema; after it the model's own
/// favourite (the control byte the schema forbids) runs to the budget.
fn assert_ran_on_unconstrained(o: &Outcome, after: usize, max_tokens: usize) {
    assert_eq!(final_chunk(o).error, None, "{o:?}");
    assert_eq!(o.tokens.len(), max_tokens, "{o:?}");
    let mut gm = test_env::mask(WEATHER);
    for &t in &o.tokens[..after] {
        assert!(gm.allowed(t), "token {t} before the break: {o:?}");
        gm.accept(t).unwrap();
    }
    assert_eq!(*o.tokens.last().unwrap(), 0x01, "{o:?}");
}

#[test]
fn a_best_effort_dead_end_runs_unconstrained_on_a_single_stage() {
    for streams in [0, 2] {
        let mut runner = JsonStub::new();
        runner.width = usize::from(b'{');
        let mut r = rig(runner, 1, streams);
        let before = too_complex();
        let t = soft_task("j", 6);
        let dropped = t.grammar_dropped.clone();
        r.eng.submit(t).unwrap();
        let out = drive(&mut r.eng, &["j"]);
        assert_eq!(final_chunk(&out["j"]).error, None, "streams={streams}");
        assert_eq!(out["j"].tokens, vec![0x01; 6], "streams={streams}");
        assert!(dropped.get(), "streams={streams}");
        assert!(too_complex() > before, "streams={streams}");
    }
}

#[test]
fn a_best_effort_grammar_that_fails_mid_stream_runs_unconstrained() {
    let mut r = rig(JsonStub::new(), 1, 2);
    let before = too_complex();
    let t = soft_task("j", 12);
    let dropped = t.grammar_dropped.clone();
    r.eng.submit(t).unwrap();
    let o = drive_breaking(&mut r.eng, "j", 3);
    assert_ran_on_unconstrained(&o, 3, 12);
    assert!(dropped.get());
    assert!(too_complex() > before);
}

#[test]
fn a_strict_grammar_that_fails_mid_stream_still_fails_the_task() {
    let mut r = rig(JsonStub::new(), 1, 2);
    r.eng.submit(json_task("j", 12)).unwrap();
    let o = drive_breaking(&mut r.eng, "j", 3);
    assert!(final_chunk(&o).error.is_some(), "{o:?}");
}

#[test]
fn a_best_effort_grammar_that_fails_mid_generation_on_a_chain_runs_unmasked() {
    for streams in [0, 2] {
        let mut c = chain(2, streams, JsonStub::new);
        let before = too_complex();
        let t = soft_task("j", 12);
        let dropped = t.grammar_dropped.clone();
        c.head.submit(t).unwrap();
        let o = drive_breaking(&mut c.head, "j", 3);
        assert_ran_on_unconstrained(&o, 3, 12);
        assert!(dropped.get(), "streams={streams}");
        assert!(too_complex() > before, "streams={streams}");
        assert!(!c.head.stage_masks.latch.is_set(), "streams={streams}");
        let _ = &c.rt;
    }
}

#[test]
fn a_strict_grammar_that_fails_mid_generation_on_a_chain_still_fails() {
    for streams in [0, 2] {
        let mut c = chain(2, streams, JsonStub::new);
        c.head.submit(json_task("j", 12)).unwrap();
        let o = drive_breaking(&mut c.head, "j", 3);
        assert!(final_chunk(&o).error.is_some(), "streams={streams}: {o:?}");
        let _ = &c.rt;
    }
}
