//! Mock engine for tests.
//!
//! Deterministically echoes the prompt back, one token per `step()`,
//! capped at `max_tokens`. Useful for testing the runner, API, and CLI
//! without real model weights.

use async_trait::async_trait;
use cascadia_engine::{Builder, Engine, EngineError, EngineResult, LoadStream};
use cascadia_types::{Chunk, GenerationTask, LoadProgress, PeerLayout, ShardSpec, TaskId};
use futures::stream;

/// Decision sentinel: a prompt id that fails the decision task with "mock engine failure".
pub const DECISION_FAIL_ID: u32 = 999_999;
/// Decision sentinel: a prompt id that returns non-finite logits (NaN, +inf, -inf, …).
pub const DECISION_NON_FINITE_ID: u32 = 999_998;
/// Decision sentinel: in a `require_warm` pass, fails as an evicted prefix snapshot.
pub const DECISION_EVICTED_ID: u32 = 999_997;
/// Decision sentinel: in a `needs_snapshot` pass, fails as a prefix the cache can never hold.
pub const DECISION_UNCACHEABLE_ID: u32 = 999_996;
/// openvino-genai's stateful NPU pipeline's failure for a prompt over its
/// `MAX_PROMPT_LEN`, as captured live: 1024-token cap, 6543-token prompt.
pub const NPU_PROMPT_OVER_WINDOW: &str = "openvino-genai error: Check 'data->input_ids.get_size() <= m_max_prompt_len' failed at src\\cpp\\src\\llm\\pipeline_stateful.cpp:364:\nStateful LLM pipeline on NPU may only process prompts or hold chat history up to 1024 tokens. 6543 is passed.\n Set the \"MAX_PROMPT_LEN\" config option to increase the limit.\n";

#[derive(Default)]
pub struct MockEngine {
    /// Each task with its echo cursor and where that cursor started (the
    /// resume seed's length), so its first emitted chunk is known.
    pending: Vec<(GenerationTask, usize, usize)>,
    fail_next_step: Option<String>,
}

impl MockEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Test hook: make the next `step()` return `EngineError::Backend(msg)`.
    pub fn fail_next_step(&mut self, msg: impl Into<String>) {
        self.fail_next_step = Some(msg.into());
    }
}

impl Engine for MockEngine {
    fn warmup(&mut self) {}

    fn cancel(&mut self, task_id: &TaskId) {
        // Step-wise engine: drop the task from the queue so step() stops
        // emitting its words. cancel() and step() never overlap (both
        // &mut self behind the runner mutex), so this is race-free.
        self.pending.retain(|(t, _, _)| &t.task_id != task_id);
    }

    fn submit(&mut self, task: GenerationTask) -> EngineResult<()> {
        if self
            .pending
            .iter()
            .any(|(t, _, _)| t.task_id == task.task_id)
        {
            return Ok(());
        }
        // Option B resume: the seed ids are already-emitted, so start the
        // echo cursor past them. They are never re-emitted by step().
        //
        // Id-FIDELITY, not just length: the mock's own emitted id for position
        // i is exactly `i` (see step()), so a resume seed claiming this stream
        // must be [0..K). Length-only checking let a splicer that shuffled or
        // corrupted ids pass every mock-based integration test (review).
        let seed = task.resume_ids().map(<[i32]>::to_vec).unwrap_or_default();
        if let Some((i, &bad)) = seed.iter().enumerate().find(|(i, &id)| id != *i as i32) {
            return Err(EngineError::Backend(format!(
                "mock resume seed id mismatch at {i}: got {bad}, this stream emitted {i}"
            )));
        }
        self.pending.push((task, seed.len(), seed.len()));
        Ok(())
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        if let Some(msg) = self.fail_next_step.take() {
            return Err(EngineError::Backend(msg));
        }
        if self.pending.is_empty() {
            return Ok(Vec::new());
        }
        let (task, emitted, start) = self.pending.remove(0);
        // Test sentinel: a prompt containing `__engine_error__` fails the
        // task loud (emits an error chunk) so consumers' failure paths —
        // e.g. the API's 5xx mapping — can be exercised deterministically.
        // `__engine_error_over_window__` fails it with the text openvino-genai's
        // NPU pipeline sends for a prompt over its window, as an engine
        // wraps it, so the API's over-window classification can be tested.
        if task.prompt.contains("__engine_error_over_window__") {
            return Ok(vec![(
                task.task_id.clone(),
                Chunk::error(
                    task.task_id,
                    format!("backend error: {NPU_PROMPT_OVER_WINDOW}"),
                ),
            )]);
        }
        // `__engine_error_llama_over_window__` fails it as the llama.cpp
        // engine does when llama-server refuses a prompt over its window
        // (`exceed_context_size_error`, 6543 tokens into 1024).
        if task.prompt.contains("__engine_error_llama_over_window__") {
            let err = EngineError::PromptTooLong(
                "prompt is 6543 tokens; the model's window is 1024".into(),
            );
            return Ok(vec![(
                task.task_id.clone(),
                Chunk::error(task.task_id, err.to_string()),
            )]);
        }
        if task.prompt.contains("__engine_error__") {
            return Ok(vec![(
                task.task_id.clone(),
                Chunk::error(task.task_id, "mock injected engine failure"),
            )]);
        }
        // An embedding is `[byte length, 1]`; its prompt tokens are the words.
        if let Some(texts) = &task.embedding {
            if texts.iter().any(|t| t.contains("__engine_error__")) {
                let error = Chunk::error(task.task_id.clone(), "mock injected engine failure");
                return Ok(vec![(task.task_id, error)]);
            }
            let mut chunk = Chunk::final_marker(task.task_id.clone(), "");
            let embed = |t: &String| match t.as_str() {
                "__nan__" => vec![f32::NAN, 1.0],
                t => vec![t.len() as f32, 1.0],
            };
            chunk.embeddings = Some(texts.iter().map(embed).collect());
            chunk.prompt_tokens = Some(
                texts
                    .iter()
                    .map(|t| t.split_whitespace().count() as u32)
                    .sum(),
            );
            return Ok(vec![(task.task_id, chunk)]);
        }
        // Decision tasks answer in one final chunk with deterministic logits (`-(i)`, joint
        // heads `-(i^2)/4`, so the first option always wins). The `DECISION_*_ID` sentinel
        // prompt ids exercise the API's error paths.
        if let Some(d) = &task.decision {
            // In a `require_warm` pass: its prefix snapshot was evicted.
            if d.require_warm && d.prompt_ids.contains(&DECISION_EVICTED_ID) {
                return Ok(vec![(
                    task.task_id.clone(),
                    Chunk::error(task.task_id, "decision_cold: mock snapshot evicted"),
                )]);
            }
            // In a `needs_snapshot` pass: the cache can never hold the prefix.
            if d.needs_snapshot && d.prompt_ids.contains(&DECISION_UNCACHEABLE_ID) {
                return Ok(vec![(
                    task.task_id.clone(),
                    Chunk::error(task.task_id, "decision_uncacheable: mock cache too small"),
                )]);
            }
            if d.prompt_ids.contains(&DECISION_FAIL_ID) {
                return Ok(vec![(
                    task.task_id.clone(),
                    Chunk::error(task.task_id, "mock engine failure"),
                )]);
            }
            let non_finite = d.prompt_ids.contains(&DECISION_NON_FINITE_ID);
            // A joint head (Clef) slices one logits vector per question: there the logits are
            // -(i^2)/4, not evenly spaced, so a wrong slice offset changes the softmax.
            let joint = matches!(d.head, cascadia_types::ReadoutHead::Joint { .. });
            let logits: Vec<f32> = (0..d.head.output_len())
                .map(|i| match (non_finite, i % 3) {
                    (false, _) if joint => -((i * i) as f32) / 4.0,
                    (false, _) => -(i as f32),
                    (true, 0) => f32::NAN,
                    (true, 1) => f32::INFINITY,
                    (true, _) => f32::NEG_INFINITY,
                })
                .collect();
            let chunk = Chunk::final_marker(task.task_id.clone(), "")
                .with_prompt_tokens(d.prompt_ids.len() as u32)
                .with_finish_reason(cascadia_types::FinishReason::Stop)
                .with_decision_logits(logits);
            return Ok(vec![(task.task_id, chunk)]);
        }
        let max = task.max_tokens.max(1) as usize;
        let words: Vec<&str> = task.prompt.split_whitespace().collect();
        // The mock's "tokens" are the prompt's words: the count rides the
        // first emitted chunk and the final one.
        let prompt_tokens = words.len() as u32;
        if emitted >= max || emitted >= words.len() {
            // Distinguish the stop reason like a real engine: exhausting the
            // prompt's words is a natural `stop`; hitting the token cap first
            // is `length`. Lets the API's finish_reason path be tested without
            // a real model.
            let reason = if emitted >= words.len() {
                cascadia_types::FinishReason::Stop
            } else {
                cascadia_types::FinishReason::Length
            };
            return Ok(vec![(
                task.task_id.clone(),
                Chunk::final_marker(task.task_id, "")
                    .with_finish_reason(reason)
                    .with_prompt_tokens(prompt_tokens),
            )]);
        }
        let token = words[emitted].to_string();
        let mut chunk = Chunk::token(&task.task_id, emitted as i64, token + " ")
            .with_token_ids(vec![emitted as i64]);
        if emitted == start {
            chunk = chunk.with_prompt_tokens(prompt_tokens);
        }
        let task_id = task.task_id.clone();
        self.pending.push((task, emitted + 1, start));
        Ok(vec![(task_id, chunk)])
    }
}

#[derive(Default)]
pub struct MockBuilder {
    connected: bool,
    loaded: bool,
}

impl MockBuilder {
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl Builder for MockBuilder {
    async fn connect(&mut self, _peers: PeerLayout) -> EngineResult<()> {
        self.connected = true;
        Ok(())
    }

    async fn load(&mut self, _shard: ShardSpec) -> EngineResult<LoadStream> {
        self.loaded = true;
        let progress = vec![
            LoadProgress::message("mock load: starting"),
            LoadProgress::ready(),
        ];
        Ok(Box::pin(stream::iter(progress)))
    }

    fn build(self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        if !self.loaded {
            return Err(EngineError::NotLoaded);
        }
        Ok(Box::new(MockEngine::new()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cascadia_types::{PeerLayout, ShardSpec};

    #[tokio::test]
    async fn build_after_connect_and_load() {
        let mut builder = MockBuilder::new();
        builder.connect(PeerLayout::single_stage()).await.unwrap();
        let _stream = builder
            .load(ShardSpec::single_stage("m", "CPU"))
            .await
            .unwrap();
        let engine = Box::new(builder).build().expect("build should succeed");
        let _ = engine; // moved
    }

    #[tokio::test]
    async fn build_before_load_errors() {
        let mut builder = MockBuilder::new();
        builder.connect(PeerLayout::single_stage()).await.unwrap();
        let res = Box::new(builder).build();
        assert!(matches!(res, Err(EngineError::NotLoaded)));
    }

    #[test]
    fn submit_then_step_emits_words() {
        let mut e = MockEngine::new();
        e.submit(GenerationTask::new("t1", "the quick brown fox").with_max_tokens(2))
            .unwrap();
        let mut emitted = Vec::new();
        for _ in 0..6 {
            for (_, chunk) in e.step().unwrap() {
                emitted.push(chunk);
            }
        }
        // Two tokens then a final marker.
        assert_eq!(emitted.len(), 3);
        assert!(emitted[0].text.starts_with("the"));
        assert!(emitted[1].text.starts_with("quick"));
        assert!(emitted[2].is_final);
    }

    #[test]
    fn prompt_tokens_ride_the_first_and_the_final_chunk() {
        // The prompt count (the prompt's words) is known up front.
        let mut e = MockEngine::new();
        e.submit(GenerationTask::new("t1", "the quick brown").with_max_tokens(8))
            .unwrap();
        let mut emitted = Vec::new();
        for _ in 0..6 {
            emitted.extend(e.step().unwrap().into_iter().map(|(_, c)| c));
        }
        let counts: Vec<Option<u32>> = emitted.iter().map(|c| c.prompt_tokens).collect();
        assert_eq!(counts, [Some(3), None, None, Some(3)]);
        assert!(emitted[3].is_final);
    }

    #[test]
    fn cancel_drops_pending_task_and_stops_emission() {
        let mut e = MockEngine::new();
        e.submit(GenerationTask::new("t1", "the quick brown fox jumps").with_max_tokens(64))
            .unwrap();
        // One token out, then cancel mid-generation.
        let first = e.step().unwrap();
        assert_eq!(first.len(), 1);
        assert!(first[0].1.text.starts_with("the"));
        e.cancel(&"t1".to_string());
        // Task is gone — no further compute / emission.
        assert!(e.step().unwrap().is_empty());
        // Cancelling an unknown id is a harmless no-op.
        e.cancel(&"nope".to_string());
    }

    #[test]
    fn duplicate_submit_is_noop() {
        let mut e = MockEngine::new();
        e.submit(GenerationTask::new("t1", "hi")).unwrap();
        e.submit(GenerationTask::new("t1", "hi")).unwrap();
        // We should still have exactly one task pending.
        let chunks = e.step().unwrap();
        assert!(!chunks.is_empty());
    }

    #[test]
    fn cancel_pending_task_removes_it() {
        let mut e = MockEngine::new();
        e.submit(GenerationTask::new("t1", "alpha bravo")).unwrap();
        e.submit(GenerationTask::new("t2", "charlie delta"))
            .unwrap();
        e.cancel(&"t1".to_string());
        // Only t2 ever emits; t1 is gone.
        for _ in 0..8 {
            for (tid, _) in e.step().unwrap() {
                assert_eq!(tid, "t2");
            }
        }
    }

    #[test]
    fn cancel_active_task_lets_next_task_activate_immediately() {
        let mut e = MockEngine::new();
        e.submit(GenerationTask::new("t1", "alpha bravo charlie").with_max_tokens(8))
            .unwrap();
        // t1 is mid-generation (one token emitted).
        assert_eq!(e.step().unwrap()[0].0, "t1");
        e.cancel(&"t1".to_string());
        e.submit(GenerationTask::new("t2", "delta echo").with_max_tokens(8))
            .unwrap();
        // The very next step serves t2 — no draining of the abandoned t1.
        assert_eq!(e.step().unwrap()[0].0, "t2");
    }

    #[test]
    fn resume_emits_only_tail_tokens() {
        let mut e = MockEngine::new();
        // Prompt echoes to [a b c d]; resume_token_ids covers [a b] (the
        // mock's own ids for the first two positions), so only c/d are new.
        let mut task = GenerationTask::new("t1", "a b c d").with_max_tokens(64);
        task.resume_token_ids = Some(vec![0, 1]);
        e.submit(task).unwrap();
        let mut emitted = Vec::new();
        for _ in 0..8 {
            for (_, chunk) in e.step().unwrap() {
                emitted.push(chunk);
            }
        }
        // Exactly 2 new tokens (c, d) then a final marker — the prefix a/b
        // is never re-emitted.
        assert_eq!(emitted.len(), 3);
        assert!(emitted[0].text.starts_with('c'));
        assert!(emitted[1].text.starts_with('d'));
        assert!(emitted[2].is_final);
    }

    #[test]
    fn resume_with_wrong_ids_is_rejected() {
        let mut e = MockEngine::new();
        let mut task = GenerationTask::new("t1", "a b c d").with_max_tokens(64);
        // Shuffled ids: right length, wrong content — a corrupted accumulator.
        task.resume_token_ids = Some(vec![1, 0]);
        assert!(
            e.submit(task).is_err(),
            "length-only consumption would have accepted a corrupt prefix"
        );
    }

    #[test]
    fn resume_at_full_budget_emits_zero_new_tokens() {
        let mut e = MockEngine::new();
        // The seed alone exhausts max_tokens, so the task finals immediately
        // with no new tokens. The prompt has MORE words than the budget so the
        // finish reason provably comes from the BUDGET branch (Length), not
        // word exhaustion (Stop) — with a 4-word prompt both conditions were
        // true and the tie-break masked which branch fired.
        let mut task = GenerationTask::new("t1", "a b c d e f").with_max_tokens(4);
        task.resume_token_ids = Some(vec![0, 1, 2, 3]);
        e.submit(task).unwrap();
        let emitted = e.step().unwrap();
        assert_eq!(emitted.len(), 1);
        assert!(emitted[0].1.is_final);
        assert_eq!(
            emitted[0].1.finish_reason,
            Some(cascadia_types::FinishReason::Length),
            "an exhausted resume budget is a Length stop, like every real engine"
        );
    }

    #[test]
    fn injected_step_error_surfaces_as_err() {
        let mut e = MockEngine::new();
        e.submit(GenerationTask::new("t1", "hello world")).unwrap();
        e.fail_next_step("boom");
        let res = e.step();
        assert!(matches!(res, Err(EngineError::Backend(ref m)) if m == "boom"));
        // Error is one-shot; the engine resumes on the next step.
        assert!(!e.step().unwrap().is_empty());
    }

    #[test]
    fn decision_task_returns_one_final_chunk_with_logits() {
        let mut e = MockEngine::new();
        let mut t = GenerationTask {
            task_id: "d1".into(),
            prompt: String::new(),
            messages: Vec::new(),
            tools: None,
            tool_choice: None,
            max_tokens: 8,
            temperature: 0.0,
            logprobs: 0,
            sampling: Default::default(),
            enable_thinking: false,
            trust_remote_code: false,
            tenant: String::new(),
            resume_token_ids: None,
            decision: None,
            embedding: None,
        };
        t.decision = Some(cascadia_types::DecisionReadout {
            prompt_ids: vec![5, 6, 7, 8],
            head: cascadia_types::ReadoutHead::Verbalizer {
                token_ids: vec![1, 2, 3],
            },
            cache_prefix: None,
            require_warm: false,
            needs_snapshot: false,
        });
        e.submit(t).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out.len(), 1);
        let c = &out[0].1;
        assert!(c.is_final);
        assert_eq!(c.decision_logits, Some(vec![0.0, -1.0, -2.0]));
        assert_eq!(c.prompt_tokens, Some(4));
        assert!(e.step().unwrap().is_empty());
    }

    #[test]
    fn decision_task_with_sentinel_id_fails() {
        let mut e = MockEngine::new();
        let t = GenerationTask {
            task_id: "d2".into(),
            prompt: String::new(),
            messages: Vec::new(),
            tools: None,
            tool_choice: None,
            max_tokens: 8,
            temperature: 0.0,
            logprobs: 0,
            sampling: Default::default(),
            enable_thinking: false,
            trust_remote_code: false,
            tenant: String::new(),
            resume_token_ids: None,
            embedding: None,
            decision: Some(cascadia_types::DecisionReadout {
                prompt_ids: vec![5, DECISION_FAIL_ID],
                head: cascadia_types::ReadoutHead::Verbalizer { token_ids: vec![1] },
                cache_prefix: None,
                require_warm: false,
                needs_snapshot: false,
            }),
        };
        e.submit(t).unwrap();
        let out = e.step().unwrap();
        assert_eq!(out.len(), 1, "one error chunk, nothing else");
        let c = &out[0].1;
        assert_eq!(c.error.as_deref(), Some("mock engine failure"));
        assert_eq!(
            c.decision_logits, None,
            "a failed decision carries no logits"
        );
        assert!(e.step().unwrap().is_empty(), "the task is finished");
    }

    #[test]
    fn decision_task_with_non_finite_sentinel_returns_nan_and_inf() {
        let mut e = MockEngine::new();
        let t = GenerationTask {
            task_id: "d3".into(),
            prompt: String::new(),
            messages: Vec::new(),
            tools: None,
            tool_choice: None,
            max_tokens: 8,
            temperature: 0.0,
            logprobs: 0,
            sampling: Default::default(),
            enable_thinking: false,
            trust_remote_code: false,
            tenant: String::new(),
            resume_token_ids: None,
            embedding: None,
            decision: Some(cascadia_types::DecisionReadout {
                prompt_ids: vec![5, DECISION_NON_FINITE_ID],
                head: cascadia_types::ReadoutHead::Verbalizer {
                    token_ids: vec![1, 2, 3],
                },
                cache_prefix: None,
                require_warm: false,
                needs_snapshot: false,
            }),
        };
        e.submit(t).unwrap();
        let out = e.step().unwrap();
        let l = out[0].1.decision_logits.clone().unwrap();
        assert!(l[0].is_nan());
        assert_eq!(l[1..], [f32::INFINITY, f32::NEG_INFINITY]);
    }
}
