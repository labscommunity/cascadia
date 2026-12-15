use serde::{Deserialize, Serialize};

/// Stable per-request identifier propagated end-to-end.
pub type TaskId = String;

/// OpenAI-compatible sampling knobs, bundled so they thread through the API,
/// `GenerationTask`, and every engine as one unit. Engines that don't support
/// a given field ignore it. `temperature` and `max_tokens` stay on
/// `GenerationTask` itself (they predate this struct and have many call sites).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SamplingParams {
    /// Nucleus sampling. 1.0 (or 0.0) disables. Maps to OpenAI `top_p`.
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    /// Top-k truncation. 0 disables. Maps to OpenAI `top_k` (non-standard but
    /// widely supported).
    #[serde(default)]
    pub top_k: u32,
    /// PRNG seed. None → system entropy. Maps to OpenAI `seed`.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Penalize tokens by how often they already appeared (count-scaled).
    /// 0.0 disables. Maps to OpenAI `frequency_penalty` (range -2.0..=2.0).
    #[serde(default)]
    pub frequency_penalty: f32,
    /// Penalize tokens that appeared at all (presence, not count). 0.0
    /// disables. Maps to OpenAI `presence_penalty` (range -2.0..=2.0).
    #[serde(default)]
    pub presence_penalty: f32,
    /// Stop sequences. Generation halts (and the stop text is trimmed) when
    /// any of these is produced. Maps to OpenAI `stop` (string or array).
    #[serde(default)]
    pub stop: Vec<String>,
    /// The task's `temperature` is only the OpenAI default 1: the request
    /// set none and no flag or model file gave one. An engine with its own
    /// default (llama-server) applies that instead. Absent on the wire when
    /// false, the old behaviour: the temperature is sent.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub temperature_unset: bool,
}

fn default_top_p() -> f32 {
    1.0
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            top_p: 1.0,
            top_k: 0,
            seed: None,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            stop: Vec::new(),
            temperature_unset: false,
        }
    }
}

/// One chat turn forwarded verbatim to a downstream chat server that applies
/// its own template (sycl-llama: llama-server renders the GGUF's chat
/// template). Multimodal parts are not plumbed through this path; tool calls
/// are, in the OpenAI wire form.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct ChatTurn {
    pub role: String,
    #[serde(default)]
    pub content: String,
    /// Assistant tool calls (OpenAI wire form: `[{"id","type","function":
    /// {"name","arguments"}}]`, `arguments` as a string).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<serde_json::Value>,
    /// `tool`-role turns carry the id of the call they answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Optional participant name (multi-agent / tool messages).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// One generation request, end-to-end.
///
/// Engines that don't support a given option silently ignore it — the API
/// layer is responsible for surfacing degradation to the caller.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GenerationTask {
    pub task_id: TaskId,
    pub prompt: String,
    /// Structured chat turns. When non-empty, engines that speak to a
    /// downstream chat endpoint forward them verbatim and let the child apply
    /// its own chat template; `prompt` stays the rendered fallback for every
    /// other engine. Empty for prompt-only tasks (the legacy /v1/completions
    /// path and every non-chat request).
    #[serde(default)]
    pub messages: Vec<ChatTurn>,
    /// Tool definitions offered to the model (OpenAI wire form:
    /// `[{"type":"function","function":{...}}]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<serde_json::Value>,
    /// Caller's tool-selection directive (OpenAI wire form): `"auto"`,
    /// `"none"`, `"required"`, or `{"type":"function","function":{"name":N}}`.
    /// Engines that cannot honor it ignore it. The llama-server bridge
    /// forwards `"auto"`/`"required"`, sends `"none"` without `tools`, and
    /// translates a named choice to `"required"` with `tools` narrowed to
    /// that one function (the child drops an object form to `"auto"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<serde_json::Value>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub temperature: f32,
    /// Number of top logprobs to return per token. 0 = disabled.
    #[serde(default)]
    pub logprobs: u32,
    /// OpenAI-compatible sampling knobs (top_p / top_k / seed / penalties /
    /// stop). `temperature` above and `max_tokens` stay separate for
    /// historical reasons.
    #[serde(default)]
    pub sampling: SamplingParams,
    /// When true, the engine should expose chain-of-thought / reasoning
    /// tokens if the model supports it (DeepSeek V3.1, Qwen3, GLM-4.7,
    /// etc.).
    #[serde(default)]
    pub enable_thinking: bool,
    /// When true, the engine may execute code from the model repository.
    /// Treat as a security boundary — opt in only.
    #[serde(default)]
    pub trust_remote_code: bool,
    /// Issue-34 H.1b: the tenant this turn belongs to. The engine namespaces its KV cache by it at
    /// BOTH ends — `capture` tags the entry, `take_warm` only resumes from an entry with the same
    /// value — so one tenant can never warm-resume off another's prefix.
    ///
    /// Defaults to `""` (`kv_coordination::LOCAL_NS`), which is exactly today's single-namespace
    /// behaviour, so plumbing this through is inert until the plane starts asserting a real tenant.
    /// Landing the plane's assertion while captures are still tagged `""` would send cross-node warm
    /// pull cold for that tenant — fail-closed, but a silent performance cliff (design §12.10.0), so
    /// the two must flip together.
    #[serde(default)]
    pub tenant: String,
    /// Option B resumable generation: already-emitted assistant token-ids to
    /// force-prefix. An engine that supports resume APPENDS these to the
    /// rendered prompt-ids and accounts prefix + new against `max_tokens`
    /// (by pre-seeding its accumulator or by subtracting — see
    /// `resume_generated_seed`); one that cannot honor a forced prefix
    /// declines with a `resume_unsupported:`-prefixed error. Either way the
    /// ids are NEVER re-emitted, and never silently ignored.
    ///
    /// Wire-normalized: a legal `Some([])` payload means "not resuming" and
    /// deserializes to `None`, so `Some` ⇒ non-empty is a DATA invariant at
    /// the wire boundary (`resume_ids()` stays the accessor of record — it
    /// also covers tasks constructed in-process).
    #[serde(default, deserialize_with = "de_resume_ids")]
    pub resume_token_ids: Option<Vec<i32>>,
    /// Decision readout (docs/DECISIONS.md). `Some` ⇒ the engine prefills
    /// `decision.prompt_ids` verbatim and emits ONE final chunk carrying
    /// `Chunk::decision_logits`; `prompt`, sampling and `max_tokens` are ignored.
    /// Engines without decision support fail the task with a
    /// `decision_unsupported:`-prefixed error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decision: Option<crate::DecisionReadout>,
    /// Optional constraint on the shape of the output. `None` (the default)
    /// leaves generation unconstrained and is not serialized.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grammar: Option<GrammarSpec>,
    /// Raised by the engine when it drops this task's best-effort
    /// `grammar` ([`GenerationTask::drop_best_effort_grammar`]); the runner
    /// copies it onto the task's final chunk ([`crate::Chunk::grammar_dropped`]).
    /// Shared by every clone of the task, and never on the wire.
    #[serde(skip)]
    pub grammar_dropped: GrammarDropped,
}

/// Whether an engine dropped a task's best-effort grammar: one flag shared
/// by the task and its clones, so the caller that submitted the task can
/// read what the engine decided. Always equal to another flag: it is not
/// part of what a task asks for.
#[derive(Clone, Debug, Default)]
pub struct GrammarDropped(std::sync::Arc<std::sync::atomic::AtomicBool>);

impl GrammarDropped {
    /// Record that the grammar was dropped.
    pub fn set(&self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether the grammar was dropped.
    pub fn get(&self) -> bool {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl PartialEq for GrammarDropped {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

/// Which grammar language a [`GrammarSpec`] body is written in.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum GrammarKind {
    JsonSchema,
}

/// Backend-neutral constraint on the output. `body` is a JSON Schema as compact JSON.
/// Engines that cannot enforce it reject the task at submit or are never sent one (the API checks the server's capability);
/// a `best_effort` one is dropped instead, and the task runs unconstrained.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct GrammarSpec {
    pub kind: GrammarKind,
    pub body: String,
    /// The constraint is wanted but not required: an engine that can't apply
    /// it drops it and answers unconstrained (logged and counted) instead of
    /// refusing the task. Absent on the wire when false, so older payloads
    /// and older peers keep the strict meaning.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub best_effort: bool,
}

impl GrammarSpec {
    /// A JSON Schema constraint the engine must apply or refuse.
    pub fn json_schema(body: impl Into<String>) -> Self {
        Self {
            kind: GrammarKind::JsonSchema,
            body: body.into(),
            best_effort: false,
        }
    }

    /// A JSON Schema constraint an engine that can't apply it may drop,
    /// answering unconstrained instead of refusing the task.
    pub fn best_effort_json_schema(body: impl Into<String>) -> Self {
        Self {
            best_effort: true,
            ..Self::json_schema(body)
        }
    }
}

/// See `resume_token_ids`: `Some([])` on the wire normalizes to `None`.
fn de_resume_ids<'de, D>(d: D) -> Result<Option<Vec<i32>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<Vec<i32>>::deserialize(d)?;
    Ok(v.filter(|ids| !ids.is_empty()))
}

fn default_max_tokens() -> u32 {
    256
}

/// Append the caller's already-emitted assistant token-ids to the engine's
/// rendered prompt-ids. No-op when not resuming. Concatenation, NOT replacement —
/// the rendered prompt is KEPT as context.
pub fn append_resume_ids(prompt_ids: &mut Vec<i64>, resume: Option<&[i32]>) {
    if let Some(r) = resume {
        prompt_ids.extend(r.iter().map(|&t| t as i64));
    }
}

/// Tokens to pre-seed the engine's `generated` accumulator with on a resumed
/// turn: makes `generated.len() >= max_tokens` bound total = prefix + new, and
/// makes tail tokens decode WITH the prefix as context. Empty for a normal turn.
pub fn resume_generated_seed(resume: Option<&[i32]>) -> Vec<i64> {
    resume
        .map(|r| r.iter().map(|&t| t as i64).collect())
        .unwrap_or_default()
}

/// Peer-supplied resume ids are indices into the embedding table, so they must
/// be validated BEFORE any engine feeds them to a native runtime: a negative or
/// out-of-vocab id is an out-of-range gather in OpenVINO — crash/UB, not a typed
/// error. `vocab_size: None` skips the upper bound for engines that cannot
/// cheaply know it; the sign check always applies.
pub fn validate_resume_ids(ids: &[i32], vocab_size: Option<u32>) -> Result<(), String> {
    for (i, &id) in ids.iter().enumerate() {
        if id < 0 {
            return Err(format!("resume_token_ids[{i}] = {id} is negative"));
        }
        if let Some(v) = vocab_size {
            if id as u32 >= v {
                return Err(format!("resume_token_ids[{i}] = {id} >= vocab_size {v}"));
            }
        }
    }
    Ok(())
}

impl GenerationTask {
    /// The normalized resume prefix: `Some(&ids)` only when non-empty. Engines
    /// MUST branch on this, never on `resume_token_ids.is_some()` — a wire-legal
    /// `Some([])` is "not resuming", and predicate drift here already produced
    /// one engine forcing greedy decode on a non-resumed turn.
    pub fn resume_ids(&self) -> Option<&[i32]> {
        self.resume_token_ids.as_deref().filter(|r| !r.is_empty())
    }

    pub fn new(task_id: impl Into<TaskId>, prompt: impl Into<String>) -> Self {
        Self {
            task_id: task_id.into(),
            prompt: prompt.into(),
            messages: Vec::new(),
            tools: None,
            tool_choice: None,
            max_tokens: default_max_tokens(),
            temperature: 0.0,
            logprobs: 0,
            sampling: SamplingParams::default(),
            enable_thinking: false,
            trust_remote_code: false,
            tenant: String::new(), // LOCAL_NS — see the field doc
            resume_token_ids: None,
            decision: None,
            grammar: None,
            grammar_dropped: GrammarDropped::default(),
        }
    }

    /// Removes a best-effort grammar the engine can't apply, and records
    /// that on the task (see [`Self::grammar_dropped`]). `false`, the task
    /// untouched, when it has no grammar or a strict one.
    pub fn drop_best_effort_grammar(&mut self) -> bool {
        if !self.grammar.as_ref().is_some_and(|g| g.best_effort) {
            return false;
        }
        self.grammar = None;
        self.grammar_dropped.set();
        true
    }

    /// Issue-34 H.1b: set the tenant this turn's KV is namespaced under (both capture and resume).
    #[must_use]
    pub fn with_tenant(mut self, tenant: impl Into<String>) -> Self {
        self.tenant = tenant.into();
        self
    }

    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = max_tokens;
        self
    }

    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = temperature;
        self
    }

    pub fn with_sampling(mut self, sampling: SamplingParams) -> Self {
        self.sampling = sampling;
        self
    }

    /// Constrain the output to `g`.
    #[must_use]
    pub fn with_grammar(mut self, g: GrammarSpec) -> Self {
        self.grammar = Some(g);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar_defaults_none_and_round_trips() {
        let t = GenerationTask::new("t1", "p");
        assert_eq!(t.grammar, None);
        let json = serde_json::to_string(&t).unwrap();
        assert!(
            !json.contains("grammar"),
            "absent grammar is not serialized: {json}"
        );
        let g = GrammarSpec::json_schema(r#"{"type":"object"}"#);
        let t2 = t.with_grammar(g.clone());
        let back: GenerationTask =
            serde_json::from_str(&serde_json::to_string(&t2).unwrap()).unwrap();
        assert_eq!(back.grammar, Some(g));
        // an older payload without the field still decodes
        let mut v = serde_json::to_value(GenerationTask::new("t2", "p")).unwrap();
        v.as_object_mut().unwrap().remove("grammar");
        let old: GenerationTask = serde_json::from_value(v).unwrap();
        assert_eq!(old.grammar, None);
    }

    #[test]
    fn grammar_spec_best_effort_round_trips_and_defaults_false() {
        let strict = GrammarSpec::json_schema(r#"{"type":"object"}"#);
        assert!(!strict.best_effort);
        assert_eq!(strict.kind, GrammarKind::JsonSchema);
        let json = serde_json::to_string(&strict).unwrap();
        assert!(
            !json.contains("best_effort"),
            "a strict grammar is serialized as before: {json}"
        );
        let soft = GrammarSpec::best_effort_json_schema(r#"{"type":"array"}"#);
        assert!(soft.best_effort);
        assert_eq!(soft.body, r#"{"type":"array"}"#);
        let json = serde_json::to_string(&soft).unwrap();
        assert!(json.contains(r#""best_effort":true"#), "{json}");
        let back: GrammarSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back, soft);
        // A payload from before the field existed decodes as strict.
        let old: GrammarSpec =
            serde_json::from_str(r#"{"kind":"JsonSchema","body":"{}"}"#).unwrap();
        assert!(!old.best_effort);
    }

    /// Dropping a best-effort grammar raises the flag every clone of the
    /// task shares; a strict grammar is kept. The flag never goes on the
    /// wire.
    #[test]
    fn dropping_a_best_effort_grammar_is_seen_by_every_clone() {
        let mut soft =
            GenerationTask::new("t", "p").with_grammar(GrammarSpec::best_effort_json_schema("{}"));
        let seen = soft.clone();
        assert!(soft.drop_best_effort_grammar());
        assert_eq!(soft.grammar, None);
        assert!(seen.grammar_dropped.get());
        assert!(!serde_json::to_string(&soft)
            .unwrap()
            .contains("grammar_dropped"));
        let mut strict = GenerationTask::new("t", "p").with_grammar(GrammarSpec::json_schema("{}"));
        assert!(!strict.drop_best_effort_grammar());
        assert!(strict.grammar.is_some() && !strict.grammar_dropped.get());
        assert!(!GenerationTask::new("t", "p").drop_best_effort_grammar());
    }

    #[test]
    fn resume_token_ids_defaults_none_and_is_additive() {
        let t = GenerationTask {
            task_id: "t1".to_string(),
            prompt: "hello".to_string(),
            messages: Vec::new(),
            tools: None,
            tool_choice: None,
            max_tokens: default_max_tokens(),
            temperature: 0.0,
            logprobs: 0,
            sampling: SamplingParams::default(),
            enable_thinking: false,
            trust_remote_code: false,
            tenant: String::new(),
            resume_token_ids: None,
            decision: None,
            grammar: None,
            grammar_dropped: GrammarDropped::default(),
        };
        let json = serde_json::to_string(&t).unwrap();
        let back: GenerationTask = serde_json::from_str(&json).unwrap();
        assert_eq!(back.resume_token_ids, None);

        // Additivity: a payload encoded WITHOUT the field still decodes,
        // defaulting to None.
        let without_field = serde_json::json!({
            "task_id": "t1",
            "prompt": "hello",
        });
        let back: GenerationTask = serde_json::from_value(without_field).unwrap();
        assert_eq!(back.resume_token_ids, None);
    }

    #[test]
    fn wire_empty_resume_ids_normalize_to_none() {
        // A wire-legal `[]` means "not resuming" — the deserializer makes
        // `Some` ⇒ non-empty a data invariant so no consumer can branch on a
        // raw `is_some()` and force resume semantics onto a plain turn.
        let payload = serde_json::json!({
            "task_id": "t1",
            "prompt": "hello",
            "resume_token_ids": [],
        });
        let back: GenerationTask = serde_json::from_value(payload).unwrap();
        assert_eq!(back.resume_token_ids, None);

        let payload = serde_json::json!({
            "task_id": "t1",
            "prompt": "hello",
            "resume_token_ids": [7, 8],
        });
        let back: GenerationTask = serde_json::from_value(payload).unwrap();
        assert_eq!(back.resume_token_ids, Some(vec![7, 8]));
    }

    #[test]
    fn append_resume_ids_concatenates_and_is_noop_when_absent() {
        let mut ids = vec![1i64, 2, 3];
        append_resume_ids(&mut ids, None);
        assert_eq!(ids, vec![1, 2, 3]);
        append_resume_ids(&mut ids, Some(&[11, 12]));
        assert_eq!(ids, vec![1, 2, 3, 11, 12]);
    }

    #[test]
    fn resume_generated_seed_maps_and_defaults_empty() {
        assert_eq!(resume_generated_seed(None), Vec::<i64>::new());
        assert_eq!(resume_generated_seed(Some(&[5, 6, 7])), vec![5i64, 6, 7]);
    }
    #[test]
    fn resume_ids_normalizes_empty_to_none() {
        let mut t = GenerationTask::new("t", "p");
        assert_eq!(t.resume_ids(), None);
        t.resume_token_ids = Some(vec![]);
        assert_eq!(t.resume_ids(), None, "wire-legal Some([]) is NOT resuming");
        t.resume_token_ids = Some(vec![7]);
        assert_eq!(t.resume_ids(), Some(&[7][..]));
    }

    #[test]
    fn validate_resume_ids_bounds() {
        assert!(validate_resume_ids(&[0, 1, 2], Some(3)).is_ok());
        assert!(
            validate_resume_ids(&[3], Some(3)).is_err(),
            ">= vocab rejected"
        );
        assert!(
            validate_resume_ids(&[-1], None).is_err(),
            "negative always rejected"
        );
        assert!(
            validate_resume_ids(&[i32::MAX], None).is_ok(),
            "no vocab => only sign-checked"
        );
    }
}
