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
    /// An assistant turn's replayed reasoning, apart from `content`, for a
    /// downstream template that places it itself (llama-server's
    /// `reasoning_content`). Off the wire when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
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
    /// Decoded media, in the order their placeholders appear in `prompt`.
    /// Empty for text-only requests. An engine that cannot consume media must
    /// fail a task that carries any rather than generate from the text alone.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media: Vec<crate::MediaInput>,
    /// The API already applied the model's chat template to `prompt`. An
    /// engine that templates natively (ov-genai) must not apply it again.
    /// Set for media requests, which are always rendered API-side so each
    /// placeholder lands inside the right message.
    #[serde(default)]
    pub prompt_rendered: bool,
    /// Return reasoning as text. An engine that receives the model's
    /// reasoning on a separate channel (llama-server's
    /// `delta.reasoning_content`) streams it as text framed by the model's
    /// `<think>` / `</think>` markers instead of dropping it, so the API can
    /// split it from the answer. Off the wire when false.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reasoning_as_text: bool,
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
            media: Vec::new(),
            prompt_rendered: false,
            reasoning_as_text: false,
        }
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
            media: Vec::new(),
            prompt_rendered: false,
            reasoning_as_text: false,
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

    /// A turn's `reasoning_content` is left out of the wire form when
    /// `None`, and round-trips when set.
    #[test]
    fn chat_turn_reasoning_content_is_off_the_wire_unless_set() {
        let turn = ChatTurn {
            role: "assistant".into(),
            content: "51".into(),
            ..Default::default()
        };
        let json = serde_json::to_value(&turn).unwrap();
        assert!(json.get("reasoning_content").is_none(), "{json}");
        let set = ChatTurn {
            reasoning_content: Some("17 times 3".into()),
            ..turn
        };
        let json = serde_json::to_value(&set).unwrap();
        assert_eq!(json["reasoning_content"], "17 times 3");
        let back: ChatTurn = serde_json::from_value(json).unwrap();
        assert_eq!(back, set);
    }

    /// `reasoning_as_text` is left out of the wire form when false, so a
    /// task that does not set it serializes as before, and round-trips.
    #[test]
    fn reasoning_as_text_is_off_the_wire_unless_set() {
        let t = GenerationTask::new("t1", "hello");
        assert!(!t.reasoning_as_text);
        let json = serde_json::to_value(&t).unwrap();
        assert!(json.get("reasoning_as_text").is_none(), "{json}");
        let set = GenerationTask {
            reasoning_as_text: true,
            ..t
        };
        let json = serde_json::to_value(&set).unwrap();
        assert_eq!(json["reasoning_as_text"], true);
        let back: GenerationTask = serde_json::from_value(json).unwrap();
        assert!(back.reasoning_as_text);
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
