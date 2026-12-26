//! `POST /v1/messages` and `/v1/messages/count_tokens` bodies.
//!
//! Every field and content block has one outcome: honoured, accepted because
//! ignoring it cannot change what the client relies on, or refused by name.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use serde_json::value::RawValue;

use crate::json::{child, is_string, list, object, string, Obj};
use crate::ApiError;

type Result<T> = std::result::Result<T, ApiError>;

/// The `anthropic-version` a request was written for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version {
    V2023_06_01,
    V2026_10_21,
}

impl Version {
    /// A missing header reads as `2023-06-01`, the version every client before
    /// `2026-10-21` was written for.
    pub fn from_header(value: Option<&str>) -> Result<Self> {
        match value.map(str::trim) {
            None | Some("" | "2023-06-01") => Ok(Self::V2023_06_01),
            Some("2026-10-21") => Ok(Self::V2026_10_21),
            Some(other) => Err(ApiError::field(
                "anthropic-version",
                format!("`{other}` is not supported; use 2023-06-01 or 2026-10-21"),
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    /// The arguments object, as the client wrote it.
    pub input: String,
}

/// The conversation in order. Consecutive messages of one role are one turn;
/// the results of a turn come before its text.
#[derive(Clone, Debug, PartialEq)]
pub enum Turn {
    System(String),
    User(String),
    Assistant {
        text: String,
        /// The turn's `thinking` blocks, joined.
        thinking: String,
        calls: Vec<Call>,
    },
    ToolResult {
        id: String,
        /// The function the result answers.
        name: String,
        text: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: Option<String>,
    /// The JSON schema, as the client wrote it.
    pub schema: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    /// At least one call.
    Any,
    /// A call to this tool.
    Tool(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Thinking {
    #[default]
    Off,
    On {
        /// `display: "omitted"`: the client wants the block but not its text.
        hide: bool,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Request {
    pub model: String,
    /// 0 when counting tokens.
    pub max_tokens: u32,
    pub stream: bool,
    pub turns: Vec<Turn>,
    /// The tools the model may see: a deferred one only once a
    /// `tool_reference` has named it.
    pub tools: Vec<Tool>,
    pub tool_choice: ToolChoice,
    /// `disable_parallel_tool_use`.
    pub single_call: bool,
    pub stop_sequences: Vec<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub thinking: Thinking,
    pub effort: Option<String>,
    /// `output_config.format`'s JSON schema.
    pub json_schema: Option<String>,
}

/// What the engine serving a model can enforce.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Features {
    /// `tool_choice` `any` and `tool` force a call.
    pub forced_tool_choice: bool,
    /// The reply is held to a JSON schema.
    pub json_schema: bool,
}

impl Request {
    /// Refuses what the client relies on and this engine cannot enforce.
    pub fn check(&self, features: Features) -> Result<()> {
        if !features.forced_tool_choice
            && matches!(self.tool_choice, ToolChoice::Any | ToolChoice::Tool(_))
        {
            return Err(ApiError::field(
                "tool_choice",
                "type \"tool\" and \"any\" are not supported for this model.",
            ));
        }
        let callable = !self.tools.is_empty() && self.tool_choice != ToolChoice::None;
        // No engine here holds the text to a schema and leaves calls free.
        if self.json_schema.is_some() && (!features.json_schema || callable) {
            return Err(ApiError::extra_input("output_config.format"));
        }
        Ok(())
    }
}

pub fn parse_messages(body: &[u8], version: Version) -> Result<Request> {
    parse(body, version, false)
}

/// A `count_tokens` body: the same prompt fields, and none of the sampling ones.
pub fn parse_count(body: &[u8], version: Version) -> Result<Request> {
    parse(body, version, true)
}

fn parse(body: &[u8], version: Version, counting: bool) -> Result<Request> {
    let text = std::str::from_utf8(body)
        .map_err(|_| ApiError::new(400, "The request body is not valid UTF-8"))?;
    let mut o = Obj::root(text)?;
    let model = o.require_string("model")?;
    if o.take("thread").is_some() {
        return Err(ApiError::no_threads());
    }
    let mut max_tokens = 0;
    let mut stream = false;
    let mut stop_sequences = Vec::new();
    let (mut temperature, mut top_p, mut top_k) = (None, None, None);
    if !counting {
        let max = match o.uint("max_tokens")? {
            Some(0) => {
                return Err(ApiError::field(
                    "max_tokens",
                    "Input should be greater than or equal to 1",
                ))
            }
            Some(n) => n,
            None => return Err(ApiError::field("max_tokens", "Field required")),
        };
        max_tokens = u32::try_from(max).unwrap_or(u32::MAX);
        stream = o.bool("stream")?;
        if let Some(raw) = o.take("stop_sequences") {
            for (i, s) in list(raw, "stop_sequences")?.into_iter().enumerate() {
                stop_sequences.push(string(s, &format!("stop_sequences.{i}"))?);
            }
            stop_sequences.retain(|s| !s.is_empty());
        }
        // `2026-10-21` removed them; left untaken they are refused by name.
        if version == Version::V2023_06_01 {
            temperature = o.unit("temperature")?;
            top_p = o.unit("top_p")?;
            top_k = o
                .uint("top_k")?
                .map(|k| u32::try_from(k).unwrap_or(u32::MAX));
        }
        // Nothing here depends on who the user is or how a request is billed.
        o.ignore(&["metadata"]);
        one_of(&mut o, "service_tier", &["auto", "standard_only"])?;
    }
    if o.string("speed")?.is_some_and(|s| s != "standard") {
        return Err(ApiError::field("speed", "only `standard` is supported"));
    }
    // Prefix caching is automatic.
    o.ignore(&["cache_control"]);
    context_management(&mut o)?;

    let thinking = thinking(&mut o, max_tokens, counting)?;
    let (effort, mut json_schema) = output_config(&mut o)?;
    // The beta form of `output_config.format`.
    if let Some(format) = o.object("output_format")? {
        json_schema = Some(schema_format(format)?);
    }

    let system = system_text(&mut o)?;
    let messages = o.require("messages")?;
    let (turns, revealed, turn_effort) = Conversation::read(messages, version, system)?;
    let tools = match o.take("tools") {
        Some(raw) => tools(raw, &revealed)?,
        None => Vec::new(),
    };
    let (tool_choice, single_call) = tool_choice(&mut o, &tools)?;
    o.finish()?;
    Ok(Request {
        model,
        max_tokens,
        stream,
        turns,
        tools,
        tool_choice,
        single_call,
        stop_sequences,
        temperature,
        top_p,
        top_k,
        thinking,
        effort: turn_effort.or(effort),
        json_schema,
    })
}

/// `Input should be 'a', 'b' or 'c'`.
fn one_of(o: &mut Obj<'_>, name: &str, allowed: &[&str]) -> Result<Option<String>> {
    let at = o.at(name);
    let value = o.string(name)?;
    if let Some(v) = &value {
        if !allowed.contains(&v.as_str()) {
            let quoted: Vec<_> = allowed.iter().map(|a| format!("'{a}'")).collect();
            let (last, rest) = quoted.split_last().expect("a closed vocabulary");
            return Err(ApiError::field(
                at,
                format!("Input should be {} or {last}", rest.join(", ")),
            ));
        }
    }
    Ok(value)
}

/// Clearing old thinking is already up to the chat template, so asking for it
/// changes nothing. Any other edit would silently not happen: refused in the
/// text that makes Claude Code send the request again without the field.
fn context_management(o: &mut Obj<'_>) -> Result<()> {
    let refuse = || ApiError::extra_input("context_management");
    let Some(mut cm) = o.object("context_management")? else {
        return Ok(());
    };
    if let Some(edits) = cm.take("edits") {
        for edit in list(edits, "context_management.edits")? {
            let kind = Obj::new(edit, "context_management.edits")?.string("type")?;
            if kind.as_deref() != Some("clear_thinking_20251015") {
                return Err(refuse());
            }
        }
    }
    cm.finish().map_err(|_| refuse())
}

fn thinking(o: &mut Obj<'_>, max_tokens: u32, counting: bool) -> Result<Thinking> {
    let Some(mut t) = o.object("thinking")? else {
        return Ok(Thinking::Off);
    };
    let kind = t.require_string("type")?;
    let mut t = t.tagged(&kind);
    let hide = one_of(&mut t, "display", &["summarized", "omitted"])?.as_deref() == Some("omitted");
    let thinking = match kind.as_str() {
        "disabled" => Thinking::Off,
        "adaptive" => Thinking::On { hide },
        "enabled" => {
            let at = t.at("budget_tokens");
            match t.uint("budget_tokens")? {
                None => return Err(ApiError::field(at, "Field required")),
                Some(n) if n < 1024 => {
                    return Err(ApiError::field(
                        at,
                        "Input should be greater than or equal to 1024",
                    ))
                }
                Some(n) if !counting && n >= u64::from(max_tokens) => {
                    return Err(ApiError::new(
                        400,
                        "`max_tokens` must be greater than `thinking.budget_tokens`.",
                    ))
                }
                Some(_) => Thinking::On { hide },
            }
        }
        _ => {
            return Err(ApiError::new(
                400,
                format!("\"thinking.type.{kind}\" is not supported for this model."),
            ))
        }
    };
    t.finish()?;
    Ok(thinking)
}

fn output_config(o: &mut Obj<'_>) -> Result<(Option<String>, Option<String>)> {
    let Some(mut c) = o.object("output_config")? else {
        return Ok((None, None));
    };
    let schema = c.object("format")?.map(schema_format).transpose()?;
    Ok((effort(c)?, schema))
}

/// The `effort` of an `output_config` that holds nothing else.
fn effort(mut c: Obj<'_>) -> Result<Option<String>> {
    let effort = one_of(&mut c, "effort", &["low", "medium", "high", "xhigh", "max"])?;
    c.finish()?;
    Ok(effort)
}

fn schema_format(mut f: Obj<'_>) -> Result<String> {
    if f.require_string("type")? != "json_schema" {
        return Err(ApiError::field(
            f.at("type"),
            "Input should be 'json_schema'",
        ));
    }
    let schema = object(f.require("schema")?, &f.at("schema"))?;
    f.finish()?;
    Ok(schema.to_owned())
}

/// Claude Code opens the system prompt with its own bookkeeping line. It says
/// nothing to the model, and older versions change it on every request, which
/// would defeat prefix caching.
const CLIENT_BOOKKEEPING: &str = "x-anthropic-billing-header:";

fn system_text(o: &mut Obj<'_>) -> Result<String> {
    let Some(raw) = o.take("system") else {
        return Ok(String::new());
    };
    if is_string(raw) {
        return string(raw, "system");
    }
    let mut parts = Vec::new();
    for (i, block) in list(raw, "system")?.into_iter().enumerate() {
        let text = only_text(block, &format!("system.{i}"))?;
        if !text.starts_with(CLIENT_BOOKKEEPING) {
            parts.push(text);
        }
    }
    Ok(join(parts))
}

/// Text blocks of one turn, one per line. Empty ones are dropped.
fn join(mut parts: Vec<String>) -> String {
    parts.retain(|p| !p.is_empty());
    parts.join("\n")
}

fn unexpected_tag(path: &str, kind: &str, expected: &str) -> ApiError {
    ApiError::field(
        path,
        format!(
            "Input tag '{kind}' found using 'type' does not match any of the expected tags: \
             {expected}"
        ),
    )
}

fn only_text(raw: &RawValue, path: &str) -> Result<String> {
    let mut b = Obj::new(raw, path)?;
    match b.require_string("type")?.as_str() {
        "text" => text_block(b, false),
        kind => Err(unexpected_tag(path, kind, "'text'")),
    }
}

fn text_block(b: Obj<'_>, refuse_citations: bool) -> Result<String> {
    let mut b = b.tagged("text");
    let text = b.require_string("text")?;
    if refuse_citations {
        let at = b.at("citations");
        if let Some(raw) = b.take("citations") {
            if !list(raw, &at)?.is_empty() {
                return Err(ApiError::extra_input(at));
            }
        }
    }
    b.ignore(&["cache_control", "citations"]);
    b.finish()?;
    Ok(text)
}

fn tools(raw: &RawValue, revealed: &HashSet<String>) -> Result<Vec<Tool>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for (i, raw) in list(raw, "tools")?.into_iter().enumerate() {
        let path = format!("tools.{i}");
        let mut t = Obj::new(raw, &path)?;
        if let Some(kind) = t.string("type")? {
            if kind != "custom" {
                return Err(unexpected_tag(&path, &kind, "'custom'"));
            }
        }
        let mut t = t.tagged("custom");
        let name = t.require_string("name")?;
        check_name(&name, &t.at("name"))?;
        if !seen.insert(name.clone()) {
            return Err(ApiError::field("tools", "Tool names must be unique."));
        }
        let mut description = t.string("description")?.filter(|d| !d.is_empty());
        let schema = object(t.require("input_schema")?, &t.at("input_schema"))?;
        // Not held to: clients send it unasked and stop at a refusal.
        t.bool("strict")?;
        let deferred = t.bool("defer_loading")?;
        let at = t.at("input_examples");
        if let Some(raw) = t.take("input_examples") {
            let examples: Vec<_> = list(raw, &at)?.into_iter().map(RawValue::get).collect();
            if !examples.is_empty() {
                let shown = format!("Example inputs:\n{}", examples.join("\n"));
                description = Some(match description {
                    Some(d) => format!("{d}\n\n{shown}"),
                    None => shown,
                });
            }
        }
        let at = t.at("allowed_callers");
        if let Some(raw) = t.take("allowed_callers") {
            for caller in list(raw, &at)? {
                // Any other caller is Anthropic's code execution sandbox.
                if string(caller, &at)? != "direct" {
                    return Err(ApiError::field(at, "only `direct` is supported"));
                }
            }
        }
        t.ignore(&["cache_control", "eager_input_streaming"]);
        t.finish()?;
        if !deferred || revealed.contains(&name) {
            out.push(Tool {
                name,
                description,
                schema: schema.to_owned(),
            });
        }
    }
    Ok(out)
}

fn check_name(name: &str, path: &str) -> Result<()> {
    if name.is_empty() {
        return Err(ApiError::field(
            path,
            "String should have at least 1 character",
        ));
    }
    if name.len() > 128 {
        return Err(ApiError::field(
            path,
            "String should have at most 128 characters",
        ));
    }
    if !is_id(name) {
        return Err(ApiError::field(
            path,
            "String should match pattern '^[a-zA-Z0-9_-]{1,128}$'",
        ));
    }
    Ok(())
}

fn is_id(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn tool_choice(o: &mut Obj<'_>, tools: &[Tool]) -> Result<(ToolChoice, bool)> {
    let Some(mut c) = o.object("tool_choice")? else {
        return Ok((ToolChoice::Auto, false));
    };
    let kind = c.require_string("type")?;
    let choice = match kind.as_str() {
        "auto" => ToolChoice::Auto,
        "none" => ToolChoice::None,
        "any" if tools.is_empty() => {
            return Err(ApiError::field(
                "tool_choice",
                "`any` needs at least one entry in `tools`",
            ))
        }
        "any" => ToolChoice::Any,
        "tool" => {
            let name = c.require_string("name")?;
            if !tools.iter().any(|t| t.name == name) {
                return Err(ApiError::field(
                    "tool_choice",
                    format!("Tool '{name}' not found in provided tools"),
                ));
            }
            ToolChoice::Tool(name)
        }
        kind => {
            return Err(unexpected_tag(
                "tool_choice",
                kind,
                "'auto', 'any', 'tool', 'none'",
            ))
        }
    };
    let single = c.bool("disable_parallel_tool_use")?;
    c.finish()?;
    Ok((choice, single))
}

/// The messages read so far, one open turn at a time.
struct Conversation {
    version: Version,
    turns: Vec<Turn>,
    system: Vec<String>,
    open: Open,
    /// The calls of the last assistant turn, awaiting their results.
    awaiting: Awaiting,
    /// Where those calls were made, for the error naming them.
    called_at: usize,
    /// Tools named by a `tool_reference`.
    revealed: HashSet<String>,
    /// The latest effort a system message set.
    effort: Option<String>,
}

/// Calls by id, so that thousands of results are matched in one pass over them.
#[derive(Default)]
struct Awaiting {
    /// Each call's id and tool, in order; `None` once its result came.
    calls: Vec<Option<(String, String)>>,
    /// Where in `calls` each id waits, the last one first.
    by_id: HashMap<String, Vec<usize>>,
}

impl Awaiting {
    fn new(made: &[Call]) -> Self {
        let mut by_id: HashMap<_, Vec<_>> = HashMap::new();
        for (i, call) in made.iter().enumerate().rev() {
            by_id.entry(call.id.clone()).or_default().push(i);
        }
        let calls = made.iter().map(|c| Some((c.id.clone(), c.name.clone())));
        Self {
            calls: calls.collect(),
            by_id,
        }
    }

    /// The tool that `id` called.
    fn take(&mut self, id: &str) -> Option<String> {
        let at = self.by_id.get_mut(id)?.pop()?;
        self.calls[at].take().map(|(_, name)| name)
    }

    fn ids(&self) -> Vec<&str> {
        self.calls
            .iter()
            .flatten()
            .map(|(id, _)| id.as_str())
            .collect()
    }

    fn is_empty(&self) -> bool {
        self.calls.iter().all(Option::is_none)
    }
}

#[derive(Default)]
struct UserTurn {
    results: Vec<Turn>,
    text: Vec<String>,
}

#[derive(Default)]
struct AssistantTurn {
    text: Vec<String>,
    thinking: Vec<String>,
    calls: Vec<Call>,
}

enum Open {
    Nothing,
    User(UserTurn),
    Assistant(AssistantTurn),
}

impl Conversation {
    fn read(
        raw: &RawValue,
        version: Version,
        system: String,
    ) -> Result<(Vec<Turn>, HashSet<String>, Option<String>)> {
        let mut c = Self {
            version,
            turns: Vec::new(),
            system: vec![system],
            open: Open::Nothing,
            awaiting: Awaiting::default(),
            called_at: 0,
            revealed: HashSet::new(),
            effort: None,
        };
        let messages = list(raw, "messages")?;
        let is_user = |raw: &&RawValue| {
            Obj::new(raw, "")
                .and_then(|mut m| m.string("role"))
                .is_ok_and(|role| role.as_deref() == Some("user"))
        };
        let last_user = messages.iter().rposition(is_user).unwrap_or(0);
        for (i, raw) in messages.iter().enumerate() {
            c.message(i, raw, i.cmp(&last_user))?;
        }
        if matches!(c.open, Open::Nothing) {
            return Err(ApiError::field(
                "messages",
                "at least one message is required",
            ));
        }
        c.close(messages.len())?;
        if !c.awaiting.is_empty() {
            return Err(c.missing_results());
        }
        if matches!(c.turns.last(), Some(Turn::Assistant { .. })) {
            return Err(ApiError::new(
                400,
                "This model does not support assistant message prefill. The conversation must \
                 end with a user message.",
            ));
        }
        if c.turns.is_empty() {
            return Err(ApiError::field(
                "messages",
                "the last user message is empty",
            ));
        }
        let system = join(c.system);
        if !system.is_empty() {
            c.turns.insert(0, Turn::System(system));
        }
        Ok((c.turns, c.revealed, c.effort))
    }

    /// `place`: where this message is from the last user message.
    fn message(&mut self, i: usize, raw: &RawValue, place: Ordering) -> Result<()> {
        let path = format!("messages.{i}");
        let mut m = Obj::new(raw, &path)?;
        let role = m.require_string("role")?;
        let content = m.require("content")?;
        match role.as_str() {
            "user" => {
                if !matches!(self.open, Open::User(_)) {
                    self.close(i)?;
                    self.open = Open::User(UserTurn::default());
                }
                self.user(content, &child(&path, "content"), place == Ordering::Equal)?;
            }
            "assistant" => {
                if !matches!(self.open, Open::Assistant(_)) {
                    self.close(i)?;
                    self.open = Open::Assistant(AssistantTurn::default());
                }
                self.assistant(content, &child(&path, "content"))?;
            }
            "system" => {
                let config = m.object("output_config")?.map(effort).transpose()?;
                self.effort = config.flatten().or(self.effort.take());
                let scope = one_of(&mut m, "clear_at", &["never", "next_user_message"])?;
                if scope.as_deref() == Some("next_user_message") && place != Ordering::Greater {
                    return m.finish();
                }
                self.inline_system(content, &child(&path, "content"))?
            }
            other => {
                return Err(ApiError::field(
                    "messages",
                    format!(
                        "Unexpected role \"{other}\". Allowed roles are \"user\", \"assistant\" \
                         or \"system\""
                    ),
                ))
            }
        }
        m.finish()
    }

    /// Ends the open turn; `next` is the message that starts the next one.
    fn close(&mut self, next: usize) -> Result<()> {
        match std::mem::replace(&mut self.open, Open::Nothing) {
            Open::Nothing => {}
            Open::User(turn) => {
                if !self.awaiting.is_empty() {
                    return Err(self.missing_results());
                }
                self.turns.extend(turn.results);
                let text = join(turn.text);
                match self.turns.last_mut() {
                    _ if text.is_empty() => {}
                    // The assistant turn between the two was empty.
                    Some(Turn::User(before)) => {
                        before.push('\n');
                        before.push_str(&text);
                    }
                    _ => self.turns.push(Turn::User(text)),
                }
            }
            Open::Assistant(turn) => {
                self.awaiting = Awaiting::new(&turn.calls);
                self.called_at = next.saturating_sub(1);
                let (text, thinking) = (join(turn.text), join(turn.thinking));
                if !text.is_empty() || !turn.calls.is_empty() {
                    self.turns.push(Turn::Assistant {
                        text,
                        thinking,
                        calls: turn.calls,
                    });
                }
            }
        }
        Ok(())
    }

    fn missing_results(&self) -> ApiError {
        ApiError::field(
            format!("messages.{}", self.called_at),
            format!(
                "`tool_use` ids were found without `tool_result` blocks immediately after: {}. \
                 Each `tool_use` block must have a corresponding `tool_result` block in the next \
                 message.",
                self.awaiting.ids().join(", ")
            ),
        )
    }

    /// System text sent mid-conversation joins the user turn it follows, marked
    /// as what it is. Many chat templates refuse a system message anywhere but
    /// first, and moving it there would change the cached prefix.
    fn inline_system(&mut self, raw: &RawValue, path: &str) -> Result<()> {
        let text = if is_string(raw) {
            string(raw, path)?
        } else {
            let mut parts = Vec::new();
            for (i, b) in list(raw, path)?.into_iter().enumerate() {
                parts.push(only_text(b, &child(path, i))?);
            }
            join(parts)
        };
        if text.is_empty() {
            return Ok(());
        }
        match &mut self.open {
            Open::Nothing => self.system.push(text),
            Open::User(turn) => turn.text.push(format!("<system>\n{text}\n</system>")),
            Open::Assistant(_) => {
                return Err(ApiError::field(
                    path.trim_end_matches(".content"),
                    "role 'system' must follow a 'user' message",
                ))
            }
        }
        Ok(())
    }

    /// `last`: no user message follows. Clients send every message again each turn, so an image
    /// refused in an earlier one would end the session.
    fn user(&mut self, raw: &RawValue, path: &str, last: bool) -> Result<()> {
        let Open::User(turn) = &mut self.open else {
            unreachable!("the caller opened a user turn");
        };
        if is_string(raw) {
            turn.text.push(string(raw, path)?);
            return Ok(());
        }
        let blocks = list(raw, path)?;
        // Clients put a tool's images and files next to its result.
        let mut passed_over = !last || !turn.results.is_empty();
        for (i, raw) in blocks.into_iter().enumerate() {
            let at = child(path, i);
            let mut b = Obj::new(raw, &at)?;
            let kind = b.require_string("type")?;
            match kind.as_str() {
                "text" => turn
                    .text
                    .push(text_block(b, self.version == Version::V2026_10_21)?),
                "tool_result" => {
                    passed_over = true;
                    let mut b = b.tagged("tool_result");
                    let id = b.require_string("tool_use_id")?;
                    let Some(name) = self.awaiting.take(&id) else {
                        return Err(ApiError::field(
                            at,
                            format!(
                                "unexpected `tool_use_id` found in `tool_result` blocks: {id}. \
                                 Each `tool_result` block must have a corresponding `tool_use` \
                                 block in the previous message."
                            ),
                        ));
                    };
                    let failed = b.bool("is_error")?
                        || match b.string("status")?.as_deref() {
                            None | Some("completed") => false,
                            Some("failed") => true,
                            Some(_) => {
                                return Err(ApiError::field(
                                    b.at("status"),
                                    "only `completed` and `failed` are supported",
                                ))
                            }
                        };
                    let content = b.take("content");
                    let at = b.at("content");
                    b.ignore(&["cache_control"]);
                    b.finish()?;
                    let mut text = match content {
                        Some(raw) => result_text(raw, &at, self.version, &mut self.revealed)?,
                        None => String::new(),
                    };
                    if failed {
                        text = format!("Error: {text}");
                    }
                    turn.results.push(Turn::ToolResult { id, name, text });
                }
                "image" if passed_over => turn.text.push(PASSED_IMAGE.into()),
                "image" => {
                    return Err(ApiError::field(
                        at,
                        "image input is not supported by this model",
                    ))
                }
                "document" => match document_text(b, self.version)? {
                    Ok(text) => turn.text.push(text),
                    Err(_) if passed_over => turn.text.push(PASSED_DOCUMENT.into()),
                    Err(source) => {
                        return Err(ApiError::field(
                            at,
                            format!(
                                "document source `{source}` is not supported by this model; \
                                 send the document's text"
                            ),
                        ))
                    }
                },
                "search_result" => turn.text.push(search_result_text(b, self.version)?),
                kind => {
                    return Err(unexpected_tag(
                        &at,
                        kind,
                        "'text', 'tool_result', 'image', 'document', 'search_result'",
                    ))
                }
            }
        }
        Ok(())
    }

    fn assistant(&mut self, raw: &RawValue, path: &str) -> Result<()> {
        let Open::Assistant(turn) = &mut self.open else {
            unreachable!("the caller opened an assistant turn");
        };
        if is_string(raw) {
            turn.text.push(string(raw, path)?);
            return Ok(());
        }
        for (i, raw) in list(raw, path)?.into_iter().enumerate() {
            let at = child(path, i);
            let mut b = Obj::new(raw, &at)?;
            let kind = b.require_string("type")?;
            match kind.as_str() {
                "text" => turn.text.push(text_block(b, false)?),
                "thinking" => {
                    let mut b = b.tagged("thinking");
                    turn.thinking.push(b.require_string("thinking")?);
                    // Any server's signature is accepted and none is checked:
                    // the text is only shown to the model again.
                    b.require_string("signature")?;
                    b.finish()?;
                }
                // Its text is encrypted for another model.
                "redacted_thinking" => {}
                "tool_use" => {
                    let mut b = b.tagged("tool_use");
                    let id = b.require_string("id")?;
                    if !is_id(&id) {
                        return Err(ApiError::field(
                            b.at("id"),
                            "String should match pattern '^[a-zA-Z0-9_-]+$'",
                        ));
                    }
                    let name = b.require_string("name")?;
                    let input = object(b.require("input")?, &b.at("input"))?;
                    b.ignore(&["cache_control", "caller"]);
                    b.finish()?;
                    turn.calls.push(Call {
                        id,
                        name,
                        input: input.to_owned(),
                    });
                }
                kind => {
                    return Err(unexpected_tag(
                        &at,
                        kind,
                        "'text', 'thinking', 'redacted_thinking', 'tool_use'",
                    ))
                }
            }
        }
        Ok(())
    }
}

/// Said to the model in place of a tool's image. Refusing the request would
/// end the session: an agent repeats its whole history on every request.
const PASSED_IMAGE: &str = "[An image was here. This model cannot read images.]";
const PASSED_DOCUMENT: &str =
    "[A document this model cannot read was here. Only text documents are supported.]";
const UNREADABLE_IMAGE: &str = "[The tool returned an image. This model cannot read images.]";
const UNREADABLE_DOCUMENT: &str =
    "[The tool returned a document this model cannot read. Only text documents are supported.]";

fn result_text(
    raw: &RawValue,
    path: &str,
    version: Version,
    revealed: &mut HashSet<String>,
) -> Result<String> {
    if is_string(raw) {
        return string(raw, path);
    }
    let mut parts = Vec::new();
    for (i, raw) in list(raw, path)?.into_iter().enumerate() {
        let at = child(path, i);
        let mut b = Obj::new(raw, &at)?;
        let kind = b.require_string("type")?;
        parts.push(match kind.as_str() {
            "text" => text_block(b, version == Version::V2026_10_21)?,
            "image" => UNREADABLE_IMAGE.to_owned(),
            "document" => document_text(b, version)?.unwrap_or_else(|_| UNREADABLE_DOCUMENT.into()),
            "search_result" => search_result_text(b, version)?,
            "tool_reference" => {
                let name = b.require_string("tool_name")?;
                let text = format!("The tool `{name}` is now available.");
                revealed.insert(name);
                text
            }
            kind => {
                return Err(unexpected_tag(
                    &at,
                    kind,
                    "'text', 'image', 'document', 'search_result', 'tool_reference'",
                ))
            }
        });
    }
    Ok(join(parts))
}

/// Refuses `citations: {"enabled": true}`: the reply would carry none.
fn no_citations(b: &mut Obj<'_>) -> Result<()> {
    if let Some(mut c) = b.object("citations")? {
        if c.bool("enabled")? {
            return Err(ApiError::extra_input(b.at("citations")));
        }
    }
    Ok(())
}

/// A text document as text; `Err` names a source that has no text to read.
fn document_text(mut b: Obj<'_>, version: Version) -> Result<std::result::Result<String, String>> {
    b.ignore(&["cache_control"]);
    let mut b = b.tagged("document");
    no_citations(&mut b)?;
    let title = b.string("title")?;
    let context = b.string("context")?;
    let mut source = Obj::new(b.require("source")?, b.at("source"))?;
    b.finish()?;
    let kind = source.require_string("type")?;
    let text = match kind.as_str() {
        "text" => source.require_string("data")?,
        "content" => {
            let at = source.at("content");
            let raw = source.require("content")?;
            if is_string(raw) {
                string(raw, &at)?
            } else {
                let mut parts = Vec::new();
                for (i, raw) in list(raw, &at)?.into_iter().enumerate() {
                    let at = child(&at, i);
                    let mut b = Obj::new(raw, &at)?;
                    match b.require_string("type")?.as_str() {
                        "text" => parts.push(text_block(b, version == Version::V2026_10_21)?),
                        other => return Ok(Err(other.to_owned())),
                    }
                }
                join(parts)
            }
        }
        other => return Ok(Err(other.to_owned())),
    };
    let head: String = [("Title", title), ("Context", context)]
        .into_iter()
        .filter_map(|(k, v)| v.map(|v| format!("{k}: {v}\n")))
        .collect();
    Ok(Ok(format!("<document>\n{head}{text}\n</document>")))
}

fn search_result_text(b: Obj<'_>, version: Version) -> Result<String> {
    let mut b = b.tagged("search_result");
    let source = b.require_string("source")?;
    let title = b.require_string("title")?;
    let at = b.at("content");
    let raw = b.require("content")?;
    no_citations(&mut b)?;
    b.ignore(&["cache_control"]);
    b.finish()?;
    let mut parts = Vec::new();
    for (i, raw) in list(raw, &at)?.into_iter().enumerate() {
        let at = child(&at, i);
        let mut b = Obj::new(raw, &at)?;
        match b.require_string("type")?.as_str() {
            "text" => parts.push(text_block(b, version == Version::V2026_10_21)?),
            kind => return Err(unexpected_tag(&at, kind, "'text'")),
        }
    }
    Ok(format!(
        "<search_result>\nTitle: {title}\nSource: {source}\n{}\n</search_result>",
        join(parts)
    ))
}

#[cfg(test)]
#[path = "request_tests.rs"]
mod tests;
