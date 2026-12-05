//! A bounded `stop`-string check for a one-shot engine to run while it generates.
//!
//! An engine that runs a whole generation in one `step()` can end it early at a `stop` match
//! instead of generating to `max_tokens` and leaving the cut to the API. This is only an early
//! exit: the API's `StopMatcher` still makes the authoritative cut on the final text, so the engine
//! keeps the stop string in what it returns.
//!
//! The per-token cost is bounded. At most [`MAX_STOPS`] stops of at most [`MAX_STOP_BYTES`] bytes
//! each are checked, against a rolling tail of the last [`TAIL_BYTES`] bytes. Longer stops, and any
//! past the first [`MAX_STOPS`], are left to the API's linear cut at the end.
//!
//! Input contract: the text fed in must be exactly text the engine returns. That is the
//! concatenation of the pieces it emits ([`OneShotStop::push`]), or a decode whose text is a
//! substring of the final decode ([`OneShotStop::matches_tail`]). A match on anything else can end
//! the answer with `finish_reason: "stop"` where the API finds no stop to cut at. For the same
//! reason a stop that contains U+FFFD is never checked: a lossy decode makes that character out of a
//! character split across pieces or ids, so it can appear in the fed text and not in the answer.
//!
//! A chat reply ([`OneShotStop::for_task`], [`OneShotStop::after_reasoning`]) is matched only in its
//! answer, after the reasoning, by the API `StopMatcher`'s rule: the reply is in reasoning when its
//! prompt opened it or its text starts with `<think>`, and the answer starts right after the first
//! `</think>`. A reply still a proper prefix of `<think>` is undecided and nothing is matched; a reply
//! that never closes its reasoning never matches. "The reply" is the text the engine returns (the
//! input contract's text), so engine and API decide the same way. Where the engine can't tell, it
//! does not match: only an early stop is lost, never the API's cut.

use cascadia_types::GenerationTask;

/// How many stops are checked (OpenAI's maximum).
pub const MAX_STOPS: usize = 4;
/// The longest stop checked, in bytes.
pub const MAX_STOP_BYTES: usize = 256;
/// How much decoded text is kept, in bytes. Twice the longest stop, so every match that ends in the
/// newest piece is still inside it.
pub const TAIL_BYTES: usize = 512;

/// Opens the reasoning block a chat reply may start with.
const THINK_OPEN: &str = "<think>";
/// Closes it: the answer starts right after the first one.
const THINK_CLOSE: &str = "</think>";

/// Stop strings checked against the text a one-shot generation has produced so far.
#[derive(Debug, Clone, Default)]
pub struct OneShotStop {
    stops: Vec<String>,
    max_len: usize,
    tail: String,
    matched: Option<usize>,
    gate: Gate,
    /// [`push`](OneShotStop::push) only. [`Gate::Start`]: the reply so far, a proper prefix of
    /// `<think>`. [`Gate::Reasoning`]: the last reasoning bytes, to find a `</think>` split across
    /// pieces.
    lead: String,
}

/// Where the checked text is relative to the reply's reasoning (see the module docs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Gate {
    /// No reasoning gate: everything is matched (a prompt-only task).
    #[default]
    Off,
    /// Nothing decided yet: the reply so far may still become `<think>`. Nothing is matched.
    Start,
    /// The start of the reply is not in the text this engine sees (a resumed turn) and the prompt
    /// did not open reasoning: whether it reasons can't be told, so nothing is matched.
    Unseen,
    /// Inside the leading reasoning: nothing is matched until `</think>`.
    Reasoning,
    /// The reasoning closed: text after the first `</think>` is matched.
    Closed,
    /// The reply did not open in reasoning: all of it is matched.
    Answer,
}

impl OneShotStop {
    /// Keeps the first [`MAX_STOPS`] stops that are non-empty, at most [`MAX_STOP_BYTES`] bytes long
    /// and free of U+FFFD (see the module's input contract), in the order given; the rest are
    /// ignored here.
    pub fn new(stops: &[String]) -> Self {
        let stops: Vec<String> = stops
            .iter()
            .filter(|s| !s.is_empty() && s.len() <= MAX_STOP_BYTES && !s.contains('\u{FFFD}'))
            .take(MAX_STOPS)
            .cloned()
            .collect();
        let max_len = stops.iter().map(String::len).max().unwrap_or(0);
        Self {
            stops,
            max_len,
            tail: String::new(),
            matched: None,
            gate: Gate::Off,
            lead: String::new(),
        }
    }

    /// Match only the answer of a chat reply, after its reasoning (see the module docs).
    /// `opens_in_reasoning`: the prompt left the model inside reasoning
    /// ([`GenerationTask::reply_opens_in_reasoning`]). Without this call everything is matched.
    #[must_use]
    pub fn after_reasoning(mut self, opens_in_reasoning: bool) -> Self {
        self.gate = if opens_in_reasoning {
            Gate::Reasoning
        } else {
            Gate::Start
        };
        self
    }

    /// The engine's own stop check for `task`: its stops, or none when `enabled` is false (the
    /// engine's `engine_stop_check` off). A chat reply (non-empty `messages`, or a prompt that
    /// opened reasoning) is matched after its reasoning, as the API matches it; a prompt-only task
    /// (`/v1/completions`) everywhere, as the API's matcher for it does. A resumed turn's text
    /// does not start at the reply's start, so unless its prompt opened the reasoning nothing is
    /// matched in it.
    pub fn for_task(task: &GenerationTask, enabled: bool) -> Self {
        if !enabled {
            return Self::new(&[]);
        }
        let stop = Self::new(&task.sampling.stop);
        if task.messages.is_empty() && !task.reply_opens_in_reasoning {
            return stop;
        }
        let mut stop = stop.after_reasoning(task.reply_opens_in_reasoning);
        if stop.gate == Gate::Start && task.resume_ids().is_some() {
            stop.gate = Gate::Unseen;
        }
        stop
    }

    /// Whether any stop is checked. When `false`, [`push`](Self::push) always returns `false` and a
    /// caller can skip all the work of feeding it.
    pub fn is_active(&self) -> bool {
        !self.stops.is_empty()
    }

    /// The longest active stop in bytes (0 when none is active; never more than
    /// [`MAX_STOP_BYTES`]). A caller that decodes its own tail sizes it from
    /// [`window_bytes`](Self::window_bytes) instead.
    #[cfg(test)]
    pub fn max_stop_bytes(&self) -> usize {
        self.max_len
    }

    /// How many bytes of the newest text one check must see, for a caller that cuts its own window
    /// ([`matches_tail`](Self::matches_tail)): the longest active stop, and with the reasoning gate
    /// at least `</think>`, so the window sees the close whole. 0 when no stop is active.
    pub fn window_bytes(&self) -> usize {
        if self.is_active() && self.gate != Gate::Off {
            self.max_len.max(THINK_CLOSE.len())
        } else {
            self.max_len
        }
    }

    /// Adds the next decoded piece. Returns `true` once any active stop occurs in the text pushed so
    /// far, and keeps returning `true` after that. Only the last [`TAIL_BYTES`] bytes are kept; the
    /// work per call is bounded by that tail plus the piece, not by the stop lengths or the total
    /// text.
    ///
    /// The pieces must concatenate to exactly the text the engine returns (the module's input
    /// contract). With the reasoning gate only the answer is matched, so a stop that starts in the
    /// reasoning and ends in the answer does not match.
    pub fn push(&mut self, piece: &str) -> bool {
        if self.matched.is_some() {
            return true;
        }
        if self.stops.is_empty() {
            return false;
        }
        let answer = match self.gate {
            Gate::Off | Gate::Answer | Gate::Closed => std::borrow::Cow::Borrowed(piece),
            Gate::Unseen => return false,
            Gate::Start => {
                self.lead.push_str(piece);
                if self.lead.starts_with(THINK_OPEN) {
                    self.gate = Gate::Reasoning;
                    let lead = std::mem::take(&mut self.lead);
                    match self.push_reasoning(&lead) {
                        Some(answer) => std::borrow::Cow::Owned(answer),
                        None => return false,
                    }
                } else if THINK_OPEN.starts_with(self.lead.as_str()) {
                    return false;
                } else {
                    self.gate = Gate::Answer;
                    std::borrow::Cow::Owned(std::mem::take(&mut self.lead))
                }
            }
            Gate::Reasoning => match self.push_reasoning(piece) {
                Some(answer) => std::borrow::Cow::Owned(answer),
                None => return false,
            },
        };
        self.push_answer(&answer)
    }

    /// Reasoning text for [`push`](Self::push): at the first `</think>` (also one split across
    /// pieces) the gate closes and the text after it is returned, to be matched.
    fn push_reasoning(&mut self, text: &str) -> Option<String> {
        self.lead.push_str(text);
        if let Some(i) = self.lead.find(THINK_CLOSE) {
            let answer = self.lead[i + THINK_CLOSE.len()..].to_owned();
            self.lead = String::new();
            self.gate = Gate::Closed;
            return Some(answer);
        }
        // Keep fewer bytes than `</think>`: a close found later ends in the newer text.
        let keep = floor_char_boundary(
            &self.lead,
            self.lead.len().saturating_sub(THINK_CLOSE.len() - 1),
        );
        self.lead.drain(..keep);
        None
    }

    /// Answer text for [`push`](Self::push): matched against the stops.
    fn push_answer(&mut self, piece: &str) -> bool {
        // Every earlier match was already found, so only a match that ends in `piece` is new. It
        // starts at most `max_len - 1` bytes before the piece.
        let from = floor_char_boundary(
            &self.tail,
            self.tail
                .len()
                .saturating_sub(self.max_len.saturating_sub(1)),
        );
        self.tail.push_str(piece);
        self.matched = earliest_match(&self.stops, &self.tail[from..]);
        let cut = ceil_char_boundary(&self.tail, self.tail.len().saturating_sub(TAIL_BYTES));
        self.tail.drain(..cut);
        // One huge piece would otherwise leave its whole allocation behind for the rest of the run.
        if self.tail.capacity() > 4 * TAIL_BYTES {
            self.tail.shrink_to(2 * TAIL_BYTES);
        }
        self.matched.is_some()
    }

    /// The stop that matched, once [`push`](Self::push) has returned `true`. `push` latches on the
    /// first piece in which any stop completes; among the stops that complete in that piece, this
    /// names the one that starts earliest, then ends earliest, then was given first. That is the
    /// API `StopMatcher`'s choice (earliest start).
    pub fn matched(&self) -> Option<&str> {
        self.matched.map(|i| self.stops[i].as_str())
    }

    /// Check of a freshly decoded tail of the output, for a caller that re-decodes its newest ids
    /// each time instead of feeding pieces. No text is remembered between calls (only the
    /// reasoning gate's state), so a match counts only if the whole stop lies inside one `tail`.
    ///
    /// Sizing: decode the last `window_bytes() + K` ids, where K bounds consecutive 0-byte tokens
    /// (skipped special tokens); K = 16 is recommended. A stop that never lies inside one window is
    /// missed permanently, not found late: generation runs on and the API still cuts at the end, so
    /// the cost is latency only.
    ///
    /// The decoded text must be a substring of the final decode (the module's input contract).
    ///
    /// A tail that ends in U+FFFD never matches. Its newest id began a multibyte character that a
    /// later id completes, and a byte-level id can do that while also completing a stop (`是的\xe4`,
    /// stop `的`). Ending generation there would end it on an id whose text a UTF-8-safe streamer
    /// withholds, so the answer would lack the stop and the text before it. The match lands one id
    /// later instead, once the character is complete. A U+FFFD elsewhere in the tail (a character
    /// split at the window's start) does not block a match.
    ///
    /// With the reasoning gate the windows must come in order, each one ending at the newest text,
    /// and the reply's start is decided only by [`see_reply`](Self::see_reply): until then nothing
    /// matches. In the reasoning a window holding `</think>` closes it, and only the text after the
    /// window's last `</think>` is matched (it lies after the first one). Once closed, a window with
    /// no `</think>` is answer, less a leading piece of `</think>` (a window that starts inside it).
    /// Size the window from [`window_bytes`](Self::window_bytes), so `</think>` fits in one.
    pub fn matches_tail(&mut self, tail: &str) -> bool {
        if self.stops.is_empty() {
            return false;
        }
        let answer = match self.gate {
            Gate::Off | Gate::Answer => tail,
            Gate::Start | Gate::Unseen => return false,
            Gate::Reasoning => match tail.rfind(THINK_CLOSE) {
                Some(i) => {
                    self.gate = Gate::Closed;
                    &tail[i + THINK_CLOSE.len()..]
                }
                None => return false,
            },
            Gate::Closed => match tail.rfind(THINK_CLOSE) {
                Some(i) => &tail[i + THINK_CLOSE.len()..],
                None => skip_close_piece(tail),
            },
        };
        if tail.ends_with('\u{FFFD}') {
            return false;
        }
        self.stops.iter().any(|stop| answer.contains(stop.as_str()))
    }

    /// For [`matches_tail`](Self::matches_tail) with the reasoning gate: `reply` is the reply's
    /// whole text so far, from its first byte (the text the engine returns, not a window that
    /// misses its start). Decides whether the reply opens in reasoning once `reply` is no longer a
    /// proper prefix of `<think>`, and closes the reasoning at a `</think>` in it. A caller that
    /// never has the start leaves the reply undecided, and nothing is matched.
    pub fn see_reply(&mut self, reply: &str) {
        if self.gate == Gate::Start {
            if reply.starts_with(THINK_OPEN) {
                self.gate = Gate::Reasoning;
            } else if THINK_OPEN.starts_with(reply) {
                return;
            } else {
                self.gate = Gate::Answer;
                return;
            }
        }
        if self.gate == Gate::Reasoning && reply.contains(THINK_CLOSE) {
            self.gate = Gate::Closed;
        }
    }

    #[cfg(test)]
    fn tail_len(&self) -> usize {
        self.tail.len()
    }

    #[cfg(test)]
    fn tail_capacity(&self) -> usize {
        self.tail.capacity()
    }
}

/// When an engine whose answer is `strip_prefix(prompt)` + `trim_start` of its decode (else the
/// decode as is) may start its in-engine stop check.
///
/// The engine must never stop on a match inside text that the visible answer strips (a prompt
/// echo, leading whitespace): the API would then cut a different answer than a run with the check
/// off. So the check is armed only once every window it looks at lies wholly inside the visible
/// text. A stop that starts before that point is missed by the engine; that costs latency only,
/// because the API still cuts the final text.
///
/// Feed [`armed`](Self::armed) the cumulative generated token count and the window decode of the
/// last `window` ids, at every poll. While the count is at most `window`, that decode is the whole
/// generated text F:
/// - F still a prefix of the prompt: not decided yet;
/// - F does not start with the prompt (no strip; nearly every chat request): armed from now on;
/// - F starts with the prompt (the strip and trim apply; always so for an empty prompt): armed
///   once the count reaches k0 + `window`, where k0 is the count at which the trimmed visible text
///   first became non-empty. From then on the window holds only visible text.
///
/// If the count passes `window` while still undecided (a long echo), it never arms.
#[derive(Debug, Clone)]
pub struct VisibleArm {
    prompt: String,
    window: usize,
    state: ArmState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArmState {
    Undecided,
    Armed,
    /// Armed once the generated count reaches this.
    From(usize),
    Never,
}

impl VisibleArm {
    /// For an engine that strips `prompt` and trims (see the type docs); `window` is the number of
    /// ids its window decode covers.
    pub fn new(prompt: &str, window: usize) -> Self {
        Self {
            prompt: prompt.to_string(),
            window,
            state: ArmState::Undecided,
        }
    }

    /// For text that is returned as decoded (no strip, no trim): armed at once.
    pub fn always() -> Self {
        Self {
            prompt: String::new(),
            window: 0,
            state: ArmState::Armed,
        }
    }

    /// Whether the stop check may run on this poll. `generated` is the cumulative generated token
    /// count and `window_text` the decode of the last `min(window, generated)` ids.
    pub fn armed(&mut self, generated: usize, window_text: &str) -> bool {
        if self.state == ArmState::Undecided {
            self.decide(generated, window_text);
        }
        match self.state {
            ArmState::Armed => true,
            ArmState::From(at) => generated >= at,
            ArmState::Undecided | ArmState::Never => false,
        }
    }

    /// The visible text so far, for [`OneShotStop::see_reply`]: `whole` is the decode of every
    /// generated id (the caller's window still covers them all) and [`armed`](Self::armed) has
    /// seen it. `None` while it is not decided whether the prompt is stripped, or never.
    pub fn visible_reply<'a>(&self, whole: &'a str) -> Option<&'a str> {
        match self.state {
            ArmState::Armed => Some(whole),
            ArmState::From(_) => whole
                .strip_prefix(self.prompt.as_str())
                .map(str::trim_start),
            ArmState::Undecided | ArmState::Never => None,
        }
    }

    fn decide(&mut self, generated: usize, full: &str) {
        if generated > self.window {
            // The window decode is no longer the whole text: k0 can't be found.
            self.state = ArmState::Never;
            return;
        }
        // A character split at the end: the next id may still complete a prompt character.
        if full.ends_with('\u{FFFD}') || self.prompt.starts_with(full) {
            return;
        }
        match full.strip_prefix(self.prompt.as_str()) {
            None => self.state = ArmState::Armed,
            Some(rest) if !rest.trim_start().is_empty() => {
                self.state = ArmState::From(generated + self.window);
            }
            Some(_) => {}
        }
    }
}

/// `tail` without a leading proper suffix of `</think>` (a window that starts inside the close).
fn skip_close_piece(tail: &str) -> &str {
    (1..THINK_CLOSE.len())
        .map(|i| &THINK_CLOSE[i..])
        .find(|piece| tail.starts_with(piece))
        .map_or(tail, |piece| &tail[piece.len()..])
}

/// Among the stops found in `text`, the one whose first occurrence starts earliest, then ends
/// earliest, then is listed first.
fn earliest_match(stops: &[String], text: &str) -> Option<usize> {
    stops
        .iter()
        .enumerate()
        .filter_map(|(i, stop)| text.find(stop.as_str()).map(|at| (at, at + stop.len(), i)))
        .min()
        .map(|(_, _, i)| i)
}

/// The largest char boundary of `s` at or below `i`.
fn floor_char_boundary(s: &str, mut i: usize) -> usize {
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// The smallest char boundary of `s` at or above `i`.
fn ceil_char_boundary(s: &str, mut i: usize) -> usize {
    while !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn stops(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn a_match_inside_one_piece() {
        let mut s = OneShotStop::new(&stops(&["twenty"]));
        assert!(s.is_active());
        assert!(!s.push("one two "));
        assert!(s.push("nineteen twenty twenty-one"));
        assert_eq!(s.matched(), Some("twenty"));
        // Latched.
        assert!(s.push("anything"));
    }

    #[test]
    fn a_match_across_piece_boundaries() {
        let mut s = OneShotStop::new(&stops(&["twenty"]));
        assert!(!s.push("nineteen tw"));
        assert!(!s.push("en"));
        assert!(s.push("ty"));
        assert_eq!(s.matched(), Some("twenty"));
    }

    #[test]
    fn a_multibyte_stop_split_between_chars() {
        let mut s = OneShotStop::new(&stops(&["😀x"]));
        assert!(!s.push("a 😀"));
        assert!(s.push("x"));
        let mut s = OneShotStop::new(&stops(&["é😀"]));
        assert!(!s.push("caf"));
        assert!(!s.push("é"));
        assert!(s.push("😀 after"));
    }

    #[test]
    fn several_stops_the_first_match_wins() {
        // "lo" ends before "world" does, in the same piece.
        let mut s = OneShotStop::new(&stops(&["world", "lo"]));
        assert!(s.push("hello world"));
        assert_eq!(s.matched(), Some("lo"));
        // Same end: the one that starts first wins, as the API's StopMatcher picks it.
        let mut s = OneShotStop::new(&stops(&["b", "ab"]));
        assert!(s.push("xab"));
        assert_eq!(s.matched(), Some("ab"));
        // Same start: the one that ends first wins.
        let mut s = OneShotStop::new(&stops(&["abc", "ab"]));
        assert!(s.push("xabc"));
        assert_eq!(s.matched(), Some("ab"));
        // Same start and end can't differ; list order is the last word.
        // The latch fires on the first piece any stop completes in, even when a stop that
        // starts earlier would complete only later.
        let mut s = OneShotStop::new(&stops(&["abcdef", "cd"]));
        assert!(!s.push("ab"));
        assert!(s.push("cd"));
        assert_eq!(s.matched(), Some("cd"));
        // The second stop can match alone.
        let mut s = OneShotStop::new(&stops(&["never", "end"]));
        assert!(!s.push("the e"));
        assert!(s.push("nd"));
        assert_eq!(s.matched(), Some("end"));
    }

    #[test]
    fn a_stop_over_256_bytes_is_ignored_and_stays_cheap() {
        let long = "x".repeat(MAX_STOP_BYTES + 1);
        let mut s = OneShotStop::new(&[long.clone(), "ok".to_string()]);
        assert_eq!(s.max_stop_bytes(), 2);
        assert!(!s.push(&long), "an over-long stop was checked");
        assert!(s.push("ok"));

        let huge = "y".repeat(200_000);
        let mut s = OneShotStop::new(&[huge, "zz".to_string()]);
        let piece = "y".repeat(20);
        let start = Instant::now();
        for _ in 0..10_000 {
            assert!(!s.push(&piece));
        }
        let took = start.elapsed();
        assert!(s.push("zz"), "the short stop next to a huge one was lost");
        assert!(
            took < Duration::from_millis(50),
            "10 000 pushes took {took:?}"
        );
    }

    #[test]
    fn exactly_256_bytes_is_kept() {
        let edge = "q".repeat(MAX_STOP_BYTES);
        let mut s = OneShotStop::new(std::slice::from_ref(&edge));
        assert_eq!(s.max_stop_bytes(), MAX_STOP_BYTES);
        assert!(!s.push(&edge[..100]));
        assert!(s.push(&edge[100..]));
    }

    #[test]
    fn more_than_4_stops_keeps_the_first_4() {
        let s = OneShotStop::new(&stops(&["a1", "a2", "a3", "a4", "a5"]));
        for (i, x) in ["a1", "a2", "a3", "a4"].iter().enumerate() {
            let mut c = s.clone();
            assert!(c.push(&format!("-{x}-")), "stop {i} not active");
        }
        let mut c = s.clone();
        assert!(!c.push("-a5-"), "the fifth stop was checked");
    }

    #[test]
    fn empty_stops_are_ignored_and_none_active_never_matches() {
        let mut s = OneShotStop::new(&stops(&["", "", "end"]));
        assert!(s.is_active());
        assert!(s.push("the end"));

        let mut none = OneShotStop::new(&stops(&["", ""]));
        assert!(!none.is_active());
        assert_eq!(none.max_stop_bytes(), 0);
        assert!(!none.push(""));
        assert!(!none.push("anything at all"));
        assert!(!none.matches_tail("anything"));
        assert!(!OneShotStop::new(&[]).is_active());
    }

    #[test]
    fn a_match_after_the_tail_rolled_many_times() {
        let mut s = OneShotStop::new(&stops(&["STOP-HERE"]));
        let filler = "abc 😀 def ";
        let mut fed = 0;
        while fed < TAIL_BYTES * 10 {
            assert!(!s.push(filler));
            fed += filler.len();
            assert!(s.tail_len() <= TAIL_BYTES, "tail grew to {}", s.tail_len());
        }
        assert!(!s.push("STOP-"));
        assert!(s.push("HERE"));
        assert_eq!(s.matched(), Some("STOP-HERE"));
    }

    #[test]
    fn a_piece_longer_than_the_tail_is_checked_whole() {
        let mut s = OneShotStop::new(&stops(&["needle"]));
        let mut big = "n".repeat(TAIL_BYTES * 3);
        big.insert_str(10, "needle");
        assert!(s.push(&big), "a match early in a long piece was missed");
    }

    #[test]
    fn a_stop_with_a_replacement_char_is_ignored() {
        // A lossy decode turns a split character into U+FFFD, so a stop holding one could match
        // text the final answer doesn't contain.
        let mut s = OneShotStop::new(&stops(&["\u{FFFD}", "a\u{FFFD}b", "ok"]));
        assert_eq!(s.max_stop_bytes(), 2);
        assert!(!s.push("x \u{FFFD} a\u{FFFD}b"));
        assert!(!s.matches_tail("a\u{FFFD}b"));
        assert!(s.push("ok"));
        assert!(!OneShotStop::new(&stops(&["\u{FFFD}"])).is_active());
    }

    #[test]
    fn the_tail_gives_back_memory_after_a_huge_piece() {
        let mut s = OneShotStop::new(&stops(&["never-there"]));
        assert!(!s.push(&"m".repeat(10 * 1024 * 1024)));
        assert!(s.tail_len() <= TAIL_BYTES);
        assert!(
            s.tail_capacity() <= 4 * TAIL_BYTES,
            "the tail kept {} bytes of capacity",
            s.tail_capacity()
        );
    }

    /// A 256-byte stop, split 255|1 and 1|255 after the tail has rolled. The 255|1 split starts
    /// the match exactly at the window's first byte (`len - (max_len - 1)`).
    #[test]
    fn a_256_byte_stop_at_the_window_edge() {
        let stop = format!("Z{}", "q".repeat(MAX_STOP_BYTES - 1));
        for split in [MAX_STOP_BYTES - 1, 1] {
            let mut s = OneShotStop::new(std::slice::from_ref(&stop));
            for _ in 0..(TAIL_BYTES * 3 / 4) {
                assert!(!s.push("ab c"));
            }
            assert_eq!(s.tail_len(), TAIL_BYTES);
            assert!(!s.push(&stop[..split]), "split {split}: matched early");
            assert!(s.push(&stop[split..]), "split {split}: missed at the edge");
        }
    }

    /// The window start (`len - 255`) lands inside a multibyte character; slicing there must not
    /// panic, and a stop ending in the new piece is still found.
    #[test]
    fn a_window_start_inside_a_multibyte_char() {
        let long = "L".repeat(MAX_STOP_BYTES);
        for ch in ["é", "😀"] {
            let mut s = OneShotStop::new(&[long.clone(), format!("{ch}x")]);
            for _ in 0..TAIL_BYTES {
                assert!(!s.push(ch));
            }
            let from = s.tail_len() - (MAX_STOP_BYTES - 1);
            assert!(
                !s.tail.is_char_boundary(from),
                "{ch}: the test must put the window start mid-char (tail {})",
                s.tail_len()
            );
            assert!(s.push("x"), "{ch}: missed the stop");
        }
    }

    #[test]
    fn matches_tail_checks_only_the_given_tail() {
        let mut s = OneShotStop::new(&stops(&["twenty", "😀x"]));
        assert!(s.matches_tail("nineteen twenty"));
        assert!(s.matches_tail("a 😀x b"));
        assert!(!s.matches_tail("nineteen twent"));
        // Stateless: a stop split across two calls is not a match.
        assert!(!s.matches_tail("tw"));
        assert!(!s.matches_tail("enty"));
    }

    /// A byte-level token can complete the stop and also begin a multibyte character: the window
    /// decode then ends in U+FFFD. Stopping there would end the answer on a token whose text a
    /// UTF-8-safe streamer withholds, so the stop lands one token later, once the char completes.
    #[test]
    fn matches_tail_waits_for_a_trailing_partial_char() {
        let mut s = OneShotStop::new(&stops(&["的"]));
        assert!(!s.matches_tail("是的\u{FFFD}"));
        assert!(s.matches_tail("是的你"));
        // A U+FFFD earlier in the window (a split char at its start) doesn't block a match.
        assert!(s.matches_tail("\u{FFFD}是的"));
    }

    /// Feeds `tokens` one per poll, the window decode being the last `window` of them; returns the
    /// poll counts at which the gate was armed.
    fn armed_at(prompt: &str, window: usize, tokens: &[&str]) -> Vec<usize> {
        let mut arm = VisibleArm::new(prompt, window);
        (1..=tokens.len())
            .filter(|&n| arm.armed(n, &tokens[n.saturating_sub(window)..n].concat()))
            .collect()
    }

    #[test]
    fn visible_arm_a_chat_answer_arms_at_once() {
        assert_eq!(
            armed_at("<|user|>hi<|assistant|>", 5, &["Hello", " there"]),
            [1, 2]
        );
        assert!(VisibleArm::always().armed(1, "x"));
    }

    /// An empty prompt: the strip always applies. k0 = 3 ("Hi"), so the gate arms at 3 + window.
    #[test]
    fn visible_arm_empty_prompt_waits_past_the_leading_whitespace() {
        let toks = ["\n", "\n", "Hi", "\n", "a", "b", "c", "d"];
        assert_eq!(armed_at("", 4, &toks), [7, 8]);
    }

    /// A prompt echo: undecided while the output is a prefix of the prompt, then k0 at the first
    /// visible token.
    #[test]
    fn visible_arm_a_prompt_echo_waits_for_the_visible_text() {
        let toks = ["Hel", "lo", "\n", "There", "x", "y", "z", "w", "v"];
        // k0 = 4 ("There"), window 5: armed from 9.
        assert_eq!(armed_at("Hello", 5, &toks), [9]);
    }

    /// An echo longer than the window: the window decode stops being the whole text before the
    /// visible text starts, so it never arms.
    #[test]
    fn visible_arm_a_long_echo_never_arms() {
        let prompt = "a b c d e f";
        let toks = ["a", " b", " c", " d", " e", " f", " X", " Y", " Z", " W"];
        assert!(armed_at(prompt, 4, &toks).is_empty());
    }

    /// A trailing split character might still complete a prompt character: no decision yet.
    #[test]
    fn visible_arm_waits_on_a_trailing_partial_char() {
        let mut arm = VisibleArm::new("是的", 8);
        assert!(!arm.armed(1, "\u{FFFD}"));
        assert!(!arm.armed(2, "是"));
        assert!(!arm.armed(3, "是的"));
        assert!(!arm.armed(4, "是的 ok"));
        assert!(arm.armed(12, "ok"));
    }

    // --- The reasoning gate (a chat reply): the API's rule, on pieces and on windows.

    fn pushed(s: &mut OneShotStop, pieces: &[&str]) -> Vec<bool> {
        pieces.iter().map(|p| s.push(p)).collect()
    }

    #[test]
    fn push_a_stop_inside_the_reasoning_is_not_matched() {
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(false);
        assert_eq!(
            pushed(
                &mut s,
                &["<think>1,2,3,4,5", " ok</think>1, 2, ", "3, 4, 5, 6"]
            ),
            [false, false, true]
        );
        assert_eq!(s.matched(), Some("5"));
    }

    #[test]
    fn push_matches_right_after_the_close_and_in_the_same_piece() {
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(false);
        assert!(s.push("<think>5</think>5"));
        // A close split across pieces.
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(false);
        assert_eq!(
            pushed(&mut s, &["<think>5</th", "in", "k>", "5"]),
            [false, false, false, true]
        );
    }

    #[test]
    fn push_a_prompt_that_opened_the_reasoning() {
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(true);
        assert_eq!(
            pushed(&mut s, &["1,5", "</think>", "x5"]),
            [false, false, true]
        );
        // No `<think>` needed in the reply; one there is still reasoning text.
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(true);
        assert!(!s.push("<think>5 5 5"));
    }

    #[test]
    fn push_a_reasoning_that_never_closes_never_matches() {
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(false);
        assert!(!s.push("<think>"));
        for _ in 0..200 {
            assert!(!s.push("5 5 5 "));
        }
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(true);
        assert!(!s.push(&"5".repeat(10 * TAIL_BYTES)));
    }

    /// While the reply is a proper prefix of `<think>` nothing is decided or matched; the next
    /// piece decides either way.
    #[test]
    fn push_an_undecided_think_prefix_waits() {
        let mut s = OneShotStop::new(&stops(&["<"])).after_reasoning(false);
        assert_eq!(pushed(&mut s, &["<", "thi"]), [false, false]);
        assert!(!s.push("nk>< <"), "decided reasoning: no match");
        // Not `<think>` after all: the held text is answer and matched.
        let mut s = OneShotStop::new(&stops(&["<"])).after_reasoning(false);
        assert_eq!(pushed(&mut s, &["<", "thi"]), [false, false]);
        assert!(s.push("s"));
        // A leading space: not a reasoning reply (the API's rule).
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(false);
        assert!(s.push(" <think>5"));
    }

    /// A stop that starts in the reasoning and ends in the answer is not in the answer.
    #[test]
    fn push_a_stop_straddling_the_close_is_not_matched() {
        let mut s = OneShotStop::new(&stops(&["k>ab", "</think>a"])).after_reasoning(false);
        assert!(!s.push("<think>x</think>a"));
        assert!(!s.push("b"));
        assert!(s.push(" k>ab"));
        assert_eq!(s.matched(), Some("k>ab"));
    }

    /// Without the gate (a prompt-only task) everything is matched, `<think>` or not.
    #[test]
    fn no_gate_matches_inside_the_reasoning_as_before() {
        let mut s = OneShotStop::new(&stops(&["5"]));
        assert!(s.push("<think>1,5"));
        let mut s = OneShotStop::new(&stops(&["5"]));
        assert!(s.matches_tail("<think>1,5"));
        assert_eq!(s.window_bytes(), 1);
    }

    /// The gate's window covers `</think>` whole whatever the stops.
    #[test]
    fn the_gated_window_covers_the_close() {
        let s = OneShotStop::new(&stops(&["5"])).after_reasoning(false);
        assert_eq!(s.max_stop_bytes(), 1);
        assert_eq!(s.window_bytes(), THINK_CLOSE.len());
        let long = "x".repeat(40);
        let s = OneShotStop::new(std::slice::from_ref(&long)).after_reasoning(true);
        assert_eq!(s.window_bytes(), 40);
        assert_eq!(
            OneShotStop::new(&[]).after_reasoning(true).window_bytes(),
            0
        );
    }

    /// Windows of a reply, each with whether it starts at the reply's first byte: the poll loop of
    /// a tail caller.
    fn tails(s: &mut OneShotStop, windows: &[(&str, bool)]) -> Vec<bool> {
        windows
            .iter()
            .map(|&(w, from_start)| {
                if from_start {
                    s.see_reply(w);
                }
                s.matches_tail(w)
            })
            .collect()
    }

    #[test]
    fn tail_a_stop_inside_the_reasoning_is_not_matched_then_the_answer_is() {
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(false);
        assert_eq!(
            tails(
                &mut s,
                &[
                    ("<think>1", true),
                    ("<think>1,5", true),
                    ("1,5,6 ok", false),
                    ("6 ok</think>1", false),
                    ("ok</think>1, 5", false),
                ]
            ),
            [false, false, false, false, true]
        );
    }

    /// The window holding the close also holds reasoning before it: only text after the last
    /// `</think>` is matched, also after the gate has closed.
    #[test]
    fn tail_matches_only_after_the_last_close_in_the_window() {
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(true);
        assert_eq!(
            tails(&mut s, &[("4,5</think>x", false), ("4,5</think>xy", false)]),
            [false, false]
        );
        assert!(s.matches_tail("5</think>xy5"));
        // A literal `</think>` later in the answer: matching after it is still the answer.
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(true);
        assert!(s.matches_tail("a</think>b</think>5"));
    }

    #[test]
    fn tail_a_prompt_that_opened_the_reasoning_needs_no_start() {
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(true);
        assert_eq!(
            tails(
                &mut s,
                &[("1,5", false), ("5 5", false), ("5</think>ok", false)]
            ),
            [false, false, false]
        );
        assert!(s.matches_tail("ok 5"));
    }

    #[test]
    fn tail_a_reasoning_that_never_closes_never_matches() {
        let mut s = OneShotStop::new(&stops(&["5"])).after_reasoning(false);
        s.see_reply("<think>");
        for _ in 0..50 {
            assert!(!s.matches_tail("5 5 5 </think"));
        }
    }

    /// Undecided while the reply is a proper prefix of `<think>`; a start that is never seen
    /// (the window moved past it first) never matches.
    #[test]
    fn tail_an_undecided_start_never_matches() {
        let mut s = OneShotStop::new(&stops(&["<", "x"])).after_reasoning(false);
        assert_eq!(
            tails(&mut s, &[("<", true), ("<thi", true)]),
            [false, false]
        );
        assert!(!s.matches_tail("hi x"), "the start was not seen yet");
        // Decided by a later whole reply.
        assert!(tails(&mut s, &[("<this x", true)])[0]);
        // The caller never has the start.
        let mut s = OneShotStop::new(&stops(&["x"])).after_reasoning(false);
        assert!(!s.matches_tail("x x x"));
    }

    #[test]
    fn tail_a_stop_straddling_the_close_is_not_matched() {
        let mut s = OneShotStop::new(&stops(&["k>a"])).after_reasoning(false);
        s.see_reply("<think>");
        assert!(!s.matches_tail("x</think>a"));
        assert!(
            !s.matches_tail("hink>ab"),
            "a window that starts inside the close"
        );
        assert!(!s.matches_tail("</think>ab"));
        assert!(s.matches_tail("abc k>a"));
    }

    /// After the close scrolled out, a window is all answer; one that starts inside the close
    /// skips the close's piece.
    #[test]
    fn tail_after_the_close_scrolled_out_is_answer() {
        let mut s = OneShotStop::new(&stops(&["5", ">"])).after_reasoning(true);
        assert!(!s.matches_tail("4</think>a"));
        assert!(!s.matches_tail("nk>a b"), "the close's piece is skipped");
        assert!(!s.matches_tail("> b c"), "even its last byte");
        assert!(s.matches_tail("b c 5"));
        assert!(s.matches_tail("c d > e"));
    }

    /// A U+FFFD at the end still blocks a match in the answer; the gate's state still moves.
    #[test]
    fn tail_the_replacement_char_rule_is_unchanged_with_the_gate() {
        let mut s = OneShotStop::new(&stops(&["的"])).after_reasoning(true);
        assert!(!s.matches_tail("的</think>是的\u{FFFD}"));
        assert!(
            s.matches_tail("是的你"),
            "closed by the window that ended in U+FFFD"
        );
        let mut s = OneShotStop::new(&stops(&["a\u{FFFD}", "ok"])).after_reasoning(false);
        s.see_reply("x");
        assert!(!s.matches_tail("a\u{FFFD}b"));
        assert!(s.matches_tail("ok"));
    }

    fn chat_task(stops_: &[&str], opens: bool) -> GenerationTask {
        let mut t = GenerationTask::new("t", "<|user|>hi<|assistant|>");
        t.sampling.stop = stops(stops_);
        t.messages = vec![cascadia_types::ChatTurn {
            role: "user".into(),
            content: "hi".into(),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        t.reply_opens_in_reasoning = opens;
        t
    }

    /// `for_task`: a chat reply is gated, a prompt-only task is not, a disabled check has no stops,
    /// and a resumed turn whose start is unseen never matches.
    #[test]
    fn for_task_picks_the_gate_from_the_task() {
        let chat = chat_task(&["5"], false);
        let mut s = OneShotStop::for_task(&chat, true);
        assert!(!s.push("<think>5"));
        let mut s = OneShotStop::for_task(&chat, true);
        assert!(s.push("5"));
        assert!(!OneShotStop::for_task(&chat, false).is_active());

        let mut s = OneShotStop::for_task(&chat_task(&["5"], true), true);
        assert!(!s.push("5"));
        assert!(s.push("</think>5"));

        let mut raw = chat_task(&["5"], false);
        raw.messages.clear();
        let mut s = OneShotStop::for_task(&raw, true);
        assert!(s.push("<think>5"), "a prompt-only task matches everywhere");
        raw.reply_opens_in_reasoning = true;
        let mut s = OneShotStop::for_task(&raw, true);
        assert!(!s.push("5"), "the flag alone gates");

        let mut resumed = chat_task(&["5"], false);
        resumed.resume_token_ids = Some(vec![1, 2]);
        let mut s = OneShotStop::for_task(&resumed, true);
        s.see_reply("5");
        assert!(!s.matches_tail("5"));
        assert!(!s.push("5"));
        resumed.reply_opens_in_reasoning = true;
        let mut s = OneShotStop::for_task(&resumed, true);
        assert!(s.matches_tail("x</think>5"));
    }

    /// The visible text a tail caller hands `see_reply`: the decode as is, or stripped and trimmed.
    #[test]
    fn visible_reply_follows_the_strip_rule() {
        let mut arm = VisibleArm::new("<|user|>hi", 8);
        assert!(arm.armed(1, "<think>"));
        assert_eq!(arm.visible_reply("<think>"), Some("<think>"));
        let mut arm = VisibleArm::new("Q", 8);
        assert!(!arm.armed(1, "Q"));
        assert_eq!(arm.visible_reply("Q"), None);
        assert!(!arm.armed(2, "Q\n <think>"));
        assert_eq!(arm.visible_reply("Q\n <think>"), Some("<think>"));
        assert_eq!(VisibleArm::always().visible_reply("x"), Some("x"));
    }
}
