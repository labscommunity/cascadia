//! Splits the reasoning a model opens its reply with from the answer.

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";
const CALL: &str = "<tool_call>";

/// Armed only by the tag itself, at the end of the prompt or the start of the
/// reply: a model that was asked not to reason, or cannot, writes neither.
#[derive(Clone, Debug)]
pub struct Reasoning(State);

#[derive(Clone, Debug)]
enum State {
    /// Nothing but what may still become the opening tag.
    Undecided(String),
    /// Inside, holding what may be the start of the closing tag. `blank`
    /// until the first character that is not white space.
    Inside {
        held: String,
        blank: bool,
        /// A tool call ends the block as well.
        call_ends: bool,
        /// The model did not open the block itself.
        assumed: bool,
        /// The text given out so far.
        seen: String,
    },
    /// Closed, before the answer's first character: the blank lines a model
    /// puts between the two belong to neither.
    Closed,
    Over,
}

/// The parts of a piece of reply text.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Split {
    pub thinking: String,
    pub answer: String,
}

impl Reasoning {
    /// `opened`: the prompt itself ends in the opening tag.
    pub fn new(opened: bool) -> Self {
        Self(if opened {
            State::inside(String::new(), false, true)
        } else {
            State::Undecided(String::new())
        })
    }

    /// For an engine that lets the model write freely before a forced tool
    /// call: everything up to `</think>`, or else up to the call, is reasoning.
    pub fn before_forced_call() -> Self {
        Self(State::inside(String::new(), true, true))
    }

    /// Whether `prompt` ends in an opening tag the reply is to continue.
    pub fn opened_by(prompt: &str) -> bool {
        prompt.trim_end().ends_with(OPEN)
    }

    pub fn push(&mut self, text: &str) -> Split {
        let mut split = Split::default();
        self.0.push(text, &mut split);
        split
    }

    /// The reply ended: text held for a tag that never came goes out as what
    /// it turned out to be.
    ///
    /// `done`: the model ended it, with no call read from it so far. A block it
    /// never closed then held more than reasoning: the call it stopped at, or
    /// the whole answer of a model that skipped the block opened for it.
    pub fn finish(&mut self, done: bool) -> Split {
        match std::mem::replace(&mut self.0, State::Over) {
            State::Undecided(answer) => Split {
                answer,
                ..Split::default()
            },
            State::Inside {
                held,
                assumed,
                mut seen,
                ..
            } => {
                seen.push_str(&held);
                let answer = match seen.find(CALL) {
                    Some(at) if done => seen.split_off(at),
                    None if done && assumed => seen,
                    _ => String::new(),
                };
                Split {
                    thinking: held.trim_end().to_owned(),
                    answer,
                }
            }
            _ => Split::default(),
        }
    }
}

impl State {
    fn inside(held: String, call_ends: bool, assumed: bool) -> Self {
        Self::Inside {
            held,
            blank: true,
            call_ends,
            assumed,
            seen: String::new(),
        }
    }

    fn push(&mut self, text: &str, out: &mut Split) {
        match self {
            Self::Undecided(held) => {
                held.push_str(text);
                let start = held.trim_start();
                if let Some(rest) = start.strip_prefix(OPEN) {
                    *self = Self::inside(rest.to_owned(), false, false);
                    self.push("", out);
                } else if !OPEN.starts_with(start) {
                    out.answer = std::mem::take(held);
                    *self = Self::Over;
                }
            }
            Self::Inside {
                held,
                blank,
                call_ends,
                assumed,
                seen,
            } => {
                held.push_str(text);
                if *blank {
                    held.drain(..held.len() - held.trim_start().len());
                    // Some engines put the tag back though the prompt had it.
                    if let Some(rest) = held.strip_prefix(OPEN) {
                        *held = rest.trim_start().to_owned();
                        *assumed = false;
                    } else if OPEN.starts_with(held.as_str()) {
                        return;
                    }
                    *blank = held.is_empty();
                }
                if let Some(at) = held.find(CLOSE) {
                    out.thinking = held[..at].trim_end().to_owned();
                    let answer = held[at + CLOSE.len()..].to_owned();
                    *self = Self::Closed;
                    return self.push(&answer, out);
                }
                if let Some(at) = held.find(CALL).filter(|_| *call_ends) {
                    out.answer = held.split_off(at);
                    out.thinking = std::mem::take(held).trim_end().to_owned();
                    *self = Self::Over;
                    return;
                }
                // Kept back: a tail either tag may still grow from, and the
                // blank lines before it.
                let partial = |tag: &str| (1..tag.len()).rev().find(|&k| held.ends_with(&tag[..k]));
                let tail = partial(CLOSE).max(partial(CALL)).unwrap_or(0);
                let sent = held[..held.len() - tail].trim_end().len();
                out.thinking = held.drain(..sent).collect();
                seen.push_str(&out.thinking);
            }
            Self::Closed => {
                out.answer = text.trim_start().to_owned();
                if !out.answer.is_empty() {
                    *self = Self::Over;
                }
            }
            Self::Over => out.answer = text.to_owned(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reply split at every size from one byte up: chunking never shows.
    fn split(opened: bool, reply: &str) -> (String, String) {
        let mut seen = Vec::new();
        for size in 1..=reply.len() {
            let mut r = Reasoning::new(opened);
            let (mut thinking, mut answer) = (String::new(), String::new());
            let mut add = |s: Split| {
                thinking.push_str(&s.thinking);
                answer.push_str(&s.answer);
            };
            for piece in reply.as_bytes().chunks(size) {
                add(r.push(std::str::from_utf8(piece).unwrap()));
            }
            add(r.finish(false));
            seen.push((thinking, answer));
        }
        seen.dedup();
        assert_eq!(seen.len(), 1, "{seen:?}");
        seen.remove(0)
    }

    #[test]
    fn splits_at_the_tags_whatever_the_chunks() {
        for (opened, reply, thinking, answer) in [
            (false, "<think>\nwhy not\n</think>\n\n42 ", "why not", "42 "),
            (true, "\nwhy\n\nnot\n</think>\n\n42", "why\n\nnot", "42"),
            (false, "\n<think>\n\n</think>\n\n42", "", "42"),
            (false, "<thin ice", "", "<thin ice"),
            (
                false,
                " plain <think>x</think>",
                "",
                " plain <think>x</think>",
            ),
            (true, "a < b </thin", "a < b </thin", ""),
            (false, "<th", "", "<th"),
            (true, "   ", "", ""),
            (true, "\n<think>why</think>42", "why", "42"),
            (true, "<thin ice</think>42", "<thin ice", "42"),
            (true, "<th", "<th", ""),
            (true, "a <tool_call>x", "a <tool_call>x", ""),
        ] {
            let want = (thinking.to_owned(), answer.to_owned());
            assert_eq!(split(opened, reply), want, "{reply:?}");
        }
    }

    #[test]
    fn a_block_the_model_never_closed_gives_up_its_call_or_answer() {
        for (opened, reply, answer) in [
            (true, "Paris.", "Paris."),
            (
                true,
                "hm\n<tool_call>{}</tool_call>",
                "<tool_call>{}</tool_call>",
            ),
            (false, "<think>hm <tool_call>{}", "<tool_call>{}"),
            (false, "<think>hm", ""),
            (true, "<think>hm", ""),
            (true, "hm</think>Yes", "Yes"),
        ] {
            let mut r = Reasoning::new(opened);
            let mut got = String::new();
            for piece in reply.split_inclusive(['_', '>', 'm']) {
                got.push_str(&r.push(piece).answer);
            }
            got.push_str(&r.finish(true).answer);
            assert_eq!(got, answer, "{reply}");
        }
    }

    #[test]
    fn a_forced_call_ends_the_reasoning_with_or_without_its_tag() {
        for (reply, thinking) in [
            ("<tool_call>{}</tool_call>", ""),
            ("Sure.\n<tool_call>{}</tool_call>", "Sure."),
            ("hm\n</think>\n\n<tool_call>{}</tool_call>", "hm"),
        ] {
            let mut r = Reasoning::before_forced_call();
            let (mut seen, mut answer) = (String::new(), String::new());
            for piece in reply.split_inclusive(['_', '>', 't']) {
                let s = r.push(piece);
                seen.push_str(&s.thinking);
                answer.push_str(&s.answer);
            }
            assert_eq!(seen, thinking, "{reply}");
            assert_eq!(answer, "<tool_call>{}</tool_call>", "{reply}");
        }
    }

    #[test]
    fn a_prompt_opens_the_reasoning_only_at_its_end() {
        assert!(Reasoning::opened_by("<|assistant|><think>\n"));
        assert!(!Reasoning::opened_by("<think>\n\n</think>\n\n"));
    }
}
