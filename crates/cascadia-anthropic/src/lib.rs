//! The Anthropic Messages API wire format, with no HTTP and no engine code.
//!
//! [`parse_messages`] turns a request body into a [`Request`] and refuses
//! every field the server cannot honour, in Anthropic's own error wording
//! (clients such as Claude Code recover from some of those texts).
//! [`SseEncoder`] and [`Body`] turn the same [`ReplyEvent`]s into a stream
//! or a whole message.

mod arguments;
mod error;
mod json;
mod models;
mod reasoning;
mod reply;
mod request;

pub use arguments::{exact_arguments, Arguments};
pub use error::ApiError;
pub use models::{model_info, model_list, Capabilities, ListQuery, Model};
pub use reasoning::{Reasoning, Split};
pub use reply::{Body, ReplyEvent, SseEncoder, Stop, Usage, PING, SIGNATURE};
pub use request::{
    parse_count, parse_messages, Call, Features, Request, Thinking, Tool, ToolChoice, Turn, Version,
};
