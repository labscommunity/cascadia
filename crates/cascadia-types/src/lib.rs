//! Engine-agnostic core types.
//!
//! Mirrors `cascadia/shared/types.py`, `cascadia/shared/shard.py`, and the
//! peer-layout types from `cascadia/shared/topology.py`. The richer
//! topology graph lives in `cascadia-topology` (it carries state +
//! behaviour).

pub mod chunk;
pub mod context_window;
pub mod decision;
pub use decision::*;
pub mod error;
pub mod load;
pub mod peer;
pub mod shard;
pub mod stats;
pub mod task;

pub use chunk::{Chunk, FinishReason, TokenLogprobs, TopLogprob};
pub use context_window::context_window_of;
pub use error::Error;
pub use load::LoadProgress;
pub use peer::{PeerEndpoint, PeerLayout};
pub use shard::{ShardPlan, ShardSpec};
pub use stats::ApiStats;
pub use task::{
    append_resume_ids, resume_generated_seed, validate_resume_ids, ChatTurn, GenerationTask,
    GrammarKind, GrammarSpec, SamplingParams, TaskId, JSON_OBJECT_SCHEMA,
};
