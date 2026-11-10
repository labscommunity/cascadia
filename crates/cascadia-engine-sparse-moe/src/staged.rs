//! `StagedRunner` — the arch-agnostic surface the pipeline engine
//! ([`crate::engine::PipelineEngine`]) drives. One contiguous layer slice per
//! rank: rank 0 embeds + drives, mids relay the hidden state, the last rank
//! runs the head + sampler. Implemented by the dsv4 and glm5 Rust shells
//! (minimax keeps its own engine — different disconnect semantics).
//!
//! `generate` / `generate_argmax` are provided (default) methods built on the
//! required primitives, so every backend shares one single-stage sampling loop.

use crate::sampling::{init_rng, sample, SamplingConfig};

/// Wall-clock split of one generation: the prompt forward plus the first
/// sample, then the decode steps (each a full forward + head + sample) after
/// it. `decode_steps` is the number of timed steps, i.e. tokens minus one.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct GenTiming {
    pub prefill_s: f64,
    pub decode_s: f64,
    pub decode_steps: usize,
}

impl GenTiming {
    /// Decode tokens per second over the timed steps (0 without any).
    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_s > 0.0 && self.decode_steps > 0 {
            self.decode_steps as f64 / self.decode_s
        } else {
            0.0
        }
    }
}

/// What a runner measured about its own layers, for the stage profile the
/// pipeline engine logs (`CASCADIA_STAGE_PROFILE_SECS`). Cumulative since
/// [`StagedRunner::enable_profile`], except the `_mib` gauges.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RunnerProfile {
    /// Decode steps: attention branch / MLP branch, summed over my layers.
    pub decode_attn_ns: u64,
    pub decode_mlp_ns: u64,
    /// Prefill blocks: the same split.
    pub prefill_attn_ns: u64,
    pub prefill_mlp_ns: u64,
    /// Expert cache: lookups served from RAM / read from the model files.
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_retained_mib: u64,
    pub cache_capacity_mib: u64,
    /// Offloaded attention projections and output head (OpenVINO), inside the
    /// attention / head time above.
    pub ov_attn_calls: u64,
    pub ov_attn_ns: u64,
    pub ov_head_calls: u64,
    pub ov_head_ns: u64,
}

pub trait StagedRunner: Send + 'static {
    /// Short backend name for log lines (`"dsv4"`, `"glm5"`).
    fn arch_name(&self) -> &'static str;

    /// Inter-stage hidden width (the residual-stream width on the wire).
    fn hidden_size(&self) -> usize;

    /// Context budget the caches were sized for; the driver must not forward a
    /// token at an absolute position `>= max_seq`.
    fn max_seq(&self) -> usize;

    /// Stop-token ids (generation ends on any).
    fn eos_token_ids(&self) -> &[u32];

    /// Clear all per-generation state across this stage's layers.
    fn reset(&mut self);

    /// Rank-0 only: token id -> hidden.
    fn embed_token(&self, token: u32) -> Vec<f32>;

    /// Run this stage's layers for one token at absolute `pos`. `token` is
    /// available on the stage that needs raw ids (e.g. dsv4 hash gates, always
    /// rank 0); other backends/ranks ignore it.
    fn forward_layers(&mut self, hidden: Vec<f32>, pos: usize, token: Option<u32>) -> Vec<f32>;

    /// Run `rows` contiguous positions (`base..base+rows`) through this stage's
    /// layers as a batch — the prefill path. `hidden` is `[rows, hidden_size]`;
    /// returns `[rows, hidden_size]`. The default loops [`Self::forward_layers`]
    /// per row (bit-exact, correct for any runner); a backend may override to
    /// batch its MoE so overlapping experts are loaded once. Advances the same
    /// KV state as `rows` sequential `forward_layers` calls.
    fn forward_layers_batch(&mut self, hidden: Vec<f32>, base: usize, rows: usize) -> Vec<f32> {
        let hs = self.hidden_size();
        assert_eq!(
            hidden.len(),
            rows * hs,
            "forward_layers_batch: bad hidden length"
        );
        let mut out = vec![0.0f32; rows * hs];
        for r in 0..rows {
            let h = hidden[r * hs..(r + 1) * hs].to_vec();
            let o = self.forward_layers(h, base + r, None);
            out[r * hs..(r + 1) * hs].copy_from_slice(&o);
        }
        out
    }

    /// Like [`Self::forward_layers_batch`], but also supplies the prompt token
    /// ids for Rank-0 stages whose layers depend on raw token ids (e.g.
    /// `qwen4_moe` Layer-1 PLE N-gram engram). Downstream stages receive
    /// `tokens = None`. Defaults to [`Self::forward_layers_batch`].
    fn forward_layers_batch_with_tokens(
        &mut self,
        hidden: Vec<f32>,
        base: usize,
        rows: usize,
        _tokens: Option<&[u32]>,
    ) -> Vec<f32> {
        self.forward_layers_batch(hidden, base, rows)
    }

    /// Whether [`Self::generate`] may prefill the prompt as one batch via
    /// [`Self::forward_layers_batch_with_tokens`] (dedup expert loads, one head
    /// GEMV). Off by default — a backend opts in when its batched path matches
    /// per-token prefill (including optional per-position prompt token IDs, e.g.
    /// Qwen4 Layer-1 PLE). Bit-exact either way.
    fn supports_batched_prefill(&self) -> bool {
        false
    }

    /// Whether the API/pipeline text decoder should keep non-EOS special tokens
    /// (e.g. `<think>`, `</think>`, `<tool_call>`, `</tool_call>` which Qwen4's
    /// tokenizer flags as special). EOS stop tokens are still stripped.
    fn preserve_special_delimiters(&self) -> bool {
        false
    }

    /// Last-rank only: logits from the final hidden.
    fn head_logits(&self, hidden: &[f32]) -> Vec<f32>;

    /// Last-rank only: logits for `rows` final hiddens (`[rows, hidden]` ->
    /// `[rows, vocab]`). Default loops [`Self::head_logits`]; a backend with a
    /// batched head (one table read per step) overrides.
    fn head_logits_rows(&self, hidden: &[f32], rows: usize) -> Vec<f32> {
        let hs = self.hidden_size();
        assert_eq!(
            hidden.len(),
            rows * hs,
            "head_logits_rows: bad hidden length"
        );
        let mut out = Vec::new();
        for r in 0..rows {
            out.extend(self.head_logits(&hidden[r * hs..(r + 1) * hs]));
        }
        out
    }

    // ---- multi-stream decode (continuous batching) ----------------------
    //
    // A runner that keeps one KV/sequence state per *stream slot* can decode
    // several sequences per step: each step takes one token per active
    // stream, runs attention per stream and the MoE as one batch. All
    // default to "unsupported" (`stream_capacity() == 0`), which keeps every
    // other backend on the one-sequence path.

    /// Stream slots this runner holds (0 = single-sequence only).
    fn stream_capacity(&self) -> usize {
        0
    }

    /// Allocate `n` stream slots (KV + conv state each). Returns `false` if
    /// the runner cannot batch streams.
    fn configure_streams(&mut self, _n: usize) -> bool {
        false
    }

    /// Take a free slot for a new sequence (state cleared); `None` when all
    /// slots are busy.
    fn open_stream(&mut self) -> Option<usize> {
        None
    }

    /// Open a specific slot (a worker rank following rank 0's choice); the
    /// slot's state is cleared even if it was busy. `false` if out of range.
    fn open_stream_at(&mut self, _slot: usize) -> bool {
        false
    }

    /// Release a slot.
    fn close_stream(&mut self, _slot: usize) {}

    /// Positions consumed on `slot` (its next token's absolute position);
    /// `None` when the slot is free or out of range.
    fn stream_pos(&self, _slot: usize) -> Option<usize> {
        None
    }

    /// Prefill `rows` prompt positions of `slot` (`hidden` = `[rows, hidden]`,
    /// positions `stream_pos(slot)..+rows`); returns `[rows, hidden]`.
    fn prefill_stream(&mut self, _slot: usize, _hidden: Vec<f32>, _rows: usize) -> Vec<f32> {
        unimplemented!("this runner does not batch streams")
    }

    /// Decode one token on each of `slots` (`hidden` = `[slots.len(), hidden]`,
    /// row `i` at `stream_pos(slots[i])`); returns `[slots.len(), hidden]` and
    /// advances every listed slot by one. A slot appears at most once.
    fn decode_streams(&mut self, _hidden: Vec<f32>, _slots: &[usize]) -> Vec<f32> {
        unimplemented!("this runner does not batch streams")
    }

    /// Start collecting the runner-side counters [`Self::profile`] reports.
    /// Off until called (the per-layer clocks cost two `Instant::now` each).
    fn enable_profile(&mut self) {}

    /// Runner-side counters for the engine's periodic stage profile; `None`
    /// when the runner keeps none. All fields but the gauges are cumulative.
    fn profile(&self) -> Option<RunnerProfile> {
        None
    }

    /// Distributed KV-prefix cache hooks (pipeline prefix reuse). Default:
    /// unsupported — the glm5 and qwen4 runners implement them, so dsv4 / OV
    /// runners are unaffected. `restore_prefix` restores this rank's cached KV
    /// slice for `key` and returns the restored length (== new pos), or `None`
    /// on a miss. `cache_prefix` snapshots the current KV slice under `key`.
    fn prefix_cache_enabled(&self) -> bool {
        false
    }
    /// Whether rank 0 also saves a snapshot at the end of the prompt, besides
    /// the one at the end of the answer. Only a runner whose chat template
    /// rewrites the previous answer in the next request's history needs it
    /// (qwen4's thinking template: the prompt+answer snapshot never matches a
    /// follow-up). Where prompt+answer already matches (glm5) it would only
    /// spend a cache slot per request and a snapshot before the first token.
    fn save_prompt_end_prefix(&self) -> bool {
        false
    }
    /// Longest prefix-cache key (in tokens) rank 0 saves; a longer one is
    /// skipped on every rank (rank 0 decides, so the index and the slice
    /// caches stay in lockstep). `None`: no limit. qwen4 caps it because
    /// a saved state grows with its length and the cache caps by count only.
    fn max_prefix_tokens(&self) -> Option<usize> {
        None
    }
    fn restore_prefix(&mut self, _key: u64) -> Option<usize> {
        None
    }
    fn cache_prefix(&mut self, _key: u64) {}

    /// Single-stage generation with sampling (greedy when the config says so).
    /// Prompt tokens drive the same per-token path as decode; sampling happens
    /// once after prefill (mirroring the pipeline). A prompt longer than the
    /// context budget is truncated to its first `max_seq` tokens.
    fn generate(&mut self, prompt: &[u32], max_new: usize, cfg: &SamplingConfig) -> Vec<u32> {
        self.generate_reason(prompt, max_new, cfg).0
    }

    /// Like [`Self::generate`], but also reports whether decode stopped because
    /// the context window filled (`pos == max_seq`) rather than by the token cap
    /// or an EOS. The caller needs this to set the OpenAI `finish_reason`: a run
    /// cut off by the window is `length`, not `stop`, even below `max_new`.
    fn generate_reason(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cfg: &SamplingConfig,
    ) -> (Vec<u32>, bool) {
        let (out, cap, _) = self.generate_reason_timed(prompt, max_new, cfg);
        (out, cap)
    }

    /// [`Self::generate_reason`] plus wall-clock timing split into the prefill
    /// (prompt forward + first sample) and the decode steps after it, so a
    /// serving log can report decode tok/s the way the benchmarks do instead
    /// of folding a 25 s prefill into a 16-token request.
    fn generate_reason_timed(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cfg: &SamplingConfig,
    ) -> (Vec<u32>, bool, GenTiming) {
        self.generate_reason_timed_from(prompt, 0, max_new, cfg, &mut |_| {})
    }

    /// [`Self::generate_reason_timed`] resuming from a restored prefix: with
    /// `base > 0` the runner already holds the state of `prompt[..base]`
    /// (a [`Self::restore_prefix`] hit), so it is not reset and only rows
    /// `[base, rows)` are prefilled; `base == 0` resets and prefills the whole
    /// prompt, exactly as before. `base` must be below the prefilled length
    /// (`prompt.len().min(max_seq)`), so the last prompt row always runs and
    /// yields the first sample's logits. `after_prefill` runs once with the
    /// runner at the end of the prompt (positions `[0, rows)`), before the
    /// first decode step — the point the prompt-end prefix snapshot is taken.
    /// The returned [`GenTiming::decode_steps`] is the number of generated
    /// tokens whose state the runner now holds (the last sampled token is
    /// never forwarded).
    fn generate_reason_timed_from(
        &mut self,
        prompt: &[u32],
        base: usize,
        max_new: usize,
        cfg: &SamplingConfig,
        after_prefill: &mut dyn FnMut(&mut Self),
    ) -> (Vec<u32>, bool, GenTiming) {
        self.generate_reason_timed_polled_from(
            prompt,
            base,
            max_new,
            cfg,
            after_prefill,
            &mut |_| false,
        )
    }

    /// [`Self::generate_reason_timed`] that can end early (M18 D3).
    /// `should_stop` gets the tokens generated so far and returns `true` to
    /// stop; the tokens so far are then returned (the `bool` is `false`).
    fn generate_reason_timed_polled(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cfg: &SamplingConfig,
        should_stop: &mut dyn FnMut(&[u32]) -> bool,
    ) -> (Vec<u32>, bool, GenTiming) {
        self.generate_reason_timed_polled_from(prompt, 0, max_new, cfg, &mut |_| {}, should_stop)
    }

    /// [`Self::generate_reason_timed_from`] that can end early (M18 D3): the
    /// body of every single-stage generate. `should_stop` gets the tokens
    /// generated so far and returns `true` to stop; the tokens so far are then
    /// returned (the `bool` is `false`).
    ///
    /// Polling points: before each per-token prefill forward (with no tokens
    /// yet) and before each decode forward. A runner that prefills as one
    /// batch ([`Self::supports_batched_prefill`]: glm, inkling) is polled only
    /// before and after the batch, so a cancel during its prefill waits for
    /// the whole batch. A stop during prefill returns no tokens and skips
    /// `after_prefill`, so no prompt-end prefix state is taken from a partial
    /// prefill. A stop during decode leaves `decode_steps` exact.
    ///
    /// The single-stage engine calls this method, not
    /// [`Self::generate_reason_timed`]. A runner outside this crate that
    /// overrides `generate_reason_timed` with its own loop should override
    /// this method instead (and poll `should_stop` in it): otherwise the
    /// engine runs this provided loop and bypasses its override.
    fn generate_reason_timed_polled_from(
        &mut self,
        prompt: &[u32],
        base: usize,
        max_new: usize,
        cfg: &SamplingConfig,
        after_prefill: &mut dyn FnMut(&mut Self),
        should_stop: &mut dyn FnMut(&[u32]) -> bool,
    ) -> (Vec<u32>, bool, GenTiming) {
        let started = std::time::Instant::now();
        if base == 0 {
            self.reset();
        }
        if prompt.is_empty() {
            return (Vec::new(), false, GenTiming::default());
        }
        let prefill_stopped = |started: std::time::Instant| {
            let timing = GenTiming {
                prefill_s: started.elapsed().as_secs_f64(),
                ..GenTiming::default()
            };
            (Vec::new(), false, timing)
        };
        let max_seq = self.max_seq();
        let mut rng = init_rng(cfg.seed);
        let mut history: Vec<i64> = Vec::new();
        let rows = prompt.len().min(max_seq);
        assert!(
            base < rows,
            "restored prefix ({base}) must be shorter than the prompt ({rows})"
        );
        let last_logits: Vec<f32> = if self.supports_batched_prefill() {
            // Batch-union prefill: embed all rows, run the layers once as a batch,
            // and take the head only at the final position. Bit-identical to the
            // per-token loop; the batched MoE just loads overlapping experts once.
            let hs = self.hidden_size();
            if should_stop(&[]) {
                return prefill_stopped(started);
            }
            let n = rows - base;
            let mut batch = vec![0.0f32; n * hs];
            for (r, &t) in prompt[base..rows].iter().enumerate() {
                batch[r * hs..(r + 1) * hs].copy_from_slice(&self.embed_token(t));
            }
            let h =
                self.forward_layers_batch_with_tokens(batch, base, n, Some(&prompt[base..rows]));
            if should_stop(&[]) {
                return prefill_stopped(started);
            }
            self.head_logits(&h[(n - 1) * hs..n * hs])
        } else {
            // Per-token prefill (backends whose layers need the position's token
            // id, e.g. dsv4 hash gates).
            let mut ll = Vec::new();
            for (pos, &t) in prompt.iter().enumerate().take(rows).skip(base) {
                if should_stop(&[]) {
                    return prefill_stopped(started);
                }
                let h = self.embed_token(t);
                let h = self.forward_layers(h, pos, Some(t));
                ll = self.head_logits(&h);
            }
            ll
        };
        after_prefill(self);
        let mut next = sample(&last_logits, &history, cfg, &mut rng);
        let prefill_s = started.elapsed().as_secs_f64();
        let decode_started = std::time::Instant::now();
        let mut decode_steps = 0usize;
        let mut out = Vec::with_capacity(max_new);
        let mut pos = prompt.len().min(max_seq);
        let mut hit_context_cap = false;
        loop {
            let tok = next as u32;
            out.push(tok);
            history.push(next);
            if out.len() >= max_new || self.eos_token_ids().contains(&tok) {
                break;
            }
            // Stop before forwarding at an absolute position the caches can't
            // hold (== max_seq): that write would index past the cache rows.
            // Checked after the push so the token sampled from the last in-range
            // position is still emitted. This is a truncation, not a natural
            // stop -> the caller reports `length`.
            if pos >= max_seq {
                hit_context_cap = true;
                break;
            }
            if should_stop(&out) {
                break;
            }
            let h = self.embed_token(tok);
            let h = self.forward_layers(h, pos, Some(tok));
            let logits = self.head_logits(&h);
            next = sample(&logits, &history, cfg, &mut rng);
            pos += 1;
            decode_steps += 1;
        }
        let timing = GenTiming {
            prefill_s,
            decode_s: decode_started.elapsed().as_secs_f64(),
            decode_steps,
        };
        (out, hit_context_cap, timing)
    }

    /// Single-stage greedy convenience (warmup / tests).
    fn generate_argmax(&mut self, prompt: &[u32], max_new: usize) -> Vec<u32> {
        self.generate(prompt, max_new, &SamplingConfig::default())
    }
}
