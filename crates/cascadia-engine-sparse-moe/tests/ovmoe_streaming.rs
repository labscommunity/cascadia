//! Task 3 (issue-34 Option B): `OvMoeEngine`'s multi-stage rank-0 path
//! converted from a whole-turn burst driver to a per-token streaming state
//! machine (`begin_generation_ovmoe` / `decode_step_ovmoe` / `finalize_ovmoe`),
//! plus streamed Option B resume and the single-stage sentinel decline.
//! Mirrors `tests/sparse_streaming.rs` (Task 2) but drives the OV-IR
//! (MiniMax-M2) backend over a REAL two-rank loopback transport.
//!
//! Gated on `M2_MODEL_DIR` (see `tests/minimax_m2_eval.rs`): the fixture
//! cannot be committed. CI skips this file; the rig cert is the enforcement
//! gate for what's below.
//!
//! `Engine::step` is SYNC and `block_on`s internally — every test here drives
//! `head.step()` from a plain `#[test]` thread. A `#[tokio::test]` would
//! deadlock (the calling thread would already be inside the single-threaded
//! test runtime `step()` tries to re-enter).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use cascadia_engine::{Builder, Engine};
use cascadia_engine_sparse_moe::{Manifest, SparseMoEBuilder, SparseMoEBuilderConfig};
use cascadia_types::{FinishReason, GenerationTask, PeerEndpoint, PeerLayout, ShardSpec};

fn model_dir() -> Option<PathBuf> {
    std::env::var("M2_MODEL_DIR")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.exists())
}

fn shard(is_first: bool, is_last: bool) -> ShardSpec {
    ShardSpec {
        model_id: "m2".into(),
        // 0/0: `load_staged` treats an unset layer_end as "even split" for
        // OV-IR shells (engine.rs `is_ov` branch) — no need to compute it here.
        layer_start: 0,
        layer_end: 0,
        total_layers: 0,
        device: "CPU".into(),
        is_first_stage: is_first,
        is_last_stage: is_last,
        tp_size: 1,
        tp_rank: 0,
    }
}

/// OS-assigned free TCP port. Small bind-then-drop TOCTOU race, acceptable
/// for a rig-only, non-CI test.
fn free_port() -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let port = l.local_addr().expect("local_addr").port();
    drop(l);
    port
}

/// Build a live 2-rank OV-IR chain: rank 0 (head, the API-facing driver
/// under test) and rank 1 (worker/last-stage). Same scaffold as
/// `tests/sparse_streaming.rs::two_rank_harness`, generalized to the OV-IR
/// (MiniMax-M2) backend built the way `tests/minimax_m2_eval.rs`'s
/// `minimax_m2_two_rank_pipeline_matches_hf_reference` builds one, but
/// through the real `Engine`/wire path instead of driving `OvMoeRunner`
/// directly.
fn two_rank_harness() -> (Box<dyn Engine>, JoinHandle<()>) {
    let (head, worker, _kill) = two_rank_harness_killable();
    (head, worker)
}

/// `two_rank_harness` plus a kill switch: setting the flag makes the worker
/// loop return (dropping the engine + its runtime, closing the sockets), so a
/// test can simulate mid-decode chain death and join the worker thread.
fn two_rank_harness_killable() -> (Box<dyn Engine>, JoinHandle<()>, Arc<AtomicBool>) {
    let (head, worker, kill, _mute) = two_rank_harness_faultable();
    (head, worker, kill)
}

/// `two_rank_harness_killable` plus a MUTE switch: setting it makes the worker
/// loop spin WITHOUT stepping — its sockets stay open but it never replies.
/// This is the rig's real mid-decode death shape: the enterprise bridge parks
/// a dead pipeline leg instead of closing the engine-side loopback, so the
/// head sees silence, not a transport error (rig 2026-08-27 resume stall).
fn two_rank_harness_faultable() -> (
    Box<dyn Engine>,
    JoinHandle<()>,
    Arc<AtomicBool>,
    Arc<AtomicBool>,
) {
    let dir = model_dir().expect("caller must gate on model_dir() first");
    let port = free_port();

    // The worker's startup errors must reach the test: its JoinHandle is
    // never joined, so a bare `expect` panic there is swallowed and the
    // head then blocks in connect for CASCADIA_CONNECT_TIMEOUT_SECS
    // (default 300s) with the real cause invisible.
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    let kill = Arc::new(AtomicBool::new(false));
    let kill_worker = Arc::clone(&kill);
    let mute = Arc::new(AtomicBool::new(false));
    let mute_worker = Arc::clone(&mute);
    let worker_dir = dir.clone();
    let worker_thread = std::thread::spawn(move || {
        let worker_rt = tokio::runtime::Runtime::new().expect("worker runtime");
        let built: Result<Box<dyn Engine>, String> = worker_rt.block_on(async move {
            let mut wb = SparseMoEBuilder::new(
                SparseMoEBuilderConfig::new(worker_dir.to_str().expect("utf8 path"), "CPU")
                    .with_rank(1, 2),
            );
            wb.configure_listen("127.0.0.1", port);
            wb.connect(PeerLayout::last_of(PeerEndpoint::new("127.0.0.1", port)))
                .await
                .map_err(|e| format!("worker connect: {e:?}"))?;
            let _progress = wb
                .load(shard(false, true))
                .await
                .map_err(|e| format!("worker load: {e:?}"))?;
            Box::new(wb)
                .build()
                .map_err(|e| format!("worker build: {e:?}"))
        });
        let mut worker = match built {
            Ok(w) => {
                let _ = ready_tx.send(Ok(()));
                w
            }
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        // Drive the worker for the rest of the test process; no explicit
        // stop signal needed (matches sparse_streaming.rs).
        loop {
            if kill_worker.load(Ordering::Relaxed) {
                // Simulated chain death: return, dropping the engine and its
                // runtime — sockets close and the head's next forward fails.
                return;
            }
            if mute_worker.load(Ordering::Relaxed) {
                // Mute: alive, sockets open, never replies.
                std::thread::sleep(std::time::Duration::from_millis(20));
                continue;
            }
            let _ = worker.step();
        }
    });

    // The worker's accept only unblocks once the head dials in, so the head
    // MUST be built concurrently — readiness is checked after, not before.
    let head_shard_dir = dir.clone();
    let head_rt = tokio::runtime::Runtime::new().expect("head runtime");
    let head_res: Result<Box<dyn Engine>, String> = head_rt.block_on(async move {
        let mut hb = SparseMoEBuilder::new(
            SparseMoEBuilderConfig::new(head_shard_dir.to_str().expect("utf8 path"), "CPU")
                .with_rank(0, 2),
        );
        hb.connect(PeerLayout::first_of(PeerEndpoint::new("127.0.0.1", port)))
            .await
            .map_err(|e| format!("head connect: {e:?}"))?;
        let _progress = hb
            .load(shard(true, false))
            .await
            .map_err(|e| format!("head load: {e:?}"))?;
        Box::new(hb)
            .build()
            .map_err(|e| format!("head build: {e:?}"))
    });
    std::mem::forget(head_rt);
    let head = match head_res {
        Ok(h) => h,
        Err(e) => {
            // Surface the worker's failure as the likely root cause.
            let worker_err = match ready_rx.try_recv() {
                Ok(Err(w)) => format!(" (worker: {w})"),
                _ => String::new(),
            };
            panic!("head startup failed: {e}{worker_err}");
        }
    };
    match ready_rx.recv_timeout(std::time::Duration::from_secs(300)) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => panic!("worker startup failed: {e}"),
        Err(_) => panic!("worker not ready within 300s"),
    }

    (head, worker_thread, kill, mute)
}

/// Single-stage (`total == 1`) OV-IR engine with the server's context
/// `window`: exercises the window cut and the sentinel decline path —
/// MiniMax-M2 single-stage has no forced-prefix resume implementation.
fn single_stage_ovmoe_harness(window: Option<u32>) -> Box<dyn Engine> {
    let dir = model_dir().expect("caller must gate on model_dir() first");
    let rt = tokio::runtime::Runtime::new().expect("runtime");
    let engine: Box<dyn Engine> = rt.block_on(async move {
        let cfg = SparseMoEBuilderConfig::new(dir.to_str().expect("utf8 path"), "CPU")
            .with_context_window(window);
        let mut b = SparseMoEBuilder::new(cfg);
        let _progress = b.load(shard(true, true)).await.expect("load");
        Box::new(b).build().expect("build")
    });
    std::mem::forget(rt);
    engine
}

// Streaming shape: interior token chunks + one empty final marker.
// OvMoe INCLUDES the EOS token in the output (push-then-test), unlike
// SparseMoE — no separate exclusion assertion needed here, just the shape.
#[test]
fn multi_stage_streams_per_token_with_empty_final() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let (mut head, _worker) = two_rank_harness();
    head.submit(GenerationTask::new("t1", "hello").with_max_tokens(4))
        .unwrap();
    let mut chunks = Vec::new();
    for _ in 0..64 {
        chunks.extend(head.step().unwrap());
        if chunks.iter().any(|(_, c)| c.is_final) {
            break;
        }
    }
    let finals: Vec<_> = chunks.iter().filter(|(_, c)| c.is_final).collect();
    assert_eq!(finals.len(), 1);
    assert!(finals[0].1.text.is_empty(), "final marker carries no text");
    assert_eq!(finals[0].1.n_tokens, Some(0));
    let toks: Vec<_> = chunks.iter().filter(|(_, c)| !c.is_final).collect();
    assert!(!toks.is_empty(), "interior token chunks must exist");
    for (_, c) in &toks {
        assert_eq!(c.n_tokens, Some(1));
        assert_eq!(
            c.token_ids,
            vec![c.token_id],
            "token_ids stamped (poison bypass)"
        );
    }
    // The prompt count rides the first token and the final marker.
    let prompt = finals[0]
        .1
        .prompt_tokens
        .expect("final carries prompt_tokens");
    assert!(prompt > 0);
    assert_eq!(toks[0].1.prompt_tokens, Some(prompt), "first token's count");
    assert!(toks[1..].iter().all(|(_, c)| c.prompt_tokens.is_none()));
}

/// OvMoe INCLUDES the EOS token in the output — push-then-test, preserved
/// from the old monolithic decode loop (`generated.push(next_u)` BEFORE the
/// `eos.contains(&next_u)` check). Drive with a generous budget so a model
/// that naturally reaches EOS within it does so; if it does, EOS must be the
/// LAST interior token chunk (nothing streams after it) and count toward
/// n_tokens. If the model never reaches EOS within budget, the shape check
/// alone (exactly one empty final) still holds.
#[test]
fn eos_token_is_included_in_output() {
    let Some(dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let manifest = Manifest::load(&dir).expect("manifest");
    let eos = manifest.eos_token_ids.clone();
    let (mut head, _worker) = two_rank_harness();
    head.submit(GenerationTask::new("teos", "hello").with_max_tokens(64))
        .unwrap();
    let mut chunks = Vec::new();
    for _ in 0..256 {
        chunks.extend(head.step().unwrap());
        if chunks.iter().any(|(_, c)| c.is_final) {
            break;
        }
    }
    let finals: Vec<_> = chunks.iter().filter(|(_, c)| c.is_final).collect();
    assert_eq!(finals.len(), 1);
    let toks: Vec<_> = chunks.iter().filter(|(_, c)| !c.is_final).collect();
    if let Some(pos) = toks
        .iter()
        .position(|(_, c)| eos.contains(&(c.token_id as u32)))
    {
        assert_eq!(
            pos,
            toks.len() - 1,
            "EOS must be the LAST interior chunk — OvMoe includes it, so nothing streams after"
        );
        assert_eq!(finals[0].1.finish_reason, Some(FinishReason::Stop));
    }
}

#[test]
fn resume_seed_streams_continuation_only() {
    let Some(dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let tokenizer =
        tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).expect("model tokenizer");
    let (mut head, _worker) = two_rank_harness();
    let mut task = GenerationTask::new("t2", "hello").with_max_tokens(6);
    task.resume_token_ids = Some(vec![3, 4]); // in-vocab for the test model
    head.submit(task).unwrap();
    let mut chunks = Vec::new();
    for _ in 0..64 {
        chunks.extend(head.step().unwrap());
        if chunks.iter().any(|(_, c)| c.is_final) {
            break;
        }
    }
    // resume_max_new: 6 - 2 = at most 4 NEW tokens; the seed ids are never re-emitted.
    let toks: Vec<_> = chunks.iter().filter(|(_, c)| !c.is_final).collect();
    assert!(
        !toks.is_empty(),
        "resume must stream at least one continuation token — an empty stream \
         passes every assertion below vacuously"
    );
    assert!(toks.len() <= 4);
    let fin = chunks
        .iter()
        .find(|(_, c)| c.is_final)
        .expect("a final chunk");
    if fin.1.finish_reason == Some(FinishReason::Length) {
        assert_eq!(
            toks.len(),
            4,
            "Length final => exactly max_tokens - seed_len interior chunks"
        );
    }
    let streamed: String = toks.iter().map(|(_, c)| c.text.as_str()).collect();
    let seed_text = tokenizer.decode(&[3u32, 4], true).unwrap();
    assert!(
        !seed_text.is_empty(),
        "fixture ids must decode to text or the re-emission assertion below is vacuous"
    );
    assert!(
        !streamed.starts_with(&seed_text),
        "streamed deltas re-emitted the forced prefix: {streamed:?}"
    );
}

#[test]
fn zero_budget_resume_finals_immediately_length() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let (mut head, _worker) = two_rank_harness();
    let mut task = GenerationTask::new("t3", "hello").with_max_tokens(2);
    task.resume_token_ids = Some(vec![3, 4]); // budget fully consumed by seed
    head.submit(task).unwrap();
    let chunks = head.step().unwrap();
    assert_eq!(chunks.len(), 1);
    assert!(chunks[0].1.is_final);
    assert_eq!(chunks[0].1.n_tokens, Some(0));
    assert_eq!(chunks[0].1.finish_reason, Some(FinishReason::Length));
}

#[test]
fn cancel_mid_decode_clears_active() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let (mut head, _worker) = two_rank_harness();
    head.submit(GenerationTask::new("t4", "hello").with_max_tokens(50))
        .unwrap();
    let first = head.step().unwrap(); // begin + first token
    assert!(!first.is_empty());
    assert!(
        !first[0].1.is_final,
        "first step must be an interior token — a final here means no \
         generation was active and the cancel below tests nothing"
    );
    head.cancel(&"t4".to_string());
    let after = head.step().unwrap();
    assert!(
        after.is_empty(),
        "cancelled task must emit nothing and free the slot"
    );
    // Recovery: the worker was abandoned mid-sequence; the next task's begin
    // issues a fresh chain reset, so a full turn must still complete cleanly
    // (protocol desync here is the actual failure cancel risks).
    head.submit(GenerationTask::new("t5", "hello again").with_max_tokens(3))
        .unwrap();
    let mut chunks = Vec::new();
    for _ in 0..64 {
        chunks.extend(head.step().unwrap());
        if chunks.iter().any(|(_, c)| c.is_final) {
            break;
        }
    }
    assert!(
        chunks.iter().any(|(_, c)| c.is_final && c.error.is_none()),
        "post-cancel task must complete cleanly: {chunks:?}"
    );
}

/// Single-stage MiniMax-M2 answers on one final chunk, which the API cannot
/// cut, so the engine ends it where the prompt and the answer fill the window.
#[test]
fn single_stage_answer_ends_at_the_context_window() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let run = |window| {
        let mut eng = single_stage_ovmoe_harness(window);
        eng.submit(GenerationTask::new("tw", "hello").with_max_tokens(8))
            .unwrap();
        let chunks = eng.step().unwrap();
        assert_eq!(chunks.len(), 1, "one final chunk carries the answer");
        let c = &chunks[0].1;
        (
            c.prompt_tokens.expect("prompt_tokens"),
            c.n_tokens.expect("n_tokens"),
            c.finish_reason,
        )
    };
    let (prompt, uncut, _) = run(None);
    if uncut <= 2 {
        eprintln!("the model stops after {uncut} tokens; skipping");
        return;
    }
    let cut = run(Some(prompt + 2));
    assert_eq!(cut, (prompt, 2, Some(FinishReason::Length)));
}

/// Single-stage MiniMax-M2 has no forced-prefix resume implementation
/// (unlike single-stage SparseMoE — see `crates/cascadia-types/src/task.rs`'s
/// `append_resume_ids`). A resumed task must be declined with the
/// `resume_unsupported:` sentinel as the FIRST and ONLY chunk, so the
/// scheduler's B6 retry excludes this peer and re-routes instead of silently
/// regenerating from scratch.
#[test]
fn single_stage_declines_seeded_task_with_sentinel_first_chunk() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let mut eng = single_stage_ovmoe_harness(None);
    let mut task = GenerationTask::new("t", "hi").with_max_tokens(4);
    task.resume_token_ids = Some(vec![3]);
    eng.submit(task).unwrap();
    let chunks = eng.step().unwrap();
    assert_eq!(chunks.len(), 1, "decline must be the FIRST and only chunk");
    let c = &chunks[0].1;
    let reason = c
        .error
        .as_deref()
        .expect("decline is an error chunk (Chunk.error field)");
    assert!(
        reason.starts_with("resume_unsupported:"),
        "sentinel must PREFIX the reason (callers match it with a starts_with check)"
    );
}

/// The headline Option B invariant: a mid-decode chain death surfaces an
/// ERROR chunk and NEVER a success-shaped final — a final marker would trip
/// the scheduler's saw_final latch and permanently block the forced-prefix
/// rescue. (Deliberate divergence from PipelineEngine's partial-final; see
/// the decode step's Err arm.) Reverting that arm to the old partial-final
/// behavior passes every other test in this suite.
#[test]
fn mid_decode_chain_death_is_an_error_chunk_never_a_final() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let (mut head, worker, kill) = two_rank_harness_killable();
    head.submit(GenerationTask::new("tkill", "hello").with_max_tokens(400))
        .unwrap();
    // Stream a few tokens first so the death is genuinely MID-decode.
    let mut chunks = Vec::new();
    for _ in 0..3 {
        chunks.extend(head.step().unwrap());
    }
    assert!(
        chunks.iter().all(|(_, c)| !c.is_final),
        "budget 400 must not finish within 3 steps: {chunks:?}"
    );
    kill.store(true, Ordering::Relaxed);
    worker.join().expect("worker thread exits on kill");
    // Keep stepping until the failure surfaces (the in-flight recv trips its
    // bounded transport timeout first).
    let mut saw_error = false;
    'outer: for _ in 0..64 {
        let out = head.step().unwrap();
        for (_, c) in &out {
            assert!(
                c.error.is_some() || !c.is_final,
                "chain death must never produce a success-shaped final: {c:?}"
            );
            if c.error.is_some() {
                saw_error = true;
                break 'outer;
            }
        }
    }
    assert!(saw_error, "chain death must surface an error chunk");
}

/// The 2026-08-27 rig stall: a downstream that goes SILENT (socket open, no
/// replies — the bridge parks dead legs, it does not close them) must surface
/// an error chunk within the engine's bounded reply deadline, well under the
/// gateway's 180 s inter-token budget — not hang until the gateway kills the
/// stream with nothing for the resume splicer to rescue.
#[test]
fn mid_decode_silent_worker_errors_within_deadline() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let (mut head, _worker, _kill, mute) = two_rank_harness_faultable();
    head.submit(GenerationTask::new("tmute", "hello").with_max_tokens(400))
        .unwrap();
    let mut chunks = Vec::new();
    for _ in 0..3 {
        chunks.extend(head.step().unwrap());
    }
    assert!(chunks.iter().all(|(_, c)| !c.is_final));
    mute.store(true, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    let mut saw_error = false;
    'outer: while t0.elapsed() < std::time::Duration::from_secs(170) {
        let out = head.step().unwrap();
        for (_, c) in &out {
            assert!(
                c.error.is_some() || !c.is_final,
                "silent worker must never produce a success-shaped final: {c:?}"
            );
            if c.error.is_some() {
                saw_error = true;
                break 'outer;
            }
        }
    }
    assert!(
        saw_error,
        "no error chunk within 170s — the bounded reply deadline did not fire \
         (gateway inter-token budget is 180s; the engine must beat it)"
    );
}

// ---- M18 task 6b: single-stage in-flight cancel and stop ------------------
//
// The MiniMax-M2 single-stage path makes the whole answer in one blocking
// `OvMoeRunner::generate_with_cache` call. These drive the polled runner call
// directly (a `should_stop` that ends at a known token, deterministic) and the
// single-stage engine through `Engine::step`. Gated on `M2_MODEL_DIR`; red at
// the base (no `*_polled` API, no handle), green at the tip, on the box.

fn single_stage_ov_runner() -> cascadia_engine_sparse_moe::OvMoeRunner {
    let dir = model_dir().expect("caller must gate on model_dir() first");
    cascadia_engine_sparse_moe::OvMoeRunner::load(
        dir,
        "CPU",
        cascadia_ov_genai_shim::PluginConfig::new(),
        None,
    )
    .expect("load OvMoeRunner")
}

fn single_stage_ovmoe_engine(stop_check: bool) -> Box<dyn Engine> {
    let dir = model_dir().expect("caller must gate on model_dir() first");
    let rt = tokio::runtime::Runtime::new().expect("runtime");
    let engine: Box<dyn Engine> = rt.block_on(async move {
        let mut b = SparseMoEBuilder::new(
            SparseMoEBuilderConfig::new(dir.to_str().expect("utf8 path"), "CPU")
                .with_engine_stop_check(stop_check),
        );
        let _progress = b.load(shard(true, true)).await.expect("load");
        Box::new(b).build().expect("build")
    });
    std::mem::forget(rt);
    engine
}

const OV_POLL_PROMPT: [u32; 6] = [1, 2, 3, 4, 5, 6];

#[test]
fn single_stage_polled_cancel_at_decode_token_k_returns_k_tokens() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let mut r = single_stage_ov_runner();
    let cfg = cascadia_engine_sparse_moe::SamplingConfig::default(); // greedy
    let (baseline, _) = r
        .generate_with_cache(&OV_POLL_PROMPT, 12, &cfg, None)
        .expect("baseline");
    let k = 3usize;
    assert!(baseline.len() > k, "baseline too short: {baseline:?}");
    let mut polls = 0usize;
    let (got, snap) = r
        .generate_with_cache_polled(&OV_POLL_PROMPT, 12, &cfg, None, &mut |ids| {
            polls += 1;
            ids.len() >= k
        })
        .expect("polled");
    assert!(snap.is_none(), "no cache, no snapshot");
    assert_eq!(got, baseline[..k], "a stop at token k returns the first k");
    // One poll per prefill token, then one per decode token after the first.
    assert_eq!(polls, OV_POLL_PROMPT.len() + k);
}

#[test]
fn single_stage_prefill_cancel_leaves_the_prefix_cache_unchanged() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let mut r = single_stage_ov_runner();
    let cfg = cascadia_engine_sparse_moe::SamplingConfig::default();
    let (baseline, _) = r
        .generate_with_cache(&OV_POLL_PROMPT, 6, &cfg, None)
        .expect("baseline");
    // Another prompt (no shared prefix) is cached first; the cancel must leave
    // that entry alone.
    let other: [u32; 4] = [7, 8, 9, 10];
    let mut cache = cascadia_engine_sparse_moe::ov_kv_cache::OvMoeKvPrefixCache::new(4);
    let (_, snap) = r
        .generate_with_cache(&other, 6, &cfg, Some(&mut cache))
        .expect("other");
    assert!(snap.is_some());
    assert_eq!(cache.len(), 1);
    // A prompt that extends `other`: it hits that entry while it is intact.
    let other_ext: [u32; 5] = [7, 8, 9, 10, 11];
    let (other_ext_cold, _) = r
        .generate_with_cache(&other_ext, 6, &cfg, None)
        .expect("cold");
    let mut polls = 0usize;
    let (got, snap) = r
        .generate_with_cache_polled(&OV_POLL_PROMPT, 6, &cfg, Some(&mut cache), &mut |_| {
            polls += 1;
            polls >= 3 // before the third prefill token
        })
        .expect("polled");
    assert!(got.is_empty(), "a prefill stop generates nothing: {got:?}");
    assert!(snap.is_none(), "nothing for the engine to mirror");
    assert_eq!(cache.len(), 1, "a partial prefill must not be cached");
    // The next same-prompt run is a MISS (it inserts and returns the
    // snapshot) with the baseline answer.
    let (again, snap) = r
        .generate_with_cache(&OV_POLL_PROMPT, 6, &cfg, Some(&mut cache))
        .expect("again");
    assert!(snap.is_some(), "a miss returns the inserted snapshot");
    assert_eq!(cache.len(), 2);
    assert_eq!(again, baseline);
    // The other entry is untouched: the extended prompt HITs it (no snapshot,
    // no insert) and the warm answer equals the cold one.
    let (warm, snap) = r
        .generate_with_cache(&other_ext, 6, &cfg, Some(&mut cache))
        .expect("warm");
    assert!(snap.is_none(), "a hit returns no snapshot");
    assert_eq!(cache.len(), 2);
    assert_eq!(warm, other_ext_cold);
}

#[test]
fn single_stage_engine_cancel_before_begin_is_an_empty_cancelled_final() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let mut eng = single_stage_ovmoe_engine(true);
    let h = eng
        .inflight_cancel()
        .expect("single-stage engine has a handle");
    h.cancel(&"c1".to_string());
    eng.submit(GenerationTask::new("c1", "hello").with_max_tokens(8))
        .unwrap();
    let out = eng.step().unwrap();
    assert_eq!(out.len(), 1);
    let c = &out[0].1;
    assert!(
        c.is_final && c.error.is_none() && c.text.is_empty(),
        "{c:?}"
    );
    assert_eq!(c.finish_reason, Some(FinishReason::Cancelled));
    assert!(!h.cancelled(), "end() freed the handle");
    eng.submit(GenerationTask::new("c2", "hello").with_max_tokens(2))
        .unwrap();
    let out = eng.step().unwrap();
    assert!(out[0].1.is_final && out[0].1.error.is_none());
    assert_ne!(out[0].1.finish_reason, Some(FinishReason::Cancelled));
}

/// A stop taken from the middle of the baseline answer ends the run early with
/// `stop`, and the text keeps the stop (the API makes the cut).
#[test]
fn single_stage_engine_stops_at_a_stop_string() {
    let Some(_dir) = model_dir() else {
        eprintln!("M2_MODEL_DIR not set; skipping");
        return;
    };
    let mut eng = single_stage_ovmoe_engine(true);
    eng.submit(GenerationTask::new("s0", "hello").with_max_tokens(24))
        .unwrap();
    let base = eng.step().unwrap().remove(0).1;
    let text = base.text.clone();
    let Some(stop) = middle_stop(&text) else {
        eprintln!("baseline text too short for a stop test: {text:?}; skipping");
        return;
    };
    let mut task = GenerationTask::new("s1", "hello").with_max_tokens(24);
    task.sampling.stop = vec![stop.clone()];
    eng.submit(task).unwrap();
    let c = eng.step().unwrap().remove(0).1;
    assert_eq!(c.finish_reason, Some(FinishReason::Stop), "{c:?}");
    assert!(c.text.contains(&stop), "{:?} lacks {stop:?}", c.text);
    assert!(c.n_tokens.unwrap() < base.n_tokens.unwrap(), "ended early");

    // One model in memory at a time.
    drop(eng);
    let mut off = single_stage_ovmoe_engine(false);
    let mut task = GenerationTask::new("s2", "hello").with_max_tokens(24);
    task.sampling.stop = vec![stop];
    off.submit(task).unwrap();
    let c = off.step().unwrap().remove(0).1;
    assert_eq!(c.n_tokens, base.n_tokens);
    assert_eq!(c.text, text);
}

/// A few chars from the second quarter of `text`, if it has enough.
fn middle_stop(text: &str) -> Option<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 16 {
        return None;
    }
    let s: String = chars[chars.len() / 4..chars.len() / 4 + 4].iter().collect();
    (!s.trim().is_empty() && !s.contains('\u{FFFD}')).then_some(s)
}
