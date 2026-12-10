//! End-to-end correctness & pipeline parity tests for `qwen4_moe` (`Qwen4-35B-A3B`).
//!
//! Validates:
//! 1. Exact PyTorch BF16 reference parity on short (dense QSA) and long (sparse
//!    QSA top-k group indexer + mid-prompt EOS PLE segment reset) prompts across
//!    all three XE4NGR1 PLE table formats (`bf16`, `int8`, `int4_had128`).
//! 2. Batched prefill == per-token prefill parity.
//! 3. Multi-stage (2-stage) `Qwen4Runner` + real `cascadia-transport` TCP
//!    pipeline parity where Stage 1 runs from a directory with NO `ple/` folder
//!    at all (proving downstream stages require zero PLE disk/RAM/VRAM).
//! 4. Hybrid state snapshot/restore + `SliceHybridCache` prefix-cache parity
//!    (GDN recurrent + conv + PLE dilated conv + QSA KV + indexer K pool).
//! 5. Mmap `int4_bin` vs eager expert parity.

use std::path::{Path, PathBuf};
use std::process::Command;

use cascadia_engine_sparse_moe::qwen4::qlinear::ShellQuant;
use cascadia_engine_sparse_moe::qwen4::stage::Qwen4Runner;
use cascadia_engine_sparse_moe::qwen4::state::StageStateSnapshot;
use cascadia_engine_sparse_moe::staged::StagedRunner;
use serde::Deserialize;

#[derive(Deserialize)]
struct TinyRef {
    short_prompt: Vec<u32>,
    short_gen: Vec<u32>,
    short_first_logits: Vec<f32>,
    long_prompt: Vec<u32>,
    long_gen: Vec<u32>,
    long_first_logits: Vec<f32>,
}

fn find_python_with_torch() -> Option<PathBuf> {
    let candidates = [
        std::env::var("CASCADIA_TEST_PYTHON")
            .ok()
            .map(PathBuf::from),
        std::env::var("HOME")
            .ok()
            .map(|h| PathBuf::from(h).join("venvs/shard/bin/python3")),
        Some(PathBuf::from("python3")),
    ];
    for cand in candidates.into_iter().flatten() {
        let ok = Command::new(&cand)
            .args(["-c", "import torch, safetensors, numpy"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            return Some(cand);
        }
    }
    None
}

/// Python with torch for the reference export, or `None` to skip the test.
/// `CASCADIA_REQUIRE_TORCH_PARITY=1` is for runs by hand on a machine with
/// torch: a missing torch then fails the test instead of skipping it, so the
/// parity suite cannot pass by skipping. CI does not set it (it has no torch).
fn torch_python_or_skip(test: &str) -> Option<PathBuf> {
    let py = find_python_with_torch();
    if py.is_none() {
        assert!(
            std::env::var("CASCADIA_REQUIRE_TORCH_PARITY").as_deref() != Ok("1"),
            "{test}: CASCADIA_REQUIRE_TORCH_PARITY=1 but no python with torch+safetensors+numpy \
             (set CASCADIA_TEST_PYTHON)"
        );
        eprintln!("skipping {test}: no python with torch+safetensors+numpy");
    }
    py
}

fn export_tiny_fixture(dir: &Path, ple_format: &str, experts_format: &str) -> Option<TinyRef> {
    let py = find_python_with_torch()?;
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/export_qwen4.py");
    let status = Command::new(&py)
        .arg(&script)
        .args([
            "--tiny",
            "--out",
            dir.to_str().unwrap(),
            "--ple-format",
            ple_format,
            "--experts-format",
            experts_format,
        ])
        .status()
        .expect("spawn export_qwen4.py");
    assert!(status.success(), "export_qwen4.py --tiny failed");
    let raw = std::fs::read_to_string(dir.join("reference.json")).expect("read reference.json");
    Some(serde_json::from_str(&raw).expect("parse reference.json"))
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        // `f32::max` drops NaN; keep it so a NaN logit fails `diff < LOGIT_TOL`.
        .fold(0.0f32, |m, d| {
            if m.is_nan() || d.is_nan() {
                f32::NAN
            } else {
                m.max(d)
            }
        })
}

/// Max abs logit difference allowed between the engine and the PyTorch BF16
/// reference (and between eager and mmap experts with INT8 activations).
const LOGIT_TOL: f32 = 2e-2;

/// Compares greedy tokens `got` (engine) with `want` (PyTorch reference),
/// treating a near-tie step as a tie rather than a mismatch.
///
/// Why: BF16 rounding order differs across platforms and kernels, so where the
/// top two logits are within rounding noise a correct implementation's argmax
/// is platform-dependent (PyTorch itself picks different tokens on x86 Linux
/// and Windows from byte-identical weights). At the first differing step `k`,
/// `logits_at(k)` must return the engine's logits for that step (with the
/// shared prefix `want[..k]` fed). If `logit[got[k]] - logit[want[k]]` is at
/// most `2 * LOGIT_TOL` the step is a near-tie: later tokens follow a
/// different prefix and cannot be compared, so the comparison stops and
/// passes. A larger gap is a real mismatch. A negative gap is a mismatch too:
/// the engine's pick is the argmax of its own logits, so the reference token
/// can only outscore it if `logits_at` disagrees with what the engine actually
/// ran (e.g. a batched-prefill bug the per-token recompute doesn't share).
fn check_greedy_tokens(
    label: &str,
    got: &[u32],
    want: &[u32],
    logits_at: impl FnOnce(usize) -> Vec<f32>,
) -> Result<(), String> {
    let Some(k) = got.iter().zip(want).position(|(g, w)| g != w) else {
        return if got.len() == want.len() {
            Ok(())
        } else {
            Err(format!(
                "{label}: engine generated {} tokens, reference {}",
                got.len(),
                want.len()
            ))
        };
    };
    let (a, b) = (got[k], want[k]);
    let logits = logits_at(k);
    let gap = logits[a as usize] - logits[b as usize];
    let max_gap = 2.0 * LOGIT_TOL;
    if (0.0..=max_gap).contains(&gap) {
        eprintln!(
            "{label}: near-tie at step {k}: engine tok {a} vs ref tok {b}, gap {gap} \
             (<= {max_gap}), stopping token comparison"
        );
        Ok(())
    } else {
        Err(format!(
            "{label}: greedy mismatch at step {k}: engine tok {a} vs ref tok {b}, logit gap \
             {gap} outside [0, {max_gap}] (engine {got:?}, reference {want:?})"
        ))
    }
}

#[test]
fn check_greedy_tokens_passes_near_tie_and_fails_real_mismatch() {
    let logits_with_gap = |gap: f32| {
        move |k: usize| {
            assert_eq!(k, 2, "logits must be requested at the first differing step");
            let mut lg = vec![0.0f32; 8];
            lg[5] = 1.0 + gap; // engine token
            lg[7] = 1.0; // reference token
            lg
        }
    };
    let got = [1, 2, 5, 3];
    let want = [1, 2, 7, 4];
    assert!(check_greedy_tokens("t", &got, &want, logits_with_gap(0.01)).is_ok());
    let err = check_greedy_tokens("t", &got, &want, logits_with_gap(0.5)).unwrap_err();
    assert!(
        err.contains("step 2") && err.contains("engine tok 5 vs ref tok 7"),
        "{err}"
    );
    // The reference token outscoring the engine's own pick means the logits
    // checked are not the ones the engine decided on: never a tie.
    assert!(check_greedy_tokens("t", &got, &want, logits_with_gap(-0.01)).is_err());
    assert!(check_greedy_tokens("t", &got, &want, logits_with_gap(f32::NAN)).is_err());
    assert!(max_abs_diff(&[0.0, f32::NAN], &[0.0, 0.0]).is_nan());
    assert!(check_greedy_tokens("t", &want, &want, |_| unreachable!()).is_ok());
    assert!(check_greedy_tokens("t", &want[..3], &want, |_| unreachable!()).is_err());
}

#[test]
fn qwen4_tiny_matches_pytorch_reference_dense_and_sparse_across_ple_formats() {
    if torch_python_or_skip(
        "qwen4_tiny_matches_pytorch_reference_dense_and_sparse_across_ple_formats",
    )
    .is_none()
    {
        return;
    }

    for ple_fmt in ["bf16", "int8", "int4"] {
        let tmp = tempfile::tempdir().unwrap();
        let ref_data = export_tiny_fixture(tmp.path(), ple_fmt, "bf16_st").unwrap();

        let mut runner = Qwen4Runner::load_staged(tmp.path(), Some(128), 0, 1, 0, 0, None, Some(4))
            .expect("load single-stage tiny qwen4");
        assert!(runner.has_ple());

        // 1. Short prompt (dense QSA path: len=6 < budget=16)
        runner.reset();
        let mut h = Vec::new();
        for (pos, &tok) in ref_data.short_prompt.iter().enumerate() {
            let emb = runner.embed_token(tok);
            h = runner.forward_layers(emb, pos, Some(tok));
        }
        let logits_short = runner.head_logits(&h);
        let diff_short = max_abs_diff(&logits_short, &ref_data.short_first_logits);
        assert!(
            diff_short < LOGIT_TOL,
            "[{ple_fmt}] short prompt max logit diff {diff_short} exceeds tolerance"
        );
        let gen_short = runner.generate_argmax(&ref_data.short_prompt, ref_data.short_gen.len());
        check_greedy_tokens(
            &format!("[{ple_fmt}] short greedy generation vs PyTorch ref"),
            &gen_short,
            &ref_data.short_gen,
            |k| {
                logits_after(
                    &mut runner,
                    &ref_data.short_prompt,
                    &ref_data.short_gen[..k],
                )
            },
        )
        .unwrap_or_else(|e| panic!("{e}"));

        // 2. Long prompt (sparse QSA indexer path: len=26 > budget=16 + mid-prompt EOS PLE reset)
        runner.reset();
        let mut h_long = Vec::new();
        for (pos, &tok) in ref_data.long_prompt.iter().enumerate() {
            let emb = runner.embed_token(tok);
            h_long = runner.forward_layers(emb, pos, Some(tok));
        }
        let logits_long = runner.head_logits(&h_long);
        let diff_long = max_abs_diff(&logits_long, &ref_data.long_first_logits);
        assert!(
            diff_long < LOGIT_TOL,
            "[{ple_fmt}] long sparse-QSA prompt max logit diff {diff_long} exceeds tolerance"
        );
        let gen_long = runner.generate_argmax(&ref_data.long_prompt, ref_data.long_gen.len());
        check_greedy_tokens(
            &format!("[{ple_fmt}] long sparse-QSA greedy generation vs PyTorch ref"),
            &gen_long,
            &ref_data.long_gen,
            |k| logits_after(&mut runner, &ref_data.long_prompt, &ref_data.long_gen[..k]),
        )
        .unwrap_or_else(|e| panic!("{e}"));
    }
}

/// Engine logits after a reset and per-token feed of `prompt` then `prefix`.
fn logits_after(runner: &mut Qwen4Runner, prompt: &[u32], prefix: &[u32]) -> Vec<f32> {
    runner.reset();
    let mut h = Vec::new();
    for (pos, &tok) in prompt.iter().chain(prefix).enumerate() {
        let emb = runner.embed_token(tok);
        h = runner.forward_layers(emb, pos, Some(tok));
    }
    runner.head_logits(&h)
}

#[test]
fn qwen4_two_stage_pipeline_matches_single_stage_with_zero_ple_on_stage1() {
    if torch_python_or_skip("qwen4_two_stage_pipeline_matches_single_stage_with_zero_ple_on_stage1")
        .is_none()
    {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let ref_data = export_tiny_fixture(tmp.path(), "int4", "int4_bin").unwrap();

    // Build a stripped copy of the model dir for Stage 1 WITHOUT `ple/` or `embed.safetensors`
    // to prove downstream stages need ZERO PLE disk, RAM, or VRAM!
    let stage1_dir = tempfile::tempdir().unwrap();
    std::fs::copy(
        tmp.path().join("manifest.json"),
        stage1_dir.path().join("manifest.json"),
    )
    .unwrap();
    std::fs::copy(
        tmp.path().join("head.safetensors"),
        stage1_dir.path().join("head.safetensors"),
    )
    .unwrap();
    std::fs::create_dir_all(stage1_dir.path().join("shells")).unwrap();
    for li in 4..8 {
        std::fs::copy(
            tmp.path().join(format!("shells/layer_{li:02}.safetensors")),
            stage1_dir
                .path()
                .join(format!("shells/layer_{li:02}.safetensors")),
        )
        .unwrap();
        let src_exp = tmp.path().join(format!("experts/layer_{li:02}"));
        let dst_exp = stage1_dir.path().join(format!("experts/layer_{li:02}"));
        std::fs::create_dir_all(&dst_exp).unwrap();
        for entry in std::fs::read_dir(&src_exp).unwrap() {
            let entry = entry.unwrap();
            std::fs::copy(entry.path(), dst_exp.join(entry.file_name())).unwrap();
        }
    }
    assert!(!stage1_dir.path().join("ple").exists());
    assert!(!stage1_dir.path().join("embed.safetensors").exists());

    // Load single-stage (mmap experts) and 2-stage (Stage 0 w/ PLE, Stage 1 zero-PLE)
    let mut single = Qwen4Runner::load_staged(
        tmp.path(),
        Some(128),
        0,
        1,
        0,
        0,
        Some("mmap".into()),
        Some(4),
    )
    .unwrap();
    let mut s0 = Qwen4Runner::load_staged(
        tmp.path(),
        Some(128),
        0,
        2,
        0,
        0,
        Some("mmap".into()),
        Some(4),
    )
    .unwrap();
    let mut s1 = Qwen4Runner::load_staged(
        stage1_dir.path(),
        Some(128),
        1,
        2,
        0,
        0,
        Some("mmap".into()),
        Some(4),
    )
    .unwrap();

    assert_eq!(s0.layer_range(), (0, 4));
    assert_eq!(s1.layer_range(), (4, 8));
    assert!(s0.has_ple());
    assert!(!s1.has_ple());

    // Drive batched prefill + decode across 2 stages and verify exact match to single-stage!
    let prompt = &ref_data.long_prompt;
    let single_out = single.generate_argmax(prompt, 4);

    s0.reset();
    s1.reset();
    let hs = s0.hidden_size();
    let mut batch = vec![0.0f32; prompt.len() * hs];
    for (r, &t) in prompt.iter().enumerate() {
        batch[r * hs..(r + 1) * hs].copy_from_slice(&s0.embed_token(t));
    }
    let h0 = s0.forward_layers_batch_with_tokens(batch, 0, prompt.len(), Some(prompt));
    // Stage 1 receives ONLY the 8192-wide HC stream (NO token ids!)
    let h1 = s1.forward_layers_batch(h0, 0, prompt.len());
    let logits0 = s1.head_logits(&h1[(prompt.len() - 1) * hs..]);
    let mut nxt = logits0
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let mut pipe_out = vec![nxt];
    for step in 0..3 {
        let pos = prompt.len() + step;
        let emb = s0.embed_token(nxt);
        let h_mid = s0.forward_layers(emb, pos, Some(nxt));
        let h_end = s1.forward_layers(h_mid, pos, None);
        let lg = s1.head_logits(&h_end);
        nxt = lg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        pipe_out.push(nxt);
    }
    assert_eq!(
        pipe_out, single_out,
        "2-stage zero-PLE Stage 1 pipeline diverged from single-stage!"
    );

    // Hybrid state snapshot + binary round-trip + prefix-cache suffix resume parity
    let prefix_len = 16;
    single.reset();
    let mut pbatch = vec![0.0f32; prefix_len * hs];
    for (r, &t) in prompt[..prefix_len].iter().enumerate() {
        pbatch[r * hs..(r + 1) * hs].copy_from_slice(&single.embed_token(t));
    }
    let _ =
        single.forward_layers_batch_with_tokens(pbatch, 0, prefix_len, Some(&prompt[..prefix_len]));
    let snap_bytes = single.snapshot_state().to_bytes();
    single.cache_prefix(0xdeadbeef);

    // Wipe state, restore from serialized bytes (simulating KV failover to another node),
    // prefill suffix, and verify exact match to cold full prefill!
    single.reset();
    let restored = StageStateSnapshot::from_bytes(&snap_bytes).expect("deserialize snapshot");
    single.restore_state(&restored).expect("restore state");

    let suffix = &prompt[prefix_len..];
    let mut sbatch = vec![0.0f32; suffix.len() * hs];
    for (r, &t) in suffix.iter().enumerate() {
        sbatch[r * hs..(r + 1) * hs].copy_from_slice(&single.embed_token(t));
    }
    let h_resumed =
        single.forward_layers_batch_with_tokens(sbatch, prefix_len, suffix.len(), Some(suffix));
    let lg_resumed = single.head_logits(&h_resumed[(suffix.len() - 1) * hs..]);
    let resumed_tok = lg_resumed
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    assert_eq!(
        resumed_tok, single_out[0],
        "serialized hybrid state failover/restore diverged from cold prefill!"
    );

    // Also verify SliceHybridCache::restore_prefix
    single.reset();
    assert_eq!(single.restore_prefix(0xdeadbeef), Some(prefix_len));
    assert_eq!(
        single.snapshot_state().to_bytes(),
        snap_bytes,
        "SliceHybridCache::restore_prefix must restore the cached hybrid state exactly"
    );
}

#[tokio::test]
async fn qwen4_two_rank_over_real_tcp_transport_matches_reference() {
    use cascadia_engine_sparse_moe::dist::{
        recv_forward_batch_body_server, recv_forward_body_server, recv_kind_server,
        recv_token_body_client, send_forward, send_forward_batch_prefill, send_token_upstream,
        FrameKind,
    };
    use cascadia_engine_sparse_moe::SamplingConfig;
    use cascadia_transport::{ActivationClient, ActivationServer};
    use std::sync::Arc;
    use tokio::sync::Mutex;

    if torch_python_or_skip("qwen4_two_rank_over_real_tcp_transport_matches_reference").is_none() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let ref_data = export_tiny_fixture(tmp.path(), "int4", "bf16_st").unwrap();

    let mut r0 = Qwen4Runner::load_staged(tmp.path(), Some(128), 0, 2, 0, 0, None, None).unwrap();
    let mut r1 = Qwen4Runner::load_staged(tmp.path(), Some(128), 1, 2, 0, 0, None, None).unwrap();
    r0.reset();
    r1.reset();
    assert!(r0.has_ple());
    assert!(!r1.has_ple());

    let mut server = ActivationServer::new("127.0.0.1", 0);
    server.start().await.unwrap();
    let port = server.port();
    let server = Arc::new(Mutex::new(server));
    let sc = server.clone();
    let accept_task = tokio::spawn(async move { sc.lock().await.accept().await.unwrap() });
    let mut client = ActivationClient::new("127.0.0.1", port);
    client
        .connect_with_timeout(std::time::Duration::from_secs(5))
        .await
        .unwrap();
    let client = Arc::new(Mutex::new(client));
    accept_task.await.unwrap();

    let hs = r0.hidden_size();
    let cfg = SamplingConfig::default();
    let prompt = &ref_data.long_prompt;

    // 1. Batched prefill over real TCP transport (1 wire frame for all 26 prompt tokens!)
    let mut batch = vec![0.0f32; prompt.len() * hs];
    for (r, &t) in prompt.iter().enumerate() {
        batch[r * hs..(r + 1) * hs].copy_from_slice(&r0.embed_token(t));
    }
    let h0 = r0.forward_layers_batch_with_tokens(batch, 0, prompt.len(), Some(prompt));
    let c2 = client.clone();
    let cfg2 = cfg.clone();
    let rows_u32 = prompt.len() as u32;
    let hs_u32 = hs as u32;
    let send_t = tokio::spawn(async move {
        send_forward_batch_prefill(&c2, 0, rows_u32, &cfg2, &h0, [1, rows_u32, hs_u32])
            .await
            .unwrap();
    });
    assert_eq!(
        recv_kind_server(&server).await.unwrap(),
        Some(FrameKind::ForwardBatchPrefill)
    );
    let (base, rows, _cfg, hw, _shape) = recv_forward_batch_body_server(&server).await.unwrap();
    send_t.await.unwrap();
    let h1 = r1.forward_layers_batch(hw, base as usize, rows as usize);
    let lg0 = r1.head_logits(&h1[(rows as usize - 1) * hs..]);
    // The token check below tolerates a near-tie, so the first logits must
    // also match the reference: otherwise a wrong engine that happens to land
    // within 2 * LOGIT_TOL of the reference token at a mismatch would pass.
    let diff0 = max_abs_diff(&lg0, &ref_data.long_first_logits);
    assert!(
        diff0 < LOGIT_TOL,
        "2-rank real TCP transport: first logit diff {diff0} exceeds tolerance {LOGIT_TOL}"
    );
    let tok0 = lg0
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as i64;
    let s2 = server.clone();
    let reply_t = tokio::spawn(async move {
        send_token_upstream(&s2, tok0).await.unwrap();
    });
    assert_eq!(
        cascadia_engine_sparse_moe::dist::recv_kind_client(&client)
            .await
            .unwrap(),
        Some(FrameKind::Token)
    );
    let mut nxt = recv_token_body_client(&client).await.unwrap() as u32;
    reply_t.await.unwrap();

    // 2. Autoregressive decode over real TCP transport
    let mut got = vec![nxt];
    let mut step_logits = vec![lg0];
    for step in 1..ref_data.long_gen.len() {
        let pos = prompt.len() + step - 1;
        let emb = r0.embed_token(nxt);
        let h_mid = r0.forward_layers(emb, pos, Some(nxt));
        let c3 = client.clone();
        let cfg3 = cfg.clone();
        let st = tokio::spawn(async move {
            send_forward(&c3, pos as u32, &cfg3, &h_mid, [1, 1, hs_u32], true)
                .await
                .unwrap();
        });
        assert_eq!(
            recv_kind_server(&server).await.unwrap(),
            Some(FrameKind::Forward)
        );
        let (p, _c, _ph, hw, _sh) = recv_forward_body_server(&server).await.unwrap();
        st.await.unwrap();
        let h_end = r1.forward_layers(hw, p as usize, None);
        let lg = r1.head_logits(&h_end);
        nxt = lg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        got.push(nxt);
        step_logits.push(lg);
    }

    // Steps before the first mismatch fed the reference prefix, so the
    // engine's logits at that step are the ones recorded on the way.
    check_greedy_tokens(
        "2-rank real TCP transport vs PyTorch BF16 reference",
        &got,
        &ref_data.long_gen,
        |k| step_logits.swap_remove(k),
    )
    .unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn qwen4_batched_prefill_matches_per_token_prefill_bit_exact() {
    if torch_python_or_skip("qwen4_batched_prefill_matches_per_token_prefill_bit_exact").is_none() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("tiny_batch_vs_tok");
    let Some(ref_data) = export_tiny_fixture(&dir, "int4", "int4_bin") else {
        return;
    };
    let prompt = &ref_data.long_prompt;

    // 1. Per-token prefill
    let mut r_tok =
        Qwen4Runner::load_staged(&dir, Some(128), 0, 1, 0, 0, Some("mmap".into()), Some(0))
            .expect("load per-token runner");
    let hs = r_tok.hidden_size();
    let mut h_tok_last = Vec::new();
    for (p, &t) in prompt.iter().enumerate() {
        let emb = r_tok.embed_token(t);
        h_tok_last = r_tok.forward_layers(emb, p, Some(t));
    }
    let logits_tok = r_tok.head_logits(&h_tok_last);

    // 2. Batched prefill
    let mut r_bat =
        Qwen4Runner::load_staged(&dir, Some(128), 0, 1, 0, 0, Some("mmap".into()), Some(0))
            .expect("load batched runner");
    let mut batch = vec![0.0f32; prompt.len() * hs];
    for (i, &t) in prompt.iter().enumerate() {
        batch[i * hs..(i + 1) * hs].copy_from_slice(&r_bat.embed_token(t));
    }
    let h_bat = r_bat.forward_layers_batch_with_tokens(batch, 0, prompt.len(), Some(prompt));
    let logits_bat = r_bat.head_logits(&h_bat[(prompt.len() - 1) * hs..]);

    assert_eq!(
        logits_tok, logits_bat,
        "batched prefill logits must be bit-identical to per-token prefill logits"
    );
    assert_eq!(
        r_tok.snapshot_state().to_bytes(),
        r_bat.snapshot_state().to_bytes(),
        "batched prefill hybrid state must be bit-identical to per-token prefill state"
    );

    // 3. Eager int4_bin experts (the default for <= 32 experts) must match mmap.
    let mut r_eager =
        Qwen4Runner::load_staged(&dir, Some(128), 0, 1, 0, 0, Some("eager".into()), Some(0))
            .expect("load eager-experts runner");
    let mut ebatch = vec![0.0f32; prompt.len() * hs];
    for (i, &t) in prompt.iter().enumerate() {
        ebatch[i * hs..(i + 1) * hs].copy_from_slice(&r_eager.embed_token(t));
    }
    let h_eager = r_eager.forward_layers_batch_with_tokens(ebatch, 0, prompt.len(), Some(prompt));
    let logits_eager = r_eager.head_logits(&h_eager[(prompt.len() - 1) * hs..]);
    // The mmap int4 experts quantize their activations to INT8 on every host
    // (`CASCADIA_QWEN4_Q8_ACT`, default on) while eager experts run in f32, so
    // the two agree only to quantization error then; with it off both run the
    // same f32 math and must be bit-identical.
    let q8_act = !matches!(
        std::env::var("CASCADIA_QWEN4_Q8_ACT")
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref(),
        Ok("0" | "false" | "off" | "no")
    );
    if q8_act {
        let max_diff = logits_eager
            .iter()
            .zip(&logits_bat)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= LOGIT_TOL,
            "eager int4_bin expert logits drift {max_diff} from mmap int4_bin (> {LOGIT_TOL})"
        );
    } else {
        assert_eq!(
            logits_eager, logits_bat,
            "eager int4_bin expert logits must be bit-identical to mmap int4_bin"
        );
    }
}

#[test]
fn qwen4_int4_shells_batched_is_bit_exact_and_matches_bf16_reference() {
    if torch_python_or_skip("qwen4_int4_shells_batched_is_bit_exact_and_matches_bf16_reference")
        .is_none()
    {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("tiny_int4_shells");
    let Some(ref_data) = export_tiny_fixture(&dir, "int4", "int4_bin") else {
        return;
    };
    let prompt = &ref_data.long_prompt;

    // Load both per-token and batched runners with explicit ShellQuant::Int4
    // (quantizes GDN, QSA, shared_expert, and lm_head to INT4 group-32).
    let mut r_tok = Qwen4Runner::load_staged_with_quant(
        &dir,
        Some(128),
        0,
        1,
        0,
        0,
        Some("mmap".into()),
        Some(0),
        Some(ShellQuant::Int4),
    )
    .expect("load int4 per-token runner");
    let mut r_bat = Qwen4Runner::load_staged_with_quant(
        &dir,
        Some(128),
        0,
        1,
        0,
        0,
        Some("mmap".into()),
        Some(0),
        Some(ShellQuant::Int4),
    )
    .expect("load int4 batched runner");

    let hs = r_tok.hidden_size();
    let mut h_tok_last = Vec::new();
    for (p, &t) in prompt.iter().enumerate() {
        let emb = r_tok.embed_token(t);
        h_tok_last = r_tok.forward_layers(emb, p, Some(t));
    }
    let logits_tok = r_tok.head_logits(&h_tok_last);

    let mut batch = vec![0.0f32; prompt.len() * hs];
    for (i, &t) in prompt.iter().enumerate() {
        batch[i * hs..(i + 1) * hs].copy_from_slice(&r_bat.embed_token(t));
    }
    let h_bat = r_bat.forward_layers_batch_with_tokens(batch, 0, prompt.len(), Some(prompt));
    let logits_bat = r_bat.head_logits(&h_bat[(prompt.len() - 1) * hs..]);

    assert_eq!(
        logits_tok, logits_bat,
        "INT4-shell batched prefill logits must be bit-identical to per-token prefill"
    );
    assert_eq!(
        r_tok.snapshot_state().to_bytes(),
        r_bat.snapshot_state().to_bytes(),
        "INT4-shell batched prefill hybrid state must be bit-identical to per-token state"
    );

    // Logits should remain strongly correlated with the PyTorch BF16 reference.
    let dot: f32 = logits_bat
        .iter()
        .zip(&ref_data.long_first_logits)
        .map(|(a, b)| a * b)
        .sum();
    let na = logits_bat.iter().map(|v| v * v).sum::<f32>().sqrt();
    let nb = ref_data
        .long_first_logits
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    let cos = dot / (na * nb);
    assert!(
        cos > 0.85,
        "INT4-shell logits cosine similarity vs BF16 reference too low: {cos}"
    );
}
